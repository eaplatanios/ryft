//! Read and write [safetensors](https://huggingface.co/docs/safetensors/index) arrays in one file or indexed shards.
//!
//! Open a [`SafetensorsCheckpoint`] to inspect the arrays before choosing which ones to load. It reads the header once,
//! checks the layout against the file size and fetches the elements on demand. Use [`ArrayCheckpoint::read`] for a
//! whole array, [`ArrayCheckpoint::read_leading`] for a few rows or [`ArrayCheckpoint::read_ranges_into`] to gather
//! selected columns from several rows into one buffer. If the arrays come with a `model.safetensors.index.json` file,
//! open that file with [`IndexedSafetensorsCheckpoint`] to use the same functions across shards.
//!
//! On remote storage, one request for two nearby rows can cost less than two exact reads. The file system can
//! [limit the extra bytes](ryft_core::FileSystem::maximum_extra_read_bytes) allowed per call. The reader uses the
//! [read budget](ryft_core::MemoryLimits) for the combined buffer and copies only the requested bytes to the
//! destination. By default, the reader skips every gap.
//!
//! The first eight bytes encode the JSON header's length as an unsigned little-endian integer. The header maps array
//! names to data type tags, shapes and byte ranges relative to the data section that follows. The reserved key
//! `__metadata__` can hold a map of strings to strings.
//!
//! Each name must be unique and each range must hold exactly the bytes required by its shape and supported data type.
//! As in the reference implementation, the ranges must cover the data section exactly once. Gaps, overlaps and ranges
//! past the end of the file all fail validation.
//!
//! If you already have all the arrays, call [`write_safetensors`]. To produce one array at a time, pass their names and
//! types to [`stream_safetensors`] so it can write the header before requesting any data. [`SafetensorsFormat`] uses
//! the same layout for a checkpointable in a Ryft checkpoint directory. It writes dense little-endian data directly
//! from the array and gathers other layouts in pieces that fit the [write budget](ryft_core::MemoryLimits).
//!
//! Choose [`IndexedSafetensorsFormat`] to spread complete arrays across files. Each writer streams one shard at a time.
//! A shared save needs a [barrier](MultiprocessingOptions::with_barrier) so the primary can verify that every shard
//! finished before it writes the index.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt::{Display, Formatter};
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::iter::once;
use std::ops::Range;
use std::path::Path;
use std::sync::Mutex;

#[cfg(unix)]
use std::os::unix::fs::FileExt;

use serde::de::{Error as DeserializationError, MapAccess, Visitor};
use serde::{Deserialize, Serialize};

use ryft_core::filesystems::{is_child_name, read_buffer, read_range_batches, read_ranges};
use ryft_core::{Array, FileReader, FileSystemError, FileSystemPath, SeekableFileWriter, TransferContext, Typed};

use crate::arrays::{array_byte_count, data_type_from_tag, data_type_tag, write_little_endian_bytes};
use crate::contexts::CheckpointTransferContext;
use crate::formats::{read_array_range, validate_shard_write};
use crate::{
    ArrayCheckpoint, ArrayDescriptor, ArrayFormat, ArraySpecification, CheckpointError, MultiprocessingOptions,
    ShardWriter, WholeArrayWriter,
};

/// Header key reserved for the file's string metadata.
const METADATA_KEY: &str = "__metadata__";

/// Maximum size for a JSON index or padded header, matching the reference reader's 100 MB header limit.
const MAXIMUM_JSON_BYTE_COUNT: u64 = 100_000_000;

/// An [`ArrayCheckpoint`] backed by one seekable safetensors file.
///
/// Opening the checkpoint validates the header and array layout without reading the elements. Subsequent reads seek
/// directly to the requested range. Keep the file unchanged while using the checkpoint because the offsets come from
/// the original header.
///
/// Threads can share the checkpoint when `R` implements [`Send`]. A [`FileSystemPath`] lets the file system read ranges
/// independently. On Unix, [`Self::open`] also reads at explicit offsets on the original file handle. With a shared
/// cursor, a lock keeps each seek and read together.
#[derive(Debug)]
pub struct SafetensorsCheckpoint<R> {
    /// Source of the array bytes after the header has been validated.
    reader: SafetensorsReader<R>,

    /// Storage name or path to include in I/O errors.
    source: String,

    /// File offset of the first byte after the padded header.
    data_offset: u64,

    /// Descriptors of all arrays, in the order of their byte ranges.
    arrays: Vec<ArrayDescriptor>,

    /// Maps each array name to its position in [`Self::arrays`].
    indices: HashMap<String, usize>,

    /// String metadata from the reserved `__metadata__` entry, if present.
    metadata: BTreeMap<String, String>,
}

impl SafetensorsCheckpoint<File> {
    /// Opens a local file and validates its safetensors header and layout. Use
    /// [`SafetensorsCheckpoint::from_file_system_path`] for a path on a custom file system.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::FileSystem`] if the file cannot be opened. Propagates read and validation errors from
    /// [`Self::from_reader`].
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, CheckpointError> {
        let source = path.as_ref().display().to_string();
        let file = File::open(path.as_ref()).map_err(|error| {
            CheckpointError::FileSystem(FileSystemError::Io { path: source.clone(), message: error.to_string() })
        })?;

        #[cfg(unix)]
        {
            Self::parse(file, source, SafetensorsReader::File)
        }

        #[cfg(not(unix))]
        {
            Self::from_reader(file, source)
        }
    }
}

impl SafetensorsCheckpoint<FileReader> {
    /// Opens a safetensors file with [`FileSystemPath::reader`] and validates its header and layout. Each subsequent
    /// read of a non-empty array uses one range request. For a strided slice, [`ArrayCheckpoint::read_ranges_into`]
    /// passes batches of offsets to [`FileSystemPath::read_ranges_into`]. The file system can process them on another
    /// thread while the original array iterator stays on the calling thread.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::FileSystem`] if the file cannot be accessed. Propagates read and validation errors
    /// from [`Self::from_reader`].
    pub fn from_file_system_path(path: &FileSystemPath) -> Result<Self, CheckpointError> {
        Self::parse(path.reader()?, path.to_string(), |_| SafetensorsReader::Path(path.clone()))
    }
}

impl<R: Read + Seek> SafetensorsCheckpoint<R> {
    /// Takes ownership of a seekable reader and validates one complete safetensors file. The reader's initial position
    /// does not matter. The checkpoint seeks to the end to determine the file size, then reads the header from the
    /// beginning.
    ///
    /// # Parameters
    ///
    ///   - `reader`: Reader covering exactly one file. Offset zero must be the first byte of the length field.
    ///   - `source`: Name or path to report in I/O errors.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::FileSystem`] if a seek or read fails. [`CheckpointError::InvalidHeader`] indicates a
    /// truncated or malformed header, a header larger than 100 MB, a repeated top-level key or a mismatch between the
    /// total array size and the data section.
    ///
    /// Returns [`CheckpointError::InvalidArray`] for an unsupported data type tag, a reversed range, a byte count that
    /// disagrees with the declared data type and shape, a gap in the ranges or an overlap.
    pub fn from_reader<S: Into<String>>(reader: R, source: S) -> Result<Self, CheckpointError> {
        Self::parse(reader, source.into(), |reader| SafetensorsReader::Cursor(Mutex::new(reader)))
    }

    /// Checks the header once and hands the reader to the chosen range access implementation.
    fn parse(
        mut reader: R,
        source: String,
        into_reader: impl FnOnce(R) -> SafetensorsReader<R>,
    ) -> Result<Self, CheckpointError> {
        let file_byte_count =
            reader.seek(SeekFrom::End(0)).map_err(|error| CheckpointError::from_stream_error(&source, error))?;
        if file_byte_count < 8 {
            return Err(CheckpointError::InvalidHeader {
                message: format!(
                    "file holds {file_byte_count} bytes, which is fewer than the 8 bytes of the header size",
                ),
            });
        }

        let mut header_byte_count = [0u8; 8];
        reader
            .seek(SeekFrom::Start(0))
            .and_then(|_| reader.read_exact(&mut header_byte_count))
            .map_err(|error| CheckpointError::from_stream_error(&source, error))?;
        let header_byte_count = u64::from_le_bytes(header_byte_count);
        validate_header_size(header_byte_count)?;
        if header_byte_count > file_byte_count - 8 {
            return Err(CheckpointError::InvalidHeader {
                message: format!(
                    "header size {} exceeds the {} bytes that follow the header size",
                    header_byte_count,
                    file_byte_count - 8,
                ),
            });
        }

        let mut header_bytes = vec![0u8; header_byte_count as usize];
        reader
            .read_exact(&mut header_bytes)
            .map_err(|error| CheckpointError::from_stream_error(&source, error))?;
        let header: Header = serde_json::from_slice(&header_bytes)
            .map_err(|error| CheckpointError::InvalidHeader { message: error.to_string() })?;

        let data_offset = 8 + header_byte_count;
        let data_byte_count = file_byte_count - data_offset;

        let mut arrays = header
            .arrays
            .into_iter()
            .map(|(name, entry)| {
                let data_type = data_type_from_tag(&entry.data_type).ok_or_else(|| CheckpointError::InvalidArray {
                    name: name.clone(),
                    message: format!("unsupported data type tag `{}`", entry.data_type),
                })?;

                let [start, end] = entry.data_offsets;
                let descriptor = ArrayDescriptor::new(name, data_type, entry.shape, start..end);
                descriptor.validate_byte_range()?;
                Ok(descriptor)
            })
            .collect::<Result<Vec<_>, CheckpointError>>()?;

        // In offset order each range must start where the previous one ended. At equal starts, sort by end so empty
        // arrays come first and leave the offset unchanged. Use the name to order empty arrays deterministically.
        arrays.sort_by(|left, right| {
            (left.byte_range().start, left.byte_range().end, left.name()).cmp(&(
                right.byte_range().start,
                right.byte_range().end,
                right.name(),
            ))
        });

        let mut covered_byte_count = 0u64;
        for array in &arrays {
            let Range { start, end } = array.byte_range();
            if start != covered_byte_count {
                return Err(CheckpointError::InvalidArray {
                    name: array.name().to_string(),
                    message: format!(
                        "byte range {}..{} {} the preceding array, which ends at {}",
                        start,
                        end,
                        if start < covered_byte_count { "overlaps" } else { "leaves a gap after" },
                        covered_byte_count,
                    ),
                });
            }
            covered_byte_count = end;
        }

        if covered_byte_count != data_byte_count {
            return Err(CheckpointError::InvalidHeader {
                message: format!(
                    "arrays cover {covered_byte_count} bytes but the data section holds {data_byte_count} bytes",
                ),
            });
        }

        let indices = arrays.iter().enumerate().map(|(index, array)| (array.name().to_string(), index)).collect();
        let reader = into_reader(reader);

        Ok(Self { reader, source, data_offset, arrays, indices, metadata: header.metadata })
    }

    /// Returns the name or path used to identify the reader in I/O errors.
    #[inline]
    pub fn source(&self) -> &str {
        &self.source
    }

    /// Returns the file offset of the data section, which follows the eight-byte length field and padded JSON header.
    /// Add the start of [`ArrayDescriptor::byte_range`] to this offset to locate the array in the file.
    #[inline]
    pub fn data_offset(&self) -> u64 {
        self.data_offset
    }

    /// Returns the file's `__metadata__` entries, or an empty map if the header has none.
    #[inline]
    pub fn metadata(&self) -> &BTreeMap<String, String> {
        &self.metadata
    }

    /// Advances the caller's iterator outside the cursor lock. A path can gather ranges in parallel and share
    /// one allowance for gaps across the entire call.
    fn read_file_ranges(
        &self,
        ranges: impl Iterator<Item = Result<Range<u64>, CheckpointError>>,
        bytes: &mut [u8],
    ) -> Result<(), CheckpointError> {
        match &self.reader {
            SafetensorsReader::Path(path) => path.try_read_ranges_into(ranges, bytes),
            #[cfg(unix)]
            SafetensorsReader::File(file) => read_range_batches(ranges, bytes, |batch, destination| {
                for request in read_ranges(Path::new(&self.source), &mut batch.iter().cloned(), destination) {
                    let (range, buffer) = request?;
                    file.read_exact_at(buffer, range.start)
                        .map_err(|error| CheckpointError::from_stream_error(&self.source, error))?;
                }
                Ok(())
            }),
            SafetensorsReader::Cursor(reader) => read_range_batches(ranges, bytes, |batch, destination| {
                let mut reader = reader.lock().expect("the checkpoint reader lock was poisoned");
                for request in read_ranges(Path::new(&self.source), &mut batch.iter().cloned(), destination) {
                    let (range, buffer) = request?;
                    reader
                        .seek(SeekFrom::Start(range.start))
                        .and_then(|_| reader.read_exact(buffer))
                        .map_err(|error| CheckpointError::from_stream_error(&self.source, error))?;
                }
                Ok(())
            }),
        }
    }
}

impl<R: Read + Seek> ArrayCheckpoint for SafetensorsCheckpoint<R> {
    #[inline]
    fn arrays(&self) -> &[ArrayDescriptor] {
        &self.arrays
    }

    #[inline]
    fn array(&self, name: &str) -> Option<&ArrayDescriptor> {
        self.indices.get(name).map(|&index| &self.arrays[index])
    }

    fn read_bytes(&self, name: &str, byte_range: Range<u64>) -> Result<Vec<u8>, CheckpointError> {
        let descriptor = self.array(name).ok_or_else(|| CheckpointError::UnknownArray { name: name.to_string() })?;
        let byte_count = descriptor.validate_read_range(&byte_range)?;

        let mut bytes = read_buffer(&self.source, byte_count)?;
        if byte_count != 0 {
            let offset = self.data_offset + descriptor.byte_range().start;
            let range = offset + byte_range.start..offset + byte_range.end;
            self.read_file_ranges(once(Ok(range)), &mut bytes)?;
        }

        Ok(bytes)
    }

    fn read_ranges_into(
        &self,
        name: &str,
        ranges: &mut dyn Iterator<Item = Range<u64>>,
        bytes: &mut [u8],
    ) -> Result<(), CheckpointError> {
        let array = self.array(name).ok_or_else(|| CheckpointError::UnknownArray { name: name.to_string() })?;
        let offset = self.data_offset + array.byte_range().start;

        // Validate relative bounds before adding the file offset so a range cannot reach the next array.
        let ranges = ranges.filter_map(|range| {
            array
                .validate_read_range(&range)
                .map(|size| (size != 0).then(|| offset + range.start..offset + range.end))
                .transpose()
        });

        self.read_file_ranges(ranges, bytes)
    }
}

/// An [`ArrayCheckpoint`] that reads a set of safetensors files through a Hugging Face `weight_map` index.
///
/// Open the index file (usually `model.safetensors.index.json`) to validate all the shard headers without reading any
/// array elements. Each array belongs to one shard. [`ArrayDescriptor::byte_range`] refers to the concatenation of
/// the shards' data sections in file name order. Reads remain relative to the named array, so a slice reads from
/// just one shard. Keep the files unchanged until all reads finish.
#[derive(Debug)]
pub struct IndexedSafetensorsCheckpoint {
    /// Shards in file name order, with their original file offsets.
    shards: Vec<SafetensorsCheckpoint<FileReader>>,

    /// Descriptors in the logical byte order of the whole checkpoint.
    arrays: Vec<ArrayDescriptor>,

    /// Positions of the logical descriptor and owning shard for each name.
    indices: HashMap<String, (usize, usize)>,
}

impl IndexedSafetensorsCheckpoint {
    /// Opens a local index file and validates the layout of all its shards.
    ///
    /// # Errors
    ///
    /// Propagates file and validation errors from [`Self::from_file_system_path`].
    #[inline]
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, CheckpointError> {
        Self::from_file_system_path(&FileSystemPath::local(path.as_ref()))
    }

    /// Opens an index on the file system of `path`. Each value of `weight_map` must be a file name in the index's
    /// directory. The index must list each array in those files exactly once. If present, `metadata.total_size` must
    /// match the combined array byte count, excluding the headers.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::InvalidFile`] for an invalid index or one larger than 100 MB. An array that disagrees
    /// with the index returns [`CheckpointError::InvalidArray`]. Propagates read and shard validation errors from
    /// [`SafetensorsCheckpoint::from_file_system_path`].
    pub fn from_file_system_path(path: &FileSystemPath) -> Result<Self, CheckpointError> {
        let directory = path.parent().ok_or_else(|| CheckpointError::InvalidFile {
            path: path.to_string(),
            message: "the index must have a parent directory".to_string(),
        })?;

        // Serde also accepts a sequence of struct fields. An index must name its weight map explicitly.
        let size = path.size()?;
        if size > MAXIMUM_JSON_BYTE_COUNT {
            return Err(CheckpointError::InvalidFile {
                path: path.to_string(),
                message: format!("index size {size} exceeds the maximum supported size {MAXIMUM_JSON_BYTE_COUNT}"),
            });
        }

        let bytes = path.read_range(0..size)?;
        if !bytes.trim_ascii_start().starts_with(b"{") {
            return Err(CheckpointError::InvalidFile {
                path: path.to_string(),
                message: "the safetensors index must be a JSON object".to_string(),
            });
        }
        let index: SafetensorsIndex = serde_json::from_slice(&bytes)
            .map_err(|error| CheckpointError::InvalidFile { path: path.to_string(), message: error.to_string() })?;

        // The index owns its strings. Free the JSON buffer before allocating the shard and array tables.
        drop(bytes);

        // JSON key order must not change the logical offsets recorded by a manifest.
        let files = index.weight_map.values().collect::<BTreeSet<_>>();
        let mut shards = Vec::with_capacity(files.len());
        let mut arrays = Vec::with_capacity(index.weight_map.len());
        let mut indices = HashMap::with_capacity(index.weight_map.len());
        let mut offset = 0u64;
        for file in files {
            path.context().validate_not_canceled()?;
            if !is_child_name(file) {
                return Err(CheckpointError::InvalidFile {
                    path: path.to_string(),
                    message: format!("expected a shard file name but got `{file}`"),
                });
            }

            let shard = SafetensorsCheckpoint::from_file_system_path(&directory.join(file))?;
            for array in shard.arrays() {
                if index.weight_map.get(array.name()) != Some(file) {
                    return Err(CheckpointError::InvalidArray {
                        name: array.name().to_string(),
                        message: format!("the index does not assign this array to shard `{file}`"),
                    });
                }

                let end = offset.checked_add(array.byte_count()).ok_or_else(|| CheckpointError::InvalidFile {
                    path: path.to_string(),
                    message: "the combined array byte count overflows `u64`".to_string(),
                })?;
                indices.insert(array.name().to_string(), (arrays.len(), shards.len()));
                arrays.push(ArrayDescriptor::new(array.name(), array.data_type(), array.shape(), offset..end));
                offset = end;
            }
            shards.push(shard);
        }

        if let Some((name, file)) = index.weight_map.iter().find(|(name, _)| !indices.contains_key(*name)) {
            return Err(CheckpointError::InvalidArray {
                name: name.clone(),
                message: format!("the index assigns this array to shard `{file}` but it is missing"),
            });
        }

        if let Some(total_size) = index.metadata.total_size
            && total_size != offset
        {
            return Err(CheckpointError::InvalidFile {
                path: path.to_string(),
                message: format!("expected `total_size` to equal {offset} but got {total_size}"),
            });
        }

        Ok(Self { shards, arrays, indices })
    }

    /// Looks up the shard that owns `name` so its reader can validate and translate array-relative ranges.
    #[inline]
    fn shard(&self, name: &str) -> Result<&SafetensorsCheckpoint<FileReader>, CheckpointError> {
        let &(_, shard) =
            self.indices.get(name).ok_or_else(|| CheckpointError::UnknownArray { name: name.to_string() })?;
        Ok(&self.shards[shard])
    }
}

impl ArrayCheckpoint for IndexedSafetensorsCheckpoint {
    #[inline]
    fn arrays(&self) -> &[ArrayDescriptor] {
        &self.arrays
    }

    #[inline]
    fn array(&self, name: &str) -> Option<&ArrayDescriptor> {
        self.indices.get(name).map(|&(index, _)| &self.arrays[index])
    }

    #[inline]
    fn read_bytes(&self, name: &str, byte_range: Range<u64>) -> Result<Vec<u8>, CheckpointError> {
        self.shard(name)?.read_bytes(name, byte_range)
    }

    #[inline]
    fn read_ranges_into(
        &self,
        name: &str,
        ranges: &mut dyn Iterator<Item = Range<u64>>,
        bytes: &mut [u8],
    ) -> Result<(), CheckpointError> {
        self.shard(name)?.read_ranges_into(name, ranges, bytes)
    }
}

/// Writes the named host arrays and string metadata to `writer` as one safetensors file, then flushes it.
///
/// The data section follows the input order. As in the reference implementation, spaces pad the JSON header so the data
/// starts on an eight-byte boundary. To produce the arrays on demand, use [`stream_safetensors`].
///
/// # Errors
///
/// Returns [`CheckpointError::InvalidArray`] for duplicate names, the reserved name `__metadata__` or a data type with
/// no safetensors tag, such as a sub-byte type. Other errors follow [`stream_safetensors`]. Invalid element encodings
/// and I/O errors can leave partial output.
pub fn write_safetensors<W: Write>(
    writer: W,
    arrays: &[(String, Array)],
    metadata: &BTreeMap<String, String>,
) -> Result<(), CheckpointError> {
    let specifications = arrays
        .iter()
        .map(|(name, array)| ArraySpecification::new(name.clone(), array.r#type().into_owned()))
        .collect::<Vec<_>>();
    stream_safetensors(writer, &specifications, metadata, |index| Ok(Cow::Borrowed(&arrays[index].1)))
}

/// Writes a safetensors file one array at a time, then flushes `writer`.
///
/// The names and types in `specifications` determine the header and all byte ranges. The writer pads the header with
/// spaces to align the data section to eight bytes, as in the reference implementation. It writes the header before
/// calling `produce` for the first time.
///
/// The writer calls `produce` once per index in order. It checks the type of the returned [`Array`], writes its
/// elements and drops the [`Cow`] before requesting the next array. Return an owned array to release it after the write
/// or borrow an existing one. For the same arrays, order and metadata, [`write_safetensors`] produces identical bytes.
///
/// # Parameters
///
///   - `writer`: Destination for the complete file. The writer need not support seeking.
///   - `specifications`: One [`ArraySpecification`] per array in data section order.
///   - `metadata`: String entries to store under `__metadata__`.
///   - `produce`: Returns the owned or borrowed array for the given zero-based specification index.
///
/// # Errors
///
/// Returns [`CheckpointError::InvalidArray`] for duplicate names, the reserved name `__metadata__`, unsupported data
/// types such as sub-byte types, shapes with dynamic extents or byte counts that overflow. A padded header larger than
/// 100 MB returns [`CheckpointError::InvalidHeader`]. Both checks finish before the first write.
///
/// Once writing starts, any failure can leave a partial file. Errors from `produce` propagate unchanged. A type
/// mismatch returns [`CheckpointError::InvalidArray`], an invalid element encoding returns [`CheckpointError::Program`]
/// and a write or flush failure returns [`CheckpointError::FileSystem`].
#[inline]
pub fn stream_safetensors<'o, W: Write, F: FnMut(usize) -> Result<Cow<'o, Array>, CheckpointError>>(
    mut writer: W,
    specifications: &[ArraySpecification],
    metadata: &BTreeMap<String, String>,
    mut produce: F,
) -> Result<(), CheckpointError> {
    write_arrays(&TransferContext::default(), "safetensors stream", &mut writer, specifications, metadata, &mut produce)
}

/// An [`ArrayFormat`] that stores all arrays of a checkpointable in one file named [`Self::FILE_NAME`].
///
/// The format writes through a [`FileWriter`](ryft_core::FileWriter) and opens the result with
/// [`SafetensorsCheckpoint::from_file_system_path`] on the same file system. If the file system supports shared writes,
/// the primary process writes the header and processes can then fill disjoint ranges of the data section independently.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct SafetensorsFormat;

impl SafetensorsFormat {
    /// Name of the safetensors file in a checkpointable directory.
    pub const FILE_NAME: &str = "parameters.safetensors";
}

impl ArrayFormat for SafetensorsFormat {
    #[inline]
    fn name(&self) -> &'static str {
        "safetensors"
    }

    #[inline]
    fn open(&self, directory: &FileSystemPath) -> Result<Box<dyn ArrayCheckpoint>, CheckpointError> {
        Ok(Box::new(SafetensorsCheckpoint::from_file_system_path(&directory.join(Self::FILE_NAME))?))
    }

    fn write<'o>(
        &self,
        directory: &FileSystemPath,
        specifications: &[ArraySpecification],
        produce: &mut dyn FnMut(usize) -> Result<Cow<'o, Array>, CheckpointError>,
    ) -> Result<(), CheckpointError> {
        let path = directory.join(Self::FILE_NAME);
        let mut writer = path.writer()?;
        write_arrays(directory.context(), &path, &mut writer, specifications, &BTreeMap::new(), produce)?;
        Ok(writer.finish()?)
    }

    fn shard_writer(
        &self,
        directory: &FileSystemPath,
        arrays: &[ArrayDescriptor],
        shard_shape: &dyn Fn(usize) -> Option<Vec<usize>>,
        primary: bool,
    ) -> Result<Option<Box<dyn ShardWriter>>, CheckpointError> {
        let _ = shard_shape;

        if !directory.filesystem().supports_shared_writes() {
            return Ok(None);
        }

        let path = directory.join(Self::FILE_NAME);

        // The header packs arrays in specification order. Recompute the ranges so a prefix or gap in the source cannot
        // shift writes in the destination.
        let mut start = 0u64;
        let mut ranges = Vec::with_capacity(arrays.len());
        for array in arrays {
            array.validate_byte_range()?;
            let end = start.checked_add(array.byte_count()).ok_or_else(|| CheckpointError::InvalidArray {
                name: array.name().to_string(),
                message: "file size overflows".to_string(),
            })?;
            ranges.push(start..end);
            start = end;
        }

        let data_offset = if primary {
            let mut header = path.shared_writer()?;
            let specifications = arrays.iter().map(ArraySpecification::from).collect::<Vec<_>>();
            let offset = write_header(directory.context(), &path, &mut header, &specifications, &BTreeMap::new())?;
            header.finish()?;
            Some(offset)
        } else {
            None
        };

        let writer = path.shared_writer()?;

        Ok(Some(Box::new(SafetensorsShardWriter { path, writer, data_offset, ranges })))
    }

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

        // Only the primary writes this sequential stream. Keep the copy bounded by reading each array in chunks, in the
        // same order used to compute the header offsets.
        let specifications = checkpoint.arrays().iter().map(ArraySpecification::from).collect::<Vec<_>>();
        let path = directory.join(Self::FILE_NAME);
        let mut writer = path.writer()?;
        let context = directory.context();
        write_header(context, &path, &mut writer, &specifications, &BTreeMap::new())?;
        for array in checkpoint.arrays() {
            read_array_range(context, checkpoint, array, 0..array.byte_count(), chunk_byte_size, |_, bytes| {
                writer.write_all(bytes).map_err(|error| CheckpointError::from_stream_error(&path, error))
            })?;
        }

        Ok(writer.finish()?)
    }
}

/// Stores whole arrays in numbered safetensors files beside a [weight index](IndexedSafetensorsCheckpoint). A single
/// writer producing just one file writes `model.safetensors` without an index. Models on the Hugging Face Hub use the
/// same layout.
///
/// Each writer groups its assigned arrays in specification order. The [size target](Self::with_shard_byte_size) counts
/// payload bytes only. An oversized array can share its file only with empty arrays. The primary writes the index after
/// all files finish. Use a fresh destination, as for other [formats](ArrayFormat).
///
/// [`ArrayFormat::write_from_checkpoint`] assigns non-empty arrays to participants in round-robin order. XLA instead
/// streams an array from its owner whenever that writer can provide the bytes in order. It stages the remaining arrays
/// as temporary tiles and divides their assembly among the participants. Grouping arrays by writer can change their
/// file order. Load by name using any instance of this format.
///
/// ```
/// # use std::sync::Arc;
/// # use ryft_core::{Array, Parameterized};
/// # use ryft_checkpoints::{Context, HostArrayHandler, IndexedSafetensorsFormat, ParameterizedHandler, SaveOptions};
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// # let root = tempfile::tempdir()?;
/// # let path = root.path().join("step");
/// let format = IndexedSafetensorsFormat::new().with_shard_byte_size(4);
/// let context = Context::new(ParameterizedHandler::new(HostArrayHandler, Arc::new(format)));
/// let state = (Array::scalar(1i32)?, Array::scalar(2i32)?);
/// context.save(&path, &state, &SaveOptions::new())?;
/// assert!(path.join("state/model-00002-of-00002.safetensors").is_file());
/// assert_eq!(context.load(&path, state.parameter_types()?)?, state);
/// # Ok(())
/// # }
/// ```
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct IndexedSafetensorsFormat {
    /// Target payload size of each output file.
    shard_byte_size: u64,
}

impl IndexedSafetensorsFormat {
    /// Name of the JSON index alongside the numbered shards.
    pub const INDEX_FILE_NAME: &str = "model.safetensors.index.json";

    /// Name of the file that holds all arrays if they fit into one. There is no index in this case.
    const SINGLE_FILE_NAME: &str = "model.safetensors";

    /// Creates a format with a target of five billion payload bytes per file.
    #[inline]
    pub fn new() -> Self {
        Self { shard_byte_size: 5_000_000_000 }
    }

    /// Sets the payload target for each file. A zero target fails validation on write.
    #[inline]
    pub fn with_shard_byte_size(mut self, shard_byte_size: u64) -> Self {
        self.shard_byte_size = shard_byte_size;
        self
    }

    /// Returns the payload target in bytes, excluding headers.
    #[inline]
    pub fn shard_byte_size(&self) -> u64 {
        self.shard_byte_size
    }

    /// Returns whether this format could have written a file with the given `name`. A repository can also contain
    /// other weights such as `model-quantized.safetensors`, which must survive an export.
    pub(crate) fn is_exported_file(name: &str) -> bool {
        if matches!(name, Self::SINGLE_FILE_NAME | Self::INDEX_FILE_NAME) {
            return true;
        }

        let Some((index, count)) = name
            .strip_prefix("model-")
            .and_then(|name| name.strip_suffix(".safetensors"))
            .and_then(|numbers| numbers.split_once("-of-"))
        else {
            return false;
        };

        let (Ok(index), Ok(count)) = (index.parse::<usize>(), count.parse::<usize>()) else { return false };
        (1..=count).contains(&index) && name == format!("model-{index:05}-of-{count:05}.safetensors")
    }

    /// Packs each writer's arrays independently, keeping the file order deterministic across participants.
    fn shards(
        &self,
        specifications: &[ArraySpecification],
        owners: &[usize],
        count: usize,
    ) -> Result<(Vec<SafetensorsShard>, u64), CheckpointError> {
        if self.shard_byte_size == 0 {
            return Err(CheckpointError::InvalidArgument { message: "shard byte size must be positive".to_string() });
        }

        if owners.len() != specifications.len() || owners.iter().any(|&owner| owner >= count) {
            return Err(CheckpointError::InvalidArgument {
                message: "each array needs one participating writer".to_string(),
            });
        }

        let mut names = HashSet::with_capacity(specifications.len());
        let mut total_size = 0u64;
        let mut writers = (0..count).map(|_| Vec::<SafetensorsShard>::new()).collect::<Vec<_>>();
        for (index, (specification, &owner)) in specifications.iter().zip(owners).enumerate() {
            let name = specification.name();
            if name == METADATA_KEY || !names.insert(name) {
                return Err(CheckpointError::InvalidArray {
                    name: name.to_string(),
                    message: "array name is reserved or used more than once".to_string(),
                });
            }

            let (_, _, bytes) = array_layout(specification)?;
            total_size = total_size.checked_add(bytes).ok_or_else(|| CheckpointError::InvalidArgument {
                message: "the combined array byte count overflows `u64`".to_string(),
            })?;

            let files = &mut writers[owner];
            if files
                .last()
                .is_none_or(|file| file.bytes != 0 && bytes > self.shard_byte_size.saturating_sub(file.bytes))
            {
                files.push(SafetensorsShard { owner, arrays: Vec::new(), bytes: 0 });
            }

            let file = files.last_mut().unwrap();
            file.arrays.push((index, bytes));
            file.bytes += bytes;
        }

        Ok((writers.into_iter().flatten().collect(), total_size))
    }
}

impl Default for IndexedSafetensorsFormat {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl ArrayFormat for IndexedSafetensorsFormat {
    #[inline]
    fn name(&self) -> &'static str {
        "indexed-safetensors"
    }

    fn open(&self, directory: &FileSystemPath) -> Result<Box<dyn ArrayCheckpoint>, CheckpointError> {
        // Earlier versions also wrote an index for a single file, which then has a number.
        let index = directory.join(Self::INDEX_FILE_NAME);
        if index.exists()? {
            Ok(Box::new(IndexedSafetensorsCheckpoint::from_file_system_path(&index)?))
        } else {
            let file = directory.join(Self::SINGLE_FILE_NAME);
            Ok(Box::new(SafetensorsCheckpoint::from_file_system_path(&file)?))
        }
    }

    fn write<'o>(
        &self,
        directory: &FileSystemPath,
        specifications: &[ArraySpecification],
        produce: &mut dyn FnMut(usize) -> Result<Cow<'o, Array>, CheckpointError>,
    ) -> Result<(), CheckpointError> {
        self.write_assigned(
            directory,
            specifications,
            &vec![0; specifications.len()],
            &MultiprocessingOptions::default(),
            &mut |index, writer| {
                let array = produce(index)?;
                specifications[index].validate_array(&array)?;
                write_little_endian_bytes(directory.context(), &array, |_, bytes| {
                    writer.write_all(bytes).map_err(|error| CheckpointError::from_stream_error(directory, error))
                })
            },
        )
    }

    #[inline]
    fn distributed_write_key(&self) -> String {
        format!("{}:{}", self.name(), self.shard_byte_size)
    }

    #[inline]
    fn whole_array_writer(&self) -> Option<&dyn WholeArrayWriter> {
        Some(self)
    }

    fn write_from_checkpoint(
        &self,
        directory: &FileSystemPath,
        checkpoint: &dyn ArrayCheckpoint,
        chunk_byte_size: usize,
        multiprocessing: &MultiprocessingOptions,
    ) -> Result<(), CheckpointError> {
        // Reject a missing barrier before attempting to share the result of the index write.
        multiprocessing.validate_barrier()?;
        let arrays = checkpoint.arrays();
        let specifications = arrays.iter().map(ArraySpecification::from).collect::<Vec<_>>();
        let count = if multiprocessing.is_shared() { multiprocessing.participant_count() } else { 1 };

        // The first writer can include empty arrays in its headers without taking a turn from a payload.
        let mut writers = (0..count).cycle();
        let owners = arrays
            .iter()
            .map(|array| if array.byte_count() == 0 { 0 } else { writers.next().unwrap() })
            .collect::<Vec<_>>();
        let written =
            self.write_assigned(directory, &specifications, &owners, multiprocessing, &mut |index, writer| {
                let array = &arrays[index];
                array.validate_byte_range()?;
                read_array_range(
                    directory.context(),
                    checkpoint,
                    array,
                    0..array.byte_count(),
                    chunk_byte_size,
                    |_, bytes| {
                        writer.write_all(bytes).map_err(|error| CheckpointError::from_stream_error(directory, error))
                    },
                )
            });

        // XLA coordinates the final result itself. A standalone copy also needs to propagate an index write failure.
        multiprocessing.agree(&format!("safetensors_index:{directory}"), written, directory.context().recorder())
    }
}

impl WholeArrayWriter for IndexedSafetensorsFormat {
    fn write_assigned(
        &self,
        directory: &FileSystemPath,
        specifications: &[ArraySpecification],
        owners: &[usize],
        multiprocessing: &MultiprocessingOptions,
        stream: &mut dyn FnMut(usize, &mut dyn Write) -> Result<(), CheckpointError>,
    ) -> Result<(), CheckpointError> {
        /// Counts bytes accepted for one array so a short or long stream cannot shift the next array in the file.
        struct ArrayWriter<'o> {
            /// Shared destination for all arrays in this shard.
            writer: &'o mut dyn Write,

            /// File to identify in errors. The callback knows only the checkpoint directory.
            path: &'o FileSystemPath,

            /// Bytes accepted since the start of this array, including partial writes.
            bytes: u64,
        }

        impl ArrayWriter<'_> {
            /// Identifies the shard while preserving the error kind so `write_all` can retry interrupted writes.
            fn error(&self, error: io::Error) -> io::Error {
                io::Error::new(error.kind(), CheckpointError::from_stream_error(self.path, error))
            }
        }

        impl Write for ArrayWriter<'_> {
            fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
                let count = self.writer.write(bytes).map_err(|error| self.error(error))?;
                self.bytes += count as u64;
                Ok(count)
            }

            fn flush(&mut self) -> io::Result<()> {
                self.writer.flush().map_err(|error| self.error(error))
            }
        }

        multiprocessing.validate_barrier()?;
        let context = directory.context();
        let (participant, count) = if multiprocessing.is_shared() {
            (multiprocessing.participant_index(), multiprocessing.participant_count())
        } else {
            (0, 1)
        };

        let written = (|| {
            let (shards, total_size) = self.shards(specifications, owners, count)?;
            let is_single = shards.len() == 1;

            // Some versions of `transformers` reject files that do not name a framework.
            let metadata = BTreeMap::from([("format".to_string(), "pt".to_string())]);

            let mut weight_map = BTreeMap::new();
            for (index, shard) in shards.iter().enumerate() {
                context.validate_not_canceled()?;

                let name = if is_single {
                    Self::SINGLE_FILE_NAME.to_string()
                } else {
                    format!("model-{:05}-of-{:05}.safetensors", index + 1, shards.len())
                };

                if !is_single && multiprocessing.is_primary() {
                    for &(array, _) in &shard.arrays {
                        weight_map.insert(specifications[array].name().to_string(), name.clone());
                    }
                }

                if shard.owner != participant {
                    continue;
                }

                let path = directory.join(name);
                let mut writer = path.writer()?;

                let header = shard.arrays.iter().map(|&(array, _)| &specifications[array]);
                write_header(context, &path, &mut writer, header, &metadata)?;

                for &(array, expected) in &shard.arrays {
                    context.validate_not_canceled()?;
                    let mut output = ArrayWriter { writer: &mut writer, path: &path, bytes: 0 };
                    stream(array, &mut output)?;
                    if output.bytes != expected {
                        return Err(CheckpointError::InvalidArray {
                            name: specifications[array].name().to_string(),
                            message: format!("expected to write {expected} bytes but received {}", output.bytes),
                        });
                    }
                }

                writer.finish()?;
            }

            let metadata = IndexMetadata { total_size: Some(total_size) };
            Ok((!is_single).then_some(SafetensorsIndex { metadata, weight_map }))
        })();

        let index = multiprocessing.agree(&format!("safetensors_files:{directory}"), written, context.recorder())?;
        if multiprocessing.is_primary()
            && let Some(index) = index
        {
            index.write(&directory.join(Self::INDEX_FILE_NAME))?;
        }

        Ok(())
    }
}

/// The writer, array indices and payload size of one file in an [`IndexedSafetensorsFormat`] checkpoint.
struct SafetensorsShard {
    /// Position in the selected participants.
    owner: usize,

    /// Specification index and expected byte count of each array in file order.
    arrays: Vec<(usize, u64)>,

    /// Unpadded payload size.
    bytes: u64,
}

/// Specifies how a [`SafetensorsCheckpoint`] reads array bytes after validating the header.
#[derive(Debug)]
enum SafetensorsReader<R> {
    /// Reads ranges through a [`FileSystemPath`] using explicit file offsets, so callers do not share a cursor.
    Path(FileSystemPath),

    /// Reads a local file at explicit offsets without moving its cursor or reopening the path.
    #[cfg(unix)]
    File(File),

    /// Locks the reader for each batch so another thread cannot move the cursor between a seek and its read.
    Cursor(Mutex<R>),
}

/// Description of one array in a safetensors header.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct HeaderEntry {
    /// Data type tag (e.g., `BF16`).
    #[serde(rename = "dtype")]
    data_type: String,

    /// Extent of each dimension in order.
    shape: Vec<usize>,

    /// Start and exclusive end of the byte range relative to the start of the data section.
    data_offsets: [u64; 2],
}

/// Parsed header before the reader sorts descriptors by data offset.
struct Header {
    /// Free-form string metadata stored under the reserved `__metadata__` key.
    metadata: BTreeMap<String, String>,

    /// Names and descriptors in the order they appear in the JSON object.
    arrays: Vec<(String, HeaderEntry)>,
}

impl<'de> Deserialize<'de> for Header {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        /// Rejects duplicate top-level keys, including `__metadata__`. Deserializing directly into a map would silently
        /// keep the last value for each key.
        struct HeaderVisitor;

        impl<'de> Visitor<'de> for HeaderVisitor {
            type Value = Header;

            fn expecting(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a JSON object that maps array names to their descriptions")
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Header, A::Error> {
                let mut metadata = None;
                let mut arrays = Vec::new();
                let mut names = HashSet::new();

                while let Some(name) = map.next_key::<String>()? {
                    if !names.insert(name.clone()) {
                        return Err(A::Error::custom(format!("array name `{name}` appears more than once")));
                    }
                    if name == METADATA_KEY {
                        metadata = map.next_value::<Option<BTreeMap<String, String>>>()?;
                    } else {
                        arrays.push((name, map.next_value::<HeaderEntry>()?));
                    }
                }
                Ok(Header { metadata: metadata.unwrap_or_default(), arrays })
            }
        }

        deserializer.deserialize_map(HeaderVisitor)
    }
}

/// A [Hugging Face index](https://huggingface.co/docs/transformers/en/models#sharded-checkpoints)
/// for a set of safetensors shards.
#[derive(Deserialize, Serialize)]
struct SafetensorsIndex {
    /// Information about the checkpoint as a whole. If omitted, Ryft skips the total size check.
    #[serde(default)]
    metadata: IndexMetadata,

    /// Maps each array name to a shard file in the index's directory. Each array must appear exactly once.
    #[serde(deserialize_with = "deserialize_weight_map")]
    weight_map: BTreeMap<String, String>,
}

impl SafetensorsIndex {
    /// Applies the reader's index size limit before publishing the file.
    fn write(&self, path: &FileSystemPath) -> Result<(), CheckpointError> {
        let bytes = serde_json::to_vec_pretty(self)
            .map_err(|error| CheckpointError::InvalidFile { path: path.to_string(), message: error.to_string() })?;
        if bytes.len() as u64 > MAXIMUM_JSON_BYTE_COUNT {
            return Err(CheckpointError::InvalidFile {
                path: path.to_string(),
                message: format!(
                    "index size {} exceeds the maximum supported size {}",
                    bytes.len(),
                    MAXIMUM_JSON_BYTE_COUNT,
                ),
            });
        }
        Ok(path.write(&bytes)?)
    }
}

/// Metadata that Ryft checks against the shard headers. Ryft ignores unrelated fields such as parameter counts.
#[derive(Default, Serialize, Deserialize)]
struct IndexMetadata {
    /// Expected size of the array data across all shards in bytes, excluding headers and their length prefixes.
    total_size: Option<u64>,
}

/// Writes one process's shards into their assigned ranges of the shared safetensors file.
struct SafetensorsShardWriter {
    /// Shared path from which peers read the header length.
    path: FileSystemPath,

    /// Writer with its own cursor.
    writer: Box<dyn SeekableFileWriter>,

    /// File offset of the data section. The primary knows it when it writes the header. Peers cache it on their first
    /// write.
    data_offset: Option<u64>,

    /// Range of each array relative to the data section, in specification order.
    ranges: Vec<Range<u64>>,
}

impl ShardWriter for SafetensorsShardWriter {
    fn write_at(&mut self, index: usize, offset: u64, bytes: &[u8]) -> Result<(), CheckpointError> {
        self.path.context().validate_not_canceled()?;

        validate_shard_write(index, offset, bytes, self.ranges.get(index).map(|range| range.end - range.start))?;

        // A peer can open its writer before the primary writes the header. By the first write, preparation has finished
        // and the eight-byte length field is enough to find the data without parsing the JSON.
        let data_offset = if let Some(offset) = self.data_offset {
            offset
        } else {
            let mut length = [0; 8];
            self.path.read_range_into(0, &mut length)?;
            let length = u64::from_le_bytes(length);
            validate_header_size(length)?;
            *self.data_offset.insert(8 + length)
        };

        let position = data_offset.checked_add(self.ranges[index].start + offset).ok_or_else(|| {
            CheckpointError::InvalidArgument { message: "safetensors file offset overflows".to_string() }
        })?;

        self.writer
            .seek(SeekFrom::Start(position))
            .and_then(|_| self.writer.write_all(bytes))
            .map_err(|error| CheckpointError::from_io_error(self.path.path(), error))
    }

    #[inline]
    fn finish(self: Box<Self>) -> Result<(), CheckpointError> {
        Ok(self.writer.finish()?)
    }
}

/// Reads the assignment of each array to a shard without losing duplicate names to map insertion.
fn deserialize_weight_map<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<BTreeMap<String, String>, D::Error> {
    /// Enforces unique ownership even when both entries specify the same file.
    struct WeightMapVisitor;

    impl<'de> Visitor<'de> for WeightMapVisitor {
        type Value = BTreeMap<String, String>;

        fn expecting(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
            formatter.write_str("a JSON object that maps array names to shard file names")
        }

        fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
            let mut files = BTreeMap::new();
            while let Some(name) = map.next_key::<String>()? {
                if files.contains_key(&name) {
                    return Err(A::Error::custom(format!("array name `{name}` appears more than once")));
                }
                files.insert(name, map.next_value()?);
            }
            Ok(files)
        }
    }

    deserializer.deserialize_map(WeightMapVisitor)
}

/// Streams one file in specification order, using the checkpoint's memory limits when called by [`SafetensorsFormat`].
fn write_arrays<'o>(
    context: &TransferContext,
    destination: impl Display,
    writer: &mut dyn Write,
    specifications: &[ArraySpecification],
    metadata: &BTreeMap<String, String>,
    produce: &mut dyn FnMut(usize) -> Result<Cow<'o, Array>, CheckpointError>,
) -> Result<(), CheckpointError> {
    write_header(context, &destination, writer, specifications, metadata)?;

    for (index, specification) in specifications.iter().enumerate() {
        context.validate_not_canceled()?;
        let array = produce(index)?;
        specification.validate_array(&array)?;
        write_little_endian_bytes(context, &array, |_, bytes| {
            writer.write_all(bytes).map_err(|error| CheckpointError::from_stream_error(&destination, error))
        })?;
    }

    writer.flush().map_err(|error| CheckpointError::from_stream_error(&destination, error))
}

/// Resolves the on-disk tag, static shape and payload size for planning and header construction.
fn array_layout(specification: &ArraySpecification) -> Result<(&'static str, Vec<usize>, u64), CheckpointError> {
    let (name, array_type) = (specification.name(), specification.r#type());
    let data_type = array_type.data_type();
    let tag = data_type_tag(data_type).ok_or_else(|| CheckpointError::InvalidArray {
        name: name.to_string(),
        message: format!("data type `{data_type}` has no safetensors data type tag"),
    })?;

    let shape = array_type.static_dimensions().ok_or_else(|| CheckpointError::InvalidArray {
        name: name.to_string(),
        message: format!("type `{array_type}` does not have a static shape"),
    })?;

    let bytes = array_byte_count(data_type, &shape).ok_or_else(|| CheckpointError::InvalidArray {
        name: name.to_string(),
        message: "byte count overflows".to_string(),
    })?;

    Ok((tag, shape, bytes))
}

/// Checks the specifications and padded header size before writing the length and JSON. Returns the file offset of the
/// data section.
fn write_header<'o>(
    context: &TransferContext,
    destination: impl Display,
    writer: &mut dyn Write,
    specifications: impl IntoIterator<Item = &'o ArraySpecification>,
    metadata: &BTreeMap<String, String>,
) -> Result<u64, CheckpointError> {
    let mut header = serde_json::Map::new();
    if !metadata.is_empty() {
        header.insert(METADATA_KEY.to_string(), serde_json::json!(metadata));
    }

    // The specifications determine every offset, so even a non-seekable writer can emit the header before producing the
    // first array.
    let mut offset = 0u64;
    for specification in specifications {
        context.validate_not_canceled()?;
        let name = specification.name();
        let (tag, shape, bytes) = array_layout(specification)?;
        if name == METADATA_KEY || header.contains_key(name) {
            return Err(CheckpointError::InvalidArray {
                name: name.to_string(),
                message: "array name is reserved or used more than once".to_string(),
            });
        }
        let end = offset.checked_add(bytes).ok_or_else(|| CheckpointError::InvalidArray {
            name: name.to_string(),
            message: "byte count overflows".to_string(),
        })?;

        header.insert(
            name.to_string(),
            serde_json::json!({ "dtype": tag, "shape": shape, "data_offsets": [offset, end] }),
        );

        offset = end;
    }

    // Pad the JSON with spaces so the first array starts on an eight-byte boundary.
    let mut header_bytes = serde_json::to_vec(&header).unwrap();
    let header_byte_count = header_bytes.len().next_multiple_of(8);
    validate_header_size(header_byte_count as u64)?;
    header_bytes.resize(header_byte_count, b' ');

    writer
        .write_all(&(header_bytes.len() as u64).to_le_bytes())
        .and_then(|_| writer.write_all(&header_bytes))
        .map_err(|error| CheckpointError::from_stream_error(&destination, error))?;

    Ok(8 + header_byte_count as u64)
}

/// Applies the same limit to the padded header on read and write so the reader can open files we produce.
fn validate_header_size(header_byte_count: u64) -> Result<(), CheckpointError> {
    if header_byte_count > MAXIMUM_JSON_BYTE_COUNT {
        return Err(CheckpointError::InvalidHeader {
            message: format!(
                "header size {header_byte_count} exceeds the maximum supported size {MAXIMUM_JSON_BYTE_COUNT}",
            ),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;
    use std::sync::Arc;
    use std::thread;
    use std::time::Duration;

    #[cfg(feature = "object-store")]
    use std::sync::mpsc::sync_channel;

    use pretty_assertions::assert_eq;
    use serde_json::{Value, json};

    #[cfg(feature = "object-store")]
    use object_store::memory::InMemory;

    use ryft_core::{ArrayType, DataType, MemoryLimits, ProgramError, TypeError, f4e2m1fn};

    #[cfg(feature = "object-store")]
    use ryft_core::{MemoryBudget, ObjectStoreFileSystem};

    use crate::LocalProcessBarrier;
    use crate::arrays::tests::test_checkpoint;
    use crate::tests::RecordingFileSystem;

    #[cfg(feature = "object-store")]
    use crate::CheckpointOperation;
    #[cfg(feature = "object-store")]
    use crate::statistics::StatisticsReporter;
    #[cfg(feature = "object-store")]
    use crate::tests::test_object_store_root;

    use super::*;

    /// Builds a file from arbitrary JSON and data bytes so tests can exercise layouts the writer would reject.
    fn file_bytes(header: &str, data: &[u8]) -> Vec<u8> {
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header.as_bytes());
        bytes.extend_from_slice(data);
        bytes
    }

    /// Checks which descriptor fails when a header contains invalid types or ranges.
    fn check_invalid_array(header: &str, data: &[u8], expected: &str) {
        let reader = Cursor::new(file_bytes(header, data));
        assert!(matches!(
            SafetensorsCheckpoint::from_reader(reader, "memory"),
            Err(CheckpointError::InvalidArray { name, message }) if name == "a" && message == expected,
        ));
    }

    /// Checks the gathered bytes and returns the data request count, transferred bytes and peak scratch space.
    #[cfg(feature = "object-store")]
    fn measure_remote_read(
        maximum_extra_read_bytes: usize,
        read_budget: usize,
        mut ranges: impl Iterator<Item = Range<u64>>,
        expected: &[u8],
    ) -> (u64, u64, usize) {
        let filesystem = ObjectStoreFileSystem::new(Arc::new(InMemory::new()))
            .unwrap()
            .with_maximum_extra_read_bytes(maximum_extra_read_bytes);
        let path = FileSystemPath::new(Arc::new(filesystem), "model.safetensors");
        let header = r#"{"a":{"dtype":"U8","shape":[16],"data_offsets":[0,16]}}"#;
        path.write(&file_bytes(header, b"0123456789abcdef")).unwrap();

        let (sender, receiver) = sync_channel(1);
        let statistics = StatisticsReporter::new(move |report| sender.send(report).unwrap());
        let limits = MemoryLimits::new().with_read_bytes(read_budget);
        let mut bytes = vec![0; expected.len()];
        let offset = statistics
            .measure(CheckpointOperation::Load, None, &limits, |context| {
                let checkpoint = SafetensorsCheckpoint::from_file_system_path(&path.with_context(context))?;
                checkpoint.read_ranges_into("a", &mut ranges, &mut bytes)?;
                assert_eq!(MemoryBudget::Read.limit(context), read_budget);
                Ok(checkpoint.data_offset())
            })
            .unwrap();
        assert_eq!(bytes, expected);

        // Opening the file reads the header length and then the JSON.
        let report = receiver.try_recv().unwrap();
        (report.read_requests() - 2, report.bytes_read() - offset, report.peak_reserved_bytes())
    }

    #[test]
    fn test_safetensors_checkpoint_open() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("model.safetensors");
        let arrays = vec![("weights".to_string(), Array::vector(vec![1.5f32, -2.0]).unwrap())];
        write_safetensors(File::create(&path).unwrap(), &arrays, &BTreeMap::new()).unwrap();

        let checkpoint = SafetensorsCheckpoint::open(&path).unwrap();
        assert_eq!(checkpoint.source(), path.display().to_string());
        assert_eq!(checkpoint.metadata(), &BTreeMap::new());
        assert_eq!(checkpoint.read("weights").as_ref(), Ok(&arrays[0].1));

        // A local read must keep using the open file even after another file takes its name.
        #[cfg(unix)]
        {
            std::fs::rename(&path, directory.path().join("renamed.safetensors")).unwrap();
            std::fs::write(&path, []).unwrap();
            let mut bytes = [0; 4];
            checkpoint.read_ranges_into("weights", &mut [6..8, 2..4].into_iter(), &mut bytes).unwrap();
            assert_eq!(bytes, [0, 192, 192, 63]);
        }

        let missing = directory.path().join("missing.safetensors");
        assert!(matches!(
            SafetensorsCheckpoint::open(&missing),
            Err(CheckpointError::FileSystem(FileSystemError::Io { path, .. })) if path == missing.display().to_string(),
        ));
    }

    #[test]
    fn test_safetensors_checkpoint_from_file_system_path() {
        let directory = tempfile::tempdir().unwrap();
        let filesystem = Arc::new(RecordingFileSystem::default());
        let file = directory.path().join("model.safetensors");
        let path = FileSystemPath::new(filesystem.clone(), &file);
        let header = r#"{"weights":{"dtype":"U8","shape":[4],"data_offsets":[0,4]}}"#;
        let start = 8 + header.len() as u64;
        path.write(&file_bytes(header, &[1, 2, 3, 4])).unwrap();

        // Opening stops at the end of the header. A partial read needs just one request for the selected bytes.
        let checkpoint = SafetensorsCheckpoint::from_file_system_path(&path).unwrap();
        assert_eq!(checkpoint.source(), path.to_string());
        assert_eq!(filesystem.take_reads(), vec![(file.clone(), 0..8), (file.clone(), 8..start)]);
        assert_eq!(checkpoint.read_bytes("weights", 1..3), Ok(vec![2, 3]));
        assert_eq!(filesystem.take_reads(), vec![(file, start + 1..start + 3)]);

        let missing = path.join("missing");
        assert!(matches!(
            SafetensorsCheckpoint::from_file_system_path(&missing),
            Err(CheckpointError::FileSystem(FileSystemError::Io { path, .. })) if path == missing.to_string(),
        ));
    }

    #[test]
    fn test_safetensors_checkpoint_from_reader() {
        let header = concat!(
            r#"{"b":{"dtype":"F32","shape":[1],"data_offsets":[2,6]},"#,
            r#""z":{"dtype":"U8","shape":[0],"data_offsets":[2,2]},"#,
            r#""y":{"dtype":"U8","shape":[0],"data_offsets":[2,2]},"#,
            r#""a":{"dtype":"U8","shape":[2],"data_offsets":[0,2]},"__metadata__":{"format":"pt"}}"#,
        );
        let mut reader = Cursor::new(file_bytes(header, &[1, 2, 0, 0, 128, 63]));
        reader.set_position(3);
        let checkpoint = SafetensorsCheckpoint::from_reader(reader, "memory").unwrap();

        assert_eq!(checkpoint.source(), "memory");
        assert_eq!(checkpoint.data_offset(), 8 + header.len() as u64);
        assert_eq!(checkpoint.metadata(), &BTreeMap::from([("format".to_string(), "pt".to_string())]));

        // Empty arrays at the same offset precede the non-empty array and sort by name.
        assert_eq!(
            checkpoint.arrays(),
            &[
                ArrayDescriptor::new("a", DataType::U8, [2], 0..2),
                ArrayDescriptor::new("y", DataType::U8, [0], 2..2),
                ArrayDescriptor::new("z", DataType::U8, [0], 2..2),
                ArrayDescriptor::new("b", DataType::F32, [1], 2..6),
            ],
        );
        assert_eq!(checkpoint.array("b"), Some(&ArrayDescriptor::new("b", DataType::F32, [1], 2..6)));
        assert_eq!(checkpoint.array("c"), None);

        assert_eq!(checkpoint.read("a"), Ok(Array::vector(vec![1u8, 2]).unwrap()));
        assert_eq!(checkpoint.read("y"), Ok(Array::vector::<u8>(vec![]).unwrap()));
        assert_eq!(checkpoint.read("b"), Ok(Array::vector(vec![1.0f32]).unwrap()));
    }

    #[test]
    fn test_safetensors_checkpoint_from_reader_invalid_header() {
        // Reject invalid lengths before trying to parse the header.
        assert!(matches!(
            SafetensorsCheckpoint::from_reader(Cursor::new([0; 7]), "memory"),
            Err(CheckpointError::InvalidHeader { message })
                if message == "file holds 7 bytes, which is fewer than the 8 bytes of the header size",
        ));
        assert!(matches!(
            SafetensorsCheckpoint::from_reader(Cursor::new(200_000_000u64.to_le_bytes()), "memory"),
            Err(CheckpointError::InvalidHeader { message })
                if message == "header size 200000000 exceeds the maximum supported size 100000000",
        ));
        assert!(matches!(
            SafetensorsCheckpoint::from_reader(Cursor::new(&file_bytes("{}", &[])[..9]), "memory"),
            Err(CheckpointError::InvalidHeader { message })
                if message == "header size 2 exceeds the 1 bytes that follow the header size",
        ));

        // The header must be an object with unique array names and known descriptor fields.
        assert!(matches!(
            SafetensorsCheckpoint::from_reader(Cursor::new(file_bytes("[]", &[])), "memory"),
            Err(CheckpointError::InvalidHeader { message })
                if message.starts_with("invalid type: sequence, expected a JSON object that maps array names"),
        ));
        let bytes = file_bytes(
            concat!(
                r#"{"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},"#,
                r#""a":{"dtype":"U8","shape":[1],"data_offsets":[1,2]}}"#,
            ),
            &[0, 0],
        );
        assert!(matches!(
            SafetensorsCheckpoint::from_reader(Cursor::new(bytes), "memory"),
            Err(CheckpointError::InvalidHeader { message })
                if message.starts_with("array name `a` appears more than once"),
        ));
        let bytes = file_bytes(r#"{"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1],"extra":1}}"#, &[0]);
        assert!(matches!(
            SafetensorsCheckpoint::from_reader(Cursor::new(bytes), "memory"),
            Err(CheckpointError::InvalidHeader { message }) if message.starts_with("unknown field `extra`"),
        ));

        // Every byte after the header must belong to an array.
        let bytes = file_bytes(r#"{"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#, &[0, 0]);
        assert!(matches!(
            SafetensorsCheckpoint::from_reader(Cursor::new(bytes), "memory"),
            Err(CheckpointError::InvalidHeader { message })
                if message == "arrays cover 1 bytes but the data section holds 2 bytes",
        ));
    }

    #[test]
    fn test_safetensors_checkpoint_from_reader_invalid_array() {
        check_invalid_array(
            r#"{"a":{"dtype":"F4","shape":[1],"data_offsets":[0,1]}}"#,
            &[0],
            "unsupported data type tag `F4`",
        );
        check_invalid_array(
            r#"{"a":{"dtype":"U8","shape":[1],"data_offsets":[1,0]}}"#,
            &[0],
            "byte range 1..0 ends before it starts",
        );
        check_invalid_array(
            r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,4]}}"#,
            &[0; 4],
            "byte range 0..4 holds 4 bytes but `f32` elements of shape [2] occupy 8 bytes",
        );

        // Individually valid ranges can still overlap or leave a gap.
        check_invalid_array(
            concat!(
                r#"{"a":{"dtype":"U8","shape":[2],"data_offsets":[1,3]},"#,
                r#""b":{"dtype":"U8","shape":[2],"data_offsets":[0,2]}}"#,
            ),
            &[0; 3],
            "byte range 1..3 overlaps the preceding array, which ends at 2",
        );
        check_invalid_array(
            concat!(
                r#"{"a":{"dtype":"U8","shape":[1],"data_offsets":[2,3]},"#,
                r#""b":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#,
            ),
            &[0; 3],
            "byte range 2..3 leaves a gap after the preceding array, which ends at 1",
        );
    }

    #[test]
    fn test_safetensors_checkpoint_read_bytes() {
        let checkpoint = test_checkpoint();
        assert_eq!(checkpoint.read_bytes("stack", 4..12), Ok([1.0f32.to_le_bytes(), 2.0f32.to_le_bytes()].concat()));
        assert_eq!(checkpoint.read_bytes("stack", 24..24), Ok(Vec::new()));

        assert_eq!(
            checkpoint.read_bytes("stack", 20..28),
            Err(CheckpointError::InvalidArray {
                name: "stack".to_string(),
                message: "byte range 20..28 is not within the 24 bytes of the array".to_string(),
            }),
        );
        assert_eq!(
            checkpoint.read_bytes("missing", 0..1),
            Err(CheckpointError::UnknownArray { name: "missing".to_string() }),
        );
    }

    #[test]
    fn test_safetensors_checkpoint_read_ranges_into() {
        let directory = tempfile::tempdir().unwrap();
        let filesystem = Arc::new(RecordingFileSystem::default());
        let file = directory.path().join("model.safetensors");
        let path = FileSystemPath::new(filesystem.clone(), &file);
        let header = concat!(
            r#"{"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},"#,
            r#""b":{"dtype":"U8","shape":[2,3],"data_offsets":[1,7]}}"#,
        );
        path.write(&file_bytes(header, b"0123456")).unwrap();
        let checkpoint = SafetensorsCheckpoint::from_file_system_path(&path).unwrap();
        filesystem.take_reads();

        let start = checkpoint.data_offset() + 1;
        let mut bytes = [0; 5];
        // Only the file offsets need to be `Send`. Erase that bound from the array iterator.
        let ranges: &mut dyn Iterator<Item = Range<u64>> = &mut [3..4, 4..5, 6..6, 0..2, 1..2].into_iter();
        assert_eq!(checkpoint.read_ranges_into("b", ranges, &mut bytes), Ok(()));
        assert_eq!(&bytes, b"45122");
        assert_eq!(
            filesystem.take_reads(),
            vec![(file.clone(), start + 3..start + 5), (file.clone(), start..start + 2), (file, start + 1..start + 2)],
        );

        // A range that fits the file can still cross into the next array.
        assert_eq!(
            checkpoint.read_ranges_into("a", &mut std::iter::once(0..2), &mut [0; 2]),
            Err(CheckpointError::InvalidArray {
                name: "a".to_string(),
                message: "byte range 0..2 is not within the 1 bytes of the array".to_string(),
            }),
        );
        assert_eq!(
            checkpoint.read_ranges_into("missing", &mut std::iter::empty(), &mut []),
            Err(CheckpointError::UnknownArray { name: "missing".to_string() }),
        );
        assert_eq!(filesystem.take_reads(), vec![]);
    }

    #[cfg(feature = "object-store")]
    #[test]
    fn test_safetensors_checkpoint_read_ranges_into_nearby() {
        // The first two gaps cost three bytes together. The last range goes backwards and must keep its position.
        let ranges = [0..2, 4..6, 7..8, 8..9, 13..14, 3..5];
        let expected = b"014578d34";
        assert_eq!(measure_remote_read(0, 12, ranges.clone().into_iter(), expected), (5, 9, 0));
        assert_eq!(measure_remote_read(3, 12, ranges.clone().into_iter(), expected), (3, 12, 12));

        // A tighter read budget limits the gaps further or falls back to reading directly into the destination.
        assert_eq!(measure_remote_read(3, 11, ranges.clone().into_iter(), expected), (4, 11, 11));
        assert_eq!(measure_remote_read(3, 9, ranges.into_iter(), expected), (5, 9, 0));

        // The second batch of ranges cannot spend the first batch's allowance again. Each batch holds 256 ranges.
        let count = 258;
        let ranges = [0..1, 2..3].into_iter().cycle().take(count);
        let expected = b"02".repeat(count / 2);
        assert_eq!(measure_remote_read(1, 512, ranges, &expected), (257, 259, 257));
    }

    #[test]
    fn test_safetensors_checkpoint_read_ranges_into_cursor() {
        let checkpoint = test_checkpoint();
        // Cross the batch boundary with a partial final batch and read the same scalar multiple times.
        let mut bytes = [0; 257];
        let mut ranges = std::iter::repeat_n(0..1, bytes.len());
        assert_eq!(checkpoint.read_ranges_into("scalar", &mut ranges, &mut bytes), Ok(()));
        assert_eq!(bytes, [7; 257]);

        let mismatch = Err(CheckpointError::InvalidArgument {
            message: "the byte ranges must exactly fill the destination".to_string(),
        });
        assert_eq!(checkpoint.read_ranges_into("stack", &mut [8..12, 4..8].into_iter(), &mut [0; 7]), mismatch);
        assert_eq!(checkpoint.read_ranges_into("stack", &mut [8..12, 4..8].into_iter(), &mut [0; 9]), mismatch);
    }

    #[test]
    fn test_indexed_safetensors_checkpoint_open() {
        let temporary = tempfile::tempdir().unwrap();
        let directory = FileSystemPath::local(temporary.path());
        let index = directory.join("model.safetensors.index.json");
        index.write(br#"{"weight_map":{"a":"second","b":"first","empty":"second"}}"#).unwrap();
        let header = r#"{"b":{"dtype":"U8","shape":[2],"data_offsets":[0,2]}}"#;
        directory.join("first").write(&file_bytes(header, b"01")).unwrap();
        let header = concat!(
            r#"{"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},"#,
            r#""empty":{"dtype":"U8","shape":[0],"data_offsets":[0,0]}}"#,
        );
        directory.join("second").write(&file_bytes(header, b"2")).unwrap();

        // Neither array name order nor index order determines the virtual byte ranges.
        let checkpoint = IndexedSafetensorsCheckpoint::open(index.path()).unwrap();
        assert_eq!(
            checkpoint.arrays(),
            &[
                ArrayDescriptor::new("b", DataType::U8, [2], 0..2),
                ArrayDescriptor::new("empty", DataType::U8, [0], 2..2),
                ArrayDescriptor::new("a", DataType::U8, [1], 2..3),
            ],
        );
        assert_eq!(checkpoint.array("a"), Some(&checkpoint.arrays()[2]));
        assert_eq!(checkpoint.read_bytes("b", 0..2), Ok(b"01".to_vec()));
        assert_eq!(checkpoint.read_bytes("empty", 0..0), Ok(vec![]));
        assert_eq!(checkpoint.read_bytes("a", 0..1), Ok(b"2".to_vec()));
        assert_eq!(
            checkpoint.read_bytes("a", 0..2),
            Err(CheckpointError::InvalidArray {
                name: "a".to_string(),
                message: "byte range 0..2 is not within the 1 bytes of the array".to_string(),
            }),
        );
        assert_eq!(
            checkpoint.read_bytes("unknown", 0..0),
            Err(CheckpointError::UnknownArray { name: "unknown".to_string() }),
        );
    }

    #[test]
    fn test_indexed_safetensors_checkpoint_from_file_system_path() {
        let temporary = tempfile::tempdir().unwrap();
        let filesystem = Arc::new(RecordingFileSystem::default());
        let directory = FileSystemPath::new(filesystem.clone(), temporary.path());
        let index = directory.join("model.safetensors.index.json");
        let first = directory.join("first");
        let second = directory.join("second");
        let mapping = br#"{"metadata":{"total_size":6},"weight_map":{"a":"first","b":"second"}}"#;
        index.write(mapping).unwrap();
        let header = r#"{"a":{"dtype":"U8","shape":[2],"data_offsets":[0,2]}}"#;
        let first_start = 8 + header.len() as u64;
        first.write(&file_bytes(header, b"01")).unwrap();
        let header = r#"{"b":{"dtype":"U8","shape":[2,2],"data_offsets":[0,4]}}"#;
        let second_start = 8 + header.len() as u64;
        second.write(&file_bytes(header, b"2345")).unwrap();

        let checkpoint = IndexedSafetensorsCheckpoint::from_file_system_path(&index).unwrap();
        assert_eq!(
            filesystem.take_reads(),
            vec![
                (index.path().to_path_buf(), 0..mapping.len() as u64),
                (first.path().to_path_buf(), 0..8),
                (first.path().to_path_buf(), 8..first_start),
                (second.path().to_path_buf(), 0..8),
                (second.path().to_path_buf(), 8..second_start),
            ],
        );

        // Only the second file supplies the selected row and column.
        assert_eq!(checkpoint.read_leading("b", 1..2), Ok(Array::matrix(1, 2, b"45".to_vec()).unwrap()));
        let mut bytes = [0; 2];
        assert_eq!(checkpoint.read_ranges_into("b", &mut [0..1, 2..3].into_iter(), &mut bytes), Ok(()));
        assert_eq!(&bytes, b"24");
        assert_eq!(
            filesystem.take_reads(),
            vec![
                (second.path().to_path_buf(), second_start + 2..second_start + 4),
                (second.path().to_path_buf(), second_start..second_start + 1),
                (second.path().to_path_buf(), second_start + 2..second_start + 3),
            ],
        );
    }

    #[test]
    fn test_indexed_safetensors_checkpoint_from_file_system_path_invalid_index() {
        let temporary = tempfile::tempdir().unwrap();
        let directory = FileSystemPath::local(temporary.path());
        let index = directory.join("model.safetensors.index.json");
        index.write(br#"[{},{}]"#).unwrap();
        assert!(matches!(
            IndexedSafetensorsCheckpoint::from_file_system_path(&index),
            Err(CheckpointError::InvalidFile { path, message })
                if path == index.to_string() && message == "the safetensors index must be a JSON object",
        ));

        // Deserializing straight into a map would accept the second assignment and discard the first.
        index.write(br#"{"weight_map":{"a":"first","a":"second"}}"#).unwrap();
        assert!(matches!(
            IndexedSafetensorsCheckpoint::from_file_system_path(&index),
            Err(CheckpointError::InvalidFile { path, message })
                if path == index.to_string() && message.starts_with("array name `a` appears more than once"),
        ));

        index.write(br#"{"weight_map":{"a":"../other"}}"#).unwrap();
        assert!(matches!(
            IndexedSafetensorsCheckpoint::from_file_system_path(&index),
            Err(CheckpointError::InvalidFile { path, message })
                if path == index.to_string() && message == "expected a shard file name but got `../other`",
        ));

        index.write(br#"{"weight_map":{"a":"missing"}}"#).unwrap();
        assert!(matches!(
            IndexedSafetensorsCheckpoint::from_file_system_path(&index),
            Err(CheckpointError::FileSystem(FileSystemError::Io { path, .. }))
                if path == directory.join("missing").to_string(),
        ));
    }

    #[test]
    fn test_indexed_safetensors_checkpoint_from_file_system_path_inconsistent_shards() {
        let temporary = tempfile::tempdir().unwrap();
        let directory = FileSystemPath::local(temporary.path());
        let index = directory.join("model.safetensors.index.json");
        let header = r#"{"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#;
        directory.join("first").write(&file_bytes(header, &[1])).unwrap();
        directory.join("second").write(&file_bytes(header, &[2])).unwrap();

        // An extra copy on another shard violates the assignment even if the named shard holds the array.
        index.write(br#"{"weight_map":{"a":"first","b":"second"}}"#).unwrap();
        assert!(matches!(
            IndexedSafetensorsCheckpoint::from_file_system_path(&index),
            Err(CheckpointError::InvalidArray { name, message })
                if name == "a" && message == "the index does not assign this array to shard `second`",
        ));

        index.write(br#"{"weight_map":{"a":"first","b":"first"}}"#).unwrap();
        assert!(matches!(
            IndexedSafetensorsCheckpoint::from_file_system_path(&index),
            Err(CheckpointError::InvalidArray { name, message })
                if name == "b" && message == "the index assigns this array to shard `first` but it is missing",
        ));

        index.write(br#"{"metadata":{"total_size":2},"weight_map":{"a":"first"}}"#).unwrap();
        assert!(matches!(
            IndexedSafetensorsCheckpoint::from_file_system_path(&index),
            Err(CheckpointError::InvalidFile { path, message })
                if path == index.to_string() && message == "expected `total_size` to equal 1 but got 2",
        ));
    }

    #[test]
    fn test_indexed_safetensors_checkpoint_from_file_system_path_oversized_index() {
        let temporary = tempfile::tempdir().unwrap();
        let filesystem = Arc::new(RecordingFileSystem::default());
        let index = FileSystemPath::new(filesystem.clone(), temporary.path().join("model.safetensors.index.json"));
        File::create(index.path()).unwrap().set_len(MAXIMUM_JSON_BYTE_COUNT + 1).unwrap();
        assert!(matches!(
            IndexedSafetensorsCheckpoint::from_file_system_path(&index),
            Err(CheckpointError::InvalidFile { path, message })
                if path == index.to_string()
                    && message == "index size 100000001 exceeds the maximum supported size 100000000",
        ));
        assert_eq!(filesystem.take_reads(), vec![]);
    }

    #[test]
    fn test_write_safetensors() {
        let arrays = vec![
            ("b".to_string(), Array::vector(vec![1u8, 2, 3]).unwrap()),
            ("a".to_string(), Array::scalar(2.0f32).unwrap()),
        ];
        let metadata = BTreeMap::from([("format".to_string(), "jax".to_string())]);
        let mut bytes = Vec::new();
        write_safetensors(&mut bytes, &arrays, &metadata).unwrap();

        // Seven spaces extend the 137-byte JSON header to 144 bytes. The header keys sort alphabetically while the data
        // keeps the input order.
        let header = concat!(
            r#"{"__metadata__":{"format":"jax"},"a":{"data_offsets":[3,7],"dtype":"F32","shape":[]},"#,
            r#""b":{"data_offsets":[0,3],"dtype":"U8","shape":[3]}}"#,
            "       ",
        );
        assert_eq!(bytes, file_bytes(header, &[1, 2, 3, 0, 0, 0, 64]));

        let checkpoint = SafetensorsCheckpoint::from_reader(Cursor::new(bytes), "memory").unwrap();
        assert_eq!(checkpoint.metadata(), &metadata);
        assert_eq!(checkpoint.read("a"), Ok(arrays[1].1.clone()));
        assert_eq!(checkpoint.read("b"), Ok(arrays[0].1.clone()));
    }

    #[test]
    fn test_write_safetensors_mxfp8_scales() {
        let scales = Array::new(ArrayType::new_static(DataType::F8E8M0FNU, [3]), vec![0, 127, 254]).unwrap();
        let mut bytes = Vec::new();
        write_safetensors(&mut bytes, &[("scales".to_string(), scales.clone())], &BTreeMap::new()).unwrap();
        let header = r#"{"scales":{"data_offsets":[0,3],"dtype":"F8_E8M0","shape":[3]}} "#;
        assert_eq!(bytes, file_bytes(header, &[0, 127, 254]));

        // The reference writer puts the data type first in each header entry.
        let header = r#"{"scales":{"dtype":"F8_E8M0","shape":[3],"data_offsets":[0,3]}} "#;
        let source = Cursor::new(file_bytes(header, &[0, 127, 254]));
        let checkpoint = SafetensorsCheckpoint::from_reader(source, "memory").unwrap();
        assert_eq!(checkpoint.read("scales"), Ok(scales));
    }

    #[test]
    fn test_write_safetensors_invalid_array() {
        let scalar = Array::scalar(1u8).unwrap();
        let duplicates = [("a".to_string(), scalar.clone()), ("a".to_string(), scalar.clone())];
        let metadata = BTreeMap::new();
        let mut bytes = Vec::new();
        assert!(matches!(
            write_safetensors(&mut bytes, &duplicates, &metadata),
            Err(CheckpointError::InvalidArray { name, message })
                if name == "a" && message == "array name is reserved or used more than once",
        ));
        assert!(matches!(
            write_safetensors(&mut bytes, &[("__metadata__".to_string(), scalar)], &metadata),
            Err(CheckpointError::InvalidArray { name, message })
                if name == "__metadata__" && message == "array name is reserved or used more than once",
        ));

        let narrow =
            Array::from_elements(ArrayType::new_static(DataType::F4E2M1FN, [1]), &[f4e2m1fn::from_f32(1.0).unwrap()])
                .unwrap();
        assert!(matches!(
            write_safetensors(&mut bytes, &[("narrow".to_string(), narrow)], &metadata),
            Err(CheckpointError::InvalidArray { name, message })
                if name == "narrow" && message == "data type `f4e2m1fn` has no safetensors data type tag",
        ));
        assert_eq!(bytes, Vec::<u8>::new());

        // A host array can be changed after construction, so the writer must revalidate its elements.
        let mut invalid = Array::scalar(false).unwrap();
        invalid.storage_bytes_mut()[0] = 2;
        assert_eq!(
            write_safetensors(&mut bytes, &[("flag".to_string(), invalid)], &metadata),
            Err(CheckpointError::Program(ProgramError::Type(TypeError::invalid(
                "array element 0 has invalid `bool` byte encoding [2]",
            )))),
        );
    }

    #[test]
    fn test_stream_safetensors() {
        let arrays = [
            ("b".to_string(), Array::vector(vec![1u8, 2, 3]).unwrap()),
            ("a".to_string(), Array::scalar(2.0f32).unwrap()),
        ];
        let entries = arrays
            .iter()
            .map(|(name, array)| ArraySpecification::new(name.clone(), array.r#type().into_owned()))
            .collect::<Vec<_>>();

        let mut produced = Vec::new();
        let mut bytes = Vec::new();
        assert_eq!(
            stream_safetensors(&mut bytes, &entries, &BTreeMap::new(), |index| {
                produced.push(index);
                Ok(Cow::Owned(arrays[index].1.clone()))
            }),
            Ok(()),
        );
        assert_eq!(produced, vec![0, 1]);
        let mut expected = Vec::new();
        write_safetensors(&mut expected, &arrays, &BTreeMap::new()).unwrap();
        assert_eq!(bytes, expected);

        // A writer that only fits the length field must fail before the first array request.
        assert!(matches!(
            stream_safetensors(&mut [0; 8][..], &entries, &BTreeMap::new(), |_| panic!("unexpected array request")),
            Err(CheckpointError::FileSystem(FileSystemError::Io { path, .. })) if path == "safetensors stream",
        ));

        // A type mismatch comes from the writer. The producer's own error must propagate unchanged.
        assert_eq!(
            stream_safetensors(Vec::new(), &entries, &BTreeMap::new(), |_| Ok(Cow::Borrowed(&arrays[1].1))),
            Err(CheckpointError::InvalidArray {
                name: "b".to_string(),
                message: "the produced array has type `f32[]` but its specification has type `u8[3]`".to_string(),
            }),
        );
        assert_eq!(
            stream_safetensors(Vec::new(), &entries, &BTreeMap::new(), |_| {
                Err(CheckpointError::Import { message: "unavailable".to_string() })
            }),
            Err(CheckpointError::Import { message: "unavailable".to_string() }),
        );
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn test_stream_safetensors_overflow() {
        // Both arrays fit individually, but the second end offset would wrap to zero.
        let r#type = ArrayType::new_static(DataType::F32, [1usize << 61]);
        let specifications = [ArraySpecification::new("a", r#type.clone()), ArraySpecification::new("b", r#type)];
        let mut bytes = Vec::new();
        assert_eq!(
            stream_safetensors(&mut bytes, &specifications, &BTreeMap::new(), |_| panic!("unexpected array request")),
            Err(CheckpointError::InvalidArray { name: "b".to_string(), message: "byte count overflows".to_string() }),
        );
        assert_eq!(bytes, Vec::<u8>::new());
    }

    #[test]
    fn test_safetensors_format_write() {
        let temporary = tempfile::tempdir().unwrap();
        let directory = FileSystemPath::from(temporary.path());
        let weights = Array::vector(vec![1.5f32, -2.0]).unwrap();
        let specifications = [ArraySpecification::new("weights", weights.r#type().into_owned())];

        assert_eq!(SafetensorsFormat.write(&directory, &specifications, &mut |_| Ok(Cow::Borrowed(&weights))), Ok(()));
        assert_eq!(directory.list().unwrap(), [SafetensorsFormat::FILE_NAME]);
        assert_eq!(SafetensorsFormat.open(&directory).unwrap().read("weights"), Ok(weights));
    }

    #[test]
    fn test_safetensors_format_shard_writer() {
        let temporary = tempfile::tempdir().unwrap();
        let directory = FileSystemPath::local(temporary.path());
        let arrays =
            [ArrayDescriptor::new("x", DataType::U8, [3], 5..8), ArrayDescriptor::new("y", DataType::U8, [], 8..9)];

        // The source has a five-byte prefix. The peer opens first and writes out of order, but both writers must agree
        // on the packed destination offsets.
        let mut peer = SafetensorsFormat.shard_writer(&directory, &arrays, &|_| None, false).unwrap().unwrap();
        let mut primary = SafetensorsFormat.shard_writer(&directory, &arrays, &|_| None, true).unwrap().unwrap();
        assert_eq!(peer.chunk_shape(0), None);
        assert_eq!(peer.write_at(1, 0, &[4]), Ok(()));
        assert_eq!(peer.write_at(0, 1, &[2, 3]), Ok(()));
        assert_eq!(peer.finish(), Ok(()));
        assert_eq!(primary.write_at(0, 0, &[1]), Ok(()));
        assert_eq!(primary.write_at(0, 3, &[]), Ok(()));
        assert_eq!(
            primary.write_at(0, 3, &[5]),
            Err(CheckpointError::InvalidArgument {
                message: "write of length 1 at byte offset 3 exceeds array 0 of size 3".to_string(),
            }),
        );
        assert_eq!(primary.finish(), Ok(()));

        let mut expected = Vec::new();
        let values = [
            ("x".to_string(), Array::vector(vec![1u8, 2, 3]).unwrap()),
            ("y".to_string(), Array::scalar(4u8).unwrap()),
        ];
        write_safetensors(&mut expected, &values, &BTreeMap::new()).unwrap();
        assert_eq!(directory.join(SafetensorsFormat::FILE_NAME).read(), Ok(expected));
    }

    #[cfg(feature = "object-store")]
    #[test]
    fn test_safetensors_format_shard_writer_without_shared_writes() {
        let directory = test_object_store_root();
        let arrays = [ArrayDescriptor::new("x", DataType::U8, [2], 0..2)];
        assert!(matches!(SafetensorsFormat.shard_writer(&directory, &arrays, &|_| None, true), Ok(None)));
        assert_eq!(directory.join(SafetensorsFormat::FILE_NAME).exists(), Ok(false));
    }

    #[test]
    fn test_safetensors_format_write_from_checkpoint() {
        let temporary = tempfile::tempdir().unwrap();
        let directory = FileSystemPath::from(temporary.path());
        let header = r#"{"mask":{"dtype":"BOOL","shape":[3],"data_offsets":[0,3]}}"#;
        let primary = MultiprocessingOptions::new(0, 2).unwrap();
        let peer = MultiprocessingOptions::new(1, 2).unwrap();
        let invalid =
            SafetensorsCheckpoint::from_reader(Cursor::new(file_bytes(header, &[0, 1, 2])), "memory").unwrap();

        // Peers must leave the sequential stream to the primary.
        assert_eq!(SafetensorsFormat.write_from_checkpoint(&directory, &invalid, 2, &peer), Ok(()));
        assert_eq!(directory.list(), Ok(vec![]));

        // The invalid Boolean is alone in the final chunk. A short last read still requires element validation.
        assert_eq!(
            SafetensorsFormat.write_from_checkpoint(&directory, &invalid, 2, &primary),
            Err(CheckpointError::Program(ProgramError::Type(TypeError::invalid(
                "array element 0 has invalid `bool` byte encoding [2]",
            )))),
        );
        let valid = SafetensorsCheckpoint::from_reader(Cursor::new(file_bytes(header, &[0, 1, 0])), "memory").unwrap();
        assert_eq!(SafetensorsFormat.write_from_checkpoint(&directory, &valid, 2, &primary), Ok(()));
        let mask = SafetensorsFormat.open(&directory).unwrap().read("mask");
        assert_eq!(mask, Ok(Array::vector(vec![false, true, false]).unwrap()));
    }

    #[cfg(feature = "object-store")]
    #[test]
    fn test_safetensors_format_write_from_checkpoint_with_memory_limit() {
        let context = TransferContext::from(MemoryLimits::new().with_write_bytes(8));
        let directory = test_object_store_root().with_context(&context);
        let checkpoint = test_checkpoint();
        let format = SafetensorsFormat;
        let result = format.write_from_checkpoint(&directory, &checkpoint, 64, &MultiprocessingOptions::default());
        assert_eq!(result, Ok(()));

        let restored = format.open(&directory).unwrap();
        assert_eq!(restored.read("stack"), checkpoint.read("stack"));
        assert_eq!(restored.read("scalar"), Ok(Array::scalar(7u8).unwrap()));
    }

    #[test]
    fn test_indexed_safetensors_format_new() {
        let format = IndexedSafetensorsFormat::new();
        assert_eq!(format, IndexedSafetensorsFormat::default());
        assert_eq!(format.name(), "indexed-safetensors");
        assert_eq!(format.shard_byte_size(), 5_000_000_000);
        assert_eq!(format.with_shard_byte_size(12).shard_byte_size(), 12);
        assert_eq!(format.with_shard_byte_size(12).distributed_write_key(), "indexed-safetensors:12");
        assert!(format.whole_array_writer().is_some());
        assert!(SafetensorsFormat.whole_array_writer().is_none());
    }

    #[test]
    fn test_indexed_safetensors_format_open() {
        let temporary = tempfile::tempdir().unwrap();
        let root = FileSystemPath::local(temporary.path());
        let format = IndexedSafetensorsFormat::new();
        let array = Array::vector(vec![1i32, 2]).unwrap();
        let specifications = [ArraySpecification::new("a", array.r#type().into_owned())];
        format.write(&root, &specifications, &mut |_| Ok(Cow::Borrowed(&array))).unwrap();

        assert_eq!(root.list(), Ok(vec!["model.safetensors".to_string()]));
        assert_eq!(format.open(&root).unwrap().read("a"), Ok(array.clone()));

        // Version 0.0.1 gave the file a number and wrote an index.
        let file = "model-00001-of-00001.safetensors";
        root.join("model.safetensors").rename(&root.join(file)).unwrap();
        let index = json!({ "metadata": {"total_size": 8}, "weight_map": {"a": file} });
        root.join("model.safetensors.index.json").write(index.to_string().as_bytes()).unwrap();

        assert_eq!(format.open(&root).unwrap().read("a"), Ok(array));
    }

    #[test]
    fn test_indexed_safetensors_format_write() {
        let temporary = tempfile::tempdir().unwrap();
        let root = FileSystemPath::local(temporary.path());
        let format = IndexedSafetensorsFormat::new().with_shard_byte_size(4);
        let arrays = [
            ("z", Array::vector(vec![1u8, 2, 3]).unwrap()),
            ("a", Array::scalar(4u8).unwrap()),
            ("empty", Array::vector(Vec::<i32>::new()).unwrap()),
            ("large", Array::vector(vec![5i32, 6]).unwrap()),
            ("tail", Array::scalar(true).unwrap()),
        ];
        let specifications = arrays
            .iter()
            .map(|(name, array)| ArraySpecification::new(*name, array.r#type().into_owned()))
            .collect::<Vec<_>>();
        let mut requested = Vec::new();
        format
            .write(&root, &specifications, &mut |index| {
                requested.push(index);
                Ok(Cow::Borrowed(&arrays[index].1))
            })
            .unwrap();
        assert_eq!(requested, [0, 1, 2, 3, 4]);

        // Headers do not count toward the target. The oversized vector occupies its own file.
        let first = "model-00001-of-00003.safetensors";
        let second = "model-00002-of-00003.safetensors";
        let third = "model-00003-of-00003.safetensors";
        let index = "model.safetensors.index.json";
        assert_eq!(root.list().unwrap(), [first, second, third, index]);
        assert_eq!(
            serde_json::from_slice::<Value>(&root.join(index).read().unwrap()).unwrap(),
            json!({
                "metadata": {"total_size": 13},
                "weight_map": {"z": first, "a": first, "empty": first, "large": second, "tail": third},
            })
        );
        let file = SafetensorsCheckpoint::from_file_system_path(&root.join(first)).unwrap();
        assert_eq!(file.metadata(), &BTreeMap::from([("format".to_string(), "pt".to_string())]));
        assert_eq!(file.array("z").unwrap().byte_range(), 0..3);
        assert_eq!(file.array("a").unwrap().byte_range(), 3..4);
        assert_eq!(file.array("empty").unwrap().byte_range(), 4..4);
        let restored = IndexedSafetensorsFormat::new().open(&root).unwrap();
        for (name, array) in arrays {
            assert_eq!(restored.read(name), Ok(array));
        }
        assert_eq!(restored.read_bytes("large", 4..8), Ok(vec![6, 0, 0, 0]));
    }

    #[test]
    fn test_indexed_safetensors_format_write_empty() {
        let temporary = tempfile::tempdir().unwrap();
        let root = FileSystemPath::local(temporary.path());
        let format = IndexedSafetensorsFormat::new();
        assert_eq!(format.write(&root, &[], &mut |_| panic!("unexpected array")), Ok(()));
        assert_eq!(root.list().unwrap(), [IndexedSafetensorsFormat::INDEX_FILE_NAME]);
        let bytes = root.join(IndexedSafetensorsFormat::INDEX_FILE_NAME).read().unwrap();
        assert_eq!(
            serde_json::from_slice::<Value>(&bytes).unwrap(),
            json!({
                "metadata": {"total_size": 0}, "weight_map": {},
            })
        );
        assert!(format.open(&root).unwrap().arrays().is_empty());
    }

    #[test]
    fn test_indexed_safetensors_format_write_invalid() {
        let temporary = tempfile::tempdir().unwrap();
        let root = FileSystemPath::local(temporary.path());
        let format = IndexedSafetensorsFormat::new().with_shard_byte_size(1);
        let first = ArraySpecification::new("a", ArrayType::scalar(DataType::U8));
        let second = ArraySpecification::new("b", ArrayType::scalar(DataType::U8));
        let reserved = ArraySpecification::new("__metadata__", ArrayType::scalar(DataType::U8));
        assert_eq!(
            format.with_shard_byte_size(0).write(&root, &[], &mut |_| panic!("unexpected array")),
            Err(CheckpointError::InvalidArgument { message: "shard byte size must be positive".to_string() })
        );

        // Names must be unique across files. Reject an invalid last specification before calling the producer.
        for invalid in [first.clone(), reserved] {
            let name = invalid.name().to_string();
            assert_eq!(
                format.write(&root, &[first.clone(), second.clone(), invalid], &mut |_| panic!("unexpected array")),
                Err(CheckpointError::InvalidArray {
                    name,
                    message: "array name is reserved or used more than once".to_string(),
                })
            );
        }

        let specifications = [first, second];
        for owners in [&[0usize][..], &[0, 1]] {
            assert_eq!(
                format.write_assigned(
                    &root,
                    &specifications,
                    owners,
                    &MultiprocessingOptions::default(),
                    &mut |_, _| panic!("unexpected write"),
                ),
                Err(CheckpointError::InvalidArgument {
                    message: "each array needs one participating writer".to_string()
                })
            );
        }
        assert_eq!(root.list().unwrap(), Vec::<String>::new());

        // A later producer error leaves the earlier file unpublished.
        assert_eq!(
            format.write(&root, &specifications, &mut |index| {
                if index == 0 { Ok(Cow::Owned(Array::scalar(1u8).unwrap())) } else { Err(CheckpointError::Canceled) }
            }),
            Err(CheckpointError::Canceled)
        );
        assert_eq!(root.join("model-00001-of-00002.safetensors").exists(), Ok(true));
        assert_eq!(root.join(IndexedSafetensorsFormat::INDEX_FILE_NAME).exists(), Ok(false));
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn test_indexed_safetensors_format_write_overflow() {
        let temporary = tempfile::tempdir().unwrap();
        let root = FileSystemPath::local(temporary.path());
        let r#type = ArrayType::new_static(DataType::F32, [1usize << 61]);
        let specifications = [ArraySpecification::new("a", r#type.clone()), ArraySpecification::new("b", r#type)];
        assert_eq!(
            IndexedSafetensorsFormat::new().write(&root, &specifications, &mut |_| panic!("unexpected array")),
            Err(CheckpointError::InvalidArgument {
                message: "the combined array byte count overflows `u64`".to_string()
            })
        );
        assert_eq!(root.list().unwrap(), Vec::<String>::new());
    }

    #[test]
    fn test_indexed_safetensors_format_write_from_checkpoint() {
        let temporary = tempfile::tempdir().unwrap();
        let limits = MemoryLimits::new().with_read_bytes(3).with_write_bytes(5);
        let root = FileSystemPath::local(temporary.path()).with_context(&limits.into());
        let format = IndexedSafetensorsFormat::new().with_shard_byte_size(8);
        let source = test_checkpoint();

        // Without a barrier, the original configuration error must survive the index publication step.
        let shared = MultiprocessingOptions::new(0, 2).unwrap();
        assert_eq!(
            format.write_from_checkpoint(&root, &source, 16, &shared),
            Err(CheckpointError::InvalidArgument {
                message: "2 processes that share a primary process need a barrier".to_string(),
            }),
        );
        assert!(root.list().unwrap().is_empty());

        let independent = MultiprocessingOptions::new(2, 3).unwrap().with_primary_process(None).unwrap();
        assert_eq!(format.write_from_checkpoint(&root, &source, 16, &independent), Ok(()));
        let restored = format.open(&root).unwrap();
        assert_eq!(restored.arrays(), source.arrays());
        for array in source.arrays() {
            assert_eq!(restored.read(array.name()), source.read(array.name()));
        }
    }

    #[test]
    fn test_indexed_safetensors_format_write_from_checkpoint_shared() {
        let temporary = tempfile::tempdir().unwrap();
        let root = FileSystemPath::local(temporary.path());
        let format = IndexedSafetensorsFormat::new();
        let barrier = Arc::new(LocalProcessBarrier::new(2));
        let run = |process| {
            let options = MultiprocessingOptions::new(process, 4)
                .unwrap()
                .with_primary_process(Some(3))
                .unwrap()
                .with_participants([1, 3])
                .unwrap()
                .with_barrier(barrier.clone())
                .with_barrier_timeout(Some(Duration::from_secs(10)));
            format.write_from_checkpoint(&root, &test_checkpoint(), 3, &options)
        };
        thread::scope(|scope| {
            let peer = scope.spawn(|| run(1));
            assert_eq!(run(3), Ok(()));
            assert_eq!(peer.join().unwrap(), Ok(()));
        });
        let index = root.join(IndexedSafetensorsFormat::INDEX_FILE_NAME);
        let index: Value = serde_json::from_slice(&index.read().unwrap()).unwrap();
        assert_eq!(
            index,
            json!({
                "metadata": {"total_size": 33},
                "weight_map": {
                    "matrix": "model-00001-of-00002.safetensors",
                    "stack": "model-00002-of-00002.safetensors",
                    "scalar": "model-00001-of-00002.safetensors",
                }
            })
        );
        let restored = format.open(&root).unwrap();
        assert_eq!(restored.read("stack"), test_checkpoint().read("stack"));
        assert_eq!(restored.read("scalar"), Ok(Array::scalar(7u8).unwrap()));
    }

    #[test]
    fn test_indexed_safetensors_format_write_from_checkpoint_shared_empty_arrays() {
        let header = concat!(
            r#"{"before":{"dtype":"U8","shape":[0],"data_offsets":[0,0]},"#,
            r#""values":{"dtype":"U8","shape":[2],"data_offsets":[0,2]},"#,
            r#""after":{"dtype":"U8","shape":[0],"data_offsets":[2,2]}}"#,
        );
        let source = SafetensorsCheckpoint::from_reader(Cursor::new(file_bytes(header, &[3, 7])), "memory").unwrap();
        let temporary = tempfile::tempdir().unwrap();
        let root = FileSystemPath::local(temporary.path());
        let format = IndexedSafetensorsFormat::new().with_shard_byte_size(1);
        let barrier = Arc::new(LocalProcessBarrier::new(2));
        let run = |process| {
            let options = MultiprocessingOptions::new(process, 2)
                .unwrap()
                .with_barrier(barrier.clone())
                .with_barrier_timeout(Some(Duration::from_secs(10)));
            format.write_from_checkpoint(&root, &source, 3, &options)
        };
        thread::scope(|scope| {
            let peer = scope.spawn(|| run(1));
            assert_eq!(run(0), Ok(()));
            assert_eq!(peer.join().unwrap(), Ok(()));
        });

        // Both headers fit beside the oversized payload, even with an idle writer available.
        assert_eq!(root.list().unwrap(), ["model.safetensors"]);
        let restored = format.open(&root).unwrap();
        for name in ["before", "values", "after"] {
            assert_eq!(restored.read(name), source.read(name));
        }
    }

    #[test]
    fn test_indexed_safetensors_format_write_from_checkpoint_index_failure() {
        let temporary = tempfile::tempdir().unwrap();
        let filesystem = RecordingFileSystem::default().with_failing_write(IndexedSafetensorsFormat::INDEX_FILE_NAME);
        let root = FileSystemPath::new(Arc::new(filesystem), temporary.path());
        let barrier = Arc::new(LocalProcessBarrier::new(2));
        let run = |process| {
            let options = MultiprocessingOptions::new(process, 2)
                .unwrap()
                .with_barrier(barrier.clone())
                .with_barrier_timeout(Some(Duration::from_secs(10)));
            IndexedSafetensorsFormat::new().write_from_checkpoint(&root, &test_checkpoint(), 4, &options)
        };
        thread::scope(|scope| {
            let peer = scope.spawn(|| run(1));
            let error = CheckpointError::FileSystem(FileSystemError::Io {
                path: root.join(IndexedSafetensorsFormat::INDEX_FILE_NAME).to_string(),
                message: "full".to_string(),
            });
            assert_eq!(run(0), Err(error.clone()));
            assert_eq!(
                peer.join().unwrap(),
                Err(CheckpointError::Barrier {
                    key: format!("safetensors_index:{root}"),
                    message: format!("process 0 failed: {error}"),
                })
            );
        });
    }

    #[test]
    fn test_indexed_safetensors_format_write_assigned_byte_count() {
        let format = IndexedSafetensorsFormat::new();
        let options = MultiprocessingOptions::default();
        let specifications = [
            ArraySpecification::new("a", ArrayType::new_static(DataType::U8, [2])),
            ArraySpecification::new("b", ArrayType::scalar(DataType::U8)),
        ];

        // Check each boundary before starting the next array, even if both streams together could fill the file.
        for count in [0, 1, 3] {
            let temporary = tempfile::tempdir().unwrap();
            let root = FileSystemPath::local(temporary.path());
            let result = format.write_assigned(&root, &specifications, &[0, 0], &options, &mut |index, writer| {
                assert_eq!(index, 0);
                for _ in 0..count {
                    writer.write_all(&[7]).unwrap();
                }
                Ok(())
            });
            assert_eq!(
                result,
                Err(CheckpointError::InvalidArray {
                    name: "a".to_string(),
                    message: format!("expected to write 2 bytes but received {count}"),
                }),
            );
            assert_eq!(root.join(IndexedSafetensorsFormat::INDEX_FILE_NAME).exists(), Ok(false));
        }
    }

    #[test]
    fn test_indexed_safetensors_format_write_assigned_failure() {
        let temporary = tempfile::tempdir().unwrap();
        let root = FileSystemPath::local(temporary.path());
        let format = IndexedSafetensorsFormat::new();
        let barrier = Arc::new(LocalProcessBarrier::new(2));
        let run = |process| {
            let options = MultiprocessingOptions::new(process, 2)
                .unwrap()
                .with_barrier(barrier.clone())
                .with_barrier_timeout(Some(Duration::from_secs(10)));
            let specifications = [
                ArraySpecification::new("a", ArrayType::scalar(DataType::U8)),
                ArraySpecification::new("b", ArrayType::scalar(DataType::U8)),
            ];
            format.write_assigned(&root, &specifications, &[0, 1], &options, &mut |index, writer| {
                assert_eq!(process, index);
                if index == 1 {
                    return Err(CheckpointError::Import { message: "missing parameter".to_string() });
                }
                writer.write_all(&[1]).unwrap();
                Ok(())
            })
        };
        thread::scope(|scope| {
            let peer = scope.spawn(|| run(1));
            let error = CheckpointError::Import { message: "missing parameter".to_string() };
            assert_eq!(
                run(0),
                Err(CheckpointError::Barrier {
                    key: format!("safetensors_files:{root}"),
                    message: format!("process 1 failed: {error}"),
                })
            );
            assert_eq!(peer.join().unwrap(), Err(error));
        });
        assert_eq!(root.join(IndexedSafetensorsFormat::INDEX_FILE_NAME).exists(), Ok(false));
    }

    #[test]
    fn test_write_header_io_error() {
        let path = FileSystemPath::local("run/state/parameters.safetensors");
        assert!(matches!(
            write_header(path.context(), &path, &mut [0; 8].as_mut_slice(), &[], &BTreeMap::new()),
            Err(CheckpointError::FileSystem(FileSystemError::Io { path: destination, .. }))
                if destination == path.to_string(),
        ));
    }
}
