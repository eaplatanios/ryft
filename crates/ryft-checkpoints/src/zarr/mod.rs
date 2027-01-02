//! Store parameters in a [Zarr v3](https://zarr-specs.readthedocs.io/en/latest/v3/core/index.html) group and read
//! individual arrays or slices from it. Enable the `zarr` feature to use this format.
//!
//! [`ZarrFormat`] writes the group in the checkpointable directory. Each parameter has its own subdirectory with a
//! `zarr.json` file for the array metadata. By default, each chunk occupies its own file. You can also group chunks
//! into [indexed shards](#compression-and-indexed-shards). The group's `zarr.json` lists the original parameter names
//! in write order under `ryft.arrays`.
//!
//! [`ZarrCheckpoint::open`] reads the metadata and builds an index in that order. To restore just a few rows, call
//! [`ArrayCheckpoint::read_leading`] with the array name and the range of rows. The reader locates the bytes in the
//! [chunk grid](#chunks) and reads only the chunks that intersect the range. A missing chunk causes an error when a
//! read needs it, even if opening the group succeeded.
//!
//! # Chunks
//!
//! By default, each non-empty array occupies one chunk. To split large arrays into smaller files, set a byte target
//! with [`ZarrFormat::with_chunk_byte_size`]. The default split uses the leading dimension and fits as many whole
//! entries as possible into each chunk. A chunk always holds at least one entry, even if it exceeds the target.
//!
//! For example, a `3 × 3` matrix of `U16` values uses six bytes per row. A target of 13 bytes fits two rows. The first
//! chunk, `c/0/0`, contains the first two rows. The second, `c/1/0`, contains the last row and six bytes of zero
//! padding. Both chunks have shape `[2, 3]` because Zarr's `regular` grid requires a fixed chunk shape. Reads skip
//! the padding.
//!
//! Use [`ZarrFormat::with_preferred_split_axes`] to split other dimensions first. For a known access pattern, set
//! [`ZarrFormat::with_chunk_shape`] directly. Both take the original parameter name before [escaping](#names).
//!
//! Distributed saves to object stores can split any combination of dimensions. Unless you specify a shape or target,
//! a regular grid of shards gets one chunk per distinct non-empty shard. The shard at the origin determines the chunk
//! shape. Shards at the edges can be smaller in any dimension. For example, splitting a `3 × 5` matrix in half along
//! both dimensions gives four `2 × 3` chunks.
//!
//! The writer uses the `default` chunk key encoding with `/` as the separator. Keys are `c/<i>/<j>/...` for arrays with
//! dimensions and `c` for a rank-0 array. The reader also accepts `.` as the separator. Empty arrays have positive
//! chunk extents and no chunks. For every other array, the writer stores every chunk. Although Zarr permits
//! substituting the fill value for a missing chunk, [`ZarrCheckpoint`] treats it as a damaged checkpoint.
//!
//! # Compression and Indexed Shards
//!
//! Enable `zstd` and call `ZarrFormat::with_zstd` to store each padded chunk as one [Zstandard frame][zstd] with a
//! checksum. A short read still decodes the entire chunk. The reader checks the decoded size and rejects trailing
//! data. It accepts frames without checksums if the metadata does not require them. To bound allocations, a frame
//! must fit Zstandard's compression bound for the padded chunk. Its window can be at most the larger of 8 MiB and
//! the decoded chunk size.
//!
//! [`ZarrFormat::with_shard_shape`] groups whole chunks into one [`sharding_indexed`][sharding] object. Its trailing
//! index stores little-endian offset and length pairs in row-major order, followed by a CRC32C checksum. On a read,
//! Ryft validates the index and requests just the ranges it needs, including complete compressed frames. Chunks
//! outside the logical array can be absent. A missing entry for requested data is always an error.
//!
//! Each gather holds at most one index and one decoded chunk. The read budget also covers index validation and
//! compressed bytes. The write budget must fit one padded object, its index and the buffers for encoding one chunk.
//! Leave room for input transfers and multipart uploads as well. A storage shard can span several device shards.
//!
//! [zstd]: https://extensions.zarr.dev/codecs/zstd/
//! [sharding]: https://zarr-specs.readthedocs.io/en/latest/v3/codecs/sharding-indexed/
//!
//! # Concurrent Writes
//!
//! Writing each file requires a separate operation, such as a disk synchronization or a request to an object store.
//! For many small arrays this cost can dominate save time. [`ZarrFormat::write_concurrency`] limits how many threads
//! can write files in parallel, including the caller. Parallel writes help most when storage can batch them, as in the
//! `ext4` journal.
//!
//! During [`ArrayFormat::write`], the caller produces arrays in order and hands small files to available workers.
//! The caller writes files larger than [`CONCURRENT_WRITE_BYTE_LIMIT`] directly. With a finite write budget, splits
//! across inner dimensions, compression or indexed shards, the caller writes one storage object at a time.
//!
//! A distributed save to an object store uses the same number of threads in each process. Each thread streams one shard
//! at a time. [Memory limits](ryft_core::MemoryLimits) for writes or downloads select the calling thread.
//!
//! During a distributed save, processes can fill disjoint ranges of a plain chunk on a shared file system. Object
//! stores, compression and indexed shards require one writer per storage object. Processes stage tiles that cross
//! ownership boundaries and take turns assembling the final objects. The primary writes the metadata.
//!
//! # Data Types
//!
//! Each array's `zarr.json` records its data type and a fill value with all bits clear. The writer omits
//! `dimension_names` and uses the `bytes` codec in little-endian order before any compression. The reader accepts an
//! omitted byte order for single-byte elements and rejects unknown codec chains and storage transformers.
//!
//! The writer uses Zarr's core types `bool`, `int8` through `int64`, `uint8` through `uint64`, `float16`, `float32`,
//! `float64`, `complex64` and `complex128`. It uses the registered extensions `bfloat16`, [`float8_e5m2`][e5m2] and
//! [`float8_e8m0fnu`][e8m0] for `BF16`, `F8E5M2` and `F8E8M0FNU`. The last type has no zero, so its fill value is
//! 2<sup>−127</sup>, the value represented by the byte `0x00`.
//!
//! [e5m2]: https://extensions.zarr.dev/data-types/float8_e5m2/
//! [e8m0]: https://extensions.zarr.dev/data-types/float8_e8m0fnu/
//!
//! A type without a Zarr name can still round trip if Ryft has a tag for it. For example, the writer stores `F8E4M3FN`
//! as `r8` and records `F8_E4M3` in the `ryft.data_type` attribute. The reader needs that tag to recover the element
//! type from the raw bits. In general, the width in `r<bits>` is the host storage width of one element in bits, rounded
//! up to a whole number of bytes. Readers that ignore Ryft attributes see only those raw bits. The registered
//! [`float8_e4m3`](https://extensions.zarr.dev/data-types/float8_e4m3/) uses some of those patterns for infinities and
//! NaNs where `F8E4M3FN` represents finite values.
//!
//! For raw bits, the specification gives the fill array's length as `<N>`, which suggests a count of bits. Each integer
//! in the array represents a byte, so the writer emits one zero per byte.
//!
//! # Names
//!
//! Most parameter paths, such as `$.layers[0].weight`, work directly as child node names. To keep each array in a
//! single directory, the writer escapes path separators and `%` using `%` followed by two uppercase hexadecimal digits.
//! For example, `a/x` becomes `a%2Fx`. The writer also escapes the first `_` of a reserved `__` prefix and the periods
//! in `zarr.json` (ignoring case) or in a name made up entirely of periods. It rejects empty names and node names that
//! collide after lowercasing.
//!
//! The writer stores the original names in the group attribute `ryft.arrays` and each array's `ryft.name` attribute.
//! Without the group name table, the reader uses the array attribute when available and otherwise takes the node name
//! literally.
//!
//! # Byte Ranges
//!
//! Each [`ArrayDescriptor`] has a virtual byte range as if the arrays occupied a single file in listing order. For
//! example, if a three-byte vector occupies `0..3`, an eight-byte scalar that follows it occupies `3..11`. Offsets
//! passed to [`ArrayCheckpoint::read_bytes`] are relative to the named array, so use `0..8` to read the scalar.
//!
//! In a plain chunk, one contiguous run takes one request. When rows of a logical range alternate between chunks,
//! the reader groups rows from each chunk into bounded reads and copies them into logical order. Separate calls share
//! no cache.
//!
//! [`ArrayCheckpoint::read_ranges_into`] can also combine strided rows that follow one another in a chunk. It reads
//! across padding only if the padded rows fit in the remaining destination, then removes the padding in place. Neither
//! read path combines rows if the resulting read would contain more padding than data.

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write;
use std::io::SeekFrom;
use std::iter::once;
use std::ops::Range;
use std::panic::resume_unwind;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::sync_channel;
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::{self, Builder};

use serde_json::{Value, json, to_vec_pretty};

#[cfg(feature = "zstd")]
use zstd::bulk::Compressor;

use ryft_core::filesystems::read_buffer;
use ryft_core::{
    Array, ArrayAddressing, ArrayType, DataType, FileSystemError, FileSystemPath, FileWriter, MemoryBudget,
    MemoryReservation, ParameterPath, SeekableFileWriter,
};

use crate::arrays::{
    array_byte_count, data_type_from_tag, data_type_tag, little_endian_bytes, write_little_endian_chunks,
};
use crate::formats::{for_each_chunk_range, validate_shard_write, write_chunks};
use crate::metadata::read_json;
use crate::zarr::sharding::ShardIndex;
use crate::{
    ArrayCheckpoint, ArrayDescriptor, ArrayFormat, ArraySpecification, CheckpointError, MultiprocessingOptions,
    ShardWriter,
};

#[cfg(feature = "zstd")]
use crate::zarr::compression::{compressor, decode, encoded_bound, validate_level};

mod sharding;

#[cfg(feature = "zstd")]
mod compression;

/// File name for both group and array metadata.
pub const ZARR_METADATA_FILE_NAME: &str = "zarr.json";

/// Largest file in bytes that [`ZarrFormat`] hands to a worker. The thread producing arrays writes larger files itself
/// so each worker holds at most 8 MiB of file contents at a time.
pub const CONCURRENT_WRITE_BYTE_LIMIT: usize = 8 << 20;

/// Default number of threads that can write [`ZarrFormat`] files at once, including the caller. Workers spend most
/// of their time waiting for storage, so this limit is independent of the processor's core count.
pub const DEFAULT_WRITE_CONCURRENCY: usize = 32;

/// Largest number of chunks of an array, or of metadata files, to fetch from an object store at once. Each chunk needs a
/// buffer for its requested part.
const READ_CONCURRENCY: usize = 16;

/// Minimum length of a non-final multipart upload part on stores such as S3.
const MINIMUM_PART_BYTES: usize = 5 << 20;

/// An [`ArrayFormat`] that stores a checkpointable as a Zarr v3 group with one array per parameter.
///
/// Use [`ArrayFormat::write`] to save the arrays and [`ArrayFormat::open`] to read them back. The settings on this
/// format affect writes only. The reader uses the group and array metadata to determine the layout and codecs. See
/// the [module overview](self) for the storage layout and supported data types.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ZarrFormat {
    /// Target bytes per chunk, or [`None`] to let the writer choose the grid.
    chunk_byte_size: Option<u64>,

    /// Per-array layout settings keyed by the logical name before escaping.
    arrays: BTreeMap<String, ZarrArrayOptions>,

    /// Zstandard compression level, or [`None`] to store uncompressed chunks.
    zstd_level: Option<i32>,

    /// Maximum number of simultaneous writers, including the calling thread.
    write_concurrency: usize,
}

impl ZarrFormat {
    /// Creates a [`ZarrFormat`] with the [default chunk layout](self#chunks) and a limit of
    /// [`DEFAULT_WRITE_CONCURRENCY`] threads writing files.
    #[inline]
    pub fn new() -> Self {
        Self {
            chunk_byte_size: None,
            arrays: BTreeMap::new(),
            zstd_level: None,
            write_concurrency: DEFAULT_WRITE_CONCURRENCY,
        }
    }

    /// Sets a target size in bytes for each uncompressed chunk, including edge padding. By default the writer splits
    /// only the leading dimension and keeps at least one whole entry per chunk. For a matrix with six bytes per row,
    /// both `Some(0)` and `Some(6)` select one row per chunk.
    ///
    /// For arrays with an [explicit chunk shape](Self::with_chunk_shape) or
    /// [preferred split axes](Self::with_preferred_split_axes), the target is a hard limit. Empty arrays have no
    /// chunks. [`None`] removes the target and restores the [default chunk layout](self#chunks) for arrays without
    /// an explicit shape.
    pub fn with_chunk_byte_size(mut self, chunk_byte_size: Option<u64>) -> Self {
        self.chunk_byte_size = chunk_byte_size;
        self
    }

    /// Stores the array named `name` in chunks of `shape` elements. Use the logical name before any escaping, for
    /// example `"$.weights"`. Supply one positive extent per dimension or `[]` for a scalar. The writer pads partial
    /// chunks at the array edges and checks the [byte target](Self::with_chunk_byte_size) before writing any data. An
    /// explicit shape takes precedence over [preferred split axes](Self::with_preferred_split_axes).
    pub fn with_chunk_shape(mut self, name: impl Into<String>, shape: impl Into<Vec<usize>>) -> Self {
        self.arrays.entry(name.into()).or_default().chunk_shape = Some(shape.into());
        self
    }

    /// Packs chunks of `name` into indexed Zarr shards of `shape` elements. Each extent must be a positive multiple of
    /// the corresponding [chunk extent](Self::with_chunk_shape). For example, chunks of `[2, 4]` and shards of `[8, 8]`
    /// put up to eight chunks in each object. Storage shards are independent of how devices partition the array.
    pub fn with_shard_shape(mut self, name: impl Into<String>, shape: impl Into<Vec<usize>>) -> Self {
        self.arrays.entry(name.into()).or_default().shard_shape = Some(shape.into());
        self
    }

    /// Chooses which dimensions of `name` to split to meet the [byte target](Self::with_chunk_byte_size). The writer
    /// tries the axes in order and leaves unlisted axes intact. For example, `[1, 0]` splits a matrix into groups of
    /// columns, then splits rows only if a single column still exceeds the target.
    ///
    /// Each axis must be in range and appear only once. Without a target the writer keeps the default grid. An
    /// [explicit chunk shape](Self::with_chunk_shape) overrides this setting.
    pub fn with_preferred_split_axes(mut self, name: impl Into<String>, axes: impl Into<Vec<usize>>) -> Self {
        self.arrays.entry(name.into()).or_default().preferred_split_axes = Some(axes.into());
        self
    }

    /// Compresses each chunk with Zstandard and includes a content checksum. The writer accepts levels from `-131072`
    /// through `22`, with `0` selecting the library default. A reader must decode the entire chunk even for a short
    /// range, so use the [chunk shape](Self::with_chunk_shape) to bound the size of each decode.
    #[cfg(feature = "zstd")]
    pub fn with_zstd(mut self, level: i32) -> Self {
        self.zstd_level = Some(level);
        self
    }

    /// Limits the number of threads that [`ArrayFormat::write`] can use, including the caller. Set this to one to write
    /// every file on the calling thread. Zero also selects one. A single array, a finite write budget, compression,
    /// indexed shards, splits along inner axes or a chunk larger than its array all select the calling thread.
    pub fn with_write_concurrency(mut self, write_concurrency: usize) -> Self {
        self.write_concurrency = write_concurrency.max(1);
        self
    }

    /// Returns the requested byte target, or [`None`] for the [default chunk layout](self#chunks). The stored chunk can
    /// exceed the target when the default split keeps one leading entry intact.
    #[inline]
    pub fn chunk_byte_size(&self) -> Option<u64> {
        self.chunk_byte_size
    }

    /// Returns the thread limit for [`ArrayFormat::write`], including the calling thread. The minimum is one.
    #[inline]
    pub fn write_concurrency(&self) -> usize {
        self.write_concurrency
    }

    /// Selects a chunk grid before grouping chunks into storage shards. Empty dimensions still need positive chunk
    /// extents. Scalars keep their empty shape.
    fn chunk_grid(
        &self,
        name: &str,
        shape: &[usize],
        data_type: DataType,
        byte_count: u64,
        shard_shape: impl FnOnce() -> Option<Vec<usize>>,
    ) -> Result<ZarrGrid, String> {
        let options = self.arrays.get(name);
        let explicit = options.and_then(|options| options.chunk_shape.as_ref());
        let axes = options.and_then(|options| options.preferred_split_axes.as_ref());
        let chunk_shape = if let Some(chunk_shape) = explicit {
            chunk_shape.clone()
        } else {
            if let Some(axes) = axes {
                let mut seen = HashSet::with_capacity(axes.len());
                for &axis in axes {
                    if axis >= shape.len() {
                        return Err(format!("split axis `{}` is out of bounds for rank {}", axis, shape.len()));
                    }
                    if !seen.insert(axis) {
                        return Err(format!("split axis `{axis}` appears more than once"));
                    }
                }
            }

            let mut extents = shape.iter().map(|&extent| extent.max(1)).collect::<Vec<_>>();
            if let Some(target) = self.chunk_byte_size {
                let mut bytes = byte_count;
                for &axis in axes.map_or([0].as_slice(), Vec::as_slice) {
                    if bytes <= target || shape.is_empty() {
                        break;
                    }

                    // Keep as many slices as fit. If one slice is still too large, split it along the next axis.
                    let slice = bytes / extents[axis] as u64;
                    extents[axis] = (target / slice).max(1) as usize;
                    bytes = slice * extents[axis] as u64;
                }
            } else if let Some(shard) = shard_shape() {
                extents = shard;
            }

            extents
        };

        let grid = ZarrGrid::new(shape, chunk_shape, data_type)?;
        if (explicit.is_some() || axes.is_some())
            && byte_count != 0
            && let Some(target) = self.chunk_byte_size
            && grid.chunk_byte_count > target
        {
            return Err(format!("the chunk needs {} bytes but the target allows {target}", grid.chunk_byte_count));
        }

        Ok(grid)
    }

    /// Checks all names, types, byte ranges and chunk grids before the primary writes the group metadata. Peers compute
    /// the same layouts without writing any files.
    fn prepare_group(
        &self,
        directory: &FileSystemPath,
        specifications: &[ArraySpecification],
        shard_shape: &dyn Fn(usize) -> Option<Vec<usize>>,
        primary: bool,
    ) -> Result<Vec<ZarrArrayLayout>, CheckpointError> {
        #[cfg(feature = "zstd")]
        if let Some(level) = self.zstd_level {
            validate_level(level).map_err(|message| CheckpointError::InvalidArgument { message })?;
        }

        let mut layouts = Vec::with_capacity(specifications.len());
        let mut node_names = HashSet::with_capacity(specifications.len());
        let mut offset = 0u64;
        for (index, specification) in specifications.iter().enumerate() {
            directory.context().validate_not_canceled()?;
            let name = specification.name();
            let r#type = specification.r#type();
            let data_type = ZarrDataType::from_data_type(r#type.data_type())
                .map_err(|message| CheckpointError::InvalidArray { name: name.to_string(), message })?;
            let shape = r#type.static_dimensions().ok_or_else(|| CheckpointError::InvalidArray {
                name: name.to_string(),
                message: format!("type `{type}` does not have a static shape"),
            })?;

            // Reject collisions even on case-sensitive storage so the group can move to a file system that ignores
            // case, such as a default macOS or Windows volume.
            let node_name = encode_node_name(name)
                .map_err(|message| CheckpointError::InvalidArray { name: name.to_string(), message })?;
            if !node_names.insert(node_name.to_lowercase()) {
                return Err(CheckpointError::InvalidArray {
                    name: name.to_string(),
                    message: "array name is used more than once, or differs from another array name only in case"
                        .to_string(),
                });
            }

            let byte_count =
                array_byte_count(r#type.data_type(), &shape).ok_or_else(|| CheckpointError::InvalidArray {
                    name: name.to_string(),
                    message: "array byte count overflows".to_string(),
                })?;
            offset = offset.checked_add(byte_count).ok_or_else(|| CheckpointError::InvalidArray {
                name: name.to_string(),
                message: "array offset overflows".to_string(),
            })?;

            let chunks = self
                .chunk_grid(name, &shape, data_type.data_type, byte_count, || shard_shape(index))
                .map_err(|message| CheckpointError::InvalidArray { name: name.to_string(), message })?;
            let shard = self.arrays.get(name).and_then(|options| options.shard_shape.as_ref());
            let grid = match shard {
                Some(extents) => ZarrGrid::new(&shape, extents.clone(), data_type.data_type)
                    .map_err(|message| CheckpointError::InvalidArray { name: name.to_string(), message })?,
                None => chunks.clone(),
            };
            let encoding = ZarrEncoding::new(&grid, chunks, shard.is_some(), self.zstd_level, true)
                .map_err(|message| CheckpointError::InvalidArray { name: name.to_string(), message })?;

            let capacity = MemoryBudget::Write.capacity(directory.context());
            if byte_count != 0
                && let Some(encoding) = &encoding
                && encoding.write_bytes > capacity
            {
                return Err(CheckpointError::InvalidArgument {
                    message: format!(
                        "writing array `{}` needs {} bytes but the write limit allows {}",
                        name, encoding.write_bytes, capacity,
                    ),
                });
            }

            layouts.push(ZarrArrayLayout {
                name: name.to_string(),
                data_type,
                node_name,
                shape,
                byte_count,
                grid,
                encoding,
            });
        }

        if primary {
            directory.create_directory()?;
            let names = specifications.iter().map(ArraySpecification::name).collect::<Vec<_>>();
            let group = json!({"zarr_format": 3, "node_type": "group", "attributes": {"ryft": {"arrays": names}}});
            directory.join(ZARR_METADATA_FILE_NAME).write(&encode_metadata(&group))?;
        }

        Ok(layouts)
    }

    /// Opens this process's writer for shared ranges or whole chunks. Only the primary creates the group and array
    /// metadata. Each writer opens chunk files as it reaches them.
    fn prepare_writer(
        &self,
        directory: &FileSystemPath,
        arrays: &[ArrayDescriptor],
        shard_shape: &dyn Fn(usize) -> Option<Vec<usize>>,
        primary: bool,
        shared: bool,
    ) -> Result<ZarrShardWriter, CheckpointError> {
        let specifications = arrays.iter().map(ArraySpecification::from).collect::<Vec<_>>();
        let layouts = self.prepare_group(directory, &specifications, shard_shape, primary)?;
        if primary {
            let is_sequential = directory.filesystem().supports_shared_writes()
                || MemoryBudget::Write.limit(directory.context()) != usize::MAX;
            let concurrency = if is_sequential { 1 } else { self.write_concurrency };
            map_concurrently(layouts.len(), concurrency, |index| {
                directory.context().validate_not_canceled()?;
                layouts[index].write_metadata(directory)
            })?;
        }
        self.writer(directory, Arc::new(layouts), shared)
    }

    /// Initializes a writer for the prepared layouts. All arrays share the compression level, so the writer can reuse
    /// one compressor across chunks, shards and arrays.
    fn writer(
        &self,
        directory: &FileSystemPath,
        layouts: Arc<Vec<ZarrArrayLayout>>,
        shared: bool,
    ) -> Result<ZarrShardWriter, CheckpointError> {
        Ok(ZarrShardWriter {
            format: self.clone(),
            directory: directory.clone(),
            layouts,
            shared,
            current: None,
            #[cfg(feature = "zstd")]
            compressor: self
                .zstd_level
                .map(compressor)
                .transpose()
                .map_err(|message| CheckpointError::InvalidArgument { message })?,
        })
    }
}

impl Default for ZarrFormat {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl ArrayFormat for ZarrFormat {
    #[inline]
    fn name(&self) -> &'static str {
        "zarr"
    }

    #[inline]
    fn open(&self, directory: &FileSystemPath) -> Result<Box<dyn ArrayCheckpoint>, CheckpointError> {
        Ok(Box::new(ZarrCheckpoint::open(directory)?))
    }

    fn write<'o>(
        &self,
        directory: &FileSystemPath,
        specifications: &[ArraySpecification],
        produce: &mut dyn FnMut(usize) -> Result<Cow<'o, Array>, CheckpointError>,
    ) -> Result<(), CheckpointError> {
        let context = directory.context();
        let layouts = self.prepare_group(directory, specifications, &|_| None, true)?;

        // Visit each storage object once, even when its rows are not adjacent in the logical array. Stream padding when
        // an explicit chunk shape would require a larger buffer than the entire array.
        if MemoryBudget::Write.capacity(context) != usize::MAX
            || layouts.iter().any(|layout| {
                layout.encoding.is_some()
                    || layout.grid.outer_rank != 0
                    || (layout.byte_count != 0 && layout.grid.chunk_byte_count > layout.byte_count)
            })
        {
            let mut writer = self.writer(directory, Arc::new(layouts), false)?;
            for (index, specification) in specifications.iter().enumerate() {
                context.validate_not_canceled()?;
                writer.layouts[index].write_metadata(directory)?;
                let array = produce(index)?;
                specification.validate_array(&array)?;
                let shape = writer.layouts[index].grid.chunk_shape.clone();
                let scratch = writer.write_scratch_bytes(index);
                write_little_endian_chunks(context, &array, &shape, scratch, |offset, bytes| {
                    writer.write_at(index, offset, bytes)
                })?;
                writer.finish_chunk()?;
            }

            return Ok(());
        }

        let mut write_directly = |path: FileSystemPath, bytes: Cow<'_, [u8]>| {
            // Count an owned buffer until the write returns. Borrowed bytes already belong to the source array.
            let _reservation =
                matches!(bytes, Cow::Owned(_)).then(|| MemoryReservation::uncharged(context, bytes.len()));
            Ok(path.write(&bytes)?)
        };

        // Count the caller against the limit because it can write a large file while workers write smaller ones.
        let worker_count = (self.write_concurrency - 1).min(specifications.len());
        if worker_count == 0 || specifications.len() == 1 {
            return write_arrays(directory, specifications, &layouts, produce, &mut write_directly);
        }

        // An unbuffered channel limits pending writes to one file per worker plus the file in transit. Workers record
        // the first failure and keep receiving so a producer already blocked in send can finish the handoff.
        let (sender, receiver) = sync_channel::<(FileSystemPath, Vec<u8>, MemoryReservation)>(0);
        let receiver = Arc::new(Mutex::new(receiver));
        let failure = OnceLock::new();

        let written = thread::scope(|scope| {
            let failure = &failure;
            for _ in 0..worker_count {
                let receiver = receiver.clone();
                let run = move || {
                    loop {
                        let file = receiver.lock().expect("the Zarr receiver lock was poisoned").recv();

                        // Keep the producer's reservation alive until this worker finishes writing the file.
                        let Ok((path, bytes, _reservation)) = file else {
                            break;
                        };

                        // Drain a handoff already in progress without starting more writes after a failure.
                        if failure.get().is_some() {
                            continue;
                        }

                        if let Err(error) = context.validate_not_canceled().and_then(|()| path.write(&bytes)) {
                            failure.get_or_init(|| CheckpointError::from(error));
                        }
                    }
                };
                let worker = Builder::new().name("ryft-checkpoint-zarr-write".to_string()).spawn_scoped(scope, run);

                if let Err(error) = worker {
                    // Wake any workers that started before this failure so the scope can join them.
                    drop(sender);
                    return Err(CheckpointError::FileSystem(FileSystemError::Io {
                        path: directory.to_string(),
                        message: error.to_string(),
                    }));
                }
            }

            // Only workers own the receiver. If the last worker panics, a blocked producer must wake up.
            drop(receiver);
            let written = write_arrays(directory, specifications, &layouts, produce, &mut |path, bytes| {
                if let Some(error) = failure.get() {
                    return Err(error.clone());
                }

                if bytes.len() > CONCURRENT_WRITE_BYTE_LIMIT {
                    return write_directly(path, bytes);
                }

                // Send the guard with the buffer so its bytes stay counted after the producer moves to the next file.
                let reservation = MemoryBudget::Write.reserve(context, bytes.len())?;
                sender.send((path, bytes.into_owned(), reservation)).map_err(|_| {
                    CheckpointError::FileSystem(FileSystemError::Io {
                        path: directory.to_string(),
                        message: "the threads that write Zarr files have stopped".to_string(),
                    })
                })
            });

            // Close the channel before the scope joins the workers waiting for the next file.
            drop(sender);

            written
        });

        // A worker can fail after the final handoff. Check again after all workers have stopped.
        written?;

        failure.into_inner().map_or(Ok(()), Err)
    }

    #[inline]
    fn for_subtree(&self, prefix: &ParameterPath) -> Option<Box<dyn ArrayFormat>> {
        if self.arrays.is_empty() {
            return None;
        }

        let prefix = prefix.to_string();
        let arrays = self
            .arrays
            .iter()
            .filter_map(|(name, options)| {
                let suffix = name.strip_prefix(&prefix)?;
                (suffix.is_empty() || suffix.starts_with(['.', '['])).then(|| (format!("${suffix}"), options.clone()))
            })
            .collect();

        Some(Box::new(Self { arrays, ..*self }))
    }

    fn distributed_write_key(&self) -> String {
        format!("{}:{:?}:{:?}:{:?}", self.name(), self.chunk_byte_size, self.arrays, self.zstd_level)
    }

    fn shard_writer(
        &self,
        directory: &FileSystemPath,
        arrays: &[ArrayDescriptor],
        shard_shape: &dyn Fn(usize) -> Option<Vec<usize>>,
        primary: bool,
    ) -> Result<Option<Box<dyn ShardWriter>>, CheckpointError> {
        // Compressing a chunk or indexing a shard requires one writer to see the entire object.
        let shared = directory.filesystem().supports_shared_writes()
            && self.zstd_level.is_none()
            && self.arrays.values().all(|options| options.shard_shape.is_none());
        let shard_shape = if shared { &|_| None } else { shard_shape };
        Ok(Some(Box::new(self.prepare_writer(directory, arrays, shard_shape, primary, shared)?)))
    }

    fn write_from_checkpoint(
        &self,
        directory: &FileSystemPath,
        checkpoint: &dyn ArrayCheckpoint,
        chunk_byte_size: usize,
        multiprocessing: &MultiprocessingOptions,
    ) -> Result<(), CheckpointError> {
        let context = directory.context();
        let mut writer =
            self.prepare_writer(directory, checkpoint.arrays(), &|_| None, multiprocessing.is_primary(), false)?;

        // On object stores, the first write opens a multipart stream while the source bytes are still live.
        let chunk_byte_size = if directory.filesystem().supports_shared_writes() {
            chunk_byte_size
        } else {
            chunk_byte_size.min((MemoryBudget::Write.capacity(context) / 2).max(1))
        };

        // Continue the round-robin across arrays so single-chunk arrays do not all go to the first participant. Without
        // a designated primary each process writes a complete checkpoint to its own directory.
        let (participant_index, participant_count) = if multiprocessing.primary_process().is_some() {
            (multiprocessing.participant_index(), multiprocessing.participant_count())
        } else {
            (0, 1)
        };

        let mut owners = (0..participant_count).cycle();
        for index in 0..checkpoint.arrays().len() {
            write_chunks(context, &mut writer, checkpoint, index, chunk_byte_size, participant_index, &mut owners)?;
        }

        Box::new(writer).finish()
    }
}

/// Reads arrays on demand from a Zarr v3 group on any [`FileSystem`](ryft_core::FileSystem).
///
/// Open a group written by [`ZarrFormat`] or a compatible writer with [`Self::open`]. The [`ArrayCheckpoint`] keeps the
/// group's location and array metadata. Each read fetches only the chunks that overlap the requested range. See
/// [Byte Ranges](self#byte-ranges) for how the descriptors' virtual byte ranges relate to stored chunks.
#[derive(Clone, Debug)]
pub struct ZarrCheckpoint {
    /// Root directory of the group.
    directory: FileSystemPath,

    /// Descriptors in the group's recorded order, or in node name order if the group has no name table.
    arrays: Vec<ArrayDescriptor>,

    /// Paths and chunk grids in the same order as the descriptors.
    storages: Vec<ZarrArrayStorage>,

    /// Index into both ordered lists for each logical array name.
    indices: HashMap<String, usize>,
}

impl ZarrCheckpoint {
    /// Opens the Zarr v3 group at `directory` and validates the metadata for each array without reading any chunks.
    ///
    /// The group attribute `ryft.arrays` determines which arrays to open, their names and their order. If it is absent,
    /// the reader visits child directories in node name order. Each array's `ryft.name` attribute then supplies its
    /// logical name when present. Otherwise, the reader uses the literal node name.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::FileSystem`] if the reader cannot access a directory or metadata file. Returns
    /// [`CheckpointError::InvalidFile`] for malformed metadata, duplicate logical names, unsupported codecs or unknown
    /// required fields. Zstandard compression requires the `zstd` feature. Missing chunks cause errors on read.
    pub fn open(directory: &FileSystemPath) -> Result<Self, CheckpointError> {
        let group_path = directory.join(ZARR_METADATA_FILE_NAME);
        let group: Value = read_json(&group_path)?;
        validate_metadata(&group, "group", &["consolidated_metadata"])
            .map_err(|message| CheckpointError::InvalidFile { path: group_path.to_string(), message })?;

        // Only the ordered name table supplies names to encode. A node from another writer may contain a literal
        // percent sign, so encoding a name from the directory listing could point to a different node.
        let nodes = match group.pointer("/attributes/ryft/arrays") {
            Some(Value::Array(names)) => names
                .iter()
                .map(|name| {
                    let name = name.as_str().ok_or_else(|| CheckpointError::InvalidFile {
                        path: group_path.to_string(),
                        message: "attribute `ryft.arrays` must hold strings".to_string(),
                    })?;
                    let node_name = encode_node_name(name)
                        .map_err(|message| CheckpointError::InvalidFile { path: group_path.to_string(), message })?;
                    Ok((Some(name), node_name))
                })
                .collect::<Result<Vec<_>, CheckpointError>>()?,
            Some(_) => {
                return Err(CheckpointError::InvalidFile {
                    path: group_path.to_string(),
                    message: "attribute `ryft.arrays` must be an array".to_string(),
                });
            }
            None => directory
                .list()?
                .into_iter()
                .filter(|name| name != ZARR_METADATA_FILE_NAME)
                .map(|name| (None, name))
                .collect(),
        };

        let context = directory.context();
        let is_sequential =
            directory.filesystem().supports_shared_writes() || MemoryBudget::Read.limit(context) != usize::MAX;
        let concurrency = if is_sequential { 1 } else { READ_CONCURRENCY };
        let metadata = map_concurrently(nodes.len(), concurrency, |index| {
            context.validate_not_canceled()?;
            let (name, node_name) = &nodes[index];
            let node = directory.join(node_name);
            if name.is_none() && !node.is_directory()? {
                return Ok(None);
            }
            read_json::<Value>(&node.join(ZARR_METADATA_FILE_NAME)).map(Some)
        })?;

        let mut arrays = Vec::with_capacity(nodes.len());
        let mut storages = Vec::with_capacity(nodes.len());
        let mut indices = HashMap::with_capacity(nodes.len());
        let mut offset = 0u64;
        for ((name, node_name), metadata) in nodes.into_iter().zip(metadata) {
            let Some(metadata) = metadata else { continue };
            let (descriptor, storage) = ZarrArrayStorage::new(directory.join(&node_name), &metadata, name, offset)?;
            if indices.insert(descriptor.name().to_string(), arrays.len()).is_some() {
                return Err(CheckpointError::InvalidFile {
                    path: group_path.to_string(),
                    message: format!("array name `{}` appears more than once", descriptor.name()),
                });
            }

            offset = descriptor.byte_range().end;

            arrays.push(descriptor);
            storages.push(storage);
        }

        Ok(Self { directory: directory.clone(), arrays, storages, indices })
    }

    /// Returns the group directory containing the array nodes and the group's `zarr.json`.
    #[inline]
    pub fn directory(&self) -> &FileSystemPath {
        &self.directory
    }
}

impl ArrayCheckpoint for ZarrCheckpoint {
    #[inline]
    fn arrays(&self) -> &[ArrayDescriptor] {
        &self.arrays
    }

    #[inline]
    fn array(&self, name: &str) -> Option<&ArrayDescriptor> {
        self.indices.get(name).map(|&index| &self.arrays[index])
    }

    fn read_scratch_bytes(&self, name: &str) -> usize {
        self.indices
            .get(name)
            .filter(|&&index| self.arrays[index].byte_count() != 0)
            .and_then(|&index| self.storages[index].encoding.as_ref())
            .map_or(0, |encoding| encoding.read_bytes)
    }

    fn read_bytes(&self, name: &str, byte_range: Range<u64>) -> Result<Vec<u8>, CheckpointError> {
        let &index = self.indices.get(name).ok_or_else(|| CheckpointError::UnknownArray { name: name.to_string() })?;
        self.arrays[index].validate_read_range(&byte_range)?;
        self.storages[index].read(&self.arrays[index], byte_range)
    }

    fn read_ranges_into(
        &self,
        name: &str,
        ranges: &mut dyn Iterator<Item = Range<u64>>,
        bytes: &mut [u8],
    ) -> Result<(), CheckpointError> {
        let &index = self.indices.get(name).ok_or_else(|| CheckpointError::UnknownArray { name: name.to_string() })?;
        self.storages[index].read_ranges_into(&self.arrays[index], ranges, bytes)
    }
}

/// Routes one process's tile ranges to chunk files, keeping only the current file open. Shared writers can return
/// to a chunk while peers fill other columns. Sequential writers must finish a chunk before moving to the next.
struct ZarrShardWriter {
    /// Settings for additional writers.
    format: ZarrFormat,

    /// Root of the Zarr group.
    directory: FileSystemPath,

    /// Layout of each array in specification order. All writers of a process share them.
    layouts: Arc<Vec<ZarrArrayLayout>>,

    /// Whether processes can write disjoint ranges of the same file.
    shared: bool,

    /// Array index, chunk index, path and writer for the file currently open on this process.
    current: Option<(usize, u64, FileSystemPath, ZarrChunkWriter)>,

    /// Reused across all compressed chunks written by this process.
    #[cfg(feature = "zstd")]
    compressor: Option<Compressor<'static>>,
}

impl ZarrShardWriter {
    /// Finishes the previous chunk before opening another file or handing the memory budget to the next array.
    fn finish_chunk(&mut self) -> Result<(), CheckpointError> {
        let Some((index, _, path, writer)) = self.current.take() else { return Ok(()) };
        let layout = &self.layouts[index];
        match writer {
            ZarrChunkWriter::Shared(writer) => Ok(writer.finish()?),
            ZarrChunkWriter::Sequential { writer, remaining: 0 } => Ok(writer.finish()?),
            ZarrChunkWriter::Sequential { remaining, .. } => Err(CheckpointError::InvalidArgument {
                message: format!("sequential Zarr chunk is missing {remaining} bytes"),
            }),
            ZarrChunkWriter::Encoded { bytes, reservation: _reservation } => {
                // The reservation covers the padded object and the encoder's buffers until the upload finishes.
                if bytes.len() as u64 != layout.grid.chunk_byte_count {
                    let remaining = layout.grid.chunk_byte_count - bytes.len() as u64;
                    return Err(CheckpointError::InvalidArgument {
                        message: format!("sequential Zarr chunk is missing {remaining} bytes"),
                    });
                }

                layout.encoding.as_ref().unwrap().write(
                    &path,
                    layout,
                    &bytes,
                    #[cfg(feature = "zstd")]
                    self.compressor.as_mut(),
                )
            }
        }
    }
}

impl ShardWriter for ZarrShardWriter {
    fn chunk_shape(&self, index: usize) -> Option<&[usize]> {
        if self.shared { None } else { Some(&self.layouts.get(index)?.grid.chunk_shape) }
    }

    fn write_scratch_bytes(&self, index: usize) -> usize {
        self.layouts.get(index).map_or(0, |layout| {
            let Some(encoding) = &layout.encoding else { return 0 };
            let capacity = MemoryBudget::Write.capacity(self.directory.context());
            if self.directory.filesystem().supports_shared_writes() || capacity == usize::MAX {
                return encoding.write_bytes;
            }

            // The final input buffer stays live through the upload. Split the space left after encoding between input
            // and output, favoring a 5 MiB part when possible for stores that require it.
            let available = capacity.saturating_sub(encoding.write_bytes);
            let maximum = available.saturating_sub(layout.data_type.element_byte_count).max(1);
            let part = available.div_ceil(2).min(maximum);
            encoding.write_bytes + if maximum >= MINIMUM_PART_BYTES { part.max(MINIMUM_PART_BYTES) } else { part }
        })
    }

    fn additional_writers(&self) -> Result<Vec<Box<dyn ShardWriter + Send>>, CheckpointError> {
        // On a shared file system, several tiles can belong to one file.
        let count = if self.shared { 0 } else { self.format.write_concurrency - 1 };
        (0..count)
            .map(|_| {
                let writer = self.format.writer(&self.directory, self.layouts.clone(), self.shared)?;
                Ok(Box::new(writer) as Box<dyn ShardWriter + Send>)
            })
            .collect()
    }

    fn write_at(&mut self, index: usize, mut offset: u64, mut bytes: &[u8]) -> Result<(), CheckpointError> {
        // A whole plane can need padding. Reuse a fixed buffer regardless of the chunk size.
        const ZEROES: &[u8] = &[0; 8 * 1024];

        validate_shard_write(index, offset, bytes, self.layouts.get(index).map(|layout| layout.byte_count))?;
        let size = self.layouts[index].grid.chunk_byte_count;
        while !bytes.is_empty() {
            self.directory.context().validate_not_canceled()?;
            let layout = &self.layouts[index];
            let span = layout.grid.span(&layout.shape, offset, layout.byte_count);
            let chunk = span.chunk;
            if self.current.as_ref().is_none_or(|&(array, part, ..)| (array, part) != (index, chunk)) {
                self.finish_chunk()?;

                let layout = &self.layouts[index];
                let path = layout.chunk_path(&self.directory.join(&layout.node_name), chunk)?;
                let writer = if let Some(encoding) = &layout.encoding {
                    // Keep space for the padded object and codec buffers until this chunk is published.
                    let reservation = MemoryBudget::Write.reserve(path.context(), encoding.write_bytes)?;
                    ZarrChunkWriter::Encoded { bytes: Vec::with_capacity(size as usize), reservation }
                } else if self.shared {
                    ZarrChunkWriter::Shared(path.shared_writer()?)
                } else {
                    ZarrChunkWriter::Sequential { writer: path.writer()?, remaining: size }
                };

                self.current = Some((index, chunk, path, writer));
            }

            let start = span.offset;
            let count = span.length.min(bytes.len() as u64);
            let (part, remaining) = bytes.split_at(count as usize);
            bytes = remaining;
            offset += count;

            // The process writing the final byte of a run owns the following padding. A split inside the run must leave
            // the rest of the row for the next write.
            let mut padding = if count == span.length { span.padding } else { 0 };
            let (_, _, path, writer) = self.current.as_mut().unwrap();
            let writer: &mut dyn FileWriter = match writer {
                ZarrChunkWriter::Shared(writer) => {
                    writer.seek(SeekFrom::Start(start)).map_err(|error| {
                        CheckpointError::FileSystem(FileSystemError::Io {
                            path: path.to_string(),
                            message: error.to_string(),
                        })
                    })?;
                    writer.as_mut()
                }
                ZarrChunkWriter::Sequential { writer, remaining } => {
                    if size - *remaining != start {
                        return Err(CheckpointError::InvalidArgument {
                            message: "a sequential Zarr chunk must be written in order".to_string(),
                        });
                    }
                    *remaining -= count + padding;
                    writer.as_mut()
                }
                ZarrChunkWriter::Encoded { bytes, .. } => {
                    if bytes.len() as u64 != start {
                        return Err(CheckpointError::InvalidArgument {
                            message: "a sequential Zarr chunk must be written in order".to_string(),
                        });
                    }

                    bytes.extend_from_slice(part);
                    bytes.resize(bytes.len() + padding as usize, 0);

                    // Release the object before the next array reserves a device transfer or conversion buffer.
                    if bytes.len() as u64 == size {
                        self.finish_chunk()?;
                    }

                    continue;
                }
            };

            writer.write_all(part).map_err(|error| CheckpointError::from_stream_error(&*path, error))?;

            while padding != 0 {
                self.directory.context().validate_not_canceled()?;
                let count = padding.min(ZEROES.len() as u64) as usize;
                writer
                    .write_all(&ZEROES[..count])
                    .map_err(|error| CheckpointError::from_stream_error(&*path, error))?;
                padding -= count as u64;
            }
        }

        Ok(())
    }

    fn finish(mut self: Box<Self>) -> Result<(), CheckpointError> {
        self.finish_chunk()
    }
}

/// Tracks how a process can write to one open chunk and what it must finish before moving on.
enum ZarrChunkWriter {
    /// A file that several processes can seek into and fill at disjoint offsets.
    Shared(Box<dyn SeekableFileWriter>),

    /// An object that one process must stream in full, in order.
    Sequential {
        /// Stream to the final chunk key.
        writer: Box<dyn FileWriter>,

        /// Bytes still required before publication, including any padding.
        remaining: u64,
    },

    /// One padded object, assembled in logical order before encoding its chunks.
    Encoded {
        /// Uncompressed bytes, including edge padding.
        bytes: Vec<u8>,

        /// Covers the object, its index and one chunk of codec scratch space through publication.
        reservation: MemoryReservation,
    },
}

/// Layout overrides for one array. A chunk shape takes precedence over split axes.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
struct ZarrArrayOptions {
    /// Explicit inner chunk extents.
    chunk_shape: Option<Vec<usize>>,

    /// Outer shard extents in elements for arrays that pack several chunks into one object.
    shard_shape: Option<Vec<usize>>,

    /// Dimensions the writer may split to meet the byte target, in priority order.
    preferred_split_axes: Option<Vec<usize>>,
}

/// Describes how [`ZarrFormat`] will store one array. The metadata and the chunk writer use the same grid.
struct ZarrArrayLayout {
    /// Original name used in metadata and array diagnostics.
    name: String,

    /// Zarr data type of the array.
    data_type: ZarrDataType,

    /// Escaped directory name of the child node.
    node_name: String,

    /// Logical shape before padding the edge chunks.
    shape: Vec<usize>,

    /// Logical size of the array, excluding padding.
    byte_count: u64,

    /// Regular grid of the stored objects.
    grid: ZarrGrid,

    /// How to encode each object, or `None` for plain little-endian bytes.
    encoding: Option<ZarrEncoding>,
}

impl ZarrArrayLayout {
    /// Creates the child directory and writes its metadata with the original array name.
    fn write_metadata(&self, directory: &FileSystemPath) -> Result<(), CheckpointError> {
        let node = directory.join(&self.node_name);
        node.create_directory()?;
        Ok(node.join(ZARR_METADATA_FILE_NAME).write(&self.metadata_bytes())?)
    }

    /// Returns the bytes of the array's `zarr.json` file, including the Ryft tag needed to interpret raw bits.
    fn metadata_bytes(&self) -> Vec<u8> {
        let mut attributes = json!({"ryft": {"name": self.name}});
        if let Some(tag) = self.data_type.tag {
            attributes["ryft"]["data_type"] = json!(tag);
        }

        encode_metadata(&json!({
            "zarr_format": 3,
            "node_type": "array",
            "shape": self.shape,
            "data_type": self.data_type.name,
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": self.grid.chunk_shape}},
            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
            "fill_value": self.data_type.fill_value(),
            "codecs": ZarrEncoding::codecs(self.encoding.as_ref()),
            "attributes": attributes,
        }))
    }

    /// Returns the chunk path after creating any missing ancestors. Other processes may create the same parents while
    /// opening neighboring chunks.
    fn chunk_path(&self, node: &FileSystemPath, chunk: u64) -> Result<FileSystemPath, CheckpointError> {
        let path = self.grid.path(node, &self.shape, '/', chunk);
        path.parent().unwrap().create_directory()?;
        Ok(path)
    }
}

/// Pairs a Ryft element type with its Zarr representation so the writer and reader agree on each element's width.
#[derive(Clone, Debug, PartialEq)]
struct ZarrDataType {
    /// Ryft data type of the elements.
    data_type: DataType,

    /// Zarr data type name (e.g., `float32` or `r8`).
    name: String,

    /// Ryft tag for a raw bits type, or [`None`] when the Zarr name alone identifies the type.
    tag: Option<&'static str>,

    /// Storage width of one element, rounded up to whole bytes.
    element_byte_count: usize,
}

impl ZarrDataType {
    /// Core and registered extension names that identify a Ryft type without a separate tag.
    const NAMES: &[(DataType, &str)] = &[
        (DataType::Boolean, "bool"),
        (DataType::I8, "int8"),
        (DataType::I16, "int16"),
        (DataType::I32, "int32"),
        (DataType::I64, "int64"),
        (DataType::U8, "uint8"),
        (DataType::U16, "uint16"),
        (DataType::U32, "uint32"),
        (DataType::U64, "uint64"),
        (DataType::F8E5M2, "float8_e5m2"),
        (DataType::F8E8M0FNU, "float8_e8m0fnu"),
        (DataType::F16, "float16"),
        (DataType::BF16, "bfloat16"),
        (DataType::F32, "float32"),
        (DataType::F64, "float64"),
        (DataType::C64, "complex64"),
        (DataType::C128, "complex128"),
    ];

    /// Uses a Zarr name when available. Otherwise, a raw bits representation requires a positive storage width and a
    /// Ryft tag that lets the reader recover the type.
    fn from_data_type(data_type: DataType) -> Result<Self, String> {
        let element_byte_count = ArrayAddressing::element_byte_width_for_data_type(data_type);
        if let Some(name) = Self::NAMES.iter().find_map(|&(candidate, name)| (candidate == data_type).then_some(name)) {
            return Ok(Self { data_type, name: name.to_string(), tag: None, element_byte_count });
        }

        let tag = data_type_tag(data_type)
            .filter(|_| element_byte_count > 0)
            .ok_or_else(|| format!("data type `{data_type}` has neither a Zarr name nor a data type tag"))?;

        Ok(Self { data_type, name: format!("r{}", element_byte_count * 8), tag: Some(tag), element_byte_count })
    }

    /// Resolves a Zarr name to its Ryft type. For raw bits, the tag must identify a type of the specified storage
    /// width. Other names determine the type independently of the tag.
    fn from_name(name: &str, tag: Option<&str>) -> Result<Self, String> {
        if let Some(bits) = name.strip_prefix('r') {
            if bits.parse::<usize>().is_err() {
                return Err(format!("unsupported data type `{name}`"));
            }

            let tag = tag.ok_or_else(|| format!("raw data type `{name}` needs the attribute `ryft.data_type`"))?;
            let data_type = data_type_from_tag(tag).ok_or_else(|| format!("unsupported data type tag `{tag}`"))?;
            let zarr_data_type = Self::from_data_type(data_type)?;
            if format!("r{}", zarr_data_type.element_byte_count * 8) != name {
                return Err(format!("raw data type `{name}` does not match the data type tag `{tag}`"));
            }

            return Ok(zarr_data_type);
        }

        Self::from_data_type(
            Self::NAMES
                .iter()
                .find_map(|&(data_type, candidate)| (candidate == name).then_some(data_type))
                .ok_or_else(|| format!("unsupported data type `{name}`"))?,
        )
    }

    /// Encodes the fill value corresponding to all-zero bits. `F8E8M0FNU` uses this pattern for its smallest scale.
    fn fill_value(&self) -> Value {
        match self.data_type {
            DataType::Token | DataType::Zero => unreachable!("these types have no Zarr representation"),
            DataType::Boolean => json!(false),
            DataType::I8
            | DataType::I16
            | DataType::I32
            | DataType::I64
            | DataType::U8
            | DataType::U16
            | DataType::U32
            | DataType::U64 => json!(0),
            DataType::F8E5M2 | DataType::BF16 | DataType::F16 | DataType::F32 | DataType::F64 => json!(0.0),
            DataType::F8E8M0FNU => json!(2.0f64.powi(-127)),
            DataType::C64 | DataType::C128 => json!([0.0, 0.0]),
            DataType::I1
            | DataType::I2
            | DataType::I4
            | DataType::U1
            | DataType::U2
            | DataType::U4
            | DataType::F4E2M1FN
            | DataType::F6E2M3FN
            | DataType::F6E3M2FN
            | DataType::F8E3M4
            | DataType::F8E4M3
            | DataType::F8E4M3FN
            | DataType::F8E4M3FNUZ
            | DataType::F8E4M3B11FNUZ
            | DataType::F8E5M2FNUZ
            | DataType::F8E5M3FNU => json!([0]),
        }
    }
}

/// Maps logical byte ranges of a stored array to the chunks that contain them.
#[derive(Clone, Debug)]
struct ZarrArrayStorage {
    /// Directory of the array node.
    node: FileSystemPath,

    /// Regular grid of the stored chunks.
    grid: ZarrGrid,

    /// How to find the bytes of an inner chunk when the object contains an index or a compressed frame.
    encoding: Option<ZarrEncoding>,

    /// Separator between chunk coordinates, either `/` or `.`.
    separator: char,
}

impl ZarrArrayStorage {
    /// Interprets the array metadata and reports validation errors against the node's `zarr.json` file.
    fn new(
        node: FileSystemPath,
        metadata: &Value,
        name: Option<&str>,
        offset: u64,
    ) -> Result<(ArrayDescriptor, Self), CheckpointError> {
        let path = node.join(ZARR_METADATA_FILE_NAME);
        Self::from_metadata(node, metadata, name, offset)
            .map_err(|message| CheckpointError::InvalidFile { path: path.to_string(), message })
    }

    /// Checks that the reader can interpret the chunks described by `metadata`. The descriptor starts at virtual byte
    /// `offset` and excludes padding. A name from the group takes precedence over the node's name.
    fn from_metadata(
        node: FileSystemPath,
        metadata: &Value,
        name: Option<&str>,
        offset: u64,
    ) -> Result<(ArrayDescriptor, Self), String> {
        validate_metadata(
            metadata,
            "array",
            &[
                "shape",
                "data_type",
                "fill_value",
                "chunk_grid",
                "chunk_key_encoding",
                "codecs",
                "storage_transformers",
                "dimension_names",
            ],
        )?;

        let name = name
            .or_else(|| metadata.pointer("/attributes/ryft/name").and_then(Value::as_str))
            .or_else(|| node.file_name())
            .ok_or("missing array name")?;

        let shape = extents(metadata.get("shape"), "shape")?;
        if let Some(names) = metadata.get("dimension_names")
            && !matches!(names, Value::Array(names) if names.len() == shape.len()
                && names.iter().all(|name| name.is_string() || name.is_null()))
        {
            return Err("field `dimension_names` must have one string or null per dimension".to_string());
        }

        let data_type_name =
            metadata.get("data_type").and_then(Value::as_str).ok_or("field `data_type` must be a string")?;
        let tag = metadata.pointer("/attributes/ryft/data_type").and_then(Value::as_str);
        let data_type = ZarrDataType::from_name(data_type_name, tag)?;

        // Zarr requires this field. Reads never synthesize missing chunks, so they do not need to decode its value.
        if metadata.get("fill_value").is_none() {
            return Err("field `fill_value` is missing".to_string());
        }

        if metadata.pointer("/chunk_grid/name") != Some(&json!("regular")) {
            return Err("only the `regular` chunk grid is supported".to_string());
        }

        let chunk_shape = extents(metadata.pointer("/chunk_grid/configuration/chunk_shape"), "chunk_shape")?;
        let grid = ZarrGrid::new(&shape, chunk_shape, data_type.data_type)?;
        let byte_count = array_byte_count(data_type.data_type, &shape).ok_or("array byte count overflows")?;
        let end = offset.checked_add(byte_count).ok_or("array offset overflows")?;

        let separator = match extension_name(&metadata["chunk_key_encoding"])? {
            "default" => match metadata.pointer("/chunk_key_encoding/configuration/separator") {
                None => '/',
                Some(separator) if separator == "/" => '/',
                Some(separator) if separator == "." => '.',
                Some(separator) => return Err(format!("unsupported chunk key separator {separator}")),
            },
            _ => return Err("only the `default` chunk key encoding is supported".to_string()),
        };

        let codecs = metadata.get("codecs").and_then(Value::as_array).ok_or("field `codecs` must be an array")?;
        let encoding = ZarrEncoding::from_codecs(&grid, &shape, &data_type, codecs)?;

        if let Some(transformers) = metadata.get("storage_transformers")
            && !matches!(transformers, Value::Array(entries) if entries.is_empty())
        {
            return Err("storage transformers are not supported".to_string());
        }

        let descriptor = ArrayDescriptor::new(name, data_type.data_type, shape, offset..end);
        Ok((descriptor, Self { node, grid, encoding, separator }))
    }

    /// Returns the requested logical bytes without padding. A single contiguous run goes straight from storage to the
    /// result. An empty range needs no storage access.
    fn read(&self, array: &ArrayDescriptor, range: Range<u64>) -> Result<Vec<u8>, CheckpointError> {
        self.node.context().validate_not_canceled()?;
        if range.is_empty() {
            return Ok(Vec::new());
        }

        if let Some(encoding) = &self.encoding {
            let mut bytes = read_buffer(&self.node, (range.end - range.start) as usize)?;
            encoding.read_ranges_into(self, array, &mut once(range), &mut bytes)?;
            return Ok(bytes);
        }

        let shape = array.shape();
        let span = self.grid.span(shape, range.start, range.end);
        if span.start + span.length == range.end {
            let path = self.grid.path(&self.node, shape, self.separator, span.chunk);
            return Ok(path.read_range(span.offset..span.offset + span.length)?);
        }

        let mut bytes = read_buffer(&self.node, (range.end - range.start) as usize)?;
        self.read_into(array, range, span, &mut bytes)?;
        Ok(bytes)
    }

    /// Fills `bytes` in the order of `ranges`, combining successive runs from the same chunk when they fit.
    /// A size mismatch or read error can leave the destination partially filled.
    fn read_ranges_into(
        &self,
        array: &ArrayDescriptor,
        ranges: &mut dyn Iterator<Item = Range<u64>>,
        mut bytes: &mut [u8],
    ) -> Result<(), CheckpointError> {
        if let Some(encoding) = &self.encoding {
            return encoding.read_ranges_into(self, array, ranges, bytes);
        }

        let shape = array.shape();
        let byte_count = array.byte_count();
        let mut ranges = ranges.peekable();
        while let Some(range) = ranges.next() {
            self.node.context().validate_not_canceled()?;
            let count = array.validate_read_range(&range)?;
            if count == 0 {
                continue;
            }

            if count > bytes.len() {
                return Err(CheckpointError::InvalidArgument {
                    message: "the byte ranges must exactly fill the destination".to_string(),
                });
            }

            // A row can itself cross chunk boundaries when the requested sharding differs from the stored grid.
            let first = self.grid.span(shape, range.start, byte_count);
            if count as u64 > first.length {
                self.read_into(array, range, first, &mut bytes[..count])?;
                bytes = &mut bytes[count..];
                continue;
            }

            // A combined read may include padding but no unrequested elements. Only the first and last rows can be
            // partial, so extend the read only after reaching the end of the current row.
            let mut last = first;
            let mut end = first.offset + count as u64;
            let mut length = count;
            while end == last.offset + last.length
                && let Some(next) = ranges.peek()
                && next.start == last.next
                && !next.is_empty()
            {
                let count = array.validate_read_range(next)?;
                let row = self.grid.span(shape, next.start, byte_count);
                if count as u64 > row.length {
                    break;
                }

                let next_end = row.offset + count as u64;
                if !read_fits(next_end - first.offset, length + count, bytes.len()) {
                    break;
                }

                length += count;
                end = next_end;
                last = row;

                ranges.next();
            }

            let path = self.grid.path(&self.node, shape, self.separator, first.chunk);
            let size = (end - first.offset) as usize;
            path.read_range_into(first.offset, &mut bytes[..size])?;

            // Move rows toward the front of the destination, skipping padding. Recomputing each offset avoids storing a
            // list of rows or allocating a second buffer.
            if size != length {
                let mut row = first;
                let mut written = 0;
                while row.start != last.start {
                    written += row.length as usize;
                    row = self.grid.span(shape, row.next, byte_count);
                    let start = (row.offset - first.offset) as usize;
                    let count = row.length.min((length - written) as u64) as usize;
                    bytes.copy_within(start..start + count, written);
                }
            }

            bytes = &mut bytes[length..];
        }

        if !bytes.is_empty() {
            return Err(CheckpointError::InvalidArgument {
                message: "the byte ranges must exactly fill the destination".to_string(),
            });
        }

        Ok(())
    }

    /// Walks a logical range in array order. The first run from each chunk reads all the requested rows in that chunk,
    /// even when other chunks' rows intervene in the result.
    fn read_into(
        &self,
        array: &ArrayDescriptor,
        range: Range<u64>,
        mut span: ZarrSpan,
        bytes: &mut [u8],
    ) -> Result<(), CheckpointError> {
        let shape = array.shape();
        let context = self.node.context();
        let is_concurrent = !self.node.filesystem().supports_shared_writes()
            && MemoryBudget::Read.limit(context) == usize::MAX
            && MemoryBudget::Read.capacity(context) == usize::MAX;
        let mut spans = Vec::new();
        loop {
            // A preceding run that overlaps the request has already filled these bytes.
            if span.previous_end <= range.start {
                if is_concurrent {
                    spans.push(span);
                } else {
                    let path = self.grid.path(&self.node, shape, self.separator, span.chunk);
                    self.grid.read_chunk(&path, 0, shape, &range, span, bytes)?;
                }
            }

            let start = span.start + span.length;
            if start == range.end {
                break;
            }

            span = self.grid.span(shape, start, range.end);
        }

        if let [span] = spans[..] {
            let path = self.grid.path(&self.node, shape, self.separator, span.chunk);
            return self.grid.read_chunk(&path, 0, shape, &range, span, bytes);
        }

        self.read_chunks(shape, &range, &spans, bytes)
    }

    /// Reads several chunks at once, each starting with one of `spans`. Object stores answer many requests at the same
    /// time, and each of them is much slower than the network. The caller copies the rows to their logical positions.
    fn read_chunks(
        &self,
        shape: &[usize],
        range: &Range<u64>,
        spans: &[ZarrSpan],
        bytes: &mut [u8],
    ) -> Result<(), CheckpointError> {
        let next = AtomicUsize::new(0);
        let capacity = bytes.len();
        let (sender, receiver) = sync_channel(0);
        thread::scope(|scope| {
            // An early return drops the receiver, which stops the threads after their current request.
            let receiver = receiver;
            for _ in 0..READ_CONCURRENCY.min(spans.len()) {
                let sender = sender.clone();
                let next = &next;
                let run = move || {
                    while let Some(&span) = spans.get(next.fetch_add(1, Ordering::Relaxed)) {
                        let path = self.grid.path(&self.node, shape, self.separator, span.chunk);
                        let mut following = Some(span);
                        while let Some(first) = following {
                            let run = self.grid.combined_run(shape, range, first, capacity);
                            following = (run.next < range.end).then(|| self.grid.span(shape, run.next, range.end));
                            let data = path
                                .context()
                                .validate_not_canceled()
                                .and_then(|()| path.read_range(first.offset..run.offset + run.length));
                            let is_failure = data.is_err();
                            if sender.send((first, run, data)).is_err() || is_failure {
                                return;
                            }
                        }
                    }
                };
                Builder::new().name("ryft-checkpoint-zarr-read".to_string()).spawn_scoped(scope, run).map_err(
                    |error| {
                        CheckpointError::FileSystem(FileSystemError::Io {
                            path: self.node.to_string(),
                            message: error.to_string(),
                        })
                    },
                )?;
            }

            // The loop ends once all threads have dropped their senders.
            drop(sender);
            for (first, last, data) in &receiver {
                self.grid.copy_rows(shape, range, first, last, &data?, bytes);
            }

            Ok(())
        })
    }
}

/// The inner chunk grid and the buffers needed to transform one object. Plain chunks bypass this path so an
/// uncompressed file of any size can still stream through a small buffer.
#[derive(Clone, Debug)]
struct ZarrEncoding {
    /// Logical grid of independently readable chunks.
    chunks: ZarrGrid,

    /// Number of entries in the trailing index, or zero for a standalone frame.
    entries: usize,

    /// Compression level recorded in the chunk codec, if present.
    level: Option<i32>,

    /// Whether each frame must include its own checksum.
    #[cfg(feature = "zstd")]
    checksum: bool,

    /// Maximum encoded size of a single inner chunk.
    maximum_encoded_bytes: usize,

    /// Space for a single index, validation scratch and one encoded and decoded chunk.
    read_bytes: usize,

    /// Space for one padded object, its index and the buffers to encode one chunk.
    write_bytes: usize,
}

impl ZarrEncoding {
    /// Validates the relationship between the object and chunk grids before computing any allocation sizes.
    fn new(
        grid: &ZarrGrid,
        chunks: ZarrGrid,
        indexed: bool,
        level: Option<i32>,
        checksum: bool,
    ) -> Result<Option<Self>, String> {
        if !indexed && level.is_none() {
            return Ok(None);
        }

        if grid.chunk_shape.iter().zip(&chunks.chunk_shape).any(|(outer, inner)| outer % inner != 0) {
            return Err("each shard extent must be a multiple of the corresponding chunk extent".to_string());
        }

        let overflow = "the Zarr codec buffers are too large";
        let object = usize::try_from(grid.chunk_byte_count)
            .ok()
            .filter(|&size| size <= isize::MAX as usize)
            .ok_or(overflow)?;
        let size = chunks.chunk_byte_count as usize;
        let entries = if indexed { object / size } else { 0 };
        let index = if indexed { ShardIndex::byte_count(entries)? } else { 0 };

        #[cfg(feature = "zstd")]
        let maximum_encoded_bytes = if level.is_some() { encoded_bound(size) } else { size };
        #[cfg(not(feature = "zstd"))]
        let maximum_encoded_bytes = {
            let _ = checksum;
            size
        };

        let compressed = if level.is_some() { maximum_encoded_bytes } else { 0 };
        let scratch = index.checked_add(compressed).ok_or(overflow)?;
        let read_bytes = scratch
            .checked_add(if level.is_some() { size } else { 0 })
            .and_then(|bytes| bytes.checked_add(entries * size_of::<usize>()))
            .ok_or(overflow)?;
        let write_bytes = scratch
            .checked_add(object)
            .and_then(|bytes| bytes.checked_add(if indexed { size } else { 0 }))
            .ok_or(overflow)?;

        Ok(Some(Self {
            chunks,
            entries,
            level,
            #[cfg(feature = "zstd")]
            checksum,
            maximum_encoded_bytes,
            read_bytes,
            write_bytes,
        }))
    }

    /// Parses either a plain chunk codec chain or a single indexed shard containing that same chain.
    fn from_codecs(
        grid: &ZarrGrid,
        shape: &[usize],
        data_type: &ZarrDataType,
        codecs: &[Value],
    ) -> Result<Option<Self>, String> {
        let indexed = codecs.len() == 1 && extension_name(&codecs[0])? == "sharding_indexed";
        let (chunks, codecs) = if indexed {
            let configuration = &codecs[0]["configuration"];
            let index_codecs = &configuration["index_codecs"];
            if configuration.get("index_location").is_some_and(|location| location != "end")
                || index_codecs.as_array().is_none_or(|chain| chain.len() != 2)
                || extension_name(&index_codecs[0])? != "bytes"
                || index_codecs[0]["configuration"]["endian"] != "little"
                || extension_name(&index_codecs[1])? != "crc32c"
            {
                return Err("expected a trailing little-endian shard index with a CRC32C checksum".to_string());
            }

            let inner = extents(configuration.get("chunk_shape"), "chunk_shape")?;
            let chunks = ZarrGrid::new(shape, inner, data_type.data_type)?;
            let codecs = configuration["codecs"].as_array().ok_or("field `codecs` must be an array")?;
            (chunks, codecs.as_slice())
        } else {
            (grid.clone(), codecs)
        };

        let Some((bytes, remaining)) = codecs.split_first() else {
            return Err("exactly one `bytes` codec is supported".to_string());
        };
        let name = extension_name(bytes)?;
        if name != "bytes" {
            return Err(format!("unsupported codec `{name}`"));
        }

        match bytes.pointer("/configuration/endian") {
            Some(endian) if endian == "little" => {}
            None if data_type.element_byte_count == 1 => {}
            _ => return Err("the `bytes` codec must use little-endian byte order".to_string()),
        }

        let (level, checksum) = match remaining {
            [] => (None, false),
            #[cfg(feature = "zstd")]
            [codec] if extension_name(codec)? == "zstd" => {
                let configuration = &codec["configuration"];
                let level = configuration["level"]
                    .as_i64()
                    .and_then(|value| i32::try_from(value).ok())
                    .ok_or("the Zstandard level must be an integer")?;
                validate_level(level)?;

                let checksum = match configuration.get("checksum") {
                    Some(value) => value.as_bool().ok_or("the Zstandard checksum flag must be a boolean")?,
                    None => false,
                };

                (Some(level), checksum)
            }
            #[cfg(not(feature = "zstd"))]
            [codec] if extension_name(codec)? == "zstd" => {
                return Err("reading Zstandard chunks requires the `zstd` feature".to_string());
            }
            [codec] => return Err(format!("unsupported codec `{}`", extension_name(codec)?)),
            _ => return Err("unsupported Zarr codec chain".to_string()),
        };

        Self::new(grid, chunks, indexed, level, checksum)
    }

    /// Describes the codecs in encoding order. A shard index always uses little-endian offsets and a CRC32C checksum.
    fn codecs(encoding: Option<&Self>) -> Value {
        let bytes = json!({"name": "bytes", "configuration": {"endian": "little"}});
        let mut codecs = vec![bytes.clone()];
        if let Some(encoding) = encoding {
            if let Some(level) = encoding.level {
                codecs.push(json!({"name": "zstd", "configuration": {"level": level, "checksum": true}}));
            }

            if encoding.entries != 0 {
                return json!([{"name": "sharding_indexed", "configuration": {
                    "chunk_shape": encoding.chunks.chunk_shape,
                    "codecs": codecs,
                    "index_codecs": [bytes, {"name": "crc32c"}],
                    "index_location": "end",
                }}]);
            }
        }

        Value::Array(codecs)
    }

    /// Maps a row-major chunk number to its storage object and the chunk's index within that object.
    fn location(&self, shape: &[usize], grid: &ZarrGrid, mut chunk: u64) -> (u64, usize) {
        if self.entries == 0 {
            return (chunk, 0);
        }

        let (mut object, mut index) = (0, 0);
        let (mut stride, mut inner_stride) = (1, 1);
        for ((&extent, &outer), &inner) in shape.iter().zip(&grid.chunk_shape).zip(&self.chunks.chunk_shape).rev() {
            let count = extent.div_ceil(inner) as u64;
            let coordinate = (chunk % count) as usize;
            chunk /= count;

            let per_shard = outer / inner;
            object += (coordinate / per_shard) as u64 * stride;
            index += (coordinate % per_shard) * inner_stride;
            stride *= extent.div_ceil(outer) as u64;
            inner_stride *= per_shard;
        }

        (object, index)
    }

    /// Reads only the index suffix. A damaged index fails the read before any offsets are used.
    fn read_index(&self, path: &FileSystemPath) -> Result<Option<ShardIndex>, CheckpointError> {
        if self.entries == 0 {
            return Ok(None);
        }

        let end = path.size()?;
        let length = ShardIndex::byte_count(self.entries).unwrap() as u64;
        let start = end.checked_sub(length).ok_or_else(|| CheckpointError::InvalidFile {
            path: path.to_string(),
            message: "the Zarr shard is shorter than its index".to_string(),
        })?;

        ShardIndex::decode(path.read_range(start..end)?, start)
            .map(Some)
            .map_err(|message| CheckpointError::InvalidFile { path: path.to_string(), message })
    }

    /// Validates the encoded length before allocating a buffer for a frame or an uncompressed inner chunk.
    fn stored_range(
        &self,
        path: &FileSystemPath,
        index: Option<&ShardIndex>,
        entry: usize,
    ) -> Result<Range<u64>, CheckpointError> {
        let range = match index {
            Some(index) => index
                .range(entry)
                .map_err(|message| CheckpointError::InvalidFile { path: path.to_string(), message })?,
            None => 0..path.size()?,
        };

        let length = range.end - range.start;
        let size = self.chunks.chunk_byte_count;
        if length > self.maximum_encoded_bytes as u64 || (self.level.is_none() && length != size) {
            return Err(CheckpointError::InvalidFile {
                path: path.to_string(),
                message: format!("invalid stored length of {length} bytes for a {size}-byte chunk"),
            });
        }

        Ok(range)
    }

    /// Keeps one index and one decoded chunk for the duration of this gather. Copy all intersecting rows of a chunk
    /// on the first visit, even when the next logical row starts in a different storage object.
    fn read_ranges_into(
        &self,
        storage: &ZarrArrayStorage,
        array: &ArrayDescriptor,
        ranges: &mut dyn Iterator<Item = Range<u64>>,
        mut bytes: &mut [u8],
    ) -> Result<(), CheckpointError> {
        let context = storage.node.context();
        let shape = array.shape();
        let mut reservation = None;
        let mut current = None;

        #[cfg(feature = "zstd")]
        let mut decoded = None;

        let mut ranges = ranges.peekable();
        while let Some(range) = ranges.next() {
            let count = array.validate_read_range(&range)?;
            if count > bytes.len() {
                return Err(CheckpointError::InvalidArgument {
                    message: "the byte ranges must exactly fill the destination".to_string(),
                });
            }

            // A column shard requests the same columns of successive rows. Process one band of rows together so that
            // crossing several chunks per row still fetches each frame and index just once per band.
            let mut rows = 1;
            let stride = self.chunks.row_bytes;
            if count != 0 && self.chunks.outer_rank > 0 && count as u64 <= stride - range.start % stride {
                let axis = self.chunks.outer_rank - 1;
                let row = (range.start / stride % shape[axis] as u64) as usize;
                let height = self.chunks.chunk_shape[axis];
                let remaining = (height - row % height).min(shape[axis] - row);
                while rows < remaining && rows < bytes.len() / count {
                    let start = range.start + rows as u64 * stride;
                    if ranges.next_if_eq(&(start..start + count as u64)).is_none() {
                        break;
                    }

                    rows += 1;
                }
            }

            let (target, rest) = bytes.split_at_mut(rows * count);
            bytes = rest;
            let mut start = range.start;
            while start < range.end {
                context.validate_not_canceled()?;
                let span = self.chunks.span(shape, start, range.end);
                start += span.length;
                if span.previous_end > range.start {
                    continue;
                }

                // Hold scratch from the first non-empty read until the last cached index and decoded chunk are dropped.
                // An empty gather needs neither buffer.
                if reservation.is_none() {
                    reservation = Some(MemoryBudget::Read.reserve(context, self.read_bytes)?);
                }

                let (object, entry) = self.location(shape, &storage.grid, span.chunk);
                if current.as_ref().is_none_or(|(previous, _, _)| *previous != object) {
                    // The read budget covers one index. Release it before fetching the next one.
                    drop(current.take());
                    let path = storage.grid.path(&storage.node, shape, storage.separator, object);
                    let index = self.read_index(&path)?;
                    current = Some((object, path, index));
                }

                let (_, path, index) = current.as_ref().unwrap();

                #[cfg(feature = "zstd")]
                if self.level.is_some() {
                    if decoded.as_ref().is_none_or(|(chunk, _)| *chunk != span.chunk) {
                        // The previous decoded buffer must be gone before the next frame arrives.
                        drop(decoded.take());
                        let stored = self.stored_range(path, index.as_ref(), entry)?;
                        let frame = path.read_range(stored)?;
                        let contents = decode(&frame, self.chunks.chunk_byte_count as usize, self.checksum)
                            .map_err(|message| CheckpointError::InvalidFile { path: path.to_string(), message })?;
                        decoded = Some((span.chunk, contents));
                    }

                    let (_, contents) = decoded.as_ref().unwrap();
                    if rows > 1 {
                        let width = self.chunks.chunk_row_bytes as usize;
                        for (index, row) in target.chunks_exact_mut(count).enumerate() {
                            let offset = span.offset as usize + index * width;
                            row[span.destination(range.start)]
                                .copy_from_slice(&contents[offset..offset + span.length as usize]);
                        }
                        continue;
                    }

                    let mut row = span;
                    loop {
                        let offset = row.offset as usize;
                        target[row.destination(range.start)]
                            .copy_from_slice(&contents[offset..offset + row.length as usize]);
                        if row.next >= range.end {
                            break;
                        }

                        row = self.chunks.span(shape, row.next, range.end);
                    }

                    continue;
                }

                let stored = self.stored_range(path, index.as_ref(), entry)?;
                if rows == 1 {
                    self.chunks.read_chunk(path, stored.start, shape, &range, span, target)?;
                } else {
                    for (index, row) in target.chunks_exact_mut(count).enumerate() {
                        context.validate_not_canceled()?;
                        let offset = stored.start + span.offset + index as u64 * self.chunks.chunk_row_bytes;
                        path.read_range_into(offset, &mut row[span.destination(range.start)])?;
                    }
                }
            }
        }

        if !bytes.is_empty() {
            return Err(CheckpointError::InvalidArgument {
                message: "the byte ranges must exactly fill the destination".to_string(),
            });
        }

        Ok(())
    }

    /// Streams complete inner chunks in grid order, followed by the index. Until the index and all data have been
    /// written successfully the multipart writer must remain uncommitted.
    fn write(
        &self,
        path: &FileSystemPath,
        layout: &ZarrArrayLayout,
        bytes: &[u8],
        #[cfg(feature = "zstd")] mut compressor: Option<&mut Compressor<'_>>,
    ) -> Result<(), CheckpointError> {
        let mut writer = path.writer()?;
        let mut index = (self.entries != 0).then(|| ShardIndex::new(self.entries));
        let mut offset = 0;
        let mut write_chunk = |chunk: &[u8]| -> Result<(), CheckpointError> {
            path.context().validate_not_canceled()?;

            #[cfg(feature = "zstd")]
            let compressed;
            #[cfg(feature = "zstd")]
            let chunk = if let Some(compressor) = &mut compressor {
                compressed = compressor.compress(chunk).map_err(|error| CheckpointError::InvalidArray {
                    name: layout.name.clone(),
                    message: format!("cannot compress Zstandard chunk: {error}"),
                })?;
                &compressed[..]
            } else {
                chunk
            };

            writer.write_all(chunk).map_err(|error| CheckpointError::from_stream_error(path, error))?;
            if let Some(index) = &mut index {
                index.push(offset, chunk.len() as u64);
                offset += chunk.len() as u64;
            }

            Ok(())
        };

        if self.entries == 0 {
            write_chunk(bytes)?;
        } else {
            let addressing = ArrayAddressing::new(ArrayType::new_static(
                layout.data_type.data_type,
                layout.grid.chunk_shape.clone(),
            ))?;
            let size = self.chunks.chunk_byte_count as usize;
            let mut chunk = Vec::with_capacity(size);
            for_each_chunk_range(&addressing, &self.chunks.chunk_shape, |_, range| {
                chunk.extend_from_slice(&bytes[range.start as usize..range.end as usize]);
                if chunk.len() == size {
                    write_chunk(&chunk)?;
                    chunk.clear();
                }

                Ok(())
            })?;
        }

        if let Some(index) = index {
            path.context().validate_not_canceled()?;
            writer.write_all(&index.encode()).map_err(|error| CheckpointError::from_stream_error(path, error))?;
        }

        Ok(writer.finish()?)
    }
}

/// Maps between the logical array and its padded chunk files. Readers and writers share the same row boundaries
/// so that a split along an inner dimension places each byte at the same offset in both directions.
#[derive(Clone, Debug)]
struct ZarrGrid {
    /// Fixed shape of each stored chunk, including padding.
    chunk_shape: Vec<usize>,

    /// Number of bytes in a full chunk.
    chunk_byte_count: u64,

    /// Number of dimensions that index rows. Each row spans the innermost dimension where the array and chunk extents
    /// differ, plus all trailing dimensions. Zero means the entire array is one logical row.
    outer_rank: usize,

    /// Width of a row in the logical array.
    row_bytes: u64,

    /// Width of a row in a chunk, including padding.
    chunk_row_bytes: u64,
}

impl ZarrGrid {
    /// Checks the rank, positive chunk extents and byte counts even for an empty array. A padded chunk can overflow
    /// even when the logical array fits.
    fn new(shape: &[usize], chunk_shape: Vec<usize>, data_type: DataType) -> Result<Self, String> {
        if chunk_shape.len() != shape.len() || chunk_shape.contains(&0) {
            return Err("the chunk shape must have one positive extent per dimension".to_string());
        }

        let chunk_byte_count =
            array_byte_count(data_type, &chunk_shape).ok_or_else(|| "chunk byte count overflows".to_string())?;

        // Fold matching trailing dimensions into each row. For scalars and splits along the leading dimension, one
        // division with remainder then gives both the chunk index and the byte offset.
        let outer_rank = shape.iter().zip(&chunk_shape).rposition(|(n, k)| n != k).unwrap_or(0);
        let row_bytes = array_byte_count(data_type, &shape[outer_rank..])
            .ok_or_else(|| "array byte count overflows".to_string())?;
        let chunk_row_bytes = array_byte_count(data_type, &chunk_shape[outer_rank..]).unwrap();

        Ok(Self { chunk_shape, chunk_byte_count, outer_rank, row_bytes, chunk_row_bytes })
    }

    /// Expands a row-major chunk index into a path under `node`. A scalar has no coordinates, so its key is `c`.
    fn path(&self, node: &FileSystemPath, shape: &[usize], separator: char, mut chunk: u64) -> FileSystemPath {
        let mut key = String::from("c");
        if self.outer_rank == 0 {
            for _ in shape {
                write!(key, "{separator}{chunk}").unwrap();
                chunk = 0;
            }
            return node.join(key);
        }

        let mut count = shape
            .iter()
            .zip(&self.chunk_shape)
            .map(|(&extent, &size)| extent.div_ceil(size) as u64)
            .product::<u64>();
        for (&extent, &size) in shape.iter().zip(&self.chunk_shape) {
            count /= extent.div_ceil(size) as u64;
            write!(key, "{separator}{}", chunk / count).unwrap();
            chunk %= count;
        }

        node.join(key)
    }

    /// Finds the longest prefix of `start..end` contiguous in both the array and a single chunk. For a grid split
    /// across columns, the neighboring rows of that chunk can be far apart in the logical array.
    fn span(&self, shape: &[usize], start: u64, end: u64) -> ZarrSpan {
        let column = if self.outer_rank == 0 { start } else { start % self.row_bytes };
        let offset = column % self.chunk_row_bytes;
        let length = (self.chunk_row_bytes - offset).min(self.row_bytes - column);
        let mut span = ZarrSpan {
            start,
            chunk: column / self.chunk_row_bytes,
            offset,
            length: length.min(end - start),
            padding: self.chunk_row_bytes - offset - length,
            previous_end: 0,
            next: u64::MAX,
        };

        if self.outer_rank == 0 {
            return span;
        }

        let mut row = start / self.row_bytes;
        let mut stride = self.row_bytes;
        let mut file_stride = self.chunk_row_bytes;
        let mut chunk_stride = self.row_bytes.div_ceil(self.chunk_row_bytes);

        // In the logical array, the gap between rows of one chunk includes the columns in other chunks. Carrying into
        // an outer dimension also skips the rows assigned to other chunks along that dimension.
        let mut gap = self.row_bytes - offset - length;
        for dimension in (0..self.outer_rank).rev() {
            let extent = shape[dimension] as u64;
            let size = self.chunk_shape[dimension] as u64;
            let coordinate = row % extent;
            row /= extent;
            let local = coordinate % size;
            let used = size.min(extent - (coordinate - local));
            span.chunk += coordinate / size * chunk_stride;
            span.offset += local * file_stride;

            // The first coordinate that can advance gives the next row in this chunk. Until then, account for padded
            // rows in the file separately from the gap in the logical array.
            if span.previous_end == 0 && local > 0 {
                span.previous_end = start - offset - gap;
            }

            if span.next == u64::MAX {
                if local + 1 < used {
                    span.next = start + length + gap;
                } else {
                    span.padding += (size - used) * file_stride;
                }
            }

            gap += (extent - used) * stride;
            stride *= extent;
            file_stride *= size;
            chunk_stride *= extent.div_ceil(size);
        }

        span
    }

    /// Copies the requested rows of one chunk into their logical positions. Limit each read, including padding, to the
    /// request size because another writer may have chosen chunks much larger than the array.
    fn read_chunk(
        &self,
        path: &FileSystemPath,
        base: u64,
        shape: &[usize],
        range: &Range<u64>,
        mut first: ZarrSpan,
        bytes: &mut [u8],
    ) -> Result<(), CheckpointError> {
        // Combining rows from a chunk needs a second buffer. When the caller limits read memory, let it reserve the
        // whole budget for its destination and fill each row directly.
        let context = path.context();
        let combine = MemoryBudget::Read.capacity(context) == usize::MAX;
        loop {
            context.validate_not_canceled()?;
            let last = if combine { self.combined_run(shape, range, first, bytes.len()) } else { first };

            if first.start == last.start {
                path.read_range_into(base + first.offset, &mut bytes[first.destination(range.start)])?;
            } else {
                let end = last.offset + last.length;

                // Count the whole read, including gaps between rows, until the last row reaches its destination.
                let _reservation = MemoryBudget::Read.reserve(context, (end - first.offset) as usize)?;
                let data = path.read_range(base + first.offset..base + end)?;
                self.copy_rows(shape, range, first, last, &data, bytes);
            }

            if last.next >= range.end {
                return Ok(());
            }

            first = self.span(shape, last.next, range.end);
        }
    }

    /// Returns the last row of a chunk that one read of at most `capacity` bytes can fetch together with `first`.
    fn combined_run(&self, shape: &[usize], range: &Range<u64>, first: ZarrSpan, capacity: usize) -> ZarrSpan {
        let mut last = first;
        let mut length = first.length as usize;
        while last.next < range.end {
            let next = self.span(shape, last.next, range.end);
            length += next.length as usize;
            if !read_fits(next.offset + next.length - first.offset, length, capacity) {
                break;
            }
            last = next;
        }
        last
    }

    /// Copies the rows of a chunk from `first` to `last` to their logical positions in `bytes`. The `data` starts with
    /// the first row and includes the gaps between rows.
    fn copy_rows(
        &self,
        shape: &[usize],
        range: &Range<u64>,
        first: ZarrSpan,
        last: ZarrSpan,
        data: &[u8],
        bytes: &mut [u8],
    ) {
        let mut span = first;
        loop {
            let source = (span.offset - first.offset) as usize;
            bytes[span.destination(range.start)].copy_from_slice(&data[source..source + span.length as usize]);
            if span.start == last.start {
                return;
            }
            span = self.span(shape, span.next, range.end);
        }
    }
}

/// A run of bytes contiguous in both the logical array and one chunk. Logical offsets skip padding, while file offsets
/// include it.
#[derive(Copy, Clone)]
struct ZarrSpan {
    /// Byte offset of the run in the logical array.
    start: u64,

    /// Row-major index of the chunk.
    chunk: u64,

    /// Byte offset of the run in the padded chunk file.
    offset: u64,

    /// Number of logical bytes in the run, capped at the end of the request.
    length: u64,

    /// Padding after the complete run in the chunk, including any unused rows at the edge.
    padding: u64,

    /// Exclusive logical end of the preceding run in this chunk, or zero for the first.
    previous_end: u64,

    /// Logical start of the next run in this chunk, or `u64::MAX` after its last row.
    next: u64,
}

impl ZarrSpan {
    /// Converts the span's logical offset to a slice range in the result of a read beginning at `start`.
    fn destination(self, start: u64) -> Range<usize> {
        let offset = (self.start - start) as usize;
        offset..offset + self.length as usize
    }
}

/// Allows a combined read only if it fits the destination and carries at least as much data as padding.
/// Otherwise, a request for a narrow edge of a large chunk could transfer mostly padding.
fn read_fits(physical_bytes: u64, logical_bytes: usize, capacity: usize) -> bool {
    let padding = physical_bytes - logical_bytes as u64;
    physical_bytes <= capacity as u64 && padding <= logical_bytes as u64
}

/// Calls `function` with each index below `count` and returns the results in this order. Up to `concurrency` threads
/// share the calls, including the caller. No more calls start after the first failure, which becomes the result.
fn map_concurrently<T: Send>(
    count: usize,
    concurrency: usize,
    function: impl Fn(usize) -> Result<T, CheckpointError> + Sync,
) -> Result<Vec<T>, CheckpointError> {
    let next = AtomicUsize::new(0);
    let failure = OnceLock::new();
    let run = || {
        let mut results = Vec::new();
        while failure.get().is_none() {
            let index = next.fetch_add(1, Ordering::Relaxed);
            if index >= count {
                break;
            }
            match function(index) {
                Ok(result) => results.push((index, result)),
                Err(error) => drop(failure.get_or_init(|| error)),
            }
        }
        results
    };

    let mut results = thread::scope(|scope| {
        // The caller and the other threads take over the calls of a thread that does not start.
        let spawn = |_| Builder::new().name("ryft-checkpoint-zarr".to_string()).spawn_scoped(scope, &run).ok();
        let threads = (1..concurrency.min(count)).map_while(spawn).collect::<Vec<_>>();
        let mut results = run();
        for thread in threads {
            results.extend(thread.join().unwrap_or_else(|panic| resume_unwind(panic)));
        }
        results
    });

    if let Some(error) = failure.into_inner() {
        return Err(error);
    }

    results.sort_unstable_by_key(|&(index, _)| index);
    Ok(results.into_iter().map(|(_, result)| result).collect())
}

/// Creates one child directory per array in the existing group and calls `produce` in specification order. The `write`
/// callback receives the path and bytes for each metadata file or chunk. It can write borrowed bytes immediately or
/// take ownership of the bytes before handing them to a worker.
fn write_arrays<'o>(
    directory: &FileSystemPath,
    specifications: &[ArraySpecification],
    layouts: &[ZarrArrayLayout],
    produce: &mut dyn FnMut(usize) -> Result<Cow<'o, Array>, CheckpointError>,
    write: &mut dyn FnMut(FileSystemPath, Cow<'_, [u8]>) -> Result<(), CheckpointError>,
) -> Result<(), CheckpointError> {
    let context = directory.context();
    for (index, (specification, layout)) in specifications.iter().zip(layouts).enumerate() {
        context.validate_not_canceled()?;
        let node = directory.join(&layout.node_name);
        node.create_directory()?;
        write(node.join(ZARR_METADATA_FILE_NAME), Cow::Owned(layout.metadata_bytes()))?;

        let array = produce(index)?;
        specification.validate_array(&array)?;

        let bytes = little_endian_bytes(&array)?;
        if bytes.is_empty() {
            continue;
        }

        // This path handles plain chunks split along the leading dimension. The final chunk may need padding.
        let chunk_byte_count = layout.grid.chunk_byte_count as usize;
        if bytes.len() == chunk_byte_count {
            // Let the writer reuse the allocation if converting to logical order already produced the whole chunk.
            write(layout.chunk_path(&node, 0)?, bytes)?;
            continue;
        }

        // Count the conversion buffer once while its chunks borrow from it. A short final chunk needs a separate buffer
        // for zero padding.
        let _conversion = matches!(bytes, Cow::Owned(_)).then(|| MemoryReservation::uncharged(context, bytes.len()));
        for (chunk, contents) in bytes.chunks(chunk_byte_count).enumerate() {
            context.validate_not_canceled()?;
            let contents = if contents.len() == chunk_byte_count {
                Cow::Borrowed(contents)
            } else {
                let mut padded = vec![0; chunk_byte_count];
                padded[..contents.len()].copy_from_slice(contents);
                Cow::Owned(padded)
            };

            write(layout.chunk_path(&node, chunk as u64)?, contents)?;
        }
    }

    Ok(())
}

/// Checks the node kind and the [Zarr extension rules](https://zarr-specs.readthedocs.io/en/latest/v3/core/). An
/// unfamiliar field can affect how bytes are interpreted unless it explicitly permits readers to skip it.
fn validate_metadata(metadata: &Value, kind: &str, fields: &[&str]) -> Result<(), String> {
    if metadata["zarr_format"] != 3 || metadata["node_type"] != kind {
        return Err(format!("the metadata does not describe a Zarr v3 {kind}"));
    }

    if metadata.get("attributes").is_some_and(|attributes| !attributes.is_object()) {
        return Err("field `attributes` must be an object".to_string());
    }

    for (name, value) in metadata.as_object().unwrap() {
        if !matches!(name.as_str(), "zarr_format" | "node_type" | "attributes")
            && !fields.contains(&name.as_str())
            && value["must_understand"] != false
        {
            return Err(format!("unsupported required Zarr field `{name}`"));
        }
    }

    Ok(())
}

/// Resolves a Zarr extension specified by a name alone or by an object with optional configuration.
fn extension_name(extension: &Value) -> Result<&str, String> {
    if extension.get("configuration").is_some_and(|configuration| !configuration.is_object()) {
        return Err("the Zarr extension configuration must be an object".to_string());
    }
    extension
        .as_str()
        .or_else(|| extension["name"].as_str())
        .ok_or_else(|| "a Zarr extension must be a string or an object with a string `name`".to_string())
}

/// Parses an array shape or grid shape without truncating extents on platforms with smaller pointers.
fn extents(value: Option<&Value>, field: &str) -> Result<Vec<usize>, String> {
    value
        .and_then(Value::as_array)
        .and_then(|extents| extents.iter().map(|extent| usize::try_from(extent.as_u64()?).ok()).collect())
        .ok_or_else(|| format!("field `{field}` must be an array of non-negative integers"))
}

/// Encodes group or array metadata as indented JSON for inspection on disk.
fn encode_metadata(metadata: &Value) -> Vec<u8> {
    to_vec_pretty(metadata).unwrap()
}

/// Maps a non-empty array name to one child directory as described in [Names](self#names). Escaping a literal `%` keeps
/// the names `a/x` and `a%2Fx` distinct.
fn encode_node_name(name: &str) -> Result<String, String> {
    if name.is_empty() {
        return Err("array names must not be empty".to_string());
    }

    let only_periods = name.bytes().all(|byte| byte == b'.');
    let reserved = name.eq_ignore_ascii_case(ZARR_METADATA_FILE_NAME);
    let mut encoded = String::with_capacity(name.len());
    for (index, character) in name.char_indices() {
        let escape = match character {
            '%' | '/' | '\\' => true,
            '.' => only_periods || reserved,
            '_' => index == 0 && name.starts_with("__"),
            _ => false,
        };

        if escape {
            write!(encoded, "%{:02X}", character as u32).unwrap();
        } else {
            encoded.push(character);
        }
    }

    Ok(encoded)
}

#[cfg(test)]
mod tests {
    use std::fs::{read, remove_file};
    use std::path::{Path, PathBuf};
    use std::sync::Barrier;

    use pretty_assertions::assert_eq;
    use serde_json::from_slice;

    use ryft_core::{
        Complex, Layout, MemoryLimits, StridedLayout, TransferContext, Typed, bf16, f4e2m1fn, f8e4m3fn, f16,
    };

    use crate::statistics::StatisticsReporter;
    use crate::tests::RecordingFileSystem;
    use crate::{
        CheckpointOperation, CheckpointableLoader, CheckpointableSaver, HostArrayHandler, ParameterizedHandler,
        ParameterizedMetadata,
    };

    #[cfg(feature = "object-store")]
    use crate::tests::test_object_store_root;

    use super::*;

    /// Saves the test arrays in order, borrowing each array when the format requests it.
    fn write(format: ZarrFormat, directory: &FileSystemPath, arrays: &[(&str, Array)]) -> Result<(), CheckpointError> {
        let specifications = arrays
            .iter()
            .map(|(name, array)| ArraySpecification::new(*name, array.r#type().into_owned()))
            .collect::<Vec<_>>();
        format.write(directory, &specifications, &mut |index| Ok(Cow::Borrowed(&arrays[index].1)))
    }

    /// Reads a local `zarr.json` file independently of the Zarr reader.
    fn read_metadata(path: &Path) -> Value {
        from_slice(&read(path).unwrap()).unwrap()
    }

    /// Replaces the group or array metadata and checks the path and error message reported by the reader.
    fn check_invalid_metadata(directory: &FileSystemPath, path: &FileSystemPath, metadata: &Value, expected: &str) {
        path.write(&encode_metadata(metadata)).unwrap();
        assert!(matches!(
            ZarrCheckpoint::open(directory),
            Err(CheckpointError::InvalidFile { path: source, message })
                if source == path.to_string() && message == expected,
        ));
    }

    /// Replaces the default grid with chunks split along both inner dimensions and keys separated by dots. The value 99
    /// marks padding so any padding that reaches the result differs from the original values.
    fn write_multidimensional_grid(directory: &FileSystemPath) -> Array {
        let node = directory.join("stack");
        let values = (1u16..=30).collect::<Vec<_>>();
        let array = Array::from_elements(ArrayType::new_static(DataType::U16, [2, 3, 5]), &values).unwrap();
        write(ZarrFormat::new(), directory, &[("stack", array.clone())]).unwrap();

        let path = node.join("zarr.json");
        let mut metadata = read_metadata(path.path());
        metadata["chunk_grid"]["configuration"]["chunk_shape"] = json!([2, 2, 3]);
        metadata["chunk_key_encoding"]["configuration"]["separator"] = json!(".");
        path.write(&encode_metadata(&metadata)).unwrap();
        for (key, elements) in [
            ("c.0.0.0", [1, 2, 3, 6, 7, 8, 16, 17, 18, 21, 22, 23]),
            ("c.0.0.1", [4, 5, 99, 9, 10, 99, 19, 20, 99, 24, 25, 99]),
            ("c.0.1.0", [11, 12, 13, 99, 99, 99, 26, 27, 28, 99, 99, 99]),
            ("c.0.1.1", [14, 15, 99, 99, 99, 99, 29, 30, 99, 99, 99, 99]),
        ] {
            node.join(key).write(&elements.into_iter().flat_map(u16::to_le_bytes).collect::<Vec<_>>()).unwrap();
        }
        array
    }

    #[test]
    fn test_zarr_format_new() {
        assert_eq!(ZarrFormat::new(), ZarrFormat::default());
        assert_eq!(ZarrFormat::new().chunk_byte_size(), None);
        assert_eq!(ZarrFormat::new().write_concurrency(), DEFAULT_WRITE_CONCURRENCY);
        assert_eq!(ZarrFormat::new().name(), "zarr");
    }

    #[test]
    fn test_zarr_format_with_chunk_byte_size() {
        let format = ZarrFormat::new().with_chunk_byte_size(Some(8));
        assert_eq!(format.chunk_byte_size(), Some(8));
        assert_eq!(format.with_chunk_byte_size(None), ZarrFormat::new());
    }

    #[test]
    fn test_zarr_format_with_chunk_shape() {
        let temporary = tempfile::tempdir().unwrap();
        let directory = FileSystemPath::from(temporary.path());
        let rows = Array::matrix(3, 4, (1u8..=12).collect()).unwrap();
        let scalar = Array::scalar(7u8).unwrap();
        let format = ZarrFormat::new()
            .with_chunk_byte_size(Some(6))
            .with_chunk_shape("rows", [2, 3])
            .with_preferred_split_axes("rows", [0])
            .with_chunk_shape("scalar", []);
        write(format, &directory, &[("rows", rows.clone()), ("scalar", scalar.clone())]).unwrap();

        // Both dimensions have a partial last chunk. Only the logical elements belong in the restored array.
        assert_eq!(directory.join("rows/c/0/0").read(), Ok(vec![1, 2, 3, 5, 6, 7]));
        assert_eq!(directory.join("rows/c/1/1").read(), Ok(vec![12, 0, 0, 0, 0, 0]));
        let checkpoint = ZarrCheckpoint::open(&directory).unwrap();
        assert_eq!(checkpoint.read("rows"), Ok(rows));
        assert_eq!(checkpoint.read("scalar"), Ok(scalar));

        let padded = directory.join("padded");
        let vector = Array::vector(vec![1u8, 2, 3]).unwrap();
        write(ZarrFormat::new().with_chunk_shape("v", [4]), &padded, &[("v", vector)]).unwrap();
        assert_eq!(padded.join("v/c/0").read(), Ok(vec![1, 2, 3, 0]));
    }

    #[test]
    fn test_zarr_format_with_chunk_shape_invalid() {
        let temporary = tempfile::tempdir().unwrap();
        let directory = FileSystemPath::from(temporary.path());
        let arrays = [("v", Array::vector(vec![1u16, 2, 3]).unwrap())];
        let invalid = Err(CheckpointError::InvalidArray {
            name: "v".to_string(),
            message: "the chunk shape must have one positive extent per dimension".to_string(),
        });
        assert_eq!(write(ZarrFormat::new().with_chunk_shape("v", []), &directory, &arrays), invalid);
        assert_eq!(write(ZarrFormat::new().with_chunk_shape("v", [0]), &directory, &arrays), invalid);

        // The target includes padding even though the array itself occupies only six bytes.
        let format = ZarrFormat::new().with_chunk_shape("v", [4]).with_chunk_byte_size(Some(6));
        assert_eq!(
            write(format, &directory, &arrays),
            Err(CheckpointError::InvalidArray {
                name: "v".to_string(),
                message: "the chunk needs 8 bytes but the target allows 6".to_string(),
            }),
        );
        assert_eq!(directory.join("zarr.json").exists(), Ok(false));
    }

    #[test]
    fn test_zarr_format_with_shard_shape() {
        let temporary = tempfile::tempdir().unwrap();
        let directory = FileSystemPath::from(temporary.path());
        let format = ZarrFormat::new().with_chunk_shape("rows", [2, 4]).with_shard_shape("rows", [4, 8]);
        let arrays = [ArraySpecification::new("rows", ArrayType::new_static(DataType::U8, [5, 9]))];
        let layouts = format.prepare_group(&directory, &arrays, &|_| None, false).unwrap();
        assert_eq!(layouts[0].grid.chunk_shape, [4, 8]);
        assert_eq!(layouts[0].encoding.as_ref().unwrap().entries, 4);

        let format = format.with_shard_shape("rows", [3, 8]);
        assert_eq!(
            format.write(&directory, &arrays, &mut |_| unreachable!()),
            Err(CheckpointError::InvalidArray {
                name: "rows".to_string(),
                message: "each shard extent must be a multiple of the corresponding chunk extent".to_string(),
            }),
        );
        assert_eq!(directory.join("zarr.json").exists(), Ok(false));
    }

    #[test]
    fn test_zarr_format_with_preferred_split_axes() {
        let format = ZarrFormat::new().with_chunk_byte_size(Some(16)).with_preferred_split_axes("x", [1, 0]);
        let columns = format.chunk_grid("x", &[4, 8], DataType::U16, 64, || None).unwrap();
        let rows = format.chunk_grid("y", &[4, 8], DataType::U16, 64, || None).unwrap();
        assert_eq!(columns.chunk_shape, [4, 2]);
        assert_eq!(rows.chunk_shape, [1, 8]);

        // The next axis matters only when a single column no longer fits.
        let format = format.with_chunk_byte_size(Some(6));
        let grid = format.chunk_grid("x", &[4, 8], DataType::U16, 64, || None).unwrap();
        assert_eq!(grid.chunk_shape, [3, 1]);
        let empty = format.chunk_grid("x", &[0, 8], DataType::U16, 0, || None).unwrap();
        assert_eq!(empty.chunk_shape, [1, 8]);
    }

    #[test]
    fn test_zarr_format_with_preferred_split_axes_invalid() {
        let temporary = tempfile::tempdir().unwrap();
        let directory = FileSystemPath::from(temporary.path());
        let arrays = [("v", Array::vector(vec![1u16, 2, 3]).unwrap())];
        assert_eq!(
            write(ZarrFormat::new().with_preferred_split_axes("v", [1]), &directory, &arrays),
            Err(CheckpointError::InvalidArray {
                name: "v".to_string(),
                message: "split axis `1` is out of bounds for rank 1".to_string(),
            }),
        );
        assert_eq!(
            write(ZarrFormat::new().with_preferred_split_axes("v", [0, 0]), &directory, &arrays),
            Err(CheckpointError::InvalidArray {
                name: "v".to_string(),
                message: "split axis `0` appears more than once".to_string(),
            }),
        );
        let format = ZarrFormat::new().with_chunk_byte_size(Some(1)).with_preferred_split_axes("v", [0]);
        assert_eq!(
            write(format, &directory, &arrays),
            Err(CheckpointError::InvalidArray {
                name: "v".to_string(),
                message: "the chunk needs 2 bytes but the target allows 1".to_string(),
            }),
        );
        assert_eq!(directory.join("zarr.json").exists(), Ok(false));
    }

    #[cfg(feature = "zstd")]
    #[test]
    fn test_zarr_format_with_zstd() {
        let temporary = tempfile::tempdir().unwrap();
        let directory = FileSystemPath::from(temporary.path());
        let arrays = [("v", Array::vector(vec![1u8, 2, 3]).unwrap())];
        assert_eq!(
            write(ZarrFormat::new().with_zstd(23), &directory, &arrays),
            Err(CheckpointError::InvalidArgument {
                message: "expected a Zstandard compression level in `-131072..=22`, got `23`".to_string(),
            }),
        );
        let context = TransferContext::from(MemoryLimits::new().with_write_bytes(3));
        let directory = directory.with_context(&context);
        let bytes = 3 + encoded_bound(3);
        assert_eq!(
            write(ZarrFormat::new().with_zstd(0), &directory, &arrays),
            Err(CheckpointError::InvalidArgument {
                message: format!("writing array `v` needs {bytes} bytes but the write limit allows 3"),
            }),
        );
        assert_eq!(directory.join("zarr.json").exists(), Ok(false));
    }

    #[test]
    fn test_zarr_format_with_write_concurrency() {
        assert_eq!(ZarrFormat::new().with_write_concurrency(4).write_concurrency(), 4);
        assert_eq!(ZarrFormat::new().with_write_concurrency(0).write_concurrency(), 1);
    }

    #[test]
    fn test_zarr_format_write() {
        let temporary = tempfile::tempdir().unwrap();
        let directory = FileSystemPath::from(temporary.path());
        let matrix = Array::matrix(2, 3, vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let scalar = Array::scalar(7i64).unwrap();
        assert_eq!(write(ZarrFormat::new(), &directory, &[("$.weights", matrix), ("$.step", scalar)]), Ok(()));

        assert_eq!(
            read_metadata(&temporary.path().join("zarr.json")),
            json!({
                "zarr_format": 3,
                "node_type": "group",
                "attributes": {"ryft": {"arrays": ["$.weights", "$.step"]}},
            }),
        );
        assert_eq!(
            read_metadata(&temporary.path().join("$.weights").join("zarr.json")),
            json!({
                "zarr_format": 3,
                "node_type": "array",
                "shape": [2, 3],
                "data_type": "float32",
                "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2, 3]}},
                "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
                "fill_value": 0.0,
                "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                "attributes": {"ryft": {"name": "$.weights"}},
            }),
        );
        assert_eq!(
            read_metadata(&temporary.path().join("$.step").join("zarr.json")),
            json!({
                "zarr_format": 3,
                "node_type": "array",
                "shape": [],
                "data_type": "int64",
                "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": []}},
                "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
                "fill_value": 0,
                "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                "attributes": {"ryft": {"name": "$.step"}},
            }),
        );

        // Each array fits in one chunk. The matrix key has two coordinates and the rank-0 key has none.
        assert_eq!(
            read(temporary.path().join("$.weights").join("c").join("0").join("0")).unwrap(),
            [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0].iter().flat_map(|value| value.to_le_bytes()).collect::<Vec<_>>(),
        );
        assert_eq!(read(temporary.path().join("$.step").join("c")).unwrap(), 7i64.to_le_bytes().to_vec());
    }

    #[test]
    fn test_zarr_format_write_chunks() {
        // A row occupies six bytes. A 13-byte target fits two rows, so the final chunk needs one row of padding.
        let temporary = tempfile::tempdir().unwrap();
        let directory = FileSystemPath::from(temporary.path());
        let rows = Array::matrix(3, 3, vec![1u16, 2, 3, 4, 5, 6, 7, 8, 9]).unwrap();
        assert_eq!(
            write(ZarrFormat::new().with_chunk_byte_size(Some(13)), &directory, &[("rows", rows.clone())]),
            Ok(()),
        );

        let node = temporary.path().join("rows");
        assert_eq!(
            read_metadata(&node.join("zarr.json")).pointer("/chunk_grid/configuration/chunk_shape"),
            Some(&json!([2, 3])),
        );

        assert_eq!(directory.join("rows/c/0/0").read(), Ok(vec![1, 0, 2, 0, 3, 0, 4, 0, 5, 0, 6, 0]));
        assert_eq!(directory.join("rows/c/1/0").read(), Ok(vec![7, 0, 8, 0, 9, 0, 0, 0, 0, 0, 0, 0]));
        assert!(!node.join("c").join("2").exists());

        // The extra row on disk must never appear in the restored matrix.
        let checkpoint = ZarrCheckpoint::open(&directory).unwrap();
        assert_eq!(checkpoint.read("rows"), Ok(rows.clone()));

        // Even a one-byte target must hold one whole row.
        let temporary = tempfile::tempdir().unwrap();
        let directory = FileSystemPath::from(temporary.path());
        assert_eq!(
            write(ZarrFormat::new().with_chunk_byte_size(Some(1)), &directory, &[("rows", rows.clone())]),
            Ok(()),
        );
        assert!(temporary.path().join("rows").join("c").join("2").join("0").is_file());
        assert_eq!(ZarrCheckpoint::open(&directory).unwrap().read("rows"), Ok(rows));
    }

    #[test]
    fn test_zarr_format_write_with_memory_limit() {
        let temporary = tempfile::tempdir().unwrap();
        let context = TransferContext::from(MemoryLimits::new().with_write_bytes(2));
        let directory = FileSystemPath::from(temporary.path()).with_context(&context);
        let format = ZarrFormat::new().with_chunk_byte_size(Some(4));
        let r#type = ArrayType::new_static(DataType::U8, [6]).with_layout(Layout::Strided(StridedLayout::new(vec![2])));
        let weights = Array::from_elements(r#type, &[1u8, 2, 3, 4, 5, 6]).unwrap();
        let step = Array::scalar(19u32).unwrap();

        // Each transfer is smaller than a chunk. The final chunk still needs two padding bytes.
        assert_eq!(write(format, &directory, &[("weights", weights), ("step", step.clone())]), Ok(()));
        assert_eq!(MemoryBudget::Write.limit(&context), 2);
        assert_eq!(directory.join("weights/c/0").read(), Ok(vec![1, 2, 3, 4]));
        assert_eq!(directory.join("weights/c/1").read(), Ok(vec![5, 6, 0, 0]));
        assert_eq!(ZarrCheckpoint::open(&directory).unwrap().read("step"), Ok(step));
    }

    #[test]
    fn test_zarr_format_write_concurrently() {
        let mut arrays = (0..12)
            .map(|index| (format!("a{index}"), Array::vector(vec![index as f32; 3]).unwrap()))
            .collect::<Vec<_>>();
        arrays.push(("large".to_string(), Array::vector(vec![7u8; CONCURRENT_WRITE_BYTE_LIMIT + 1]).unwrap()));
        let arrays = arrays.iter().map(|(name, array)| (name.as_str(), array.clone())).collect::<Vec<_>>();

        // The caller writes the group metadata first and the oversized chunk itself. Workers write the rest.
        let temporary = tempfile::tempdir().unwrap();
        let filesystem = Arc::new(RecordingFileSystem::default());
        let directory = FileSystemPath::new(filesystem.clone(), temporary.path().join("concurrent"));
        assert_eq!(write(ZarrFormat::new().with_write_concurrency(4), &directory, &arrays), Ok(()));
        let writes = filesystem.take_writes();
        assert_eq!(writes.len(), 2 * arrays.len() + 1);
        assert!(writes.iter().map(|(_, thread)| *thread).collect::<HashSet<_>>().len() <= 4);

        let root = temporary.path().join("concurrent");
        let mut calling_thread_writes = writes
            .iter()
            .filter(|(_, thread)| *thread == thread::current().id())
            .map(|(path, _)| path.strip_prefix(&root).unwrap().to_path_buf())
            .collect::<Vec<_>>();
        calling_thread_writes.sort();
        assert_eq!(calling_thread_writes, vec![PathBuf::from("large/c/0"), PathBuf::from("zarr.json")]);

        let checkpoint = ZarrCheckpoint::open(&directory).unwrap();
        for (name, array) in &arrays {
            assert_eq!(checkpoint.read(name).as_ref(), Ok(array));
        }

        // A single writer changes which thread owns each write but must produce identical files.
        let filesystem = Arc::new(RecordingFileSystem::default());
        let directory = FileSystemPath::new(filesystem.clone(), temporary.path().join("sequential"));
        assert_eq!(write(ZarrFormat::new().with_write_concurrency(1), &directory, &arrays), Ok(()));
        let sequential_writes = filesystem.take_writes();
        assert_eq!(sequential_writes.len(), writes.len());
        assert!(sequential_writes.iter().all(|(_, thread)| *thread == thread::current().id()));
        for (path, _) in &sequential_writes {
            let path = path.strip_prefix(temporary.path().join("sequential")).unwrap();
            assert_eq!(read(root.join(path)).unwrap(), read(directory.path().join(path)).unwrap());
        }
    }

    #[test]
    fn test_zarr_format_write_concurrent_statistics() {
        let temporary = tempfile::tempdir().unwrap();
        let filesystem = Arc::new(RecordingFileSystem::default());
        let directory = FileSystemPath::new(filesystem.clone(), temporary.path());
        let arrays = [("a", Array::scalar(1u8).unwrap()), ("b", Array::scalar(2u8).unwrap())];
        let (sender, receiver) = sync_channel(1);
        let reporter = StatisticsReporter::new(move |report| sender.send(report).unwrap());

        let result = reporter.measure(CheckpointOperation::Save, None, &MemoryLimits::default(), |context| {
            write(ZarrFormat::new().with_write_concurrency(2), &directory.with_context(context), &arrays)
        });
        assert_eq!(result, Ok(()));

        // The caller writes the group metadata and the worker writes both arrays and their metadata.
        let report = receiver.try_recv().unwrap();
        let writes = filesystem.take_writes();
        assert_eq!(report.write_requests(), 5);
        assert_eq!(report.bytes_written(), writes.iter().map(|(path, _)| path.metadata().unwrap().len()).sum::<u64>());
    }

    #[test]
    fn test_zarr_format_write_concurrent_failure() {
        let temporary = tempfile::tempdir().unwrap();
        let filesystem = Arc::new(RecordingFileSystem::default().with_failing_write("a%2Fb/zarr.json"));
        let directory = FileSystemPath::new(filesystem, temporary.path());
        let arrays = [("a/b", Array::scalar(1u8).unwrap()), ("second", Array::scalar(2u8).unwrap())];

        // With one worker the first chunk cannot start until that worker has recorded the metadata failure.
        assert_eq!(
            write(ZarrFormat::new().with_write_concurrency(2), &directory, &arrays),
            Err(CheckpointError::FileSystem(FileSystemError::Io {
                path: directory.join("a%2Fb/zarr.json").to_string(),
                message: "full".to_string(),
            })),
        );
        assert_eq!(directory.join("a%2Fb/c").exists(), Ok(false));
        assert_eq!(directory.join("second/zarr.json").exists(), Ok(false));
    }

    #[test]
    fn test_zarr_format_write_empty() {
        // An empty array needs no chunk files, but its chunk extents must still be positive.
        let temporary = tempfile::tempdir().unwrap();
        let directory = FileSystemPath::from(temporary.path());
        let empty = Array::from_elements::<f32>(ArrayType::new_static(DataType::F32, [0, 4]), &[]).unwrap();
        assert_eq!(
            write(ZarrFormat::new().with_chunk_byte_size(Some(8)), &directory, &[("empty", empty.clone())]),
            Ok(()),
        );

        let node = temporary.path().join("empty");
        assert_eq!(
            read_metadata(&node.join("zarr.json")).pointer("/chunk_grid/configuration/chunk_shape"),
            Some(&json!([1, 4])),
        );
        assert!(!node.join("c").exists());

        let checkpoint = ZarrCheckpoint::open(&directory).unwrap();
        assert_eq!(checkpoint.arrays(), &[ArrayDescriptor::new("empty", DataType::F32, [0, 4], 0..0)]);
        assert_eq!(checkpoint.read("empty"), Ok(empty));
    }

    #[test]
    fn test_zarr_format_write_invalid() {
        let temporary = tempfile::tempdir().unwrap();
        let directory = FileSystemPath::from(temporary.path());
        let scalar = Array::scalar(1u8).unwrap();
        assert_eq!(
            write(ZarrFormat::new(), &directory, &[("", scalar.clone())]),
            Err(CheckpointError::InvalidArray {
                name: String::new(),
                message: "array names must not be empty".to_string(),
            }),
        );

        // Each array needs a distinct directory even on file systems that ignore case.
        assert_eq!(
            write(ZarrFormat::new(), &directory, &[("a", scalar.clone()), ("a", scalar.clone())]),
            Err(CheckpointError::InvalidArray {
                name: "a".to_string(),
                message: "array name is used more than once, or differs from another array name only in case"
                    .to_string(),
            }),
        );
        assert_eq!(
            write(ZarrFormat::new(), &directory, &[("W", scalar.clone()), ("w", scalar.clone())]),
            Err(CheckpointError::InvalidArray {
                name: "w".to_string(),
                message: "array name is used more than once, or differs from another array name only in case"
                    .to_string(),
            }),
        );

        let narrow =
            Array::from_elements(ArrayType::new_static(DataType::F4E2M1FN, [1]), &[f4e2m1fn::from_f32(1.0).unwrap()])
                .unwrap();
        assert_eq!(
            write(ZarrFormat::new(), &directory, &[("narrow", narrow)]),
            Err(CheckpointError::InvalidArray {
                name: "narrow".to_string(),
                message: "data type `f4e2m1fn` has neither a Zarr name nor a data type tag".to_string(),
            }),
        );
        assert_eq!(directory.list(), Ok(Vec::new()));

        // A valid specification can still receive the wrong type from the producer.
        let specifications = [ArraySpecification::new("step", ArrayType::scalar(DataType::I32))];
        assert!(matches!(
            ZarrFormat::new().write(&directory, &specifications, &mut |_| Ok(Cow::Borrowed(&scalar))),
            Err(CheckpointError::InvalidArray { name, message })
                if name == "step"
                    && message == "the produced array has type `u8[]` but its specification has type `i32[]`",
        ));
        assert_eq!(directory.join("step/c").exists(), Ok(false));
    }

    #[test]
    fn test_zarr_format_write_float8() {
        let temporary = tempfile::tempdir().unwrap();
        let directory = FileSystemPath::from(temporary.path());
        let weights = Array::new(ArrayType::new_static(DataType::F8E5M2, [2]), vec![0x3c, 0xfc]).unwrap();
        let scales = Array::new(ArrayType::new_static(DataType::F8E8M0FNU, [2]), vec![0, 127]).unwrap();
        let arrays = [("weights", weights.clone()), ("scales", scales.clone())];
        write(ZarrFormat::new(), &directory, &arrays).unwrap();

        let weights_path = directory.join("weights/zarr.json");
        let mut metadata = read_metadata(weights_path.path());
        assert_eq!(metadata["data_type"], "float8_e5m2");
        assert_eq!(metadata["fill_value"], 0.0);
        let scales_metadata = read_metadata(directory.join("scales/zarr.json").path());
        assert_eq!(scales_metadata["data_type"], "float8_e8m0fnu");
        assert_eq!(scales_metadata["fill_value"], 2.0f64.powi(-127));

        let checkpoint = ZarrCheckpoint::open(&directory).unwrap();
        assert_eq!(checkpoint.read("weights").as_ref(), Ok(&weights));
        assert_eq!(checkpoint.read("scales"), Ok(scales));

        // An explicit raw-bits tag also identifies the type when the storage widths agree.
        metadata["data_type"] = json!("r8");
        metadata["attributes"]["ryft"]["data_type"] = json!("F8_E5M2");
        metadata["fill_value"] = json!([0]);
        weights_path.write(&encode_metadata(&metadata)).unwrap();
        assert_eq!(ZarrCheckpoint::open(&directory).unwrap().read("weights"), Ok(weights));
    }

    #[test]
    fn test_zarr_format_write_parameter_types() {
        // Exercise each supported family through the parameter handler. Include raw bits, an empty array and rank-0
        // arrays to check the type and shape information that the reader recovers from metadata.
        let narrow = Array::from_elements(
            ArrayType::new_static(DataType::F8E4M3FN, [2]),
            &[f8e4m3fn::from_f32(1.5).unwrap(), f8e4m3fn::from_f32(-2.0).unwrap()],
        )
        .unwrap();
        let state = vec![
            Array::vector(vec![true, false]).unwrap(),
            Array::vector(vec![-1i8, 2]).unwrap(),
            Array::vector(vec![-3i16, 4]).unwrap(),
            Array::vector(vec![-5i32, 6]).unwrap(),
            Array::vector(vec![-7i64, 8]).unwrap(),
            Array::vector(vec![1u8, 2]).unwrap(),
            Array::vector(vec![3u16, 4]).unwrap(),
            Array::vector(vec![5u32, 6]).unwrap(),
            Array::vector(vec![7u64, 8]).unwrap(),
            Array::vector(vec![f16::from_f32(1.5)]).unwrap(),
            Array::vector(vec![bf16::from_f32(-2.5)]).unwrap(),
            Array::matrix(2, 2, vec![1.0f32, 2.0, 3.0, 4.0]).unwrap(),
            Array::vector(vec![1.0f64, -1.0]).unwrap(),
            Array::vector(vec![Complex::new(1.0f32, -2.0)]).unwrap(),
            narrow,
            Array::from_elements::<f32>(ArrayType::new_static(DataType::F32, [3, 0]), &[]).unwrap(),
            Array::scalar(9u32).unwrap(),
            Array::scalar(Complex::new(1.0f64, -2.0)).unwrap(),
        ];
        let structure = state.iter().map(|array| array.r#type().into_owned()).collect::<Vec<_>>();

        let temporary = tempfile::tempdir().unwrap();
        let directory = FileSystemPath::from(temporary.path());
        let format = ZarrFormat::new().with_chunk_byte_size(Some(4));
        let handler = ParameterizedHandler::new(HostArrayHandler, Arc::new(format));

        assert_eq!(handler.save(&directory, &state, &MultiprocessingOptions::default()), Ok(()));
        assert_eq!(handler.load(&directory, structure), Ok(state));

        let metadata = ParameterizedMetadata::read(&directory).unwrap();
        assert_eq!(metadata.format(), "zarr");
        assert_eq!(metadata.parameters()[14].data_type(), DataType::F8E4M3FN);
        assert_eq!(metadata.parameters().last().unwrap().data_type(), DataType::C128);

        // The Zarr name `r8` gives only the width. The Ryft tag identifies the elements as `F8E4M3FN`.
        let narrow = read_metadata(&temporary.path().join("$[14]").join("zarr.json"));
        assert_eq!(narrow.pointer("/attributes/ryft/data_type"), Some(&json!("F8_E4M3")));
        assert_eq!(narrow["data_type"], json!("r8"));
        assert_eq!(narrow["fill_value"], json!([0]));
        assert_eq!(read_metadata(&temporary.path().join("$[10]").join("zarr.json"))["data_type"], json!("bfloat16"));
        assert_eq!(read_metadata(&temporary.path().join("$[13]").join("zarr.json"))["fill_value"], json!([0.0, 0.0]));
        assert_eq!(read_metadata(&temporary.path().join("$[0]").join("zarr.json"))["fill_value"], json!(false));
    }

    #[cfg(feature = "object-store")]
    #[test]
    fn test_zarr_format_write_object_store() {
        let directory = test_object_store_root().join("state");
        let format = ZarrFormat::new().with_chunk_byte_size(Some(8));
        let handler = ParameterizedHandler::new(HostArrayHandler, Arc::new(format));

        let state =
            (Array::matrix(3, 2, vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap(), vec![Array::scalar(1i32).unwrap()]);
        assert_eq!(handler.save(&directory, &state, &MultiprocessingOptions::default()), Ok(()));

        let structure = (ArrayType::new_static(DataType::F32, [3, 2]), vec![ArrayType::scalar(DataType::I32)]);
        assert_eq!(handler.load(&directory, structure), Ok(state));
    }

    #[test]
    fn test_zarr_format_for_subtree() {
        let prefix = ParameterPath::root().tuple_index(1);
        let format = ZarrFormat::new();
        assert!(format.for_subtree(&prefix).is_none());

        // A similarly named sibling and settings for the root do not apply to the staged subtree.
        let format = format
            .with_chunk_shape("$", [7])
            .with_chunk_shape("$.10", [5])
            .with_chunk_shape("$.1", [2])
            .with_shard_shape("$.1", [4])
            .with_preferred_split_axes("$.1[0]", [1, 0])
            .with_chunk_byte_size(Some(8));
        let expected = ZarrFormat::new()
            .with_chunk_shape("$", [2])
            .with_shard_shape("$", [4])
            .with_preferred_split_axes("$[0]", [1, 0])
            .with_chunk_byte_size(Some(8));
        assert_eq!(format.for_subtree(&prefix).unwrap().distributed_write_key(), expected.distributed_write_key());
    }

    #[test]
    fn test_zarr_format_distributed_write_key() {
        let format = ZarrFormat::new().with_chunk_byte_size(Some(8));
        let key = format.distributed_write_key();
        assert_ne!(key, ZarrFormat::new().distributed_write_key());
        assert_ne!(key, format.clone().with_chunk_byte_size(Some(4)).distributed_write_key());
        assert_ne!(key, format.clone().with_chunk_shape("x", [2]).distributed_write_key());
        assert_ne!(key, format.clone().with_shard_shape("x", [4]).distributed_write_key());
        assert_ne!(key, format.clone().with_preferred_split_axes("x", [0]).distributed_write_key());
        #[cfg(feature = "zstd")]
        assert_ne!(key, format.clone().with_zstd(1).distributed_write_key());
        assert_eq!(key, format.with_write_concurrency(1).distributed_write_key());

        let first = ZarrFormat::new().with_chunk_shape("x", [2]).with_chunk_shape("y", [4]);
        let second = ZarrFormat::new().with_chunk_shape("y", [4]).with_chunk_shape("x", [2]);
        assert_eq!(first.distributed_write_key(), second.distributed_write_key());
    }

    #[test]
    fn test_zarr_format_shard_writer() {
        let temporary = tempfile::tempdir().unwrap();
        let directory = FileSystemPath::local(temporary.path());
        let arrays = [ArrayDescriptor::new("rows", DataType::U8, [3, 2], 0..6)];

        // A shard boundary after two rows need not create a second file on shared storage.
        let shared = directory.join("shared");
        let mut writer =
            ZarrFormat::new().shard_writer(&shared, &arrays, &|_| Some(vec![2, 2]), true).unwrap().unwrap();
        assert_eq!(writer.chunk_shape(0), None);
        assert_eq!(writer.write_at(0, 0, &[1, 2, 3, 4, 5, 6]), Ok(()));
        assert_eq!(writer.finish(), Ok(()));
        assert_eq!(shared.join("rows/c/0/0").size(), Ok(6));

        // An invalid write spanning two chunks must leave even the first chunk untouched.
        let format = ZarrFormat::new().with_chunk_byte_size(Some(4));
        let mut first = format.shard_writer(&directory, &arrays, &|_| None, true).unwrap().unwrap();
        let mut second = format.shard_writer(&directory, &arrays, &|_| None, false).unwrap().unwrap();
        assert!(matches!(
            first.write_at(0, 3, &[9; 4]),
            Err(CheckpointError::InvalidArgument { message })
                if message == "write of length 4 at byte offset 3 exceeds array 0 of size 6",
        ));
        assert_eq!(directory.join("rows/c").exists(), Ok(false));

        // The peer fills the gaps in reverse order, reopening the first chunk without truncating it. Only the writer of
        // the final element supplies padding.
        assert_eq!(first.write_at(0, 2, &[3, 4, 5]), Ok(()));
        assert_eq!(first.finish(), Ok(()));
        assert_eq!(second.write_at(0, 5, &[6]), Ok(()));
        assert_eq!(second.write_at(0, 0, &[1, 2]), Ok(()));
        assert_eq!(
            second.write_at(1, 0, &[1]),
            Err(CheckpointError::InvalidArgument { message: "array index 1 is out of bounds".to_string() }),
        );
        assert_eq!(second.finish(), Ok(()));

        let expected = directory.join("expected");
        let rows = Array::matrix(3, 2, vec![1u8, 2, 3, 4, 5, 6]).unwrap();
        write(format, &expected, &[("rows", rows)]).unwrap();
        for file in ["zarr.json", "rows/zarr.json", "rows/c/0/0", "rows/c/1/0"] {
            assert_eq!(directory.join(file).read().unwrap(), expected.join(file).read().unwrap());
        }
    }

    #[cfg(feature = "object-store")]
    #[test]
    fn test_zarr_format_shard_writer_sequential() {
        let directory = test_object_store_root();
        let format = ZarrFormat::new().with_chunk_byte_size(Some(4));
        let arrays = [ArrayDescriptor::new("rows", DataType::U8, [8], 0..8)];
        let mut writer = format.shard_writer(&directory, &arrays, &|_| None, true).unwrap().unwrap();
        assert_eq!(writer.chunk_shape(0), Some([4].as_slice()));

        // Crossing the boundary publishes the first object. Repeating the write at offset 4 must leave the second
        // object incomplete, so finishing the writer cannot publish it.
        assert_eq!(writer.write_at(0, 0, &[1, 2, 3, 4, 5]), Ok(()));
        assert_eq!(directory.join("rows/c/0").read(), Ok(vec![1, 2, 3, 4]));
        assert_eq!(
            writer.write_at(0, 4, &[5]),
            Err(CheckpointError::InvalidArgument {
                message: "a sequential Zarr chunk must be written in order".to_string(),
            }),
        );
        assert_eq!(
            writer.finish(),
            Err(CheckpointError::InvalidArgument { message: "sequential Zarr chunk is missing 3 bytes".to_string() }),
        );
        assert_eq!(directory.join("rows/c/1").exists(), Ok(false));
    }

    #[cfg(feature = "object-store")]
    #[test]
    fn test_zarr_format_shard_writer_indexed() {
        // The four-byte shard has two two-byte chunks and a 36-byte index. Leave one more byte for multipart uploads.
        let context = TransferContext::from(MemoryLimits::new().with_write_bytes(43));
        let directory = test_object_store_root().with_context(&context);
        let format = ZarrFormat::new().with_chunk_shape("rows", [2]).with_shard_shape("rows", [4]);
        let arrays = [ArrayDescriptor::new("rows", DataType::U8, [8], 0..8)];
        let mut writer = format.shard_writer(&directory, &arrays, &|_| None, true).unwrap().unwrap();
        assert_eq!(writer.write_scratch_bytes(0), 43);

        // Release each complete object immediately. An interrupted shard must leave no visible partial data.
        writer.write_at(0, 0, &[1, 2, 3, 4]).unwrap();
        assert_eq!(MemoryBudget::Write.limit(&context), 43);
        assert_eq!(directory.join("rows/c/0").size(), Ok(40));
        writer.write_at(0, 4, &[5, 6]).unwrap();
        assert_eq!(MemoryBudget::Write.limit(&context), 1);
        assert_eq!(
            writer.finish(),
            Err(CheckpointError::InvalidArgument { message: "sequential Zarr chunk is missing 2 bytes".to_string() }),
        );
        assert_eq!(MemoryBudget::Write.limit(&context), 43);
        assert_eq!(directory.join("rows/c/1").exists(), Ok(false));
    }

    #[test]
    fn test_zarr_format_write_from_checkpoint() {
        let temporary = tempfile::tempdir().unwrap();
        let filesystem = Arc::new(RecordingFileSystem::default());
        let source = FileSystemPath::new(filesystem.clone(), temporary.path().join("source"));
        let step = Array::scalar(7u16).unwrap();
        let empty = Array::vector::<u8>(vec![]).unwrap();
        let rows = Array::matrix(3, 2, vec![1u8, 2, 3, 4, 5, 6]).unwrap();
        let arrays = [("step", step.clone()), ("empty", empty.clone()), ("rows", rows.clone())];
        write(ZarrFormat::new(), &source, &arrays).unwrap();
        let checkpoint = ZarrCheckpoint::open(&source).unwrap();
        let directory = FileSystemPath::from(temporary.path().join("group"));
        let format = ZarrFormat::new().with_chunk_byte_size(Some(4));

        // Chunk ownership rotates across arrays, skipping the empty array. Process zero takes the scalar and the padded
        // final chunk before the primary writes the metadata.
        let first = MultiprocessingOptions::new(0, 2).unwrap().with_primary_process(Some(1)).unwrap();
        assert_eq!(format.write_from_checkpoint(&directory, &checkpoint, 2, &first), Ok(()));
        assert!(!directory.join(ZARR_METADATA_FILE_NAME).exists().unwrap());
        assert_eq!(directory.join("rows/c/1/0").read(), Ok(vec![5, 6, 0, 0]));
        let chunk = source.path().join("rows/c/0/0");
        assert_eq!(filesystem.take_reads(), vec![(source.path().join("step/c"), 0..2), (chunk.clone(), 4..6)]);

        // The primary reads just the first chunk of "rows" in two transfers of two bytes each.
        let primary = MultiprocessingOptions::new(1, 2).unwrap().with_primary_process(Some(1)).unwrap();
        assert_eq!(format.write_from_checkpoint(&directory, &checkpoint, 2, &primary), Ok(()));
        assert_eq!(filesystem.take_reads(), vec![(chunk.clone(), 0..2), (chunk, 2..4)]);
        let restored = ZarrCheckpoint::open(&directory).unwrap();
        assert_eq!(restored.read("step"), Ok(step));
        assert_eq!(restored.read("empty"), Ok(empty));
        assert_eq!(restored.read("rows"), Ok(rows.clone()));

        // With independent directories each process must write every chunk.
        let independent = first.with_primary_process(None).unwrap();
        let local = FileSystemPath::local(temporary.path().join("local"));
        assert_eq!(format.write_from_checkpoint(&local, &checkpoint, 2, &independent), Ok(()));
        let restored = format.open(&local).unwrap();
        assert_eq!(restored.arrays(), checkpoint.arrays());
        assert_eq!(restored.read("rows"), Ok(rows));
    }

    #[test]
    fn test_zarr_format_write_from_checkpoint_indexed() {
        let temporary = tempfile::tempdir().unwrap();
        let source = FileSystemPath::from(temporary.path().join("source"));
        let destination = FileSystemPath::from(temporary.path().join("destination"));
        let rows = Array::matrix(5, 9, (0u8..45).collect::<Vec<_>>()).unwrap();
        write(ZarrFormat::new(), &source, &[("rows", rows.clone())]).unwrap();
        let checkpoint = ZarrCheckpoint::open(&source).unwrap();

        // Split 15 logical chunks between four objects. Neither dimension divides evenly into shards.
        let format = ZarrFormat::new().with_chunk_shape("rows", [2, 2]).with_shard_shape("rows", [4, 6]);
        for process in [2, 0] {
            let options = MultiprocessingOptions::new(process, 3).unwrap().with_participants([0, 2]).unwrap();
            format.write_from_checkpoint(&destination, &checkpoint, 1, &options).unwrap();

            for row in 0..2 {
                let path = destination.join(format!("rows/c/{row}"));
                assert_eq!(path.join("0").exists(), Ok(process == 0));
                assert_eq!(path.join("1").exists(), Ok(true));
                assert_eq!(path.join("2").exists(), Ok(false));
            }
        }

        let checkpoint = ZarrCheckpoint::open(&destination).unwrap();
        assert_eq!(checkpoint.read("rows"), Ok(rows));
    }

    #[cfg(feature = "object-store")]
    #[test]
    fn test_zarr_format_write_from_checkpoint_with_memory_limit() {
        let root = test_object_store_root();
        let rows = Array::matrix(3, 2, vec![1u8, 2, 3, 4, 5, 6]).unwrap();
        write(ZarrFormat::new(), &root, &[("rows", rows.clone())]).unwrap();
        let checkpoint = ZarrCheckpoint::open(&root).unwrap();
        let context = TransferContext::from(MemoryLimits::new().with_write_bytes(4));
        let output = root.join("copy").with_context(&context);
        let format = ZarrFormat::new().with_chunk_byte_size(Some(4));

        // The staged bytes and the multipart writer share the four-byte limit, even across a chunk boundary.
        let result = format.write_from_checkpoint(&output, &checkpoint, 32, &MultiprocessingOptions::default());
        assert_eq!(result, Ok(()));
        assert_eq!(MemoryBudget::Write.limit(&context), 4);
        assert_eq!(format.open(&output).unwrap().read("rows"), Ok(rows));
    }

    #[test]
    fn test_zarr_checkpoint_open() {
        let temporary = tempfile::tempdir().unwrap();
        let directory = FileSystemPath::from(temporary.path());
        let first = Array::vector(vec![1u8, 2, 3]).unwrap();
        let second = Array::scalar(4.0f64).unwrap();
        write(ZarrFormat::new(), &directory, &[("b", first), ("a/x", second)]).unwrap();

        // Keep write order even though "a/x" sorts before "b". The ranges are consecutive despite separate files.
        let checkpoint = ZarrCheckpoint::open(&directory).unwrap();
        assert_eq!(
            checkpoint.arrays(),
            &[
                ArrayDescriptor::new("b", DataType::U8, [3], 0..3),
                ArrayDescriptor::new("a/x", DataType::F64, [], 3..11),
            ],
        );
        assert_eq!(checkpoint.read("a/x"), Ok(Array::scalar(4.0f64).unwrap()));
        assert_eq!(checkpoint.array("b"), Some(&checkpoint.arrays()[0]));
        assert_eq!(checkpoint.array("c"), None);
    }

    #[test]
    fn test_zarr_checkpoint_open_names() {
        let temporary = tempfile::tempdir().unwrap();
        let directory = FileSystemPath::from(temporary.path());
        let arrays = [(r"a\b", Array::scalar(1u8).unwrap()), ("rate", Array::scalar(2u8).unwrap())];
        write(ZarrFormat::new(), &directory, &arrays).unwrap();

        let group = directory.join("zarr.json");
        let mut metadata = read_metadata(group.path());
        check_invalid_metadata(
            &directory,
            &group,
            &json!({"zarr_format": 2, "node_type": "group"}),
            "the metadata does not describe a Zarr v3 group",
        );

        // A malformed name table must fail even when the directory listing could supply the names.
        metadata["attributes"]["ryft"]["arrays"] = json!("rate");
        check_invalid_metadata(&directory, &group, &metadata, "attribute `ryft.arrays` must be an array");
        metadata["attributes"]["ryft"]["arrays"] = json!(["rate", 0]);
        check_invalid_metadata(&directory, &group, &metadata, "attribute `ryft.arrays` must hold strings");
        metadata["attributes"]["ryft"]["arrays"] = json!([r"a\b", r"a\b"]);
        check_invalid_metadata(&directory, &group, &metadata, r"array name `a\b` appears more than once");

        // Without the group index, recover the first name from its array metadata. Remove the second array's name too
        // so the reader must preserve the literal percent sign in its directory name.
        metadata["attributes"] = json!({});
        group.write(&encode_metadata(&metadata)).unwrap();
        let node = directory.join("rate");
        let path = node.join("zarr.json");
        let mut metadata = read_metadata(path.path());
        metadata["attributes"] = json!({});
        path.write(&encode_metadata(&metadata)).unwrap();
        node.rename(&directory.join("rate%")).unwrap();
        directory.join("notes").write(b"ignored").unwrap();

        let checkpoint = ZarrCheckpoint::open(&directory).unwrap();
        assert_eq!(checkpoint.arrays().iter().map(ArrayDescriptor::name).collect::<Vec<_>>(), [r"a\b", "rate%"]);
        assert_eq!(checkpoint.read(r"a\b"), Ok(Array::scalar(1u8).unwrap()));
        assert_eq!(checkpoint.read("rate%"), Ok(Array::scalar(2u8).unwrap()));
    }

    #[test]
    fn test_zarr_checkpoint_open_extensions() {
        let temporary = tempfile::tempdir().unwrap();
        let directory = FileSystemPath::from(temporary.path());
        let array = Array::scalar(7u8).unwrap();
        write(ZarrFormat::new(), &directory, &[("a", array.clone())]).unwrap();

        let group = directory.join("zarr.json");
        let mut metadata = read_metadata(group.path());
        metadata["custom"] = json!({"version": 1});
        check_invalid_metadata(&directory, &group, &metadata, "unsupported required Zarr field `custom`");
        metadata["custom"]["must_understand"] = json!(false);
        group.write(&encode_metadata(&metadata)).unwrap();

        let path = directory.join("a/zarr.json");
        let mut metadata = read_metadata(path.path());
        metadata["custom"] = json!({"must_understand": true});
        check_invalid_metadata(&directory, &path, &metadata, "unsupported required Zarr field `custom`");
        metadata["custom"]["must_understand"] = json!(false);
        metadata["chunk_key_encoding"] = json!("default");
        metadata["codecs"] = json!(["bytes"]);
        path.write(&encode_metadata(&metadata)).unwrap();
        assert_eq!(ZarrCheckpoint::open(&directory).unwrap().read("a"), Ok(array));

        // A string shorthand cannot replace the required byte order of a multi-byte element.
        metadata["data_type"] = json!("uint16");
        check_invalid_metadata(&directory, &path, &metadata, "the `bytes` codec must use little-endian byte order");
    }

    #[test]
    fn test_zarr_checkpoint_open_invalid() {
        let temporary = tempfile::tempdir().unwrap();
        let directory = FileSystemPath::from(temporary.path());
        write(ZarrFormat::new(), &directory, &[("a", Array::vector(vec![1u8, 2]).unwrap())]).unwrap();
        let path = directory.join("a/zarr.json");
        let original = read_metadata(path.path());

        path.write(b"{").unwrap();
        assert!(matches!(
            ZarrCheckpoint::open(&directory),
            Err(CheckpointError::InvalidFile { path: source, .. }) if source == path.to_string(),
        ));

        check_invalid_metadata(
            &directory,
            &path,
            &json!({"zarr_format": 3, "node_type": "group"}),
            "the metadata does not describe a Zarr v3 array",
        );

        let mut metadata = original.clone();
        metadata["attributes"] = json!(1);
        check_invalid_metadata(&directory, &path, &metadata, "field `attributes` must be an object");
        metadata["attributes"] = json!({});
        metadata["data_type"] = json!(1);
        check_invalid_metadata(&directory, &path, &metadata, "field `data_type` must be a string");
        metadata["data_type"] = json!("unknown");
        check_invalid_metadata(&directory, &path, &metadata, "unsupported data type `unknown`");

        // Raw bits need a tag whose storage width agrees with the declared width.
        metadata["data_type"] = json!("r16");
        check_invalid_metadata(
            &directory,
            &path,
            &metadata,
            "raw data type `r16` needs the attribute `ryft.data_type`",
        );
        metadata["attributes"]["ryft"]["data_type"] = json!("UNKNOWN");
        check_invalid_metadata(&directory, &path, &metadata, "unsupported data type tag `UNKNOWN`");
        metadata["attributes"]["ryft"]["data_type"] = json!("F8_E4M3");
        check_invalid_metadata(
            &directory,
            &path,
            &metadata,
            "raw data type `r16` does not match the data type tag `F8_E4M3`",
        );

        // The reader cannot locate bytes in a grid with a zero chunk extent.
        let mut malformed = original.clone();
        malformed["shape"] = json!([-1]);
        check_invalid_metadata(
            &directory,
            &path,
            &malformed,
            "field `shape` must be an array of non-negative integers",
        );
        malformed["shape"] = json!([2]);
        malformed["dimension_names"] = json!([]);
        check_invalid_metadata(
            &directory,
            &path,
            &malformed,
            "field `dimension_names` must have one string or null per dimension",
        );
        malformed["dimension_names"] = json!([null]);
        malformed["chunk_grid"]["name"] = json!("custom");
        check_invalid_metadata(&directory, &path, &malformed, "only the `regular` chunk grid is supported");
        malformed["chunk_grid"]["name"] = json!("regular");
        malformed["chunk_grid"]["configuration"]["chunk_shape"] = json!([0]);
        check_invalid_metadata(
            &directory,
            &path,
            &malformed,
            "the chunk shape must have one positive extent per dimension",
        );

        // Reject unsupported codecs and storage transformers before reading any data.
        let mut incomplete = original.clone();
        incomplete.as_object_mut().unwrap().remove("fill_value");
        check_invalid_metadata(&directory, &path, &incomplete, "field `fill_value` is missing");

        let mut transformed = original.clone();
        transformed["storage_transformers"] = json!({});
        check_invalid_metadata(&directory, &path, &transformed, "storage transformers are not supported");
        let mut encoded = original;
        encoded["chunk_key_encoding"] = json!("v2");
        check_invalid_metadata(&directory, &path, &encoded, "only the `default` chunk key encoding is supported");
        encoded["chunk_key_encoding"] = json!({"name": "default", "configuration": {"separator": "_"}});
        check_invalid_metadata(&directory, &path, &encoded, "unsupported chunk key separator \"_\"");
        encoded["chunk_key_encoding"] = json!("default");
        encoded["codecs"] = json!([{"name": "bytes"}, {"name": "unknown"}]);
        check_invalid_metadata(&directory, &path, &encoded, "unsupported codec `unknown`");
        encoded["codecs"] = json!([]);
        check_invalid_metadata(&directory, &path, &encoded, "exactly one `bytes` codec is supported");
        encoded["codecs"] = json!([{"name": "bytes", "configuration": {"endian": "big"}}]);
        check_invalid_metadata(&directory, &path, &encoded, "the `bytes` codec must use little-endian byte order");

        // Single-byte elements need no byte order. The separator defaults to `/`, and missing chunks fail on read.
        encoded["codecs"] = json!([{"name": "bytes"}]);
        encoded["chunk_key_encoding"] = json!({"name": "default"});
        path.write(&encode_metadata(&encoded)).unwrap();
        let chunk = temporary.path().join("a").join("c").join("0");
        remove_file(&chunk).unwrap();
        let checkpoint = ZarrCheckpoint::open(&directory).unwrap();
        assert!(matches!(
            checkpoint.read("a"),
            Err(CheckpointError::FileSystem(FileSystemError::Io { path, .. })) if path == chunk.display().to_string(),
        ));
    }

    #[test]
    fn test_zarr_checkpoint_open_invalid_codecs() {
        let temporary = tempfile::tempdir().unwrap();
        let directory = FileSystemPath::from(temporary.path());
        let path = directory.join("v/zarr.json");
        let format = ZarrFormat::new().with_chunk_shape("v", [2]).with_shard_shape("v", [4]);
        write(format, &directory, &[("v", Array::vector(vec![1u8, 2]).unwrap())]).unwrap();

        let mut metadata = read_metadata(path.path());
        metadata["codecs"][0]["configuration"]["index_codecs"][1] = json!("crc32c");
        metadata["codecs"][0]["configuration"]["codecs"] = json!(["bytes"]);
        path.write(&encode_metadata(&metadata)).unwrap();
        let checkpoint = ZarrCheckpoint::open(&directory).unwrap();
        assert_eq!(checkpoint.read_bytes("v", 0..2), Ok(vec![1, 2]));

        metadata["codecs"][0]["configuration"]["index_location"] = json!("start");
        check_invalid_metadata(
            &directory,
            &path,
            &metadata,
            "expected a trailing little-endian shard index with a CRC32C checksum",
        );

        metadata["codecs"][0]["configuration"]["index_location"] = json!("end");
        metadata["codecs"][0]["configuration"]["codecs"] = json!([{"name": "bytes"}, {"name": "unknown"}]);
        check_invalid_metadata(&directory, &path, &metadata, "unsupported codec `unknown`");

        #[cfg(not(feature = "zstd"))]
        {
            metadata["codecs"] = json!([{"name": "bytes"}, {"name": "zstd", "configuration": {"level": 3}}]);
            check_invalid_metadata(
                &directory,
                &path,
                &metadata,
                "reading Zstandard chunks requires the `zstd` feature",
            );
        }

        #[cfg(feature = "zstd")]
        {
            metadata["codecs"] = json!(["bytes", "zstd"]);
            check_invalid_metadata(&directory, &path, &metadata, "the Zstandard level must be an integer");
            metadata["codecs"] = json!(["bytes", {"name": "zstd", "configuration": {"level": 0, "checksum": 1}}]);
            check_invalid_metadata(&directory, &path, &metadata, "the Zstandard checksum flag must be a boolean");
        }

        metadata["codecs"] = json!(null);
        check_invalid_metadata(&directory, &path, &metadata, "field `codecs` must be an array");
        metadata["codecs"] = json!([{}]);
        check_invalid_metadata(
            &directory,
            &path,
            &metadata,
            "a Zarr extension must be a string or an object with a string `name`",
        );
        metadata["codecs"] = json!(["unknown"]);
        check_invalid_metadata(&directory, &path, &metadata, "unsupported codec `unknown`");
        metadata["codecs"] = json!([{"name": "bytes", "configuration": []}]);
        check_invalid_metadata(&directory, &path, &metadata, "the Zarr extension configuration must be an object");
        metadata["codecs"] = json!([{"name": "bytes"}, {"name": "zstd"}, {"name": "crc32c"}]);
        check_invalid_metadata(&directory, &path, &metadata, "unsupported Zarr codec chain");
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn test_zarr_checkpoint_open_overflow() {
        let temporary = tempfile::tempdir().unwrap();
        let directory = FileSystemPath::from(temporary.path());
        write(ZarrFormat::new(), &directory, &[("a", Array::vector(vec![1f32]).unwrap())]).unwrap();
        let path = directory.join("a/zarr.json");
        let mut metadata = read_metadata(path.path());

        // An array can fit even though its padded chunk does not. Reject the overflow before any chunk reads.
        metadata["chunk_grid"]["configuration"]["chunk_shape"] = json!([1u64 << 62]);
        check_invalid_metadata(&directory, &path, &metadata, "chunk byte count overflows");
    }

    #[test]
    fn test_zarr_checkpoint_directory() {
        let temporary = tempfile::tempdir().unwrap();
        let directory = FileSystemPath::from(temporary.path());
        write(ZarrFormat::new(), &directory, &[]).unwrap();
        assert_eq!(ZarrCheckpoint::open(&directory).unwrap().directory(), &directory);
    }

    #[test]
    fn test_zarr_checkpoint_read_scratch_bytes() {
        let temporary = tempfile::tempdir().unwrap();
        let directory = FileSystemPath::from(temporary.path());
        let format = ZarrFormat::new().with_shard_shape("empty", [2]).with_shard_shape("a", [2]);
        let empty = Array::vector(Vec::<u8>::new()).unwrap();
        let values = Array::vector(vec![1u8]).unwrap();
        write(format, &directory, &[("empty", empty), ("a", values)]).unwrap();
        let checkpoint = ZarrCheckpoint::open(&directory).unwrap();
        assert_eq!(checkpoint.read_scratch_bytes("empty"), 0);
        assert_eq!(checkpoint.read_scratch_bytes("a"), 36 + 2 * size_of::<usize>());
    }

    #[test]
    fn test_zarr_checkpoint_read_bytes() {
        let temporary = tempfile::tempdir().unwrap();
        let filesystem = Arc::new(RecordingFileSystem::default());
        let directory = FileSystemPath::new(filesystem.clone(), temporary.path());
        let stack = Array::from_elements(
            ArrayType::new_static(DataType::F32, [4, 2]),
            &[0.0f32, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
        )
        .unwrap();
        write(ZarrFormat::new().with_chunk_byte_size(Some(8)), &directory, &[("stack", stack)]).unwrap();
        let checkpoint = ZarrCheckpoint::open(&directory).unwrap();

        // A range within one chunk requires one read.
        assert_eq!(
            checkpoint.read_leading("stack", 2..3),
            Ok(Array::from_elements(ArrayType::new_static(DataType::F32, [1, 2]), &[4.0f32, 5.0]).unwrap()),
        );
        let chunks = temporary.path().join("stack/c");
        assert_eq!(filesystem.take_reads(), vec![(chunks.join("2/0"), 0..8)]);

        // A range that spans two chunks reads exactly the needed part of each.
        assert_eq!(checkpoint.read_bytes("stack", 12..20), Ok([3f32.to_le_bytes(), 4f32.to_le_bytes()].concat()));
        assert_eq!(filesystem.take_reads(), vec![(chunks.join("1/0"), 4..8), (chunks.join("2/0"), 0..4)]);

        // Empty and invalid ranges do not access storage.
        assert_eq!(checkpoint.read_bytes("stack", 32..32), Ok(Vec::new()));
        assert_eq!(
            checkpoint.read_bytes("stack", 30..34),
            Err(CheckpointError::InvalidArray {
                name: "stack".to_string(),
                message: "byte range 30..34 is not within the 32 bytes of the array".to_string(),
            }),
        );
        assert_eq!(checkpoint.read_bytes("c", 0..1), Err(CheckpointError::UnknownArray { name: "c".to_string() }));
        assert_eq!(filesystem.take_reads(), Vec::new());
    }

    #[test]
    fn test_zarr_checkpoint_read_bytes_multidimensional() {
        let temporary = tempfile::tempdir().unwrap();
        let filesystem = Arc::new(RecordingFileSystem::default());
        let directory = FileSystemPath::new(filesystem.clone(), temporary.path());
        let node = directory.join("stack");
        let array = write_multidimensional_grid(&directory);
        let bytes = little_endian_bytes(&array).unwrap().into_owned();
        let checkpoint = ZarrCheckpoint::open(&directory).unwrap();
        assert_eq!(checkpoint.read("stack"), Ok(array));
        assert_eq!(
            filesystem.take_reads(),
            vec![
                (node.join("c.0.0.0").path().to_path_buf(), 0..24),
                (node.join("c.0.0.1").path().to_path_buf(), 0..22),
                (node.join("c.0.1.0").path().to_path_buf(), 0..18),
                (node.join("c.0.1.1").path().to_path_buf(), 0..16),
            ]
        );

        // Without scratch space, read directly into the destination one row at a time, skipping all padding.
        let context = TransferContext::from(MemoryLimits::new().with_read_bytes(0));
        let direct = ZarrCheckpoint::open(&directory.with_context(&context)).unwrap();
        assert_eq!(direct.read_bytes("stack", 0..60).as_ref(), Ok(&bytes));
        let reads = filesystem.take_reads();
        assert_eq!(reads.len(), 12);
        assert_eq!(reads.iter().map(|(_, range)| range.end - range.start).sum::<u64>(), 60);

        // Start and end inside elements, rows and planes. Each physical read, including padding, must fit within the
        // size of the logical request.
        for (start, end) in [(3, 9), (7, 25), (16, 47), (27, 32), (29, 59), (57, 60)] {
            assert_eq!(checkpoint.read_bytes("stack", start..end), Ok(bytes[start as usize..end as usize].to_vec()));
            assert!(filesystem.take_reads().iter().all(|(_, range)| range.end - range.start <= end - start));
        }
    }

    #[cfg(feature = "object-store")]
    #[test]
    fn test_zarr_checkpoint_read_bytes_object_store() {
        // Both dimensions are split, and there are more chunks than threads. The last ones have padding.
        let directory = test_object_store_root();
        let values = (0..9 * 11).collect::<Vec<u8>>();
        let array = Array::matrix(9, 11, values.clone()).unwrap();
        assert_eq!(write(ZarrFormat::new().with_chunk_shape("a", [2, 3]), &directory, &[("a", array)]), Ok(()));
        let checkpoint = ZarrCheckpoint::open(&directory).unwrap();
        for range in [0..99, 1..98, 5..40, 22..44, 10..13, 7..8] {
            let expected = values[range.start as usize..range.end as usize].to_vec();
            assert_eq!(checkpoint.read_bytes("a", range), Ok(expected));
        }

        // A failed request must stop the other threads instead of leaving them waiting for the caller.
        let path = directory.join("a/c/2/1");
        assert_eq!(path.remove(), Ok(()));
        assert!(matches!(
            checkpoint.read_bytes("a", 0..99),
            Err(CheckpointError::FileSystem(FileSystemError::Io { path: missing, .. })) if missing == path.to_string(),
        ));
        assert_eq!(checkpoint.read_bytes("a", 0..22), Ok(values[..22].to_vec()));
    }

    #[test]
    fn test_zarr_checkpoint_read_bytes_indexed() {
        let temporary = tempfile::tempdir().unwrap();
        let filesystem = Arc::new(RecordingFileSystem::default());
        let directory = FileSystemPath::new(filesystem.clone(), temporary.path());
        let rows = Array::matrix(3, 5, (1u8..=15).collect::<Vec<_>>()).unwrap();
        let format = ZarrFormat::new().with_chunk_shape("rows", [2, 2]).with_shard_shape("rows", [4, 4]);
        write(format, &directory, &[("rows", rows)]).unwrap();

        // One index covers four padded chunks. Reading part of two adjacent chunks fetches that index only once.
        let checkpoint = ZarrCheckpoint::open(&directory).unwrap();
        let shard = directory.join("rows/c/0/0");
        let path = shard.path().to_path_buf();
        assert_eq!(checkpoint.read_bytes("rows", 1..3), Ok(vec![2, 3]));
        assert_eq!(filesystem.take_reads(), vec![(path.clone(), 16..84), (path.clone(), 1..2), (path, 4..5)]);

        let limit = checkpoint.read_scratch_bytes("rows");
        let context = TransferContext::from(MemoryLimits::new().with_read_bytes(limit));
        let checkpoint = ZarrCheckpoint::open(&directory.with_context(&context)).unwrap();
        let mut output = [0; 5];
        checkpoint.read_ranges_into("rows", &mut [3..6, 13..15].into_iter(), &mut output).unwrap();
        assert_eq!(output, [4, 5, 6, 14, 15]);
        assert_eq!(MemoryBudget::Read.limit(&context), limit);

        let mut bytes = shard.read().unwrap();
        bytes[16] ^= 1;
        shard.write(&bytes).unwrap();
        assert_eq!(
            checkpoint.read_bytes("rows", 0..1),
            Err(CheckpointError::InvalidFile {
                path: shard.to_string(),
                message: "invalid Zarr shard index checksum".to_string(),
            }),
        );
        assert_eq!(MemoryBudget::Read.limit(&context), limit);
    }

    #[cfg(feature = "zstd")]
    #[test]
    fn test_zarr_checkpoint_read_bytes_compressed() {
        let temporary = tempfile::tempdir().unwrap();
        let directory = FileSystemPath::from(temporary.path());
        let values = (1u16..=30).collect::<Vec<_>>();
        let stack = Array::from_elements(ArrayType::new_static(DataType::U16, [2, 3, 5]), &values).unwrap();
        let bytes = little_endian_bytes(&stack).unwrap();
        let step = Array::scalar(7u32).unwrap();
        let empty = Array::vector::<u8>(vec![]).unwrap();
        let format = ZarrFormat::new()
            .with_chunk_shape("stack", [1, 2, 3])
            .with_shard_shape("stack", [2, 4, 3])
            .with_zstd(3);
        write(format, &directory, &[("stack", stack.clone()), ("step", step.clone()), ("empty", empty.clone())])
            .unwrap();

        let checkpoint = ZarrCheckpoint::open(&directory).unwrap();
        assert_eq!(checkpoint.read("step"), Ok(step));
        assert_eq!(checkpoint.read("empty"), Ok(empty));
        assert_eq!(checkpoint.array("stack").unwrap().byte_count(), 60);
        for range in [0..60, 3..9, 7..25, 16..47, 27..32, 29..59, 57..60] {
            let expected = &bytes[range.start as usize..range.end as usize];
            assert_eq!(checkpoint.read_bytes("stack", range).unwrap(), expected);
        }

        let path = directory.join("step/c");
        let frame = path.read().unwrap();
        path.write(&frame[..frame.len() - 1]).unwrap();
        assert_eq!(
            checkpoint.read_bytes("step", 1..2),
            Err(CheckpointError::InvalidFile {
                path: path.to_string(),
                message: "expected exactly one complete Zstandard frame per chunk".to_string(),
            }),
        );
    }

    #[test]
    fn test_zarr_checkpoint_read_ranges_into() {
        let temporary = tempfile::tempdir().unwrap();
        let filesystem = Arc::new(RecordingFileSystem::default());
        let directory = FileSystemPath::new(filesystem.clone(), temporary.path());
        let node = directory.join("stack");
        let array = write_multidimensional_grid(&directory);
        let bytes = little_endian_bytes(&array).unwrap();
        let checkpoint = ZarrCheckpoint::open(&directory).unwrap();
        let read = |ranges: &[Range<u64>]| {
            let expected = ranges
                .iter()
                .flat_map(|range| &bytes[range.start as usize..range.end as usize])
                .copied()
                .collect::<Vec<_>>();
            let mut buffer = vec![0; expected.len()];
            checkpoint.read_ranges_into("stack", &mut ranges.iter().cloned(), &mut buffer).unwrap();
            assert_eq!(buffer, expected);
            filesystem.take_reads()
        };

        // Four rows fit in one read. At the right edge, the intervening padding leaves room for only three.
        let left = node.join("c.0.0.0").path().to_path_buf();
        let right = node.join("c.0.0.1").path().to_path_buf();
        assert_eq!(read(&[0..6, 10..16, 30..36, 40..46]), vec![(left.clone(), 0..24)]);
        assert_eq!(read(&[6..10, 16..20, 36..40, 46..50]), vec![(right.clone(), 0..16), (right, 18..22)]);

        // The first pair of partial rows meets in the chunk. The second pair leaves a gap of unrequested elements and
        // needs two reads.
        assert_eq!(read(&[2..6, 10..12]), vec![(left.clone(), 2..8)]);
        assert_eq!(read(&[0..2, 10..12]), vec![(left.clone(), 0..2), (left.clone(), 6..8)]);

        // Even with room to spare, skip a padded plane larger than both requested fragments combined.
        let corner = node.join("c.0.1.1").path().to_path_buf();
        assert_eq!(
            read(&[27..30, 56..57, 0..6, 10..16]),
            vec![(corner.clone(), 1..4), (corner, 12..13), (left, 0..12)],
        );

        // A different sharding may request ranges spanning multiple chunks.
        read(&[2..14, 16..16, 41..53]);

        // The destination must match the entire request even when the reads can be combined.
        let mismatch = Err(CheckpointError::InvalidArgument {
            message: "the byte ranges must exactly fill the destination".to_string(),
        });
        assert_eq!(checkpoint.read_ranges_into("stack", &mut [0..6, 10..16].into_iter(), &mut [0; 11]), mismatch);
        assert_eq!(checkpoint.read_ranges_into("stack", &mut [0..6, 10..16].into_iter(), &mut [0; 13]), mismatch);
    }

    #[cfg(feature = "zstd")]
    #[test]
    fn test_zarr_checkpoint_read_ranges_into_columns() {
        let temporary = tempfile::tempdir().unwrap();
        let filesystem = Arc::new(RecordingFileSystem::default());
        let directory = FileSystemPath::new(filesystem.clone(), temporary.path());
        let matrix = Array::matrix(5, 6, (0u8..30).collect()).unwrap();
        let format = ZarrFormat::new().with_chunk_shape("w", [3, 2]).with_shard_shape("w", [6, 6]).with_zstd(1);
        write(format, &directory, &[("w", matrix)]).unwrap();
        let checkpoint = ZarrCheckpoint::open(&directory).unwrap();

        // Each group of rows crosses two frames. Read the index once and each frame just once.
        let mut ranges = (0..5).map(|row| row * 6 + 1..row * 6 + 4);
        let mut output = [0; 15];
        checkpoint.read_ranges_into("w", &mut ranges, &mut output).unwrap();
        assert_eq!(output, [1, 2, 3, 7, 8, 9, 13, 14, 15, 19, 20, 21, 25, 26, 27]);
        assert_eq!(filesystem.take_reads().len(), 5);
    }

    #[test]
    fn test_zarr_shard_writer_write_scratch_bytes() {
        let temporary = tempfile::tempdir().unwrap();
        let directory = FileSystemPath::from(temporary.path());
        let format = ZarrFormat::new().with_chunk_shape("a", [2]).with_shard_shape("a", [4]);
        let arrays = [ArrayDescriptor::new("a", DataType::U8, [4], 0..4)];
        let writer = format.shard_writer(&directory, &arrays, &|_| None, true).unwrap().unwrap();
        assert_eq!(writer.write_scratch_bytes(0), 4 + 2 + 36);
    }

    #[cfg(feature = "object-store")]
    #[test]
    fn test_zarr_shard_writer_write_scratch_bytes_multipart() {
        let capacity = 24 << 20;
        let context = TransferContext::from(MemoryLimits::new().with_write_bytes(capacity));
        let directory = test_object_store_root().with_context(&context);
        let format = ZarrFormat::new().with_chunk_shape("a", [1 << 20]).with_shard_shape("a", [16 << 20]);
        let arrays = [ArrayDescriptor::new("a", DataType::U8, [16 << 20], 0..16 << 20)];
        let writer = format.shard_writer(&directory, &arrays, &|_| None, true).unwrap().unwrap();

        let input = capacity - writer.write_scratch_bytes(0);
        assert_eq!(input, (2 << 20) - 260);

        // Retain the transfer while the encoder starts the upload.
        let _download = MemoryBudget::Write.reserve(&context, input).unwrap();

        // Hold the padded object, inner chunk and index while measuring the remaining upload space.
        let _encoding = MemoryBudget::Write.reserve(&context, (17 << 20) + 260).unwrap();
        assert_eq!(MemoryBudget::Write.limit(&context), MINIMUM_PART_BYTES);
    }

    #[test]
    fn test_zarr_shard_writer_additional_writers() {
        // Processes and threads can write to the same file on a local disk, so one writer is enough there.
        let temporary = tempfile::tempdir().unwrap();
        let directory = FileSystemPath::from(temporary.path());
        let format = ZarrFormat::new().with_chunk_shape("a", [2]).with_write_concurrency(3);
        let arrays = [ArrayDescriptor::new("a", DataType::U8, [4], 0..4)];
        let writer = format.shard_writer(&directory, &arrays, &|_| None, true).unwrap().unwrap();
        assert!(writer.additional_writers().unwrap().is_empty());
    }

    #[cfg(feature = "object-store")]
    #[test]
    fn test_zarr_shard_writer_additional_writers_object_store() {
        let directory = test_object_store_root();
        let format = ZarrFormat::new().with_chunk_shape("a", [2]);
        #[cfg(feature = "zstd")]
        let format = format.with_zstd(1);
        let arrays = [ArrayDescriptor::new("a", DataType::U8, [4], 0..4)];
        let sequential = format.clone().with_write_concurrency(1);
        let writer = sequential.shard_writer(&directory, &arrays, &|_| None, true).unwrap().unwrap();
        assert!(writer.additional_writers().unwrap().is_empty());

        // Each writer keeps its own open chunk, so the writes of two chunks can alternate.
        let format = format.with_write_concurrency(3);
        let mut first = format.shard_writer(&directory, &arrays, &|_| None, true).unwrap().unwrap();
        let mut writers = first.additional_writers().unwrap();
        assert_eq!(writers.len(), 2);
        let mut second = writers.pop().unwrap();
        assert_eq!(second.chunk_shape(0), Some([2].as_slice()));
        assert_eq!(first.write_at(0, 0, &[1]), Ok(()));
        assert_eq!(second.write_at(0, 2, &[3]), Ok(()));
        assert_eq!(first.write_at(0, 1, &[2]), Ok(()));
        assert_eq!(second.write_at(0, 3, &[4]), Ok(()));
        assert_eq!(first.finish(), Ok(()));
        assert_eq!(second.finish(), Ok(()));
        assert_eq!(ZarrCheckpoint::open(&directory).unwrap().read_bytes("a", 0..4), Ok(vec![1, 2, 3, 4]));
    }

    #[test]
    fn test_map_concurrently() {
        assert_eq!(map_concurrently(0, 4, Ok), Ok(vec![]));
        assert_eq!(map_concurrently(9, 1, |index| Ok(2 * index)), Ok((0..9).map(|index| 2 * index).collect()));

        // Neither call returns before the other one starts, so this only finishes if two threads run at once.
        let barrier = Barrier::new(2);
        let wait = |index| {
            barrier.wait();
            Ok(index)
        };
        assert_eq!(map_concurrently(2, 2, wait), Ok(vec![0, 1]));

        // Only the calls before the failure run on a single thread.
        let count = AtomicUsize::new(0);
        let fail = |index| {
            count.fetch_add(1, Ordering::Relaxed);
            if index == 2 { Err(CheckpointError::InvalidArgument { message: "full".to_string() }) } else { Ok(()) }
        };
        let error = CheckpointError::InvalidArgument { message: "full".to_string() };
        assert_eq!(map_concurrently(5, 1, fail), Err(error));
        assert_eq!(count.into_inner(), 3);
    }

    #[test]
    fn test_encode_node_name() {
        assert_eq!(encode_node_name("$.layers[0].weight"), Ok("$.layers[0].weight".to_string()));
        assert_eq!(encode_node_name("$[\"a/b%\"]"), Ok("$[\"a%2Fb%25\"]".to_string()));
        assert_eq!(encode_node_name(r"a\b"), Ok("a%5Cb".to_string()));
        assert_eq!(encode_node_name("__x"), Ok("%5F_x".to_string()));
        assert_eq!(encode_node_name(".."), Ok("%2E%2E".to_string()));
        assert_eq!(encode_node_name("zarr.json"), Ok("zarr%2Ejson".to_string()));
        assert_eq!(encode_node_name("ZARR.JSON"), Ok("ZARR%2EJSON".to_string()));
        assert_eq!(encode_node_name(""), Err("array names must not be empty".to_string()));
    }
}
