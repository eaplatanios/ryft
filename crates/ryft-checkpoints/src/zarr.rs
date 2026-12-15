//! The [Zarr version 3](https://zarr-specs.readthedocs.io/en/latest/v3/core/index.html) array format, which is
//! available with the `zarr` feature.
//!
//! [`ZarrFormat`] stores a checkpointable as a Zarr v3 group with one array per leaf. The group lives in the
//! checkpointable directory and each array has its own subdirectory. Every directory representing a group or array
//! contains a `zarr.json` metadata document.
//!
//!   - The group document records the names of the arrays in the order in which they were written under the attribute
//!     `ryft.arrays`, which is the order in which [`ZarrCheckpoint`] lists them.
//!   - Every array document has the `regular` chunk grid, the `default` chunk key encoding with the `/` separator, the
//!     fill value that the specification prescribes for zero of its data type, and the `bytes` codec with little-endian
//!     byte order as its only codec, so chunks are not compressed. A compressing codec (e.g., `zstd`) would be a
//!     further entry in the same codec pipeline. The original array name is recorded under the attribute `ryft.name`,
//!     and `dimension_names` are omitted.
//!
//! # Data Types
//!
//! Data types map to the core Zarr data types (i.e., `bool`, `int8` to `int64`, `uint8` to `uint64`, `float16`,
//! `float32`, `float64`, `complex64`, and `complex128`), and `bf16` maps to the registered extension data type
//! `bfloat16`. Data types without a Zarr name that have a data type tag in this crate (e.g., `f8e4m3fn`) are stored as
//! the raw bits data type `r<bits>`, sized by the host storage width of one element (i.e., the bit width rounded up to
//! whole bytes, which is how host arrays store elements), and the tag is recorded under the attribute `ryft.data_type`,
//! so that reading restores the exact data type. The fill value of a raw bits data type is written as one zero per
//! byte. The specification states that its length equals `<N>`, which reads as the number of bits, but every integer of
//! the array describes one byte, so this format writes one integer per byte.
//!
//! # Chunks
//!
//! By default each nonempty array occupies one chunk. Distributed saves to object stores use one chunk per distinct
//! nonempty shard when the shards form a regular grid. Any combination of dimensions can be split. The shard at the
//! origin determines the chunk shape, and shards at the edges can be smaller in any dimension. For example, a `3 × 5`
//! matrix split in half along both dimensions uses four `2 × 3` chunks.
//!
//! An explicit budget in [`ZarrFormat::with_chunk_byte_size`] overrides the default and splits only the leading
//! dimension. Each chunk contains as many whole leading entries as fit in the requested byte budget, with a minimum of
//! one even when a single entry exceeds the budget. A regular grid requires a fixed shape, so the writer pads edge
//! chunks with the fill value and the reader ignores the padding.
//!
//! Chunk keys are `c/<i>/<j>/...` and `c` alone for rank-0 arrays. Empty arrays have positive chunk extents and no
//! chunks. For other arrays the writer stores every chunk. [`ZarrCheckpoint`] treats a missing chunk as a damaged
//! checkpoint even though the specification permits substituting the fill value.
//!
//! # Concurrent Writes
//!
//! Each file requires a separate write (e.g., a file synchronization on local disk or a request to an object store).
//! For many small arrays these operations can dominate save time. [`ZarrFormat::write_concurrency`] controls the number
//! of threads that can write files in parallel, including the caller. This helps most when storage can batch writes
//! (e.g., in the ext4 journal).
//!
//! In [`ArrayFormat::write`], the calling thread produces arrays one at a time in order. It hands small files directly
//! to waiting workers and writes files larger than [`CONCURRENT_WRITE_BYTE_LIMIT`] itself. This bounds the data held by
//! workers and keeps large arrays out of the handoff between threads.
//!
//! Distributed writers can fill disjoint ranges of the same chunk on shared file systems. On object stores,
//! [`ArrayFormat::shard_writer`] requires one process per chunk. When every chunk of an array lies within one shard,
//! its owner streams it directly. Otherwise the processes stage that array and write its chunks in round-robin order.
//! In both cases, the primary writes the metadata and a chunk can exceed the transfer limit.
//!
//! # Names
//!
//! Each array occupies a child node. Most parameter paths (e.g., `$.layers[0].weight`) are already valid Zarr node
//! names. The writer escapes `%` and path separators, the first `_` of a reserved `__` prefix, and periods in the
//! reserved name `zarr.json` (ignoring case) or in names consisting only of periods. It replaces each escaped byte
//! with `%` and two uppercase hexadecimal digits. Empty names and names that collide after lowercasing are rejected.
//!
//! The reader gets the original names from the group attributes. Without the group name table it uses each array's
//! `ryft.name` attribute or the literal node name.
//!
//! # Byte Ranges
//!
//! The [`ArrayDescriptor`]s of a [`ZarrCheckpoint`] carry virtual byte ranges, because the arrays do not share one
//! file. The range of every array starts where the range of the previous array ends, in the listed order, so the ranges
//! describe the sizes of the arrays and a consistent layout of the whole checkpointable.
//!
//! A read of a contiguous range within one chunk needs a single request. When rows of a logical range interleave
//! several chunks, the reader groups rows from each chunk into bounded reads and copies them into logical order.
//! [`Checkpoint::read_ranges_into`] also combines strided rows that follow each other in a chunk. It reads across
//! padding only when it fits in the remaining destination and removes it in place. Neither path combines rows if the
//! resulting read would contain more padding than data. Separate calls do not share a cache.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::fmt::Write;
use std::io::SeekFrom;
use std::ops::Range;
use std::sync::mpsc::sync_channel;
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::{self, Builder};

use ryft_core::{Array, ArrayAddressing, DataType, Typed};
use serde_json::{Value, json};

use crate::arrays::{array_byte_count, data_type_from_tag, data_type_tag, invalid_read_length, little_endian_bytes};
use crate::filesystems::read_buffer;
use crate::formats::{validate_shard_write, write_chunks};
use crate::metadata::read_json;
use crate::{
    ArrayDescriptor, ArrayFormat, ArraySpecification, Checkpoint, CheckpointError, CheckpointPath, FileWriter,
    MultiprocessingOptions, ShardWriter, SharedFileWriter,
};

// TODO(eaplatanios): Review this module.

/// Name of the metadata document of every Zarr node.
pub const ZARR_METADATA_FILE_NAME: &str = "zarr.json";

/// Largest number of bytes of a file that [`ZarrFormat`] hands to its writer threads. Larger files are written by the
/// thread that produces the arrays, which bounds the bytes that wait to be written.
pub const CONCURRENT_WRITE_BYTE_LIMIT: usize = 8 << 20;

/// Default limit on threads writing [`ZarrFormat`] files concurrently. Writer threads mostly wait for storage, so the
/// number is not tied to the number of processor cores.
pub const DEFAULT_WRITE_CONCURRENCY: usize = 32;

/// [`ArrayFormat`] that stores the arrays of a checkpointable as a Zarr v3 group. Refer to the
/// [module documentation](self) for the layout, data types, chunking, concurrent writes, and names.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct ZarrFormat {
    /// Target number of bytes per chunk, with a minimum of one leading entry.
    chunk_byte_size: Option<u64>,

    /// Largest number of threads that write files at the same time.
    write_concurrency: usize,
}

impl ZarrFormat {
    /// Creates a [`ZarrFormat`] with the [default chunk layout](self#chunks) and up to [`DEFAULT_WRITE_CONCURRENCY`]
    /// threads writing files.
    #[inline]
    pub fn new() -> Self {
        Self { chunk_byte_size: None, write_concurrency: DEFAULT_WRITE_CONCURRENCY }
    }

    /// Returns this format with a target of `chunk_byte_size` bytes per chunk. Each chunk holds at least one whole
    /// leading entry, even when that exceeds the target. With [`None`], distributed saves to object stores use one
    /// chunk per shard when the shards form a regular grid, allowing smaller shards at its edges. Other saves use a
    /// single chunk per nonempty array.
    #[inline]
    pub fn with_chunk_byte_size(mut self, chunk_byte_size: Option<u64>) -> Self {
        self.chunk_byte_size = chunk_byte_size;
        self
    }

    /// Returns this format with files written on up to `write_concurrency` threads at the same time. With a concurrency
    /// of one (or zero, which behaves like one), every file is written by the calling thread.
    #[inline]
    pub fn with_write_concurrency(mut self, write_concurrency: usize) -> Self {
        self.write_concurrency = write_concurrency.max(1);
        self
    }

    /// Returns the target number of bytes per chunk, or [`None`] for the [default chunk layout](self#chunks).
    #[inline]
    pub fn chunk_byte_size(&self) -> Option<u64> {
        self.chunk_byte_size
    }

    /// Returns the largest number of threads that write files at the same time.
    #[inline]
    pub fn write_concurrency(&self) -> usize {
        self.write_concurrency
    }

    /// Returns the chunk shape for an array of `shape` occupying `byte_count` logical bytes.
    fn chunk_shape(shape: &[usize], byte_count: u64, chunk_byte_size: Option<u64>) -> Vec<usize> {
        let mut chunk_shape = shape.iter().map(|extent| (*extent).max(1)).collect::<Vec<_>>();
        if let (Some(target), Some(leading)) = (chunk_byte_size, chunk_shape.first_mut())
            && byte_count != 0
        {
            let entry_byte_count = byte_count / *leading as u64;
            *leading = (target / entry_byte_count).clamp(1, *leading as u64) as usize;
        }
        chunk_shape
    }

    /// Validates the specifications and computes every array layout. Only the primary writes the group document.
    fn prepare_group(
        &self,
        directory: &CheckpointPath,
        specifications: &[ArraySpecification],
        shard_shape: &dyn Fn(usize) -> Option<Vec<usize>>,
        primary: bool,
    ) -> Result<Vec<ZarrArrayLayout>, CheckpointError> {
        let mut layouts = Vec::with_capacity(specifications.len());
        let mut node_names = HashSet::with_capacity(specifications.len());
        let mut offset = 0u64;
        for (index, specification) in specifications.iter().enumerate() {
            let name = specification.name();
            let invalid = |message: String| CheckpointError::InvalidArray { name: name.to_string(), message };
            let r#type = specification.r#type();
            let data_type = ZarrDataType::from_data_type(r#type.data_type()).map_err(invalid)?;
            let shape = r#type
                .static_dimensions()
                .ok_or_else(|| invalid(format!("type `{type}` does not have a static shape")))?;

            // Node names are directory names, so names that differ only in case would share one directory on file
            // systems that ignore case (e.g., the default ones of macOS and Windows).
            let node_name = encode_node_name(name).map_err(invalid)?;
            if !node_names.insert(node_name.to_lowercase()) {
                return Err(invalid(
                    "array name is used more than once, or differs from another array name only in case".to_string(),
                ));
            }

            let byte_count = array_byte_count(r#type.data_type(), &shape)
                .ok_or_else(|| invalid("array byte count overflows".to_string()))?;
            offset = offset.checked_add(byte_count).ok_or_else(|| invalid("array offset overflows".to_string()))?;

            let chunk_shape = if self.chunk_byte_size.is_none()
                && let Some(chunk) = shard_shape(index)
            {
                chunk
            } else {
                Self::chunk_shape(&shape, byte_count, self.chunk_byte_size)
            };
            let grid = ZarrGrid::new(&shape, chunk_shape, data_type.data_type).map_err(invalid)?;
            layouts.push(ZarrArrayLayout { data_type, node_name, shape, byte_count, grid });
        }

        if primary {
            directory.create_directory()?;
            let names = specifications.iter().map(ArraySpecification::name).collect::<Vec<_>>();
            let group = json!({"zarr_format": 3, "node_type": "group", "attributes": {"ryft": {"arrays": names}}});
            directory.join(ZARR_METADATA_FILE_NAME).write(&document_bytes(&group))?;
        }
        Ok(layouts)
    }

    /// Prepares the group and array metadata once, whether the processes write shared ranges or whole chunks.
    fn prepare_writer(
        &self,
        directory: &CheckpointPath,
        arrays: &[ArrayDescriptor],
        shard_shape: &dyn Fn(usize) -> Option<Vec<usize>>,
        primary: bool,
        shared: bool,
    ) -> Result<ZarrShardWriter, CheckpointError> {
        let specifications = arrays.iter().map(ArraySpecification::from).collect::<Vec<_>>();
        let layouts = self.prepare_group(directory, &specifications, shard_shape, primary)?;
        if primary {
            for (array, layout) in arrays.iter().zip(&layouts) {
                layout.write_metadata(directory, array.name())?;
            }
        }
        Ok(ZarrShardWriter { directory: directory.clone(), layouts, shared, current: None })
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

    fn distributed_write_key(&self) -> String {
        format!("{}:{:?}", self.name(), self.chunk_byte_size)
    }

    fn shard_writer(
        &self,
        directory: &CheckpointPath,
        arrays: &[ArrayDescriptor],
        shard_shape: &dyn Fn(usize) -> Option<Vec<usize>>,
        primary: bool,
    ) -> Result<Option<Box<dyn ShardWriter>>, CheckpointError> {
        // On a shared file system, splitting an array would create extra files without saving a copy.
        let shared = directory.filesystem().supports_shared_writes();
        let shard_shape = if shared { &|_| None } else { shard_shape };
        Ok(Some(Box::new(self.prepare_writer(directory, arrays, shard_shape, primary, shared)?)))
    }

    fn write<'o>(
        &self,
        directory: &CheckpointPath,
        specifications: &[ArraySpecification],
        produce: &mut dyn FnMut(usize) -> Result<Cow<'o, Array>, CheckpointError>,
    ) -> Result<(), CheckpointError> {
        let layouts = self.prepare_group(directory, specifications, &|_| None, true)?;

        // Reserve a slot for the calling thread, which can write a large file while workers write smaller ones.
        let worker_count = (self.write_concurrency - 1).min(specifications.len());
        if worker_count == 0 || specifications.len() == 1 {
            return write_arrays(directory, specifications, &layouts, produce, &mut |path, bytes| path.write(&bytes));
        }

        // The channel has no buffer, so the files that wait to be written are the ones that the writer threads hold and
        // the one that is being handed over. Writer threads keep receiving after a failure, so that handing a file over
        // never blocks forever, and the first failure is returned once the calling thread notices it.
        let (sender, receiver) = sync_channel::<(CheckpointPath, Vec<u8>)>(0);
        let receiver = Arc::new(Mutex::new(receiver));
        let failure = OnceLock::new();

        let written = thread::scope(|scope| {
            let failure = &failure;
            for _ in 0..worker_count {
                let receiver = receiver.clone();
                let worker =
                    Builder::new().name("ryft-checkpoint-zarr-write".to_string()).spawn_scoped(scope, move || {
                        loop {
                            let file = receiver.lock().expect("the Zarr receiver lock was poisoned").recv();
                            let Ok((path, bytes)) = file else {
                                break;
                            };

                            if let Err(error) = path.write(&bytes) {
                                failure.get_or_init(|| error);
                            }
                        }
                    });
                if let Err(error) = worker {
                    // Dropping the sender lets the writer threads that did start finish.
                    drop(sender);
                    return Err(CheckpointError::Io { path: directory.to_string(), message: error.to_string() });
                }
            }

            // Only workers own the receiver. If the last worker panics, a blocked producer must wake up.
            drop(receiver);
            let written = write_arrays(directory, specifications, &layouts, produce, &mut |path, bytes| {
                if let Some(error) = failure.get() {
                    return Err(error.clone());
                }

                if bytes.len() > CONCURRENT_WRITE_BYTE_LIMIT {
                    return path.write(&bytes);
                }
                sender.send((path, bytes.into_owned())).map_err(|_| CheckpointError::Io {
                    path: directory.to_string(),
                    message: "the threads that write Zarr files have stopped".to_string(),
                })
            });

            // Close the channel before the scope joins the workers waiting for the next file.
            drop(sender);
            written
        });

        written?;
        failure.into_inner().map_or(Ok(()), Err)
    }

    fn write_from_checkpoint(
        &self,
        directory: &CheckpointPath,
        checkpoint: &dyn Checkpoint,
        chunk_byte_size: usize,
        multiprocessing: &MultiprocessingOptions,
    ) -> Result<(), CheckpointError> {
        let mut writer =
            self.prepare_writer(directory, checkpoint.arrays(), &|_| None, multiprocessing.is_primary(), false)?;

        // Keep distributing chunks across array boundaries so even arrays stored as one chunk share the work. Without a
        // designated primary each process writes a complete checkpoint to its own directory.
        let (process_index, process_count) = if multiprocessing.primary_process().is_some() {
            (multiprocessing.process_index(), multiprocessing.process_count())
        } else {
            (0, 1)
        };
        let mut owners = (0..process_count).cycle();
        for index in 0..checkpoint.arrays().len() {
            write_chunks(&mut writer, checkpoint, index, chunk_byte_size, process_index, &mut owners)?;
        }
        Box::new(writer).finish()
    }

    fn open(&self, directory: &CheckpointPath) -> Result<Box<dyn Checkpoint>, CheckpointError> {
        Ok(Box::new(ZarrCheckpoint::open(directory)?))
    }
}

/// [`Checkpoint`] over a Zarr v3 group that [`ZarrFormat`] wrote, which works on every
/// [`FileSystem`](crate::FileSystem) and reads only the chunks that a read needs. Refer to the
/// [module documentation](self) for the virtual byte ranges of its descriptors.
#[derive(Clone, Debug)]
pub struct ZarrCheckpoint {
    /// Root directory of the group.
    directory: CheckpointPath,

    /// Descriptors of all arrays, in the order of the group attributes.
    arrays: Vec<ArrayDescriptor>,

    /// Storage of every array, in the same order.
    storages: Vec<ZarrArrayStorage>,

    /// Index into both ordered lists for each logical array name.
    indices: HashMap<String, usize>,
}

impl ZarrCheckpoint {
    /// Opens the Zarr v3 group rooted at `directory` and validates the metadata of all of its arrays. Arrays are listed
    /// in the order that the group attribute `ryft.arrays` records, or, when the group has no such attribute (e.g.,
    /// because another tool wrote it), in the order of their node names. In the latter case an array's `ryft.name`
    /// attribute supplies the logical name when present. Otherwise the node name is used verbatim.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::Io`] if a metadata document cannot be read, and [`CheckpointError::InvalidFile`] if
    /// one is malformed or uses a feature that this reader does not support (e.g., a compressing codec).
    pub fn open(directory: &CheckpointPath) -> Result<Self, CheckpointError> {
        let group_path = directory.join(ZARR_METADATA_FILE_NAME);
        let group: Value = read_json(&group_path)?;
        let invalid = |message: String| CheckpointError::InvalidFile { path: group_path.to_string(), message };
        if group.get("zarr_format") != Some(&json!(3)) || group.get("node_type") != Some(&json!("group")) {
            return Err(invalid("the document does not describe a Zarr v3 group".to_string()));
        }

        // Without the ordered name table, read nodes at their actual paths. Foreign node names may contain literal
        // percent signs and must never pass through Ryft's name encoding.
        let nodes = match group.pointer("/attributes/ryft/arrays") {
            Some(Value::Array(names)) => names
                .iter()
                .map(|name| {
                    let name = name
                        .as_str()
                        .ok_or_else(|| invalid("attribute `ryft.arrays` must hold strings".to_string()))?;
                    Ok((Some(name), encode_node_name(name).map_err(invalid)?))
                })
                .collect::<Result<Vec<_>, CheckpointError>>()?,
            Some(_) => return Err(invalid("attribute `ryft.arrays` must be an array".to_string())),
            None => directory
                .list()?
                .into_iter()
                .filter(|name| name != ZARR_METADATA_FILE_NAME)
                .map(|name| (None, name))
                .collect(),
        };

        let mut arrays = Vec::with_capacity(nodes.len());
        let mut storages = Vec::with_capacity(nodes.len());
        let mut indices = HashMap::with_capacity(nodes.len());
        let mut offset = 0u64;
        for (name, node_name) in nodes {
            let mut node = directory.join(&node_name);

            if let Some(name) = name {
                // Older writers on case-sensitive file systems escaped only the exact spelling of `zarr.json`.
                if name != ZARR_METADATA_FILE_NAME
                    && name.eq_ignore_ascii_case(ZARR_METADATA_FILE_NAME)
                    && !node.exists()?
                {
                    node = directory.join(name);
                }

                // Earlier Unix writers left backslashes literal. Never treat one as a directory separator.
                #[cfg(unix)]
                if node_name.contains("%5C") && !node.exists()? {
                    node = directory.join(node_name.replace("%5C", "\\"));
                }
            } else if !node.is_directory()? {
                continue;
            }

            let (descriptor, storage) = ZarrArrayStorage::open(node, name, offset)?;
            if indices.insert(descriptor.name().to_string(), arrays.len()).is_some() {
                return Err(invalid(format!("array name `{}` appears more than once", descriptor.name())));
            }
            offset = descriptor.byte_range().end;
            arrays.push(descriptor);
            storages.push(storage);
        }

        Ok(Self { directory: directory.clone(), arrays, storages, indices })
    }

    /// Returns the root directory of the group.
    #[inline]
    pub fn directory(&self) -> &CheckpointPath {
        &self.directory
    }
}

impl Checkpoint for ZarrCheckpoint {
    #[inline]
    fn arrays(&self) -> &[ArrayDescriptor] {
        &self.arrays
    }

    fn array(&self, name: &str) -> Option<&ArrayDescriptor> {
        self.indices.get(name).map(|&index| &self.arrays[index])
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

/// A process writes successive ranges of a tile into the corresponding chunk files. Keep only one file open, even if
/// the tile spans many chunks. Another process can be writing other columns of the same chunk.
struct ZarrShardWriter {
    /// Root of the Zarr group.
    directory: CheckpointPath,

    /// Layout of each array in specification order.
    layouts: Vec<ZarrArrayLayout>,

    /// Whether processes can write disjoint ranges of the same file.
    shared: bool,

    /// Array index, chunk index and open writer for the last chunk touched.
    current: Option<(usize, u64, ZarrChunkWriter)>,
}

impl ShardWriter for ZarrShardWriter {
    fn chunk_shape(&self, index: usize) -> Option<&[usize]> {
        if self.shared { None } else { Some(&self.layouts.get(index)?.grid.chunk_shape) }
    }

    fn write_at(&mut self, index: usize, mut offset: u64, mut bytes: &[u8]) -> Result<(), CheckpointError> {
        validate_shard_write(index, offset, bytes, self.layouts.get(index).map(|layout| layout.byte_count))?;
        let layout = &self.layouts[index];
        let size = layout.grid.chunk_byte_count;
        while !bytes.is_empty() {
            let span = layout.grid.span(&layout.shape, layout.byte_count, offset);
            let chunk = span.chunk;
            if self.current.as_ref().is_none_or(|&(array, part, _)| (array, part) != (index, chunk)) {
                if let Some((_, _, writer)) = self.current.take() {
                    writer.finish()?;
                }
                let path = layout.chunk_path(&self.directory.join(&layout.node_name), chunk)?;
                let writer = if self.shared {
                    ZarrChunkWriter::Shared(path.shared_writer()?)
                } else {
                    ZarrChunkWriter::Sequential { writer: path.writer()?, remaining: size }
                };
                self.current = Some((index, chunk, writer));
            }

            let start = span.offset;
            let count = span.length.min(bytes.len() as u64);
            let (part, remaining) = bytes.split_at(count as usize);
            bytes = remaining;
            offset += count;

            // The process writing the final byte of a run also supplies any padding before the next run.
            let mut padding = if count == span.length { span.padding } else { 0 };
            let io_error = |error: std::io::Error| CheckpointError::Io {
                path: layout.node_name.clone(),
                message: error.to_string(),
            };
            let writer: &mut dyn FileWriter = match &mut self.current.as_mut().unwrap().2 {
                ZarrChunkWriter::Shared(writer) => {
                    writer.seek(SeekFrom::Start(start)).map_err(io_error)?;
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
            };
            writer.write_all(part).map_err(io_error)?;

            // Reuse the same zeroes for every padded row, even when a whole plane needs padding.
            const ZEROES: &[u8] = &[0; 8 * 1024];
            while padding != 0 {
                let count = padding.min(ZEROES.len() as u64) as usize;
                writer.write_all(&ZEROES[..count]).map_err(io_error)?;
                padding -= count as u64;
            }
        }
        Ok(())
    }

    fn finish(self: Box<Self>) -> Result<(), CheckpointError> {
        if let Some((_, _, writer)) = self.current {
            writer.finish()?;
        }
        Ok(())
    }
}

/// A shared chunk can receive writes at arbitrary offsets. An object must be streamed by a single process.
enum ZarrChunkWriter {
    /// File shared by processes writing disjoint ranges.
    Shared(Box<dyn SharedFileWriter>),

    /// Chunk assigned to a single process.
    Sequential {
        /// Stream to the final chunk key.
        writer: Box<dyn FileWriter>,

        /// Bytes still required before publication, including any padding.
        remaining: u64,
    },
}

impl ZarrChunkWriter {
    /// Refuses to publish a partially written object.
    fn finish(self) -> Result<(), CheckpointError> {
        match self {
            Self::Shared(writer) => writer.finish(),
            Self::Sequential { writer, remaining: 0 } => writer.finish(),
            Self::Sequential { remaining, .. } => Err(CheckpointError::InvalidArgument {
                message: format!("sequential Zarr chunk is missing {remaining} bytes"),
            }),
        }
    }
}

/// Layout of one array in a Zarr group that [`ZarrFormat`] writes.
struct ZarrArrayLayout {
    /// Zarr data type of the array.
    data_type: ZarrDataType,

    /// Name of the child node that stores the array.
    node_name: String,

    /// Shape of the array.
    shape: Vec<usize>,

    /// Logical size of the array, excluding padding.
    byte_count: u64,

    /// Regular grid of the stored chunks.
    grid: ZarrGrid,
}

impl ZarrArrayLayout {
    /// Creates the node of this array and writes its metadata.
    fn write_metadata(&self, directory: &CheckpointPath, name: &str) -> Result<(), CheckpointError> {
        let node = directory.join(&self.node_name);
        node.create_directory()?;
        node.join(ZARR_METADATA_FILE_NAME).write(&self.document(name))
    }

    /// Returns the metadata document of this array.
    fn document(&self, name: &str) -> Vec<u8> {
        let mut attributes = json!({"ryft": {"name": name}});
        if let Some(tag) = self.data_type.tag {
            attributes["ryft"]["data_type"] = json!(tag);
        }

        document_bytes(&json!({
            "zarr_format": 3,
            "node_type": "array",
            "shape": self.shape,
            "data_type": self.data_type.name,
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": self.grid.chunk_shape}},
            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
            "fill_value": self.data_type.fill_value(),
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "attributes": attributes,
        }))
    }

    /// Returns the path of a chunk and creates its parent directory, which another process may also be creating.
    fn chunk_path(&self, node: &CheckpointPath, chunk: u64) -> Result<CheckpointPath, CheckpointError> {
        let path = self.grid.path(node, &self.shape, '/', chunk);
        path.parent().unwrap().create_directory()?;
        Ok(path)
    }
}

/// Zarr data type of one array, together with the Ryft data type that it stores.
#[derive(Clone, Debug, PartialEq)]
struct ZarrDataType {
    /// Ryft data type of the elements.
    data_type: DataType,

    /// Zarr data type name (e.g., `float32` or `r8`).
    name: String,

    /// Data type tag of the crate that is recorded for raw bits data types.
    tag: Option<&'static str>,

    /// Number of bytes that one element occupies.
    element_byte_count: usize,
}

impl ZarrDataType {
    /// Names of data types with a native representation in the format.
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
        (DataType::F16, "float16"),
        (DataType::BF16, "bfloat16"),
        (DataType::F32, "float32"),
        (DataType::F64, "float64"),
        (DataType::C64, "complex64"),
        (DataType::C128, "complex128"),
    ];

    /// Returns the Zarr data type that stores `data_type`, or an error message if there is none.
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

    /// Returns the Zarr data type named `name` whose raw bits data type, if any, stores the data type tagged `tag`.
    fn from_name(name: &str, tag: Option<&str>) -> Result<Self, String> {
        if let Some(bits) = name.strip_prefix('r') {
            if bits.parse::<usize>().is_err() {
                return Err(format!("unsupported data type `{name}`"));
            }
            let tag = tag.ok_or_else(|| format!("raw data type `{name}` needs the attribute `ryft.data_type`"))?;
            let data_type = data_type_from_tag(tag).ok_or_else(|| format!("unsupported data type tag `{tag}`"))?;
            let zarr_data_type = Self::from_data_type(data_type)?;
            if zarr_data_type.name != name {
                return Err(format!("raw data type `{name}` does not match the data type tag `{tag}`"));
            }
            return Ok(zarr_data_type);
        }

        let data_type = Self::NAMES
            .iter()
            .find_map(|&(data_type, candidate)| (candidate == name).then_some(data_type))
            .ok_or_else(|| format!("unsupported data type `{name}`"))?;
        Self::from_data_type(data_type)
    }

    /// Returns the JSON fill value that represents zero of this data type, following the permitted fill values of the
    /// specification.
    fn fill_value(&self) -> Value {
        match self.data_type {
            DataType::Boolean => json!(false),
            DataType::F16 | DataType::BF16 | DataType::F32 | DataType::F64 => json!(0.0),
            DataType::C64 | DataType::C128 => json!([0.0, 0.0]),
            _ if self.tag.is_some() => json!(vec![0; self.element_byte_count]),
            _ => json!(0),
        }
    }
}

/// Location and chunking of one stored array.
#[derive(Clone, Debug)]
struct ZarrArrayStorage {
    /// Directory of the array node.
    node: CheckpointPath,

    /// Regular grid of the stored chunks.
    grid: ZarrGrid,

    /// Separator of the chunk keys.
    separator: char,
}

impl ZarrArrayStorage {
    /// Reads and validates the array node, assigning its descriptor the next virtual byte range starting at `offset`.
    fn open(node: CheckpointPath, name: Option<&str>, offset: u64) -> Result<(ArrayDescriptor, Self), CheckpointError> {
        let path = node.join(ZARR_METADATA_FILE_NAME);
        let document: Value = read_json(&path)?;
        let invalid = |message: String| CheckpointError::InvalidFile { path: path.to_string(), message };
        if document.get("zarr_format") != Some(&json!(3)) || document.get("node_type") != Some(&json!("array")) {
            return Err(invalid("the document does not describe a Zarr v3 array".to_string()));
        }

        let name = name
            .or_else(|| document.pointer("/attributes/ryft/name").and_then(Value::as_str))
            .or_else(|| node.file_name())
            .ok_or_else(|| invalid("missing array name".to_string()))?;

        let extents = |value: Option<&Value>, field: &str| {
            value
                .and_then(Value::as_array)
                .and_then(|extents| extents.iter().map(|extent| usize::try_from(extent.as_u64()?).ok()).collect())
                .ok_or_else(|| invalid(format!("field `{field}` must be an array of non-negative integers")))
        };
        let shape: Vec<usize> = extents(document.get("shape"), "shape")?;

        let data_type_name = document
            .get("data_type")
            .and_then(Value::as_str)
            .ok_or_else(|| invalid("field `data_type` must be a string".to_string()))?;
        let tag = document.pointer("/attributes/ryft/data_type").and_then(Value::as_str);
        let data_type = ZarrDataType::from_name(data_type_name, tag).map_err(invalid)?;
        if document.get("fill_value").is_none() {
            return Err(invalid("field `fill_value` is missing".to_string()));
        }

        if document.pointer("/chunk_grid/name") != Some(&json!("regular")) {
            return Err(invalid("only the `regular` chunk grid is supported".to_string()));
        }
        let chunk_shape: Vec<usize> =
            extents(document.pointer("/chunk_grid/configuration/chunk_shape"), "chunk_shape")?;
        let grid = ZarrGrid::new(&shape, chunk_shape, data_type.data_type).map_err(invalid)?;
        let byte_count = array_byte_count(data_type.data_type, &shape)
            .ok_or_else(|| invalid("array byte count overflows".to_string()))?;
        let end = offset.checked_add(byte_count).ok_or_else(|| invalid("array offset overflows".to_string()))?;

        let separator = match document.pointer("/chunk_key_encoding/name") {
            Some(name) if name == "default" => match document.pointer("/chunk_key_encoding/configuration/separator") {
                None => '/',
                Some(separator) if separator == "/" => '/',
                Some(separator) if separator == "." => '.',
                Some(separator) => return Err(invalid(format!("unsupported chunk key separator {separator}"))),
            },
            _ => return Err(invalid("only the `default` chunk key encoding is supported".to_string())),
        };

        // The `bytes` codec with little-endian byte order must be the only codec, and its byte order may only be
        // omitted for single byte data types.
        let codecs = document
            .get("codecs")
            .and_then(Value::as_array)
            .ok_or_else(|| invalid("field `codecs` must be an array".to_string()))?;
        for codec in codecs {
            let name = codec.get("name").and_then(Value::as_str).unwrap_or_default();
            if name != "bytes" {
                return Err(invalid(format!("unsupported codec `{name}`")));
            }
            match codec.pointer("/configuration/endian") {
                Some(endian) if endian == "little" => {}
                None if data_type.element_byte_count == 1 => {}
                _ => return Err(invalid("the `bytes` codec must use little-endian byte order".to_string())),
            }
        }
        if codecs.len() != 1 {
            return Err(invalid("exactly one `bytes` codec is supported".to_string()));
        }

        if let Some(transformers) = document.get("storage_transformers")
            && !matches!(transformers, Value::Array(entries) if entries.is_empty())
        {
            return Err(invalid("storage transformers are not supported".to_string()));
        }

        let descriptor = ArrayDescriptor::new(name, data_type.data_type, shape, offset..end);
        Ok((descriptor, Self { node, grid, separator }))
    }

    /// Reads the intersecting chunks in logical order. Only the first span in each chunk issues reads.
    fn read(&self, array: &ArrayDescriptor, range: Range<u64>) -> Result<Vec<u8>, CheckpointError> {
        if range.is_empty() {
            return Ok(Vec::new());
        }

        let shape = array.shape();
        let span = self.grid.span(shape, range.end, range.start);
        if span.start + span.length == range.end {
            let path = self.grid.path(&self.node, shape, self.separator, span.chunk);
            return path.read_range(span.offset..span.offset + span.length);
        }

        let mut bytes = read_buffer(&self.node, (range.end - range.start) as usize)?;
        self.read_into(array, range, span, &mut bytes)?;
        Ok(bytes)
    }

    /// Reads successive ranges that follow one another in a chunk directly into their common destination.
    fn read_ranges_into(
        &self,
        array: &ArrayDescriptor,
        ranges: &mut dyn Iterator<Item = Range<u64>>,
        mut bytes: &mut [u8],
    ) -> Result<(), CheckpointError> {
        let span = |start| self.grid.span(array.shape(), array.byte_count(), start);
        let mut ranges = ranges.peekable();
        while let Some(range) = ranges.next() {
            let count = array.validate_read_range(&range)?;
            if count == 0 {
                continue;
            }
            if count > bytes.len() {
                return Err(invalid_read_length());
            }

            // A row can itself cross chunk boundaries when the requested sharding differs from the stored grid.
            let first = span(range.start);
            if count as u64 > first.length {
                self.read_into(array, range, first, &mut bytes[..count])?;
                bytes = &mut bytes[count..];
                continue;
            }

            // Only cross a gap if it consists entirely of padding. The first and last rows may be partial.
            let mut last = first;
            let mut end = first.offset + count as u64;
            let mut length = count;
            while end == last.offset + last.length
                && let Some(next) = ranges.peek()
                && next.start == last.next
                && !next.is_empty()
            {
                let count = array.validate_read_range(next)?;
                let row = span(next.start);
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

            let path = self.grid.path(&self.node, array.shape(), self.separator, first.chunk);
            let size = (end - first.offset) as usize;
            path.read_range_into(first.offset, &mut bytes[..size])?;

            // Compact padded rows in the upload buffer. No list of row offsets or second buffer is needed.
            if size != length {
                let mut row = first;
                let mut written = 0;
                while row.start != last.start {
                    written += row.length as usize;
                    row = span(row.next);
                    let start = (row.offset - first.offset) as usize;
                    let count = row.length.min((length - written) as u64) as usize;
                    bytes.copy_within(start..start + count, written);
                }
            }
            bytes = &mut bytes[length..];
        }
        if !bytes.is_empty() {
            return Err(invalid_read_length());
        }
        Ok(())
    }

    /// Reads a logical range spanning several runs, starting with `span`.
    fn read_into(
        &self,
        array: &ArrayDescriptor,
        range: Range<u64>,
        mut span: ZarrSpan,
        bytes: &mut [u8],
    ) -> Result<(), CheckpointError> {
        let shape = array.shape();
        loop {
            if span.previous_end <= range.start {
                let path = self.grid.path(&self.node, shape, self.separator, span.chunk);
                self.grid.read_chunk(&path, shape, &range, span, bytes)?;
            }

            let start = span.start + span.length;
            if start == range.end {
                return Ok(());
            }
            span = self.grid.span(shape, range.end, start);
        }
    }
}

/// Regular grid shared by Zarr readers and writers. Shapes and byte counts are validated before indexing.
#[derive(Clone, Debug)]
struct ZarrGrid {
    /// Full shape, including padding, of every chunk.
    chunk_shape: Vec<usize>,

    /// Number of bytes in a full chunk.
    chunk_byte_count: u64,

    /// Dimensions before the innermost split index rows. The remaining dimensions form one contiguous row.
    outer_rank: usize,

    /// Width of a row in the logical array.
    row_bytes: u64,

    /// Width of a row in a chunk, including padding.
    chunk_row_bytes: u64,
}

impl ZarrGrid {
    /// Validates the grid independently of whether the array contains any elements.
    fn new(shape: &[usize], chunk_shape: Vec<usize>, data_type: DataType) -> Result<Self, String> {
        if chunk_shape.len() != shape.len() || chunk_shape.contains(&0) {
            return Err("the chunk shape must have one positive extent per dimension".to_string());
        }
        let chunk_byte_count =
            array_byte_count(data_type, &chunk_shape).ok_or_else(|| "chunk byte count overflows".to_string())?;

        // Collapse the unsplit trailing dimensions. For scalar and leading-axis chunks this leaves a single row and the
        // mapping reduces to division and remainder by the chunk byte count.
        let outer_rank = shape.iter().zip(&chunk_shape).rposition(|(n, k)| n != k).unwrap_or(0);
        let row_bytes = array_byte_count(data_type, &shape[outer_rank..])
            .ok_or_else(|| "array byte count overflows".to_string())?;
        let chunk_row_bytes = array_byte_count(data_type, &chunk_shape[outer_rank..]).unwrap();
        Ok(Self { chunk_shape, chunk_byte_count, outer_rank, row_bytes, chunk_row_bytes })
    }

    /// Expands a row-major chunk index into a Zarr v3 key.
    fn path(&self, node: &CheckpointPath, shape: &[usize], separator: char, mut chunk: u64) -> CheckpointPath {
        let mut key = String::from("c");
        if self.outer_rank == 0 {
            for _ in shape {
                write!(key, "{separator}{chunk}").unwrap();
                chunk = 0;
            }
            return node.join(key);
        }

        let mut count = shape.iter().zip(&self.chunk_shape).map(|(&n, &k)| n.div_ceil(k) as u64).product::<u64>();
        for (&extent, &size) in shape.iter().zip(&self.chunk_shape) {
            count /= extent.div_ceil(size) as u64;
            write!(key, "{separator}{}", chunk / count).unwrap();
            chunk %= count;
        }
        node.join(key)
    }

    /// Finds the longest run of `start..end` that is contiguous both in the array and in one chunk.
    fn span(&self, shape: &[usize], end: u64, start: u64) -> ZarrSpan {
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

        // The gap between consecutive runs in the logical array starts with the other columns of this row. Each outer
        // dimension adds the rows that belong to other chunks along that dimension.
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

            // The first dimension that can advance gives the next row in this chunk. Carrying across a dimension skips
            // the other chunks in the array and any padded rows in the file.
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

    /// Gathers successive rows from one object. Limit each read, including any padding, to the size of the request even
    /// when an external writer used chunks much larger than the array.
    fn read_chunk(
        &self,
        path: &CheckpointPath,
        shape: &[usize],
        range: &Range<u64>,
        mut first: ZarrSpan,
        bytes: &mut [u8],
    ) -> Result<(), CheckpointError> {
        loop {
            let mut last = first;
            let mut length = first.length as usize;
            while last.next < range.end {
                let next = self.span(shape, range.end, last.next);
                length += next.length as usize;
                if !read_fits(next.offset + next.length - first.offset, length, bytes.len()) {
                    break;
                }
                last = next;
            }

            if first.start == last.start {
                path.read_range_into(first.offset, &mut bytes[first.destination(range.start)])?;
            } else {
                let data = path.read_range(first.offset..last.offset + last.length)?;
                let mut span = first;
                loop {
                    let source = (span.offset - first.offset) as usize;
                    bytes[span.destination(range.start)].copy_from_slice(&data[source..source + span.length as usize]);
                    if span.start == last.start {
                        break;
                    }
                    span = self.span(shape, range.end, span.next);
                }
            }

            if last.next >= range.end {
                return Ok(());
            }
            first = self.span(shape, range.end, last.next);
        }
    }
}

/// Contiguous part of a logical array in a single Zarr chunk.
#[derive(Clone, Copy)]
struct ZarrSpan {
    /// Start in the logical array.
    start: u64,

    /// Row-major index of the chunk.
    chunk: u64,

    /// Start within the padded chunk.
    offset: u64,

    /// Logical bytes remaining in this run.
    length: u64,

    /// Number of padding bytes following the run in the chunk.
    padding: u64,

    /// End of the preceding run in this chunk, or zero for the first.
    previous_end: u64,

    /// Start of the following run in this chunk, or `u64::MAX` if there are no more rows.
    next: u64,
}

impl ZarrSpan {
    /// Returns the range of this span in the result of a read starting at `start`.
    fn destination(self, start: u64) -> Range<usize> {
        let offset = (self.start - start) as usize;
        offset..offset + self.length as usize
    }
}

/// Combines rows only when the read fits the destination and carries at least as much data as padding. Otherwise,
/// a narrow edge of a large chunk could make the reader transfer mostly padding, even with a small destination.
fn read_fits(physical_bytes: u64, logical_bytes: usize, capacity: usize) -> bool {
    let padding = physical_bytes - logical_bytes as u64;
    physical_bytes <= capacity as u64 && padding <= logical_bytes as u64
}

/// Writes the metadata documents and the chunks of the arrays that `specifications` describe into the existing group
/// `directory`, producing the arrays one at a time and in order. Directories are created here, and every file is handed
/// to `write` together with its contents, which either writes it immediately or passes it to a writer thread.
fn write_arrays<'o>(
    directory: &CheckpointPath,
    specifications: &[ArraySpecification],
    layouts: &[ZarrArrayLayout],
    produce: &mut dyn FnMut(usize) -> Result<Cow<'o, Array>, CheckpointError>,
    write: &mut dyn FnMut(CheckpointPath, Cow<'_, [u8]>) -> Result<(), CheckpointError>,
) -> Result<(), CheckpointError> {
    for (index, (specification, layout)) in specifications.iter().zip(layouts).enumerate() {
        let node = directory.join(&layout.node_name);
        node.create_directory()?;
        write(node.join(ZARR_METADATA_FILE_NAME), Cow::Owned(layout.document(specification.name())))?;

        let array = produce(index)?;
        if array.r#type().as_ref() != specification.r#type() {
            return Err(CheckpointError::InvalidArray {
                name: specification.name().to_string(),
                message: format!(
                    "the produced array has type `{}` but its specification has type `{}`",
                    array.r#type(),
                    specification.r#type(),
                ),
            });
        }

        let bytes = little_endian_bytes(&array)?;
        if bytes.is_empty() {
            continue;
        }

        // A nonempty array contains a whole chunk, so its chunk size fits in a host buffer.
        let chunk_byte_count = layout.grid.chunk_byte_count as usize;
        if bytes.len() == chunk_byte_count {
            // Pass ownership through to the writer when a layout conversion already produced the entire chunk.
            write(layout.chunk_path(&node, 0)?, bytes)?;
            continue;
        }

        // Complete chunks can borrow the array until handed to a worker. The last chunk needs zero padding when the
        // leading extent is not a multiple of the chunk size.
        for (chunk, contents) in bytes.chunks(chunk_byte_count).enumerate() {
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

/// Returns `document` as pretty JSON.
fn document_bytes(document: &Value) -> Vec<u8> {
    serde_json::to_vec_pretty(document).unwrap()
}

/// Returns the Zarr node name of the array named `name`, which is `name` itself when it is a valid node name and its
/// percent encoding otherwise, as the [module documentation](self#names) describes.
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
            encoded.push_str(&format!("%{:02X}", character as u32));
        } else {
            encoded.push(character);
        }
    }
    Ok(encoded)
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};

    use pretty_assertions::assert_eq;
    use ryft_core::{ArrayType, Complex, bf16, f4e2m1fn, f8e4m3fn, f16};

    #[cfg(feature = "object-store")]
    use crate::filesystems::objects::tests::test_object_store_root;
    use crate::tests::RecordingFileSystem;
    use crate::{
        ArrayLeafHandler, CheckpointableLoader, CheckpointableSaver, ParameterizedHandler, ParameterizedMetadata,
        ParameterizedOptions,
    };

    use super::*;

    /// Writes `arrays` with `format` into `directory`.
    fn write(format: ZarrFormat, directory: &CheckpointPath, arrays: &[(&str, Array)]) -> Result<(), CheckpointError> {
        let specifications = arrays
            .iter()
            .map(|(name, array)| ArraySpecification::new(*name, array.r#type().into_owned()))
            .collect::<Vec<_>>();
        format.write(directory, &specifications, &mut |index| Ok(Cow::Borrowed(&arrays[index].1)))
    }

    /// Returns the parsed JSON document at `path`.
    fn document(path: &Path) -> Value {
        serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
    }

    /// Writes a grid with a dot separator and nonzero padding on both inner dimensions.
    fn write_multidimensional_grid(directory: &CheckpointPath) -> Array {
        let node = directory.join("stack");
        let values = (1u16..=30).collect::<Vec<_>>();
        let array = Array::from_elements(ArrayType::new_static(DataType::U16, [2, 3, 5]), &values).unwrap();
        write(ZarrFormat::new(), directory, &[("stack", array.clone())]).unwrap();

        let path = node.join("zarr.json");
        let mut metadata = document(path.path());
        metadata["chunk_grid"]["configuration"]["chunk_shape"] = json!([2, 2, 3]);
        metadata["chunk_key_encoding"]["configuration"]["separator"] = json!(".");
        path.write(&document_bytes(&metadata)).unwrap();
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
        assert_eq!(ZarrFormat::new().with_chunk_byte_size(Some(8)).chunk_byte_size(), Some(8));
        assert_eq!(ZarrFormat::new().write_concurrency(), DEFAULT_WRITE_CONCURRENCY);
        assert_eq!(ZarrFormat::new().with_write_concurrency(4).write_concurrency(), 4);
        assert_eq!(ZarrFormat::new().with_write_concurrency(0).write_concurrency(), 1);
        assert_eq!(ZarrFormat::new().name(), "zarr");
    }

    #[test]
    fn test_zarr_format_shard_writer() {
        let temporary = tempfile::tempdir().unwrap();
        let directory = CheckpointPath::local(temporary.path());
        let arrays = [ArrayDescriptor::new("rows", DataType::U8, [3, 2], 0..6)];

        // Shared writers can fill one file even when the shards suggest a split after two rows.
        let shared = directory.join("shared");
        let mut writer =
            ZarrFormat::new().shard_writer(&shared, &arrays, &|_| Some(vec![2, 2]), true).unwrap().unwrap();
        assert_eq!(writer.write_at(0, 0, &[1, 2, 3, 4, 5, 6]), Ok(()));
        assert_eq!(writer.finish(), Ok(()));
        assert_eq!(shared.join("rows/c/0/0").size(), Ok(6));

        // A write crosses a chunk boundary. The peer fills the remaining columns in reverse order, reopening the first
        // chunk without truncating it. Only the writer of the final element supplies padding.
        let format = ZarrFormat::new().with_chunk_byte_size(Some(4));
        let mut first = format.shard_writer(&directory, &arrays, &|_| None, true).unwrap().unwrap();
        let mut second = format.shard_writer(&directory, &arrays, &|_| None, false).unwrap().unwrap();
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

        // Crossing a chunk boundary publishes the first object. A repeated byte cannot complete the second.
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

    #[test]
    fn test_zarr_format_write() {
        let temporary = tempfile::tempdir().unwrap();
        let directory = CheckpointPath::from(temporary.path());
        let matrix = Array::matrix(2, 3, vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let scalar = Array::scalar(7i64).unwrap();
        assert_eq!(write(ZarrFormat::new(), &directory, &[("$.weights", matrix), ("$.step", scalar)]), Ok(()));

        assert_eq!(
            document(&temporary.path().join("zarr.json")),
            json!({
                "zarr_format": 3,
                "node_type": "group",
                "attributes": {"ryft": {"arrays": ["$.weights", "$.step"]}},
            }),
        );
        assert_eq!(
            document(&temporary.path().join("$.weights").join("zarr.json")),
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
            document(&temporary.path().join("$.step").join("zarr.json")),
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

        // One chunk holds a whole array, and a rank-0 array is stored under the key `c`.
        assert_eq!(
            std::fs::read(temporary.path().join("$.weights").join("c").join("0").join("0")).unwrap(),
            [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0].iter().flat_map(|value| value.to_le_bytes()).collect::<Vec<_>>(),
        );
        assert_eq!(std::fs::read(temporary.path().join("$.step").join("c")).unwrap(), 7i64.to_le_bytes().to_vec());
    }

    #[test]
    fn test_zarr_format_write_chunks() {
        // A row occupies six bytes. A 13-byte target fits two rows, so the final chunk needs one row of padding.
        let temporary = tempfile::tempdir().unwrap();
        let directory = CheckpointPath::from(temporary.path());
        let rows = Array::matrix(3, 3, vec![1u16, 2, 3, 4, 5, 6, 7, 8, 9]).unwrap();
        assert_eq!(
            write(ZarrFormat::new().with_chunk_byte_size(Some(13)), &directory, &[("rows", rows.clone())]),
            Ok(()),
        );

        let node = temporary.path().join("rows");
        assert_eq!(
            document(&node.join("zarr.json")).pointer("/chunk_grid/configuration/chunk_shape"),
            Some(&json!([2, 3])),
        );

        let bytes = |values: &[u16]| values.iter().flat_map(|value| value.to_le_bytes()).collect::<Vec<_>>();
        assert_eq!(std::fs::read(node.join("c").join("0").join("0")).unwrap(), bytes(&[1, 2, 3, 4, 5, 6]));
        assert_eq!(std::fs::read(node.join("c").join("1").join("0")).unwrap(), bytes(&[7, 8, 9, 0, 0, 0]));
        assert!(!node.join("c").join("2").exists());

        // Reading ignores the padding.
        let checkpoint = ZarrCheckpoint::open(&directory).unwrap();
        assert_eq!(checkpoint.read("rows"), Ok(rows.clone()));

        // Even a one-byte target must hold one whole row.
        let temporary = tempfile::tempdir().unwrap();
        let directory = CheckpointPath::from(temporary.path());
        assert_eq!(
            write(ZarrFormat::new().with_chunk_byte_size(Some(1)), &directory, &[("rows", rows.clone())]),
            Ok(()),
        );
        assert!(temporary.path().join("rows").join("c").join("2").join("0").is_file());
        assert_eq!(ZarrCheckpoint::open(&directory).unwrap().read("rows"), Ok(rows));
    }

    #[test]
    fn test_zarr_format_write_concurrently() {
        let mut arrays = (0..12)
            .map(|index| (format!("a{index}"), Array::vector(vec![index as f32; 3]).unwrap()))
            .collect::<Vec<_>>();
        arrays.push(("large".to_string(), Array::vector(vec![7u8; CONCURRENT_WRITE_BYTE_LIMIT + 1]).unwrap()));
        let arrays = arrays.iter().map(|(name, array)| (name.as_str(), array.clone())).collect::<Vec<_>>();

        // Writer threads write every file except the group document, which is written first, and files that exceed the
        // limit, which the calling thread writes so that they never wait in memory.
        let temporary = tempfile::tempdir().unwrap();
        let filesystem = Arc::new(RecordingFileSystem::default());
        let directory = CheckpointPath::new(filesystem.clone(), temporary.path().join("concurrent"));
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

        // With a concurrency of one, the calling thread writes every file, and the files are the same.
        let filesystem = Arc::new(RecordingFileSystem::default());
        let directory = CheckpointPath::new(filesystem.clone(), temporary.path().join("sequential"));
        assert_eq!(write(ZarrFormat::new().with_write_concurrency(1), &directory, &arrays), Ok(()));
        let sequential_writes = filesystem.take_writes();
        assert!(sequential_writes.iter().all(|(_, thread)| *thread == thread::current().id()));
        for (path, _) in &sequential_writes {
            let path = path.strip_prefix(temporary.path().join("sequential")).unwrap();
            assert_eq!(std::fs::read(root.join(path)).unwrap(), std::fs::read(directory.path().join(path)).unwrap());
        }

        // A worker failure must reach the caller even when all other writes succeed.
        let filesystem = Arc::new(RecordingFileSystem::default().with_failing_write("a3/c/0"));
        let directory = CheckpointPath::new(filesystem, temporary.path().join("failing"));
        assert_eq!(
            write(ZarrFormat::new().with_write_concurrency(4), &directory, &arrays),
            Err(CheckpointError::Io {
                path: temporary.path().join("failing").join("a3/c/0").display().to_string(),
                message: "full".to_string(),
            }),
        );
    }

    #[test]
    fn test_zarr_format_write_empty() {
        // Arrays without elements write no chunks and have a positive chunk shape.
        let temporary = tempfile::tempdir().unwrap();
        let directory = CheckpointPath::from(temporary.path());
        let empty = Array::from_elements::<f32>(ArrayType::new_static(DataType::F32, [0, 4]), &[]).unwrap();
        assert_eq!(
            write(ZarrFormat::new().with_chunk_byte_size(Some(8)), &directory, &[("empty", empty.clone())]),
            Ok(()),
        );

        let node = temporary.path().join("empty");
        assert_eq!(
            document(&node.join("zarr.json")).pointer("/chunk_grid/configuration/chunk_shape"),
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
        let directory = CheckpointPath::from(temporary.path());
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
    }

    #[test]
    fn test_zarr_format_write_parameter_types() {
        // Every data type family round trips, including a narrow floating-point type stored as raw bits, arrays without
        // elements, and rank-0 arrays.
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
        let abstract_state = state.iter().map(|array| array.r#type().into_owned()).collect::<Vec<_>>();

        let temporary = tempfile::tempdir().unwrap();
        let directory = CheckpointPath::from(temporary.path());
        let options = ParameterizedOptions::new();
        let format = ZarrFormat::new().with_chunk_byte_size(Some(4));
        let handler = ParameterizedHandler::new(&ArrayLeafHandler, &format, &options);

        assert_eq!(handler.save(&directory, &state, &MultiprocessingOptions::default()), Ok(()));
        assert_eq!(handler.load(&directory, abstract_state), Ok(state));

        let metadata = ParameterizedMetadata::read(&directory).unwrap();
        assert_eq!(metadata.format(), "zarr");
        assert_eq!(metadata.leaves().last().unwrap().data_type(), "c128");

        // The Ryft tag preserves the element type when the Zarr node stores the elements as bytes.
        let narrow = document(&temporary.path().join("$[14]").join("zarr.json"));
        assert_eq!(narrow.pointer("/attributes/ryft/data_type"), Some(&json!("F8_E4M3")));
        assert_eq!(narrow["data_type"], json!("r8"));
        assert_eq!(narrow["fill_value"], json!([0]));
        assert_eq!(document(&temporary.path().join("$[10]").join("zarr.json"))["data_type"], json!("bfloat16"));
        assert_eq!(document(&temporary.path().join("$[13]").join("zarr.json"))["fill_value"], json!([0.0, 0.0]));
        assert_eq!(document(&temporary.path().join("$[0]").join("zarr.json"))["fill_value"], json!(false));
    }

    #[cfg(feature = "object-store")]
    #[test]
    fn test_zarr_format_write_object_store() {
        let directory = test_object_store_root().join("state");
        let options = ParameterizedOptions::new();
        let format = ZarrFormat::new().with_chunk_byte_size(Some(8));
        let handler = ParameterizedHandler::new(&ArrayLeafHandler, &format, &options);

        let state =
            (Array::matrix(3, 2, vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap(), vec![Array::scalar(1i32).unwrap()]);
        assert_eq!(handler.save(&directory, &state, &MultiprocessingOptions::default()), Ok(()));

        let abstract_state = (ArrayType::new_static(DataType::F32, [3, 2]), vec![ArrayType::scalar(DataType::I32)]);
        assert_eq!(handler.load(&directory, abstract_state), Ok(state));

        // Older writers on case-sensitive storage left case variants of the group metadata name unescaped.
        let directory = test_object_store_root().join("legacy");
        let array = Array::scalar(3u8).unwrap();
        write(ZarrFormat::new(), &directory, &[("ZARR.JSON", array.clone())]).unwrap();
        directory.join("ZARR%2EJSON").rename(&directory.join("ZARR.JSON")).unwrap();
        assert_eq!(ZarrCheckpoint::open(&directory).unwrap().read("ZARR.JSON"), Ok(array));
    }

    #[test]
    fn test_zarr_format_write_from_checkpoint() {
        let temporary = tempfile::tempdir().unwrap();
        let filesystem = Arc::new(RecordingFileSystem::default());
        let source = CheckpointPath::new(filesystem.clone(), temporary.path().join("source"));
        let step = Array::scalar(7u16).unwrap();
        let rows = Array::matrix(3, 2, vec![1u8, 2, 3, 4, 5, 6]).unwrap();
        write(ZarrFormat::new(), &source, &[("step", step.clone()), ("rows", rows.clone())]).unwrap();
        let checkpoint = ZarrCheckpoint::open(&source).unwrap();
        let directory = CheckpointPath::from(temporary.path().join("group"));
        let format = ZarrFormat::new().with_chunk_byte_size(Some(4));

        // Process zero writes the scalar and the padded final chunk before the primary creates any metadata.
        let first = MultiprocessingOptions::new(0, 2).unwrap().with_primary_process(Some(1)).unwrap();
        assert_eq!(format.write_from_checkpoint(&directory, &checkpoint, 2, &first), Ok(()));
        assert!(!directory.join(ZARR_METADATA_FILE_NAME).exists().unwrap());
        assert_eq!(directory.join("rows/c/1/0").read(), Ok(vec![5, 6, 0, 0]));
        let chunk = source.path().join("rows/c/0/0");
        assert_eq!(filesystem.take_reads(), vec![(source.path().join("step/c"), 0..2), (chunk.clone(), 4..6)]);

        // The primary reads only the first chunk in two bounded pieces.
        let primary = MultiprocessingOptions::new(1, 2).unwrap().with_primary_process(Some(1)).unwrap();
        assert_eq!(format.write_from_checkpoint(&directory, &checkpoint, 2, &primary), Ok(()));
        assert_eq!(filesystem.take_reads(), vec![(chunk.clone(), 0..2), (chunk, 2..4)]);
        let restored = ZarrCheckpoint::open(&directory).unwrap();
        assert_eq!(restored.read("step"), Ok(step));
        assert_eq!(restored.read("rows"), Ok(rows));
    }

    #[test]
    fn test_zarr_checkpoint_open() {
        let temporary = tempfile::tempdir().unwrap();
        let directory = CheckpointPath::from(temporary.path());
        let first = Array::vector(vec![1u8, 2, 3]).unwrap();
        let second = Array::scalar(4.0f64).unwrap();
        write(ZarrFormat::new(), &directory, &[("b", first), ("a/x", second)]).unwrap();

        // Arrays are listed in the written order with consecutive virtual byte ranges.
        let checkpoint = ZarrCheckpoint::open(&directory).unwrap();
        assert_eq!(checkpoint.directory(), &directory);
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
        let directory = CheckpointPath::from(temporary.path());
        let arrays = [(r"a\b", Array::scalar(1u8).unwrap()), ("rate", Array::scalar(2u8).unwrap())];
        write(ZarrFormat::new(), &directory, &arrays).unwrap();

        // Older Unix writers stored the backslash literally.
        #[cfg(unix)]
        directory.join("a%5Cb").rename(&directory.join(r"a\b")).unwrap();

        // A repeated logical name would make the second array unreachable through the name index.
        let group = directory.join("zarr.json");
        let mut metadata = document(group.path());
        metadata["attributes"]["ryft"]["arrays"] = json!([r"a\b", r"a\b"]);
        group.write(&document_bytes(&metadata)).unwrap();
        assert_eq!(
            ZarrCheckpoint::open(&directory).map(|_| ()),
            Err(CheckpointError::InvalidFile {
                path: group.to_string(),
                message: r"array name `a\b` appears more than once".to_string(),
            }),
        );

        // Without a group index, one node still names its array and the other has a literal percent sign in its name.
        metadata["attributes"] = json!({});
        group.write(&document_bytes(&metadata)).unwrap();
        let node = directory.join("rate");
        let path = node.join("zarr.json");
        let mut metadata = document(path.path());
        metadata["attributes"] = json!({});
        path.write(&document_bytes(&metadata)).unwrap();
        node.rename(&directory.join("rate%")).unwrap();

        let checkpoint = ZarrCheckpoint::open(&directory).unwrap();
        assert_eq!(checkpoint.read(r"a\b"), Ok(Array::scalar(1u8).unwrap()));
        assert_eq!(checkpoint.read("rate%"), Ok(Array::scalar(2u8).unwrap()));
    }

    #[test]
    fn test_zarr_checkpoint_open_invalid() {
        let temporary = tempfile::tempdir().unwrap();
        let directory = CheckpointPath::from(temporary.path());
        write(ZarrFormat::new(), &directory, &[("a", Array::vector(vec![1u8, 2]).unwrap())]).unwrap();
        let metadata = temporary.path().join("a").join("zarr.json");
        let original = document(&metadata);

        // A malformed document and a codec that this reader did not write are rejected with the document path.
        std::fs::write(&metadata, "{").unwrap();
        assert!(matches!(
            ZarrCheckpoint::open(&directory),
            Err(CheckpointError::InvalidFile { path, .. }) if path == metadata.display().to_string(),
        ));

        let mut compressed = original.clone();
        compressed["codecs"] = json!([{"name": "bytes", "configuration": {"endian": "little"}}, {"name": "zstd"}]);
        std::fs::write(&metadata, serde_json::to_vec(&compressed).unwrap()).unwrap();
        assert_eq!(
            ZarrCheckpoint::open(&directory).map(|_| ()),
            Err(CheckpointError::InvalidFile {
                path: metadata.display().to_string(),
                message: "unsupported codec `zstd`".to_string(),
            }),
        );

        let mut malformed = original.clone();
        malformed["storage_transformers"] = json!({});
        std::fs::write(&metadata, document_bytes(&malformed)).unwrap();
        assert_eq!(
            ZarrCheckpoint::open(&directory).map(|_| ()),
            Err(CheckpointError::InvalidFile {
                path: metadata.display().to_string(),
                message: "storage transformers are not supported".to_string(),
            }),
        );

        // A missing chunk fails the read that needs it.
        std::fs::write(&metadata, serde_json::to_vec(&original).unwrap()).unwrap();
        let chunk = temporary.path().join("a").join("c").join("0");
        std::fs::remove_file(&chunk).unwrap();
        let checkpoint = ZarrCheckpoint::open(&directory).unwrap();
        assert!(matches!(
            checkpoint.read("a"),
            Err(CheckpointError::Io { path, .. }) if path == chunk.display().to_string(),
        ));
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn test_zarr_checkpoint_open_overflow() {
        let temporary = tempfile::tempdir().unwrap();
        let directory = CheckpointPath::from(temporary.path());
        write(ZarrFormat::new(), &directory, &[("a", Array::vector(vec![1f32]).unwrap())]).unwrap();
        let path = directory.join("a/zarr.json");
        let mut metadata = document(path.path());

        // An array can fit even though its padded chunk does not. Reject the overflow before any chunk reads.
        metadata["chunk_grid"]["configuration"]["chunk_shape"] = json!([1u64 << 62]);
        path.write(&document_bytes(&metadata)).unwrap();
        assert_eq!(
            ZarrCheckpoint::open(&directory).map(|_| ()),
            Err(CheckpointError::InvalidFile {
                path: path.to_string(),
                message: "chunk byte count overflows".to_string()
            }),
        );
    }

    #[test]
    fn test_zarr_checkpoint_read_bytes() {
        let temporary = tempfile::tempdir().unwrap();
        let filesystem = Arc::new(RecordingFileSystem::default());
        let directory = CheckpointPath::new(filesystem.clone(), temporary.path());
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
        assert!(filesystem.take_reads().is_empty());
    }

    #[test]
    fn test_zarr_checkpoint_read_bytes_multidimensional() {
        let temporary = tempfile::tempdir().unwrap();
        let filesystem = Arc::new(RecordingFileSystem::default());
        let directory = CheckpointPath::new(filesystem.clone(), temporary.path());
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

        // Include starts and ends inside elements, rows and planes. Even a padded read stays within the budget.
        for (start, end) in [(3, 9), (7, 25), (16, 47), (27, 32), (29, 59), (57, 60)] {
            assert_eq!(checkpoint.read_bytes("stack", start..end), Ok(bytes[start as usize..end as usize].to_vec()));
            assert!(filesystem.take_reads().iter().all(|(_, range)| range.end - range.start <= end - start));
        }
    }

    #[test]
    fn test_zarr_checkpoint_read_ranges_into() {
        let temporary = tempfile::tempdir().unwrap();
        let filesystem = Arc::new(RecordingFileSystem::default());
        let directory = CheckpointPath::new(filesystem.clone(), temporary.path());
        let node = directory.join("stack");
        let array = write_multidimensional_grid(&directory);
        let bytes = little_endian_bytes(&array).unwrap();
        let checkpoint = ZarrCheckpoint::open(&directory).unwrap();
        let read = |ranges: &[Range<u64>]| {
            let expected =
                ranges.iter().flat_map(|r| &bytes[r.start as usize..r.end as usize]).copied().collect::<Vec<_>>();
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

        // Partial rows can meet in storage. Never bridge a gap containing unrequested elements.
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
        assert_eq!(
            checkpoint.read_ranges_into("stack", &mut [0..6, 10..16].into_iter(), &mut [0; 11]),
            Err(invalid_read_length())
        );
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
