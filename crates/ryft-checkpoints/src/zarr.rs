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
//! By default each nonempty array is one chunk. [`ZarrFormat::with_chunk_byte_size`] splits only the leading dimension.
//! Each chunk contains as many whole leading entries as fit in the requested byte budget, with a minimum of one even
//! when a single entry exceeds the budget. The regular grid requires a fixed chunk shape, so the writer pads the last
//! chunk with the fill value and the reader ignores the padding.
//!
//! Chunk keys are `c/<i>/<j>/...` and `c` alone for rank-0 arrays. Empty arrays have positive chunk extents and no
//! chunks. For other arrays the writer stores every chunk. [`ZarrCheckpoint`] treats a missing chunk as a damaged
//! checkpoint even though the specification permits substituting the fill value. Chunks must span all dimensions except
//! possibly the leading one.
//!
//! # Concurrent Writes
//!
//! Each file requires a separate write (e.g., a file synchronization on local disk or a request to an object store).
//! For many small arrays these operations can dominate save time. [`ZarrFormat::write_concurrency`] controls the number
//! of threads that can write files in parallel, including the caller. This helps most when storage can batch writes
//! (e.g., in the ext4 journal).
//!
//! In [`ArrayFormat::write`], the calling thread produces arrays one at a time in order. It hands small files directly
//! to waiting workers and writes files larger than [`CONCURRENT_WRITE_BYTE_LIMIT`] itself. This bounds the data held
//! by workers and keeps large arrays out of the handoff between threads.
//!
//! Distributed writers can fill disjoint ranges of the same chunk on shared file systems. On object stores,
//! [`ArrayFormat::shard_writer`] requires one process per chunk. When every chunk of an array lies within one
//! shard, its owner streams it directly. Otherwise the processes stage that array and write its chunks in
//! round-robin order. In both cases, the primary writes the metadata and a chunk can exceed the transfer limit.
//!
//! # Names
//!
//! Each array occupies a child node. Most parameter paths (e.g., `$.layers[0].weight`) are already valid Zarr node
//! names. The writer escapes `%` and path separators, the first `_` of a reserved `__` prefix, and periods in the
//! reserved name `zarr.json` or in names consisting only of periods. It replaces each escaped byte with `%` and two
//! uppercase hexadecimal digits. Empty names and names that collide after lowercasing are rejected.
//!
//! The reader gets the original names from the group attributes. Without the group name table it uses each array's
//! `ryft.name` attribute or the literal node name.
//!
//! # Byte Ranges
//!
//! The [`ArrayDescriptor`]s of a [`ZarrCheckpoint`] carry virtual byte ranges, because the arrays do not share one
//! file. The range of every array starts where the range of the previous array ends, in the listed order, so the ranges
//! describe the sizes of the arrays and a consistent layout of the whole checkpointable.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::io::{Read, SeekFrom};
use std::num::NonZeroU64;
use std::ops::Range;
use std::sync::mpsc::sync_channel;
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::{self, Builder};

use ryft_core::{Array, ArrayAddressing, DataType, Typed};
use serde_json::{Value, json};

use crate::arrays::{array_byte_count, data_type_from_tag, data_type_tag, little_endian_bytes};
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
    /// Creates a new [`ZarrFormat`] that stores every array as one chunk and writes files on up to
    /// [`DEFAULT_WRITE_CONCURRENCY`] threads.
    #[inline]
    pub fn new() -> Self {
        Self { chunk_byte_size: None, write_concurrency: DEFAULT_WRITE_CONCURRENCY }
    }

    /// Returns this format with a target of `chunk_byte_size` bytes per chunk. Each chunk holds at least one whole
    /// leading entry, even when that exceeds the target. With [`None`], each nonempty array occupies a single chunk.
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

    /// Returns the target number of bytes per chunk, or [`None`] for a single chunk per nonempty array.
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
    fn chunk_shape(&self, shape: &[usize], byte_count: u64) -> Vec<usize> {
        let mut chunk_shape = shape.iter().map(|extent| (*extent).max(1)).collect::<Vec<_>>();
        if let (Some(target), Some(leading)) = (self.chunk_byte_size, chunk_shape.first_mut())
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
        primary: bool,
    ) -> Result<Vec<ZarrArrayLayout>, CheckpointError> {
        let mut layouts = Vec::with_capacity(specifications.len());
        let mut node_names = HashSet::with_capacity(specifications.len());
        let mut offset = 0u64;
        for specification in specifications {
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
            let chunk_shape = self.chunk_shape(&shape, byte_count);
            let chunk_byte_count = array_byte_count(r#type.data_type(), &chunk_shape)
                .ok_or_else(|| invalid("chunk byte count overflows".to_string()))?;
            layouts.push(ZarrArrayLayout { data_type, node_name, shape, chunk_shape, byte_count, chunk_byte_count });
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
        primary: bool,
        shared: bool,
    ) -> Result<ZarrShardWriter, CheckpointError> {
        let specifications = arrays.iter().map(ArraySpecification::from).collect::<Vec<_>>();
        let layouts = self.prepare_group(directory, &specifications, primary)?;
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
        primary: bool,
    ) -> Result<Option<Box<dyn ShardWriter>>, CheckpointError> {
        let shared = directory.filesystem().supports_shared_writes();
        Ok(Some(Box::new(self.prepare_writer(directory, arrays, primary, shared)?)))
    }

    fn write<'o>(
        &self,
        directory: &CheckpointPath,
        specifications: &[ArraySpecification],
        produce: &mut dyn FnMut(usize) -> Result<Cow<'o, Array>, CheckpointError>,
    ) -> Result<(), CheckpointError> {
        let layouts = self.prepare_group(directory, specifications, true)?;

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
        let mut writer = self.prepare_writer(directory, checkpoint.arrays(), multiprocessing.is_primary(), false)?;

        // Keep distributing chunks across array boundaries so even arrays stored as one chunk share the work.
        // Without a designated primary each process writes a complete checkpoint to its own directory.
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
            let node = directory.join(&node_name);

            // Earlier Unix writers left backslashes literal. Never treat one as a directory separator.
            #[cfg(unix)]
            let node = if node_name.contains("%5C") && name.is_some() && !node.exists()? {
                directory.join(node_name.replace("%5C", "\\"))
            } else {
                node
            };
            if name.is_none() && !node.is_directory()? {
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
        self.storages[index].read(byte_range)
    }
}

/// A process writes successive ranges of a tile into the corresponding chunk files. Keep only one file open,
/// even if the tile spans many chunks. Another process can be writing other columns of the same chunk.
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
    fn chunk_byte_count(&self, index: usize) -> Option<NonZeroU64> {
        if self.shared { None } else { NonZeroU64::new(self.layouts.get(index)?.chunk_byte_count) }
    }

    fn write_at(&mut self, index: usize, mut offset: u64, mut bytes: &[u8]) -> Result<(), CheckpointError> {
        validate_shard_write(index, offset, bytes, self.layouts.get(index).map(|layout| layout.byte_count))?;
        let layout = &self.layouts[index];
        let size = layout.chunk_byte_count;
        while !bytes.is_empty() {
            let chunk = offset / size;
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

            let start = offset % size;
            let count = (size - start).min(bytes.len() as u64);
            let (part, remaining) = bytes.split_at(count as usize);
            bytes = remaining;
            offset += count;

            // Exactly one process owns the final byte. It also supplies the fill value of the partial chunk.
            let padding = if offset == layout.byte_count { size - start - count } else { 0 };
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
            if padding != 0 {
                std::io::copy(&mut std::io::repeat(0).take(padding), writer).map_err(io_error)?;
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

    /// Shape of every chunk of the array.
    chunk_shape: Vec<usize>,

    /// Logical size of the array, excluding padding.
    byte_count: u64,

    /// Size of a chunk including any padding in the last chunk.
    chunk_byte_count: u64,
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
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": self.chunk_shape}},
            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
            "fill_value": self.data_type.fill_value(),
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "attributes": attributes,
        }))
    }

    /// Returns the path of a chunk and creates its parent directory, which another process may also be creating.
    fn chunk_path(&self, node: &CheckpointPath, chunk: u64) -> Result<CheckpointPath, CheckpointError> {
        let path = if self.shape.is_empty() {
            node.join("c")
        } else {
            node.join(format!("c/{chunk}{}", "/0".repeat(self.shape.len() - 1)))
        };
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
    /// Returns the Zarr data type that stores `data_type`, or an error message if there is none.
    fn from_data_type(data_type: DataType) -> Result<Self, String> {
        let element_byte_count = ArrayAddressing::element_byte_width_for_data_type(data_type);
        let name = match data_type {
            DataType::Boolean => "bool",
            DataType::I8 => "int8",
            DataType::I16 => "int16",
            DataType::I32 => "int32",
            DataType::I64 => "int64",
            DataType::U8 => "uint8",
            DataType::U16 => "uint16",
            DataType::U32 => "uint32",
            DataType::U64 => "uint64",
            DataType::F16 => "float16",
            DataType::BF16 => "bfloat16",
            DataType::F32 => "float32",
            DataType::F64 => "float64",
            DataType::C64 => "complex64",
            DataType::C128 => "complex128",
            _ => {
                let tag = data_type_tag(data_type)
                    .filter(|_| element_byte_count > 0)
                    .ok_or_else(|| format!("data type `{data_type}` has neither a Zarr name nor a data type tag"))?;
                return Ok(Self {
                    data_type,
                    name: format!("r{}", element_byte_count * 8),
                    tag: Some(tag),
                    element_byte_count,
                });
            }
        };
        Ok(Self { data_type, name: name.to_string(), tag: None, element_byte_count })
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
        let data_type = match name {
            "bool" => DataType::Boolean,
            "int8" => DataType::I8,
            "int16" => DataType::I16,
            "int32" => DataType::I32,
            "int64" => DataType::I64,
            "uint8" => DataType::U8,
            "uint16" => DataType::U16,
            "uint32" => DataType::U32,
            "uint64" => DataType::U64,
            "float16" => DataType::F16,
            "bfloat16" => DataType::BF16,
            "float32" => DataType::F32,
            "float64" => DataType::F64,
            "complex64" => DataType::C64,
            "complex128" => DataType::C128,
            _ => return Err(format!("unsupported data type `{name}`")),
        };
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

    /// Number of dimensions represented in each chunk key.
    rank: usize,

    /// Number of bytes in a full chunk, including any padding in the last chunk.
    chunk_byte_count: u64,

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

        // The regular chunk grid must span every dimension except possibly the leading one.
        if document.pointer("/chunk_grid/name") != Some(&json!("regular")) {
            return Err(invalid("only the `regular` chunk grid is supported".to_string()));
        }
        let chunk_shape: Vec<usize> =
            extents(document.pointer("/chunk_grid/configuration/chunk_shape"), "chunk_shape")?;
        if chunk_shape.len() != shape.len() || chunk_shape.contains(&0) {
            return Err(invalid("the chunk shape must have one positive extent per dimension".to_string()));
        }
        if !shape.contains(&0) && chunk_shape.iter().zip(&shape).skip(1).any(|(chunk, extent)| chunk != extent) {
            return Err(invalid("only chunks that span every dimension but the leading one are supported".to_string()));
        }

        let byte_count = array_byte_count(data_type.data_type, &shape)
            .ok_or_else(|| invalid("array byte count overflows".to_string()))?;
        let end = offset.checked_add(byte_count).ok_or_else(|| invalid("array offset overflows".to_string()))?;
        let chunk_byte_count = array_byte_count(data_type.data_type, &chunk_shape)
            .ok_or_else(|| invalid("chunk byte count overflows".to_string()))?;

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

        if document
            .get("storage_transformers")
            .and_then(Value::as_array)
            .is_some_and(|transformers| !transformers.is_empty())
        {
            return Err(invalid("storage transformers are not supported".to_string()));
        }

        let rank = shape.len();
        let descriptor = ArrayDescriptor::new(name, data_type.data_type, shape, offset..end);
        Ok((descriptor, Self { node, rank, chunk_byte_count, separator }))
    }

    /// Reads `byte_range` of the array contents from the chunks that intersect it.
    fn read(&self, byte_range: Range<u64>) -> Result<Vec<u8>, CheckpointError> {
        if byte_range.start == byte_range.end {
            return Ok(Vec::new());
        }
        if self.rank == 0 {
            return self.node.join("c").read_range(byte_range);
        }

        let chunk_path = |chunk: u64| {
            let mut key = format!("c{}{chunk}", self.separator);
            for _ in 1..self.rank {
                key.push(self.separator);
                key.push('0');
            }
            self.node.join(key)
        };

        let first = byte_range.start / self.chunk_byte_count;
        let last = (byte_range.end - 1) / self.chunk_byte_count;
        let mut start = byte_range.start % self.chunk_byte_count;
        if first == last {
            return chunk_path(first).read_range(start..byte_range.end - first * self.chunk_byte_count);
        }

        // Fill the result directly, clipping each chunk to the remaining output. The padded last chunk can extend past
        // the largest representable file offset, so all offsets within a chunk are relative to its start.
        let byte_count = (byte_range.end - byte_range.start) as usize;
        let mut bytes = read_buffer(&self.node, byte_count)?;
        let mut remaining = bytes.as_mut_slice();
        for chunk in first..=last {
            let count = (self.chunk_byte_count - start).min(remaining.len() as u64) as usize;
            let (buffer, rest) = remaining.split_at_mut(count);
            let path = chunk_path(chunk);
            path.read_range_into(start, buffer)?;
            remaining = rest;
            start = 0;
        }
        Ok(bytes)
    }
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
        let chunk_byte_count = layout.chunk_byte_count as usize;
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
    let reserved = name == ZARR_METADATA_FILE_NAME;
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
        let format = ZarrFormat::new().with_chunk_byte_size(Some(4));
        let arrays = [ArrayDescriptor::new("rows", DataType::U8, [3, 2], 0..6)];

        // A write crosses a chunk boundary. The peer fills the remaining columns in reverse order, reopening
        // the first chunk without truncating it. Only the writer of the final element supplies padding.
        let mut first = format.shard_writer(&directory, &arrays, true).unwrap().unwrap();
        let mut second = format.shard_writer(&directory, &arrays, false).unwrap().unwrap();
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
        let mut writer = format.shard_writer(&directory, &arrays, true).unwrap().unwrap();
        assert_eq!(writer.chunk_byte_count(0), NonZeroU64::new(4));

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
    fn test_encode_node_name() {
        assert_eq!(encode_node_name("$.layers[0].weight"), Ok("$.layers[0].weight".to_string()));
        assert_eq!(encode_node_name("$[\"a/b%\"]"), Ok("$[\"a%2Fb%25\"]".to_string()));
        assert_eq!(encode_node_name(r"a\b"), Ok("a%5Cb".to_string()));
        assert_eq!(encode_node_name("__x"), Ok("%5F_x".to_string()));
        assert_eq!(encode_node_name(".."), Ok("%2E%2E".to_string()));
        assert_eq!(encode_node_name("zarr.json"), Ok("zarr%2Ejson".to_string()));
        assert_eq!(encode_node_name(""), Err("array names must not be empty".to_string()));
    }
}
