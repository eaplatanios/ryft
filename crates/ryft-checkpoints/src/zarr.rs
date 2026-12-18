//! Store parameters in a [Zarr version 3](https://zarr-specs.readthedocs.io/en/latest/v3/core/index.html) group and
//! read individual arrays or slices from it. Enable the `zarr` feature to use this format.
//!
//! [`ZarrFormat`] writes the group in the checkpointable directory. Each parameter has its own subdirectory with a
//! `zarr.json` file for the array metadata and one file per chunk. The group's `zarr.json` lists the original parameter
//! names in write order under `ryft.arrays`.
//!
//! [`ZarrCheckpoint::open`] reads the metadata and builds an index in that order. To restore just a few rows, call
//! [`ArrayCheckpoint::read_leading`] with the array name and the range of rows. The reader locates the bytes in the
//! [chunk grid](#chunks) and reads only the chunks that intersect the range. A missing chunk causes an error when a
//! read needs it, even if opening the group succeeded.
//!
//! # Chunks
//!
//! By default, each non-empty array occupies one chunk. To split large arrays into smaller files, set a byte target
//! with [`ZarrFormat::with_chunk_byte_size`]. The writer splits only the leading dimension and fits as many whole
//! entries as possible into each chunk. A chunk always holds at least one entry, even if it exceeds the target.
//!
//! For example, a `3 × 3` matrix of `U16` values uses six bytes per row. A target of 13 bytes fits two rows. The first
//! chunk, `c/0/0`, contains the first two rows. The second, `c/1/0`, contains the last row and six bytes of zero
//! padding. Both chunks have shape `[2, 3]` because Zarr's `regular` grid requires a fixed chunk shape. Reads skip
//! the padding.
//!
//! Distributed saves to object stores can split any combination of dimensions. Unless you set an explicit byte target,
//! a regular grid of shards gets one chunk per distinct non-empty shard. The shard at the origin determines the chunk
//! shape. Shards at the edges can be smaller in any dimension. For example, splitting a `3 × 5` matrix in half along
//! both dimensions gives four `2 × 3` chunks.
//!
//! The writer uses the `default` chunk key encoding with `/` as the separator. Keys are `c/<i>/<j>/...` for arrays with
//! dimensions and `c` for a rank-0 array. The reader also accepts `.` as the separator. Empty arrays have positive
//! chunk extents and no chunks. For every other array, the writer stores every chunk. Although Zarr permits
//! substituting the fill value for a missing chunk, [`ZarrCheckpoint`] treats it as a damaged checkpoint.
//!
//! # Concurrent Writes
//!
//! Writing each file requires a separate operation, such as a disk synchronization or a request to an object store.
//! For many small arrays this cost can dominate save time. [`ZarrFormat::write_concurrency`] limits how many threads
//! can write files in parallel, including the caller. Parallel writes help most when storage can batch them, as in the
//! `ext4` journal.
//!
//! During [`ArrayFormat::write`], the calling thread writes the group metadata and produces arrays one at a time in
//! order. When workers are available, the caller hands small files directly to them and writes files larger than
//! [`CONCURRENT_WRITE_BYTE_LIMIT`] itself. Workers can then overlap writes without queuing large arrays in memory.
//! With a finite [write budget](crate::MemoryLimits), the caller streams each chunk and its padding directly so no
//! worker needs a copy of the chunk. This leaves the stored layout unchanged.
//!
//! For distributed saves, [`ArrayFormat::shard_writer`] lets processes fill disjoint ranges of the same chunk on a
//! shared file system. An object store needs a single writer per chunk. If every chunk of an array lies within one
//! shard, the shard owner streams its chunks directly. Otherwise, the processes stage the array's tiles and write the
//! chunks in round-robin order. In both cases the primary writes the metadata. A chunk can exceed the transfer limit
//! because its writer can fill it in several transfers.
//!
//! # Data Types
//!
//! Each array's `zarr.json` records its data type and a fill value representing zero. The writer omits
//! `dimension_names` and uses only the `bytes` codec in little-endian order. The reader requires this uncompressed
//! representation. It accepts an omitted byte order for single-byte elements and rejects additional codecs such as
//! `zstd` and any storage transformers.
//!
//! The writer uses Zarr's core types `bool`, `int8` through `int64`, `uint8` through `uint64`, `float16`, `float32`,
//! `float64`, `complex64` and `complex128`. It maps `BF16` to the registered extension type `bfloat16`.
//!
//! A type without a Zarr name can still round trip if Ryft has a tag for it. For example, the writer stores `F8E4M3FN`
//! as `r8` and records `F8_E4M3` in the `ryft.data_type` attribute. The reader needs that tag to recover the element
//! type from the raw bits. In general, the width in `r<bits>` is the host storage width of one element in bits, rounded
//! up to a whole number of bytes.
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
//! One contiguous run in a chunk takes one request. When rows of a logical range alternate between chunks, the reader
//! groups rows from each chunk into bounded reads and copies them into logical order. Separate calls share no cache.
//!
//! [`ArrayCheckpoint::read_ranges_into`] can also combine strided rows that follow one another in a chunk. It reads
//! across padding only if the padded rows fit in the remaining destination, then removes the padding in place. Neither
//! read path combines rows if the resulting read would contain more padding than data.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::fmt::Write;
use std::io::SeekFrom;
use std::ops::Range;
use std::sync::mpsc::sync_channel;
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::{self, Builder};

use serde_json::{Value, json};

use ryft_core::{Array, ArrayAddressing, DataType};

use crate::arrays::{
    array_byte_count, data_type_from_tag, data_type_tag, little_endian_bytes, write_little_endian_bytes,
};
use crate::filesystems::read_buffer;
use crate::formats::{validate_shard_write, write_chunks};
use crate::memory::{Budget, Reservation};
use crate::metadata::read_json;
use crate::{
    ArrayCheckpoint, ArrayDescriptor, ArrayFormat, ArraySpecification, CheckpointError, CheckpointPath, FileWriter,
    MultiprocessingOptions, SeekableFileWriter, ShardWriter,
};

/// File name for both group and array metadata.
pub const ZARR_METADATA_FILE_NAME: &str = "zarr.json";

/// Largest file in bytes that [`ZarrFormat`] hands to a worker. The thread producing arrays writes larger files itself
/// so each worker holds at most 8 MiB of file contents at a time.
pub const CONCURRENT_WRITE_BYTE_LIMIT: usize = 8 << 20;

/// Default number of threads that can write [`ZarrFormat`] files at once, including the caller. Workers spend most
/// of their time waiting for storage, so this limit is independent of the processor's core count.
pub const DEFAULT_WRITE_CONCURRENCY: usize = 32;

/// An [`ArrayFormat`] that stores a checkpointable as a Zarr v3 group with one array per parameter.
///
/// Use [`ArrayFormat::write`] to save the arrays and [`ArrayFormat::open`] to read them back. Chunk size and
/// concurrency affect writes only. The reader uses the group and array metadata to determine the layout. The
/// [module overview](self) covers the layout, data types, chunking, concurrent writes and names.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct ZarrFormat {
    /// Target bytes per chunk, or [`None`] to let the writer choose the grid.
    chunk_byte_size: Option<u64>,

    /// Maximum number of simultaneous writers, including the calling thread.
    write_concurrency: usize,
}

impl ZarrFormat {
    /// Creates a [`ZarrFormat`] with the [default chunk layout](self#chunks) and a limit of
    /// [`DEFAULT_WRITE_CONCURRENCY`] threads writing files.
    #[inline]
    pub fn new() -> Self {
        Self { chunk_byte_size: None, write_concurrency: DEFAULT_WRITE_CONCURRENCY }
    }

    /// Sets a target size in bytes for each chunk. With `Some(n)`, the writer splits only the leading dimension and
    /// keeps at least one whole entry per chunk. For a matrix with six bytes per row, both `Some(0)` and `Some(6)`
    /// select one row per chunk.
    ///
    /// [`None`] restores the default. Distributed saves to object stores use one chunk per distinct shard when the
    /// shards form a regular grid, allowing smaller shards at the edges. Other saves use one chunk per non-empty array.
    #[inline]
    pub fn with_chunk_byte_size(mut self, chunk_byte_size: Option<u64>) -> Self {
        self.chunk_byte_size = chunk_byte_size;
        self
    }

    /// Limits the number of threads that [`ArrayFormat::write`] can use, including the caller. Set this to one to write
    /// every file on the calling thread. Zero also selects one. A single array or a finite write budget always uses the
    /// calling thread, even if an array spans several chunks.
    #[inline]
    pub fn with_write_concurrency(mut self, write_concurrency: usize) -> Self {
        self.write_concurrency = write_concurrency.max(1);
        self
    }

    /// Returns the requested byte target, or [`None`] for the [default chunk layout](self#chunks). The stored chunk can
    /// exceed the target when one leading entry is larger.
    #[inline]
    pub fn chunk_byte_size(&self) -> Option<u64> {
        self.chunk_byte_size
    }

    /// Returns the thread limit for [`ArrayFormat::write`], including the calling thread. The minimum is one.
    #[inline]
    pub fn write_concurrency(&self) -> usize {
        self.write_concurrency
    }

    /// Fits whole leading entries into the byte target. Replaces zero extents with one so even an empty array has a
    /// valid grid. Scalars keep their empty shape.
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

    /// Checks all names, types, byte ranges and chunk grids before the primary writes the group metadata. Peers compute
    /// the same layouts without writing any files.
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
            directory.operation_context().check_cancellation()?;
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

            let chunk_shape = if self.chunk_byte_size.is_none()
                && let Some(chunk) = shard_shape(index)
            {
                chunk
            } else {
                Self::chunk_shape(&shape, byte_count, self.chunk_byte_size)
            };

            let grid = ZarrGrid::new(&shape, chunk_shape, data_type.data_type)
                .map_err(|message| CheckpointError::InvalidArray { name: name.to_string(), message })?;
            layouts.push(ZarrArrayLayout { data_type, node_name, shape, byte_count, grid });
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
                directory.operation_context().check_cancellation()?;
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

    #[inline]
    fn open(&self, directory: &CheckpointPath) -> Result<Box<dyn ArrayCheckpoint>, CheckpointError> {
        Ok(Box::new(ZarrCheckpoint::open(directory)?))
    }

    fn write<'o>(
        &self,
        directory: &CheckpointPath,
        specifications: &[ArraySpecification],
        produce: &mut dyn FnMut(usize) -> Result<Cow<'o, Array>, CheckpointError>,
    ) -> Result<(), CheckpointError> {
        let context = directory.operation_context();
        let layouts = self.prepare_group(directory, specifications, &|_| None, true)?;

        // Stream directly to the same sequential writer used for distributed chunks. The writer pads the last chunk
        // without allocating a chunk-sized buffer and closes it before producing the next array.
        if Budget::Write.capacity(context) != usize::MAX {
            let mut writer = ZarrShardWriter { directory: directory.clone(), layouts, shared: false, current: None };
            for (index, specification) in specifications.iter().enumerate() {
                context.check_cancellation()?;
                writer.layouts[index].write_metadata(directory, specification.name())?;
                let array = produce(index)?;
                specification.validate_array(&array)?;
                write_little_endian_bytes(context, &array, |offset, bytes| writer.write_at(index, offset, bytes))?;
                writer.finish_chunk()?;
            }
            return Ok(());
        }

        let mut write_directly = |path: CheckpointPath, bytes: Cow<'_, [u8]>| {
            // Count an owned buffer until the write returns. Borrowed bytes already belong to the source array.
            let _reservation = matches!(bytes, Cow::Owned(_)).then(|| context.statistics().reserve(bytes.len()));
            path.write(&bytes)
        };

        // Count the caller against the limit because it can write a large file while workers write smaller ones.
        let worker_count = (self.write_concurrency - 1).min(specifications.len());
        if worker_count == 0 || specifications.len() == 1 {
            return write_arrays(directory, specifications, &layouts, produce, &mut write_directly);
        }

        // An unbuffered channel limits pending writes to one file per worker plus the file in transit. Workers record
        // the first failure and keep receiving so a producer already blocked in send can finish the handoff.
        let (sender, receiver) = sync_channel::<(CheckpointPath, Vec<u8>, Reservation)>(0);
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

                        if let Err(error) = context.check_cancellation().and_then(|()| path.write(&bytes)) {
                            failure.get_or_init(|| error);
                        }
                    }
                };
                let worker = Builder::new().name("ryft-checkpoint-zarr-write".to_string()).spawn_scoped(scope, run);

                if let Err(error) = worker {
                    // Wake any workers that started before this failure so the scope can join them.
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
                    return write_directly(path, bytes);
                }

                // Send the guard with the buffer so its bytes stay counted after the producer moves to the next file.
                let reservation = Budget::Write.reserve(context, bytes.len())?;
                sender.send((path, bytes.into_owned(), reservation)).map_err(|_| CheckpointError::Io {
                    path: directory.to_string(),
                    message: "the threads that write Zarr files have stopped".to_string(),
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
        // Shared writers can fill one file directly. Splitting at shard boundaries would add files without avoiding a
        // copy, so only an explicit byte target splits the array here.
        let shared = directory.filesystem().supports_shared_writes();
        let shard_shape = if shared { &|_| None } else { shard_shape };
        Ok(Some(Box::new(self.prepare_writer(directory, arrays, shard_shape, primary, shared)?)))
    }

    fn write_from_checkpoint(
        &self,
        directory: &CheckpointPath,
        checkpoint: &dyn ArrayCheckpoint,
        chunk_byte_size: usize,
        multiprocessing: &MultiprocessingOptions,
    ) -> Result<(), CheckpointError> {
        let context = directory.operation_context();
        let mut writer =
            self.prepare_writer(directory, checkpoint.arrays(), &|_| None, multiprocessing.is_primary(), false)?;

        // On object stores, the first write opens a multipart stream while the source bytes are still live.
        let chunk_byte_size = if directory.filesystem().supports_shared_writes() {
            chunk_byte_size
        } else {
            chunk_byte_size.min((Budget::Write.capacity(context) / 2).max(1))
        };

        // Continue the round-robin across arrays so single-chunk arrays do not all go to process zero.
        // Without a designated primary each process writes a complete checkpoint to its own directory.
        let (process_index, process_count) = if multiprocessing.primary_process().is_some() {
            (multiprocessing.process_index(), multiprocessing.process_count())
        } else {
            (0, 1)
        };

        let mut owners = (0..process_count).cycle();
        for index in 0..checkpoint.arrays().len() {
            write_chunks(context, &mut writer, checkpoint, index, chunk_byte_size, process_index, &mut owners)?;
        }

        Box::new(writer).finish()
    }
}

/// Reads arrays on demand from a Zarr v3 group on any [`FileSystem`](crate::FileSystem).
///
/// Open a group written by [`ZarrFormat`] or a compatible writer with [`Self::open`]. The [`ArrayCheckpoint`] keeps the
/// group's location and array metadata. Each read fetches only the chunks that overlap the requested range. See
/// [Byte Ranges](self#byte-ranges) for how the descriptors' virtual byte ranges relate to stored chunks.
#[derive(Clone, Debug)]
pub struct ZarrCheckpoint {
    /// Root directory of the group.
    directory: CheckpointPath,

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
    /// Returns [`CheckpointError::Io`] if the reader cannot access a directory or metadata file. Returns
    /// [`CheckpointError::InvalidFile`] for malformed metadata, duplicate logical names or unsupported features such as
    /// compression. A missing chunk causes a later read of that chunk to fail.
    pub fn open(directory: &CheckpointPath) -> Result<Self, CheckpointError> {
        let group_path = directory.join(ZARR_METADATA_FILE_NAME);
        let group: Value = read_json(&group_path)?;
        if group.get("zarr_format") != Some(&json!(3)) || group.get("node_type") != Some(&json!("group")) {
            return Err(CheckpointError::InvalidFile {
                path: group_path.to_string(),
                message: "the metadata does not describe a Zarr v3 group".to_string(),
            });
        }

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

        let mut arrays = Vec::with_capacity(nodes.len());
        let mut storages = Vec::with_capacity(nodes.len());
        let mut indices = HashMap::with_capacity(nodes.len());
        let mut offset = 0u64;
        for (name, node_name) in nodes {
            directory.operation_context().check_cancellation()?;
            let mut node = directory.join(&node_name);

            if let Some(name) = name {
                // Older writers on case-sensitive file systems escaped only the exact spelling of `zarr.json`.
                if name != ZARR_METADATA_FILE_NAME
                    && name.eq_ignore_ascii_case(ZARR_METADATA_FILE_NAME)
                    && !node.exists()?
                {
                    node = directory.join(name);
                }

                // Earlier Unix writers left backslashes literal. Only try this spelling on Unix, where a backslash
                // cannot turn one node name into a path through several directories.
                #[cfg(unix)]
                if node_name.contains("%5C") && !node.exists()? {
                    node = directory.join(node_name.replace("%5C", "\\"));
                }
            } else if !node.is_directory()? {
                continue;
            }

            let (descriptor, storage) = ZarrArrayStorage::open(node, name, offset)?;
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
    pub fn directory(&self) -> &CheckpointPath {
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
    /// Root of the Zarr group.
    directory: CheckpointPath,

    /// Layout of each array in specification order.
    layouts: Vec<ZarrArrayLayout>,

    /// Whether processes can write disjoint ranges of the same file.
    shared: bool,

    /// Array index, chunk index and writer for the current file, or [`None`] before the first non-empty write.
    current: Option<(usize, u64, ZarrChunkWriter)>,
}

impl ZarrShardWriter {
    /// Finishes the previous chunk before opening another file or handing the memory budget to the next array.
    fn finish_chunk(&mut self) -> Result<(), CheckpointError> {
        if let Some((_, _, writer)) = self.current.take() {
            writer.finish()?;
        }
        Ok(())
    }
}

impl ShardWriter for ZarrShardWriter {
    fn chunk_shape(&self, index: usize) -> Option<&[usize]> {
        if self.shared { None } else { Some(&self.layouts.get(index)?.grid.chunk_shape) }
    }

    fn write_at(&mut self, index: usize, mut offset: u64, mut bytes: &[u8]) -> Result<(), CheckpointError> {
        // A whole plane can need padding. Reuse a fixed buffer regardless of the chunk size.
        const ZEROES: &[u8] = &[0; 8 * 1024];

        validate_shard_write(index, offset, bytes, self.layouts.get(index).map(|layout| layout.byte_count))?;
        let layout = &self.layouts[index];
        let size = layout.grid.chunk_byte_count;
        while !bytes.is_empty() {
            self.directory.operation_context().check_cancellation()?;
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

            // The process writing the final byte of a run owns the following padding. A split inside the run must leave
            // the rest of the row for the next write.
            let mut padding = if count == span.length { span.padding } else { 0 };
            let writer: &mut dyn FileWriter = match &mut self.current.as_mut().unwrap().2 {
                ZarrChunkWriter::Shared(writer) => {
                    writer.seek(SeekFrom::Start(start)).map_err(|error| CheckpointError::Io {
                        path: layout.node_name.clone(),
                        message: error.to_string(),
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
            };

            writer
                .write_all(part)
                .map_err(|error| CheckpointError::from_stream_error(&layout.node_name, error))?;

            while padding != 0 {
                self.directory.operation_context().check_cancellation()?;
                let count = padding.min(ZEROES.len() as u64) as usize;
                writer
                    .write_all(&ZEROES[..count])
                    .map_err(|error| CheckpointError::from_stream_error(&layout.node_name, error))?;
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
}

impl ZarrChunkWriter {
    /// Finishes this process's writes to a shared file or publishes a complete object. Rejects a partial object before
    /// calling the underlying writer's finish function.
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

/// Describes how [`ZarrFormat`] will store one array. The metadata and the chunk writer use the same grid.
struct ZarrArrayLayout {
    /// Zarr data type of the array.
    data_type: ZarrDataType,

    /// Escaped directory name of the child node.
    node_name: String,

    /// Logical shape before padding the edge chunks.
    shape: Vec<usize>,

    /// Logical size of the array, excluding padding.
    byte_count: u64,

    /// Regular grid of the stored chunks.
    grid: ZarrGrid,
}

impl ZarrArrayLayout {
    /// Creates the child directory and writes its metadata with the original array name.
    fn write_metadata(&self, directory: &CheckpointPath, name: &str) -> Result<(), CheckpointError> {
        let node = directory.join(&self.node_name);
        node.create_directory()?;
        node.join(ZARR_METADATA_FILE_NAME).write(&self.metadata_bytes(name))
    }

    /// Returns the bytes of the array's `zarr.json` file, including the Ryft tag needed to interpret raw bits.
    fn metadata_bytes(&self, name: &str) -> Vec<u8> {
        let mut attributes = json!({"ryft": {"name": name}});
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
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "attributes": attributes,
        }))
    }

    /// Returns the chunk path after creating any missing ancestors. Other processes may create the same parents while
    /// opening neighboring chunks.
    fn chunk_path(&self, node: &CheckpointPath, chunk: u64) -> Result<CheckpointPath, CheckpointError> {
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
    /// Zarr names that identify a Ryft type without a separate tag, including the `bfloat16` extension.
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

    /// Resolves a Zarr name to its Ryft type. For raw bits, the tag must identify a type that the writer would encode
    /// with exactly this name. Other names determine the type independently of the tag.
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

        Self::from_data_type(
            Self::NAMES
                .iter()
                .find_map(|&(data_type, candidate)| (candidate == name).then_some(data_type))
                .ok_or_else(|| format!("unsupported data type `{name}`"))?,
        )
    }

    /// Encodes zero in the JSON form for this type. Complex values need two components and raw bits need one integer
    /// per byte.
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

/// Maps logical byte ranges of a stored array to the chunks that contain them.
#[derive(Clone, Debug)]
struct ZarrArrayStorage {
    /// Directory of the array node.
    node: CheckpointPath,

    /// Regular grid of the stored chunks.
    grid: ZarrGrid,

    /// Separator between chunk coordinates, either `/` or `.`.
    separator: char,
}

impl ZarrArrayStorage {
    /// Reads the array metadata and reports validation errors against the node's `zarr.json` file.
    fn open(node: CheckpointPath, name: Option<&str>, offset: u64) -> Result<(ArrayDescriptor, Self), CheckpointError> {
        let path = node.join(ZARR_METADATA_FILE_NAME);
        let metadata = read_json(&path)?;
        Self::from_metadata(node, &metadata, name, offset)
            .map_err(|message| CheckpointError::InvalidFile { path: path.to_string(), message })
    }

    /// Checks that the reader can interpret the chunks described by `metadata`. The descriptor starts at virtual byte
    /// `offset` and excludes padding. A name from the group takes precedence over the node's name.
    fn from_metadata(
        node: CheckpointPath,
        metadata: &Value,
        name: Option<&str>,
        offset: u64,
    ) -> Result<(ArrayDescriptor, Self), String> {
        if metadata.get("zarr_format") != Some(&json!(3)) || metadata.get("node_type") != Some(&json!("array")) {
            return Err("the metadata does not describe a Zarr v3 array".to_string());
        }

        let name = name
            .or_else(|| metadata.pointer("/attributes/ryft/name").and_then(Value::as_str))
            .or_else(|| node.file_name())
            .ok_or("missing array name")?;

        let extents = |value: Option<&Value>, field: &str| {
            value
                .and_then(Value::as_array)
                .and_then(|extents| extents.iter().map(|extent| usize::try_from(extent.as_u64()?).ok()).collect())
                .ok_or_else(|| format!("field `{field}` must be an array of non-negative integers"))
        };

        let shape: Vec<usize> = extents(metadata.get("shape"), "shape")?;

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

        let chunk_shape: Vec<usize> =
            extents(metadata.pointer("/chunk_grid/configuration/chunk_shape"), "chunk_shape")?;
        let grid = ZarrGrid::new(&shape, chunk_shape, data_type.data_type)?;
        let byte_count = array_byte_count(data_type.data_type, &shape).ok_or("array byte count overflows")?;
        let end = offset.checked_add(byte_count).ok_or("array offset overflows")?;

        let separator = match metadata.pointer("/chunk_key_encoding/name") {
            Some(name) if name == "default" => match metadata.pointer("/chunk_key_encoding/configuration/separator") {
                None => '/',
                Some(separator) if separator == "/" => '/',
                Some(separator) if separator == "." => '.',
                Some(separator) => return Err(format!("unsupported chunk key separator {separator}")),
            },
            _ => return Err("only the `default` chunk key encoding is supported".to_string()),
        };

        // Direct byte-range reads rely on a single little-endian `bytes` codec. A one-byte element needs no explicit
        // byte order.
        let codecs = metadata.get("codecs").and_then(Value::as_array).ok_or("field `codecs` must be an array")?;
        for codec in codecs {
            let name = codec.get("name").and_then(Value::as_str).unwrap_or_default();
            if name != "bytes" {
                return Err(format!("unsupported codec `{name}`"));
            }

            match codec.pointer("/configuration/endian") {
                Some(endian) if endian == "little" => {}
                None if data_type.element_byte_count == 1 => {}
                _ => return Err("the `bytes` codec must use little-endian byte order".to_string()),
            }
        }

        if codecs.len() != 1 {
            return Err("exactly one `bytes` codec is supported".to_string());
        }

        if let Some(transformers) = metadata.get("storage_transformers")
            && !matches!(transformers, Value::Array(entries) if entries.is_empty())
        {
            return Err("storage transformers are not supported".to_string());
        }

        let descriptor = ArrayDescriptor::new(name, data_type.data_type, shape, offset..end);
        Ok((descriptor, Self { node, grid, separator }))
    }

    /// Returns the requested logical bytes without padding. A single contiguous run goes straight from storage to the
    /// result. An empty range needs no storage access.
    fn read(&self, array: &ArrayDescriptor, range: Range<u64>) -> Result<Vec<u8>, CheckpointError> {
        self.node.operation_context().check_cancellation()?;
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

    /// Fills `bytes` in the order of `ranges`, combining successive runs from the same chunk when they fit.
    /// A size mismatch or read error can leave the destination partially filled.
    fn read_ranges_into(
        &self,
        array: &ArrayDescriptor,
        ranges: &mut dyn Iterator<Item = Range<u64>>,
        mut bytes: &mut [u8],
    ) -> Result<(), CheckpointError> {
        let shape = array.shape();
        let byte_count = array.byte_count();
        let mut ranges = ranges.peekable();
        while let Some(range) = ranges.next() {
            self.node.operation_context().check_cancellation()?;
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
            let first = self.grid.span(shape, byte_count, range.start);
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
                let row = self.grid.span(shape, byte_count, next.start);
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

            // Move rows toward the front of the destination, skipping padding. Recomputing each offset avoids storing
            // a list of rows or allocating a second buffer.
            if size != length {
                let mut row = first;
                let mut written = 0;
                while row.start != last.start {
                    written += row.length as usize;
                    row = self.grid.span(shape, byte_count, row.next);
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
        loop {
            // A preceding run that overlaps the request has already filled these bytes.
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

    /// Finds the longest prefix of `start..end` contiguous in both the array and a single chunk. For a grid split
    /// across columns, the neighboring rows of that chunk can be far apart in the logical array.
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
        path: &CheckpointPath,
        shape: &[usize],
        range: &Range<u64>,
        mut first: ZarrSpan,
        bytes: &mut [u8],
    ) -> Result<(), CheckpointError> {
        // Combining rows from a chunk needs a second buffer. When the caller limits read memory, let it reserve the
        // whole budget for its destination and fill each row directly.
        let context = path.operation_context();
        let combine = Budget::Read.capacity(context) == usize::MAX;
        loop {
            context.check_cancellation()?;
            let mut last = first;
            let mut length = first.length as usize;
            while combine && last.next < range.end {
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
                let end = last.offset + last.length;

                // Count the whole read, including gaps between rows, until the last row reaches its destination.
                let _reservation = Budget::Read.reserve(context, (end - first.offset) as usize)?;
                let data = path.read_range(first.offset..end)?;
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

/// A run of bytes contiguous in both the logical array and one chunk. Logical offsets skip padding, while file offsets
/// include it.
#[derive(Clone, Copy)]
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

/// Creates one child directory per array in the existing group and calls `produce` in specification order. The `write`
/// callback receives the path and bytes for each metadata file or chunk. It can write borrowed bytes immediately or
/// take ownership of the bytes before handing them to a worker.
fn write_arrays<'o>(
    directory: &CheckpointPath,
    specifications: &[ArraySpecification],
    layouts: &[ZarrArrayLayout],
    produce: &mut dyn FnMut(usize) -> Result<Cow<'o, Array>, CheckpointError>,
    write: &mut dyn FnMut(CheckpointPath, Cow<'_, [u8]>) -> Result<(), CheckpointError>,
) -> Result<(), CheckpointError> {
    let context = directory.operation_context();
    for (index, (specification, layout)) in specifications.iter().zip(layouts).enumerate() {
        context.check_cancellation()?;
        let node = directory.join(&layout.node_name);
        node.create_directory()?;
        write(node.join(ZARR_METADATA_FILE_NAME), Cow::Owned(layout.metadata_bytes(specification.name())))?;

        let array = produce(index)?;
        specification.validate_array(&array)?;

        let bytes = little_endian_bytes(&array)?;
        if bytes.is_empty() {
            continue;
        }

        // This writer splits only the leading dimension. A non-empty array holds at least one complete chunk, so its
        // chunk size fits in a host buffer.
        let chunk_byte_count = layout.grid.chunk_byte_count as usize;
        if bytes.len() == chunk_byte_count {
            // Let the writer reuse the allocation if converting to logical order already produced the whole chunk.
            write(layout.chunk_path(&node, 0)?, bytes)?;
            continue;
        }

        // Count the conversion buffer once while its chunks borrow from it. A short final chunk needs a separate
        // buffer for zero padding.
        let _conversion = matches!(bytes, Cow::Owned(_)).then(|| context.statistics().reserve(bytes.len()));
        for (chunk, contents) in bytes.chunks(chunk_byte_count).enumerate() {
            context.check_cancellation()?;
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

/// Encodes group or array metadata as indented JSON for inspection on disk.
fn encode_metadata(metadata: &Value) -> Vec<u8> {
    serde_json::to_vec_pretty(metadata).unwrap()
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
    use std::path::{Path, PathBuf};

    use pretty_assertions::assert_eq;

    use ryft_core::{ArrayType, Complex, Layout, StridedLayout, Typed, bf16, f4e2m1fn, f8e4m3fn, f16};

    use crate::statistics::Statistics;
    use crate::tests::RecordingFileSystem;
    use crate::{
        CheckpointOperation, CheckpointOperationContext, CheckpointableLoader, CheckpointableSaver, HostArrayHandler,
        MemoryLimits, ParameterizedHandler, ParameterizedMetadata,
    };

    #[cfg(feature = "object-store")]
    use crate::filesystems::objects::tests::test_object_store_root;

    use super::*;

    /// Saves the test arrays in order, borrowing each array when the format requests it.
    fn write(format: ZarrFormat, directory: &CheckpointPath, arrays: &[(&str, Array)]) -> Result<(), CheckpointError> {
        let specifications = arrays
            .iter()
            .map(|(name, array)| ArraySpecification::new(*name, array.r#type().into_owned()))
            .collect::<Vec<_>>();
        format.write(directory, &specifications, &mut |index| Ok(Cow::Borrowed(&arrays[index].1)))
    }

    /// Reads a local `zarr.json` file independently of the Zarr reader.
    fn read_metadata(path: &Path) -> Value {
        serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
    }

    /// Replaces the group or array metadata and checks the path and error message reported by the reader.
    fn check_invalid_metadata(directory: &CheckpointPath, path: &CheckpointPath, metadata: &Value, expected: &str) {
        path.write(&encode_metadata(metadata)).unwrap();
        assert!(matches!(
            ZarrCheckpoint::open(directory),
            Err(CheckpointError::InvalidFile { path: source, message })
                if source == path.to_string() && message == expected,
        ));
    }

    /// Replaces the default grid with chunks split along both inner dimensions and keys separated by dots. The value 99
    /// marks padding so any padding that reaches the result differs from the original values.
    fn write_multidimensional_grid(directory: &CheckpointPath) -> Array {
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
    fn test_zarr_format_with_write_concurrency() {
        assert_eq!(ZarrFormat::new().with_write_concurrency(4).write_concurrency(), 4);
        assert_eq!(ZarrFormat::new().with_write_concurrency(0).write_concurrency(), 1);
    }

    #[test]
    fn test_zarr_format_write() {
        let temporary = tempfile::tempdir().unwrap();
        let directory = CheckpointPath::from(temporary.path());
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
        let directory = CheckpointPath::from(temporary.path());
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
        let context = CheckpointOperationContext::from(MemoryLimits::new().with_write_bytes(2));
        let directory = CheckpointPath::from(temporary.path()).with_operation_context(&context);
        let format = ZarrFormat::new().with_chunk_byte_size(Some(4));
        let r#type = ArrayType::new_static(DataType::U8, [6]).with_layout(Layout::Strided(StridedLayout::new(vec![2])));
        let weights = Array::from_elements(r#type, &[1u8, 2, 3, 4, 5, 6]).unwrap();
        let step = Array::scalar(19u32).unwrap();

        // Each transfer is smaller than a chunk. The final chunk still needs two padding bytes.
        assert_eq!(write(format, &directory, &[("weights", weights), ("step", step.clone())]), Ok(()));
        assert_eq!(Budget::Write.limit(&context), 2);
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
        let directory = CheckpointPath::new(filesystem.clone(), temporary.path().join("concurrent"));
        let (sender, receiver) = sync_channel(1);
        let statistics = Statistics::new(move |report| sender.send(report).unwrap());
        let result = statistics.measure(CheckpointOperation::Save, None, &MemoryLimits::default(), |context| {
            write(
                ZarrFormat::new().with_write_concurrency(4),
                &directory.clone().with_operation_context(context),
                &arrays,
            )
        });
        assert_eq!(result, Ok(()));
        let writes = filesystem.take_writes();
        assert_eq!(writes.len(), 2 * arrays.len() + 1);
        assert!(writes.iter().map(|(_, thread)| *thread).collect::<HashSet<_>>().len() <= 4);

        // The report includes worker writes and counts the bytes that reached storage.
        let report = receiver.try_recv().unwrap();
        assert_eq!(report.write_requests(), writes.len() as u64);
        assert_eq!(report.bytes_written(), writes.iter().map(|(path, _)| path.metadata().unwrap().len()).sum::<u64>());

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
        // An empty array needs no chunk files, but its chunk extents must still be positive.
        let temporary = tempfile::tempdir().unwrap();
        let directory = CheckpointPath::from(temporary.path());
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
        assert!(directory.list().unwrap().is_empty());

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
        let directory = CheckpointPath::from(temporary.path());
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

        // Older writers on case-sensitive storage left case variants of the group metadata name unescaped.
        let directory = test_object_store_root().join("legacy");
        let array = Array::scalar(3u8).unwrap();
        write(ZarrFormat::new(), &directory, &[("ZARR.JSON", array.clone())]).unwrap();
        directory.join("ZARR%2EJSON").rename(&directory.join("ZARR.JSON")).unwrap();
        assert_eq!(ZarrCheckpoint::open(&directory).unwrap().read("ZARR.JSON"), Ok(array));
    }

    #[test]
    fn test_zarr_format_distributed_write_key() {
        let format = ZarrFormat::new().with_chunk_byte_size(Some(8));
        let key = format.distributed_write_key();
        assert_ne!(key, ZarrFormat::new().distributed_write_key());
        assert_ne!(key, format.with_chunk_byte_size(Some(4)).distributed_write_key());
        assert_eq!(key, format.with_write_concurrency(1).distributed_write_key());
    }

    #[test]
    fn test_zarr_format_shard_writer() {
        let temporary = tempfile::tempdir().unwrap();
        let directory = CheckpointPath::local(temporary.path());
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

    #[test]
    fn test_zarr_format_write_from_checkpoint() {
        let temporary = tempfile::tempdir().unwrap();
        let filesystem = Arc::new(RecordingFileSystem::default());
        let source = CheckpointPath::new(filesystem.clone(), temporary.path().join("source"));
        let step = Array::scalar(7u16).unwrap();
        let empty = Array::vector::<u8>(vec![]).unwrap();
        let rows = Array::matrix(3, 2, vec![1u8, 2, 3, 4, 5, 6]).unwrap();
        let arrays = [("step", step.clone()), ("empty", empty.clone()), ("rows", rows.clone())];
        write(ZarrFormat::new(), &source, &arrays).unwrap();
        let checkpoint = ZarrCheckpoint::open(&source).unwrap();
        let directory = CheckpointPath::from(temporary.path().join("group"));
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
        let local = CheckpointPath::local(temporary.path().join("local"));
        assert_eq!(format.write_from_checkpoint(&local, &checkpoint, 2, &independent), Ok(()));
        let restored = format.open(&local).unwrap();
        assert_eq!(restored.arrays(), checkpoint.arrays());
        assert_eq!(restored.read("rows"), Ok(rows));
    }

    #[cfg(feature = "object-store")]
    #[test]
    fn test_zarr_format_write_from_checkpoint_with_memory_limit() {
        let root = test_object_store_root();
        let rows = Array::matrix(3, 2, vec![1u8, 2, 3, 4, 5, 6]).unwrap();
        write(ZarrFormat::new(), &root, &[("rows", rows.clone())]).unwrap();
        let checkpoint = ZarrCheckpoint::open(&root).unwrap();
        let context = CheckpointOperationContext::from(MemoryLimits::new().with_write_bytes(4));
        let output = root.join("copy").with_operation_context(&context);
        let format = ZarrFormat::new().with_chunk_byte_size(Some(4));

        // The staged bytes and the multipart writer share the four-byte limit, even across a chunk boundary.
        let result = format.write_from_checkpoint(&output, &checkpoint, 32, &MultiprocessingOptions::default());
        assert_eq!(result, Ok(()));
        assert_eq!(Budget::Write.limit(&context), 4);
        assert_eq!(format.open(&output).unwrap().read("rows"), Ok(rows));
    }

    #[test]
    fn test_zarr_checkpoint_open() {
        let temporary = tempfile::tempdir().unwrap();
        let directory = CheckpointPath::from(temporary.path());
        let first = Array::vector(vec![1u8, 2, 3]).unwrap();
        let second = Array::scalar(4.0f64).unwrap();
        write(ZarrFormat::new(), &directory, &[("b", first), ("a/x", second)]).unwrap();

        // Keep write order even though "a/x" sorts before "b". The ranges are consecutive despite separate files.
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
    fn test_zarr_checkpoint_open_invalid() {
        let temporary = tempfile::tempdir().unwrap();
        let directory = CheckpointPath::from(temporary.path());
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
        metadata["attributes"]["ryft"]["data_type"] = json!("F8_E4M3");
        check_invalid_metadata(
            &directory,
            &path,
            &metadata,
            "raw data type `r16` does not match the data type tag `F8_E4M3`",
        );

        // The reader cannot locate bytes in a grid with a zero chunk extent.
        let mut malformed = original.clone();
        malformed["chunk_grid"]["configuration"]["chunk_shape"] = json!([0]);
        check_invalid_metadata(
            &directory,
            &path,
            &malformed,
            "the chunk shape must have one positive extent per dimension",
        );

        // Direct range reads require a single little-endian bytes codec and no storage transformers.
        let mut transformed = original.clone();
        transformed["storage_transformers"] = json!({});
        check_invalid_metadata(&directory, &path, &transformed, "storage transformers are not supported");
        let mut encoded = original;
        encoded["codecs"] = json!([{"name": "bytes"}, {"name": "zstd"}]);
        check_invalid_metadata(&directory, &path, &encoded, "unsupported codec `zstd`");
        encoded["codecs"] = json!([]);
        check_invalid_metadata(&directory, &path, &encoded, "exactly one `bytes` codec is supported");
        encoded["codecs"] = json!([{"name": "bytes", "configuration": {"endian": "big"}}]);
        check_invalid_metadata(&directory, &path, &encoded, "the `bytes` codec must use little-endian byte order");

        // Single-byte elements need no byte order. The separator defaults to `/`, and missing chunks fail on read.
        encoded["codecs"] = json!([{"name": "bytes"}]);
        encoded["chunk_key_encoding"] = json!({"name": "default"});
        path.write(&encode_metadata(&encoded)).unwrap();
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
        let mut metadata = read_metadata(path.path());

        // An array can fit even though its padded chunk does not. Reject the overflow before any chunk reads.
        metadata["chunk_grid"]["configuration"]["chunk_shape"] = json!([1u64 << 62]);
        check_invalid_metadata(&directory, &path, &metadata, "chunk byte count overflows");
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

        // Without scratch space, read directly into the destination one row at a time, skipping all padding.
        let context = CheckpointOperationContext::from(MemoryLimits::new().with_read_bytes(0));
        let direct = ZarrCheckpoint::open(&directory.with_operation_context(&context)).unwrap();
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
