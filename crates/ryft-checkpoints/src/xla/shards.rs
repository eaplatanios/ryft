//! Assigns slices to writers and streams tiles from devices or retained host copies. A writer sends each tile directly
//! to the format when the storage layout allows it. Otherwise, a writer assembles each chunk or complete array from
//! local tiles or temporary files shared by the writers.

use std::cmp::Reverse;
use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::ops::Range;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread::{self, Builder};

use serde_json::to_vec;
use sha2::{Digest, Sha256};

use ryft_core::filesystems::read_buffer;
use ryft_core::{
    ArrayAddressing, FileSystemPath, MemoryBudget, MemoryReservation, ParameterPath, Parameterized, TransferContext,
};
use ryft_pjrt::{Client, DmaMappedBuffer, Error as PjrtError, Event, Layout};
use ryft_xla::{Array, ArrayShard};

use crate::arrays::{array_byte_count, convert_byte_order_in_place};
use crate::contexts::CheckpointTransferContext;
use crate::formats::{read_array_range, validate_chunk, write_chunks};
use crate::paths::SHARDS_DIRECTORY_NAME;
use crate::xla::XlaArrayHandler;
use crate::{
    ArrayCheckpoint, ArrayDescriptor, ArrayFormat, ArraySpecification, CheckpointError, CheckpointableSaver,
    Checkpointables, Checkpointer, MultiprocessingOptions, ParameterMetadata, ParameterizedHandler,
    ParameterizedMetadata, STATE_CHECKPOINTABLE_NAME, SaveOptions, ShardWriter,
};

impl Checkpointer<ParameterizedHandler<XlaArrayHandler>> {
    /// Offers a step for an asynchronous save and copies selected device tiles before returning. A skipped step returns
    /// `Ok(false)` without inspecting `state`. Call [`Self::wait`] to collect an accepted save's result.
    ///
    /// All writers must use this function together. They assign slices as in [`XlaArrayHandler`] before the caller
    /// downloads any data. Each writer keeps only its assigned pieces, even for replicated arrays. Higher scores go
    /// first, ties follow parameter order and zero leaves the download to the worker. A parameter is
    /// staged only if all its assigned bytes fit within the remaining staging space. Half of a finite
    /// [write limit](ryft_core::MemoryLimits::with_write_bytes) stays available for transfers and storage.
    ///
    /// The worker shares device buffers only for local tiles it still needs to download. Staged bytes count
    /// against the write limit until the worker releases them. Choose a limit that also accommodates the
    /// format's working space, including any complete arrays it must assemble.
    ///
    /// # Errors
    ///
    /// Returns a [`CheckpointError`] if step selection, shard assignment, copying or worker startup fails.
    pub fn save_staged_async<S: Parameterized<Array>>(
        &mut self,
        step: u64,
        state: &S,
        options: SaveOptions,
        priority: impl FnMut(&ParameterPath, &Array) -> usize,
    ) -> Result<bool, CheckpointError> {
        let context = self.shared_context();
        let caller = context.clone();
        self.start_save(
            step,
            options,
            None,
            |path| StagedSave::new(path, caller.handler(), state, caller.multiprocessing_options(), priority),
            move |staged, path, options| {
                let entries = Checkpointables::new().with(STATE_CHECKPOINTABLE_NAME, context.handler(), &staged);
                context.save_entries(path, &entries, options)
            },
        )
    }
}

/// Saves the tiles this process owns and verifies agreement with its peers after preparation and writing.
///
/// For a shared save, the participants agree on the parameters, slice boundaries and available replicas before
/// opening a writer. They check the resulting storage layout before downloading any tiles.
pub(super) fn save(
    directory: &FileSystemPath,
    format: &dyn ArrayFormat,
    parameters: &[(ParameterMetadata, &Array)],
    handler: &XlaArrayHandler,
    multiprocessing: &MultiprocessingOptions,
) -> Result<(), CheckpointError> {
    let checkpoint = plan(directory, format, parameters, handler, multiprocessing)?;
    write(directory, format, &checkpoint, handler, multiprocessing)
}

/// The data and metadata a worker needs to save one accepted step. The worker owns the selected host copies and shares
/// the remaining device buffers, so the caller can release the original parameterized structure.
struct StagedSave {
    /// Assigned device buffers or completed host copies.
    checkpoint: ShardedCheckpoint,

    /// Original types, placement and container paths.
    metadata: ParameterizedMetadata,

    /// One charge per staged parameter. Drop these after the checkpoint releases its buffers.
    _reservations: Vec<MemoryReservation>,
}

impl StagedSave {
    /// Assigns tiles across participants and stages local copies in priority order. The worker startup vote propagates
    /// any failure after assignment.
    fn new<S: Parameterized<Array>>(
        path: &FileSystemPath,
        handler: &ParameterizedHandler<XlaArrayHandler>,
        state: &S,
        processes: &MultiprocessingOptions,
        mut priority: impl FnMut(&ParameterPath, &Array) -> usize,
    ) -> Result<Self, CheckpointError> {
        processes.validate_barrier()?;
        let (parameters, _) = handler.prepare_save(path, state, processes)?;
        let format = handler.format();
        let handler = handler.parameter_handler();
        let mut reservations = Vec::new();
        let mut checkpoint = plan(path, format, &parameters, handler, processes)?;
        let context = path.context();
        let mut selected = parameters
            .iter()
            .enumerate()
            .filter_map(|(index, (metadata, array))| {
                let score = priority(metadata.path(), array);
                (score > 0).then_some((Reverse(score), index))
            })
            .collect::<Vec<_>>();
        selected.sort_unstable();

        for (_, index) in selected {
            let array = &checkpoint.arrays[index];
            let tiles = &mut checkpoint.tiles.get_mut(array.name()).unwrap().1;

            let bytes = tiles.iter().filter(|tile| tile.local.is_some()).map(|tile| tile.source.len()).sum::<usize>();
            if bytes == 0 {
                continue;
            }

            // Charge the retained bytes before allocating any tile and keep the charge through the worker handoff.
            let Some(reservation) = MemoryBudget::Retained.try_reserve(context, bytes)? else { continue };
            reservations.push(reservation);

            for tile in tiles {
                let Some(TileSource::Device(shard)) = &tile.local else { continue };
                let mut bytes = read_buffer(array.name(), tile.source.len())?;
                read_tile(
                    context,
                    handler,
                    shard,
                    array,
                    tile.source.clone(),
                    handler.chunk_byte_size(),
                    |offset, chunk| {
                        bytes[offset..offset + chunk.len()].copy_from_slice(chunk);
                        Ok(())
                    },
                )?;
                tile.local = Some(TileSource::Host(bytes));
            }
        }

        let metadata = parameters.into_iter().map(|(metadata, _)| metadata).collect();
        let metadata = ParameterizedMetadata::new(format.name(), metadata).with_structure::<Array>(state);
        Ok(Self { checkpoint, metadata, _reservations: reservations })
    }
}

impl CheckpointableSaver<StagedSave> for ParameterizedHandler<XlaArrayHandler> {
    fn save(
        &self,
        directory: &FileSystemPath,
        staged: &StagedSave,
        multiprocessing: &MultiprocessingOptions,
    ) -> Result<(), CheckpointError> {
        write(directory, self.format(), &staged.checkpoint, self.parameter_handler(), multiprocessing)?;
        if multiprocessing.is_primary() {
            staged.metadata.write(directory)?;
        }
        Ok(())
    }
}

/// Global slices in mesh order, before the participants select the replicas that supply each one.
struct ShardPlan<'o> {
    /// Descriptors in parameter order, with the same logical offsets as a dense checkpoint.
    arrays: Vec<ArrayDescriptor>,

    /// One entry per distinct non-empty slice of each array, including remote slices.
    replicas: Vec<Vec<Replica<'o>>>,
}

impl<'o> ShardPlan<'o> {
    /// Finds one addressable replica per slice on this process, without reading any device data.
    fn new(
        context: &TransferContext,
        parameters: &[(ParameterMetadata, &'o Array)],
        chunk_byte_size: usize,
        multiprocessing: &MultiprocessingOptions,
        digest: &mut Sha256,
    ) -> Result<Self, CheckpointError> {
        let mut arrays = Vec::with_capacity(parameters.len());
        let mut replicas = Vec::with_capacity(parameters.len());
        let mut offset = 0u64;
        for (metadata, array) in parameters {
            let name = metadata.path().to_string();
            context.validate_not_canceled()?;
            if multiprocessing.process_count() > 1
                && let Some(runtime) = array.session().distributed_runtime()
                && (runtime.process_index() != multiprocessing.process_index()
                    || runtime.process_count() != multiprocessing.process_count())
            {
                return Err(CheckpointError::ParameterConversion {
                    path: name,
                    message: "the saving processes must match the distributed XLA runtime".to_string(),
                });
            }

            let data_type = array.data_type();
            let width = ArrayAddressing::element_byte_width_for_data_type(data_type);
            if width == 0 || width > chunk_byte_size {
                return Err(CheckpointError::ParameterConversion {
                    path: name,
                    message: format!("cannot store `{data_type}` in {chunk_byte_size}-byte chunks"),
                });
            }

            if !array.sharding().holds_one_value_per_slice() {
                return Err(CheckpointError::ParameterConversion {
                    path: name,
                    message: "distributed saving requires a single value per slice".to_string(),
                });
            }

            let shape = array.shape();

            if metadata.data_type() != data_type || metadata.shape() != shape.as_slice() {
                return Err(CheckpointError::ParameterConversion {
                    path: name,
                    message: "the shard data type or shape differs from the parameter metadata".to_string(),
                });
            }

            let length = array.size_in_bytes().map_err(|error| CheckpointError::ParameterConversion {
                path: name.clone(),
                message: error.to_string(),
            })?;

            let end = offset.checked_add(length as u64).ok_or_else(|| CheckpointError::ParameterConversion {
                path: name.clone(),
                message: "checkpoint size overflows".to_string(),
            })?;

            arrays.push(ArrayDescriptor::new(&name, data_type, shape.as_slice(), offset..end));
            offset = end;
            digest.update(to_vec(&(metadata, array.is_locally_assigned())).unwrap());

            // A failed producer invalidates the save even if this process only holds empty shards or replicas it will
            // skip. Wait for the execution and local buffers before filtering shards.
            array.block_until_ready().map_err(|error| CheckpointError::ParameterConversion {
                path: name.clone(),
                message: error.to_string(),
            })?;

            // When every process independently chose its devices, only the primary supplies its value.
            let mut local = HashMap::new();
            if !array.is_locally_assigned() || multiprocessing.is_primary() {
                for shard in array.addressable_shards() {
                    local.entry(shard.slice()).or_insert(shard);
                }
            }

            let mut seen = HashSet::new();
            let mut parts = Vec::new();
            for shard in array.shards() {
                if shard.slice().iter().any(Range::is_empty) || !seen.insert(shard.slice()) {
                    continue;
                }

                let replica = local.get(shard.slice()).copied();
                if multiprocessing.process_count() == 1 && replica.is_none() {
                    return Err(CheckpointError::ParameterConversion {
                        path: name.clone(),
                        message: format!("no local copy of shard {}", shard.index()),
                    });
                }

                digest.update(to_vec(shard.slice()).unwrap());

                let (_, block) = shard.descriptor().contiguous_inner_block(&shape).map_err(|error| {
                    CheckpointError::ParameterConversion { path: name.clone(), message: error.to_string() }
                })?;

                parts.push(Replica { local: replica, slice: shard.slice(), block_bytes: block * width });
            }

            replicas.push(parts);
        }

        Ok(Self { arrays, replicas })
    }

    /// Assigns the same disjoint rectangles on every participant. Break ties by process index and give any extra
    /// rows to the least loaded processes first. All replicas of a slice must represent the same value.
    fn assign(
        self,
        threshold: Option<usize>,
        participant: usize,
        availability: &[Vec<u8>],
    ) -> Result<ShardedCheckpoint, CheckpointError> {
        let mut assigned = vec![0u64; availability.len()];
        let mut tiles = HashMap::with_capacity(self.arrays.len());
        let mut eligible = Vec::new();
        let mut flag = 0;
        for (index, (array, replicas)) in self.arrays.iter().zip(self.replicas).enumerate() {
            let mut parts = Vec::with_capacity(replicas.len());
            let width = ArrayAddressing::element_byte_width_for_data_type(array.data_type());
            for replica in replicas {
                eligible.clear();
                eligible.extend((0..availability.len()).filter(|&owner| availability[owner][flag] == 1));
                flag += 1;
                if eligible.is_empty() {
                    return Err(CheckpointError::ParameterConversion {
                        path: array.name().to_string(),
                        message: format!("no participating process holds the slice {:?}", replica.slice),
                    });
                }

                eligible.sort_unstable_by_key(|&owner| (assigned[owner], owner));

                // The first non-singleton axis makes each piece contiguous in the original device buffer, even for
                // column shards that require strided writes to the final file.
                let bytes = width * replica.slice.iter().map(Range::len).product::<usize>();
                let axis = replica.slice.iter().position(|range| range.len() > 1);
                let rows = axis.map_or(1, |axis| replica.slice[axis].len());
                let count = if threshold.is_some_and(|size| bytes >= size) { rows.min(eligible.len()) } else { 1 };
                let row_bytes = bytes / rows;
                let mut start = 0;
                for (piece, &owner) in eligible[..count].iter().enumerate() {
                    let end = start + rows / count + usize::from(piece < rows % count);
                    let mut slice = replica.slice.to_vec();
                    if let Some(axis) = axis {
                        let origin = slice[axis].start;
                        slice[axis] = origin + start..origin + end;
                    }
                    let source = start * row_bytes..end * row_bytes;
                    assigned[owner] += source.len() as u64;
                    let file = format!("{index}-{}-{owner}", parts.len());
                    let local = replica.local.filter(|_| owner == participant).cloned().map(TileSource::Device);
                    let block_bytes = replica.block_bytes.min(source.len());
                    parts.push(Tile { file, owner, local, slice, source, block_bytes });
                    start = end;
                }
            }

            tiles.insert(array.name().to_string(), (index, parts));
        }

        Ok(ShardedCheckpoint { arrays: self.arrays, tiles })
    }
}

/// The local candidate for a distinct global slice. A process may hold several identical replicas on its devices.
struct Replica<'o> {
    /// First addressable copy on this process, if available.
    local: Option<&'o ArrayShard>,

    /// Bounds of the complete slice before any replica splitting.
    slice: &'o [Range<usize>],

    /// Length of a contiguous block of this slice in the final array.
    block_bytes: usize,
}

/// The array descriptors and tile assignments for one save. Every participant knows all assignments, but each retains
/// only the [sources](TileSource) of its own tiles.
struct ShardedCheckpoint {
    /// Descriptors in parameter order, with the same logical offsets as a dense checkpoint.
    arrays: Vec<ArrayDescriptor>,

    /// Maps each array name to its descriptor index and disjoint tiles.
    tiles: HashMap<String, (usize, Vec<Tile>)>,
}

impl ShardedCheckpoint {
    /// Returns a regular chunk shape with one tile per chunk, or [`None`] for an unsplit array or an irregular grid.
    /// The tile at the origin fixes the shape even if it appears later in mesh order. Only tiles touching the array
    /// boundary may have shorter extents.
    fn shard_shape(&self, index: usize) -> Option<Vec<usize>> {
        let array = &self.arrays[index];
        let tiles = &self.tiles[array.name()].1;
        if tiles.len() <= 1 {
            return None;
        }

        let origin = tiles.iter().find(|tile| tile.slice.iter().all(|range| range.start == 0))?;
        let shape = origin.slice.iter().map(Range::len).collect::<Vec<_>>();

        tiles
            .iter()
            .all(|tile| {
                tile.slice.iter().zip(&shape).zip(array.shape()).all(|((range, &size), &extent)| {
                    range.start.is_multiple_of(size) && range.len() == size.min(extent - range.start)
                })
            })
            .then_some(shape)
    }

    /// Returns whether each chunk belongs to a single tile and arrives in order. For example, writing a four-column
    /// tile into two-column chunks would alternate between two unfinished chunks if each held several rows.
    fn aligned(&self, index: usize, shape: &[usize]) -> bool {
        let array = &self.arrays[index];
        self.tiles[array.name()].1.iter().all(|tile| {
            let mut multiple_rows = false;
            for (range, &size) in tile.slice.iter().zip(shape) {
                if !range.start.is_multiple_of(size) || (multiple_rows && range.len() > size) {
                    return false;
                }
                multiple_rows |= range.len().min(size) > 1;
            }
            true
        })
    }

    /// Writes one dense temporary file per local tile of each array that needs staging.
    fn stage_tiles(
        &self,
        handler: &XlaArrayHandler,
        staged: &[usize],
        directory: &FileSystemPath,
    ) -> Result<(), CheckpointError> {
        for &index in staged {
            let array = &self.arrays[index];
            for tile in &self.tiles[array.name()].1 {
                if tile.local.is_none() {
                    continue;
                }

                let path = directory.join(&tile.file);
                let mut file = path.writer()?;
                tile.read(
                    path.context(),
                    handler,
                    array,
                    0..tile.source.len(),
                    handler.chunk_byte_size(),
                    |_, bytes| file.write_all(bytes).map_err(|error| CheckpointError::from_stream_error(&path, error)),
                )?;
                file.finish()?;
            }
        }

        Ok(())
    }

    /// Writes local tiles directly when possible. For arrays that need assembly, assigns whole chunks to processes in
    /// round-robin order. Without memory limits, the [additional writers](ShardWriter::additional_writers) of the format
    /// write several tiles at once. Finishes all writers before reporting success.
    fn write_tiles(
        &self,
        handler: &XlaArrayHandler,
        chunk_byte_size: usize,
        mut writer: Box<dyn ShardWriter>,
        multiprocessing: &MultiprocessingOptions,
        reader: &TileReader<'_>,
    ) -> Result<(), CheckpointError> {
        let context = reader.directory.context();
        let process = multiprocessing.process_index();
        let mut owners = multiprocessing.participants().cycle();
        let mut tiles = Vec::new();
        for (index, array) in self.arrays.iter().enumerate() {
            if writer.chunk_shape(index).is_some_and(|shape| !self.aligned(index, shape)) {
                write_chunks(context, writer.as_mut(), reader, index, chunk_byte_size, process, &mut owners)?;
                continue;
            }

            tiles.extend(
                self.tiles[array.name()].1.iter().filter(|tile| tile.local.is_some()).map(|tile| (index, tile)),
            );
        }

        // Each thread needs its own buffers, so a save with memory limits uses only one.
        let has_limits = [MemoryBudget::Write, MemoryBudget::Download]
            .iter()
            .any(|budget| budget.limit(context) != usize::MAX);
        let mut additional_writers =
            if has_limits || tiles.len() < 2 { Vec::new() } else { writer.additional_writers()? };
        additional_writers.truncate(tiles.len().saturating_sub(1));

        // A tile covers whole chunks, so that no two threads write to the same one.
        let next = AtomicUsize::new(0);
        let failure = OnceLock::new();
        let write_all = |writer: &mut dyn ShardWriter| {
            while failure.get().is_none()
                && let Some(&(index, tile)) = tiles.get(next.fetch_add(1, Ordering::Relaxed))
            {
                self.write_tile(context, handler, chunk_byte_size, writer, index, tile)?;
            }
            Ok(())
        };

        thread::scope(|scope| {
            let (write_all, failure) = (&write_all, &failure);
            for mut writer in additional_writers {
                let run = move || {
                    if let Err(error) = write_all(writer.as_mut()).and_then(|()| writer.finish()) {
                        failure.get_or_init(|| error);
                    }
                };

                // The other writers take over the tiles of a thread that does not start.
                if Builder::new().name("ryft-checkpoint-tile-write".to_string()).spawn_scoped(scope, run).is_err() {
                    break;
                }
            }

            if let Err(error) = write_all(writer.as_mut()) {
                failure.get_or_init(|| error);
            }
        });

        match failure.into_inner() {
            Some(error) => Err(error),
            None => writer.finish(),
        }
    }

    /// Streams a local tile of the array at `index` to `writer`.
    fn write_tile(
        &self,
        context: &TransferContext,
        handler: &XlaArrayHandler,
        chunk_byte_size: usize,
        writer: &mut dyn ShardWriter,
        index: usize,
        tile: &Tile,
    ) -> Result<(), CheckpointError> {
        // The writer can allocate its encoding buffers while the current download is still live.
        let array = &self.arrays[index];
        let limit = MemoryBudget::Write.capacity(context).saturating_sub(writer.write_scratch_bytes(index));
        let chunk_byte_size = chunk_byte_size.min(limit);
        let width = ArrayAddressing::element_byte_width_for_data_type(array.data_type());
        tile.read(context, handler, array, 0..tile.source.len(), chunk_byte_size, |mut start, mut bytes| {
            validate_chunk(array.data_type(), bytes)?;

            // A transfer can span rows of a column shard. At each block boundary, skip the other writers' columns before
            // resuming in the next row.
            while !bytes.is_empty() {
                context.validate_not_canceled()?;
                let offset = tile.global_offset(array.shape(), width, start);
                let count = bytes.len().min(tile.block_bytes - start % tile.block_bytes);
                writer.write_at(index, offset as u64, &bytes[..count])?;
                bytes = &bytes[count..];
                start += count;
            }

            Ok(())
        })
    }
}

/// A view of the tiles as dense arrays. Without a [`Self::handler`], [`ArrayCheckpoint::read_bytes`] can read only
/// arrays written by [`ShardedCheckpoint::stage_tiles`]. Direct writes leave no tile files to read.
struct TileReader<'o> {
    /// Global positions of the tiles in each array.
    checkpoint: &'o ShardedCheckpoint,

    /// Directory containing the dense tile files.
    directory: &'o FileSystemPath,

    /// Handler that reads the tiles from their local sources, or [`None`] to read them from their files.
    /// The sources are sufficient if a single process writes the checkpoint.
    handler: Option<&'o XlaArrayHandler>,
}

impl ArrayCheckpoint for TileReader<'_> {
    #[inline]
    fn arrays(&self) -> &[ArrayDescriptor] {
        &self.checkpoint.arrays
    }

    #[inline]
    fn array(&self, name: &str) -> Option<&ArrayDescriptor> {
        self.checkpoint.tiles.get(name).map(|(index, _)| &self.checkpoint.arrays[*index])
    }

    fn read_bytes(&self, name: &str, byte_range: Range<u64>) -> Result<Vec<u8>, CheckpointError> {
        let (index, tiles) = self
            .checkpoint
            .tiles
            .get(name)
            .ok_or_else(|| CheckpointError::UnknownArray { name: name.to_string() })?;
        let array = &self.checkpoint.arrays[*index];
        let length = array.validate_read_range(&byte_range)?;
        let width = ArrayAddressing::element_byte_width_for_data_type(array.data_type());
        let mut bytes = read_buffer(name, length)?;

        // A tile file keeps the global row-major order with other tiles' bytes omitted. A global range therefore
        // intersects each file in at most one interval, even if it spans many rows of a column shard.
        for tile in tiles {
            let start = tile.local_offset(array, byte_range.start);
            let end = tile.local_offset(array, byte_range.end);
            if start == end {
                continue;
            }

            if let Some(handler) = self.handler {
                let context = self.directory.context();
                let range = start as usize..end as usize;
                tile.read(context, handler, array, range, handler.chunk_byte_size(), |offset, data| {
                    let mut copied = 0;
                    while copied < data.len() {
                        context.validate_not_canceled()?;
                        let local = start as usize + offset + copied;
                        let offset = tile.global_offset(array.shape(), width, local) - byte_range.start as usize;
                        let count = (data.len() - copied).min(tile.block_bytes - local % tile.block_bytes);
                        bytes[offset..offset + count].copy_from_slice(&data[copied..copied + count]);
                        copied += count;
                    }
                    Ok(())
                })?;
                continue;
            }

            // Under a staging limit, read each span straight into the output so the full reservation is available
            // for the assembled chunk. Otherwise, read a strided tile once and scatter its blocks around the gaps.
            let length = (end - start) as usize;
            let contiguous = length <= tile.block_bytes - start as usize % tile.block_bytes;
            let file = self.directory.join(&tile.file);
            let context = file.context();
            let part = if contiguous || MemoryBudget::Staging.capacity(context) != usize::MAX {
                None
            } else {
                // Pair the guard with the tile buffer so it stays accounted for until we copy the last block.
                Some((MemoryBudget::Staging.reserve(context, length)?, file.read_range(start..end)?))
            };

            let mut copied = 0;
            while copied < length {
                context.validate_not_canceled()?;
                let local = start as usize + copied;
                let offset = tile.global_offset(array.shape(), width, local) - byte_range.start as usize;
                let count = (length - copied).min(tile.block_bytes - local % tile.block_bytes);
                let output = &mut bytes[offset..offset + count];
                if let Some((_, data)) = &part {
                    output.copy_from_slice(&data[copied..copied + count]);
                } else {
                    file.read_range_into(local as u64, output)?;
                }
                copied += count;
            }
        }

        Ok(bytes)
    }
}

/// The device buffer or staged bytes that supply one [`Tile`] on its assigned writer.
enum TileSource {
    /// A shared handle to the original device buffer.
    Device(ArrayShard),

    /// The assigned range in little-endian order, charged until the bytes are dropped.
    Host(Vec<u8>),
}

/// One distinct, non-empty rectangular slice of the global array.
struct Tile {
    /// Temporary path for this tile's dense row-major, little-endian bytes. Direct writes leave it unused.
    file: String,

    /// Position of the assigned writer among the participants.
    owner: usize,

    /// Local data on the owning process, or [`None`] on every other process.
    local: Option<TileSource>,

    /// Global bounds of the tile along each dimension.
    slice: Vec<Range<usize>>,

    /// Byte range of this tile in the local replica, before any transfer-size limit.
    source: Range<usize>,

    /// Bytes per contiguous block in the global array (e.g., one row of a column shard).
    block_bytes: usize,
}

impl Tile {
    /// Streams `range` of the dense tile from its source on this process. Each call to `consume` receives an offset
    /// relative to that range. Fails if this process does not own the tile.
    fn read(
        &self,
        context: &TransferContext,
        handler: &XlaArrayHandler,
        array: &ArrayDescriptor,
        range: Range<usize>,
        chunk_byte_size: usize,
        mut consume: impl FnMut(usize, &[u8]) -> Result<(), CheckpointError>,
    ) -> Result<(), CheckpointError> {
        match &self.local {
            Some(TileSource::Device(shard)) => {
                let range = self.source.start + range.start..self.source.start + range.end;
                read_tile(context, handler, shard, array, range, chunk_byte_size, consume)
            }
            Some(TileSource::Host(bytes)) => {
                let width = ArrayAddressing::element_byte_width_for_data_type(array.data_type());
                let size = (chunk_byte_size / width).max(1) * width;
                for (index, chunk) in bytes[range].chunks(size).enumerate() {
                    context.validate_not_canceled()?;
                    consume(index * size, chunk)?;
                }
                Ok(())
            }
            None => Err(CheckpointError::InvalidArgument {
                message: format!("this writer does not own array `{}`", array.name()),
            }),
        }
    }

    /// Counts tile bytes before a global byte boundary, even if the boundary falls inside an element or outside the
    /// tile. Once a coordinate leaves the slice, that index contributes either all or none of the inner dimensions.
    /// The remaining coordinates can no longer change the count.
    fn local_offset(&self, array: &ArrayDescriptor, mut boundary: u64) -> u64 {
        let mut stride = array.byte_count();
        let mut offset = 0;
        let mut inside = true;
        for (&extent, range) in array.shape().iter().zip(&self.slice) {
            stride /= extent as u64;
            offset *= range.len() as u64;
            if inside {
                let index = (boundary / stride) as usize;
                offset += (index.clamp(range.start, range.end) - range.start) as u64;
                inside = range.contains(&index);
                boundary %= stride;
            }
        }
        let width = ArrayAddressing::element_byte_width_for_data_type(array.data_type()) as u64;
        offset * width + if inside { boundary } else { 0 }
    }

    /// Maps a byte in the dense tile to its position in the global array, preserving its offset within the element.
    fn global_offset(&self, shape: &[usize], width: usize, offset: usize) -> usize {
        let mut element = offset / width;
        let mut global = offset % width;
        let mut stride = width;
        for (&extent, range) in shape.iter().zip(&self.slice).rev() {
            global += (range.start + element % range.len()) * stride;
            element /= range.len();
            stride *= extent;
        }
        global
    }
}

/// A single reusable destination for device copies. PJRT takes ownership of the entire value during a transfer,
/// including the mapping and the space reserved for it.
struct DownloadBuffer {
    /// Optional DMA mapping. Keep this field before `bytes` so PJRT unmaps the allocation before Rust frees it.
    _mapping: Option<DmaMappedBuffer<'static>>,

    /// Allocation shared by successive chunks of one tile.
    bytes: Vec<u8>,

    /// Number of bytes in the next transfer, which can be smaller for the last chunk.
    length: usize,

    /// Keeps the whole allocation charged until the final write or a failed transfer.
    _reservation: MemoryReservation,
}

impl DownloadBuffer {
    /// Reserves space before allocating, then requests a DMA mapping if the caller supplied a client.
    fn new(
        context: &TransferContext,
        path: &str,
        length: usize,
        client: Option<&'static Client<'static>>,
    ) -> Result<Self, CheckpointError> {
        // The transfer owns the charge until PJRT releases the buffer, including on failure.
        let reservation = MemoryBudget::Download.reserve(context, length)?;
        let mut bytes = read_buffer(path, length)?;
        let mapping = client.and_then(|client| {
            // SAFETY: The allocation never grows or moves. PJRT retains the destination until its event completes, and
            // DownloadBuffer drops the mapping before the bytes. The client lives for the entire process.
            unsafe { client.dma_map(bytes.as_mut_ptr().cast(), length) }.ok()
        });
        Ok(Self { _mapping: mapping, bytes, length, _reservation: reservation })
    }

    /// Waits for submission and completion errors before honoring cancellation. The event owns the reservation
    /// until the device has finished with the buffer.
    fn wait(
        context: &TransferContext,
        path: &str,
        copy: Result<Event<Self>, PjrtError>,
    ) -> Result<Self, CheckpointError> {
        let destination = copy.and_then(Event::r#await).map_err(|error| CheckpointError::ParameterConversion {
            path: path.to_string(),
            message: error.to_string(),
        })?;
        context.validate_not_canceled()?;
        Ok(destination)
    }
}

impl AsMut<[u8]> for DownloadBuffer {
    #[inline]
    fn as_mut(&mut self) -> &mut [u8] {
        &mut self.bytes[..self.length]
    }
}

/// Chooses the source of each tile without opening files or downloading data.
fn plan(
    directory: &FileSystemPath,
    format: &dyn ArrayFormat,
    parameters: &[(ParameterMetadata, &Array)],
    handler: &XlaArrayHandler,
    multiprocessing: &MultiprocessingOptions,
) -> Result<ShardedCheckpoint, CheckpointError> {
    // Independent processes save to different destinations. Each one owns every output chunk in its own directory.
    let local = MultiprocessingOptions::default();
    let multiprocessing = if multiprocessing.primary_process().is_some() { multiprocessing } else { &local };
    let chunk_byte_size = handler.chunk_byte_size();
    let context = directory.context();
    let recorder = context.recorder();
    let staging = directory.join(SHARDS_DIRECTORY_NAME);

    // Agree on the order of the slices before interpreting any other process's availability flags. A process can own a
    // device without holding an addressable buffer on it, for example after importing a sparse set of shards.
    let mut digest = Sha256::new();
    let threshold = handler.replica_split_threshold();
    digest.update(to_vec(&(format.distributed_write_key(), threshold, format.whole_array_writer().is_some())).unwrap());
    let plan = ShardPlan::new(context, parameters, chunk_byte_size, multiprocessing, &mut digest);
    let plan = multiprocessing.agree(&format!("prepared:{staging}"), plan, recorder)?;
    let layout = digest.finalize();
    let mut proposal = layout.to_vec();
    proposal.extend(plan.replicas.iter().flatten().map(|replica| u8::from(replica.local.is_some())));
    let mut replicas = multiprocessing.exchange(&format!("replicas:{staging}"), &proposal, recorder)?;
    for peer in &mut replicas {
        if peer.len() != proposal.len() || !peer.starts_with(&layout) {
            return Err(CheckpointError::InvalidArgument {
                message: format!("processes disagree on the shards or storage layout for `{directory}`"),
            });
        }
        peer.drain(..layout.len());
    }

    plan.assign(threshold, multiprocessing.participant_index(), &replicas)
}

/// Writes the assigned tiles and removes temporary files after all participants finish reading them.
fn write(
    directory: &FileSystemPath,
    format: &dyn ArrayFormat,
    checkpoint: &ShardedCheckpoint,
    handler: &XlaArrayHandler,
    multiprocessing: &MultiprocessingOptions,
) -> Result<(), CheckpointError> {
    // Independent processes save to different destinations. Each one owns every output chunk in its own directory.
    let local = MultiprocessingOptions::default();
    let multiprocessing = if multiprocessing.primary_process().is_some() { multiprocessing } else { &local };
    let context = directory.context();
    let recorder = context.recorder();
    let chunk_byte_size = handler.chunk_byte_size();
    let staging = directory.join(SHARDS_DIRECTORY_NAME);

    // A single writer can assemble split arrays from its devices. This avoids temporary files on file systems that have
    // to upload them and may not be able to read them back before the save completes. Under memory limits, a nested
    // download would have to wait while it holds the assembled chunk, so such a save still needs the files.
    let is_direct = multiprocessing.participant_count() == 1
        && !directory.filesystem().supports_shared_writes()
        && MemoryBudget::Download.limit(context) == usize::MAX
        && MemoryBudget::Staging.limit(context) == usize::MAX;
    let reader = TileReader { checkpoint, directory: &staging, handler: is_direct.then_some(handler) };
    let whole = format.whole_array_writer();

    // Whole-array writers use the agreed assignments directly. Only range writers need a storage layout vote.
    let writer = if whole.is_some() {
        None
    } else {
        let opened = format.shard_writer(
            directory,
            &checkpoint.arrays,
            &|index| checkpoint.shard_shape(index),
            multiprocessing.is_primary(),
        );
        multiprocessing.agree(&format!("opened:{staging}"), opened, recorder)?
    };

    // Even with identical format options, different storage capabilities can change the writer's chunk grid.
    let mut digest = Sha256::new();
    digest.update([u8::from(writer.is_some())]);
    let mut staged = Vec::new();
    let mut owners = Vec::new();
    for (index, array) in checkpoint.arrays.iter().enumerate() {
        if whole.is_some() {
            let tiles = &checkpoint.tiles[array.name()].1;
            if tiles.is_empty() {
                continue;
            }

            // Include preceding empty arrays in this writer's header so they do not need a separate file.
            if let Some(owner) = direct_owner(array, tiles) {
                owners.resize(index + 1, owner);
                continue;
            }

            // Spread assembly of split arrays across participants.
            owners.resize(index + 1, staged.len() % multiprocessing.participant_count());
        }

        if let Some(writer) = &writer {
            let Some(shape) = writer.chunk_shape(index) else { continue };
            digest.update((index as u64).to_le_bytes());
            for &extent in shape {
                digest.update((extent as u64).to_le_bytes());
            }

            if checkpoint.aligned(index, shape) {
                continue;
            }
        }

        staged.push(index);
    }

    if whole.is_none() && multiprocessing.is_shared() {
        let digest = digest.finalize();
        let layouts = multiprocessing.exchange(&format!("layout:{staging}"), &digest, recorder)?;
        if layouts.iter().any(|layout| layout.as_slice() != &digest[..]) {
            return Err(CheckpointError::InvalidArgument {
                message: format!("processes disagree on the shards or storage layout for `{directory}`"),
            });
        }
    }

    // Direct writes need neither a temporary directory nor a rendezvous to make tile files visible to their readers.
    let is_staging = !staged.is_empty() && !is_direct;
    if is_staging {
        let result = staging
            .create_directory()
            .map_err(CheckpointError::from)
            .and_then(|()| checkpoint.stage_tiles(handler, &staged, &staging));
        multiprocessing.agree(&format!("staged:{staging}"), result, recorder)?;
    }

    // A sequential writer may open a multipart upload during the first call to `write_at`. Leave room for its buffer
    // even when no writer is open yet. Staged tiles already open their file before downloading any bytes.
    let chunk_byte_size = if directory.filesystem().supports_shared_writes() {
        chunk_byte_size
    } else {
        chunk_byte_size.min(MemoryBudget::Write.capacity(context) / 2)
    };

    let written = if let Some(whole) = whole {
        // Keep trailing empty arrays with the last writer. The first writer handles an entirely empty payload.
        owners.resize(checkpoint.arrays.len(), owners.last().copied().unwrap_or(0));

        let specifications = checkpoint.arrays.iter().map(ArraySpecification::from).collect::<Vec<_>>();

        whole.write_assigned(directory, &specifications, &owners, multiprocessing, &mut |index, writer| {
            let array = &checkpoint.arrays[index];

            let mut write = |bytes: &[u8]| {
                writer.write_all(bytes).map_err(|error| CheckpointError::from_stream_error(directory, error))
            };

            if staged.binary_search(&index).is_ok() {
                return read_array_range(
                    context,
                    &reader,
                    array,
                    0..array.byte_count(),
                    chunk_byte_size,
                    |_, bytes| write(bytes),
                );
            }

            for tile in &checkpoint.tiles[array.name()].1 {
                tile.read(context, handler, array, 0..tile.source.len(), chunk_byte_size, |_, bytes| {
                    validate_chunk(array.data_type(), bytes)?;
                    write(bytes)
                })?;
            }

            Ok(())
        })
    } else {
        match writer {
            Some(writer) => checkpoint.write_tiles(handler, chunk_byte_size, writer, multiprocessing, &reader),
            None => format.write_from_checkpoint(directory, &reader, chunk_byte_size, multiprocessing),
        }
    };

    multiprocessing.agree(&format!("written:{staging}"), written, recorder)?;
    if is_staging && multiprocessing.is_primary() && staging.exists()? {
        staging.remove()?;
    }

    Ok(())
}

/// Identifies a single writer whose tiles already supply the array in dense row-major order.
fn direct_owner(array: &ArrayDescriptor, tiles: &[Tile]) -> Option<usize> {
    let owner = tiles.first()?.owner;
    let width = ArrayAddressing::element_byte_width_for_data_type(array.data_type());
    let mut offset = 0;
    for tile in tiles {
        if tile.owner != owner
            || tile.block_bytes != tile.source.len()
            || tile.global_offset(array.shape(), width, 0) != offset
        {
            return None;
        }
        offset += tile.source.len();
    }
    Some(owner)
}

/// Reads a contiguous interval of one shard in dense logical order. Each call to `consume` receives an offset
/// relative to that interval and the little-endian bytes of one completed copy. Cancellation waits for the
/// outstanding copy before discarding its result.
fn read_tile(
    context: &TransferContext,
    handler: &XlaArrayHandler,
    shard: &ArrayShard,
    array: &ArrayDescriptor,
    source_range: Range<usize>,
    chunk_byte_size: usize,
    mut consume: impl FnMut(usize, &[u8]) -> Result<(), CheckpointError>,
) -> Result<(), CheckpointError> {
    let path = array.name();
    let data_type = array.data_type();
    let shape = shard.shape();
    let width = ArrayAddressing::element_byte_width_for_data_type(data_type);
    let chunk_byte_size = chunk_byte_size.min(MemoryBudget::Download.limit(context));
    if chunk_byte_size < width {
        return Err(CheckpointError::ParameterConversion {
            path: path.to_string(),
            message: format!("cannot store `{data_type}` in {chunk_byte_size}-byte chunks"),
        });
    }
    let length = array_byte_count(data_type, shape.as_slice())
        .and_then(|count| usize::try_from(count).ok())
        .ok_or_else(|| CheckpointError::ParameterConversion {
            path: path.to_string(),
            message: "shard byte count overflows".to_string(),
        })?;

    if source_range.is_empty() {
        return Ok(());
    }

    let buffer = shard.buffer().ok_or_else(|| CheckpointError::ParameterConversion {
        path: path.to_string(),
        message: "missing device buffer".to_string(),
    })?;

    let layout = Layout::dense_major_to_minor(shape.rank());
    let (whole, size) = if source_range == (0..length) && length <= chunk_byte_size {
        (true, length)
    } else {
        // Partial reads copy raw bytes. PJRT converts packed, transposed or padded layouts only on whole-buffer copies,
        // so never force a partial read just to follow an adaptive suggestion.
        let specification = buffer.specification().map_err(|error| CheckpointError::ParameterConversion {
            path: path.to_string(),
            message: error.to_string(),
        })?;

        let is_dense = specification.layout == layout
            && buffer.on_device_size_in_bytes().map_err(|error| CheckpointError::ParameterConversion {
                path: path.to_string(),
                message: error.to_string(),
            })? == length;
        if !is_dense && length > chunk_byte_size {
            return Err(CheckpointError::ParameterConversion {
                path: path.to_string(),
                message: "partial readback requires dense row-major device storage".to_string(),
            });
        }

        if is_dense {
            // Another save can retain tiles after the first limit check. Request at least one element and let the
            // reservation below reject it if the remaining budget can no longer hold one.
            let limit = chunk_byte_size.min(MemoryBudget::Download.transfer_limit(context, width));
            (false, source_range.len().min((limit / width).max(1) * width))
        } else {
            // PJRT converts the entire shard, then the consumer receives just the interval it requested.
            (true, length)
        }
    };

    let client = handler.session().client();
    let client = (handler.pinned_staging() && buffer.is_owned_by(client)).then_some(client);
    let mut destination = DownloadBuffer::new(context, path, size, client)?;
    for start in (source_range.start..source_range.end).step_by(size) {
        context.validate_not_canceled()?;
        destination.length = if whole { length } else { size.min(source_range.end - start) };

        let copy = if whole {
            buffer.copy_to_host_buffer(Some(layout.clone()), destination)
        } else {
            buffer.copy_raw_to_host_buffer(destination, start)
        };

        destination = DownloadBuffer::wait(context, path, copy)?;

        let bytes = destination.as_mut();
        convert_byte_order_in_place(bytes, data_type);
        consume(start - source_range.start, if whole { &bytes[source_range.clone()] } else { bytes })?;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc::{SyncSender, sync_channel};
    use std::sync::{Arc, Barrier};
    use std::thread;
    use std::time::Duration;

    use pretty_assertions::assert_eq;

    use ryft_core::{
        Array as HostArray, ArrayType, DataType, MemoryLimits, MeshAxis, MeshAxisType, Sharding, ShardingDimension,
    };
    use ryft_pjrt::{ClientOptions, CpuClientOptions};
    use ryft_xla::{Platform, Session};

    use crate::formats::tests::TestFormat;
    use crate::xla::tests::with_two_processes;
    use crate::{
        Cancellation, CheckpointerOptions, Context, FixedIntervalPolicy, LocalProcessBarrier, ParameterizedOptions,
        ProcessBarrier, PublicationMode,
    };

    #[cfg(feature = "safetensors")]
    use crate::IndexedSafetensorsFormat;
    #[cfg(feature = "zarr")]
    use crate::ZarrFormat;
    #[cfg(all(feature = "safetensors", feature = "object-store"))]
    use crate::tests::test_object_store_root;
    #[cfg(all(feature = "safetensors", feature = "object-store"))]
    use crate::{ExportOptions, SafetensorsCheckpoint, SafetensorsFormat};

    use super::*;

    /// Selects two non-consecutive process indices so dense participant positions differ from global process IDs.
    fn participants(index: usize, barrier: &Arc<LocalProcessBarrier>) -> MultiprocessingOptions {
        MultiprocessingOptions::new(index, 4)
            .unwrap()
            .with_primary_process(Some(1))
            .unwrap()
            .with_participants([1, 3])
            .unwrap()
            .with_barrier(barrier.clone())
            .with_barrier_timeout(Some(Duration::from_secs(10)))
    }

    #[test]
    fn test_checkpointer_save_staged_async() {
        let session = Session::builder().platform(Platform::Cpu).build().unwrap();
        let mesh = session.mesh([MeshAxis::new("x", 1, MeshAxisType::Explicit).unwrap()]).unwrap();
        let values = (0u8..8).collect::<Vec<_>>();
        let vector = ArrayType::new_static(DataType::U8, [8]);
        let state = Array::from_host_buffer(&session, vector.clone(), mesh.clone(), None, &values).unwrap();
        let handler = XlaArrayHandler::new(&session, mesh).with_pinned_staging(true);
        let limits = MemoryLimits::new().with_write_bytes(16).with_transfer_bytes(3);
        let (send, reports) = sync_channel(4);
        let context = Context::new(ParameterizedHandler::new(handler, Arc::new(TestFormat)))
            .with_memory_limits(limits.clone())
            .with_statistics_reporter(move |report| send.send(report.peak_reserved_bytes()).unwrap());
        let root = tempfile::tempdir().unwrap();
        let options = CheckpointerOptions::new().with_save_decision_policy(FixedIntervalPolicy::new(2).unwrap());
        let mut writer = Checkpointer::new(root.path(), context, options).unwrap();
        let caller = thread::current().id();
        let mut calls = 0;
        let mut priority = |path: &ParameterPath, _: &Array| {
            assert_eq!(thread::current().id(), caller);
            assert_eq!(path, &ParameterPath::root());
            calls += 1;
            1
        };

        assert_eq!(writer.save_staged_async(1, &state, SaveOptions::new(), &mut priority), Ok(false));
        assert_eq!(reports.try_recv(), Ok(0));
        assert_eq!(writer.save_staged_async(2, &state, SaveOptions::new(), &mut priority), Ok(true));
        assert_eq!(writer.wait(), Ok(()));

        // The worker assembles the complete array while the eight staged bytes are still live.
        assert_eq!(reports.try_recv(), Ok(16));
        assert_eq!(writer.save_staged_async(2, &state, SaveOptions::new(), priority), Ok(false));
        assert_eq!(calls, 1);
        assert_eq!(MemoryBudget::Write.limit(&limits.into()), 16);
        let restored = writer.load(None, vector).unwrap();
        assert_eq!(restored.sharding(), state.sharding());
        assert_eq!(restored.copy_to_host(), Ok(HostArray::vector(values).unwrap()));
    }

    #[test]
    fn test_checkpointer_save_staged_async_cancellation() {
        let session = Session::builder().platform(Platform::Cpu).build().unwrap();
        let mesh = session.mesh([MeshAxis::new("x", 1, MeshAxisType::Explicit).unwrap()]).unwrap();
        let vector = ArrayType::new_static(DataType::U8, [4]);
        let state = Array::from_host_buffer(&session, vector.clone(), mesh.clone(), None, [1u8, 2, 3, 4]).unwrap();
        let buffer = Arc::downgrade(state.shards()[0].buffer().unwrap());
        let handler = XlaArrayHandler::new(&session, mesh);
        let limits = MemoryLimits::new().with_write_bytes(8).with_transfer_bytes(4);
        let other = TransferContext::from(limits.clone());
        let timeout = Some(Duration::from_secs(10));
        let barrier = Arc::new(LocalProcessBarrier::new(2));
        let reader = barrier.clone();
        let loading = ParameterizedOptions::new().with_names(move |path| {
            reader.wait("reading", timeout).unwrap();
            reader.wait("release", timeout).unwrap();
            path.to_string()
        });
        let handler = ParameterizedHandler::new(handler, Arc::new(TestFormat)).with_options(loading);
        let context = Context::new(handler).with_memory_limits(limits);
        let root = tempfile::tempdir().unwrap();
        let mut writer = Checkpointer::new(root.path(), context, CheckpointerOptions::new()).unwrap();
        assert_eq!(writer.save(1, &state, &SaveOptions::new()), Ok(true));

        // Hold the worker behind an earlier load. The selected device buffer is already available for donation.
        let mut load = writer.load_async(None, vector).unwrap();
        barrier.wait("reading", timeout).unwrap();
        assert_eq!(writer.save_staged_async(2, &state, SaveOptions::new(), |_, _| 1), Ok(true));
        assert_eq!(buffer.strong_count(), 1);
        assert_eq!(MemoryBudget::Write.limit(&other), 4);
        assert_eq!(MemoryBudget::Download.try_reserve(&other, 4).unwrap().map(drop), Some(()));
        assert_eq!(writer.cancel(2), Cancellation::Requested);
        barrier.wait("release", timeout).unwrap();
        load.result(timeout).unwrap();
        assert_eq!(writer.wait(), Err(CheckpointError::Canceled));
        assert_eq!(MemoryBudget::Write.limit(&other), 8);
        assert!(!root.path().join("2").exists());

        // A canceled attempt does not consume the step or its staging space.
        assert_eq!(writer.save_staged_async(2, &state, SaveOptions::new(), |_, _| 1), Ok(true));
        assert_eq!(writer.wait(), Ok(()));
        assert_eq!(MemoryBudget::Write.limit(&other), 8);
    }

    #[cfg(feature = "zarr")]
    #[test]
    fn test_checkpointer_save_staged_async_writer_failure() {
        let session = Session::builder().platform(Platform::Cpu).build().unwrap();
        let mesh = session.mesh([MeshAxis::new("x", 1, MeshAxisType::Explicit).unwrap()]).unwrap();
        let matrix = ArrayType::new_static(DataType::U8, [5, 4]);
        let state = Array::from_host_buffer(&session, matrix, mesh.clone(), None, [1u8; 20]).unwrap();
        let format = ZarrFormat::new().with_chunk_shape("$", [1, 2]).with_shard_shape("$", [3, 4]);
        let handler = ParameterizedHandler::new(XlaArrayHandler::new(&session, mesh), Arc::new(format));
        let limits = MemoryLimits::new().with_write_bytes(120);
        let context = Context::new(handler).with_memory_limits(limits.clone());
        let root = tempfile::tempdir().unwrap();
        let mut writer = Checkpointer::new(root.path(), context, CheckpointerOptions::new()).unwrap();

        // The encoding fits by itself. Retaining a host copy leaves too little working space.
        assert_eq!(writer.save_staged_async(1, &state, SaveOptions::new(), |_, _| 1), Ok(true));
        assert_eq!(
            writer.wait(),
            Err(CheckpointError::InvalidArgument {
                message: "writing array `$` needs 114 bytes but the write limit allows 100".to_string(),
            })
        );
        assert_eq!(MemoryBudget::Write.limit(&limits.into()), 120);
        assert!(!root.path().join("1").exists());
        assert_eq!(writer.save_staged_async(1, &state, SaveOptions::new(), |_, _| 0), Ok(true));
        assert_eq!(writer.wait(), Ok(()));
    }

    #[test]
    fn test_checkpointer_save_staged_async_shared_failure() {
        let session = Session::builder().platform(Platform::Cpu).build().unwrap();
        let mesh = session.mesh([MeshAxis::new("x", 1, MeshAxisType::Explicit).unwrap()]).unwrap();
        let vector = ArrayType::new_static(DataType::U8, [4]);
        let state = Array::from_host_buffer(&session, vector, mesh.clone(), None, [1u8, 2, 3, 4]).unwrap();
        let barrier = Arc::new(LocalProcessBarrier::new(2));
        let root = tempfile::tempdir().unwrap();
        let run = |index| {
            let handler = XlaArrayHandler::new(&session, mesh.clone()).with_replica_split_threshold(Some(0));
            let limits = MemoryLimits::new().with_write_bytes(8).with_transfer_bytes(if index == 1 { 4 } else { 0 });
            let context = Context::new(ParameterizedHandler::new(handler, Arc::new(TestFormat)))
                .with_multiprocessing_options(participants(index, &barrier))
                .with_memory_limits(limits.clone());
            let mut writer = Checkpointer::new(root.path(), context, CheckpointerOptions::new()).unwrap();
            let result = writer.save_staged_async(1, &state, SaveOptions::new(), |_, _| 1);
            let error = CheckpointError::ParameterConversion {
                path: "$".to_string(),
                message: "cannot store `u8` in 0-byte chunks".to_string(),
            };
            if index == 1 {
                assert_eq!(
                    result,
                    Err(CheckpointError::Barrier {
                        key: "ryft-checkpointer-save".to_string(),
                        message: format!("process 3 failed: {error}"),
                    })
                );
            } else {
                assert_eq!(result, Err(error));
            }
            assert_eq!(writer.wait(), Ok(()));
            assert_eq!(MemoryBudget::Write.capacity(&limits.into()), 8);
        };
        thread::scope(|scope| {
            scope.spawn(|| run(1));
            run(3);
        });
        assert!(!root.path().join("1").exists());
        assert_eq!(Arc::strong_count(state.shards()[0].buffer().unwrap()), 1);
    }

    #[cfg(feature = "zarr")]
    #[test]
    fn test_checkpointer_save_staged_async_shared_zarr() {
        let session = Session::builder().platform(Platform::Cpu).build().unwrap();
        let mesh = session.mesh([MeshAxis::new("x", 1, MeshAxisType::Explicit).unwrap()]).unwrap();
        let matrix = ArrayType::new_static(DataType::U8, [5, 4]);
        let values = (0u8..20).collect::<Vec<_>>();
        let state = Array::from_host_buffer(&session, matrix, mesh.clone(), None, &values).unwrap();
        let root = tempfile::tempdir().unwrap();
        let barrier = Arc::new(LocalProcessBarrier::new(2));

        // The larger shard needs 114 bytes of working space in addition to the twenty retained bytes.
        let limits = MemoryLimits::new().with_write_bytes(140).with_transfer_bytes(3);
        for rows in [3, 2] {
            let directory = root.path().join(format!("rows-{rows}"));
            let format = Arc::new(ZarrFormat::new().with_chunk_shape("$", [1, 2]).with_shard_shape("$", [rows, 4]));
            let run = |index| {
                let handler = XlaArrayHandler::new(&session, mesh.clone()).with_replica_split_threshold(Some(0));
                let context = Context::new(ParameterizedHandler::new(handler, format.clone()))
                    .with_multiprocessing_options(participants(index, &barrier))
                    .with_memory_limits(limits.clone());
                let mut writer = Checkpointer::new(&directory, context, CheckpointerOptions::new()).unwrap();
                assert_eq!(writer.save_staged_async(1, &state, SaveOptions::new(), |_, _| 1), Ok(true));
                assert_eq!(writer.wait(), Ok(()));
            };
            thread::scope(|scope| {
                scope.spawn(|| run(1));
                run(3);
            });
            // Three-row shards are direct. A two-row shard crosses the split and uses temporary tile files.
            let checkpoint = format.open(&FileSystemPath::from(directory.join("1/state"))).unwrap();
            assert_eq!(checkpoint.read_bytes("$", 0..20), Ok(values.clone()));
            assert_eq!(MemoryBudget::Write.limit(&limits.clone().into()), 140);
        }
    }

    #[test]
    fn test_staged_save_new_priorities() {
        let options = CpuClientOptions { device_count: Some(2), ..Default::default() };
        let session = Session::builder()
            .platform(Platform::Cpu)
            .client_options(ClientOptions::CPU(options))
            .build()
            .unwrap();
        let mesh = session.mesh([MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let vector = ArrayType::new_static(DataType::U8, [4]);
        let state = (0u8..4)
            .map(|value| Array::from_host_buffer(&session, vector.clone(), mesh.clone(), None, [value; 4]).unwrap())
            .collect::<Vec<_>>();
        let handler = ParameterizedHandler::new(XlaArrayHandler::new(&session, mesh), Arc::new(TestFormat));
        let context = TransferContext::from(MemoryLimits::new().with_write_bytes(16).with_transfer_bytes(2));
        let path = FileSystemPath::local("step").with_context(&context);
        let staged = StagedSave::new(&path, &handler, &state, &MultiprocessingOptions::default(), |path, _| match path
            .to_string()
            .as_str()
        {
            "$[2]" => 2,
            "$[3]" => 0,
            _ => 1,
        })
        .unwrap();

        // Two distinct values fit. The highest priority and the first tie release both local replicas.
        assert_eq!(MemoryBudget::Write.limit(&context), 8);
        for (index, array) in state.iter().enumerate() {
            let tiles = &staged.checkpoint.tiles[&format!("$[{index}]")].1;
            assert_eq!(tiles.len(), 1);
            let counts = array
                .addressable_shards()
                .map(|shard| Arc::strong_count(shard.buffer().unwrap()))
                .collect::<Vec<_>>();
            if index == 0 || index == 2 {
                assert_eq!(counts, [1, 1]);
                assert!(matches!(&tiles[0].local, Some(TileSource::Host(bytes)) if bytes == &[index as u8; 4]));
            } else {
                assert_eq!(counts, [2, 1]);
                assert!(matches!(&tiles[0].local, Some(TileSource::Device(_))));
            }
        }

        // Release both the host charges and the two remaining device references.
        drop(staged);
        assert_eq!(MemoryBudget::Write.limit(&context), 16);
        assert!(
            state
                .iter()
                .flat_map(Array::addressable_shards)
                .all(|shard| Arc::strong_count(shard.buffer().unwrap()) == 1)
        );
    }

    #[test]
    fn test_staged_save_new_shared() {
        let session = Session::builder().platform(Platform::Cpu).build().unwrap();
        let mesh = session.mesh([MeshAxis::new("x", 1, MeshAxisType::Explicit).unwrap()]).unwrap();
        let matrix = ArrayType::new_static(DataType::U8, [5, 2]);
        let values = (0u8..10).collect::<Vec<_>>();
        let state = Array::from_host_buffer(&session, matrix, mesh.clone(), None, &values).unwrap();
        let barrier = Arc::new(LocalProcessBarrier::new(2));
        let run = |index, threshold, transfer| {
            let processes = participants(index, &barrier);
            let handler = XlaArrayHandler::new(&session, mesh.clone()).with_replica_split_threshold(threshold);
            let handler = ParameterizedHandler::new(handler, Arc::new(TestFormat));
            let limits = MemoryLimits::new().with_write_bytes(20).with_transfer_bytes(transfer);
            let context = TransferContext::from(limits);
            let path = FileSystemPath::local("step").with_context(&context);
            let staged = StagedSave::new(&path, &handler, &state, &processes, |_, _| 1).unwrap();
            let mut local = Vec::new();
            for tile in &staged.checkpoint.tiles["$"].1 {
                if let Some(source) = &tile.local {
                    let TileSource::Host(bytes) = source else { panic!("expected a host tile") };
                    local.extend_from_slice(bytes);
                }
            }
            assert_eq!(MemoryBudget::Write.limit(&context), 20 - local.len());
            local
        };

        // The peer has no transfer space and must never download the primary's replica.
        thread::scope(|scope| {
            let primary = scope.spawn(|| run(1, None, 2));
            assert_eq!(run(3, None, 0), Vec::<u8>::new());
            assert_eq!(primary.join().unwrap(), values);
        });
        thread::scope(|scope| {
            let primary = scope.spawn(|| run(1, Some(10), 2));
            assert_eq!(run(3, Some(10), 2), values[6..]);
            assert_eq!(primary.join().unwrap(), values[..6]);
        });
    }

    #[test]
    fn test_save() {
        let session = Session::builder().platform(Platform::Cpu).build().unwrap();
        let mesh = session.mesh([MeshAxis::new("x", 1, MeshAxisType::Explicit).unwrap()]).unwrap();
        let matrix = ArrayType::new_static(DataType::U8, [5, 2]);
        let values = (0u8..10).collect::<Vec<_>>();
        let arrays = vec![Array::from_host_buffer(&session, matrix, mesh.clone(), None, &values).unwrap()];
        let barrier = Arc::new(LocalProcessBarrier::new(2));
        let temporary = tempfile::tempdir().unwrap();
        let root = FileSystemPath::from(temporary.path());
        let run = |index, threshold, path: &FileSystemPath, state: &Vec<Array>| {
            let processes = participants(index, &barrier);
            let handler = XlaArrayHandler::new(&session, mesh.clone()).with_replica_split_threshold(threshold);
            let (send, reports) = sync_channel(1);
            let context = Context::new(ParameterizedHandler::new(handler, Arc::new(TestFormat)))
                .with_publication_mode(PublicationMode::CommitFile)
                .with_multiprocessing_options(processes)
                .with_memory_limits(MemoryLimits::new().with_write_bytes(10))
                .with_statistics_reporter(move |report| {
                    send.send((report.temporary_bytes_written(), report.peak_reserved_bytes())).unwrap();
                });
            context.save(path, state, &SaveOptions::new()).unwrap();
            reports.try_recv().unwrap()
        };

        // The format stages every tile. The unselected replica performs no download, even when it holds a copy.
        let path = root.join("whole");
        thread::scope(|scope| {
            let primary = scope.spawn(|| run(1, None, &path, &arrays));
            assert_eq!(run(3, None, &path, &arrays), (0, 0));
            assert_eq!(primary.join().unwrap(), (10, 10));
        });

        // The primary supplies three rows and assembles the ten-byte file. The peer downloads only the last two.
        let path = root.join("split");
        thread::scope(|scope| {
            let primary = scope.spawn(|| run(1, Some(10), &path, &arrays));
            assert_eq!(run(3, Some(10), &path, &arrays), (4, 4));
            assert_eq!(primary.join().unwrap(), (6, 10));
        });
        let checkpoint = TestFormat.open(&path.join("state")).unwrap();
        assert_eq!(checkpoint.read("$[0]"), Ok(HostArray::matrix(5, 2, values).unwrap()));

        // Both four-byte arrays go to the peer. Alternating whole arrays would leave the primary with 14 bytes.
        let path = root.join("balanced");
        let scalar = ArrayType::scalar(DataType::I32);
        let bias = Array::from_host_buffer(&session, scalar, mesh.clone(), None, 7i32.to_ne_bytes()).unwrap();
        let mut state = arrays;
        state.extend([bias.clone(), bias]);
        thread::scope(|scope| {
            let primary = scope.spawn(|| run(1, None, &path, &state));
            assert_eq!(run(3, None, &path, &state), (8, 4));
            assert_eq!(primary.join().unwrap(), (10, 10));
        });
    }

    #[cfg(all(feature = "safetensors", feature = "object-store"))]
    #[test]
    fn test_save_incompatible_storage() {
        let session = Session::builder().platform(Platform::Cpu).build().unwrap();
        let mesh = session.mesh([MeshAxis::new("x", 1, MeshAxisType::Explicit).unwrap()]).unwrap();
        let array =
            Array::from_host_buffer(&session, ArrayType::scalar(DataType::U8), mesh.clone(), None, [1]).unwrap();
        let parameters = [(ParameterMetadata::new(ParameterPath::root(), DataType::U8, []), &array)];
        let handler = XlaArrayHandler::new(&session, mesh);
        let barrier = Arc::new(LocalProcessBarrier::new(2));

        // The same path resolves to different storage on each process. Only the local file supports direct writes.
        // The primary must detect that mismatch before staging its tile on the object store.
        let temporary = tempfile::tempdir().unwrap();
        let local = FileSystemPath::from(temporary.path());
        let remote = FileSystemPath::new(test_object_store_root().filesystem().clone(), temporary.path());
        let run = |index, directory: &FileSystemPath| {
            save(directory, &SafetensorsFormat, &parameters, &handler, &participants(index, &barrier))
        };
        thread::scope(|scope| {
            let primary = scope.spawn(|| run(1, &remote));
            let error = CheckpointError::InvalidArgument {
                message: format!("processes disagree on the shards or storage layout for `{local}`"),
            };
            assert_eq!(run(3, &local), Err(error.clone()));
            assert_eq!(primary.join().unwrap(), Err(error));
        });
        assert_eq!(remote.exists(), Ok(false));
    }

    #[test]
    fn test_save_partial_mesh() {
        let temporary = tempfile::tempdir().unwrap();
        let root = FileSystemPath::from(temporary.path());
        with_two_processes(|index, runtime| {
            let options = CpuClientOptions { device_count: Some(1), ..Default::default() };
            let session = Session::builder()
                .platform(Platform::Cpu)
                .client_options(ClientOptions::CPU(options))
                .distributed_runtime(runtime.clone())
                .build()
                .unwrap();
            let mesh = session.mesh([MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
            let sharding = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
            let vector = ArrayType::new_static(DataType::U8, [4]);
            let values = [1u8, 2, 3, 4];
            let replicated = Array::from_host_buffer(&session, vector.clone(), mesh.clone(), None, values).unwrap();
            let split = Array::from_host_buffer(&session, vector, mesh.clone(), Some(sharding), values).unwrap();
            if index == 1 {
                let processes = MultiprocessingOptions::new(1, 2)
                    .unwrap()
                    .with_primary_process(Some(1))
                    .unwrap()
                    .with_participants([1])
                    .unwrap();
                let handler = XlaArrayHandler::new(&session, mesh);
                let metadata = ParameterMetadata::new(ParameterPath::root(), DataType::U8, [4]);
                let parameters = [(metadata.clone(), &split)];
                assert_eq!(
                    save(&root, &TestFormat, &parameters, &handler, &processes),
                    Err(CheckpointError::ParameterConversion {
                        path: "$".to_string(),
                        message: "no participating process holds the slice [0..2]".to_string(),
                    }),
                );
                assert_eq!(root.list(), Ok(Vec::new()));

                // The second replica can supply the whole array without the first process joining the save.
                let parameters = [(metadata, &replicated)];
                assert_eq!(save(&root, &TestFormat, &parameters, &handler, &processes), Ok(()));
                assert_eq!(TestFormat.open(&root).unwrap().read("$"), Ok(HostArray::vector(values.to_vec()).unwrap()));
            }
        });
    }

    #[cfg(all(feature = "safetensors", feature = "object-store"))]
    #[test]
    fn test_save_object_store_without_staging() {
        // Both devices hold two columns, so the rows of the matrix alternate between them.
        let options = CpuClientOptions { device_count: Some(2), ..Default::default() };
        let session = Session::builder()
            .platform(Platform::Cpu)
            .client_options(ClientOptions::CPU(options))
            .build()
            .unwrap();
        let mesh = session.mesh([MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let dimensions = vec![ShardingDimension::replicated(), ShardingDimension::sharded(["x"])];
        let sharding = Sharding::new(mesh.logical_mesh().clone(), dimensions).unwrap();
        let values = (0u8..20).collect::<Vec<_>>();
        let matrix = ArrayType::new_static(DataType::U8, [5, 4]);
        let state = Array::from_host_buffer(&session, matrix, mesh.clone(), Some(sharding), &values).unwrap();

        let handler = XlaArrayHandler::new(&session, mesh).with_chunk_byte_size(7);
        let (send, reports) = sync_channel(1);
        let context = Context::new(ParameterizedHandler::new(handler, Arc::new(SafetensorsFormat)))
            .with_statistics_reporter(move |report| send.send(report.temporary_bytes_written()).unwrap());
        let root = test_object_store_root();
        let expected = HostArray::matrix(5, 4, values).unwrap();

        let path = root.join("checkpoint");
        assert_eq!(context.save(&path, &state, &SaveOptions::new()), Ok(()));
        assert_eq!(reports.try_recv(), Ok(0));
        assert_eq!(SafetensorsFormat.open(&path.join("state")).unwrap().read("$"), Ok(expected.clone()));

        // An export writes whole arrays instead of ranges.
        let path = root.join("model");
        let options = ExportOptions::new().with_names(|_| Some("weight".to_string()));
        assert_eq!(context.export(&path, &state, &options), Ok(()));
        assert_eq!(reports.try_recv(), Ok(0));
        let exported = SafetensorsCheckpoint::from_file_system_path(&path.join("model.safetensors")).unwrap();
        assert_eq!(exported.read("weight"), Ok(expected));
    }

    #[cfg(all(feature = "safetensors", feature = "object-store"))]
    #[test]
    fn test_save_indexed_safetensors_object_store() {
        let session = Session::builder().platform(Platform::Cpu).build().unwrap();
        let mesh = session.mesh([MeshAxis::new("x", 1, MeshAxisType::Explicit).unwrap()]).unwrap();
        let values = [vec![1u8; 4], vec![2; 4], (0..10).collect(), (10..20).collect()];
        let state = values
            .iter()
            .map(|bytes| {
                let vector = ArrayType::new_static(DataType::U8, [bytes.len()]);
                Array::from_host_buffer(&session, vector, mesh.clone(), None, bytes).unwrap()
            })
            .collect::<Vec<_>>();
        let root = test_object_store_root();
        let format = IndexedSafetensorsFormat::new();
        let barrier = Arc::new(LocalProcessBarrier::new(2));
        let run = |index, path: &FileSystemPath, threshold| {
            let handler = XlaArrayHandler::new(&session, mesh.clone()).with_replica_split_threshold(threshold);
            let (send, reports) = sync_channel(1);
            let context = Context::new(ParameterizedHandler::new(handler, Arc::new(format)))
                .with_multiprocessing_options(participants(index, &barrier))
                .with_memory_limits(MemoryLimits::new().with_read_bytes(2).with_write_bytes(32).with_transfer_bytes(3))
                .with_statistics_reporter(move |report| {
                    send.send((report.temporary_bytes_written(), report.bytes_written(), report.peak_reserved_bytes()))
                        .unwrap();
                });
            context.save(path, &state, &SaveOptions::new()).unwrap();
            reports.try_recv().unwrap()
        };

        for (threshold, temporary) in [(None, 0), (Some(8), 10)] {
            let path = root.join(format!("staged-{temporary}"));
            let (first, second) = thread::scope(|scope| {
                let primary = scope.spawn(|| run(1, &path, threshold));
                let second = run(3, &path, threshold);
                (primary.join().unwrap(), second)
            });

            // Each process writes a final object. Only the two ten-byte arrays need staging when split.
            assert_eq!((first.0, second.0), (temporary, temporary));
            assert!(first.2 <= 32 && second.2 <= 32);
            let entry = path.join("state");
            let peer = entry.join("model-00002-of-00002.safetensors");
            assert_eq!(second.1, peer.size().unwrap() + temporary);
            assert_eq!(entry.join(SHARDS_DIRECTORY_NAME).exists(), Ok(false));
            let restored = format.open(&entry).unwrap();
            for (index, bytes) in values.iter().enumerate() {
                assert_eq!(restored.read(&format!("$[{index}]")), Ok(HostArray::vector(bytes.clone()).unwrap()));
            }
        }
    }

    #[cfg(feature = "safetensors")]
    #[test]
    fn test_save_indexed_safetensors_local_tiles() {
        let options = CpuClientOptions { device_count: Some(2), ..Default::default() };
        let session = Session::builder()
            .platform(Platform::Cpu)
            .client_options(ClientOptions::CPU(options))
            .build()
            .unwrap();
        let mesh = session.mesh([MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let matrix = ArrayType::new_static(DataType::U8, [4, 4]);
        let bytes = (0u8..16).collect::<Vec<_>>();
        let root = tempfile::tempdir().unwrap();
        let format = IndexedSafetensorsFormat::new();
        for (axis, temporary) in [(0, 0), (1, 16)] {
            let mut dimensions = vec![ShardingDimension::replicated(); 2];
            dimensions[axis] = ShardingDimension::sharded(["x"]);
            let sharding = Sharding::new(mesh.logical_mesh().clone(), dimensions).unwrap();
            let array =
                Array::from_host_buffer(&session, matrix.clone(), mesh.clone(), Some(sharding), &bytes).unwrap();
            let handler = XlaArrayHandler::new(&session, mesh.clone());
            let (send, reports) = sync_channel(4);
            let context = Context::new(ParameterizedHandler::new(handler, Arc::new(format)))
                .with_publication_mode(PublicationMode::CommitFile)
                .with_memory_limits(MemoryLimits::new().with_read_bytes(3).with_write_bytes(32).with_transfer_bytes(2))
                .with_statistics_reporter(move |report| send.send(report.temporary_bytes_written()).unwrap());
            let mut writer =
                Checkpointer::new(root.path().join(format!("axis-{axis}")), context, CheckpointerOptions::new())
                    .unwrap();
            assert_eq!(writer.save_staged_async(1, &array, SaveOptions::new(), |_, _| 1), Ok(true));
            assert_eq!(writer.wait(), Ok(()));

            // Rows concatenate directly. Column shards must be interleaved before streaming the final file.
            assert_eq!(reports.try_recv(), Ok(temporary));
            let restored = writer.load(None, matrix.clone()).unwrap();
            assert_eq!(restored.copy_to_host(), Ok(HostArray::matrix(4, 4, bytes.clone()).unwrap()));
        }
    }

    #[cfg(feature = "safetensors")]
    #[test]
    fn test_write_indexed_safetensors_empty_arrays() {
        let session = Session::builder().platform(Platform::Cpu).build().unwrap();
        let mesh = session.mesh([MeshAxis::new("x", 1, MeshAxisType::Explicit).unwrap()]).unwrap();
        let handler = XlaArrayHandler::new(&session, mesh);
        let format = IndexedSafetensorsFormat::new();
        let barrier = Arc::new(LocalProcessBarrier::new(2));
        let temporary = tempfile::tempdir().unwrap();
        let root = FileSystemPath::local(temporary.path());
        let run = |index| {
            // Only the second participant holds data. Neither empty array should require the first to write a file.
            let tile = Tile {
                file: "tile".to_string(),
                owner: 1,
                local: (index == 3).then(|| TileSource::Host(vec![5])),
                slice: vec![],
                source: 0..1,
                block_bytes: 1,
            };
            let checkpoint = ShardedCheckpoint {
                arrays: vec![
                    ArrayDescriptor::new("before", DataType::U8, [0], 0..0),
                    ArrayDescriptor::new("scalar", DataType::U8, [], 0..1),
                    ArrayDescriptor::new("after", DataType::U8, [0], 1..1),
                ],
                tiles: HashMap::from([
                    ("before".to_string(), (0, vec![])),
                    ("scalar".to_string(), (1, vec![tile])),
                    ("after".to_string(), (2, vec![])),
                ]),
            };
            write(&root, &format, &checkpoint, &handler, &participants(index, &barrier))
        };
        thread::scope(|scope| {
            let primary = scope.spawn(|| run(1));
            assert_eq!(run(3), Ok(()));
            assert_eq!(primary.join().unwrap(), Ok(()));
        });
        assert_eq!(root.list().unwrap(), ["model.safetensors"]);
        let restored = format.open(&root).unwrap();
        assert_eq!(restored.read("before"), Ok(HostArray::vector(Vec::<u8>::new()).unwrap()));
        assert_eq!(restored.read("scalar"), Ok(HostArray::scalar(5u8).unwrap()));
        assert_eq!(restored.read("after"), Ok(HostArray::vector(Vec::<u8>::new()).unwrap()));
    }

    #[cfg(feature = "safetensors")]
    #[test]
    fn test_save_indexed_safetensors_disagreement() {
        let session = Session::builder().platform(Platform::Cpu).build().unwrap();
        let mesh = session.mesh([MeshAxis::new("x", 1, MeshAxisType::Explicit).unwrap()]).unwrap();
        let handler = XlaArrayHandler::new(&session, mesh.clone());
        let array = Array::from_host_buffer(&session, ArrayType::scalar(DataType::U8), mesh, None, [1]).unwrap();
        let parameters = [(ParameterMetadata::new(ParameterPath::root(), DataType::U8, []), &array)];
        let barrier = Arc::new(LocalProcessBarrier::new(2));
        let temporary = tempfile::tempdir().unwrap();
        let directory = FileSystemPath::local(temporary.path());
        let run = |index| {
            let format = IndexedSafetensorsFormat::new().with_shard_byte_size(index as u64);
            save(&directory, &format, &parameters, &handler, &participants(index, &barrier))
        };
        let error = CheckpointError::InvalidArgument {
            message: format!("processes disagree on the shards or storage layout for `{directory}`"),
        };
        thread::scope(|scope| {
            let primary = scope.spawn(|| run(1));
            assert_eq!(run(3), Err(error.clone()));
            assert_eq!(primary.join().unwrap(), Err(error));
        });
        assert_eq!(directory.list().unwrap(), Vec::<String>::new());
    }

    #[cfg(feature = "zarr")]
    #[test]
    fn test_save_sharded_zarr() {
        let session = Session::builder().platform(Platform::Cpu).build().unwrap();
        let mesh = session.mesh([MeshAxis::new("x", 1, MeshAxisType::Explicit).unwrap()]).unwrap();
        let matrix = ArrayType::new_static(DataType::U8, [5, 4]);
        let values = (0u8..20).collect::<Vec<_>>();
        let array = Array::from_host_buffer(&session, matrix, mesh.clone(), None, &values).unwrap();
        let handler = XlaArrayHandler::new(&session, mesh).with_replica_split_threshold(Some(0));
        let temporary = tempfile::tempdir().unwrap();
        let check = |rows, expected| {
            let path = FileSystemPath::from(temporary.path()).join(format!("rows-{rows}"));
            let format = ZarrFormat::new().with_chunk_shape("$", [1, 2]).with_shard_shape("$", [rows, 4]);
            #[cfg(feature = "zstd")]
            let format = format.with_zstd(1);
            let format = Arc::new(format);
            let barrier = Arc::new(LocalProcessBarrier::new(2));
            let run = |index| {
                let processes = participants(index, &barrier);
                let (send, reports) = sync_channel(1);
                let context = Context::new(ParameterizedHandler::new(handler.clone(), format.clone()))
                    .with_publication_mode(PublicationMode::CommitFile)
                    .with_multiprocessing_options(processes)
                    .with_statistics_reporter(move |report| send.send(report.temporary_bytes_written()).unwrap());
                context.save(&path, &array, &SaveOptions::new()).unwrap();
                reports.try_recv().unwrap()
            };
            let staged = thread::scope(|scope| {
                let first = scope.spawn(|| run(1));
                let second = run(3);
                [first.join().unwrap(), second]
            });
            assert_eq!(staged, expected);
            let checkpoint = format.open(&path.join("state")).unwrap();
            assert_eq!(checkpoint.read_bytes("$", 0..20), Ok(values.clone()));
        };

        // The first writer supplies rows 0..3. An outer shard covering rows 2..4 needs data from both participants.
        check(3, [0, 0]);
        check(2, [12, 8]);
    }

    #[test]
    fn test_shard_plan_assign() {
        // A process without any data still participates. Only the other two can share the middle slice.
        let plan = ShardPlan {
            arrays: vec![ArrayDescriptor::new("weights", DataType::U16, [4, 6], 0..48)],
            replicas: vec![vec![
                Replica { local: None, slice: &[0..4, 0..2], block_bytes: 4 },
                Replica { local: None, slice: &[0..4, 2..4], block_bytes: 4 },
                Replica { local: None, slice: &[0..4, 4..6], block_bytes: 4 },
            ]],
        };
        let availability = [vec![1, 1, 0], vec![0, 1, 1], vec![0, 0, 0]];
        let checkpoint = plan.assign(Some(8), 2, &availability).unwrap();
        let tiles = &checkpoint.tiles["weights"].1;

        // The file names encode array, tile and owner. Process 1 gets the first half of the middle slice because
        // process 0 already owns the first slice.
        let files = tiles.iter().map(|tile| tile.file.as_str()).collect::<Vec<_>>();
        assert_eq!(files, ["0-0-0", "0-1-1", "0-2-0", "0-3-1"]);
        assert!(tiles.iter().all(|tile| tile.local.is_none()));
        assert_eq!(tiles[0].source, 0..16);
        assert_eq!(tiles[1].source, 0..8);
        assert_eq!(tiles[1].slice, vec![0..2, 2..4]);
        assert_eq!(tiles[2].source, 8..16);
        assert_eq!(tiles[2].slice, vec![2..4, 2..4]);
        assert_eq!(tiles[3].source, 0..16);
        assert_eq!(checkpoint.shard_shape(0), None);
    }

    #[test]
    fn test_sharded_checkpoint_shard_shape() {
        let shape = |slices: &[[Range<usize>; 2]]| {
            let tiles = slices
                .iter()
                .map(|slice| Tile {
                    file: "tile".to_string(),
                    owner: 0,
                    local: None,
                    slice: slice.to_vec(),
                    source: 0..slice[0].len() * slice[1].len() * 2,
                    block_bytes: if slice[1].len() == 2 { slice[0].len() * 4 } else { 2 },
                })
                .collect();
            let checkpoint = ShardedCheckpoint {
                arrays: vec![ArrayDescriptor::new("weights", DataType::U16, [10, 2], 0..40)],
                tiles: HashMap::from([("weights".to_string(), (0, tiles))]),
            };
            checkpoint.shard_shape(0)
        };

        // Mesh order need not match the grid order.
        assert_eq!(shape(&[[5..10, 0..2], [0..5, 0..2]]), Some(vec![5, 2]));
        assert_eq!(shape(&[[0..10, 0..1], [0..10, 1..2]]), Some(vec![10, 1]));

        // The last two shards are shorter. Aligning all four would require a separate chunk for every row.
        assert_eq!(shape(&[[0..3, 0..2], [3..6, 0..2], [6..8, 0..2], [8..10, 0..2]]), None);
    }

    #[test]
    fn test_sharded_checkpoint_aligned() {
        let tiles = vec![Tile {
            file: "tile".to_string(),
            owner: 0,
            local: None,
            slice: vec![0..4, 0..4],
            source: 0..16,
            block_bytes: 16,
        }];
        let checkpoint = ShardedCheckpoint {
            arrays: vec![ArrayDescriptor::new("weights", DataType::U8, [4, 4], 0..16)],
            tiles: HashMap::from([("weights".to_string(), (0, tiles))]),
        };
        assert!(checkpoint.aligned(0, &[2, 4]));
        assert!(checkpoint.aligned(0, &[8, 8]));
        assert!(checkpoint.aligned(0, &[1, 2]));
        assert!(!checkpoint.aligned(0, &[2, 2]));
    }

    #[test]
    fn test_sharded_checkpoint_write_tiles() {
        /// Writer whose first write waits until `barrier` releases all writers together.
        struct TestWriter {
            /// Shared by this writer and its additional writer.
            barrier: Arc<Barrier>,

            /// Receives the index and the bytes of each write.
            writes: SyncSender<(usize, Vec<u8>)>,

            /// Whether the writes of the additional writer fail.
            is_failing: bool,

            /// Whether this is the additional writer.
            is_additional: bool,
        }

        impl ShardWriter for TestWriter {
            fn additional_writers(&self) -> Result<Vec<Box<dyn ShardWriter + Send>>, CheckpointError> {
                let (barrier, writes) = (self.barrier.clone(), self.writes.clone());
                let writer = Self { barrier, writes, is_failing: self.is_failing, is_additional: true };
                Ok(vec![Box::new(writer)])
            }

            fn write_at(&mut self, index: usize, offset: u64, bytes: &[u8]) -> Result<(), CheckpointError> {
                assert_eq!(offset, 0);
                self.barrier.wait();
                if self.is_failing && self.is_additional {
                    return Err(CheckpointError::InvalidArgument { message: "the disk is full".to_string() });
                }
                self.writes.send((index, bytes.to_vec())).unwrap();
                Ok(())
            }

            fn finish(self: Box<Self>) -> Result<(), CheckpointError> {
                Ok(())
            }
        }

        let session = Session::builder().platform(Platform::Cpu).build().unwrap();
        let mesh = session.mesh([MeshAxis::new("x", 1, MeshAxisType::Explicit).unwrap()]).unwrap();
        let handler = XlaArrayHandler::new(&session, mesh);
        let tile = |index: u8| Tile {
            file: format!("{index}-0-0"),
            owner: 0,
            local: Some(TileSource::Host(vec![index; 2])),
            slice: vec![Range { start: 0, end: 2 }],
            source: 0..2,
            block_bytes: 2,
        };
        let checkpoint = ShardedCheckpoint {
            arrays: vec![
                ArrayDescriptor::new("a", DataType::U8, [2], 0..2),
                ArrayDescriptor::new("b", DataType::U8, [2], 2..4),
            ],
            tiles: HashMap::from([("a".to_string(), (0, vec![tile(0)])), ("b".to_string(), (1, vec![tile(1)]))]),
        };
        let write = |writer_count, is_failing, limits: MemoryLimits| {
            let (writes, receiver) = sync_channel(2);
            let writer =
                TestWriter { barrier: Arc::new(Barrier::new(writer_count)), writes, is_failing, is_additional: false };
            let directory = FileSystemPath::local("step").with_context(&limits.into());
            let reader = TileReader { checkpoint: &checkpoint, directory: &directory, handler: None };
            let result =
                checkpoint.write_tiles(&handler, 64, Box::new(writer), &MultiprocessingOptions::default(), &reader);
            let mut writes = receiver.try_iter().collect::<Vec<_>>();
            writes.sort();
            (result, writes)
        };

        // Neither write returns before the other one starts, so this only finishes if two threads write at once.
        let expected = vec![(0, vec![0, 0]), (1, vec![1, 1])];
        assert_eq!(write(2, false, MemoryLimits::new()), (Ok(()), expected.clone()));

        // The failure of another thread must reach the caller.
        let error = CheckpointError::InvalidArgument { message: "the disk is full".to_string() };
        assert_eq!(write(2, true, MemoryLimits::new()).0, Err(error));

        // With a memory limit, the calling thread writes everything.
        assert_eq!(write(1, true, MemoryLimits::new().with_write_bytes(64)), (Ok(()), expected));
    }

    #[test]
    fn test_tile_offsets() {
        let array = ArrayDescriptor::new("weights", DataType::U16, [2, 3, 4], 0..48);
        let tile = Tile {
            file: "tile".to_string(),
            owner: 0,
            local: None,
            slice: vec![0..2, 1..3, 1..3],
            source: 0..16,
            block_bytes: 4,
        };

        // Each of the two planes contributes two rows of two elements. Include boundaries inside an element and in the
        // gaps between the rows and planes.
        let offsets = [10, 11, 12, 13, 18, 19, 20, 21, 34, 35, 36, 37, 42, 43, 44, 45];
        for (local, &global) in offsets.iter().enumerate() {
            assert_eq!(tile.global_offset(array.shape(), 2, local), global);
        }
        for boundary in 0..=48 {
            let local = offsets.partition_point(|&offset| offset < boundary);
            assert_eq!(tile.local_offset(&array, boundary as u64), local as u64);
        }
    }

    #[test]
    fn test_download_buffer_wait() {
        let session = Session::builder().platform(Platform::Cpu).build().unwrap();
        let client = session.client();
        let context = TransferContext::from(MemoryLimits::new().with_transfer_bytes(8));

        // The same allocation must remain usable even if the CPU plugin declines DMA registration.
        let buffer = DownloadBuffer::new(&context, "weights", 4, Some(client)).unwrap();
        let (copy, completion) = client.event(buffer).unwrap();
        let other = DownloadBuffer::new(&context, "weights", 4, None).unwrap();
        let (failed, failure) = client.event(other).unwrap();

        // Cancellation while both copies are pending must preserve a device error and discard a successful result.
        assert!(context.cancel());
        assert_eq!(MemoryBudget::Download.limit(&context), 0);
        let error = PjrtError::internal("copy failed");
        failure.set(Some(error.clone())).unwrap();
        assert_eq!(
            DownloadBuffer::wait(&context, "weights", Ok(failed)).map(|_| ()),
            Err(CheckpointError::ParameterConversion { path: "weights".to_string(), message: error.to_string() }),
        );
        assert_eq!(MemoryBudget::Download.limit(&context), 4);
        completion.set(None).unwrap();
        assert_eq!(DownloadBuffer::wait(&context, "weights", Ok(copy)).map(|_| ()), Err(CheckpointError::Canceled));
        assert_eq!(MemoryBudget::Download.limit(&context), 8);
    }

    #[test]
    fn test_read_tile() {
        let session = Session::builder().platform(Platform::Cpu).build().unwrap();
        let mesh = session.mesh([MeshAxis::new("x", 1, MeshAxisType::Explicit).unwrap()]).unwrap();
        let handler = XlaArrayHandler::new(&session, mesh.clone()).with_pinned_staging(true);
        let context = TransferContext::from(MemoryLimits::new().with_transfer_bytes(3));
        let vector = ArrayType::new_static(DataType::U8, [9]);
        let values = (0u8..9).collect::<Vec<_>>();
        let array = Array::from_host_buffer(&session, vector, mesh, None, &values).unwrap();
        let descriptor = ArrayDescriptor::new("weights", DataType::U8, [9], 0..9);

        // Reuse one allocation over three transfers, including a shorter final copy. Offsets are relative to the
        // assigned range, so the writer sees seven bytes starting at zero.
        let mut allocation = None;
        let mut chunks = Vec::new();
        read_tile(&context, &handler, &array.shards()[0], &descriptor, 1..8, 9, |offset, bytes| {
            assert_eq!(MemoryBudget::Download.limit(&context), 0);
            assert_eq!(*allocation.get_or_insert(bytes.as_ptr()), bytes.as_ptr());
            chunks.push((offset, bytes.to_vec()));
            Ok(())
        })
        .unwrap();
        assert_eq!(chunks, vec![(0, vec![1, 2, 3]), (3, vec![4, 5, 6]), (6, vec![7])]);
        assert_eq!(MemoryBudget::Download.limit(&context), 3);
    }

    #[test]
    fn test_read_tile_with_retained_bytes() {
        let session = Session::builder().platform(Platform::Cpu).build().unwrap();
        let mesh = session.mesh([MeshAxis::new("x", 1, MeshAxisType::Explicit).unwrap()]).unwrap();
        let handler = XlaArrayHandler::new(&session, mesh.clone());
        let vector = ArrayType::new_static(DataType::U16, [3]);
        let values = [1u16, 2, 3].into_iter().flat_map(u16::to_ne_bytes).collect::<Vec<_>>();
        let array = Array::from_host_buffer(&session, vector, mesh, None, &values).unwrap();
        let descriptor = ArrayDescriptor::new("weights", DataType::U16, [3], 0..6);

        // A staged save leaves three bytes available. Each transfer must contain exactly one complete element.
        let context = TransferContext::from(MemoryLimits::new().with_write_bytes(5));

        // Keep both staged bytes charged through the last transfer.
        let _retained = MemoryBudget::Retained.try_reserve(&context, 2).unwrap().unwrap();
        let mut chunks = Vec::new();
        read_tile(&context, &handler, &array.shards()[0], &descriptor, 0..6, 6, |offset, bytes| {
            assert_eq!(MemoryBudget::Download.limit(&context), 1);
            chunks.push((offset, bytes.to_vec()));
            Ok(())
        })
        .unwrap();
        assert_eq!(chunks, vec![(0, vec![1, 0]), (2, vec![2, 0]), (4, vec![3, 0])]);
        assert_eq!(MemoryBudget::Download.limit(&context), 3);
    }
}
