//! Assigns slices to writers and streams tiles from the local devices of each [`XlaArrayHandler`].

use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::ops::Range;

use serde_json::to_vec;
use sha2::{Digest, Sha256};

use ryft_core::ArrayAddressing;
use ryft_pjrt::{Client, DmaMappedBuffer, Error as PjrtError, Event, Layout};
use ryft_xla::{Array, ArrayShard};

use crate::arrays::{array_byte_count, convert_byte_order_in_place};
use crate::filesystems::{SHARDS_DIRECTORY_NAME, read_buffer};
use crate::formats::{validate_chunk, write_chunks};
use crate::memory::{Budget, Reservation};
use crate::xla::XlaArrayHandler;
use crate::{
    ArrayCheckpoint, ArrayDescriptor, ArrayFormat, CheckpointError, CheckpointOperationContext, CheckpointPath,
    MultiprocessingOptions, ParameterMetadata, ShardWriter,
};

/// Saves the tiles this process owns and verifies agreement with its peers after preparation and writing.
///
/// For a shared save, the participants agree on the parameters, slice boundaries and available replicas before
/// opening a writer. They check the resulting storage layout before downloading any tiles.
pub(super) fn save(
    directory: &CheckpointPath,
    format: &dyn ArrayFormat,
    parameters: &[(ParameterMetadata, &Array)],
    handler: &XlaArrayHandler,
    multiprocessing: &MultiprocessingOptions,
) -> Result<(), CheckpointError> {
    // Independent processes save to different destinations. Each one owns every output chunk in its own directory.
    let local = MultiprocessingOptions::default();
    let multiprocessing = if multiprocessing.primary_process().is_some() { multiprocessing } else { &local };
    let chunk_byte_size = handler.chunk_byte_size();
    let context = directory.context();
    let recorder = context.recorder();
    let staging = directory.join(SHARDS_DIRECTORY_NAME);

    // Agree on the order of the slices before interpreting any other process's availability flags. A process can
    // own a device without holding an addressable buffer on it, for example after importing a sparse set of shards.
    let mut digest = Sha256::new();
    let threshold = handler.replica_split_threshold();
    digest.update(to_vec(&(format.distributed_write_key(), threshold)).unwrap());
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

    let opened =
        plan.assign(&staging, threshold, multiprocessing.participant_index(), &replicas)
            .and_then(|checkpoint| {
                let writer = format.shard_writer(
                    directory,
                    &checkpoint.arrays,
                    &|index| checkpoint.shard_shape(index),
                    multiprocessing.is_primary(),
                )?;
                Ok((checkpoint, writer))
            });
    let (checkpoint, writer) = multiprocessing.agree(&format!("opened:{staging}"), opened, recorder)?;

    // Even with identical format options, different storage capabilities can change the writer's chunk grid.
    let mut digest = Sha256::new();
    digest.update([u8::from(writer.is_some())]);
    let mut staged = Vec::new();
    for index in 0..checkpoint.arrays.len() {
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

    if multiprocessing.is_shared() {
        let digest = digest.finalize();
        let layouts = multiprocessing.exchange(&format!("layout:{staging}"), &digest, recorder)?;
        if layouts.iter().any(|layout| layout.as_slice() != &digest[..]) {
            return Err(CheckpointError::InvalidArgument {
                message: format!("processes disagree on the shards or storage layout for `{directory}`"),
            });
        }
    }

    // Direct writes need neither a temporary directory nor a rendezvous to make tile files visible to their readers.
    if !staged.is_empty() {
        let result = staging.create_directory().and_then(|()| checkpoint.stage_tiles(handler, &staged));
        multiprocessing.agree(&format!("staged:{staging}"), result, recorder)?;
    }

    // A sequential writer may open a multipart upload during the first call to `write_at`. Leave room for its
    // buffer even when no writer is open yet. Staged tiles already open their file before downloading any bytes.
    let chunk_byte_size = if directory.filesystem().supports_shared_writes() {
        chunk_byte_size
    } else {
        chunk_byte_size.min(Budget::Write.capacity(context) / 2)
    };

    let written = match writer {
        Some(writer) => checkpoint.write_tiles(handler, chunk_byte_size, writer, multiprocessing, context),
        None => format.write_from_checkpoint(directory, &checkpoint, chunk_byte_size, multiprocessing),
    };

    multiprocessing.agree(&format!("written:{staging}"), written, recorder)?;
    if !staged.is_empty() && multiprocessing.is_primary() && staging.exists()? {
        staging.remove()?;
    }

    Ok(())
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
        context: &CheckpointOperationContext,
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
        directory: &CheckpointPath,
        threshold: Option<usize>,
        participant: usize,
        availability: &[Vec<u8>],
    ) -> Result<ShardedCheckpoint<'o>, CheckpointError> {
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

                // The first nonsingleton axis makes each piece contiguous in the original device buffer, even for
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
                    let file = directory.join(format!("{index}-{}-{owner}", parts.len()));
                    let local = replica.local.filter(|_| owner == participant);
                    let block_bytes = replica.block_bytes.min(source.len());
                    parts.push(Tile { file, local, slice, source, block_bytes });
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

/// Describes every array in a shared save. Only staged arrays support [`ArrayCheckpoint::read_bytes`] because direct
/// writes leave no tile files to read.
struct ShardedCheckpoint<'o> {
    /// Descriptors in parameter order, with the same logical offsets as a dense checkpoint.
    arrays: Vec<ArrayDescriptor>,

    /// Maps each array name to its descriptor index and disjoint tiles.
    tiles: HashMap<String, (usize, Vec<Tile<'o>>)>,
}

impl ShardedCheckpoint<'_> {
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
    fn stage_tiles(&self, handler: &XlaArrayHandler, staged: &[usize]) -> Result<(), CheckpointError> {
        for &index in staged {
            let array = &self.arrays[index];
            for tile in &self.tiles[array.name()].1 {
                let Some(shard) = tile.local else { continue };
                let mut file = tile.file.writer()?;
                read_tile(
                    tile.file.context(),
                    handler,
                    shard,
                    array,
                    tile.source.clone(),
                    handler.chunk_byte_size(),
                    |_, bytes| {
                        file.write_all(bytes).map_err(|error| CheckpointError::from_stream_error(&tile.file, error))
                    },
                )?;
                file.finish()?;
            }
        }

        Ok(())
    }

    /// Writes local tiles directly when possible. For staged arrays, assigns whole chunks to processes in round-robin
    /// order and reads this process's chunks from the temporary files. Finishes the writer before reporting success.
    fn write_tiles(
        &self,
        handler: &XlaArrayHandler,
        chunk_byte_size: usize,
        mut writer: Box<dyn ShardWriter>,
        multiprocessing: &MultiprocessingOptions,
        context: &CheckpointOperationContext,
    ) -> Result<(), CheckpointError> {
        let process = multiprocessing.process_index();
        let mut owners = multiprocessing.participants().cycle();
        for (index, array) in self.arrays.iter().enumerate() {
            if writer.chunk_shape(index).is_some_and(|shape| !self.aligned(index, shape)) {
                write_chunks(context, writer.as_mut(), self, index, chunk_byte_size, process, &mut owners)?;
                continue;
            }

            // The writer can allocate its encoding buffers while the current download is still live.
            let limit = Budget::Write.capacity(context).saturating_sub(writer.write_scratch_bytes(index));
            let chunk_byte_size = chunk_byte_size.min(limit);
            let width = ArrayAddressing::element_byte_width_for_data_type(array.data_type());
            for tile in &self.tiles[array.name()].1 {
                let Some(shard) = tile.local else { continue };
                read_tile(
                    context,
                    handler,
                    shard,
                    array,
                    tile.source.clone(),
                    chunk_byte_size,
                    |mut start, mut bytes| {
                        validate_chunk(array.data_type(), bytes)?;

                        // A transfer can span rows of a column shard. At each block boundary, skip the other writers'
                        // columns before resuming in the next row.
                        while !bytes.is_empty() {
                            context.validate_not_canceled()?;
                            let offset = tile.global_offset(array.shape(), width, start);
                            let count = bytes.len().min(tile.block_bytes - start % tile.block_bytes);
                            writer.write_at(index, offset as u64, &bytes[..count])?;
                            bytes = &bytes[count..];
                            start += count;
                        }

                        Ok(())
                    },
                )?;
            }
        }

        writer.finish()
    }
}

impl ArrayCheckpoint for ShardedCheckpoint<'_> {
    #[inline]
    fn arrays(&self) -> &[ArrayDescriptor] {
        &self.arrays
    }

    #[inline]
    fn array(&self, name: &str) -> Option<&ArrayDescriptor> {
        self.tiles.get(name).map(|(index, _)| &self.arrays[*index])
    }

    fn read_bytes(&self, name: &str, byte_range: Range<u64>) -> Result<Vec<u8>, CheckpointError> {
        let (index, tiles) =
            self.tiles.get(name).ok_or_else(|| CheckpointError::UnknownArray { name: name.to_string() })?;
        let array = &self.arrays[*index];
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

            // Under a staging limit, read each span straight into the output so the full reservation is available
            // for the assembled chunk. Otherwise, read a strided tile once and scatter its blocks around the gaps.
            let length = (end - start) as usize;
            let contiguous = length <= tile.block_bytes - start as usize % tile.block_bytes;
            let context = tile.file.context();
            let part = if contiguous || Budget::Staging.capacity(context) != usize::MAX {
                None
            } else {
                // Pair the guard with the tile buffer so it stays accounted for until we copy the last block.
                Some((Budget::Staging.reserve(context, length)?, tile.file.read_range(start..end)?))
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
                    tile.file.read_range_into(local as u64, output)?;
                }
                copied += count;
            }
        }

        Ok(bytes)
    }
}

/// One distinct, non-empty rectangular slice of the global array.
struct Tile<'o> {
    /// Temporary path for this tile's dense row-major, little-endian bytes. Direct writes leave it unused.
    file: CheckpointPath,

    /// Borrowed shard on the owning process, or [`None`] on every other process.
    local: Option<&'o ArrayShard>,

    /// Global bounds of the tile along each dimension.
    slice: Vec<Range<usize>>,

    /// Byte range of this tile in the local replica, before any transfer-size limit.
    source: Range<usize>,

    /// Bytes per contiguous block in the global array (e.g., one row of a column shard).
    block_bytes: usize,
}

impl Tile<'_> {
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
    /// Allocation shared by successive chunks of one tile.
    bytes: Vec<u8>,

    /// Number of bytes in the next transfer, which can be smaller for the last chunk.
    length: usize,

    /// Keeps the DMA mapping alive until the last transfer completes. Backends can decline to map the allocation.
    _mapping: Option<DmaMappedBuffer<'static>>,

    /// Keeps the whole allocation charged until the final write or a failed transfer.
    _reservation: Reservation,
}

impl DownloadBuffer {
    /// Reserves space before allocating, then requests a DMA mapping if the caller supplied a client.
    fn new(
        context: &CheckpointOperationContext,
        path: &str,
        length: usize,
        client: Option<&'static Client<'static>>,
    ) -> Result<Self, CheckpointError> {
        let reservation = Budget::Download.reserve(context, length)?;
        let mut bytes = read_buffer(path, length)?;
        let mapping = client.and_then(|client| {
            // SAFETY: The allocation never grows or moves. PJRT retains the destination until its event completes, and
            // DownloadBuffer drops the mapping before the bytes. The client lives for the entire process.
            unsafe { client.dma_map(bytes.as_mut_ptr().cast(), length) }.ok()
        });
        Ok(Self { bytes, length, _mapping: mapping, _reservation: reservation })
    }

    /// Waits for submission and completion errors before honoring cancellation. The event owns the reservation
    /// until the device has finished with the buffer.
    fn wait(
        context: &CheckpointOperationContext,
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

impl Drop for DownloadBuffer {
    fn drop(&mut self) {
        // PJRT must unmap the allocation before Rust drops `bytes`, the first field.
        drop(self._mapping.take());
    }
}

/// Reads a contiguous interval of one shard in dense logical order. Each call to `consume` receives an offset
/// relative to that interval and the little-endian bytes of one completed copy. Cancellation waits for the
/// outstanding copy before discarding its result.
fn read_tile(
    context: &CheckpointOperationContext,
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
    let chunk_byte_size = chunk_byte_size.min(Budget::Download.limit(context));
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
    let whole = source_range == (0..length) && length <= chunk_byte_size;
    let size = if whole {
        length
    } else {
        // Partial reads copy raw bytes. PJRT converts packed, transposed or padded layouts only on whole-buffer copies,
        // so never force a partial read just to follow an adaptive suggestion.
        let specification = buffer.specification().map_err(|error| CheckpointError::ParameterConversion {
            path: path.to_string(),
            message: error.to_string(),
        })?;

        if specification.layout != layout
            || buffer.on_device_size_in_bytes().map_err(|error| CheckpointError::ParameterConversion {
                path: path.to_string(),
                message: error.to_string(),
            })? != length
        {
            return Err(CheckpointError::ParameterConversion {
                path: path.to_string(),
                message: "partial readback requires dense row-major device storage".to_string(),
            });
        }

        let limit = chunk_byte_size.min(Budget::Download.transfer_limit(context, width));
        source_range.len().min(limit / width * width)
    };

    let client = handler.session().client();
    let client = (handler.pinned_staging() && buffer.is_owned_by(client)).then_some(client);
    let mut destination = DownloadBuffer::new(context, path, size, client)?;
    for start in (source_range.start..source_range.end).step_by(size) {
        context.validate_not_canceled()?;
        destination.length = size.min(source_range.end - start);

        let copy = if whole {
            buffer.copy_to_host_buffer(Some(layout.clone()), destination)
        } else {
            buffer.copy_raw_to_host_buffer(destination, start)
        };

        destination = DownloadBuffer::wait(context, path, copy)?;

        let bytes = destination.as_mut();
        convert_byte_order_in_place(bytes, data_type);
        consume(start - source_range.start, bytes)?;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::mpsc::sync_channel;
    use std::thread;
    use std::time::Duration;

    use pretty_assertions::assert_eq;

    use ryft_core::{
        Array as HostArray, ArrayType, DataType, MeshAxis, MeshAxisType, ParameterPath, Sharding, ShardingDimension,
    };
    use ryft_pjrt::{ClientOptions, CpuClientOptions};
    use ryft_xla::{Platform, Session};

    use crate::formats::tests::TestFormat;
    use crate::xla::tests::with_two_processes;
    use crate::{
        Cancellation, Context, LocalProcessBarrier, MemoryLimits, ParameterizedHandler, PublicationMode, SaveOptions,
    };

    #[cfg(all(feature = "safetensors", feature = "object-store"))]
    use crate::SafetensorsFormat;
    #[cfg(feature = "zarr")]
    use crate::ZarrFormat;
    #[cfg(all(feature = "safetensors", feature = "object-store"))]
    use crate::filesystems::objects::tests::test_object_store_root;

    use super::*;

    /// Selects two nonconsecutive process indices so dense participant positions differ from global process IDs.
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
    fn test_save() {
        let session = Session::builder().platform(Platform::Cpu).build().unwrap();
        let mesh = session.mesh([MeshAxis::new("x", 1, MeshAxisType::Explicit).unwrap()]).unwrap();
        let matrix = ArrayType::new_static(DataType::U8, [5, 2]);
        let values = (0u8..10).collect::<Vec<_>>();
        let arrays = vec![Array::from_host_buffer(&session, matrix, mesh.clone(), None, &values).unwrap()];
        let barrier = Arc::new(LocalProcessBarrier::new(2));
        let temporary = tempfile::tempdir().unwrap();
        let root = CheckpointPath::from(temporary.path());
        let run = |index, threshold, path: &CheckpointPath, state: &Vec<Array>| {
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
        let local = CheckpointPath::from(temporary.path());
        let remote = CheckpointPath::new(test_object_store_root().filesystem().clone(), temporary.path());
        let run = |index, directory: &CheckpointPath| {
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
        let root = CheckpointPath::from(temporary.path());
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
            let path = CheckpointPath::from(temporary.path()).join(format!("rows-{rows}"));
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
        let checkpoint = plan.assign(&CheckpointPath::local("tiles"), Some(8), 2, &availability).unwrap();
        let tiles = &checkpoint.tiles["weights"].1;

        // The file names encode array, tile and owner. Process 1 gets the first half of the middle slice because
        // process 0 already owns the first slice.
        let files = tiles.iter().map(|tile| tile.file.file_name().unwrap()).collect::<Vec<_>>();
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
                    file: CheckpointPath::local("tile"),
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
            file: CheckpointPath::local("tile"),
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
    fn test_tile_offsets() {
        let array = ArrayDescriptor::new("weights", DataType::U16, [2, 3, 4], 0..48);
        let tile = Tile {
            file: CheckpointPath::local("tile"),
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
        let context = CheckpointOperationContext::from(MemoryLimits::new().with_transfer_bytes(8));

        // The same allocation must remain usable even if the CPU plugin declines DMA registration.
        let buffer = DownloadBuffer::new(&context, "weights", 4, Some(client)).unwrap();
        let (copy, completion) = client.event(buffer).unwrap();
        let other = DownloadBuffer::new(&context, "weights", 4, None).unwrap();
        let (failed, failure) = client.event(other).unwrap();

        // Cancellation while both copies are pending must preserve a device error and discard a successful result.
        assert_eq!(context.cancel(), Cancellation::Requested);
        assert_eq!(Budget::Download.limit(&context), 0);
        let error = PjrtError::internal("copy failed");
        failure.set(Some(error.clone())).unwrap();
        assert_eq!(
            DownloadBuffer::wait(&context, "weights", Ok(failed)).map(|_| ()),
            Err(CheckpointError::ParameterConversion { path: "weights".to_string(), message: error.to_string() }),
        );
        assert_eq!(Budget::Download.limit(&context), 4);
        completion.set(None).unwrap();
        assert_eq!(DownloadBuffer::wait(&context, "weights", Ok(copy)).map(|_| ()), Err(CheckpointError::Canceled));
        assert_eq!(Budget::Download.limit(&context), 8);
    }

    #[test]
    fn test_read_tile() {
        let session = Session::builder().platform(Platform::Cpu).build().unwrap();
        let mesh = session.mesh([MeshAxis::new("x", 1, MeshAxisType::Explicit).unwrap()]).unwrap();
        let handler = XlaArrayHandler::new(&session, mesh.clone()).with_pinned_staging(true);
        let context = CheckpointOperationContext::from(MemoryLimits::new().with_transfer_bytes(3));
        let vector = ArrayType::new_static(DataType::U8, [9]);
        let values = (0u8..9).collect::<Vec<_>>();
        let array = Array::from_host_buffer(&session, vector, mesh, None, &values).unwrap();
        let descriptor = ArrayDescriptor::new("weights", DataType::U8, [9], 0..9);

        // Reuse one allocation over three transfers, including a shorter final copy. Offsets are relative to the
        // assigned range, so the writer sees seven bytes starting at zero.
        let mut allocation = None;
        let mut chunks = Vec::new();
        read_tile(&context, &handler, &array.shards()[0], &descriptor, 1..8, 9, |offset, bytes| {
            assert_eq!(Budget::Download.limit(&context), 0);
            assert_eq!(*allocation.get_or_insert(bytes.as_ptr()), bytes.as_ptr());
            chunks.push((offset, bytes.to_vec()));
            Ok(())
        })
        .unwrap();
        assert_eq!(chunks, vec![(0, vec![1, 2, 3]), (3, vec![4, 5, 6]), (6, vec![7])]);
        assert_eq!(Budget::Download.limit(&context), 3);
    }
}
