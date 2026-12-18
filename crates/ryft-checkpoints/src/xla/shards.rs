//! Save an array in bounded transfers from the local devices on one or more processes.
//!
//! [`XlaArrayHandler`](super::XlaArrayHandler) uses the global shard descriptors to assign each distinct slice of an
//! array (a tile) to one process. Replicas therefore contribute only one copy. An independent save needs a local copy
//! of every tile. A shared save can use a different process for each tile.
//!
//! Consider a matrix split by columns. With [shared writes](crate::FileSystem::supports_shared_writes), each owner can
//! write its part of every row directly to the final file. A sequential [`ShardWriter`] can also write directly if each
//! tile covers whole storage chunks. If a chunk needs columns from two owners, all owners stage their tiles for that
//! matrix on shared storage. The writers can then read those files as a single row-major [`ArrayCheckpoint`] and
//! assemble each chunk on one process.
//!
//! Before writing the final array bytes, the processes check that they agree on the assignments and storage layout.
//! After writing, they check that every writer finished. Only then can the primary remove temporary files and the save
//! proceed to publication.

use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::ops::Range;

use sha2::{Digest, Sha256};

use ryft_core::ArrayAddressing;
use ryft_pjrt::{Event, Layout};
use ryft_xla::{Array, ArrayShard};

use crate::arrays::{array_byte_count, convert_byte_order};
use crate::filesystems::read_buffer;
use crate::formats::{validate_chunk, write_chunks};
use crate::memory::Budget;
use crate::{
    ArrayCheckpoint, ArrayDescriptor, ArrayFormat, CheckpointError, CheckpointOperationContext, CheckpointPath,
    MultiprocessingOptions, ParameterMetadata, ShardWriter,
};

/// Saves the tiles this process owns and verifies agreement with its peers after preparation and writing.
///
/// For a shared save, the digest covers the primary, format settings, parameter metadata, tile owners and writing
/// strategy. It excludes local device buffers and transfer sizes.
pub(super) fn save(
    directory: &CheckpointPath,
    format: &dyn ArrayFormat,
    parameters: &[(ParameterMetadata, &Array)],
    chunk_byte_size: usize,
    multiprocessing: &MultiprocessingOptions,
) -> Result<(), CheckpointError> {
    // Independent processes save to different destinations. Each one owns every output chunk in its own directory.
    let local = MultiprocessingOptions::default().with_operation_context(directory.operation_context());
    let multiprocessing = if multiprocessing.is_shared() { multiprocessing } else { &local };
    let staging = directory.join("_shards");

    let mut digest = Sha256::new();
    digest.update((multiprocessing.primary_process().unwrap() as u64).to_le_bytes());
    digest.update(format.distributed_write_key());

    let prepared = ShardedCheckpoint::new(&staging, parameters, chunk_byte_size, multiprocessing, &mut digest)
        .and_then(|checkpoint| {
            let writer = format.shard_writer(
                directory,
                &checkpoint.arrays,
                &|index| checkpoint.shard_shape(index),
                multiprocessing.is_primary(),
            )?;
            digest.update([u8::from(writer.is_some())]);
            checkpoint.stage_tiles(chunk_byte_size, writer.as_deref(), &mut digest)?;
            Ok((checkpoint, writer))
        });

    let (checkpoint, writer) = multiprocessing.agree(&format!("prepared:{staging}"), prepared)?;
    if multiprocessing.is_shared() {
        let digest = digest.finalize();
        let layouts = multiprocessing.exchange(&format!("layout:{staging}"), &digest)?;
        if layouts.iter().any(|layout| layout.as_slice() != &digest[..]) {
            return Err(CheckpointError::InvalidArgument {
                message: format!("processes disagree on the shards or storage layout for `{directory}`"),
            });
        }
    }

    // A sequential writer may open a multipart upload during the first call to `write_at`. Leave room for its
    // buffer even when no writer is open yet. Staged tiles already open their file before downloading any bytes.
    let chunk_byte_size = if directory.filesystem().supports_shared_writes() {
        chunk_byte_size
    } else {
        chunk_byte_size.min(Budget::Write.capacity(directory.operation_context()) / 2)
    };

    let written = match writer {
        Some(writer) => checkpoint.write_tiles(chunk_byte_size, writer, multiprocessing),
        None => format.write_from_checkpoint(directory, &checkpoint, chunk_byte_size, multiprocessing),
    };

    multiprocessing.agree(&format!("written:{staging}"), written)?;
    if multiprocessing.is_primary() && staging.exists()? {
        staging.remove()?;
    }

    Ok(())
}

/// Describes every array in a shared save. Only staged arrays support [`ArrayCheckpoint::read_bytes`] because direct
/// writes leave no tile files to read.
struct ShardedCheckpoint<'o> {
    /// Descriptors in parameter order, with the same logical offsets as a dense checkpoint.
    arrays: Vec<ArrayDescriptor>,

    /// Maps each array name to its descriptor index and disjoint tiles.
    tiles: HashMap<String, (usize, Vec<Tile<'o>>)>,
}

impl<'o> ShardedCheckpoint<'o> {
    /// Derives the same tile assignments on every process and borrows one local shard for each tile this process owns.
    /// Fails if the runtime and save disagree on process identity or a tile has no usable local copy on its owner.
    /// Replicas of a slice must represent the same value.
    fn new(
        directory: &CheckpointPath,
        parameters: &[(ParameterMetadata, &'o Array)],
        chunk_byte_size: usize,
        multiprocessing: &MultiprocessingOptions,
        digest: &mut Sha256,
    ) -> Result<Self, CheckpointError> {
        directory.create_directory()?;
        let process = multiprocessing.process_index();
        let mut arrays = Vec::with_capacity(parameters.len());
        let mut tiles = HashMap::with_capacity(parameters.len());
        let mut offset = 0u64;
        for (index, (metadata, array)) in parameters.iter().enumerate() {
            let name = metadata.path().to_string();
            directory.operation_context().check_cancellation()?;
            if multiprocessing.is_shared()
                && let Some(runtime) = array.session().distributed_runtime()
                && (runtime.process_index() != process || runtime.process_count() != multiprocessing.process_count())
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
            digest.update(serde_json::to_vec(metadata).unwrap());

            // A failed producer invalidates the save even if this process only holds empty shards or replicas it will
            // skip. Wait for the execution and local buffers before filtering shards.
            array.block_until_ready().map_err(|error| CheckpointError::ParameterConversion {
                path: name.clone(),
                message: error.to_string(),
            })?;

            let mut seen = HashSet::new();
            let mut parts = Vec::new();
            for shard in array.shards() {
                if shard.slice().iter().any(Range::is_empty) || !seen.insert(shard.slice()) {
                    continue;
                }

                // Every process sees the same first replica in mesh order unless each chose its own devices.
                // In that case only the primary supplies the value.
                let owner = if !multiprocessing.is_shared() || array.is_locally_assigned() {
                    multiprocessing.primary_process().unwrap()
                } else {
                    shard.device().process_index()
                };

                if owner >= multiprocessing.process_count() {
                    return Err(CheckpointError::ParameterConversion {
                        path: name,
                        message: format!("shard owner {owner} is not a participating process"),
                    });
                }

                digest.update(serde_json::to_vec(&(owner, shard.slice())).unwrap());

                let file = directory.join(format!("{index}-{}-{owner}", parts.len()));
                let (_, block) = shard.descriptor().contiguous_inner_block(&shape).map_err(|error| {
                    CheckpointError::ParameterConversion { path: name.clone(), message: error.to_string() }
                })?;

                let local = if owner != process {
                    None
                } else if shard.is_addressable() {
                    Some(shard)
                } else {
                    let replica = array.addressable_shards().find(|local| local.slice() == shard.slice());
                    Some(replica.ok_or_else(|| CheckpointError::ParameterConversion {
                        path: name.clone(),
                        message: format!("no local copy of shard {}", shard.index()),
                    })?)
                };

                parts.push(Tile { file, local, slice: shard.slice(), block_bytes: block * width });
            }

            tiles.insert(name, (index, parts));
        }

        Ok(Self { arrays, tiles })
    }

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

    /// Returns whether each chunk of `shape` belongs to a single tile. Tiles partition the array, so each internal end
    /// is also a start. The outer edge can truncate a chunk.
    fn aligned(&self, index: usize, shape: &[usize]) -> bool {
        let array = &self.arrays[index];
        self.tiles[array.name()]
            .1
            .iter()
            .all(|tile| tile.slice.iter().zip(shape).all(|(range, &size)| range.start.is_multiple_of(size)))
    }

    /// Writes one dense temporary file per local tile for arrays that require staging. Without a [`ShardWriter`],
    /// all arrays need staging. With one, stage an entire array if even one chunk crosses a tile boundary.
    fn stage_tiles(
        &self,
        chunk_byte_size: usize,
        writer: Option<&dyn ShardWriter>,
        digest: &mut Sha256,
    ) -> Result<(), CheckpointError> {
        for (index, array) in self.arrays.iter().enumerate() {
            if let Some(writer) = writer {
                let Some(shape) = writer.chunk_shape(index) else { continue };
                digest.update((index as u64).to_le_bytes());
                for &extent in shape {
                    digest.update((extent as u64).to_le_bytes());
                }
                if self.aligned(index, shape) {
                    continue;
                }
            }

            for tile in &self.tiles[array.name()].1 {
                let Some(shard) = tile.local else { continue };
                let mut file = tile.file.writer()?;
                read_tile(tile.file.operation_context(), shard, array, chunk_byte_size, |_, bytes| {
                    file.write_all(bytes).map_err(|error| CheckpointError::from_stream_error(&tile.file, error))
                })?;
                file.finish()?;
            }
        }

        Ok(())
    }

    /// Writes local tiles directly when possible. For staged arrays, assigns whole chunks to processes in round-robin
    /// order and reads this process's chunks from the temporary files. Finishes the writer before reporting success.
    fn write_tiles(
        &self,
        chunk_byte_size: usize,
        mut writer: Box<dyn ShardWriter>,
        multiprocessing: &MultiprocessingOptions,
    ) -> Result<(), CheckpointError> {
        let context = multiprocessing.operation_context();
        let process = multiprocessing.process_index();
        let mut owners = (0..multiprocessing.process_count()).cycle();
        for (index, array) in self.arrays.iter().enumerate() {
            if writer.chunk_shape(index).is_some_and(|shape| !self.aligned(index, shape)) {
                write_chunks(context, writer.as_mut(), self, index, chunk_byte_size, process, &mut owners)?;
                continue;
            }

            let width = ArrayAddressing::element_byte_width_for_data_type(array.data_type());
            for tile in &self.tiles[array.name()].1 {
                let Some(shard) = tile.local else { continue };
                read_tile(context, shard, array, chunk_byte_size, |mut start, mut bytes| {
                    validate_chunk(array.data_type(), bytes)?;

                    // One transfer can include several rows of a column shard. At each block boundary, skip the columns
                    // owned by other writers before resuming in the next row.
                    while !bytes.is_empty() {
                        context.check_cancellation()?;
                        let offset = tile.global_offset(array.shape(), width, start);
                        let count = bytes.len().min(tile.block_bytes - start % tile.block_bytes);
                        writer.write_at(index, offset as u64, &bytes[..count])?;
                        bytes = &bytes[count..];
                        start += count;
                    }

                    Ok(())
                })?;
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
            // for the assembled chunk. Otherwise read a strided tile once and scatter its blocks around the gaps.
            let length = (end - start) as usize;
            let contiguous = length <= tile.block_bytes - start as usize % tile.block_bytes;
            let context = tile.file.operation_context();
            let part = if contiguous || Budget::Staging.capacity(context) != usize::MAX {
                None
            } else {
                // Pair the guard with the tile buffer so it stays accounted for until we copy the last block.
                Some((Budget::Staging.reserve(context, length)?, tile.file.read_range(start..end)?))
            };

            let mut copied = 0;
            while copied < length {
                context.check_cancellation()?;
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
    slice: &'o [Range<usize>],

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
        for (&extent, range) in array.shape().iter().zip(self.slice) {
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
        for (&extent, range) in shape.iter().zip(self.slice).rev() {
            global += (range.start + element % range.len()) * stride;
            element /= range.len();
            stride *= extent;
        }
        global
    }
}

/// Reads one tile in dense logical order and calls `consume` with each tile-relative byte offset and its little-endian
/// bytes. Each copy finishes before `consume` runs. A transfer error, an unexpected byte count or an error from
/// `consume` stops the read before the next copy.
fn read_tile(
    context: &CheckpointOperationContext,
    shard: &ArrayShard,
    array: &ArrayDescriptor,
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

    let mut write = |start: usize, bytes: Vec<u8>, expected: usize| -> Result<(), CheckpointError> {
        if bytes.len() != expected {
            return Err(CheckpointError::ParameterConversion {
                path: path.to_string(),
                message: format!("expected {expected} bytes from the device, got {}", bytes.len()),
            });
        }
        consume(start, &convert_byte_order(bytes, data_type))
    };

    if length <= chunk_byte_size {
        // Keep the whole shard in the download budget until the writer has consumed its host copy.
        let _reservation = Budget::Download.reserve(context, length)?;

        let bytes = shard.copy_to_host_bytes().map_err(|error| CheckpointError::ParameterConversion {
            path: path.to_string(),
            message: error.to_string(),
        })?;

        write(0, bytes, length)?;
    } else {
        // Partial reads copy raw bytes. PJRT converts packed, transposed or padded layouts only on whole-buffer copies,
        // so check both the dimension order and the allocation size before reading any part of this tile.
        let buffer = shard.buffer().ok_or_else(|| CheckpointError::ParameterConversion {
            path: path.to_string(),
            message: "missing device buffer".to_string(),
        })?;

        let specification = buffer.specification().map_err(|error| CheckpointError::ParameterConversion {
            path: path.to_string(),
            message: error.to_string(),
        })?;

        if specification.layout != Layout::dense_major_to_minor(shape.rank())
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

        let step = chunk_byte_size / width * width;
        for start in (0..length).step_by(step) {
            let count = step.min(length - start);

            // Hold only this chunk's bytes through the copy and write. Release them before the next download.
            let _reservation = Budget::Download.reserve(context, count)?;

            let bytes = buffer.copy_raw_to_host(start, count).and_then(Event::r#await).map_err(|error| {
                CheckpointError::ParameterConversion { path: path.to_string(), message: error.to_string() }
            })?;
            write(start, bytes, count)?;
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use ryft_core::DataType;

    use super::*;

    #[test]
    fn test_sharded_checkpoint_shard_shape() {
        let shape = |slices: &[[Range<usize>; 2]]| {
            let tiles = slices
                .iter()
                .map(|slice| Tile {
                    file: CheckpointPath::local("tile"),
                    local: None,
                    slice,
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
    fn test_tile_offsets() {
        let array = ArrayDescriptor::new("weights", DataType::U16, [2, 3, 4], 0..48);
        let tile =
            Tile { file: CheckpointPath::local("tile"), local: None, slice: &[0..2, 1..3, 1..3], block_bytes: 4 };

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
}
