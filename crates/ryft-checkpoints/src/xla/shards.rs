//! Each process derives the same disjoint tiles from the global shard descriptors. A shared writer can put each tile
//! directly into the final files. A sequential writer can do so when each tile spans whole chunks. For other arrays the
//! processes stage their tiles and read them as a single logical [`Checkpoint`].

use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::ops::Range;

use ryft_core::{ArrayAddressing, DataType};
use ryft_pjrt::{Event, Layout};
use ryft_xla::{Array, ArrayShard};
use sha2::{Digest, Sha256};

use crate::arrays::{array_byte_count, convert_byte_order};
use crate::filesystems::read_buffer;
use crate::formats::{validate_chunk, write_chunks};
use crate::{
    ArrayDescriptor, ArrayFormat, Checkpoint, CheckpointError, CheckpointPath, MultiprocessingOptions,
    ParameterMetadata, ShardWriter,
};

use super::conversion_error;

// TODO(eaplatanios): Review this module.

/// Agrees on ownership before writing disjoint ranges, then waits for every writer before publication.
pub(super) fn save(
    directory: &CheckpointPath,
    format: &dyn ArrayFormat,
    parameters: &[(ParameterMetadata, &Array)],
    chunk_byte_size: usize,
    multiprocessing: &MultiprocessingOptions,
) -> Result<(), CheckpointError> {
    if multiprocessing.primary_process().is_none() || multiprocessing.barrier().is_none() {
        return Err(CheckpointError::InvalidArgument {
            message: "saving distributed shards requires a shared primary process and a barrier".to_string(),
        });
    }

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
            checkpoint.stage_tiles(parameters, chunk_byte_size, writer.as_deref(), &mut digest)?;
            Ok((checkpoint, writer))
        });
    let agreement = digest.finalize().iter().map(|byte| format!("{byte:02x}")).collect::<String>();
    let (checkpoint, writer) = complete(&staging, "prepared", &agreement, multiprocessing, prepared)?;

    let written = match writer {
        Some(writer) => checkpoint.write_tiles(parameters, chunk_byte_size, writer, multiprocessing),
        None => format.write_from_checkpoint(directory, &checkpoint, chunk_byte_size, multiprocessing),
    };
    complete(&staging, "written", &agreement, multiprocessing, written)?;

    // All peers must finish checking the last set of markers before the primary removes them.
    multiprocessing.synchronize(&format!("shards_complete:{directory}"))?;
    if multiprocessing.is_primary() {
        staging.remove()?;
    }
    Ok(())
}

/// Logical arrays and their tiles in checkpoint order. Staged tiles can be read from temporary files.
struct ShardedCheckpoint<'o> {
    /// Descriptors in parameter order, with the same logical offsets as a dense checkpoint.
    arrays: Vec<ArrayDescriptor>,

    /// Index of each descriptor and its disjoint tiles.
    tiles: HashMap<String, (usize, Vec<Tile<'o>>)>,
}

impl<'o> ShardedCheckpoint<'o> {
    /// Derives all tile locations and selects one local replica of every tile assigned to this process.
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
            let path = metadata.path();
            let name = path.to_string();
            if let Some(runtime) = array.session().distributed_runtime()
                && (runtime.process_index() != process || runtime.process_count() != multiprocessing.process_count())
            {
                return Err(conversion_error(path, "the saving processes must match the distributed XLA runtime"));
            }

            let data_type = array.data_type();
            let width = ArrayAddressing::element_byte_width_for_data_type(data_type);
            if width == 0 || width > chunk_byte_size {
                return Err(conversion_error(
                    path,
                    format!("cannot store `{data_type}` in {chunk_byte_size}-byte chunks"),
                ));
            }
            if !array.sharding().holds_one_value_per_slice() {
                return Err(conversion_error(path, "distributed saving requires a single value per slice"));
            }

            let shape = array.shape();
            let length = array.size_in_bytes().map_err(|error| conversion_error(path, error))?;
            let end = offset
                .checked_add(length as u64)
                .ok_or_else(|| conversion_error(path, "checkpoint size overflows"))?;
            arrays.push(ArrayDescriptor::new(&name, data_type, shape.as_slice(), offset..end));
            offset = end;
            digest.update(serde_json::to_vec(metadata).unwrap());

            // Wait for the entire producer, including empty shards and replicas that this process will not write.
            array.block_until_ready().map_err(|error| conversion_error(path, error))?;
            let mut seen = HashSet::new();
            let mut parts = Vec::new();
            for shard in array.shards() {
                if shard.slice().iter().any(Range::is_empty) || !seen.insert(shard.slice()) {
                    continue;
                }

                // The first device in mesh order owns a replicated tile. Locally assigned values have no common device
                // assignment, so the primary supplies them.
                let owner = if array.is_locally_assigned() {
                    multiprocessing.primary_process().unwrap()
                } else {
                    shard.device().process_index()
                };
                if owner >= multiprocessing.process_count() {
                    return Err(conversion_error(path, format!("shard owner {owner} is not a participating process")));
                }
                digest.update(serde_json::to_vec(&(owner, shard.slice())).unwrap());

                let file = directory.join(format!("{index}-{}-{owner}", parts.len()));
                let (_, block) =
                    shard.descriptor().contiguous_inner_block(&shape).map_err(|error| conversion_error(path, error))?;
                let local = if owner != process {
                    None
                } else if shard.is_addressable() {
                    Some(shard)
                } else {
                    Some(array.addressable_shards().find(|local| local.slice() == shard.slice()).ok_or_else(|| {
                        conversion_error(
                            path,
                            format!("process {process} has no local copy of shard {}", shard.index()),
                        )
                    })?)
                };
                parts.push(Tile { file, local, slice: shard.slice(), block_bytes: block * width });
            }
            tiles.insert(name, (index, parts));
        }
        Ok(Self { arrays, tiles })
    }

    /// The tile at the origin determines the only regular grid that can hold one tile per chunk. Verify the remaining
    /// tiles in mesh order, allowing shorter extents at the edges without subdividing irregular tiles.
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

    /// Tiles partition the array, so checking every start also checks the ends except at the array boundary.
    fn aligned(&self, index: usize, shape: &[usize]) -> bool {
        let array = &self.arrays[index];
        self.tiles[array.name()]
            .1
            .iter()
            .all(|tile| tile.slice.iter().zip(shape).all(|(range, &size)| range.start.is_multiple_of(size)))
    }

    /// Stages only arrays that cannot be written directly. A staged file holds one tile in dense logical order.
    fn stage_tiles(
        &self,
        parameters: &[(ParameterMetadata, &Array)],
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
                read_tile(shard, &parameters[index].0, array.data_type(), chunk_byte_size, |_, bytes| {
                    file.write_all(bytes).map_err(|error| CheckpointError::from_io_error(tile.file.path(), error))
                })?;
                file.finish()?;
            }
        }
        Ok(())
    }

    /// Streams local tiles to their final ranges and distributes the chunks of staged arrays among the processes.
    fn write_tiles(
        &self,
        parameters: &[(ParameterMetadata, &Array)],
        chunk_byte_size: usize,
        mut writer: Box<dyn ShardWriter>,
        multiprocessing: &MultiprocessingOptions,
    ) -> Result<(), CheckpointError> {
        let process = multiprocessing.process_index();
        let mut owners = (0..multiprocessing.process_count()).cycle();
        for (index, array) in self.arrays.iter().enumerate() {
            if writer.chunk_shape(index).is_some_and(|shape| !self.aligned(index, shape)) {
                write_chunks(writer.as_mut(), self, index, chunk_byte_size, process, &mut owners)?;
                continue;
            }

            let width = ArrayAddressing::element_byte_width_for_data_type(array.data_type());
            for tile in &self.tiles[array.name()].1 {
                let Some(shard) = tile.local else { continue };
                read_tile(shard, &parameters[index].0, array.data_type(), chunk_byte_size, |mut start, mut bytes| {
                    validate_chunk(array.data_type(), bytes)?;
                    while !bytes.is_empty() {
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

impl Checkpoint for ShardedCheckpoint<'_> {
    fn arrays(&self) -> &[ArrayDescriptor] {
        &self.arrays
    }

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

        // Filtering any row-major interval to one tile preserves its order. Read the corresponding interval of each
        // intersecting tile once, even when the requested bytes span many rows of a column-sharded matrix.
        for tile in tiles {
            let start = tile.local_offset(array, byte_range.start);
            let end = tile.local_offset(array, byte_range.end);
            if start == end {
                continue;
            }

            // A contiguous range (e.g., a row shard) can go straight into the output buffer.
            let count = (end - start) as usize;
            if count <= tile.block_bytes - start as usize % tile.block_bytes {
                let offset = tile.global_offset(array.shape(), width, start as usize) - byte_range.start as usize;
                tile.file.read_range_into(start, &mut bytes[offset..offset + count])?;
                continue;
            }

            let part = tile.file.read_range(start..end)?;
            let mut copied = 0;
            while copied < part.len() {
                let local = start as usize + copied;
                let offset = tile.global_offset(array.shape(), width, local) - byte_range.start as usize;
                let count = (part.len() - copied).min(tile.block_bytes - local % tile.block_bytes);
                bytes[offset..offset + count].copy_from_slice(&part[copied..copied + count]);
                copied += count;
            }
        }
        Ok(bytes)
    }
}

/// One distinct, nonempty rectangular slice of the global array.
struct Tile<'o> {
    /// Dense row-major bytes, in little-endian order.
    file: CheckpointPath,

    /// Selected device buffer on the owning process.
    local: Option<&'o ArrayShard>,

    /// Global bounds of the tile along each dimension.
    slice: &'o [Range<usize>],

    /// Number of consecutive bytes that stay contiguous in the global array.
    block_bytes: usize,
}

impl Tile<'_> {
    /// Counts tile bytes before a global byte boundary. Once a coordinate falls outside the slice, the corresponding
    /// outer index contributes either all or none of the remaining inner dimensions.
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

    /// Translates a tile byte offset into the corresponding offset in the global array.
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

/// Every participant reaches the barrier even after a local error. A missing marker or a different assignment of tiles
/// prevents every process from proceeding, including the one that would publish the checkpoint.
fn complete<T>(
    directory: &CheckpointPath,
    phase: &str,
    agreement: &str,
    multiprocessing: &MultiprocessingOptions,
    result: Result<T, CheckpointError>,
) -> Result<T, CheckpointError> {
    let markers = directory.join(phase);
    let result = result.and_then(|value| {
        markers.create_directory()?;
        let marker = markers.join(format!("{}-{agreement}", multiprocessing.process_index()));
        if let Err(error) = marker.write(&[]) {
            // A failed flush can still leave a visible file that peers would interpret as success.
            let cleanup = marker.exists().and_then(|exists| if exists { marker.remove() } else { Ok(()) });
            return Err(error.with_recovery(cleanup));
        }
        Ok(value)
    });

    multiprocessing.synchronize(&format!("{phase}:{directory}"))?;
    let value = result?;
    let entries = markers.list()?;
    if entries.len() != multiprocessing.process_count() || entries.iter().any(|entry| !entry.ends_with(agreement)) {
        return Err(CheckpointError::InvalidArgument {
            message: format!("processes did not complete `{phase}` with the same shards and layout for `{directory}`"),
        });
    }
    Ok(value)
}

/// Copies a tile in dense logical order, converting each chunk to the checkpoint byte order.
fn read_tile(
    shard: &ArrayShard,
    metadata: &ParameterMetadata,
    data_type: DataType,
    chunk_byte_size: usize,
    mut consume: impl FnMut(usize, &[u8]) -> Result<(), CheckpointError>,
) -> Result<(), CheckpointError> {
    let path = metadata.path();
    let shape = shard.shape();
    let width = ArrayAddressing::element_byte_width_for_data_type(data_type);
    let length = array_byte_count(data_type, shape.as_slice())
        .and_then(|count| usize::try_from(count).ok())
        .ok_or_else(|| conversion_error(path, "shard byte count overflows"))?;
    let mut write = |start: usize, bytes: Vec<u8>, expected: usize| -> Result<(), CheckpointError> {
        if bytes.len() != expected {
            return Err(conversion_error(
                path,
                format!("expected {expected} bytes from the device, got {}", bytes.len()),
            ));
        }
        consume(start, &convert_byte_order(bytes, data_type))
    };

    if length <= chunk_byte_size {
        write(0, shard.copy_to_host_bytes().map_err(|error| conversion_error(path, error))?, length)?;
    } else {
        // A partial read copies raw bytes. A packed, transposed or padded buffer needs a layout conversion that PJRT
        // only provides for whole-buffer copies.
        let buffer = shard.buffer().ok_or_else(|| conversion_error(path, "missing device buffer"))?;
        let specification = buffer.specification().map_err(|error| conversion_error(path, error))?;
        if specification.layout != Layout::dense_major_to_minor(shape.rank())
            || buffer.on_device_size_in_bytes().map_err(|error| conversion_error(path, error))? != length
        {
            return Err(conversion_error(path, "partial readback requires dense row-major device storage"));
        }

        let step = chunk_byte_size / width * width;
        for start in (0..length).step_by(step) {
            let count = step.min(length - start);
            let bytes = buffer
                .copy_raw_to_host(start, count)
                .and_then(Event::r#await)
                .map_err(|error| conversion_error(path, error))?;
            write(start, bytes, count)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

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
