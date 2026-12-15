//! Distributed saves stage one dense file per distinct tile. Each process derives the same file names and slices
//! from the global shard descriptors. The format then reads the staged files as a single logical [`Checkpoint`],
//! so the published arrays have no dependency on the mesh that wrote them.

use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::ops::Range;

use ryft_core::{ArrayAddressing, DataType};
use ryft_xla::{Array, ArrayShard};
use sha2::{Digest, Sha256};

use crate::arrays::{array_byte_count, convert_byte_order};
use crate::filesystems::read_buffer;
use crate::{
    ArrayDescriptor, ArrayFormat, Checkpoint, CheckpointError, CheckpointPath, LeafMetadata, MultiprocessingOptions,
};

use super::leaf_error;

/// Stages the local tiles, streams the final files and removes the temporary tiles before publication.
pub(super) fn save(
    directory: &CheckpointPath,
    format: &dyn ArrayFormat,
    leaves: &[(LeafMetadata, &Array)],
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
    let staged = StagedCheckpoint::write(&staging, leaves, chunk_byte_size, multiprocessing, &mut digest);
    let agreement = digest.finalize().iter().map(|byte| format!("{byte:02x}")).collect::<String>();
    let checkpoint = complete(&staging, "staged", &agreement, multiprocessing, staged)?;

    let written = format.write_from_checkpoint(directory, &checkpoint, chunk_byte_size, multiprocessing);
    complete(&staging, "written", &agreement, multiprocessing, written)?;

    // All peers must finish checking the last set of markers before the primary removes them.
    multiprocessing.synchronize(&format!("shards_complete:{directory}"))?;
    if multiprocessing.is_primary() {
        staging.remove()?;
    }
    Ok(())
}

/// Logical arrays assembled on demand from the files that the processes wrote.
struct StagedCheckpoint<'o> {
    /// Descriptors in parameter order, with the same logical offsets as a dense checkpoint.
    arrays: Vec<ArrayDescriptor>,

    /// Index of each descriptor and its disjoint tiles.
    tiles: HashMap<String, (usize, Vec<Tile<'o>>)>,
}

impl<'o> StagedCheckpoint<'o> {
    /// Derives all tile locations, but copies only tiles assigned to this process.
    fn write(
        directory: &CheckpointPath,
        leaves: &[(LeafMetadata, &'o Array)],
        chunk_byte_size: usize,
        multiprocessing: &MultiprocessingOptions,
        digest: &mut Sha256,
    ) -> Result<Self, CheckpointError> {
        directory.create_directory()?;
        let process = multiprocessing.process_index();
        let mut arrays = Vec::with_capacity(leaves.len());
        let mut tiles = HashMap::with_capacity(leaves.len());
        let mut offset = 0u64;
        for (index, (metadata, array)) in leaves.iter().enumerate() {
            let path = metadata.path();
            let name = path.to_string();
            if let Some(runtime) = array.session().distributed_runtime()
                && (runtime.process_index() != process || runtime.process_count() != multiprocessing.process_count())
            {
                return Err(leaf_error(path, "the saving processes must match the distributed XLA runtime"));
            }

            let data_type = array.data_type();
            let width = ArrayAddressing::element_byte_width_for_data_type(data_type);
            if width == 0 || width > chunk_byte_size {
                return Err(leaf_error(path, format!("cannot store `{data_type}` in {chunk_byte_size}-byte chunks")));
            }
            if !array.sharding().holds_one_value_per_slice() {
                return Err(leaf_error(path, "distributed saving requires a single value per slice"));
            }

            let shape = array.shape();
            let length = array.size_in_bytes().map_err(|error| leaf_error(path, error))?;
            let end = offset.checked_add(length as u64).ok_or_else(|| leaf_error(path, "checkpoint size overflows"))?;
            arrays.push(ArrayDescriptor::new(&name, data_type, shape.as_slice(), offset..end));
            offset = end;
            digest.update(serde_json::to_vec(metadata).unwrap());

            // Wait for the entire producer, including empty shards and replicas that this process will not write.
            array.block_until_ready().map_err(|error| leaf_error(path, error))?;
            let mut seen = HashSet::new();
            let mut parts = Vec::new();
            for shard in array.shards() {
                if shard.slice().iter().any(Range::is_empty) || !seen.insert(shard.slice()) {
                    continue;
                }

                // The first device in mesh order owns a replicated tile. Locally assigned values have no common
                // device assignment, so the primary supplies them.
                let owner = if array.is_locally_assigned() {
                    multiprocessing.primary_process().unwrap()
                } else {
                    shard.device().process_index()
                };
                if owner >= multiprocessing.process_count() {
                    return Err(leaf_error(path, format!("shard owner {owner} is not a participating process")));
                }
                digest.update(serde_json::to_vec(&(owner, shard.slice())).unwrap());

                let file = directory.join(format!("{index}-{}-{owner}", parts.len()));
                let (_, block) =
                    shard.descriptor().contiguous_inner_block(&shape).map_err(|error| leaf_error(path, error))?;
                if owner == process {
                    let local = if shard.is_addressable() {
                        shard
                    } else {
                        array.addressable_shards().find(|local| local.slice() == shard.slice()).ok_or_else(|| {
                            leaf_error(path, format!("process {process} has no local copy of shard {}", shard.index()))
                        })?
                    };
                    write_tile(&file, local, metadata, data_type, chunk_byte_size)?;
                }
                parts.push(Tile { file, slice: shard.slice(), block_bytes: block * width });
            }
            tiles.insert(name, (index, parts));
        }
        Ok(Self { arrays, tiles })
    }
}

impl Checkpoint for StagedCheckpoint<'_> {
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

        // Filtering any row-major interval to one tile preserves its order. Read the corresponding interval of
        // each intersecting tile once, even when the requested bytes span many rows of a column-sharded matrix.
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

/// Every participant reaches the barrier even after a local error. A missing marker or a different assignment of
/// tiles prevents every process from proceeding, including the one that would publish the checkpoint.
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
fn write_tile(
    file: &CheckpointPath,
    shard: &ArrayShard,
    metadata: &LeafMetadata,
    data_type: DataType,
    chunk_byte_size: usize,
) -> Result<(), CheckpointError> {
    let path = metadata.path();
    let shape = shard.shape();
    let width = ArrayAddressing::element_byte_width_for_data_type(data_type);
    let length = array_byte_count(data_type, shape.as_slice())
        .and_then(|count| usize::try_from(count).ok())
        .ok_or_else(|| leaf_error(path, "shard byte count overflows"))?;
    let mut writer = file.writer()?;
    let mut write = |bytes: Vec<u8>, expected: usize| -> Result<(), CheckpointError> {
        if bytes.len() != expected {
            return Err(leaf_error(path, format!("expected {expected} bytes from the device, got {}", bytes.len())));
        }
        writer
            .write_all(&convert_byte_order(bytes, data_type))
            .map_err(|error| CheckpointError::from_io_error(file.path(), error))
    };

    if length <= chunk_byte_size {
        write(shard.copy_to_host_bytes().map_err(|error| leaf_error(path, error))?, length)?;
    } else {
        // A partial read copies raw bytes. A packed, transposed or padded buffer needs a layout conversion that
        // PJRT only provides for whole-buffer copies.
        let buffer = shard.buffer().ok_or_else(|| leaf_error(path, "missing device buffer"))?;
        let specification = buffer.specification().map_err(|error| leaf_error(path, error))?;
        if specification.layout != ryft_pjrt::Layout::dense_major_to_minor(shape.rank())
            || buffer.on_device_size_in_bytes().map_err(|error| leaf_error(path, error))? != length
        {
            return Err(leaf_error(path, "partial readback requires dense row-major device storage"));
        }

        let step = chunk_byte_size / width * width;
        for start in (0..length).step_by(step) {
            let count = step.min(length - start);
            let bytes = buffer
                .copy_raw_to_host(start, count)
                .and_then(|event| event.r#await())
                .map_err(|error| leaf_error(path, error))?;
            write(bytes, count)?;
        }
    }
    writer.finish()
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use super::*;

    #[test]
    fn test_tile_offsets() {
        let array = ArrayDescriptor::new("weights", DataType::U16, [2, 3, 4], 0..48);
        let tile = Tile { file: CheckpointPath::local("tile"), slice: &[0..2, 1..3, 1..3], block_bytes: 4 };

        // Each of the two planes contributes two rows of two elements. Include boundaries inside an element
        // and in the gaps between the rows and planes.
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
