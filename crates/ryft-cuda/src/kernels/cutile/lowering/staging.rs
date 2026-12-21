//! Copy immutable shards in disjoint chunks. A program observes every flag of its mapped windows once. A late producer
//! only costs the consumer a remote read. No block depends on another block making progress.
//!
//! The producer and consumer address the same bytes through one virtual address, even on different devices.
//! System release and acquire order these accesses. A second mapping would also require an
//! [alias fence](https://docs.nvidia.com/cuda/tile-ir/13.5/sections/memory_model.html) on the token chain.

use cutile_ir::ir::{PointerAttribute, ScalarType, Signedness, Type};

use ryft_core::{ComparisonDirection, DataType};
use ryft_kernels::{KERNEL_CALL_OPERATION_NAME, PeerStaging, VerifiedKernel};

use crate::kernels::cutile::intrinsics::CuTileExtension;
use crate::kernels::cutile::tiles::{Block, Reduction, Value as TileValue, pointer};
use crate::kernels::cutile::{Error, PEER_PARAMETER_ALIGNMENT};

use super::{Lowering, ScalarFacts, Value, element, unsupported};

/// The largest copy tile tested on B200. CUDA 13.5 failed during assembly at the next power of two. Keep the transfer
/// and flag tiles bounded independently of the size of the full array.
const MAXIMUM_STAGING_TILE_BYTES: usize = 64 * 1024;

/// Appends four scratch addresses per staged input and reserves a block per chunk. Parameter validation bounds
/// individual indices by `i32::MAX`. Bound the combined grid and the total number of flags checked by each reader.
pub(super) fn prepare(
    layouts: &[PeerStaging],
    data_types: &[DataType],
    grid: &mut [u32; 3],
    inputs: &mut Vec<Type>,
) -> Result<(), Error> {
    // Both the producer dispatch and the consumer coordinates use only the first physical block index. Extra axes would
    // duplicate writers of the same data and publication flags.
    if !layouts.is_empty() && (grid[0] == 0 || grid[1..] != [1, 1]) {
        return Err(unsupported(KERNEL_CALL_OPERATION_NAME, "peer staging requires a non-empty linear launch grid"));
    }

    let mut available = MAXIMUM_STAGING_TILE_BYTES / size_of::<u32>();
    for layout in layouts {
        if layout.data_bytes() / layout.chunks() > MAXIMUM_STAGING_TILE_BYTES || layout.window_chunks() > available {
            return Err(unsupported(
                KERNEL_CALL_OPERATION_NAME,
                "each peer copy tile and the combined flags must fit in 64 KiB",
            ));
        }
        available -= layout.window_chunks();
        grid[0] = u32::try_from(layout.chunks())
            .ok()
            .and_then(|chunks| grid[0].checked_add(chunks))
            .filter(|&blocks| blocks <= i32::MAX as u32)
            .ok_or_else(|| {
                unsupported(KERNEL_CALL_OPERATION_NAME, "peer copy grid exceeds the signed `i32` launch range")
            })?;

        let data = element(KERNEL_CALL_OPERATION_NAME, data_types[layout.parameter()])?;
        for ty in [data, ScalarType::I32] {
            inputs.push(pointer(ty));
            inputs.push(pointer(ty).with_pointer_attribute(PointerAttribute::Unicast));
        }
    }

    Ok(())
}

/// Completed producer branch and the local views available to the consumer branch.
pub(super) struct Producer<'o> {
    /// Checked correspondence between copy chunks and mapped windows.
    layout: &'o PeerStaging,

    /// True for the initial blocks assigned to copies.
    copying: TileValue,

    /// One copy followed by its system release.
    body: Block,

    /// Base of the staged array, including the local shard for a gather.
    replica: TileValue,

    /// Local flags grouped by consumer window.
    flags: TileValue,
}

impl Lowering {
    /// Emits the producer branch and opens the consumer branch with a zero-based logical block index.
    pub(super) fn begin_staging<'o>(
        &mut self,
        block: TileValue,
        layout: &'o PeerStaging,
        scratch: &[TileValue; 4],
    ) -> Result<(TileValue, Producer<'o>), Error> {
        let [local, remote, flags, signals] = *scratch;
        let chunks = self.function.scalar(ScalarType::I32, layout.chunks() as u64)?;
        let copying = self.function.compare(ComparisonDirection::LessThan, block, chunks, Signedness::Unsigned)?;

        self.enter(KERNEL_CALL_OPERATION_NAME)?;
        self.function.begin(&[]);
        let elements = self.function.scalar(ScalarType::I32, layout.elements() as u64)?;
        let extent = [layout.chunk_elements() as i32];
        let input = self.globals[layout.source()].pointer;
        let output = self.function.assume_divisible_by(remote, PEER_PARAMETER_ALIGNMENT)?;
        let input = self.function.tensor_view(input, &[elements], &[1])?;
        let output = self.function.tensor_view(output, &[elements], &[1])?;
        let input = self.function.partition_view(input, &extent, None)?;
        let output = self.function.partition_view(output, &extent, None)?;
        let values = self.function.load(input, &[block])?;
        self.function.store(output, &[block], values)?;

        // Both ranks use the same virtual address for each allocation. The token from the data store orders the
        // release, and only this block writes this flag until the launcher resets it after both completions.
        let signals = self.function.tensor_view(signals, &[chunks], &[1])?;
        let signals = self.function.partition_view(signals, &[1], None)?;
        self.function.release(signals, block)?;
        self.function.yield_with(&[]);
        let body = self.function.end();

        self.function.begin(&[]);
        let index = self.function.subtract(block, chunks)?;
        let replica = self.function.assume_divisible_by(local, PEER_PARAMETER_ALIGNMENT)?;

        // Producers publish just one shard. Consumers index the entire logical array, with the local half permanently
        // ready for a gather. A checked window never straddles the boundary between shards.
        let (shape, block) = layout.flag_layout();
        let mut extents = Vec::with_capacity(shape.len());
        let mut strides = Vec::with_capacity(shape.len());
        let mut stride = layout.chunks() * layout.shards();
        for &extent in shape {
            stride /= extent;
            strides.push(stride as i64);
            extents.push(if extent == layout.chunks() {
                chunks
            } else {
                self.function.scalar(ScalarType::I32, extent as u64)?
            });
        }

        let flags = self.function.tensor_view(flags, &extents, &strides)?;
        let block = block.iter().map(|&size| size as i32).collect::<Vec<_>>();
        let flags = self.function.partition_view(flags, &block, None)?;

        Ok((index, Producer { layout, copying, body, replica, flags }))
    }

    /// Observes one release per chunk. Successive acquires and all subsequent loads share a token chain.
    fn window_ready(&mut self, producer: &Producer<'_>, inputs: &[Value]) -> Result<TileValue, Error> {
        let layout = producer.layout;
        let parameter = layout.parameter();
        let Value::Reference { starts, shape, .. } = &inputs[parameter] else { unreachable!() };

        // Block coordinates are identical in the input and its publication map. The last flag axis counts complete
        // chunks in each contiguous run. Earlier axes select the runs without checking any gaps.
        let rank = layout.flag_layout().0.len();
        let mut window = Vec::with_capacity(rank);
        for (start, &size) in starts.iter().zip(shape).take(rank) {
            let start = self.emit(start)?;
            let start = self.function.truncate(start, ScalarType::I32)?;
            let size = self.function.scalar(ScalarType::I32, size as u64)?;
            window.push(self.function.integer_divide(start, size, Signedness::Unsigned)?);
        }
        let observed = self.function.acquire(producer.flags, &window)?;
        let observed = self.function.reshape(observed, &[layout.window_chunks() as i64])?;
        let minimum = self.function.reduce(Reduction::Minimum, observed, 0, Signedness::Signed)?;

        // The remote producer publishes 1. The launcher fills every byte of a local flag with 1.
        let zero = self.function.scalar(ScalarType::I32, 0)?;
        self.function.compare(ComparisonDirection::GreaterThan, minimum, zero, Signedness::Signed)
    }

    /// Selects the replicas only if every input window is ready. A joint check needs just two copies of the original
    /// body regardless of the number of inputs. Direct reads always use immutable sources.
    pub(super) fn end_staging<E: CuTileExtension>(
        &mut self,
        producers: Vec<Producer<'_>>,
        kernel: &VerifiedKernel<'_, E>,
        inputs: &[Value],
    ) -> Result<(), Error> {
        let mut ready = self.window_ready(&producers[0], inputs)?;
        for producer in &producers[1..] {
            let observed = self.window_ready(producer, inputs)?;
            ready = self.function.and(ready, observed)?;
        }

        let entry = kernel.definition().body().entry_region_ref();
        let mut remote = Vec::with_capacity(producers.len());
        for producer in &producers {
            let global = &mut self.globals[producer.layout.parameter()];
            let view = self.function.tensor_view(producer.replica, &global.extents, &global.strides)?;
            remote.push((global.pointer, global.view));
            (global.pointer, global.view) = (producer.replica, view);
        }

        self.enter(KERNEL_CALL_OPERATION_NAME)?;
        self.function.begin(&[]);
        self.region(ScalarFacts::new(entry), inputs, kernel, None)?;
        self.function.yield_with(&[]);
        let local = self.function.end();

        for (producer, source) in producers.iter().zip(remote) {
            let global = &mut self.globals[producer.layout.parameter()];
            (global.pointer, global.view) = source;
        }
        self.function.begin(&[]);
        self.region(ScalarFacts::new(entry), inputs, kernel, None)?;
        self.function.yield_with(&[]);
        let fallback = self.function.end();
        self.depth -= 1;
        self.function.branch(ready, local, fallback, &[])?;

        // Each producer owns a disjoint prefix of the remaining blocks. Close the branches from the innermost consumer
        // out to the first producer, in the reverse order of address binding.
        for producer in producers.into_iter().rev() {
            self.function.yield_with(&[]);
            let consumer = self.function.end();
            self.depth -= 1;
            self.function.branch(producer.copying, producer.body, consumer, &[])?;
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use ryft_core::ArrayType;
    use ryft_kernels::KernelSchedule;
    use ryft_macros::kernel;

    use crate::kernels::cutile::lowering::lower_with_peers;
    use crate::kernels::cutile::tests::staged_copy;
    use crate::kernels::cutile::{Options, Target};

    use super::*;

    #[test]
    fn test_prepare() {
        let peer = staged_copy();
        for mut grid in [[0, 1, 1], [1, 2, 1], [1, 1, 2]] {
            let result = prepare(peer.staged_inputs(), &[DataType::F32; 3], &mut grid, &mut vec![]);
            assert!(matches!(result, Err(Error::Unsupported { operation: KERNEL_CALL_OPERATION_NAME, reason })
                if reason == "peer staging requires a non-empty linear launch grid"));
        }

        let mut grid = [i32::MAX as u32 - 5, 1, 1];
        let result = prepare(peer.staged_inputs(), &[DataType::F32; 3], &mut grid, &mut vec![]);
        assert!(matches!(result, Err(Error::Unsupported { operation: KERNEL_CALL_OPERATION_NAME, reason })
            if reason == "peer copy grid exceeds the signed `i32` launch range"));
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn test_prepare_chunk_count() {
        #[kernel(crate = "ryft_kernels", grid(row = 1))]
        fn copy(
            #[input(data_type = U8, rank = 1)] local: &Array,
            #[input(peer = local, chunk_elements = 1, block = [1], index = [row])] remote: &Array,
            #[output(data_type = U8, shape = [1])] result: &mut Array,
        ) {
            result.store(remote.load());
        }

        // Narrowing the producer count before checking it would omit every copy and retain just the consumer.
        let peer = copy::definition(&ArrayType::new_static(DataType::U8, [1usize << 32])).unwrap();
        let result = prepare(peer.staged_inputs(), &[DataType::U8; 3], &mut [1; 3], &mut vec![]);
        assert!(matches!(result, Err(Error::Unsupported { operation: KERNEL_CALL_OPERATION_NAME, reason })
            if reason == "peer copy grid exceeds the signed `i32` launch range"));
    }

    #[test]
    fn test_lower_with_peers_gathered_input_alignment() {
        #[kernel(crate = "ryft_kernels", grid(row = 6))]
        fn copy(
            #[input(data_type = F32, rank = 1)] local: &Array,
            #[input(gather = local, chunk_elements = 1, block = [1], index = [row])] both: &Array,
            #[output(data_type = F32, shape = [6], block = [1], index = [row])] result: &mut Array,
        ) {
            result.store(both.load());
        }

        let peer = copy::definition(&ArrayType::new_static(DataType::F32, [3])).unwrap();
        let kernel = peer.definition().verify().unwrap();
        let target = Target::new(10, 0).unwrap();
        let result = lower_with_peers(&kernel, Some(&peer), target, &Options::default(), &KernelSchedule::default());
        assert!(matches!(result, Err(Error::Unsupported { operation: KERNEL_CALL_OPERATION_NAME, reason })
            if reason == "each gathered shard must occupy a multiple of 16 bytes"));
    }

    #[test]
    fn test_prepare_tile_limits() {
        #[kernel(crate = "ryft_kernels", grid(row = 1))]
        fn copy<const CHUNK: usize>(
            #[input(data_type = F32, rank = 1)] local: &Array,
            #[input(peer = local, chunk_elements = CHUNK)] remote: &Array,
            #[output(data_type = F32, shape = [32768])] result: &mut Array,
        ) {
            result.store(remote.load());
        }

        // One large copy exceeds the byte limit. Single-element chunks exceed it in the consumer's flag tile.
        let input = ArrayType::new_static(DataType::F32, [32768]);
        for peer in [copy::definition::<32768>(&input).unwrap(), copy::definition::<1>(&input).unwrap()] {
            let result = prepare(peer.staged_inputs(), &[DataType::F32; 3], &mut [1; 3], &mut vec![]);
            assert!(matches!(result, Err(Error::Unsupported { operation: KERNEL_CALL_OPERATION_NAME, reason })
                if reason == "each peer copy tile and the combined flags must fit in 64 KiB"));
        }

        // Two flag blocks of 8,192 elements fit exactly. Doubling either one exceeds the combined limit.
        let half = copy::definition::<4>(&input).unwrap().staging().unwrap().clone();
        let full = copy::definition::<2>(&input).unwrap().staging().unwrap().clone();
        let mut grid = [1; 3];
        let mut arguments = Vec::new();
        prepare(&[half.clone(), half.clone()], &[DataType::F32; 3], &mut grid, &mut arguments).unwrap();
        assert_eq!(grid, [16385, 1, 1]);
        assert_eq!(arguments.len(), 8);
        let result = prepare(&[half, full], &[DataType::F32; 3], &mut [1; 3], &mut vec![]);
        assert!(matches!(result, Err(Error::Unsupported { operation: KERNEL_CALL_OPERATION_NAME, reason })
            if reason == "each peer copy tile and the combined flags must fit in 64 KiB"));
    }

    #[test]
    fn test_lower_with_peers_staged_input() {
        let peer = staged_copy();
        let kernel = peer.definition().verify().unwrap();
        let target = Target::new(10, 0).unwrap();
        let options = Options::default();
        let schedule = KernelSchedule::default();
        let lowered = lower_with_peers(&kernel, Some(&peer), target, &options, &schedule).unwrap();
        assert_eq!(lowered.grid(), [18, 1, 1]);

        // The release waits for the store of the copy (%51). Both paths consume the acquire token (%93). In particular,
        // the local load must not move above the check of both flags.
        let operations = lowered
            .text()
            .lines()
            .filter_map(|line| line.trim().split_once(" : "))
            .filter_map(|(operation, _)| operation.contains("_view_tko").then_some(operation))
            .collect::<Vec<_>>();
        assert_eq!(
            operations,
            [
                "%48, %49 = load_view_tko weak %46[%37] token = %19",
                "%51 = store_view_tko weak %48, %47[%37] token = %50",
                "%55 = store_view_tko release sys %54, %53[%37] token = %51",
                "%92, %93 = load_view_tko acquire sys %59[%91] token = %19",
                "%110, %111 = load_view_tko weak %102[%105, %109] token = %93",
                "%120 = store_view_tko weak %110, %113[%116, %119] token = %112",
                "%129, %130 = load_view_tko weak %121[%124, %128] token = %93",
                "%139 = store_view_tko weak %129, %132[%135, %138] token = %131",
            ],
        );

        let options = options.with_tma_stores(false);
        let tuned = lower_with_peers(&kernel, Some(&peer), target, &options, &schedule).unwrap();
        assert_eq!(tuned.text().matches("allow_tma = false").count(), 3);
        for line in tuned.text().lines() {
            assert_eq!(line.contains("allow_tma = false"), line.contains("store_view_tko weak"));
        }

        // A load from either the replica or the peer must consume the acquire token even with explicit pointers. The
        // producer still loads its chunk through a partition view.
        let options = options.with_pointer_loads([0, 1]);
        let mixed = lower_with_peers(&kernel, Some(&peer), target, &options, &schedule).unwrap();
        assert_eq!(mixed.text().matches("load_view_tko weak").count(), 1);
        assert_eq!(mixed.text().matches("load_ptr_tko weak").count(), 2);
        let acquire = mixed.text().lines().find(|line| line.contains("load_view_tko acquire sys")).unwrap();
        let token = acquire.split_once(" = ").unwrap().0.split_once(", ").unwrap().1;
        for line in mixed.text().lines().filter(|line| line.contains("load_ptr_tko weak")) {
            assert_eq!(line.split_once("token=").unwrap().1.split_whitespace().next(), Some(token));
        }
    }

    #[test]
    fn test_lower_with_peers_multiple_staged_inputs() {
        #[kernel(crate = "ryft_kernels", grid(row = 2))]
        fn combine(
            #[input(data_type = F32, rank = 2)] local: &Array,
            #[input(peer = local, chunk_elements = 4, block = [2, 4], index = [row, 0])] first: &Array,
            #[input(peer = local, chunk_elements = 8, block = [2, 4], index = [row, 0])] second: &Array,
            #[output(data_type = F32, shape = [4, 4], block = [2, 4], index = [row, 0])] result: &mut Array,
        ) {
            result.store(first.load() + second.load());
        }

        let peer = combine::definition(&ArrayType::new_static(DataType::F32, [4, 4])).unwrap();
        let kernel = peer.definition().verify().unwrap();
        let target = Target::new(10, 0).unwrap();
        let lowered =
            lower_with_peers(&kernel, Some(&peer), target, &Options::default(), &KernelSchedule::default()).unwrap();
        assert_eq!(lowered.grid(), [8, 1, 1]);

        // Each window is observed once. The second acquire consumes the first token. Both pairs of loads follow the
        // second token, even though the two references share a single immutable fallback.
        let reader = lowered
            .text()
            .lines()
            .map(str::trim)
            .skip_while(|line| !line.contains("acquire sys"))
            .map(|line| line.split_once(" : ").map_or(line, |(operation, _)| operation))
            .filter(|line| line.contains("load_") || line.contains(" = andi ") || line.starts_with("if "))
            .collect::<Vec<_>>();
        assert_eq!(
            reader,
            [
                "%117, %118 = load_view_tko acquire sys %76[%116] token = %28",
                "%129, %130 = load_view_tko acquire sys %96[%128] token = %118",
                "%138 = andi %125, %137",
                "if %138 {",
                "%149, %150 = load_view_tko weak %141[%144, %148] token = %130",
                "%160, %161 = load_view_tko weak %152[%155, %159] token = %130",
                "%181, %182 = load_view_tko weak %173[%176, %180] token = %130",
                "%192, %193 = load_view_tko weak %184[%187, %191] token = %130",
            ],
        );
        assert!(!lowered.text().contains("for %"));
        assert!(!lowered.text().contains("loop {"));
    }
}
