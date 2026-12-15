//! Copy one immutable peer input in disjoint chunks. A program observes every flag of its mapped window once.
//! A late producer only costs the consumer a remote read. No block depends on another block making progress.

use cutile_ir::ir::{PointerAttribute, ScalarType, Signedness, Type};

use ryft_core::{ComparisonDirection, DataType};
use ryft_kernels::{KERNEL_CALL_OPERATION_NAME, PeerStaging, VerifiedKernel};

use crate::kernels::cutile::tiles::{Block, Reduction, Value as TileValue, pointer};
use crate::kernels::cutile::{Error, PEER_PARAMETER_ALIGNMENT};

use super::{Lowering, ScalarFacts, Value, element, unsupported};

/// The largest copy tile tested on B200. CUDA 13.5 failed during assembly at the next power of two.
/// Keep the transfer and flag tiles bounded independently of the size of the full array.
const MAXIMUM_STAGING_TILE_BYTES: usize = 64 * 1024;

/// Appends four scratch addresses and reserves a block per chunk. Parameter validation bounds the element
/// count and thus each nonempty chunk and its index by `i32::MAX`.
pub(super) fn prepare(
    layout: &PeerStaging,
    data_type: DataType,
    grid: &mut [u32; 3],
    inputs: &mut Vec<Type>,
) -> Result<(), Error> {
    if layout.data_bytes() / layout.chunks() > MAXIMUM_STAGING_TILE_BYTES
        || layout.window_chunks() * size_of::<u32>() > MAXIMUM_STAGING_TILE_BYTES
    {
        return Err(unsupported(KERNEL_CALL_OPERATION_NAME, "peer copy and flag tiles must each fit in 64 KiB"));
    }
    grid[0] =
        grid[0]
            .checked_add(layout.chunks() as u32)
            .filter(|&blocks| blocks <= i32::MAX as u32)
            .ok_or_else(|| {
                unsupported(KERNEL_CALL_OPERATION_NAME, "peer copy grid exceeds the signed `i32` launch range")
            })?;

    for ty in [element(KERNEL_CALL_OPERATION_NAME, data_type)?, ScalarType::I32] {
        inputs.push(pointer(ty));
        inputs.push(pointer(ty).with_pointer_attribute(PointerAttribute::Unicast));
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

    /// Local copy of the other device's immutable input, in its original layout.
    replica: TileValue,

    /// Local flags grouped by consumer window.
    flags: TileValue,
}

impl Lowering {
    /// Emits the producer branch and opens the consumer branch with a zero-based logical block index.
    pub(super) fn begin_staging<'o>(
        &mut self,
        layout: &'o PeerStaging,
        scratch: &[TileValue],
    ) -> Result<(TileValue, Producer<'o>), Error> {
        let [local, remote, flags, signals] = *scratch else { unreachable!() };
        let [block, _, _] = self.function.block_index();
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
        let index = self.function.extend(index, ScalarType::I64, Signedness::Signed)?;
        let replica = self.function.assume_divisible_by(local, PEER_PARAMETER_ALIGNMENT)?;
        let flags = self.function.tensor_view(flags, &[chunks], &[1])?;
        let flags = self.function.partition_view(flags, &[layout.window_chunks() as i32], None)?;

        Ok((index, Producer { layout, copying, body, replica, flags }))
    }

    /// Selects the local copy only after observing every release covering the input window. Both branches run the
    /// original body with its original mapping. Their distinct pointer classifications require separate loads.
    pub(super) fn end_staging(
        &mut self,
        producer: Producer<'_>,
        kernel: &VerifiedKernel<'_>,
        inputs: &[Value],
    ) -> Result<(), Error> {
        let Producer { layout, copying, body, replica, flags } = producer;
        let parameter = layout.parameter();
        let Value::Reference { starts, shape, .. } = &inputs[parameter] else { unreachable!() };

        // The checked mapping selects whole, aligned groups of rows. Dividing the first start by the number
        // of rows gives the same partition index for the corresponding group of flags, even with a permuted grid.
        let start = self.emit(&starts[0])?;
        let start = self.function.truncate(start, ScalarType::I32)?;
        let rows = self.function.scalar(ScalarType::I32, shape[0] as u64)?;
        let window = self.function.integer_divide(start, rows, Signedness::Unsigned)?;
        let observed = self.function.acquire(flags, window)?;
        let minimum = self.function.reduce(Reduction::Minimum, observed, 0, Signedness::Signed)?;
        let one = self.function.scalar(ScalarType::I32, 1)?;
        let ready = self.function.compare(ComparisonDirection::Equal, minimum, one, Signedness::Signed)?;

        let entry = kernel.definition().body().entry_region_ref();
        let global = &mut self.globals[parameter];
        let view = self.function.tensor_view(replica, &global.extents, &global.strides)?;
        let remote = (global.pointer, global.view);
        (global.pointer, global.view) = (replica, view);

        self.enter(KERNEL_CALL_OPERATION_NAME)?;
        self.function.begin(&[]);
        self.region(ScalarFacts::new(entry), inputs, kernel, None)?;
        self.function.yield_with(&[]);
        let local = self.function.end();

        let global = &mut self.globals[parameter];
        (global.pointer, global.view) = remote;
        self.function.begin(&[]);
        self.region(ScalarFacts::new(entry), inputs, kernel, None)?;
        self.function.yield_with(&[]);
        let fallback = self.function.end();
        self.depth -= 1;
        self.function.branch(ready, local, fallback, &[])?;

        self.function.yield_with(&[]);
        let consumer = self.function.end();
        self.depth -= 1;
        self.function.branch(copying, body, consumer, &[])?;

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
        let mut grid = [i32::MAX as u32 - 5, 1, 1];
        let result = prepare(peer.staging().unwrap(), DataType::F32, &mut grid, &mut vec![]);
        assert!(matches!(result, Err(Error::Unsupported { operation: KERNEL_CALL_OPERATION_NAME, reason })
            if reason == "peer copy grid exceeds the signed `i32` launch range"));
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
            let result = prepare(peer.staging().unwrap(), DataType::F32, &mut [1; 3], &mut vec![]);
            assert!(matches!(result, Err(Error::Unsupported { operation: KERNEL_CALL_OPERATION_NAME, reason })
                if reason == "peer copy and flag tiles must each fit in 64 KiB"));
        }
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

        // The release waits for the store of the copy (%51). Both paths consume the acquire token (%93).
        // In particular, the local load must not move above the check of both flags.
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
                "%92, %93 = load_view_tko acquire sys %60[%91] token = %19",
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
    }
}
