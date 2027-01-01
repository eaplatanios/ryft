//! Asynchronous bulk copies between global and shared memory.

use std::iter::repeat_n;
use std::marker::PhantomData;

use crate::kernels::ptx::builder::KernelBuilder;
use crate::kernels::ptx::instructions::transaction_barriers::TransactionBarrier;
use crate::kernels::ptx::instructions::{Effect, InputKind, InstructionFamily, Operand, Operation, Variation};
use crate::kernels::ptx::signatures::TensorMap;
use crate::kernels::ptx::targets::Capability;
use crate::kernels::ptx::transactions::{
    BarrierBlocks, BarrierReference, MAXIMUM_TRANSACTION_COUNT, TransactionEffect,
};
use crate::kernels::ptx::types::{AddressSpace, ClusterShared, Element, ElementType, Global, RegisterClass, Shared};
use crate::kernels::ptx::values::{Pointer, Value};

/// Alignment of the addresses and sizes of bulk copies without a tensor map, in bytes.
const BULK_ALIGNMENT: u32 = 16;

/// Alignment of a tile in shared memory, in bytes.
const TILE_ALIGNMENT: u32 = 128;

/// Bulk copy or operation on the bulk groups of a thread.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum BulkCopyOperation {
    /// Request to bring a tensor map into the cache of the copy hardware.
    PrefetchTensorMap,

    /// Copy of a tile from global to shared memory.
    LoadTile {
        /// Number of coordinates.
        rank: u32,

        /// Size of the tile.
        bytes: u32,

        /// Barrier that receives the bytes.
        barrier: BarrierReference,
    },

    /// Copy of a tile from shared to global memory, or an atomic addition to the stored elements.
    StoreTile {
        /// Number of coordinates.
        rank: u32,

        /// Size of the tile.
        bytes: u32,

        /// Type of the elements that the copy adds to the stored ones, or [`None`] if it replaces them.
        addition: Option<ElementType>,
    },

    /// Copy of consecutive bytes from global to shared memory.
    Load {
        /// Number of bytes.
        bytes: u32,

        /// Barrier that receives the bytes.
        barrier: BarrierReference,
    },

    /// Copy of consecutive bytes from shared to global memory, or an atomic addition to the stored elements.
    Store {
        /// Number of bytes.
        bytes: u32,

        /// Type of the elements that the copy adds to the stored ones, or [`None`] if it replaces them.
        addition: Option<ElementType>,
    },

    /// Copy of consecutive bytes to the shared memory of another block.
    Send {
        /// Number of bytes.
        bytes: u32,

        /// Barrier in the destination block that receives the bytes.
        barrier: BarrierReference,
    },

    /// End of the open bulk group of the executing thread.
    CommitGroup,

    /// Wait for the committed groups of the executing thread.
    WaitForGroups {
        /// Number of the latest groups that can be unfinished.
        remaining: u32,

        /// Whether to wait until the copies have written global memory and not only until they have read their sources.
        writes: bool,
    },

    /// Ordering between ordinary accesses to shared memory and those of the asynchronous hardware.
    ProxyFence,
}

impl BulkCopyOperation {
    /// Returns the PTX modifiers of the destination of a copy into shared memory and those that follow the completion
    /// mechanism.
    const fn destination(barrier: BarrierReference) -> (&'static str, &'static str) {
        match barrier.blocks() {
            BarrierBlocks::Own => ("shared::cta", ""),
            BarrierBlocks::Mask | BarrierBlocks::All => ("shared::cluster", ".multicast::cluster"),
            BarrierBlocks::Rank => ("shared::cluster", ".cta_group::2"),
        }
    }
}

impl InstructionFamily for BulkCopyOperation {
    fn inputs(&self) -> Vec<InputKind> {
        let map = InputKind::Register(RegisterClass::Bits64);
        let coordinate = InputKind::Value(RegisterClass::Bits32);
        let shared = InputKind::Memory(AddressSpace::Shared);
        let global = InputKind::Memory(AddressSpace::Global);
        match self {
            Self::PrefetchTensorMap => vec![map],
            Self::LoadTile { rank, barrier, .. } => {
                let coordinates = repeat_n(coordinate, *rank as usize);
                [shared, map].into_iter().chain(coordinates).chain(barrier.inputs()).collect()
            }
            Self::StoreTile { rank, .. } => {
                [shared, map].into_iter().chain(repeat_n(coordinate, *rank as usize)).collect()
            }
            Self::Load { barrier, .. } => [shared, global].into_iter().chain(barrier.inputs()).collect(),
            Self::Store { .. } => vec![shared, global],
            Self::Send { barrier, .. } => {
                let destination = InputKind::Memory(AddressSpace::ClusterShared);
                [shared, destination].into_iter().chain(barrier.inputs()).collect()
            }
            Self::CommitGroup | Self::WaitForGroups { .. } | Self::ProxyFence => vec![],
        }
    }

    fn outputs(&self) -> Vec<RegisterClass> {
        vec![]
    }

    fn validate(&self) -> Result<(), String> {
        if let Self::LoadTile { rank, .. } | Self::StoreTile { rank, .. } = self
            && !(1..=5).contains(rank)
        {
            return Err(format!("a tile has between 1 and 5 dimensions, got {rank}"));
        }

        let (bytes, addition) = match self {
            Self::LoadTile { bytes, .. } | Self::Load { bytes, .. } | Self::Send { bytes, .. } => (*bytes, None),
            Self::StoreTile { bytes, addition, .. } | Self::Store { bytes, addition } => (*bytes, *addition),
            Self::PrefetchTensorMap | Self::CommitGroup | Self::WaitForGroups { .. } | Self::ProxyFence => {
                return Ok(());
            }
        };

        if bytes == 0 || bytes % BULK_ALIGNMENT != 0 || bytes > MAXIMUM_TRANSACTION_COUNT {
            return Err(format!(
                "a bulk copy moves a multiple of {BULK_ALIGNMENT} bytes up to {MAXIMUM_TRANSACTION_COUNT}, got {bytes}",
            ));
        }

        match addition {
            None
            | Some(
                ElementType::U32
                | ElementType::U64
                | ElementType::I32
                | ElementType::F16
                | ElementType::BF16
                | ElementType::F32
                | ElementType::F64,
            ) => Ok(()),
            Some(r#type) => Err(format!("a bulk copy cannot add `{type}` elements")),
        }
    }

    fn effects(&self) -> Vec<Effect> {
        let effects = match *self {
            Self::PrefetchTensorMap => return vec![Effect::Volatile],
            Self::LoadTile { bytes, barrier, .. } | Self::Load { bytes, barrier } => {
                vec![TransactionEffect::WriteShared { input: 0, bytes }, TransactionEffect::Complete { barrier, bytes }]
            }
            Self::StoreTile { bytes, .. } | Self::Store { bytes, .. } => {
                vec![TransactionEffect::ReadShared { input: 0, bytes, grouped: true }]
            }
            Self::Send { bytes, barrier } => vec![
                TransactionEffect::ReadShared { input: 0, bytes, grouped: false },
                TransactionEffect::Complete { barrier, bytes },
            ],
            Self::CommitGroup => vec![TransactionEffect::CommitGroup],
            Self::WaitForGroups { remaining, .. } => vec![TransactionEffect::WaitForGroups(remaining)],
            Self::ProxyFence => vec![TransactionEffect::ProxyFence],
        };

        // The other bulk copies name the memory that they write. A tile names only its tensor map.
        let write = matches!(self, Self::Store { .. }).then_some(Effect::Write(AddressSpace::Global));
        effects.into_iter().map(Effect::Transaction).chain(write).chain([Effect::Fence]).collect()
    }

    fn variation(&self, _inputs: &[Variation]) -> Variation {
        Variation::Block
    }

    fn capability(&self) -> Option<Capability> {
        let (Self::LoadTile { barrier, .. } | Self::Load { barrier, .. }) = self else {
            return None;
        };

        match barrier.blocks() {
            BarrierBlocks::Own => None,
            BarrierBlocks::Rank => {
                // Copies that report to the other block exist only together with tensor memory.
                Some(Capability::TensorMemory)
            }
            BarrierBlocks::Mask | BarrierBlocks::All => Some(Capability::Multicast),
        }
    }

    fn mnemonic(&self) -> String {
        match self {
            Self::PrefetchTensorMap => "prefetch.tensormap".to_string(),
            Self::LoadTile { rank, barrier, .. } => {
                let (destination, suffix) = Self::destination(*barrier);
                format!("cp.async.bulk.tensor.{rank}d.{destination}.global.tile.mbarrier::complete_tx::bytes{suffix}")
            }
            Self::StoreTile { rank, addition: None, .. } => {
                format!("cp.async.bulk.tensor.{rank}d.global.shared::cta.tile.bulk_group")
            }
            Self::StoreTile { rank, addition: Some(_), .. } => {
                format!("cp.reduce.async.bulk.tensor.{rank}d.global.shared::cta.add.tile.bulk_group")
            }
            Self::Load { barrier, .. } => {
                let (destination, suffix) = Self::destination(*barrier);
                format!("cp.async.bulk.{destination}.global.mbarrier::complete_tx::bytes{suffix}")
            }
            Self::Store { addition: None, .. } => "cp.async.bulk.global.shared::cta.bulk_group".to_string(),
            Self::Store { addition: Some(r#type), .. } => {
                let subnormals = if matches!(r#type, ElementType::F16 | ElementType::BF16) { ".noftz" } else { "" };
                format!("cp.reduce.async.bulk.global.shared::cta.bulk_group.add{subnormals}.{type}")
            }
            Self::Send { .. } => "cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes".to_string(),
            Self::CommitGroup => "cp.async.bulk.commit_group".to_string(),
            Self::WaitForGroups { writes: false, .. } => "cp.async.bulk.wait_group.read".to_string(),
            Self::WaitForGroups { writes: true, .. } => "cp.async.bulk.wait_group".to_string(),
            Self::ProxyFence => "fence.proxy.async.shared::cta".to_string(),
        }
    }

    fn print(&self, inputs: &[String], _outputs: &[String]) -> String {
        let mnemonic = self.mnemonic();
        let tile = |rank: &u32| format!("[{}, {{{}}}]", inputs[1], inputs[2..2 + *rank as usize].join(", "));

        // A multicast copy names the blocks behind the barrier.
        let mask = |barrier: &BarrierReference| match barrier.blocks() {
            BarrierBlocks::Mask => format!(", {}", inputs[inputs.len() - 1]),
            BarrierBlocks::Own | BarrierBlocks::Rank | BarrierBlocks::All => String::new(),
        };

        match self {
            Self::PrefetchTensorMap => format!("{mnemonic} [{}]", inputs[0]),
            Self::LoadTile { rank, barrier, .. } => {
                let position = 2 + *rank as usize;
                format!("{mnemonic} {}, {}, {}{}", inputs[0], tile(rank), inputs[position], mask(barrier))
            }
            Self::StoreTile { rank, .. } => format!("{mnemonic} {}, {}", tile(rank), inputs[0]),
            Self::Load { bytes, barrier } => {
                format!("{mnemonic} {}, {}, {bytes}, {}{}", inputs[0], inputs[1], inputs[2], mask(barrier))
            }
            Self::Store { bytes, .. } => format!("{mnemonic} {}, {}, {bytes}", inputs[1], inputs[0]),
            Self::Send { bytes, .. } => format!("{mnemonic} {}, {}, {bytes}, {}", inputs[1], inputs[0], inputs[2]),
            Self::WaitForGroups { remaining, .. } => format!("{mnemonic} {remaining}"),
            Self::CommitGroup | Self::ProxyFence => mnemonic,
        }
    }
}

impl<'k> TensorMap<'k> {
    /// Brings the descriptor into the cache of the copy hardware, which shortens the first copy that uses it. One
    /// thread of the block is enough.
    #[track_caller]
    pub fn prefetch(self) {
        let inputs = vec![Operand::Register(self.address())];
        self.kernel().record(Operation::BulkCopy(BulkCopyOperation::PrefetchTensorMap), inputs);
    }

    /// Views the tensor as tiles of elements of type `T`. The extents list the innermost dimension first. They and the
    /// element type must be those with which the host encoded the descriptor, because the hardware takes them from
    /// there and the verifier takes them from here. The order of the elements in shared memory depends on the swizzle
    /// of the descriptor, which [`permute_offset`](crate::CudaTensorMapSwizzle::permute_offset) describes.
    pub fn tiles<T: Element, const RANK: usize>(self, extents: [u32; RANK]) -> TensorTiles<'k, T, RANK> {
        TensorTiles { map: self, extents, marker: PhantomData }
    }
}

/// Tiles of a tensor in global memory that bulk copies move as a whole.
///
/// Coordinates name the first element of a tile, starting with the innermost dimension. They need not be multiples of
/// the extents, but the innermost one must be a multiple of 16 bytes. A tile can extend beyond the end of the tensor.
/// The hardware stops the kernel with an error if coordinates break these rules. The builder only checks constants.
///
/// In shared memory a tile occupies [`Self::bytes`] bytes and starts at a multiple of 128 bytes. The swizzle of the
/// descriptor permutes the chunks of 16 bytes inside each row, as [`permute_offset`] shows. The order depends on the
/// address of the tile. Allocate tiles with an alignment of 1,024, 512 or 256 bytes for swizzles of 128, 64 or 32
/// bytes, so that all of them have the same order.
///
/// # Bulk copies
///
/// One thread issues a bulk copy, and separate hardware moves the bytes while the block continues. Copies into shared
/// memory report their bytes to a [`TransactionBarrier`]. Copies into global memory belong to a _bulk group_ of the
/// issuing thread, which [`KernelBuilder::commit_bulk_group`] closes. [`KernelBuilder::wait_for_bulk_reads`] and
/// [`KernelBuilder::wait_for_bulk_writes`] wait for it.
///
/// | From          | To                           | Function                                       | Completion                        |
/// | ------------- | ---------------------------- | ---------------------------------------------- | --------------------------------- |
/// | tensor map    | shared memory                | [`Self::load`], [`Self::load_multicast`]       | transaction barrier               |
/// | shared memory | tensor map                   | [`Self::store`], [`Self::add`]                 | bulk group                        |
/// | global memory | shared memory                | [`Pointer::load_bulk`]                         | transaction barrier               |
/// | shared memory | global memory                | [`Pointer::store_bulk`], [`Pointer::add_bulk`] | bulk group                        |
/// | shared memory | another block of the cluster | [`Pointer::send_bulk`]                         | transaction barrier of that block |
///
/// Copies access memory through a path that is separate from ordinary loads and stores. Threads that wrote the source
/// of a copy must call [`KernelBuilder::proxy_fence`] and then join the thread that issues it. The same fence is
/// necessary between ordinary loads from a buffer and its release to a copy that overwrites it.
///
/// The verifier rejects the following mistakes.
///
///   - A copy that several threads issue, and a bulk group that its thread does not commit or await before it ends.
///   - A store of the same warp to memory that a copy to global memory can still read.
///   - A copy or product from memory with ordinary stores of the same warp that lack the fence or the join.
///
/// It does not see all of these mistakes.
///
///   - It does not compare different roles, copies to another block or addresses that come from memory. It also ignores
///     pointers that a branch or loop chooses from several allocations, unless the rank of the block or the index of
///     the warp decides the branch.
///   - Some threads of a warp may call the fence for others, or the thread that issues the copies may change from one
///     iteration of a loop to the next.
///   - Only the thread that issued a copy waits for its bulk group. Other threads, including those of its warp, must
///     join it behind the wait before they overwrite the source.
///   - In a loop with a wait for bulk groups, a store may overwrite the source of a copy from an earlier iteration if
///     the address of the copy varies between iterations. The verifier assumes that the loop uses a ring of buffers.
///   - A thread may end before its copies have written global memory.
///
/// It rejects three valid kinds of programs.
///
///   - Several warps join at a transaction barrier before one of them hands their stores to a copy. Join them at a
///     [`NamedBarrier`](crate::kernels::ptx::NamedBarrier) instead.
///   - A thread fills one part of an allocation while a copy reads another one, but the distance is only known on the
///     device or differs between iterations of a loop. Use several allocations, constant distances or a host loop. A
///     loop with waits is accepted if the address of its copies varies.
///   - The thread that issues the copies of a loop may retire inside that loop. Let it leave the loop first.
///
/// [`permute_offset`]: crate::CudaTensorMapSwizzle::permute_offset
#[derive(Copy, Clone, Debug)]
pub struct TensorTiles<'k, T, const RANK: usize> {
    /// Descriptor of the tensor.
    map: TensorMap<'k>,

    /// Extents of a tile, starting with the innermost dimension.
    extents: [u32; RANK],

    /// Element type of the tensor.
    marker: PhantomData<T>,
}

impl<'k, T: Element, const RANK: usize> TensorTiles<'k, T, RANK> {
    /// Returns the size of a tile in bytes, which is also the number of bytes that a load reports to its barrier.
    pub fn bytes(self) -> u32 {
        let size = |bytes: u32, extent: &u32| bytes.saturating_mul(*extent);
        self.extents.iter().fold(T::TYPE.size_bytes(), size)
    }

    /// Loads the tile at `coordinates` into shared memory and reports its bytes to `barrier`. Elements outside the
    /// tensor arrive as the fill value and still count toward the bytes. A coordinate can be negative, written as the
    /// `u32` value with the same bits.
    ///
    /// In a cluster of two blocks, the barrier can reside in the
    /// [other block](crate::kernels::ptx::TransactionBarrier::in_cluster_block), so that one generation covers the
    /// tiles of both blocks.
    #[track_caller]
    pub fn load(
        self,
        coordinates: [Value<'k, u32>; RANK],
        destination: Pointer<'k, Shared, T>,
        barrier: TransactionBarrier<'k>,
    ) {
        let kernel = self.map.kernel();
        if barrier.is_remote() && kernel.blocks_per_cluster() != 2 {
            let message = "a tile can report to the barrier of another block only in a cluster of two blocks";
            kernel.fail("cp.async.bulk.tensor", message.to_string());
        }

        let (barrier, inputs) = barrier.reference(2 + RANK);
        self.record_load(coordinates, destination, barrier, inputs);
    }

    /// Loads the tile at `coordinates` into the shared memory of every block of the cluster whose bit is set in
    /// `blocks`. Each of them receives the tile at the offset of `destination` and the bytes at its own `barrier`.
    #[track_caller]
    pub fn load_multicast(
        self,
        coordinates: [Value<'k, u32>; RANK],
        destination: Pointer<'k, Shared, T>,
        barrier: TransactionBarrier<'k>,
        blocks: u16,
    ) {
        let mask = self.map.kernel().value(blocks).operand();
        let (barrier, inputs) = barrier.multicast_reference(2 + RANK, mask);
        self.record_load(coordinates, destination, barrier, inputs);
    }

    /// Stores the tile in shared memory at `coordinates` as part of the open bulk group. Unlike those of a load, the
    /// coordinates must not be negative.
    ///
    /// Elements beyond the end of the tensor are skipped, but the end of the innermost dimension is rounded up to a
    /// multiple of 16 bytes. A store into a tensor with 13 `f32` elements in that dimension can therefore overwrite the
    /// three elements behind them. Loads are exact and fill these elements like all others outside the tensor.
    #[track_caller]
    pub fn store(self, source: Pointer<'k, Shared, T>, coordinates: [Value<'k, u32>; RANK]) {
        self.record_store(source, coordinates, None);
    }

    /// Adds the tile in shared memory to the elements at `coordinates` as part of the open bulk group. Each element is
    /// updated atomically on its own, so several blocks can add into the same tile in any order. The rules for the
    /// coordinates and the end of the tensor are those of [`Self::store`], including the rounding to 16 bytes. Elements
    /// are 32-bit or 64-bit numbers other than `i64`, or 16-bit floating-point numbers.
    #[track_caller]
    pub fn add(self, source: Pointer<'k, Shared, T>, coordinates: [Value<'k, u32>; RANK]) {
        self.record_store(source, coordinates, Some(T::TYPE));
    }

    /// Records a load.
    #[track_caller]
    fn record_load(
        self,
        coordinates: [Value<'k, u32>; RANK],
        destination: Pointer<'k, Shared, T>,
        barrier: BarrierReference,
        barrier_inputs: Vec<Operand>,
    ) {
        let bytes = self.bytes();
        let operation = BulkCopyOperation::LoadTile { rank: RANK as u32, bytes, barrier };
        let mut inputs = self.inputs(&operation, destination, coordinates);
        inputs.extend(barrier_inputs);
        self.map.kernel().record(Operation::BulkCopy(operation), inputs);
    }

    /// Records a store.
    #[track_caller]
    fn record_store(
        self,
        source: Pointer<'k, Shared, T>,
        coordinates: [Value<'k, u32>; RANK],
        addition: Option<ElementType>,
    ) {
        let operation = BulkCopyOperation::StoreTile { rank: RANK as u32, bytes: self.bytes(), addition };
        if coordinates.into_iter().filter_map(known_coordinate).any(|coordinate| coordinate < 0) {
            let message = "a tile in global memory cannot start at a negative coordinate".to_string();
            self.map.kernel().fail(&operation.mnemonic(), message);
        }

        let inputs = self.inputs(&operation, source, coordinates);
        self.map.kernel().record(Operation::BulkCopy(operation), inputs);
    }

    /// Returns the shared memory, the descriptor and the coordinates of a copy.
    #[track_caller]
    fn inputs(
        self,
        operation: &BulkCopyOperation,
        shared: Pointer<'k, Shared, T>,
        coordinates: [Value<'k, u32>; RANK],
    ) -> Vec<Operand> {
        let innermost = coordinates.first().copied().and_then(known_coordinate).unwrap_or(0);
        if innermost.cast_unsigned().wrapping_mul(T::TYPE.size_bytes()) % BULK_ALIGNMENT != 0 {
            let message = format!(
                "a tile starts at a multiple of {BULK_ALIGNMENT} bytes in the innermost dimension, got element \
                 {innermost}",
            );
            self.map.kernel().fail(&operation.mnemonic(), message);
        }

        let memory = shared.memory(&operation.mnemonic(), self.bytes(), TILE_ALIGNMENT);
        [memory, Operand::Register(self.map.address())]
            .into_iter()
            .chain(coordinates.map(Value::operand))
            .collect()
    }
}

impl<'k, T: Element> Pointer<'k, Shared, T> {
    /// Copies `count` elements from global memory to this address and reports their bytes to `barrier`. Both addresses
    /// and the number of bytes must be multiples of 16.
    #[track_caller]
    pub fn load_bulk(self, source: Pointer<'k, Global, T>, count: u32, barrier: TransactionBarrier<'k>) {
        barrier.require_own_block("cp.async.bulk");
        let bytes = count.saturating_mul(T::TYPE.size_bytes());
        let (barrier, barrier_inputs) = barrier.reference(2);
        let operation = BulkCopyOperation::Load { bytes, barrier };
        let mnemonic = operation.mnemonic();
        let mut inputs =
            vec![self.memory(&mnemonic, bytes, BULK_ALIGNMENT), source.memory(&mnemonic, bytes, BULK_ALIGNMENT)];
        inputs.extend(barrier_inputs);
        self.kernel().record(Operation::BulkCopy(operation), inputs);
    }

    /// Copies `count` elements from this address to global memory as part of the open bulk group. Both addresses and
    /// the number of bytes must be multiples of 16.
    #[track_caller]
    pub fn store_bulk(self, destination: Pointer<'k, Global, T>, count: u32) {
        self.record_store(destination, count, None);
    }

    /// Adds `count` elements at this address to those in global memory as part of the open bulk group. Each element is
    /// updated atomically on its own, so several blocks can add into the same array in any order. Both addresses and
    /// the number of bytes must be multiples of 16. The element types are those of [`TensorTiles::add`].
    #[track_caller]
    pub fn add_bulk(self, destination: Pointer<'k, Global, T>, count: u32) {
        self.record_store(destination, count, Some(T::TYPE));
    }

    /// Copies `count` elements from this address to the shared memory of another block and reports their bytes to
    /// `barrier` in the same block. Both addresses and the number of bytes must be multiples of 16.
    #[track_caller]
    pub fn send_bulk(self, destination: Pointer<'k, ClusterShared, T>, count: u32, barrier: TransactionBarrier<'k>) {
        if !barrier.is_remote() {
            let message = "the barrier must reside in the block that receives the bytes, so select it with \
                           `in_cluster_block`"
                .to_string();
            self.kernel().fail("cp.async.bulk", message);
        }

        let bytes = count.saturating_mul(T::TYPE.size_bytes());
        let (barrier, barrier_inputs) = barrier.reference(2);
        let operation = BulkCopyOperation::Send { bytes, barrier };
        let mnemonic = operation.mnemonic();
        let mut inputs =
            vec![self.memory(&mnemonic, bytes, BULK_ALIGNMENT), destination.memory(&mnemonic, bytes, BULK_ALIGNMENT)];
        inputs.extend(barrier_inputs);
        self.kernel().record(Operation::BulkCopy(operation), inputs);
    }

    /// Records a copy to global memory.
    #[track_caller]
    fn record_store(self, destination: Pointer<'k, Global, T>, count: u32, addition: Option<ElementType>) {
        let bytes = count.saturating_mul(T::TYPE.size_bytes());
        let operation = BulkCopyOperation::Store { bytes, addition };
        let mnemonic = operation.mnemonic();
        let inputs =
            vec![self.memory(&mnemonic, bytes, BULK_ALIGNMENT), destination.memory(&mnemonic, bytes, BULK_ALIGNMENT)];
        self.kernel().record(Operation::BulkCopy(operation), inputs);
    }
}

impl<'k> KernelBuilder<'k> {
    /// Closes the open bulk group of the executing thread, which contains its copies to global memory since the
    /// previous call. The thread that issued the copies must execute this function and the waits.
    #[track_caller]
    pub fn commit_bulk_group(self) {
        self.record(Operation::BulkCopy(BulkCopyOperation::CommitGroup), vec![]);
    }

    /// Waits until at most the latest `remaining` committed bulk groups of the executing thread still read their
    /// sources. The thread can then overwrite the shared memory of the other groups. Other threads must join it first.
    /// The copies can still write global memory behind this wait. PTX does not say whether they finish if the kernel
    /// ends first, so end the thread with [`Self::wait_for_bulk_writes`].
    #[track_caller]
    pub fn wait_for_bulk_reads(self, remaining: u32) {
        self.record(Operation::BulkCopy(BulkCopyOperation::WaitForGroups { remaining, writes: false }), vec![]);
    }

    /// Waits until at most the latest `remaining` committed bulk groups of the executing thread still write global
    /// memory. They have then also read their sources, as after [`Self::wait_for_bulk_reads`].
    #[track_caller]
    pub fn wait_for_bulk_writes(self, remaining: u32) {
        self.record(Operation::BulkCopy(BulkCopyOperation::WaitForGroups { remaining, writes: true }), vec![]);
    }

    /// Orders earlier ordinary accesses of the executing thread to shared memory before later accesses of bulk copies
    /// and tensor cores. The hardware needs a following join or arrival to extend the order to other threads.
    #[track_caller]
    pub fn proxy_fence(self) {
        self.record(Operation::BulkCopy(BulkCopyOperation::ProxyFence), vec![]);
    }
}

/// Returns the coordinate as a signed number if it is known while tracing.
fn known_coordinate(coordinate: Value<'_, u32>) -> Option<i32> {
    match coordinate.operand() {
        Operand::Constant { bits, .. } => Some((bits as u32).cast_signed()),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use std::array::from_fn;

    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use crate::kernels::ptx::instructions::registers::{Axis, SpecialRegister};
    use crate::kernels::ptx::instructions::transaction_barriers::Cursor;
    use crate::kernels::ptx::tests::{Device, error, program_instructions, trace_error};
    use crate::kernels::ptx::types::{BF16, F16};
    use crate::kernels::ptx::{Error, KernelSignature, Program, WarpLayout};
    use crate::{CudaKernelArgument, CudaScalarType, CudaTensorMapLayout, CudaTensorMapSwizzle};

    use super::*;

    /// Number of rows of the tiles in the tests.
    const ROWS: u32 = 16;

    /// Roles of [`pipeline_program`].
    #[derive(Copy, Clone, Debug, PartialEq, Eq)]
    enum Role {
        /// Warp that loads tiles.
        Load,

        /// Warps that transform and store tiles.
        Compute,
    }

    /// Returns a program in which each block copies the tile at its position between two tensors. It also stores the
    /// bytes of the tile in the order of shared memory.
    fn tile_program(columns: u32) -> Result<Program, Error> {
        let mut signature = KernelSignature::new("tiles");
        let input = signature.tensor_map("input");
        let output = signature.tensor_map("output");
        let image = signature.pointer::<BF16>("image", 16);
        Program::trace(&signature, &WarpLayout::uniform(1), |k| {
            let tile = k.shared::<BF16>(columns * ROWS, 1024);
            let full = k.transaction_barrier(1);
            k.initialize_transaction_barriers();

            let input = k.parameter(input);
            let tiles = input.tiles::<BF16, 2>([columns, ROWS]);
            let block = [Axis::X, Axis::Y].map(|axis| k.special(SpecialRegister::BlockIndex(axis)));
            let coordinates = [block[0] * columns, block[1] * ROWS];
            let leader = k.elect();
            k.when(leader, || {
                input.prefetch();
                full.arrive_expecting(tiles.bytes());
                tiles.load(coordinates, tile, full);
            });
            let _ = full.wait(Cursor::new(k));

            let position = (block[1] * k.special(SpecialRegister::BlockCount(Axis::X)) + block[0]) * (columns * ROWS);
            k.when(leader, || {
                k.parameter(output).tiles::<BF16, 2>([columns, ROWS]).store(tile, coordinates);
                tile.store_bulk(k.parameter(image).offset(position).assume_aligned(16), columns * ROWS);
                k.commit_bulk_group();
                k.wait_for_bulk_writes(0);
            });
            Ok(())
        })
    }

    /// Returns a program that adds one to every element of a sequence of tiles. Loads use a ring of three slots, and
    /// stores alternate between two buffers.
    fn pipeline_program() -> Result<Program, Error> {
        let mut signature = KernelSignature::new("pipeline");
        let input = signature.tensor_map("input");
        let output = signature.tensor_map("output");
        let count = signature.scalar::<u32>("count");
        let layout = WarpLayout::new().with_role(0..1, Role::Load).with_role(1..3, Role::Compute);
        Program::trace(&signature, &layout, |k| {
            let count = k.parameter(count);
            let source = k.shared::<f32>(3 * 256, 128);
            let results = k.shared::<f32>(2 * 256, 128);
            let empty = k.transaction_barriers::<3>(2);
            let full = k.transaction_barriers::<3>(1).with_release(empty);
            let computed = k.named_barrier([Role::Compute]);
            k.initialize_transaction_barriers();

            k.on(Role::Load, || {
                let tiles = k.parameter(input).tiles::<f32, 2>([32, 8]);
                let leader = k.elect();
                k.repeat((k.value(0u32), Cursor::released(k)), |iteration, (index, free)| {
                    iteration.exit_when(index.equal(count), (index, free));
                    let next = empty.wait(free);
                    k.when(leader, || {
                        full.slot(free).arrive_expecting(tiles.bytes());
                        let slot = source.offset(free.slot() * 256).assume_aligned(128);
                        tiles.load([k.value(0), index * 8], slot, full.slot(free));
                    });
                    (index + 1, next)
                });
            });

            k.on(Role::Compute, || {
                let tiles = k.parameter(output).tiles::<f32, 2>([32, 8]);
                let leader = k.elect();
                let writer = k.special(SpecialRegister::ThreadIndex).equal(32);
                let thread = k.special(SpecialRegister::ThreadIndex) - 32;
                k.repeat((k.value(0u32), Cursor::new(k)), |iteration, (index, ready)| {
                    iteration.exit_when(index.equal(count), (index, ready));
                    let next = full.wait(ready);
                    let slot = source.offset(ready.slot() * 256 + thread * 4).assume_aligned(16);
                    let values = slot.load_vector::<4>();
                    k.proxy_fence();
                    k.warp_barrier();
                    k.when(leader, || empty.slot(ready).arrive());

                    // The copy of the previous tile can still read the other buffer.
                    k.when(writer, || k.wait_for_bulk_reads(1));
                    computed.join();
                    let buffer = results.offset((index & 1) * 256).assume_aligned(128);
                    buffer.offset(thread * 4).assume_aligned(16).store_vector(values.map(|value| value + 1.0));
                    k.proxy_fence();
                    computed.join();
                    k.when(writer, || {
                        tiles.store(buffer, [k.value(0), index * 8]);
                        k.commit_bulk_group();
                    });
                    (index + 1, next)
                });
                k.when(writer, || k.wait_for_bulk_writes(0));
            });
            Ok(())
        })
    }

    /// Returns a program for pairs of blocks. The first block loads a tile for both of them. Both blocks then load a
    /// second tile, and the first block waits for the two copies together. Finally they exchange the first tile.
    fn cluster_program() -> Result<Program, Error> {
        let mut signature = KernelSignature::new("cluster");
        let input = signature.tensor_map("input");
        let output = signature.pointer::<f32>("output", 16);
        Program::trace(&signature, &WarpLayout::uniform(1).with_blocks_per_cluster(2), |k| {
            let shared = k.shared::<f32>(256, 128);
            let own = k.shared::<f32>(256, 128);
            let received = k.shared::<f32>(256, 128);
            let shared_full = k.transaction_barrier(1);
            let pair_full = k.transaction_barrier(1);
            let received_full = k.transaction_barrier(1);
            k.initialize_transaction_barriers();

            let tiles = k.parameter(input).tiles::<f32, 2>([32, 8]);
            let rank = k.special(SpecialRegister::ClusterBlockRank);
            let leader = k.elect();
            k.when(leader, || {
                shared_full.arrive_expecting(tiles.bytes());
                k.when(rank.equal(0), || {
                    tiles.load_multicast([k.value(0), k.value(0)], shared, shared_full, 0b11);
                    pair_full.arrive_expecting(2 * tiles.bytes());
                });
                tiles.load([k.value(0), rank * 8 + 8], own, pair_full.in_cluster_block(0));
            });

            let _ = shared_full.wait(Cursor::new(k));
            k.when(leader, || {
                let other = rank ^ 1;
                let barrier = received_full.in_cluster_block(other);
                barrier.arrive_expecting(1024);
                shared.send_bulk(received.in_cluster_block(other), 256, barrier);
            });
            let _ = received_full.wait(Cursor::new(k));

            let output = k.parameter(output);
            let thread = k.special(SpecialRegister::WarpThreadIndex) * 8;
            for step in 0..2 {
                let position = thread + step * 4;
                for (source, index) in [(shared, rank), (received, rank + 2)] {
                    let values = source.offset(position).assume_aligned(16).load_vector::<4>();
                    output.offset(index * 256 + position).assume_aligned(16).store_vector(values);
                }
            }

            // The first block reads the second tile of both blocks.
            k.when(rank.equal(0), || {
                let _ = pair_full.wait(Cursor::new(k));
                for block in 0..2 {
                    for step in 0..2 {
                        let position = thread + step * 4;
                        let source = own.in_cluster_block(block).offset(position).assume_aligned(16);
                        let target = output.offset((4 + block) * 256).offset(position).assume_aligned(16);
                        target.store_vector(source.load_vector::<4>());
                    }
                }
            });
            k.arrive_at_cluster_barrier();
            k.wait_for_cluster_barrier();
            Ok(())
        })
    }

    /// Returns a program in which each block copies 128 numbers from one array to another through shared memory.
    fn linear_program() -> Result<Program, Error> {
        let mut signature = KernelSignature::new("linear");
        let input = signature.pointer::<f32>("input", 16);
        let output = signature.pointer::<f32>("output", 16);
        Program::trace(&signature, &WarpLayout::uniform(1), |k| {
            let buffer = k.shared::<f32>(128, 16);
            let full = k.transaction_barrier(1);
            k.initialize_transaction_barriers();

            let first = k.special(SpecialRegister::BlockIndex(Axis::X)) * 128;
            let leader = k.special(SpecialRegister::WarpThreadIndex).equal(0);
            k.when(leader, || {
                full.arrive_expecting(512);
                buffer.load_bulk(k.parameter(input).offset(first).assume_aligned(16), 128, full);
            });
            let _ = full.wait(Cursor::new(k));

            k.when(leader, || {
                buffer.store_bulk(k.parameter(output).offset(first).assume_aligned(16), 128);
                k.commit_bulk_group();
                k.wait_for_bulk_writes(0);
            });
            Ok(())
        })
    }

    /// Returns a program in which each block adds its row of 32 numbers to one row in global memory and to one tile.
    fn addition_program<T: Element>() -> Result<Program, Error> {
        let mut signature = KernelSignature::new("additions");
        let input = signature.pointer::<T>("input", 16);
        let sums = signature.pointer::<T>("sums", 16);
        let tile = signature.tensor_map("tile");
        Program::trace(&signature, &WarpLayout::uniform(1), |k| {
            let values = k.shared::<T>(32, 128);
            let full = k.transaction_barrier(1);
            k.initialize_transaction_barriers();

            let leader = k.elect();
            k.when(leader, || {
                let row = k.parameter(input).offset(k.special(SpecialRegister::BlockIndex(Axis::X)) * 32);
                full.arrive_expecting(32 * T::TYPE.size_bytes());
                values.load_bulk(row.assume_aligned(16), 32, full);
            });
            let _ = full.wait(Cursor::new(k));

            k.when(leader, || {
                values.add_bulk(k.parameter(sums), 32);
                k.parameter(tile).tiles::<T, 1>([32]).add(values, [k.value(0)]);
                k.commit_bulk_group();
                k.wait_for_bulk_writes(0);
            });
            Ok(())
        })
    }

    /// Adds rows of small numbers to rows and tiles of ones, with `encode` as the conversion of the element type.
    fn check_addition<T: Element>(device: &Device, r#type: CudaScalarType, encode: impl Fn(u16) -> T) {
        let size = T::TYPE.size_bytes() as usize;
        let upload = |values: &[u16]| {
            let bytes = |value: &u16| encode(*value).to_bits().to_le_bytes()[..size].to_vec();
            values.iter().flat_map(bytes).collect::<Vec<_>>()
        };

        let rows = 4;
        let input = (0..32 * rows).map(|index| index % 32 + index / 32 + 1).collect::<Vec<_>>();
        let input = device.upload(&upload(&input));
        let [sums, tile] = [1, 2].map(|start| device.upload(&upload(&[start; 32])));
        let layout = CudaTensorMapLayout::new(r#type, [32], [], [32]);
        let map = device.launcher().encode_tensor_map(tile, &layout).unwrap();
        let arguments = vec![input.into(), sums.into(), CudaKernelArgument::from(map)];
        device.launch(addition_program::<T>().unwrap(), [u32::from(rows), 1, 1], arguments);

        // The numbers of the rows add up to 10 in the first column and grow by 4 with each further one.
        for (target, start) in [(sums, 1), (tile, 2)] {
            let expected = upload(&(0..32).map(|column| start + 10 + 4 * column).collect::<Vec<_>>());
            assert_eq!(device.download::<u8>(target, 32 * size), expected, "{}", T::TYPE);
        }
    }

    /// Returns a program that stores a tile of ones at the start of one tensor and adds it to another one. It also
    /// loads the first tile of a third tensor and stores its elements in the order of shared memory.
    fn end_program<T: Element>(one: T) -> Result<Program, Error> {
        let mut signature = KernelSignature::new("ends");
        let [stored, added, loaded] = ["stored", "added", "loaded"].map(|name| signature.tensor_map(name));
        let image = signature.pointer::<T>("image", 16);
        Program::trace(&signature, &WarpLayout::uniform(1), |k| {
            let [ones, buffer] = [(); 2].map(|_| k.shared::<T>(32, 128));
            let full = k.transaction_barrier(1);
            k.initialize_transaction_barriers();

            let leader = k.elect();
            ones.offset(k.special(SpecialRegister::WarpThreadIndex)).store(k.value(one));
            k.proxy_fence();
            k.block_barrier().join();

            let [stored, added, loaded] = [stored, added, loaded].map(|map| k.parameter(map).tiles::<T, 2>([16, 2]));
            let start = [k.value(0); 2];
            k.when(leader, || {
                full.arrive_expecting(loaded.bytes());
                loaded.load(start, buffer, full);
            });
            let _ = full.wait(Cursor::new(k));

            k.when(leader, || {
                stored.store(ones, start);
                added.add(ones, start);
                buffer.store_bulk(k.parameter(image), 32);
                k.commit_bulk_group();
                k.wait_for_bulk_writes(0);
            });
            Ok(())
        })
    }

    /// Runs [`end_program`] on tensors with one row of 13 elements and checks that stores and additions also change the
    /// elements up to the next multiple of 16 bytes, while loads do not return them.
    fn check_end<T: Element>(device: &Device, r#type: CudaScalarType, [one, two]: [T; 2]) {
        let size = T::TYPE.size_bytes() as usize;
        let bytes = |values: &[T]| {
            values.iter().flat_map(|value| value.to_bits().to_le_bytes()[..size].to_vec()).collect::<Vec<_>>()
        };

        // The arrays have space for the whole tile, although the tensors end within its first row.
        let array = bytes(&[one; 32]);
        let zeros = vec![0u8; array.len()];
        let arrays = [&zeros, &array, &array].map(|values| device.upload(values));
        let [stored, added, _] = arrays;
        let image = device.upload(&array);
        let layout = CudaTensorMapLayout::new(r#type, [13, 1], [16 * size as u64], [16, 2]);
        let maps = arrays.map(|array| device.launcher().encode_tensor_map(array, &layout).unwrap());
        let arguments = maps.map(CudaKernelArgument::from).into_iter().chain([image.into()]).collect();
        device.launch(end_program(one).unwrap(), [1; 3], arguments);

        let end = (13 * size).next_multiple_of(16);
        let first = |count: usize, changed: &[u8], others: &[u8]| [&changed[..count], &others[count..]].concat();
        assert_eq!(device.download::<u8>(stored, array.len()), first(end, &array, &zeros), "{}", T::TYPE);
        assert_eq!(device.download::<u8>(added, array.len()), first(end, &bytes(&[two; 32]), &array), "{}", T::TYPE);
        assert_eq!(device.download::<u8>(image, array.len()), first(13 * size, &array, &zeros), "{}", T::TYPE);
    }

    /// Returns a program in which each block loads one tile of a tensor and stores its elements in the order of shared
    /// memory. The first tile starts `shift` elements before the tensor. Without a shift, the program also copies the
    /// tile to a second tensor and adds it to a third one. With a shift, it loads the tile by a multicast, which also
    /// works for the only block of a cluster.
    fn rank_program<const RANK: usize>(
        extents: [u32; RANK],
        tile: [u32; RANK],
        shift: [u32; RANK],
    ) -> Result<Program, Error> {
        let mut signature = KernelSignature::new("ranks");
        let [input, output, sums] = ["input", "output", "sums"].map(|name| signature.tensor_map(name));
        let image = signature.pointer::<f32>("image", 16);
        Program::trace(&signature, &WarpLayout::uniform(1), |k| {
            let size = tile.iter().product::<u32>();
            let buffer = k.shared::<f32>(size, 128);
            let full = k.transaction_barrier(1);
            k.initialize_transaction_barriers();

            let block = k.special(SpecialRegister::BlockIndex(Axis::X));
            let mut remaining = block;
            let coordinates = from_fn(|dimension| {
                let tiles = (extents[dimension] + shift[dimension]).div_ceil(tile[dimension]);
                let index = remaining % tiles;
                remaining = remaining / tiles;
                index * tile[dimension] - shift[dimension]
            });

            let leader = k.elect();
            k.when(leader, || {
                full.arrive_expecting(4 * size);
                let tiles = k.parameter(input).tiles(tile);
                if shift == [0; RANK] {
                    tiles.load(coordinates, buffer, full);
                } else {
                    tiles.load_multicast(coordinates, buffer, full, 1);
                }
            });
            let _ = full.wait(Cursor::new(k));

            k.when(leader, || {
                if shift == [0; RANK] {
                    k.parameter(output).tiles(tile).store(buffer, coordinates);
                    k.parameter(sums).tiles(tile).add(buffer, coordinates);
                }
                buffer.store_bulk(k.parameter(image).offset(block * size).assume_aligned(16), size);
                k.commit_bulk_group();
                k.wait_for_bulk_writes(0);
            });
            Ok(())
        })
    }

    /// Runs [`rank_program`] on a tensor with the elements 1, 2, 3 and so on and compares all results.
    fn check_rank<const RANK: usize>(device: &Device, extents: [u32; RANK], tile: [u32; RANK], shift: [u32; RANK]) {
        let count = extents.iter().product::<u32>() as usize;
        let input = (1..=count).map(|value| value as f32).collect::<Vec<_>>();
        let tiles: [usize; RANK] =
            from_fn(|dimension| (extents[dimension] + shift[dimension]).div_ceil(tile[dimension]) as usize);
        let (blocks, size) = (tiles.iter().product::<usize>(), tile.iter().product::<u32>() as usize);
        let [source, target, sums] =
            [input.clone(), vec![0.0; count], vec![0.5; count]].map(|values| device.upload(&values));
        let image = device.upload(&vec![-1f32; blocks * size]);

        let mut strides = vec![4u64];
        extents.iter().for_each(|extent| strides.push(strides[strides.len() - 1] * u64::from(*extent)));
        let layout = CudaTensorMapLayout::new(CudaScalarType::F32, extents.map(u64::from), &strides[1..RANK], tile);
        let maps = [source, target, sums].map(|array| device.launcher().encode_tensor_map(array, &layout).unwrap());
        let arguments = maps.map(CudaKernelArgument::from).into_iter().chain([image.into()]).collect();
        device.launch(rank_program(extents, tile, shift).unwrap(), [blocks as u32, 1, 1], arguments);

        if shift == [0; RANK] {
            assert_eq!(device.download::<f32>(target, count), input);
            let expected = input.iter().map(|value| value + 0.5).collect::<Vec<_>>();
            assert_eq!(device.download::<f32>(sums, count), expected);
        }

        // Elements outside the tensor arrive as zeros.
        let expected = (0..blocks * size).map(|index| {
            let (mut block, mut element, mut value, mut stride) = (index / size, index % size, 1, 1);
            for dimension in 0..RANK {
                let (extent, tile) = (extents[dimension] as usize, tile[dimension] as usize);
                let position = block % tiles[dimension] * tile + element % tile;
                let Some(position) =
                    position.checked_sub(shift[dimension] as usize).filter(|position| *position < extent)
                else {
                    return 0.0;
                };
                value += position * stride;
                stride *= extent;
                block /= tiles[dimension];
                element /= tile;
            }
            value as f32
        });
        assert_eq!(device.download::<f32>(image, blocks * size), expected.collect::<Vec<_>>());
    }

    #[test]
    fn test_bulk_copy_operation_mnemonic() {
        let cases = [
            (ElementType::U32, "u32"),
            (ElementType::U64, "u64"),
            (ElementType::I32, "s32"),
            (ElementType::F16, "noftz.f16"),
            (ElementType::BF16, "noftz.bf16"),
            (ElementType::F32, "f32"),
            (ElementType::F64, "f64"),
        ];
        for (r#type, suffix) in cases {
            let operation = BulkCopyOperation::Store { bytes: 16, addition: Some(r#type) };
            assert_eq!(operation.validate(), Ok(()));
            let expected = format!("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.{suffix}");
            assert_eq!(operation.mnemonic(), expected);
        }
    }

    #[test]
    fn test_bulk_copy_operation_validate() {
        let barrier = BarrierReference::new(0, 0, BarrierBlocks::Own);
        let load = |bytes| BulkCopyOperation::Load { bytes, barrier };
        assert_eq!(load(MAXIMUM_TRANSACTION_COUNT - 15).validate(), Ok(()));
        for bytes in [0, 24, 1 << 20] {
            let message = format!("a bulk copy moves a multiple of 16 bytes up to 1048575, got {bytes}");
            assert_eq!(load(bytes).validate(), Err(message));
        }

        for rank in [0, 6] {
            let message = format!("a tile has between 1 and 5 dimensions, got {rank}");
            assert_eq!(BulkCopyOperation::LoadTile { rank, bytes: 16, barrier }.validate(), Err(message));
        }

        let addition = Some(ElementType::U16);
        let message = "a bulk copy cannot add `u16` elements".to_string();
        assert_eq!(BulkCopyOperation::StoreTile { rank: 1, bytes: 16, addition }.validate(), Err(message.clone()));
        assert_eq!(BulkCopyOperation::Store { bytes: 16, addition }.validate(), Err(message));
    }

    #[test]
    fn test_tensor_tiles_load() {
        assert_eq!(
            program_instructions(tile_program(64)),
            indoc! {"
            mov.u32 %r1, %tid.x;
            setp.eq.u32 %p1, %r1, 0;
            @%p1 mbarrier.init.shared.b64 [ryft_shared+2048], 1;
            fence.mbarrier_init.release.cluster;
            bar.sync 0, 32;
            mov.b64 %rd1, tiles_input;
            cvta.param.u64 %rd1, %rd1;
            mov.u32 %r2, %ctaid.x;
            mov.u32 %r3, %ctaid.y;
            mul.lo.u32 %r4, %r2, 64;
            mul.lo.u32 %r5, %r3, 16;
            elect.sync _|%p2, -1;
            @!%p2 bra $L2;
            prefetch.tensormap [%rd1];
            mbarrier.arrive.expect_tx.shared.b64 _, [ryft_shared+2048], 2048;
            cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [ryft_shared], [%rd1, {%r4, %r5}], [ryft_shared+2048];
            $L2:
            $L3:
            .pragma \"nounroll\";
            mbarrier.try_wait.parity.shared.b64 %p3, [ryft_shared+2048], 0, 10000000;
            @!%p3 bra.uni $L3;
            $L4:
            mov.u32 %r6, %nctaid.x;
            mul.lo.u32 %r7, %r3, %r6;
            add.u32 %r8, %r7, %r2;
            mul.lo.u32 %r9, %r8, 1024;
            @!%p2 bra $L6;
            mov.b64 %rd2, tiles_output;
            cvta.param.u64 %rd2, %rd2;
            cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group [%rd2, {%r4, %r5}], [ryft_shared];
            ld.param.b64 %rd3, [tiles_image];
            mul.wide.u32 %rd4, %r9, 2;
            add.u64 %rd5, %rd3, %rd4;
            cp.async.bulk.global.shared::cta.bulk_group [%rd5], [ryft_shared], 2048;
            cp.async.bulk.commit_group;
            cp.async.bulk.wait_group 0;
            $L6:
        "}
        );

        // The hardware stops a kernel that copies a tile from another position.
        let mut signature = KernelSignature::new("load");
        let input = signature.tensor_map("input");
        let program = Program::trace(&signature, &WarpLayout::uniform(1), |k| {
            let (buffer, full) = (k.shared::<f32>(256, 128), k.transaction_barrier(1));
            k.initialize_transaction_barriers();
            k.parameter(input).tiles([32, 8]).load([k.value(1), k.value(0)], buffer, full);
            Ok(())
        });
        let message = "a tile starts at a multiple of 16 bytes in the innermost dimension, got element 1";
        assert_eq!(error(program).2, message);

        // The hardware can report to another block only within a pair.
        for blocks_per_cluster in [1, 4] {
            let mut signature = KernelSignature::new("report");
            let input = signature.tensor_map("input");
            let layout = WarpLayout::uniform(1).with_blocks_per_cluster(blocks_per_cluster);
            let program = Program::trace(&signature, &layout, |k| {
                let (buffer, full) = (k.shared::<f32>(256, 128), k.transaction_barrier(1));
                k.initialize_transaction_barriers();
                let tiles = k.parameter(input).tiles([32, 8]);
                tiles.load([k.value(0), k.value(0)], buffer, full.in_cluster_block(0));
                Ok(())
            });
            let message = "a tile can report to the barrier of another block only in a cluster of two blocks";
            assert_eq!(error(program), ("cp.async.bulk.tensor".to_string(), None, message.to_string()));
        }
    }

    #[test]
    fn test_tensor_tiles_load_multicast() {
        // The rest of the program only shows the results.
        let instructions = program_instructions(cluster_program());
        let (copies, _) = instructions.split_once("ld.param.b64").unwrap();
        assert_eq!(
            copies,
            indoc! {"
            mov.u32 %r1, %tid.x;
            setp.eq.u32 %p1, %r1, 0;
            @!%p1 bra $L2;
            mbarrier.init.shared.b64 [ryft_shared+3072], 1;
            mbarrier.init.shared.b64 [ryft_shared+3080], 1;
            mbarrier.init.shared.b64 [ryft_shared+3088], 1;
            $L2:
            fence.mbarrier_init.release.cluster;
            barrier.cluster.arrive.release;
            barrier.cluster.wait.acquire;
            mov.b64 %rd1, cluster_input;
            cvta.param.u64 %rd1, %rd1;
            mov.u32 %r2, %cluster_ctarank;
            elect.sync _|%p2, -1;
            @!%p2 bra $L4;
            mbarrier.arrive.expect_tx.shared.b64 _, [ryft_shared+3072], 1024;
            setp.eq.u32 %p3, %r2, 0;
            @!%p3 bra.uni $L6;
            mov.b16 %rs1, 3;
            cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [ryft_shared], [%rd1, {0, 0}], [ryft_shared+3072], %rs1;
            mbarrier.arrive.expect_tx.shared.b64 _, [ryft_shared+3080], 2048;
            $L6:
            mul.lo.u32 %r3, %r2, 8;
            add.u32 %r4, %r3, 8;
            mov.b32 %r5, ryft_shared;
            add.u32 %r6, %r5, 3080;
            mapa.shared::cluster.u32 %r7, %r6, 0;
            cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.cta_group::2 [ryft_shared+1024], [%rd1, {0, %r4}], [%r7];
            $L4:
            $L7:
            .pragma \"nounroll\";
            mbarrier.try_wait.parity.shared.b64 %p4, [ryft_shared+3072], 0, 10000000;
            @!%p4 bra.uni $L7;
            $L8:
            @!%p2 bra $L10;
            xor.b32 %r8, %r2, 1;
            mov.b32 %r9, ryft_shared;
            add.u32 %r10, %r9, 3088;
            mapa.shared::cluster.u32 %r11, %r10, %r8;
            mbarrier.arrive.expect_tx.shared::cluster.b64 _, [%r11], 1024;
            add.u32 %r12, %r9, 2048;
            mapa.shared::cluster.u32 %r13, %r12, %r8;
            cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%r13], [ryft_shared], 1024, [%r11];
            $L10:
            $L11:
            .pragma \"nounroll\";
            mbarrier.try_wait.parity.shared.b64 %p5, [ryft_shared+3088], 0, 10000000;
            @!%p5 bra.uni $L11;
            $L12:
        "}
        );
    }

    #[test]
    fn test_tensor_tiles_store() {
        // The hardware stops a kernel that stores at a negative coordinate.
        let instructions = [
            "cp.async.bulk.tensor.1d.global.shared::cta.tile.bulk_group",
            "cp.reduce.async.bulk.tensor.1d.global.shared::cta.add.tile.bulk_group",
        ];
        for (index, instruction) in instructions.into_iter().enumerate() {
            let mut signature = KernelSignature::new("store");
            let output = signature.tensor_map("output");
            let program = Program::trace(&signature, &WarpLayout::uniform(1), |k| {
                let (tiles, source) = (k.parameter(output).tiles::<f32, 1>([32]), k.shared(32, 128));
                let coordinates = [k.value(8u32.wrapping_neg())];
                if index == 0 {
                    tiles.store(source, coordinates)
                } else {
                    tiles.add(source, coordinates)
                }
                Ok(())
            });
            let message = "a tile in global memory cannot start at a negative coordinate";
            assert_eq!(error(program), (instruction.to_string(), None, message.to_string()));
        }
    }

    #[test]
    fn test_pointer_load_bulk() {
        assert_eq!(
            program_instructions(linear_program()),
            indoc! {"
            mov.u32 %r1, %tid.x;
            setp.eq.u32 %p1, %r1, 0;
            @%p1 mbarrier.init.shared.b64 [ryft_shared+512], 1;
            fence.mbarrier_init.release.cluster;
            bar.sync 0, 32;
            mov.u32 %r2, %ctaid.x;
            mul.lo.u32 %r3, %r2, 128;
            mov.u32 %r4, %laneid;
            setp.eq.u32 %p2, %r4, 0;
            @!%p2 bra $L2;
            mbarrier.arrive.expect_tx.shared.b64 _, [ryft_shared+512], 512;
            ld.param.b64 %rd1, [linear_input];
            mul.wide.u32 %rd2, %r3, 4;
            add.u64 %rd3, %rd1, %rd2;
            cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [ryft_shared], [%rd3], 512, [ryft_shared+512];
            $L2:
            $L3:
            .pragma \"nounroll\";
            mbarrier.try_wait.parity.shared.b64 %p3, [ryft_shared+512], 0, 10000000;
            @!%p3 bra.uni $L3;
            $L4:
            @!%p2 bra $L6;
            ld.param.b64 %rd4, [linear_output];
            mul.wide.u32 %rd5, %r3, 4;
            add.u64 %rd6, %rd4, %rd5;
            cp.async.bulk.global.shared::cta.bulk_group [%rd6], [ryft_shared], 512;
            cp.async.bulk.commit_group;
            cp.async.bulk.wait_group 0;
            $L6:
        "}
        );

        // The bytes arrive in the executing block, so another block cannot count them.
        let error = trace_error(|k, data, _| {
            let target = k.shared::<u32>(4, 16);
            target.load_bulk(data, 4, k.transaction_barrier(1).in_cluster_block(0));
        });
        let message = "this instruction needs the transaction barrier of the executing block, so use the handle \
                       without `in_cluster_block`";
        assert_eq!(error, ("cp.async.bulk".to_string(), message.to_string()));
    }

    #[test]
    fn test_pointer_add_bulk() {
        let instructions = program_instructions(addition_program::<BF16>());
        let copies = instructions.lines().filter(|line| line.starts_with("cp.")).collect::<Vec<_>>();
        assert_eq!(
            copies.join("\n") + "\n",
            indoc! {"
            cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [ryft_shared], [%rd3], 64, [ryft_shared+64];
            cp.reduce.async.bulk.global.shared::cta.bulk_group.add.noftz.bf16 [%rd4], [ryft_shared], 64;
            cp.reduce.async.bulk.tensor.1d.global.shared::cta.add.tile.bulk_group [%rd5, {0}], [ryft_shared];
            cp.async.bulk.commit_group;
            cp.async.bulk.wait_group 0;
        "}
        );
    }

    #[test]
    fn test_pointer_send_bulk() {
        let error = trace_error(|k, _, _| {
            let source = k.shared::<u32>(4, 16);
            source.send_bulk(source.in_cluster_block(0), 4, k.transaction_barrier(1));
        });
        let message =
            "the barrier must reside in the block that receives the bytes, so select it with `in_cluster_block`";
        assert_eq!(error, ("cp.async.bulk".to_string(), message.to_string()));
    }

    #[test]
    fn test_kernel_builder_wait_for_bulk_reads() {
        let instructions = program_instructions(pipeline_program());
        let (_, stores) = instructions.split_once("bar.warp.sync -1;\n").unwrap();
        assert_eq!(
            stores,
            indoc! {"
            @%p7 mbarrier.arrive.shared.b64 _, [%r29+5120], 1;
            @%p8 cp.async.bulk.wait_group.read 1;
            bar.sync 0, 64;
            and.b32 %r41, %r21, 1;
            mul.lo.u32 %r42, %r41, 256;
            mul.lo.u32 %r43, %r42, 4;
            add.u32 %r44, %r28, %r43;
            mul.lo.u32 %r45, %r33, 4;
            add.u32 %r46, %r44, %r45;
            add.f32 %r47, %r37, 0f3f800000;
            add.f32 %r48, %r38, 0f3f800000;
            add.f32 %r49, %r39, 0f3f800000;
            add.f32 %r50, %r40, 0f3f800000;
            st.shared.v4.b32 [%r46+3072], {%r47, %r48, %r49, %r50};
            fence.proxy.async.shared::cta;
            bar.sync 0, 64;
            @!%p8 bra $L18;
            mul.lo.u32 %r51, %r21, 8;
            cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group [%rd2, {0, %r51}], [%r44+3072];
            cp.async.bulk.commit_group;
            $L18:
            add.u32 %r52, %r21, 1;
            mov.b32 %r21, %r52;
            mov.b32 %r22, %r30;
            mov.b32 %r23, %r31;
            bra.uni $L13;
            $L14:
            @%p8 cp.async.bulk.wait_group 0;
            $L3:
        "}
        );
    }

    #[test]
    #[ignore = "requires a B200 and ptxas"]
    fn test_tensor_tiles_store_gpu() {
        let device = Device::new();
        let swizzles = [
            (CudaTensorMapSwizzle::None, 64),
            (CudaTensorMapSwizzle::Bytes32, 16),
            (CudaTensorMapSwizzle::Bytes64, 32),
            (CudaTensorMapSwizzle::Bytes128, 64),
        ];
        for (swizzle, columns) in swizzles {
            // The last tile in each dimension extends beyond the tensor.
            let (width, height) = (2 * columns + 8, 2 * ROWS as usize - 3);
            let element = |column: usize, row: usize| (row * width + column + 1) as u16;
            let input = (0..width * height).map(|index| element(index % width, index / width)).collect::<Vec<_>>();
            let source = device.upload(&input);
            let target = device.upload(&vec![0u16; input.len()]);
            let size = columns * ROWS as usize;
            let image = device.upload(&vec![0u16; 6 * size]);

            let dimensions = [width as u64, height as u64];
            let tile = [columns as u32, ROWS];
            let layout = CudaTensorMapLayout::new(CudaScalarType::BF16, dimensions, [2 * width as u64], tile);
            let layout = layout.with_swizzle(swizzle);
            let maps = [source, target].map(|array| device.launcher().encode_tensor_map(array, &layout).unwrap());
            let [first, second] = maps;
            let arguments = vec![CudaKernelArgument::from(first), CudaKernelArgument::from(second), image.into()];
            device.launch(tile_program(columns as u32).unwrap(), [3, 2, 1], arguments);
            assert_eq!(device.download::<u16>(target, input.len()), input);

            // The permutation is its own inverse, so it also leads from shared memory back to the element.
            let image = device.download::<u16>(image, 6 * size);
            for (index, value) in image.into_iter().enumerate() {
                let (tile, position) = (index / size, swizzle.permute_offset((index % size * 2) as u32) as usize / 2);
                let (column, row) = (position % columns, position / columns);
                let (column, row) = (tile % 3 * columns + column, tile / 3 * ROWS as usize + row);
                let expected = if column < width && row < height { element(column, row) } else { 0 };
                assert_eq!(value, expected, "{swizzle:?}: {index}");
            }
        }
    }

    #[test]
    #[ignore = "requires a B200 and ptxas"]
    fn test_tensor_tiles_store_gpu_ranks() {
        // The last tile in each dimension extends beyond the tensor.
        let device = Device::new();
        check_rank(&device, [36], [16], [0]);
        check_rank(&device, [20, 7, 5], [8, 4, 3], [0; 3]);
        check_rank(&device, [20, 7, 5, 4], [8, 4, 3, 3], [0; 4]);
        check_rank(&device, [20, 7, 5, 4, 3], [8, 4, 3, 3, 2], [0; 5]);

        // Loads can also start before the tensor, at a multiple of 16 bytes in the innermost dimension.
        check_rank(&device, [20, 7, 5], [8, 4, 3], [4, 1, 2]);
        check_rank(&device, [20, 7, 5, 4, 3], [8, 4, 3, 3, 2], [4, 3, 1, 2, 1]);
    }

    #[test]
    #[ignore = "requires a B200 and ptxas"]
    fn test_tensor_tiles_store_gpu_ends() {
        let device = Device::new();
        check_end(&device, CudaScalarType::BF16, [0x3f80, 0x4000].map(BF16::from_bits));
        check_end(&device, CudaScalarType::F32, [1f32, 2.0]);
        check_end(&device, CudaScalarType::F64, [1f64, 2.0]);
    }

    #[test]
    #[ignore = "requires a B200 and ptxas"]
    fn test_tensor_tiles_load_gpu_pipeline() {
        let device = Device::new();
        for count in [0u32, 1, 2, 3, 4, 10] {
            let input = (0..256 * count.max(1)).map(|index| index as f32).collect::<Vec<_>>();
            let source = device.upload(&input);
            let target = device.upload(&vec![-1f32; input.len()]);
            let dimensions = [32, 8 * u64::from(count.max(1))];
            let layout = CudaTensorMapLayout::new(CudaScalarType::F32, dimensions, [128], [32, 8]);
            let [first, second] =
                [source, target].map(|array| device.launcher().encode_tensor_map(array, &layout).unwrap());
            let arguments = vec![CudaKernelArgument::from(first), CudaKernelArgument::from(second), count.into()];
            device.launch(pipeline_program().unwrap(), [1; 3], arguments);
            let expected = input.iter().map(|value| if count == 0 { -1.0 } else { value + 1.0 }).collect::<Vec<_>>();
            assert_eq!(device.download::<f32>(target, input.len()), expected);
        }
    }

    #[test]
    #[ignore = "requires a B200 and ptxas"]
    fn test_tensor_tiles_load_gpu_cluster() {
        let device = Device::new();
        let input = (0..3 * 256).map(|index| index as f32).collect::<Vec<_>>();
        let source = device.upload(&input);
        let output = device.upload(&[0f32; 6 * 256]);
        let layout = CudaTensorMapLayout::new(CudaScalarType::F32, [32, 24], [128], [32, 8]);
        let map = device.launcher().encode_tensor_map(source, &layout).unwrap();
        device.launch(cluster_program().unwrap(), [2, 1, 1], vec![CudaKernelArgument::from(map), output.into()]);
        let expected =
            [0, 0, 0, 0, 1, 2].iter().flat_map(|tile| input[tile * 256..][..256].to_vec()).collect::<Vec<_>>();
        assert_eq!(device.download::<f32>(output, 6 * 256), expected);
    }

    #[test]
    #[ignore = "requires a B200 and ptxas"]
    fn test_pointer_load_bulk_gpu() {
        let device = Device::new();
        let input = (0..384).map(|index| index as f32).collect::<Vec<_>>();
        let source = device.upload(&input);
        let target = device.upload(&[0f32; 384]);
        device.launch(linear_program().unwrap(), [3, 1, 1], vec![source.into(), target.into()]);
        assert_eq!(device.download::<f32>(target, 384), input);
    }

    #[test]
    #[ignore = "requires a B200 and ptxas"]
    fn test_pointer_add_bulk_gpu() {
        let device = Device::new();
        check_addition(&device, CudaScalarType::U32, u32::from);
        check_addition(&device, CudaScalarType::U64, u64::from);
        check_addition(&device, CudaScalarType::I32, i32::from);

        // Both formats hold these numbers exactly. The bias of the exponent differs by 112 between `f32` and `f16`.
        let bits = |value: u16| f32::from(value).to_bits();
        check_addition(&device, CudaScalarType::F16, |value| {
            F16::from_bits(((bits(value) >> 13) - (112 << 10)) as u16)
        });
        check_addition(&device, CudaScalarType::BF16, |value| BF16::from_bits((bits(value) >> 16) as u16));
        check_addition(&device, CudaScalarType::F32, f32::from);
        check_addition(&device, CudaScalarType::F64, f64::from);
    }
}
