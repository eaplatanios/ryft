//! Plans the stores of products and final expressions, and overlaps a streamed output with the next contraction.
//!
//! Planning looks for stores that need no complete copy of the result in shared memory.
//! [`Plan::plan_product_stores`] streams a product to global memory in slabs and [`Plan::plan_masked_stores`] lets the
//! thread that loads a row decide whether to write it. [`Plan::plan_window_stores`] shares a final elementwise store
//! between the two blocks of a program or evaluates two of them in one loop.
//!
//! # Deferred Stores
//!
//! On a repeated grid, a streamed output can overlap the next contraction. [`Plan::deferred_store()`] proves when this
//! is safe, given the allocations that [`Plan::plan_launch_allocations`] keeps for the entire launch.
//!
//! The product ring uses one thread for matrix instructions and one for copies. A second warpgroup can therefore
//! store the previous tile while both issuers work. One allocation holds two equal, disjoint sets of columns.
//! Each iteration carries the offset of the preceding output and a phase selecting the next set of columns.
//!
//! ```text
//!                     First Tile       Second Tile      Third Tile       Drain
//!   Phase                  0                1                0              1
//!   Threads   0..128  product A        product B        product A
//!   Threads 128..256                   store A          store B          store A
//! ```
//!
//! A product commit signals both blocks. Its wait joins both warpgroups before the next iteration can read
//! the result. The other warpgroup waits for its global writes and fences its tensor memory reads before that
//! same join. Before reusing a half, both blocks publish the next ring's barriers and synchronize. Even if one
//! block reaches the next program first, it cannot overwrite columns that its peer is still reading.
//!
//! On a tile that spans several groups, the later groups overwrite some of the first group's rows. Finish the
//! first store during the next group's product, before the masked writes, and carry an empty slot to the next
//! tile. The final drain uses the last carried offset, even if the last request for another cluster failed.
//!
//! [`StoreSynchronization`] records these steps during emission and replays them at the end of the launch.

use std::collections::HashSet;

use ryft_core::{
    Array, ArrayIrOperation, ArrayIrValue, ArrayOperation, ArrayType, DataType, Instruction, InstructionId,
    ReferenceAccessMode, RegionRef, Typed, ValueId,
};
use ryft_kernels::{GridExecution, KernelExtension, KernelOperation, KernelParameterAccess, VerifiedKernel};
use ryft_mlir::dialects::arith::{self, IntegerComparisonPredicate};
use ryft_mlir::dialects::vector::ShuffleArguments;
use ryft_mlir::dialects::{nvvm, vector};
use ryft_mlir::{Block, DetachedBlock, Value};

use crate::kernels::gpu::lowering::allocations::tmem_operation;
use crate::kernels::gpu::lowering::memory::descriptor_capacity;
use crate::kernels::gpu::lowering::packed_store::PackedStore;
use crate::kernels::gpu::lowering::pipeline::MatrixCopy;
use crate::kernels::gpu::lowering::tmem::Tmem;
use crate::kernels::gpu::lowering::validation::{array_type, atom_use_counts, is_complete_window, read_only};
use crate::kernels::gpu::lowering::{
    Buffer, DeferredStore, KernelValue, Lowered, Lowering, Participants, Plan, Reference, StoreWindow, append, arrays,
    element_count, pipeline,
};
use crate::kernels::gpu::operations::GpuExtension;
use crate::kernels::gpu::synchronization::{StoreAction, StoreSynchronization};
use crate::kernels::gpu::tmem::TmemOperation;
use crate::kernels::gpu::{Error, Options};

#[cfg(doc)]
use crate::kernels::gpu::lowering::MatrixPlan;

/// Groups of 128 logical rows that the producers stage independently in one shared allocation. Within each group, every
/// panel holds 64 consecutive 16-bit columns of all its rows. The issuer writes all panels of one group in a single
/// bulk group and can start it as soon as that group is ready.
#[derive(Copy, Clone)]
pub(super) struct PairedStore {
    /// Number of independently transferred row groups in one output window.
    groups: usize,

    /// The descriptor covers a single 16 KiB panel of any group.
    panel: MatrixCopy,

    /// Logical width of a row before the output reshape.
    channels: usize,
}

impl PairedStore {
    /// Requires a complete write-only window with a single use. The paired epilogue proves that use is a store of the
    /// final rows in order. A partially filled final window would require a separate mask.
    pub(super) fn new<Extension: KernelExtension>(
        kernel: &VerifiedKernel<'_, Extension>,
        destination: ValueId,
        channels: usize,
    ) -> Option<Self> {
        let panel = MatrixCopy::packed_output(kernel, destination, channels)?;
        let uses = atom_use_counts(kernel.definition().body().entry_region_ref());
        let groups = panel.packed_groups()?;
        (uses[destination.atom().index()] == 1).then_some(Self { panel, channels, groups })
    }

    /// Number of native groups in the complete output.
    pub(super) fn groups(self) -> usize {
        self.groups
    }

    /// Returns the single descriptor that the host must reserve for all groups.
    pub(super) fn matrix(self) -> MatrixCopy {
        self.panel
    }

    /// Bytes that remain live from the first staged row until the issuer completes all stores.
    pub(super) fn bytes(self) -> usize {
        self.groups * (self.channels / self.panel.group()) * self.panel.bytes()
    }
}

impl Plan {
    /// Selects the tensor memory loads that stream their result to global memory with TMA and reserves their slots.
    ///
    /// The load must read an `F32` matrix with 128 rows per block and have a [direct](MatrixPlan::direct) result with
    /// 16-bit elements that replaces every row of its window. The threads must not access the window themselves before
    /// the load. The program must have exactly the 128 threads that load the rows, because they all join the barriers
    /// between the slabs. These are all threads of a block or the store warps of a [stream](Plan::stream). The first
    /// load owns the slots that all of them share. There are two slots, or one if no tile has a second slab.
    pub(super) fn plan_product_stores<Extension: GpuExtension>(
        &mut self,
        kernel: &VerifiedKernel<'_, Extension>,
        options: &Options,
    ) {
        if !Self::can_use_matrix_maps(options) || self.launch.threads_per_block() != 128 && self.stream.is_none() {
            return;
        }

        // Leave one descriptor for a bulk reduction.
        let entry = kernel.definition().body().entry_region_ref();
        let capacity = descriptor_capacity(self.buffer_types.len())
            .saturating_sub(self.tma_copies.len() + 2 * self.matrix.transfers.len() + 1);
        let axes = kernel.definition().operation().grid().axes();
        let repeated = axes
            .iter()
            .zip(&self.grid_extents)
            .any(|(axis, &extent)| axis.execution() == GridExecution::Sequential && extent > 1);
        let mut slabs = 0;
        for (index, load) in entry.instructions().iter().enumerate() {
            if tmem_operation(load) != Some(TmemOperation::Load) || self.matrix.stores.len() >= capacity {
                continue;
            }

            let result = ValueId::new(entry.id(), load.outputs()[0]);
            let matrix = array_type(entry, load.outputs()[0]);
            let rows = 128 * self.launch.blocks_per_program() as usize;
            if matrix.data_type() == DataType::F32
                && matrix.dimension(0).value() == Some(rows)
                && !self.matrix.store_windows.contains_key(&result)
                && let Some(&destination) = self.matrix.direct.get(&result)
                && let Some(slab) = MatrixCopy::slab(kernel, ValueId::new(entry.id(), destination))
            {
                // The transfers write through the asynchronous proxy, and the fence before them only covers shared
                // memory. An earlier access by the threads is therefore not ordered before the transfers, so a stale
                // value could replace the product. Earlier streamed stores use the same proxy, and later accesses
                // follow the wait and the barrier that end this store. The steps of a sequential axis can repeat the
                // window, so there the store must be its only access.
                let end = if repeated { entry.instructions().len() } else { index };
                let accesses = entry.instructions()[..end].iter().filter(|user| user.inputs().contains(&destination));
                let streamed = self.matrix.stores.values().filter(|store| store.input() == slab.input());
                if accesses.count() != streamed.count() + usize::from(repeated) {
                    continue;
                }

                let tile = matrix.static_shape().unwrap();
                slabs = slabs.max(tile.dimensions()[1] / slab.shape()[1]);
                self.matrix.stores.insert(InstructionId::new(entry.id(), index), slab);
            }
        }

        if let Some((&owner, slab)) = self.matrix.stores.first_key_value() {
            let slots = ArrayType::new_static(DataType::U8, [slabs.min(2) * slab.bytes()]);
            self.instruction_scratch.push((owner, vec![slots]));
        }
    }

    /// Shares entry allocations across programs of a block, saving the barriers of an allocation and release
    /// per program. Returns their total width if all can stay live together.
    pub(super) fn plan_launch_allocations<Extension: GpuExtension>(
        &mut self,
        kernel: &VerifiedKernel<'_, Extension>,
    ) -> Option<usize> {
        if self.matrix.columns.is_empty() || self.matrix.placement.has_products() {
            return None;
        }

        let entry = kernel.definition().body().entry_region_ref();
        let mut allocations = Vec::new();
        let mut columns = 0;
        for (id, instruction) in entry.instructions_in_closure() {
            match tmem_operation(instruction) {
                Some(TmemOperation::Allocate { .. } | TmemOperation::AllocateInput { .. }) => {
                    let value = ValueId::new(id.region(), instruction.outputs()[0]);
                    columns += self.matrix.columns.get(&value)?;
                    if id.region() != entry.id() || columns > 512 {
                        return None;
                    }
                    allocations.push((id, value));
                }
                Some(TmemOperation::AllocateScales { .. } | TmemOperation::AllocateSparseMetadata { .. }) => {
                    return None;
                }
                Some(
                    TmemOperation::Copy
                    | TmemOperation::CopyScales
                    | TmemOperation::CopySparseMetadata
                    | TmemOperation::Mma { .. }
                    | TmemOperation::MmaSparse { .. }
                    | TmemOperation::MmaSparseBlockScaled { .. }
                    | TmemOperation::MmaBlockScaled { .. }
                    | TmemOperation::MmaNvfp4 { .. }
                    | TmemOperation::Commit
                    | TmemOperation::Wait
                    | TmemOperation::Load
                    | TmemOperation::LoadReduce { .. }
                    | TmemOperation::Store
                    | TmemOperation::Release,
                )
                | None => {}
            }
        }

        self.matrix.launch_allocations = allocations;
        Some(columns)
    }

    /// Returns the output that a second warpgroup can store while the first computes the next program.
    ///
    /// Each program starts a new sum in one of two equal ranges of tensor columns. The launch owns both
    /// ranges, and the store slabs and product ring already have separate slots in [`Self::instruction_scratch`].
    /// A verified grid with only parallel axes has disjoint mutable windows. The sole output is write-only,
    /// so a later program cannot observe a delayed write or alias its destination through an input.
    ///
    /// A ragged tile can cross a group boundary. Its second loop replaces rows of this same tile and must
    /// finish the full store first. A runtime trip count lets emission skip the drain on interior tiles.
    pub(super) fn deferred_store<Extension: GpuExtension>(
        &self,
        kernel: &VerifiedKernel<'_, Extension>,
    ) -> Option<InstructionId> {
        let definition = kernel.definition();
        let call = definition.operation();
        let entry = definition.body().entry_region_ref();
        let [(allocation, owner)] = self.matrix.launch_allocations.as_slice() else { return None };
        let (&load, slab) = self.matrix.stores.first_key_value()?;
        if self.launch.threads_per_block() != 128
            || self.launch.programs_per_cluster() != 1
            || call.grid().axes().iter().any(|axis| axis.execution() != GridExecution::Parallel)
            || self.matrix.stores.len() != 1
            || self.matrix.columns[owner] > 256
            || !self.matrix.store_operations.is_empty()
            || !self.pipelines.is_empty()
            || !self.choices.only_grid()
        {
            return None;
        }

        for (index, parameter) in call.parameters().iter().enumerate() {
            let access = if index == slab.parameter() {
                KernelParameterAccess::WriteOnly
            } else {
                KernelParameterAccess::ReadOnly
            };
            if parameter.access() != access {
                return None;
            }
        }

        // Verification has already proved disjoint windows for all parallel programs that perform
        // non-atomic writes, including traversals whose coordinates required enumeration.
        // A write-only window can be read after its first write. Check all reads, including those in the
        // bodies and conditions of loops, before moving that write past the rest of this program.
        for (id, instruction) in entry.instructions_in_closure() {
            if matches!(
                instruction.operation(),
                KernelOperation::TileLoad(_) | KernelOperation::Portable(ArrayIrOperation::ReferenceRead(_))
            ) {
                let input = ValueId::new(id.region(), instruction.inputs()[0]);
                let source = pipeline::source_parameter(definition, input)?;
                if call.parameters().get(source)?.access() != KernelParameterAccess::ReadOnly {
                    return None;
                }
            }
        }

        // Product rings account for the complete contents of their bodies and any peeled first issue. The
        // only other permitted effects are the full write, the optional masked replacement and the release.
        let mut pending = Some(entry);
        while let Some(region) = pending.take() {
            let outer = region.id() == entry.id();
            let mut product = false;
            let mut loaded = false;
            let mut stored = false;
            for (index, instruction) in region.instructions().iter().enumerate() {
                let id = InstructionId::new(region.id(), index);
                if id == *allocation || self.leads_product_ring(id) {
                    continue;
                }

                if let Some(Ok(ring)) = self.product_rings.get(&id) {
                    if product || !ring.initializes() {
                        return None;
                    }
                    product = true;
                    continue;
                }

                match instruction.operation() {
                    KernelOperation::Portable(ArrayIrOperation::While(_)) if outer && stored && pending.is_none() => {
                        let body = instruction.regions()[1];
                        self.loop_limits.get(&body)?;
                        pending = Some(region.with_id(body).ok()?);
                    }
                    KernelOperation::Portable(ArrayIrOperation::ReferenceWrite(_))
                        if outer && loaded && !stored && instruction.inputs()[0] == slab.input().atom() =>
                    {
                        stored = true;
                    }
                    KernelOperation::MaskedStore(_) if !outer && loaded && !stored => {
                        let output = ValueId::new(region.id(), instruction.inputs()[0]);
                        if pipeline::source_parameter(definition, output)? != slab.parameter() {
                            return None;
                        }
                        stored = true;
                    }
                    KernelOperation::Extension(_) => match tmem_operation(instruction)? {
                        TmemOperation::Load if product && !loaded => {
                            if outer {
                                if id != load {
                                    return None;
                                }
                            } else {
                                let result = ValueId::new(region.id(), instruction.outputs()[0]);
                                let StoreWindow::Masked(_) = self.matrix.store_windows.get(&result)? else {
                                    return None;
                                };
                            }
                            loaded = true;
                        }
                        TmemOperation::Release if outer && loaded => (),
                        _ => return None,
                    },
                    KernelOperation::Portable(ArrayIrOperation::Array(
                        ArrayOperation::Dot(_) | ArrayOperation::Reduce(_),
                    )) => return None,
                    operation if read_only(operation) => (),
                    _ => return None,
                }
            }

            if !stored {
                return None;
            }
        }

        Some(load)
    }

    /// Removes every planned product store together with the slots, so that each thread stores its own rows again.
    /// Returns whether there was one.
    pub(super) fn release_product_stores(&mut self) -> bool {
        let stores = std::mem::take(&mut self.matrix.stores);
        self.instruction_scratch.retain(|(id, _)| !stores.contains_key(id));
        !stores.is_empty()
    }

    /// Returns whether the two blocks of a program can access the same global memory in conflicting ways, so that their
    /// cluster barriers have to order it. Different parameters never alias.
    ///
    /// Blocks only read a [read-only](KernelParameterAccess::ReadOnly) parameter. They also do not conflict on a
    /// [write-only](KernelParameterAccess::WriteOnly) one that a single instruction of the entry region writes once
    /// in each program, because the leader writes it alone or each block writes its own half. A sequential grid axis
    /// repeats the program. Parallel axes promise no order between programs. Atomic updates need a parameter that is
    /// [read and written](KernelParameterAccess::ReadWrite).
    pub(super) fn exchanges_global_memory<Extension: GpuExtension>(
        &self,
        kernel: &VerifiedKernel<'_, Extension>,
    ) -> bool {
        let definition = kernel.definition();
        let entry = definition.body().entry_region_ref();
        let counts = atom_use_counts(entry);
        let mut axes = definition.operation().grid().axes().iter().zip(&self.grid_extents);
        let repeats = axes.any(|(axis, &extent)| axis.execution() == GridExecution::Sequential && extent > 1);
        definition.operation().parameters().iter().zip(entry.input_ids()).any(|(parameter, id)| {
            match parameter.access() {
                KernelParameterAccess::ReadOnly => false,
                KernelParameterAccess::ReadWrite => true,
                KernelParameterAccess::WriteOnly => {
                    let mut instructions = entry.instructions().iter();
                    repeats
                        || counts[id.index()] > 1
                        || instructions
                            .any(|instruction| !instruction.regions().is_empty() && instruction.inputs().contains(id))
                }
            }
        })
    }

    /// Selects a store that both blocks of a program can share or two adjacent stores that can share one loop.
    ///
    /// Each store must be the only use of its reference and write a deferred expression to a complete window of a
    /// write-only parameter. [`Self::partitioned_store`] receives the final store of a pair of blocks and
    /// [`Self::pointwise_stores`] the first of two stores to windows of the same shape.
    ///
    /// # Parameters
    ///
    ///   - `kernel`: Kernel whose expressions [`Self::defer_window_copies`] deferred.
    ///   - `last`: Last instruction of the kernel, ignoring trace markers after it.
    ///   - `depths`: Depth of the deferred expression of each atom in the entry region, or zero if it has storage.
    pub(super) fn plan_window_stores<Extension: GpuExtension>(
        &mut self,
        kernel: &VerifiedKernel<'_, Extension>,
        last: InstructionId,
        depths: &[u8],
    ) {
        let definition = kernel.definition();
        let entry = definition.body().entry_region_ref();
        let instructions = &entry.instructions()[..=last.index()];
        let counts = atom_use_counts(entry);

        // Evaluate two terminal expressions together, e.g., a primal and its tangent. Both destinations must be
        // independent complete windows so that every thread can compute both results before either write.
        let destination = |instruction: &Instruction<KernelOperation<Extension>>| {
            let KernelOperation::Portable(ArrayIrOperation::ReferenceWrite(write)) = instruction.operation() else {
                return None;
            };
            let &[reference, value] = instruction.inputs() else { return None };
            let position = entry.input_ids().iter().position(|&input| input == reference)?;
            let output = definition.operation().parameters().get(position)?;
            let shape = output.r#type().static_shape()?;
            (write.transforms().is_empty()
                && output.access() == KernelParameterAccess::WriteOnly
                && counts[reference.index()] == 1
                && depths[value.index()] > 0
                && output.mapping().has_complete_tiles(definition.operation().grid(), shape.dimensions()))
            .then_some(output.mapping().block_shape())
        };

        // Share a complete store across both blocks when each half fills whole rounds of the block.
        if self.launch.blocks_per_program() == 2
            && let Some(write) = instructions.last()
            && let Some(shape) = destination(write)
            && element_count(shape).is_multiple_of(2 * self.launch.threads_per_block() as usize)
        {
            self.partitioned_store = Some(last);
        } else if let [.., left, right] = instructions
            && let Some(shape) = destination(left)
            && destination(right) == Some(shape)
            && self.choices.launch_store().is_none()
        {
            self.pointwise_stores = Some(InstructionId::new(entry.id(), last.index() - 1));
        }
    }

    /// Propagates the partition of the single terminal store back through the pointwise expression. Each leaf must be a
    /// completed copy into a private allocation with no other readers. Replacing a logical index by the local index is
    /// valid only if every node uses the same shape and needs no intermediate storage. A coordinate generator or a
    /// second source of indices breaks that property.
    pub(super) fn can_partition_copies<Extension: GpuExtension>(
        &self,
        kernel: &VerifiedKernel<'_, Extension>,
        depths: &[u8],
    ) -> bool {
        let Some(store) = self.partitioned_store else { return false };
        let definition = kernel.definition();
        let entry = definition.body().entry_region_ref();
        let terminal = entry.instructions()[store.index()].inputs()[1];
        let output = array_type(entry, terminal);
        let Some(shape) = output.static_shape() else { return false };
        let &[rows, columns] = shape.dimensions() else { return false };

        // Each half must fill whole rounds of aligned 16-byte transfers.
        let threads = self.launch.threads_per_block() as usize;
        if self.launch.blocks_per_cluster() != 2
            || !definition.operation().grid().axes().is_empty()
            || self.choices.copy_warp()
            || !rows.is_multiple_of(2)
            || !columns.is_multiple_of(4)
            || rows == 0
            || columns == 0
            || !(rows / 2 * columns).is_multiple_of(4 * threads)
        {
            return false;
        }

        let mut fresh = HashSet::new();
        let mut copied = HashSet::new();
        let mut local = HashSet::new();
        for instruction in &entry.instructions()[..store.index()] {
            let inputs = instruction.inputs();
            match instruction.operation() {
                KernelOperation::Scratch(scratch)
                    if scratch.referent().shape() == output.shape()
                        && matches!(scratch.referent().data_type(), DataType::F32 | DataType::I32 | DataType::U32) =>
                {
                    fresh.insert(instruction.outputs()[0]);
                }
                KernelOperation::AsyncCopy(copy)
                    if copy.source_transforms().is_empty() && copy.destination_transforms().is_empty() =>
                {
                    let Some(index) = entry.input_ids().iter().position(|&input| input == inputs[0]) else {
                        return false;
                    };

                    let Some(source) = definition.operation().parameters().get(index) else { return false };

                    if source.r#type().shape() != output.shape()
                        || !is_complete_window(kernel, index, KernelParameterAccess::ReadOnly)
                        || source.mapping().block_shape() != shape.dimensions()
                        || !fresh.remove(&inputs[1])
                    {
                        return false;
                    }

                    copied.insert(inputs[1]);
                }
                KernelOperation::Wait(_) => {}
                KernelOperation::Portable(ArrayIrOperation::ReferenceRead(read))
                    if read.transforms().is_empty() && copied.remove(&inputs[0]) =>
                {
                    local.insert(instruction.outputs()[0]);
                }
                KernelOperation::Portable(ArrayIrOperation::Array(operation))
                    if arrays::is_pointwise(operation)
                        && inputs.iter().all(|input| local.contains(input))
                        && depths[instruction.outputs()[0].index()] > 0
                        && array_type(entry, instruction.outputs()[0]).shape() == output.shape() =>
                {
                    local.insert(instruction.outputs()[0]);
                }
                _ => return false,
            }
        }

        fresh.is_empty() && copied.is_empty() && local.contains(&terminal)
    }

    /// Finds stores in the entry region that need no join because the next instruction is an independent store.
    ///
    /// The join after a store orders its writes before later accesses to the same parameter and its reads before later
    /// changes of shared memory. The next store only reads shared memory, and its own join comes after both. So the
    /// first join is redundant if the two stores write different parameters that the kernel never reads. In a longer
    /// sequence, only the last store and a store before a second write to the same parameter need their joins. This
    /// also holds for a store that starts a dependent launch, because its signal precedes its own writes in any case.
    ///
    /// ```text
    /// Before: Store A ─ Join ─ Store B ─ Join
    /// After:  Store A ──────── Store B ─ Join
    /// ```
    pub(super) fn plan_unjoined_stores<Extension: KernelExtension>(&mut self, kernel: &VerifiedKernel<'_, Extension>) {
        let definition = kernel.definition();
        let entry = definition.body().entry_region_ref();
        let destination = |instruction: &Instruction<KernelOperation<Extension>>| {
            if !matches!(instruction.operation(), KernelOperation::Portable(ArrayIrOperation::ReferenceWrite(_))) {
                return None;
            }

            let position = entry.input_ids().iter().position(|&input| input == instruction.inputs()[0])?;
            let parameter = definition.operation().parameters().get(position)?;
            (parameter.access() == KernelParameterAccess::WriteOnly).then_some(position)
        };

        // All stores since the last join must have different destinations, not only adjacent ones. The last store of a
        // sequence always ends with a join. A store that a tensor memory load performs itself has none, but it
        // directly follows the load or an operation on its result and so never another store.
        let mut written = HashSet::new();
        for (index, stores) in entry.instructions().windows(2).enumerate() {
            let (Some(first), Some(second)) = (destination(&stores[0]), destination(&stores[1])) else {
                written.clear();
                continue;
            };

            written.insert(first);
            if written.contains(&second) {
                written.clear();
            } else {
                self.unjoined_stores.insert(InstructionId::new(entry.id(), index));
            }
        }
    }

    /// Finds masked stores that can write the rows of an accumulator without a shared copy, e.g., in a loop that
    /// replaces the end of a tile.
    ///
    /// The store must follow a tensor memory load and its conversion to `F16` or `BF16`. Neither result can have other
    /// uses and the store must select a complete parameter window. The mask broadcasts a `[rows, 1]` array along the
    /// columns, because one thread then loads the row and decides whether to write it. [`MatrixPlan::direct`] maps the
    /// loaded array, the converted array and the broadcast mask to the reference, and [`MatrixPlan::store_windows`]
    /// holds the input of the broadcast.
    pub(super) fn plan_masked_stores<Extension: GpuExtension>(
        &mut self,
        kernel: &VerifiedKernel<'_, Extension>,
        region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        scalars: &[bool],
        depths: &mut [u8],
    ) {
        let instructions = region.instructions();
        if !instructions
            .iter()
            .any(|instruction| matches!(instruction.operation(), KernelOperation::MaskedStore(_)))
        {
            return;
        }

        let uses = atom_use_counts(region);
        let producers = region.region().instruction_by_output();
        for (index, window) in instructions.windows(3).enumerate() {
            let [load, convert, store] = window else { unreachable!() };
            let (&[destination, value, mask], &[loaded], &[converted]) =
                (&store.inputs()[..3.min(store.inputs().len())], load.outputs(), convert.outputs())
            else {
                continue;
            };
            if tmem_operation(load) == Some(TmemOperation::Load)
                && array_type(region, loaded).data_type() == DataType::F32
                && let KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::ConvertElementType(
                    conversion,
                ))) = convert.operation()
                && !conversion.bitcast()
                && matches!(conversion.data_type(), DataType::F16 | DataType::BF16)
                && let KernelOperation::MaskedStore(access) = store.operation()
                && access.transforms().is_empty()
                && convert.inputs() == [loaded]
                && value == converted
                && [loaded, converted, mask].iter().all(|atom| uses[atom.index()] == 1)
                && let Some(source) = producers[mask.index()].filter(|&source| source < index)
                && let KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Broadcast(operation))) =
                    instructions[source].operation()
                && operation.output_axes() == [0, 1]
                && let &[row_mask] = instructions[source].inputs()
                && let [Some(rows), Some(tile)] = [row_mask, loaded].map(|atom| array_type(region, atom).static_shape())
                && rows.dimensions() == [tile.dimensions()[0], 1]
                && let Some(position) =
                    pipeline::source_parameter(kernel.definition(), ValueId::new(region.id(), destination))
                && is_complete_window(kernel, position, KernelParameterAccess::WriteOnly)
            {
                for atom in [loaded, converted, mask] {
                    self.matrix.direct.insert(ValueId::new(region.id(), atom), destination);
                }
                self.matrix.store_windows.insert(ValueId::new(region.id(), loaded), StoreWindow::Masked(row_mask));

                // Compare the thread's row number with a scalar in a register. Neither input then borrows shared
                // storage that could have been overwritten between the comparison and the tensor memory load.
                if self.choices.rows().is_empty()
                    && uses[row_mask.index()] == 1
                    && let Some(compare) = producers[row_mask.index()]
                    && let KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Compare(_))) =
                        instructions[compare].operation()
                    && let &[left, right] = instructions[compare].inputs()
                {
                    let (row, bound) = if scalars[left.index()] { (right, left) } else { (left, right) };
                    if scalars[bound.index()]
                        && uses[row.index()] == 1
                        && let Some(index) = producers[row.index()]
                        && let KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Iota(iota))) =
                            instructions[index].operation()
                        && iota.dimension() == 0
                    {
                        depths[row.index()] = 1;
                        depths[row_mask.index()] = 2;
                    }
                }
            }
        }
    }
}

impl<'c, 't> Lowering<'c, 't> {
    /// Each thread owns one logical row. The planner has proved that every input quartet is contiguous and aligned and
    /// that all row and column terms are disjoint. Two adjacent output quartets form one aligned shared sector after
    /// the `BF16` conversion.
    pub(super) fn store_permutation(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        plan: &PackedStore,
        source: &Reference<'c, 't>,
        destination: &Reference<'c, 't>,
        scratch: KernelValue<'c, 't>,
    ) -> Result<(), Error> {
        let loc = self.location;
        let address = self.shared_address(block, scratch)?;
        let shared = append(block, arith::trunci(address, self.mlir_context.signless_integer_type(32), loc)?)?;
        let mut base = source.offset;
        for &(divisor, radix, stride) in plan.row_terms() {
            let divisor = self.index(block, divisor)?;
            let radix = self.index(block, radix)?;
            let stride = self.index(block, stride)?;
            let digit = append(block, arith::divui(self.thread, divisor, loc)?)?;
            let digit = append(block, arith::remui(digit, radix, loc)?)?;
            let offset = append(block, arith::muli(digit, stride, loc)?)?;
            base = append(block, arith::addi(base, offset, loc)?)?;
        }

        let mask = self.mlir_context.dense_i64_array_attribute(&[0, 1, 2, 3, 4, 5, 6, 7])?;
        let result_type = self.tmem_words(8)?;
        for (column, [first, second]) in plan.sectors() {
            let read = |block: &mut DetachedBlock<'c, 't>, offset| {
                let start = self.index(block, offset)?;
                let index = append(block, arith::addi(base, start, loc)?)?;
                self.load_global_vector(block, source, index, 4)
            };
            let first = read(block, first)?;
            let second = read(block, second)?;
            let pair = ShuffleArguments { first, second, mask, result_type };
            let words = append(block, vector::shuffle(pair, loc)?)?;
            let values = self.tmem_elements(block, words, 8, DataType::F32)?;
            let packed = self.tmem_pack_vector(block, values, DataType::BF16, 4)?;
            self.stage_output(block, plan.store(), shared, self.thread, column, packed, 8)?;
        }

        self.fence_async_shared(block)?;
        self.barrier(block)?;
        self.with_participants(block, Participants::FirstThread, |this, body| {
            this.transfer_output(body, plan.store(), shared, destination, 0)?;
            this.finish_outputs(body)
        })?;
        self.barrier(block)
    }

    /// Stages a packed fragment at `column` in logical `row`. The caller reserves [all groups](PairedStore::bytes)
    /// starting at the [aligned](pipeline::MATRIX_ALIGNMENT) shared byte address `shared`. Each producer must fence its
    /// writes before publishing readiness to the issuer.
    ///
    /// Logical row bit seven selects the group. Its low seven bits and the column within the panel select the swizzled
    /// sector. Fragment alignment makes the column offset disjoint from every displacement that [`Self::stage_slab`]
    /// combines with it by exclusive or.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn stage_output(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        store: PairedStore,
        shared: KernelValue<'c, 't>,
        row: KernelValue<'c, 't>,
        column: usize,
        packed: KernelValue<'c, 't>,
        width: usize,
    ) -> Result<(), Error> {
        if !matches!(width, 8 | 16 | 32 | 64)
            || !column.is_multiple_of(width)
            || column > store.channels - width
            || packed.r#type()? != self.tmem_words(width / 2)?
        {
            return Err(Error::Invalid {
                message: "a paired store needs an aligned, in-bounds fragment of 8, 16, 32 or 64 packed elements"
                    .into(),
            });
        }

        let half = self.index(block, 128)?;
        let group = append(block, arith::divui(row, half, self.location)?)?;
        let word = self.mlir_context.signless_integer_type(32);
        let group = append(block, arith::index_castui(group, word, self.location)?)?;
        let bytes = self.integer(block, 32, (store.bytes() / store.groups) as u64)?;
        let base = append(block, arith::muli(group, bytes, self.location)?)?;
        let base = append(block, arith::addi(shared, base, self.location)?)?;
        let panel = store.panel;
        let slot = self.add_offset(block, base, column / panel.group() * panel.bytes())?;
        let offset = self.slab_row_offset(block, row)?;
        let sector = self.integer(block, 32, (column % panel.group() * 2) as u64)?;
        let offset = append(block, arith::xori(offset, sector, self.location)?)?;
        self.stage_slab(block, slot, offset, packed, 0..width / 2)
    }

    /// Issues one group after the elected thread has waited for its 128 producers. The tensor map splits each physical
    /// row into members of `channels` elements, keeping the original pitch. The same thread issues each group and calls
    /// [`Self::finish_outputs`] before the final join.
    pub(super) fn transfer_output(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        store: PairedStore,
        shared: KernelValue<'c, 't>,
        window: &Reference<'c, 't>,
        group: usize,
    ) -> Result<(), Error> {
        let panel = store.panel;
        self.packed_panels(block, panel, window, group, ReferenceAccessMode::Write, |block, offset, coordinates| {
            let slot = self.add_offset(block, shared, group * (store.bytes() / store.groups) + offset)?;
            self.store_panel(block, panel, slot, coordinates)
        })?;
        block.append_operation(nvvm::cp_async_bulk_commit_group(&[], &[], &[], false, self.location)?)?;
        Ok(())
    }

    /// Completes the issuer's global writes. The caller joins the block or signals the next panel writers before reuse.
    pub(super) fn finish_outputs(&self, block: &mut DetachedBlock<'c, 't>) -> Result<(), Error> {
        self.wait_stores(block, 0, false)
    }

    /// Reserves the two halves for the lifetime of the grid. The first program has no previous tile.
    pub(super) fn begin_stores(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        plan: &Plan,
        load: InstructionId,
        output: Buffer<'c, 't>,
        shape: &[usize],
    ) -> Result<(), Error> {
        let [(_, owner)] = plan.matrix.launch_allocations[..] else { unreachable!() };
        let slab = plan.matrix.stores[&load];
        let slots = self.instruction_scratch[&load][0];
        let empty = self.index(block, output.r#type.element_count()?.unwrap())?;
        let mut destination = self.reference(block, output)?;
        destination.shape = shape.to_vec();
        let phase = self.integer(block, 32, 0)?;
        let synchronization = StoreSynchronization::new(load, self.pair_rank.is_some());
        self.deferred_store =
            Some(DeferredStore { owner, slab, slots, destination, empty, offset: empty, phase, synchronization });
        Ok(())
    }

    /// Stores the last result, releases both halves and checks the recorded handoffs of the whole launch.
    pub(super) fn end_stores(&mut self, block: &mut DetachedBlock<'c, 't>, plan: &Plan) -> Result<(), Error> {
        self.record_store(StoreAction::BeginDrain);
        self.store_previous(block)?;
        self.release_launch_tmem(block, plan)?;
        self.deferred_store.take().unwrap().synchronization.simulate()?;
        Ok(())
    }

    /// Records the next step of the handoff between the products and the stores. Without a deferred store, there is
    /// nothing to record. The caller emits the native operation at the same point.
    pub(super) fn record_store(&mut self, action: StoreAction) {
        if let Some(store) = &mut self.deferred_store {
            store.synchronization.record(action);
        }
    }

    /// Selects the current accumulator for the product or the opposite half for its concurrent store.
    pub(super) fn store_accumulator(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        previous: bool,
    ) -> Result<Tmem<'c, 't>, Error> {
        let store = self.deferred_store.as_ref().unwrap();
        let mut phase = store.phase;
        if previous {
            let one = self.integer(block, 32, 1)?;
            phase = append(block, arith::xori(phase, one, self.location)?)?;
        }
        self.tmem_half(block, &self.launch_tmem[&store.owner], phase, store.destination.shape[1])
    }

    /// Switches the masked updates to the free half. The first update stores the full tile during its contraction.
    /// The wait for the product joins both warpgroups before the masked writes. Each later update reuses the same
    /// half and writes its own rows. The returned state belongs to the enclosing grid.
    pub(super) fn begin_updates(
        &mut self,
        body: &mut DetachedBlock<'c, 't>,
        carries: &mut [Lowered<'c, 't>],
        counter: KernelValue<'c, 't>,
        lower: KernelValue<'c, 't>,
    ) -> Result<(KernelValue<'c, 't>, KernelValue<'c, 't>), Error> {
        self.record_store(StoreAction::BeginUpdates);

        let one = self.integer(body, 32, 1)?;
        let first = append(body, arith::cmpi(counter, lower, IntegerComparisonPredicate::Equal, self.location)?)?;
        let store = self.deferred_store.as_mut().unwrap();
        let saved = (store.phase, store.offset);

        store.phase = append(body, arith::xori(store.phase, one, self.location)?)?;
        store.offset = append(body, arith::select(first, store.offset, store.empty, self.location)?)?;

        let destination = self.store_accumulator(body, false)?;
        for carry in carries {
            if let Lowered::Tmem(tensor) = carry {
                *tensor = destination.clone();
            }
        }

        Ok(saved)
    }

    /// A zero-trip loop leaves the full tile pending. Otherwise, the first iteration has already stored it.
    pub(super) fn end_updates(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        lower: KernelValue<'c, 't>,
        upper: KernelValue<'c, 't>,
        (phase, offset): (KernelValue<'c, 't>, KernelValue<'c, 't>),
    ) -> Result<(), Error> {
        self.record_store(StoreAction::EndUpdates);

        let store = self.deferred_store.as_mut().unwrap();
        let active = arith::cmpi(lower, upper, IntegerComparisonPredicate::SignedLessThan, self.location)?;
        let active = append(block, active)?;
        store.phase = phase;
        store.offset = append(block, arith::select(active, store.empty, offset, self.location)?)?;
        Ok(())
    }

    /// Stores the preceding result during a product ring or at grid exit. Only the second warpgroup participates in
    /// the counted barriers between successive slabs. Release joins both warpgroups and blocks after the final drain.
    pub(super) fn store_previous(&mut self, block: &mut DetachedBlock<'c, 't>) -> Result<(), Error> {
        let store = self.deferred_store.as_ref().unwrap();
        let pending = arith::cmpi(store.offset, store.empty, IntegerComparisonPredicate::NotEqual, self.location)?;
        let enabled = append(block, pending)?;
        let first = self.index(block, 128)?;
        let predicate = IntegerComparisonPredicate::UnsignedGreaterThanOrEqual;
        let worker = append(block, arith::cmpi(self.thread, first, predicate, self.location)?)?;
        let active = append(block, arith::andi(worker, enabled, self.location)?)?;

        // The store belongs to the load of an earlier program and not to the product that it overlaps.
        let load = store.synchronization.instruction();
        let instruction = self.current_instruction.replace(load);
        self.when_active(block, active, |lowering, body| {
            lowering.record_store(StoreAction::Load);
            let source = lowering.store_accumulator(body, true)?;
            let store = lowering.deferred_store.as_ref().unwrap();
            let mut destination = store.destination.clone();
            destination.offset = store.offset;
            lowering.store_previous_product(body, store.slab, store.slots, &source, &destination)
        })?;

        self.current_instruction = instruction;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::iter::successors;
    use std::num::NonZeroUsize;

    use pretty_assertions::assert_eq;

    use ryft_core::{
        ArrayType, Broadcast, Context as CoreContext, ConvertElementType, DataType, ProgramError, ReferenceRead,
        ReferenceWrite, ValueId,
    };
    use ryft_kernels::KernelOperation::Extension;
    use ryft_kernels::{
        BoundaryPolicy, Grid, GridAxis, KernelCallOperation, KernelContextExtension, KernelDefinition, KernelParameter,
        KernelParameterAccess, KernelSchedule, KernelTracer, MappingExpression, ParameterWindow,
    };
    use ryft_mlir::dialects::{arith, llvm};
    use ryft_mlir::{Block, Context, Operation, Region, Value};

    use super::PairedStore;
    use crate::kernels::gpu::lowering::module::{TmaWindow, build};
    use crate::kernels::gpu::lowering::pipeline::MATRIX_ALIGNMENT;
    use crate::kernels::gpu::lowering::products::tests::streamed_product;
    use crate::kernels::gpu::lowering::tests::{
        assert_serializes, evaluate, integer_constant, lowering, producer, tile_definition,
    };
    use crate::kernels::gpu::lowering::{Buffer, Participants, Plan, SharedMemory, Storage, append};
    use crate::kernels::gpu::operations::GpuOperation;
    use crate::kernels::gpu::operations::GpuOperation::Tmem;
    use crate::kernels::gpu::scheduling::{LoopSchedule, LoopWork, Schedule};
    use crate::kernels::gpu::tests::{named_operations, operations};
    use crate::kernels::gpu::tmem::TmemOperation;
    use crate::kernels::gpu::{Compiler, Launch, Options, Target};

    /// Selects a strided window in the bottom right of a matrix with four tiles.
    fn paired_store(
        data_type: DataType,
        [rows, columns]: [usize; 2],
        channels: usize,
        partial: bool,
        access: KernelParameterAccess,
        repeated: bool,
    ) -> Option<PairedStore> {
        let shape = [2 * rows - usize::from(partial), 2 * columns];
        let tile = ArrayType::new_static(data_type, shape);
        let window = ParameterWindow::BlockIndices {
            block_shape: vec![rows, columns],
            boundary: BoundaryPolicy::Masked,
            indices: vec![MappingExpression::GridCoordinate(0), MappingExpression::GridCoordinate(1)],
        };
        let input = ArrayType::new_static(data_type, [rows, columns]);
        let parameters =
            vec![(input, KernelParameterAccess::ReadOnly, ParameterWindow::WholeArray), (tile, access, window)];
        let grid = Grid::new(vec![GridAxis::parallel(2), GridAxis::parallel(2)]).unwrap();
        let call = KernelCallOperation::from_windows(grid, parameters, vec![]).unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let value = references[0].read()?;
            if partial {
                let context = references[1].context();
                let mask = context.window_mask(&references[1])?;
                return context.masked_store(&references[1], &value, &mask);
            }
            references[1].write(&value)?;
            if repeated {
                references[1].write(&value)?;
            }
            Ok(())
        })
        .unwrap();
        let entry = definition.body().entry_region_ref();
        let destination = ValueId::new(entry.id(), entry.input_ids()[1]);
        PairedStore::new(&definition.verify().unwrap(), destination, channels)
    }

    #[test]
    fn test_paired_store_new() {
        let write = KernelParameterAccess::WriteOnly;
        for (data_type, members, channels) in [(DataType::F16, 1, 64), (DataType::BF16, 4, 128)] {
            let tile = [256 / members, members * channels];
            let store = paired_store(data_type, tile, channels, false, write, false).unwrap();
            let panel = store.matrix();
            assert_eq!(panel.parameter(), 1);
            assert_eq!(panel.data_type(), data_type);
            assert_eq!(panel.window(), TmaWindow::PackedRows { rows: 128 / members, members, channels });
            assert_eq!(panel.bytes(), 16384);
            assert_eq!(store.bytes(), 256 * channels * 2);
            let tile = [128 / members, members * channels];
            let single = paired_store(data_type, tile, channels, false, write, false).unwrap();
            assert_eq!(single.groups(), 1);
            assert_eq!(single.matrix().window(), panel.window());
            assert_eq!(single.bytes(), 128 * channels * 2);
        }
        let tile = [64, 512];
        assert!(paired_store(DataType::F32, tile, 128, false, write, false).is_none());
        assert!(paired_store(DataType::BF16, tile, 128, true, write, false).is_none());
        assert!(paired_store(DataType::BF16, tile, 128, false, KernelParameterAccess::ReadWrite, false).is_none());
        assert!(paired_store(DataType::BF16, tile, 128, false, write, true).is_none());
        for (tile, channels) in [(tile, 0), (tile, 64), ([64, 384], 96), ([64, 513], 128), ([256, 1024], 1024)] {
            assert!(paired_store(DataType::BF16, tile, channels, false, write, false).is_none());
        }
    }

    #[test]
    fn test_lowering_transfer_output() {
        let write = KernelParameterAccess::WriteOnly;
        let store = paired_store(DataType::BF16, [64, 512], 128, false, write, false).unwrap();
        let output = ArrayType::new_static(DataType::BF16, [128, 1024]);
        let scratch = ArrayType::new_static(DataType::U8, [store.bytes()]);
        let memory = SharedMemory::new(vec![(scratch, MATRIX_ALIGNMENT)], store.bytes()).unwrap();
        let context = Context::new();
        let panel = store.matrix();
        let module = build(
            &context,
            &Target::new(10, 0).unwrap(),
            Launch::new(128).unwrap(),
            "paired_store",
            &[(0, output.clone())],
            &memory,
            &[(0, panel.window())],
            [1, 1, 1],
            |block, globals, shared, maps| {
                let mut this = lowering(&context, block.argument(3)?.as_ref(), block.argument(9)?.as_ref());
                this.tma_descriptors.insert((panel.input(), panel.window()), maps[0]);
                let base = this.shared_address(block, shared[0])?;
                let shared = append(block, arith::trunci(base, context.signless_integer_type(32), this.location)?)?;
                let buffer = Buffer { owner: panel.input(), storage: Storage::Global(globals[0]), r#type: output };
                let root = this.reference(block, buffer)?;
                let starts = [this.index(block, 64)?, this.index(block, 512)?];
                let window = this.window(block, &root, &starts, &[64, 512])?;
                let packed = append(block, llvm::undef(this.tmem_words(8)?, this.location)?)?;
                for (column, width) in [(0, 0), (8, 16), (128, 16), (0, 32)] {
                    assert!(this.stage_output(block, store, shared, this.thread, column, packed, width).is_err());
                }
                assert!(this.transfer_output(block, store, shared, &window, 2).is_err());
                for group in 0..2 {
                    let first = this.index(block, 128 * group)?;
                    let row = append(block, arith::addi(first, this.thread, this.location)?)?;
                    for column in (0..128).step_by(16) {
                        this.stage_output(block, store, shared, row, column, packed, 16)?;
                    }
                    this.fence_async_shared(block)?;
                    this.barrier(block)?;
                    this.with_participants(block, Participants::FirstThread, |this, body| {
                        this.transfer_output(body, store, shared, &window, group)
                    })?;
                }
                this.with_participants(block, Participants::FirstThread, |this, body| this.finish_outputs(body))?;
                this.barrier(block)
            },
        )
        .unwrap();
        assert!(module.verify().unwrap());
        let mut sequence = Vec::new();
        let [launch] = named_operations(&module, "gpu.launch");
        let body = launch.region(0).unwrap().blocks().unwrap().next().unwrap().unwrap();
        let thread = body.argument(3).unwrap().as_ref();
        let mut sectors = Vec::new();
        let mut transfers = Vec::new();
        for op in operations(&module) {
            match op.name().as_str().unwrap() {
                "llvm.store" if op.has_attribute("alignment") => {
                    assert_eq!(op.integer_attribute("alignment").unwrap().signless_value(), 16);
                    sectors.push(op.operand_value(1).unwrap());
                }
                "nvvm.fence.proxy" => sequence.push("fence"),
                "gpu.barrier" => sequence.push("join"),
                "nvvm.cp.async.bulk.tensor.global.shared.cta" => {
                    sequence.push("store");
                    transfers.push([1, 2, 3, 4].map(|i| evaluate(op.operand_value(i).unwrap(), Vec::new())));
                }
                "nvvm.cp.async.bulk.commit.group" => sequence.push("commit"),
                "nvvm.cp.async.bulk.wait_group" => {
                    assert!(!op.has_attribute("read"));
                    assert_eq!(op.integer_attribute("group").unwrap().signless_value(), 0);
                    sequence.push("wait");
                }
                _ => {}
            }
        }
        // Read each sector back using the tensor map's swizzle. Check all 4,096 aligned sectors including the 64-column
        // and 128-row boundaries and the second physical tile along both axes.
        assert_eq!(sectors.len(), 32);
        for (index, address) in sectors.into_iter().enumerate() {
            for thread_id in 0..128 {
                let actual = evaluate(address, vec![(thread, thread_id)]);
                let panel = index / 8;
                let sector = (index % 8) ^ (thread_id % 8);
                assert_eq!(actual, panel * 16384 + thread_id * 128 + sector * 16);
            }
        }
        assert_eq!(transfers, [[0, 0, 4, 64], [16384, 64, 4, 64], [32768, 0, 4, 96], [49152, 64, 4, 96]]);
        let half = ["fence", "join", "store", "store", "commit"];
        assert_eq!(sequence, [&half[..], &half, &["wait", "join"]].concat());
        assert_serializes(&module);
    }

    #[test]
    fn test_plan_plan_unjoined_stores() {
        // Writes the input to the parameters at `stores` in order and returns which of these stores need no join.
        let unjoined = |accesses: &[KernelParameterAccess], stores: &[usize]| {
            let tile = ArrayType::new_static(DataType::F32, [8]);
            let accesses = [&[KernelParameterAccess::ReadOnly], accesses].concat();
            let parameters = accesses
                .into_iter()
                .map(|access| KernelParameter::whole_array(tile.clone(), access).unwrap())
                .collect();
            let call = KernelCallOperation::new(Grid::empty(), parameters).unwrap();
            let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
                let input = references[0].read()?;
                for &store in stores {
                    references[store + 1].write(&input)?;
                }

                Ok(())
            })
            .unwrap();

            let target = Target::new(10, 0).unwrap();
            let kernel = definition.verify().unwrap();
            let plan = Plan::new(&kernel, &target, &Options::default(), &KernelSchedule::default()).unwrap();
            let mut unjoined = plan.unjoined_stores.iter().map(|store| store.index() - 1).collect::<Vec<_>>();
            unjoined.sort_unstable();
            unjoined
        };

        // The last store always keeps its join. So do stores before another access to the same parameter and stores
        // next to a parameter that the kernel could also read.
        let write = KernelParameterAccess::WriteOnly;
        let update = KernelParameterAccess::ReadWrite;
        assert_eq!(unjoined(&[write], &[0]), Vec::<usize>::new());
        assert_eq!(unjoined(&[write; 3], &[0, 1, 2]), [0, 1]);
        assert_eq!(unjoined(&[write; 2], &[0, 0, 1]), [1]);
        assert_eq!(unjoined(&[write; 2], &[0, 1, 0]), [0]);
        assert_eq!(unjoined(&[write; 3], &[0, 1, 2, 0, 1]), [0, 1, 3]);
        assert_eq!(unjoined(&[write, update], &[0, 1]), Vec::<usize>::new());
        assert_eq!(unjoined(&[update, write], &[0, 1]), Vec::<usize>::new());
    }

    #[test]
    fn test_plan_plan_product_stores() {
        // Stores the same accumulator several times. A mask can select the rows of each store.
        let definition = |axes: &[GridAxis], data_type, columns: usize, masks: &[bool]| {
            let window = ParameterWindow::BlockIndices {
                block_shape: vec![128, columns],
                boundary: BoundaryPolicy::InBounds,
                indices: vec![MappingExpression::Constant(0), MappingExpression::GridCoordinate(0)],
            };
            let input = ArrayType::new_static(DataType::F32, [128, columns]);
            let output = ArrayType::new_static(data_type, [128, 2 * columns]);
            let parameters = vec![
                (input, KernelParameterAccess::ReadOnly, ParameterWindow::WholeArray),
                (output, KernelParameterAccess::WriteOnly, window),
            ];
            let grid = Grid::new(axes.to_vec()).unwrap();
            let call = KernelCallOperation::from_windows(grid, parameters, vec![]).unwrap();
            KernelDefinition::trace(call, |(references, _)| {
                let [input, output] = references.as_slice() else { unreachable!() };
                let context = input.context();
                let bind = |operation: TmemOperation, inputs: &[_]| {
                    context.bind(Extension(Tmem(operation.into())), vec![], inputs)
                };
                let allocation =
                    TmemOperation::Allocate { rows: 128, columns: columns as u16, data_type: DataType::F32 };
                let sum = bind(allocation, &[])?;
                bind(TmemOperation::Store, &[input.read()?, sum[0].clone()])?;
                let mask = context.full([128, 1], true)?.broadcast_to([128, columns])?;
                for &masked in masks {
                    let result = bind(TmemOperation::Load, &sum)?[0].convert_element_type(data_type)?;
                    if masked {
                        context.masked_store(output, &result, &mask)?;
                    } else {
                        output.write(&result)?;
                    }
                }
                bind(TmemOperation::Release, &sum)?;
                Ok(())
            })
            .unwrap()
        };
        let plan = |definition: &KernelDefinition<GpuOperation>, threads, options: &Options, bytes| {
            let target = Target::new(10, 0).unwrap();
            let options = options.clone().with_launch(Launch::new(threads).unwrap());
            let schedule = KernelSchedule::new().with_maximum_scratch_bytes(bytes);
            let plan = Plan::new(&definition.verify().unwrap(), &target, &options, &schedule).unwrap();
            let slots = plan.instruction_scratch.into_iter().map(|(_, types)| types).collect::<Vec<_>>();
            (plan.matrix.stores.len(), slots, plan.shared_memory.alignment)
        };

        // All stores share up to two slots of 128 rows with 128 bytes each. A masked store keeps the unselected rows,
        // so it cannot transfer whole slabs.
        let tma = Options::default().with_tma(true);
        let slots = |count: usize| vec![vec![ArrayType::new_static(DataType::U8, [count * 128 * 128])]];
        let parallel = [GridAxis::parallel(2)];
        let double = definition(&parallel, DataType::BF16, 128, &[false, false]);
        let masked = definition(&parallel, DataType::F16, 64, &[false, true]);
        assert_eq!(plan(&double, 128, &tma, 48 * 1024), (2, slots(2), MATRIX_ALIGNMENT));
        assert_eq!(plan(&masked, 128, &tma, 48 * 1024), (1, slots(1), MATRIX_ALIGNMENT));

        // The steps of a sequential axis repeat the same window, whose only access can still be a streamed store. An
        // axis with one step repeats nothing.
        let steps = [GridAxis::parallel(2), GridAxis::sequential(2)];
        let step = [GridAxis::parallel(2), GridAxis::sequential(1)];
        let single = definition(&steps, DataType::F16, 64, &[false]);
        let unrepeated = definition(&step, DataType::BF16, 128, &[false, false]);
        assert_eq!(plan(&single, 128, &tma, 48 * 1024), (1, slots(1), MATRIX_ALIGNMENT));
        assert_eq!(plan(&unrepeated, 128, &tma, 48 * 1024), (2, slots(2), MATRIX_ALIGNMENT));

        // The other stores write each row from the thread that loads it. This includes stores whose slots do not fit
        // and stores that follow a masked one, possibly in an earlier step.
        for (definition, threads, options, bytes) in [
            (&double, 128, &Options::default(), 48 * 1024),
            (&double, 192, &tma, 48 * 1024),
            (&double, 128, &tma, 32 * 1024),
            (&definition(&parallel, DataType::BF16, 32, &[false]), 128, &tma, 48 * 1024),
            (&definition(&parallel, DataType::F32, 128, &[false]), 128, &tma, 48 * 1024),
            (&definition(&parallel, DataType::F16, 64, &[true, false]), 128, &tma, 48 * 1024),
            (&definition(&steps, DataType::F16, 64, &[false, true]), 128, &tma, 48 * 1024),
        ] {
            assert_eq!(plan(definition, threads, options, bytes), (0, vec![], 16));
        }
    }

    #[test]
    fn test_plan_exchanges_global_memory() {
        let exchanges = |steps, access, write: fn(&[KernelTracer<GpuOperation>]) -> Result<(), ProgramError>| {
            let definition = tile_definition(steps, access, write);
            let kernel = definition.verify().unwrap();
            let options = Options::default().with_launch(Launch::new(128).unwrap().with_blocks_per_cluster(2).unwrap());
            let plan = Plan::new(&kernel, &Target::new(10, 0).unwrap(), &options, &KernelSchedule::new()).unwrap();
            plan.exchanges_global_memory(&kernel)
        };

        // Each program writes its output once. An axis with one step does not repeat it.
        let copy = |references: &[KernelTracer<GpuOperation>]| references[1].write(&references[0].read()?);
        assert!(!exchanges(1, KernelParameterAccess::WriteOnly, copy));

        // A later step of the grid, another instruction or another iteration can write the same elements, and a program
        // can read the entering value of its output.
        assert!(exchanges(2, KernelParameterAccess::WriteOnly, copy));
        assert!(exchanges(1, KernelParameterAccess::ReadWrite, copy));
        assert!(exchanges(1, KernelParameterAccess::WriteOnly, |references| {
            let value = references[0].read()?;
            references[1].write(&value)?;
            references[1].write(&value)
        }));

        assert!(exchanges(1, KernelParameterAccess::WriteOnly, |references| {
            references[0].context().for_loop(0..2, None, references.to_vec(), |_, state| {
                state[1].write(&state[0].read()?)?;
                Ok(state)
            })?;

            Ok(())
        }));
    }

    #[test]
    fn test_lowering_store_previous() {
        let context = Context::new();
        let target = Target::new(10, 0).unwrap().with_maximum_shared_memory_bytes(227 * 1024).unwrap();
        for (blocks, columns, dynamic) in [(1, 192, false), (2, 256, true)] {
            // Both tiles need slot reuse waits. Each half occupies 256 columns, but the padding in the
            // three-slab case must never reach the output, even during the final drain.
            let definition = streamed_product(blocks, columns);
            let kernel = definition.verify().unwrap();
            let mut options = Options::default().with_tma(true);
            let mut schedule = KernelSchedule::new();
            if dynamic {
                let work = LoopWork::new(&kernel).unwrap();
                let choice = Schedule::ordinary(&work).with_dynamic_grid().unwrap();
                options = options.with_loop_schedule(LoopSchedule::Explicit(choice));
            } else {
                schedule = schedule.with_persistent_workers(NonZeroUsize::MIN);
            }
            let module = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();
            let [allocation] = named_operations(&module, "nvvm.tcgen05.alloc");
            let [release] = named_operations(&module, "nvvm.tcgen05.dealloc");
            for operation in [allocation, release] {
                assert_eq!(integer_constant(operation.operand_value(1).unwrap()), 512);
            }

            // The second warpgroup stores the preceding result, so the last warp of the first one issues the copies.
            for copy in named_operations::<2>(&module, "nvvm.cp.async.bulk.tensor.shared.cluster.global") {
                let parents = successors(Some(copy), |operation| operation.parent_operation().unwrap());
                let role = parents.filter(|parent| parent.name().as_str() == Ok("scf.if")).last().unwrap();
                let comparison = producer(role.operand_value(0).unwrap());
                assert_eq!(integer_constant(comparison.operand_value(1).unwrap()), 3);
            }

            let mut events = Vec::new();
            for operation in operations(&module) {
                let event = match operation.name().as_str().unwrap() {
                    "llvm.call_intrinsic"
                        if operation.string_attribute("intrin").unwrap().string().as_str()
                            == Ok("llvm.nvvm.barrier.cta.sync.count") =>
                    {
                        assert_eq!(integer_constant(operation.operand_value(0).unwrap()), 2);
                        assert_eq!(integer_constant(operation.operand_value(1).unwrap()), 128);
                        "join"
                    }
                    "nvvm.cp.async.bulk.tensor.global.shared.cta" => "store",
                    "nvvm.cp.async.bulk.wait_group" => {
                        match operation.integer_attribute("group").unwrap().signless_value() {
                            1 if operation.has_attribute("read") => "reuse",
                            0 if !operation.has_attribute("read") => "drain",
                            _ => panic!("unexpected store wait"),
                        }
                    }
                    _ => continue,
                };
                events.push(event);
            }
            let mut store = vec!["join", "store", "join", "store"];
            for _ in 2..columns / 64 {
                store.extend(["reuse", "join", "join", "store"]);
            }
            store.push("drain");
            assert_eq!(events, store.repeat(2));

            // The dynamic grid joins the pair once after the final slab wait, before reusing the response.
            if dynamic {
                let [_, _, first, _, _, last] = named_operations(&module, "nvvm.cp.async.bulk.wait_group");
                let joins = operations(&module)
                    .into_iter()
                    .skip_while(|&operation| operation != first)
                    .take_while(|&operation| operation != last)
                    .filter(|operation| operation.name().as_str() == Ok("nvvm.cluster.wait"))
                    .count();
                assert_eq!(joins, 1);
            }
            assert_serializes(&module);
        }
    }
}
