//! Synchronization between two blocks that share a tensor memory product.
//!
//! In a cluster of several pairs, each pair runs its own program. A cluster barrier in one program could wait for
//! another program that never reaches it. The whole cluster synchronizes at startup and shutdown. With cluster
//! launch control it also synchronizes when claiming work, because one cancellation supplies all pairs with their
//! next programs.
//!
//! Each block of a cluster with multiple pairs reserves two 64-bit completion barriers and a 32-bit counter at
//! the same shared memory offsets. The final eight bytes of the 32-byte reservation serve as a completion barrier
//! for [row exchanges](Lowering::cluster_gather_rows). A cluster with only one pair needs just those eight bytes.
//! Thread zero signals the peer's barrier and waits on the local barrier. Block barriers before and after this
//! exchange publish the other threads' writes and distribute the acquired writes to them.
//!
//! ```text
//!   Exchange           0     1     2     3     4     5
//!   Barrier Offset     0     8     0     8     0     8
//!   Phase Parity       0     0     1     1     0     0
//! ```
//!
//! The faster block can signal exchange `n + 1` before its peer finishes waiting for `n`. It cannot signal
//! `n + 2` until the peer has signaled `n + 1`, which follows that wait. Alternating two barriers therefore
//! guarantees a successful wait before the next arrival on the same barrier, as [PTX ISA 8.8] §9.7.13.15.4
//! requires. Only the low two bits of the counter matter, so wrapping preserves the sequence.
//!
//! [PTX ISA 8.8]: https://docs.nvidia.com/cuda/archive/12.9.1/parallel-thread-execution/index.html

use ryft_mlir::dialects::{arith, gpu, llvm, nvvm, scf};
use ryft_mlir::{Block, DetachedBlock, OperationRef, Type, TypeRef, UnknownLocationRef};

use crate::kernels::gpu::Error;
use crate::kernels::gpu::lowering::{KernelValue, Lowering, Participants, append};
use crate::kernels::gpu::synchronization::ClusterOrder;

impl<'c, 't> Lowering<'c, 't> {
    /// Converts a mask relative to the current pair into physical cluster ranks. Both transfer and
    /// completion multicasts must select just this pair, even when other pairs share the same cluster.
    pub(super) fn pair_mask(&self, block: &mut DetachedBlock<'c, 't>, mask: u16) -> Result<KernelValue<'c, 't>, Error> {
        debug_assert!(self.pair_rank.or(self.cluster_rank).is_some());
        let mut mask = self.integer(block, 16, mask.into())?;
        if let Some(base) = self.pair_base {
            let bits = self.mlir_context.signless_integer_type(16);
            let shift = append(block, arith::index_castui(base, bits, self.location)?)?;
            mask = append(block, arith::shli(mask, shift, self.location)?)?;
        }
        Ok(mask)
    }

    /// Returns the peer's index within the pair for logical selections and its physical 32-bit rank for `mapa`.
    /// The first block of a pair always has an even physical rank. A cluster of two blocks omits the base offset.
    pub(super) fn pair_peer(
        &self,
        block: &mut DetachedBlock<'c, 't>,
    ) -> Result<(KernelValue<'c, 't>, KernelValue<'c, 't>), Error> {
        let one = self.index(block, 1)?;
        let peer = append(block, arith::subi(one, self.pair_rank.unwrap(), self.location)?)?;
        let rank = if let Some(base) = self.pair_base {
            append(block, arith::addi(base, peer, self.location)?)?
        } else {
            peer
        };
        let word = self.mlir_context.signless_integer_type(32);
        let rank = append(block, arith::index_castui(rank, word, self.location)?)?;
        Ok((peer, rank))
    }

    /// Initializes the local barriers before the launch's first cluster barrier publishes them to the peer.
    pub(super) fn initialize_pair(&mut self, block: &mut DetachedBlock<'c, 't>) -> Result<(), Error> {
        self.with_participants(block, Participants::FirstThread, |lowering, first| {
            let one = lowering.integer(first, 32, 1)?;
            for barrier in [lowering.pair_scratch.unwrap(), lowering.pair_pointer(first, 8)?] {
                first.append_operation(nvvm::mbarrier_init(&[barrier, one], &[], &[], false, lowering.location)?)?;
            }
            first.append_operation(nvvm::fence_mbarrier_init(&[], &[], &[], false, lowering.location)?)?;

            let counter = lowering.pair_pointer(first, 16)?;
            let zero = lowering.integer(first, 32, 0)?;
            first.append_operation(llvm::store(zero, counter, Some(4), false, lowering.location)?)?;
            Ok(())
        })
    }

    /// Exchanges arrivals with the other block in this pair. The caller emits the preceding block barrier and
    /// records the exchange as one cluster barrier in the synchronization plan for the two participants.
    ///
    /// Only the first thread arrives. Its release also covers the accesses of the other threads, which that block
    /// barrier has joined.
    pub(super) fn pair_barrier(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        order: ClusterOrder,
    ) -> Result<OperationRef<'c, 'c, 't>, Error> {
        if order == ClusterOrder::Shared {
            self.global_accesses.borrow_mut().weaken();
        }

        self.with_participants(block, Participants::FirstThread, |lowering, first| {
            let location = lowering.location;
            let word = lowering.mlir_context.signless_integer_type(32);
            let counter = lowering.pair_pointer(first, 16)?;
            let step = append(first, llvm::load(counter, word, Some(4), false, location)?)?;
            let base = append(first, llvm::ptrtoint(lowering.pair_scratch.unwrap(), word, location)?)?;
            let address = lowering.product_slot(first, base, step, 2, 8)?;
            let local = lowering.shared_pointer_at(first, address)?;
            let phase = lowering.product_phase(first, step, 2)?;

            let (_, rank) = lowering.pair_peer(first)?;
            let pointer = lowering.mlir_context.llvm_pointer_type(7)?;
            let remote = append(first, nvvm::mapa(&[local, rank], &[pointer.as_ref()], &[], false, location)?)?;
            lowering.arrive_cluster_barrier(first, remote, order)?;

            let next = lowering.add_offset(first, step, 1)?;
            first.append_operation(llvm::store(next, counter, Some(4), false, location)?)?;
            lowering.wait_cluster_barrier(first, local, phase)
        })?;
        Ok(block.append_operation(gpu::barrier(None, self.location)?)?)
    }

    /// Invalidates both local barriers after every pair has finished using its peer's shared memory.
    pub(super) fn release_pair(&mut self, block: &mut DetachedBlock<'c, 't>) -> Result<(), Error> {
        self.with_participants(block, Participants::FirstThread, |lowering, first| {
            for barrier in [lowering.pair_scratch.unwrap(), lowering.pair_pointer(first, 8)?] {
                first.append_operation(nvvm::mbarrier_inval(&[barrier], &[], &[], false, lowering.location)?)?;
            }
            Ok(())
        })
    }

    /// Returns the local completion barrier for row exchanges, if it fit in shared memory.
    pub(super) fn row_barrier(&self, block: &mut DetachedBlock<'c, 't>) -> Result<Option<KernelValue<'c, 't>>, Error> {
        if self.pair_base.is_some() { Ok(Some(self.pair_pointer(block, 24)?)) } else { Ok(self.pair_scratch) }
    }

    /// Locates a barrier or the counter at its byte offset in the calling block's shared memory.
    fn pair_pointer(&self, block: &mut DetachedBlock<'c, 't>, offset: usize) -> Result<KernelValue<'c, 't>, Error> {
        let word = self.mlir_context.signless_integer_type(32);
        let base = append(block, llvm::ptrtoint(self.pair_scratch.unwrap(), word, self.location)?)?;
        let address = self.add_offset(block, base, offset)?;
        self.shared_pointer_at(block, address)
    }

    /// Sends contiguous shared rows and charges the local barrier for the matching transfer from the peer.
    ///
    /// One thread in each block runs this after publication. Both blocks provide the same byte count and the same
    /// local barrier offset. The destination pointer denotes the local address whose offset to use in the peer.
    /// The caller waits for the incoming transfer before consuming its rows and joins the pair before overwriting
    /// the source.
    pub(super) fn send_rows(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        peer: KernelValue<'c, 't>,
        source: KernelValue<'c, 't>,
        destination: KernelValue<'c, 't>,
        received: KernelValue<'c, 't>,
        bytes: KernelValue<'c, 't>,
    ) -> Result<(), Error> {
        let location = self.location;
        let pointer = self.mlir_context.llvm_pointer_type(7)?;
        let destination = append(block, nvvm::mapa(&[destination, peer], &[pointer.as_ref()], &[], false, location)?)?;
        let barrier = self.mapped_barrier(block, received, peer)?;

        self.expect_transfer(block, received, bytes)?;

        block.append_operation(nvvm::cp_async_bulk_shared_cluster_shared_cta(
            &[destination, source, barrier, bytes],
            &[],
            &[],
            false,
            location,
        )?)?;
        Ok(())
    }

    /// Sends one arrival to a barrier mapped into the destination block's shared memory.
    ///
    /// # Parameters
    ///
    ///   - `block`: Block that receives the operations.
    ///   - `barrier`: Pointer to the barrier in the address space of the cluster.
    ///   - `order`: Memory whose earlier accesses the arrival orders before the matching wait.
    pub(super) fn arrive_cluster_barrier(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        barrier: KernelValue<'c, 't>,
        order: ClusterOrder,
    ) -> Result<(), Error> {
        let one = self.integer(block, 32, 1)?;

        // The mapped pointer selects the destination. Disable multicast and leave the CTA mask empty.
        let mask = self.integer(block, 32, 0)?;
        let multicast = self.integer(block, 1, 0)?;
        if order == ClusterOrder::Shared {
            self.fence_shared_release(block)?;
        }

        let intrinsic = match order {
            ClusterOrder::Nothing | ClusterOrder::Shared => {
                "llvm.nvvm.mbarrier.arrive.relaxed.scope.cluster.space.cluster"
            }
            ClusterOrder::Global => "llvm.nvvm.mbarrier.arrive.scope.cluster.space.cluster",
        };

        self.void_intrinsic(block, intrinsic, &[barrier, one, mask, multicast])
    }

    /// Emits a release fence at cluster scope that only orders accesses of the calling block to its own shared memory.
    /// Together with a relaxed arrival directly after it, the fence has the order [`ClusterOrder::Shared`].
    ///
    /// A general barrier between blocks must report in [`Self::global_accesses`] that it does not order global memory.
    /// The internal [signals of a stream](crate::kernels::gpu::lowering::streams#memory-ordering) and those of a
    /// split-product loop need no such report. Neither admits communication through global memory between signals.
    /// The split-product loop drains its additive stores separately and never loads their destination.
    pub(super) fn fence_shared_release(&self, block: &mut DetachedBlock<'c, 't>) -> Result<(), Error> {
        // The pinned runtime cannot restore the `order` of `nvvm.fence.sync_restrict` from bytecode.
        self.void_intrinsic(block, "llvm.nvvm.fence.release.sync_restrict.space.cta.scope.cluster", &[])
    }

    /// Acquires the given phase of a barrier that both blocks of a pair can complete, or only this one without a pair.
    /// The completion by the other block requires cluster scope. `phase` is the one of [`Self::await_transfer`].
    pub(super) fn await_completion(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        barrier: KernelValue<'c, 't>,
        phase: KernelValue<'c, 't>,
    ) -> Result<(), Error> {
        if self.pair_rank.is_some() {
            self.wait_cluster_barrier(block, barrier, phase)
        } else {
            self.await_transfer(block, barrier, phase)
        }
    }

    /// Acquires the local barrier's `phase` at cluster scope. A try-wait can resume before the phase completes,
    /// so the emitted loop retries until it succeeds.
    pub(super) fn wait_cluster_barrier(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        barrier: KernelValue<'c, 't>,
        phase: KernelValue<'c, 't>,
    ) -> Result<(), Error> {
        let mut condition = self.mlir_context.block::<TypeRef<'c, 't>, UnknownLocationRef<'c, 't>>(&[]);
        let ready = self.integer_intrinsic(
            &mut condition,
            "llvm.nvvm.mbarrier.try.wait.parity.scope.cluster.space.cta",
            &[barrier, phase],
            1,
        )?;
        let one = self.integer(&mut condition, 1, 1)?;
        let pending = append(&mut condition, arith::xori(ready, one, self.location)?)?;
        condition.append_operation(scf::condition(pending, &[], self.location)?)?;

        let mut body = self.mlir_context.block::<TypeRef<'c, 't>, UnknownLocationRef<'c, 't>>(&[]);
        body.append_operation(scf::r#yield(&[], self.location)?)?;
        block.append_operation(scf::r#while(&[], &[], condition.try_into()?, body.try_into()?, self.location)?)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use ryft_core::{
        ArrayType, AtomId, DataType, InstructionId, ReferenceAccessMode, ReferenceRead, ReferenceWrite, RegionId,
        ValueId,
    };
    use ryft_kernels::{
        Grid, KernelCallOperation, KernelDefinition, KernelParameter, KernelParameterAccess, KernelSchedule,
    };
    use ryft_mlir::{Context, Operation, Value, WalkOrder, WalkResult};

    use crate::kernels::gpu::lowering::tests::{self, evaluate, producer, tile_definition};
    use crate::kernels::gpu::synchronization::SynchronizationError;
    use crate::kernels::gpu::tests::{is_named, operations};
    use crate::kernels::gpu::{Compiler, GpuOperation, Launch, Options, Target};

    use super::*;

    #[test]
    fn test_lowering_pair_barrier() {
        let context = Context::new();
        let location = context.unknown_location();
        let index = context.index_type().as_ref();
        let pointer = context.llvm_pointer_type(3).unwrap().as_ref();
        let mut block = context.block(&[(index, location), (index, location), (index, location), (pointer, location)]);
        let [thread, base, local, scratch] = [0, 1, 2, 3].map(|i| block.argument(i).unwrap().as_ref());
        let mut lowering = tests::lowering(&context, thread, thread);
        lowering.pair_base = Some(base);
        lowering.pair_rank = Some(local);
        lowering.pair_scratch = Some(scratch);
        lowering.pair_barrier(&mut block, ClusterOrder::Shared).unwrap();

        // A single pair meets at the native barrier instead.
        let mut native = tests::lowering(&context, thread, thread);
        let mut entry = context.block(&[(index, location)]);
        native.whole_cluster_barrier(&mut entry, ClusterOrder::Shared).unwrap();

        // The checker rejects a program that writes one parameter twice, because neither barrier orders the writes.
        let region = RegionId::new(0);
        let output = ValueId::new(region, AtomId::new(0));
        for lowering in [&lowering, &native] {
            for index in 0..2 {
                let instruction = InstructionId::new(region, index);
                lowering.global_accesses.borrow_mut().record(output, instruction, ReferenceAccessMode::Write);
            }

            assert_eq!(
                lowering.global_accesses.borrow().check([(output, false)]),
                Err(SynchronizationError::GlobalOrder { parameter: output }),
            );
        }

        // The signal and the local wait use the same slot. Only the peer's address is mapped.
        let mut operations = Vec::new();
        for operation in block.operations().unwrap() {
            operation.unwrap().walk(WalkOrder::PreOrder, |operation| {
                if matches!(operation.name().as_str().unwrap(), "llvm.load" | "llvm.store" | "llvm.call_intrinsic") {
                    operations.push(operation);
                }
                WalkResult::Advance
            });
        }
        let [load, fence, arrival, store, wait] = operations[..] else { unreachable!() };
        let step = load.result(0).unwrap().as_ref();
        let remote = producer(arrival.operand_value(0).unwrap());
        assert_eq!(remote.name().as_str(), Ok("nvvm.mapa"));
        assert_eq!(remote.operand_value(0).unwrap(), wait.operand_value(0).unwrap());
        assert_eq!(load.operand_value(0).unwrap(), store.operand_value(1).unwrap());

        // The fence directly precedes the relaxed arrival in the same thread.
        for (operation, name) in [
            (fence, "llvm.nvvm.fence.release.sync_restrict.space.cta.scope.cluster"),
            (arrival, "llvm.nvvm.mbarrier.arrive.relaxed.scope.cluster.space.cluster"),
        ] {
            assert_eq!(operation.string_attribute("intrin").unwrap().string().as_str(), Ok(name));
            assert_eq!(operation.parent_block().unwrap(), load.parent_block().unwrap());
        }

        // Evaluate the emitted arithmetic for every physical rank and both parities of both slots.
        for rank in 0..8 {
            for exchange in 0..8 {
                let value = |input| {
                    evaluate(input, vec![(base, rank & !1), (local, rank & 1), (scratch, 128), (step, exchange)])
                };
                assert_eq!(value(remote.operand_value(1).unwrap()), rank ^ 1);
                assert_eq!(value(wait.operand_value(0).unwrap()), 128 + 8 * (exchange % 2));
                assert_eq!(value(wait.operand_value(1).unwrap()), (exchange / 2) % 2);
                assert_eq!(value(load.operand_value(0).unwrap()), 144);
                assert_eq!(value(store.operand_value(0).unwrap()), exchange + 1);
            }
        }
    }

    #[test]
    fn test_lowering_pair_barrier_order() {
        // One instruction writes disjoint elements. A second one could write the same elements in the other block.
        // Several pairs in a cluster meet at their own barriers in shared memory.
        for (blocks, names) in [
            (2, ["nvvm.cluster.arrive.relaxed", "nvvm.cluster.arrive"]),
            (4, ["llvm.nvvm.mbarrier.arrive.relaxed", "llvm.nvvm.mbarrier.arrive.scope.cluster"]),
        ] {
            for (writes, expected) in [(1, [true, false]), (2, [false, true])] {
                let definition = tile_definition(1, KernelParameterAccess::WriteOnly, |references| {
                    let value = references[0].read()?;
                    (0..writes).try_for_each(|_| references[1].write(&value))
                });

                let kernel = definition.verify().unwrap();
                let launch = Launch::new(128).unwrap().with_blocks_per_cluster(blocks).unwrap();
                let options = Options::default().with_launch(launch);
                let context = Context::new();
                let target = Target::new(10, 0).unwrap();
                let module = Compiler.module(&context, &kernel, &target, &options, &KernelSchedule::new()).unwrap();
                let operations = operations(&module);
                let arrives = names.map(|name| operations.iter().any(|operation| is_named(operation, name)));
                assert_eq!(arrives, expected, "{blocks} blocks and {writes} writes");
            }
        }

        // A kernel does not have to write an output without elements, so the check of the order ignores it.
        let parameters = [
            (256, KernelParameterAccess::ReadOnly),
            (256, KernelParameterAccess::WriteOnly),
            (0, KernelParameterAccess::WriteOnly),
        ];
        let parameters = parameters.map(|(size, access)| {
            KernelParameter::whole_array(ArrayType::new_static(DataType::F32, [size]), access).unwrap()
        });

        let call = KernelCallOperation::new(Grid::empty(), parameters.into()).unwrap();
        let definition = KernelDefinition::<GpuOperation>::trace(call, |(references, _)| {
            references[1].write(&references[0].read()?)
        })
        .unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap().with_blocks_per_cluster(2).unwrap());
        let kernel = definition.verify().unwrap();
        let context = Context::new();
        Compiler
            .module(&context, &kernel, &Target::new(10, 0).unwrap(), &options, &KernelSchedule::new())
            .unwrap();
    }
}
