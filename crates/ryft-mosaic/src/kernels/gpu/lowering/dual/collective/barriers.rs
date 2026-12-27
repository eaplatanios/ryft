//! Barrier primitives for the groups of warps that cooperate on collective products.
//!
//! The collective schedule never uses a block barrier inside its loops, because its warps run separate loops. During
//! emission, it uses the functions in this module for two narrower kinds of synchronization.
//!
//!   - A _warp barrier_ ([`Lowering::warp_barrier`]) joins a fixed set of whole warps in one block.
//!   - A _completion barrier_ is a native `mbarrier` object in shared memory. A phase of the barrier ends after a fixed
//!     number of arrivals and the transfer of all expected bytes. Waiting threads pass the parity of the phase that
//!     they need, which is zero for the first phase and alternates from there.
//!
//! Every block has its own copy of each completion barrier at the same shared memory offset. One thread per block
//! initializes the local copies and later invalidates them. The caller selects the issuing threads. It also publishes
//! the initialized barriers with fences, a block barrier and a cluster barrier before either block can use them.
//!
//! Signals that concern one block use that block's copy. Signals to the thread that issues products use only the copy
//! in the first block, which this module calls the _leader_, because that thread runs there. The peer reaches the copy
//! through an address that `mapa` maps to the leader. If such a barrier expects two arrivals, each block contributes
//! one, so a single wait establishes that both blocks are ready.
//!
//! ```text
//!   leader                                              peer
//!   ┌───────────────────────────────────────────────┐   ┌──────────────────────────┐
//!   │ `signal_leader` ──▶ barrier with two arrivals ◀───┼── `signal_leader`        │
//!   │                            │                  │   │   (mapped address)       │
//!   │                            ▼                  │   │                          │
//!   │                      `wait_leader`            │   │ local copy stays unused  │
//!   │                            │                  │   │                          │
//!   │                            ▼                  │   │                          │
//!   │                      issue a product          │   │                          │
//!   └───────────────────────────────────────────────┘   └──────────────────────────┘
//! ```
//!
//! The [`collective`](crate::kernels::gpu::scheduling::collectives) module lists all completion barriers of the
//! schedule along with their users.

use ryft_mlir::dialects::{arith, llvm, nvvm, scf};
use ryft_mlir::{Block, DetachedBlock, Type, TypeRef, UnknownLocationRef};

use crate::kernels::gpu::Error;
use crate::kernels::gpu::lowering::{KernelValue, Lowering, append};
use crate::kernels::gpu::scheduling::collectives::{REDUCTION_THREADS, ROW_THREADS};
use crate::kernels::gpu::scheduling::placement::{CollectivePlacement, Completion, SIGNALS, WarpJoin};

/// Local completion barriers and warp barriers of a collective loop, at the locations that its placement selects.
#[derive(Copy, Clone)]
pub(crate) struct CollectiveBarriers<'o, 'c, 't> {
    /// Physical locations of the schedule, which supply the native indices of the warp barriers.
    placement: &'o CollectivePlacement,

    /// Shared memory pointers to this block's copies of the completion barriers, indexed by [`Completion::index`].
    /// The placement has already been applied to the addresses.
    completions: [KernelValue<'c, 't>; SIGNALS],
}

impl<'o, 'c, 't> CollectiveBarriers<'o, 'c, 't> {
    /// Binds the shared memory pointers of the completion barriers, which must be in logical order.
    pub(super) fn new(placement: &'o CollectivePlacement, completions: [KernelValue<'c, 't>; SIGNALS]) -> Self {
        Self { placement, completions }
    }

    /// Returns the pointers of all completion barriers in logical order.
    pub(super) fn completions(&self) -> &[KernelValue<'c, 't>; SIGNALS] {
        &self.completions
    }

    /// Returns the pointer of this block's copy of `completion`.
    pub(super) fn completion(&self, completion: Completion) -> KernelValue<'c, 't> {
        self.completions[completion.index()]
    }
}

impl<'c, 't> Lowering<'c, 't> {
    /// Waits until `completion` reaches parity `phase` in this block and then acquires the products that it covers for
    /// reads of tensor memory.
    pub(crate) fn acquire_collective_product(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        barriers: &CollectiveBarriers<'_, 'c, 't>,
        completion: Completion,
        phase: KernelValue<'c, 't>,
    ) -> Result<(), Error> {
        self.await_transfer(block, barriers.completion(completion), phase)?;
        self.tmem_fence(block, nvvm::Tcgen05FenceKind::After)
    }

    /// Joins the row warps. When publishing a result, complete the tensor reads and make the stores visible in the
    /// indicated shared memory space before thread zero signals the matrix issuer.
    pub(crate) fn join_collective_rows(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        barriers: &CollectiveBarriers<'_, 'c, 't>,
        publish: Option<nvvm::SharedSpace>,
    ) -> Result<(), Error> {
        if let Some(space) = publish {
            self.tmem_fence(block, nvvm::Tcgen05FenceKind::Before)?;
            self.fence_async_shared_space(block, space)?;
        }

        self.warp_barrier(block, barriers.placement.join(WarpJoin::Rows).index(), ROW_THREADS.len())
    }

    /// Joins the four reduction warps without blocking row computation on the same block. The caller must first emit
    /// the fence for the accesses that the join publishes.
    pub(crate) fn join_collective_reductions(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        barriers: &CollectiveBarriers<'_, 'c, 't>,
    ) -> Result<(), Error> {
        self.warp_barrier(block, barriers.placement.join(WarpJoin::Reduction).index(), REDUCTION_THREADS.len())
    }

    /// Synchronizes a fixed set of whole warps in one block. The aligned `nvvm.barrier` operation would require every
    /// thread in the block to execute the same instruction.
    ///
    /// # Parameters
    ///
    ///   - `block`: MLIR block that receives the operation.
    ///   - `id`: Native barrier index, which must be below 16. Groups of warps that synchronize independently need
    ///     different indices.
    ///   - `threads`: Number of threads that must arrive, which must be a non-zero multiple of 32.
    fn warp_barrier(&self, block: &mut DetachedBlock<'c, 't>, id: usize, threads: usize) -> Result<(), Error> {
        debug_assert!(id < 16 && threads != 0 && threads.is_multiple_of(32));
        let id = self.integer(block, 32, id as u64)?;
        let threads = self.integer(block, 32, threads as u64)?;
        self.void_intrinsic(block, "llvm.nvvm.barrier.cta.sync.count", &[id, threads])
    }

    /// Initializes a local completion barrier with the expected number of arrivals per phase. A single thread must run
    /// the operation, and the caller must publish it before any thread of either block uses the barrier.
    pub(super) fn init_signal(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        barrier: KernelValue<'c, 't>,
        arrivals: usize,
    ) -> Result<(), Error> {
        let count = self.integer(block, 32, arrivals as u64)?;
        block.append_operation(nvvm::mbarrier_init(&[barrier, count], &[], &[], false, self.location)?)?;
        Ok(())
    }

    /// Retires a local completion barrier. The caller must ensure that this follows the final arrival and wait,
    /// including those of the peer.
    pub(super) fn invalidate_signal(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        barrier: KernelValue<'c, 't>,
    ) -> Result<(), Error> {
        block.append_operation(nvvm::mbarrier_inval(&[barrier], &[], &[], false, self.location)?)?;
        Ok(())
    }

    /// Returns the address of `barrier` in the block with cluster rank `rank`, for asynchronous copies that complete on
    /// a barrier in another block.
    ///
    /// NVVM takes the mapped barrier in the address space of block-local shared memory. This function preserves the
    /// bits of the mapped address instead of converting through generic memory, where the address need not identify
    /// local storage.
    pub(crate) fn mapped_barrier(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        barrier: KernelValue<'c, 't>,
        rank: KernelValue<'c, 't>,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let pointer = self.mlir_context.llvm_pointer_type(7)?;
        let mapped = append(block, nvvm::mapa(&[barrier, rank], &[pointer.as_ref()], &[], false, self.location)?)?;
        let word = self.mlir_context.signless_integer_type(32);
        let address = append(block, llvm::ptrtoint(mapped, word, self.location)?)?;
        self.shared_pointer_at(block, address)
    }

    /// Returns the address of the leader's copy of `barrier` in the cluster address space. Both blocks contribute to
    /// this single barrier, which has the same shared memory offset in the leader as `barrier` has locally.
    pub(super) fn leader_barrier(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        barrier: KernelValue<'c, 't>,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let rank = self.integer(block, 32, 0)?;
        let pointer = self.mlir_context.llvm_pointer_type(7)?;
        append(block, nvvm::mapa(&[barrier, rank], &[pointer.as_ref()], &[], false, self.location)?)
    }

    /// Contributes one arrival to the leader's copy of `completion`. Both blocks use cluster scope, including the
    /// leader itself. The caller selects one thread per block and emits this only after the work that the signal
    /// announces.
    pub(crate) fn signal_leader(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        barriers: &CollectiveBarriers<'_, 'c, 't>,
        completion: Completion,
    ) -> Result<(), Error> {
        let leader = self.leader_barrier(block, barriers.completion(completion))?;
        let one = self.integer(block, 32, 1)?;

        // The mapped pointer selects the destination. Disable multicast and leave the CTA mask empty.
        let mask = self.integer(block, 32, 0)?;
        let multicast = self.integer(block, 1, 0)?;
        self.void_intrinsic(
            block,
            "llvm.nvvm.mbarrier.arrive.scope.cluster.space.cluster",
            &[leader, one, mask, multicast],
        )
    }

    /// Waits until the phase of `barrier` with parity `phase` completes. Only a thread of the leader can run this wait,
    /// because it reads the local copy. The wait has cluster scope to acquire arrivals from both blocks. A native
    /// try-wait may resume before the phase completes, so the emitted loop retries until it succeeds.
    pub(crate) fn wait_leader(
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

    use ryft_mlir::{Context, Operation, Value};

    use crate::kernels::gpu::lowering::tests::{integer_constant, lowering, producer};

    use super::*;

    /// Returns the names of the operations of `block` in program order, with the callee of each intrinsic call.
    fn names(block: &DetachedBlock<'_, '_>) -> Vec<String> {
        block
            .operations()
            .unwrap()
            .map(Result::unwrap)
            .map(|operation| match operation.name().as_str().unwrap() {
                "llvm.call_intrinsic" => {
                    operation.string_attribute("intrin").unwrap().string().as_str().unwrap().into()
                }
                name => name.into(),
            })
            .collect()
    }

    #[test]
    fn test_collective_barriers() {
        let context = Context::new();
        let location = context.unknown_location();
        let pointer = context.llvm_pointer_type(3).unwrap();
        let block = context.block(&[(pointer.as_ref(), location); SIGNALS]);
        let completions = std::array::from_fn(|index| block.argument(index).unwrap().as_ref());
        let placement = CollectivePlacement::default();
        let barriers = CollectiveBarriers::new(&placement, completions);
        assert_eq!(barriers.completions(), &completions);
        assert_eq!(barriers.completion(Completion::Load(0, 0)), completions[0]);
        assert_eq!(barriers.completion(Completion::Load(1, 1)), completions[3]);
        assert_eq!(barriers.completion(Completion::Staged(1)), completions[5]);
        assert_eq!(barriers.completion(Completion::Updated(0)), completions[10]);
    }

    #[test]
    fn test_lowering_collective_joins() {
        let context = Context::new();
        let location = context.unknown_location();
        let pointer = context.llvm_pointer_type(3).unwrap();
        let word = context.signless_integer_type(32);
        let mut arguments = vec![(pointer.as_ref(), location); SIGNALS];
        arguments.push((word.as_ref(), location));
        let mut block = context.block(&arguments);
        let completions = std::array::from_fn(|index| block.argument(index).unwrap().as_ref());
        let phase = block.argument(SIGNALS).unwrap().as_ref();
        let lowering = lowering(&context, phase, phase);
        let placement = CollectivePlacement::default();
        let barriers = CollectiveBarriers::new(&placement, completions);

        // The 256 row threads and the 128 reduction threads use separate native barriers.
        lowering.join_collective_rows(&mut block, &barriers, None).unwrap();
        lowering.join_collective_reductions(&mut block, &barriers).unwrap();
        let joins = block.operations().unwrap().map(Result::unwrap).collect::<Vec<_>>();
        assert_eq!(names(&block), ["arith.constant", "arith.constant", "llvm.nvvm.barrier.cta.sync.count"].repeat(2),);
        assert_eq!(integer_constant(joins[2].operand_value(0).unwrap()), 1);
        assert_eq!(integer_constant(joins[2].operand_value(1).unwrap()), 256);
        assert_eq!(integer_constant(joins[5].operand_value(0).unwrap()), 2);
        assert_eq!(integer_constant(joins[5].operand_value(1).unwrap()), 128);

        // A publishing join completes the tensor reads and the shared stores first.
        let mut block = context.block(&arguments);
        lowering.join_collective_rows(&mut block, &barriers, Some(nvvm::SharedSpace::Cluster)).unwrap();
        assert_eq!(
            names(&block),
            [
                "nvvm.tcgen05.fence",
                "nvvm.fence.proxy",
                "arith.constant",
                "arith.constant",
                "llvm.nvvm.barrier.cta.sync.count",
            ],
        );

        // Acquiring a product waits on this block's copy of the barrier before the fence for tensor reads.
        let mut block = context.block(&arguments);
        let completions = std::array::from_fn(|index| block.argument(index).unwrap().as_ref());
        let phase = block.argument(SIGNALS).unwrap().as_ref();
        let barriers = CollectiveBarriers::new(&placement, completions);
        lowering.acquire_collective_product(&mut block, &barriers, Completion::Staged(0), phase).unwrap();
        assert_eq!(names(&block), ["arith.constant", "nvvm.mbarrier.try_wait.parity", "nvvm.tcgen05.fence"]);
        let wait = block.operations().unwrap().map(Result::unwrap).nth(1).unwrap();
        assert_eq!(wait.operand_value(0).unwrap(), completions[4]);
        assert_eq!(wait.operand_value(1).unwrap(), phase);
    }

    #[test]
    fn test_lowering_signals() {
        let context = Context::new();
        let location = context.unknown_location();
        let pointer = context.llvm_pointer_type(3).unwrap();
        let word = context.signless_integer_type(32);
        let mut arguments = vec![(pointer.as_ref(), location); SIGNALS];
        arguments.push((word.as_ref(), location));
        let mut block = context.block(&arguments);
        let completions: [_; SIGNALS] = std::array::from_fn(|index| block.argument(index).unwrap().as_ref());
        let word = block.argument(SIGNALS).unwrap().as_ref();
        let lowering = lowering(&context, word, word);
        let placement = CollectivePlacement::default();

        lowering.init_signal(&mut block, completions[0], 2).unwrap();
        lowering.invalidate_signal(&mut block, completions[0]).unwrap();
        assert_eq!(names(&block), ["arith.constant", "nvvm.mbarrier.init", "nvvm.mbarrier.inval"]);
        let operations = block.operations().unwrap().map(Result::unwrap).collect::<Vec<_>>();
        assert_eq!(operations[1].operand_value(0).unwrap(), completions[0]);
        assert_eq!(integer_constant(operations[1].operand_value(1).unwrap()), 2);
        assert_eq!(operations[2].operand_value(0).unwrap(), completions[0]);

        // A copy completes on the other block's barrier through an address in block-local shared memory.
        let mut block = context.block(&arguments);
        let completions: [_; SIGNALS] = std::array::from_fn(|index| block.argument(index).unwrap().as_ref());
        let rank = block.argument(SIGNALS).unwrap().as_ref();
        let mapped = lowering.mapped_barrier(&mut block, completions[1], rank).unwrap();
        assert_eq!(names(&block), ["nvvm.mapa", "llvm.ptrtoint", "llvm.inttoptr"]);
        assert_eq!(mapped.r#type().unwrap(), pointer.as_ref());
        let mapa = block.operations().unwrap().map(Result::unwrap).next().unwrap();
        assert_eq!(mapa.operand_value(0).unwrap(), completions[1]);
        assert_eq!(mapa.operand_value(1).unwrap(), rank);

        // Both blocks address the copy in the block with cluster rank zero.
        let mut block = context.block(&arguments);
        let completions: [_; SIGNALS] = std::array::from_fn(|index| block.argument(index).unwrap().as_ref());
        let leader = lowering.leader_barrier(&mut block, completions[2]).unwrap();
        assert_eq!(names(&block), ["arith.constant", "nvvm.mapa"]);
        assert_eq!(leader.r#type().unwrap(), context.llvm_pointer_type(7).unwrap().as_ref());
        let mapa = producer(leader);
        assert_eq!(mapa.operand_value(0).unwrap(), completions[2]);
        assert_eq!(integer_constant(mapa.operand_value(1).unwrap()), 0);

        // One arrival goes to the mapped barrier alone, without multicast.
        let mut block = context.block(&arguments);
        let completions = std::array::from_fn(|index| block.argument(index).unwrap().as_ref());
        let barriers = CollectiveBarriers::new(&placement, completions);
        lowering.signal_leader(&mut block, &barriers, Completion::Staged(1)).unwrap();
        assert_eq!(
            names(&block),
            [
                "arith.constant",
                "nvvm.mapa",
                "arith.constant",
                "arith.constant",
                "arith.constant",
                "llvm.nvvm.mbarrier.arrive.scope.cluster.space.cluster",
            ],
        );
        let arrive = block.operations().unwrap().map(Result::unwrap).last().unwrap();
        assert_eq!(producer(arrive.operand_value(0).unwrap()).operand_value(0).unwrap(), completions[5]);
        assert_eq!(integer_constant(arrive.operand_value(1).unwrap()), 1);
        assert_eq!(integer_constant(arrive.operand_value(2).unwrap()), 0);
        assert_eq!(integer_constant(arrive.operand_value(3).unwrap()), 0);

        // The leader retries the wait in a loop that has no other operation.
        let mut block = context.block(&arguments);
        let completions: [_; SIGNALS] = std::array::from_fn(|index| block.argument(index).unwrap().as_ref());
        let phase = block.argument(SIGNALS).unwrap().as_ref();
        lowering.wait_leader(&mut block, completions[3], phase).unwrap();
        assert_eq!(names(&block), ["scf.while"]);
    }
}
