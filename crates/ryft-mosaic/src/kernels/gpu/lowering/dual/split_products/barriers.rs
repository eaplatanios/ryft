//! Barrier primitives for the groups of warps that cooperate on split products.
//!
//! The split-product schedule never uses a block barrier inside its loops, because its warps run separate loops. During
//! emission, it uses the functions in this module for two narrower kinds of synchronization.
//!
//!   - A _warp barrier_ ([`Lowering::warp_barrier`]) joins a fixed set of whole warps in one block.
//!   - A _completion barrier_ is a native `mbarrier` object in shared memory. A phase of the barrier ends after a fixed
//!     number of arrivals and the transfer of all expected bytes. Waiting threads pass the parity of the phase that
//!     they need, which is zero for the first phase and alternates from there. The other block can complete a phase,
//!     for example with the commit of a product, so these waits have cluster scope.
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
//! The [`split_products`](crate::kernels::gpu::scheduling::split_products) module lists all completion barriers of the
//! schedule along with their users.

use ryft_mlir::dialects::nvvm::{SharedSpace, Tcgen05FenceKind};
use ryft_mlir::dialects::{llvm, nvvm};
use ryft_mlir::{Block, DetachedBlock, Type};

use crate::kernels::gpu::Error;
use crate::kernels::gpu::lowering::{KernelValue, Lowering, append};
use crate::kernels::gpu::scheduling::placement::{Completion, SIGNALS, SplitProductPlacement, WarpJoin};
use crate::kernels::gpu::scheduling::split_products::{READERS_DONE, REDUCTION_THREADS, ROW_THREADS};
use crate::kernels::gpu::synchronization::ClusterOrder;

/// Local completion barriers and warp barriers of a split-product loop, at the locations that its placement selects.
#[derive(Copy, Clone)]
pub(crate) struct SplitProductBarriers<'o, 'c, 't> {
    /// Physical locations of the schedule, which supply the native indices of the warp barriers.
    placement: &'o SplitProductPlacement,

    /// Shared memory pointers to this block's copies of the completion barriers, indexed by [`Completion::index`].
    /// The placement has already been applied to the addresses.
    completions: [KernelValue<'c, 't>; SIGNALS],

    /// Local completion of the input needed only for the second publication.
    late_rows: Option<KernelValue<'c, 't>>,

    /// The early publication occurs inside the same fragment loop as the late one.
    early_release: Option<KernelValue<'c, 't>>,

    /// With 256 rows the two updates read packed tensor memory and have separate signals from the peer exchange.
    wide: bool,

    /// Actual participant counts from the assigned ranges.
    participants: [usize; 2],

    /// The first projection's reader completion is a local handoff from each warp to the matrix issuer.
    release_by_warp: bool,
}

impl<'o, 'c, 't> SplitProductBarriers<'o, 'c, 't> {
    /// Binds the shared memory pointers of the completion barriers, which must be in logical order.
    pub(super) fn new(
        placement: &'o SplitProductPlacement,
        completions: [KernelValue<'c, 't>; SIGNALS],
        wide: bool,
    ) -> Self {
        Self {
            placement,
            completions,
            wide,
            participants: [ROW_THREADS.len(), REDUCTION_THREADS.len()],
            late_rows: None,
            early_release: None,
            release_by_warp: false,
        }
    }

    /// Sets the thread counts for both joins and selects how row readers signal completion.
    pub(super) fn with_participants(mut self, rows: usize, reductions: usize, release_by_warp: bool) -> Self {
        self.participants = [rows, reductions];
        self.release_by_warp = release_by_warp;
        self
    }

    /// Binds the second completion and the optional release of the first completion.
    pub(super) fn with_row_copies(mut self, late: KernelValue<'c, 't>, release: Option<KernelValue<'c, 't>>) -> Self {
        self.late_rows = Some(late);
        self.early_release = release;
        self
    }

    /// Whether each row warp signals the leader after reading both fragments of the first projection.
    pub(crate) fn release_by_warp(&self) -> bool {
        self.release_by_warp
    }

    /// Local signal for the copy issuer after the first publication joins.
    pub(crate) fn early_release(&self) -> Option<KernelValue<'c, 't>> {
        self.early_release
    }

    /// Returns the completion of the separately staged second row load.
    pub(crate) fn late_rows(&self) -> Option<KernelValue<'c, 't>> {
        self.late_rows
    }

    /// Returns the pointers of all completion barriers in logical order.
    pub(super) fn completions(&self) -> &[KernelValue<'c, 't>; SIGNALS] {
        &self.completions
    }

    /// Returns the pointer of this block's copy of `completion`.
    pub(crate) fn completion(&self, completion: Completion) -> KernelValue<'c, 't> {
        self.completions[completion.index()]
    }
}

impl<'c, 't> Lowering<'c, 't> {
    /// Waits until `completion` reaches parity `phase` in this block and then acquires the products that it covers for
    /// reads of tensor memory.
    pub(crate) fn acquire_split_product(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        barriers: &SplitProductBarriers<'_, 'c, 't>,
        completion: Completion,
        phase: KernelValue<'c, 't>,
    ) -> Result<(), Error> {
        self.wait_cluster_barrier(block, barriers.completion(completion), phase)?;
        self.tmem_fence(block, Tcgen05FenceKind::After)
    }

    /// Joins the row warps. When publishing a result, complete the tensor reads and make the stores visible in the
    /// indicated shared memory space before a row thread signals the matrix issuer.
    pub(crate) fn join_split_product_rows(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        barriers: &SplitProductBarriers<'_, 'c, 't>,
        publish: Option<SharedSpace>,
    ) -> Result<(), Error> {
        if let Some(space) = publish {
            self.tmem_fence(block, Tcgen05FenceKind::Before)?;
            self.fence_async_shared_space(block, space)?;
        }

        self.warp_barrier(block, barriers.placement.join(WarpJoin::Rows).index(), barriers.participants[0])
    }

    /// Joins the four reduction warps without blocking row computation on the same block. The caller must first emit
    /// the fence for the accesses that the join publishes.
    pub(crate) fn join_split_product_reductions(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        barriers: &SplitProductBarriers<'_, 'c, 't>,
    ) -> Result<(), Error> {
        self.warp_barrier(block, barriers.placement.join(WarpJoin::Reduction).index(), barriers.participants[1])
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
    pub(crate) fn leader_barrier(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        barrier: KernelValue<'c, 't>,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let rank = self.integer(block, 32, 0)?;
        let pointer = self.mlir_context.llvm_pointer_type(7)?;
        append(block, nvvm::mapa(&[barrier, rank], &[pointer.as_ref()], &[], false, self.location)?)
    }

    /// Contributes one arrival to the leader's copy of `completion`. Both blocks use cluster scope, including the
    /// leader itself. The caller selects one thread per participant, which can be a block or a row warp, and emits this
    /// only after the work that the signal announces.
    pub(crate) fn signal_leader(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        barriers: &SplitProductBarriers<'_, 'c, 't>,
        completion: Completion,
    ) -> Result<(), Error> {
        let leader = self.leader_barrier(block, barriers.completion(completion))?;
        // The tensor fences and warp joins precede these signals. For wide rows the updates only need local
        // publication, and the last tensor read releases the columns independently of the additive global stores. The
        // reduction warps drain those stores separately. The peer publishes its own exchange destination with `Ready`
        // and orders the read of the leader's source with a separate full release.
        let order = match completion {
            // Only the verified reader handoff repurposes this panel barrier. Its tensor reads are fenced before the
            // full warp join. No global memory is exchanged through this signal.
            READERS_DONE if barriers.wide && barriers.release_by_warp => ClusterOrder::Shared,
            Completion::Transformed | Completion::Partial(1) | Completion::Ready | Completion::Released
                if barriers.wide =>
            {
                ClusterOrder::Shared
            }
            _ => ClusterOrder::Global,
        };
        self.arrive_cluster_barrier(block, leader, order)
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
        self.wait_cluster_barrier(block, barrier, phase)
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use ryft_mlir::dialects::nvvm::SharedSpace;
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
    fn test_split_product_barriers() {
        let context = Context::new();
        let location = context.unknown_location();
        let pointer = context.llvm_pointer_type(3).unwrap();
        let block = context.block(&[(pointer.as_ref(), location); SIGNALS]);
        let completions = std::array::from_fn(|index| block.argument(index).unwrap().as_ref());
        let placement = SplitProductPlacement::default();
        let barriers = SplitProductBarriers::new(&placement, completions, false);
        assert_eq!(barriers.completions(), &completions);
        assert_eq!(barriers.completion(Completion::Load(0, 0)), completions[0]);
        assert_eq!(barriers.completion(Completion::Load(1, 1)), completions[3]);
        assert_eq!(barriers.completion(Completion::Staged(1)), completions[5]);
        assert_eq!(barriers.completion(Completion::Updated(0)), completions[10]);
    }

    #[test]
    fn test_lowering_split_product_joins() {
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
        let placement = SplitProductPlacement::default();
        let barriers = SplitProductBarriers::new(&placement, completions, false);

        // The 256 row threads and the 128 reduction threads use separate native barriers.
        lowering.join_split_product_rows(&mut block, &barriers, None).unwrap();
        lowering.join_split_product_reductions(&mut block, &barriers).unwrap();
        let joins = block.operations().unwrap().map(Result::unwrap).collect::<Vec<_>>();
        assert_eq!(names(&block), ["arith.constant", "arith.constant", "llvm.nvvm.barrier.cta.sync.count"].repeat(2),);
        assert_eq!(integer_constant(joins[2].operand_value(0).unwrap()), 1);
        assert_eq!(integer_constant(joins[2].operand_value(1).unwrap()), 256);
        assert_eq!(integer_constant(joins[5].operand_value(0).unwrap()), 2);
        assert_eq!(integer_constant(joins[5].operand_value(1).unwrap()), 128);

        // A publishing join completes the tensor reads and the shared stores first.
        let mut block = context.block(&arguments);
        lowering.join_split_product_rows(&mut block, &barriers, Some(SharedSpace::Cluster)).unwrap();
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

        // Acquiring a product waits for its completion barrier before the fence for tensor reads.
        let mut block = context.block(&arguments);
        let completions = std::array::from_fn(|index| block.argument(index).unwrap().as_ref());
        let phase = block.argument(SIGNALS).unwrap().as_ref();
        let barriers = SplitProductBarriers::new(&placement, completions, false);
        lowering.acquire_split_product(&mut block, &barriers, Completion::Staged(0), phase).unwrap();
        assert_eq!(names(&block), ["scf.while", "nvvm.tcgen05.fence"]);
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
        let placement = SplitProductPlacement::default();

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
        let barriers = SplitProductBarriers::new(&placement, completions, false);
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
