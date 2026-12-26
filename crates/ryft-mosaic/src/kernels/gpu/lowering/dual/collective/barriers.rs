//! Barrier primitives for the groups of warps that cooperate on collective products.
//!
//! The collective schedule never uses a block barrier inside its loops, because its warps run separate loops. During
//! emission it uses the functions in this module for two narrower kinds of synchronization.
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
//! The [`collective`](crate::kernels::gpu::lowering::dual::collective) module lists all completion barriers of the
//! schedule along with their users.

use ryft_mlir::dialects::{arith, llvm, nvvm, scf};
use ryft_mlir::{Attribute, Block, DetachedBlock, Type, TypeRef, UnknownLocationRef};

use crate::kernels::gpu::Error;
use crate::kernels::gpu::lowering::{KernelValue, Lowering, append};

impl<'c, 't> Lowering<'c, 't> {
    /// Synchronizes a fixed set of whole warps in one block. The aligned `nvvm.barrier` operation would require every
    /// thread in the block to execute the same instruction.
    ///
    /// # Parameters
    ///
    ///   - `block`: MLIR block that receives the operation.
    ///   - `id`: Native barrier index, which must be below 16. Groups of warps that synchronize independently need
    ///     different indices.
    ///   - `threads`: Number of threads that must arrive, which must be a non-zero multiple of 32.
    pub(in crate::kernels::gpu::lowering) fn warp_barrier(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        id: usize,
        threads: usize,
    ) -> Result<(), Error> {
        debug_assert!(id < 16 && threads != 0 && threads.is_multiple_of(32));
        let id = self.integer(block, 32, id as u64)?;
        let threads = self.integer(block, 32, threads as u64)?;
        self.barrier_intrinsic(block, "llvm.nvvm.barrier.cta.sync.count", &[id, threads])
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
    pub(super) fn mapped_barrier(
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

    /// Contributes one arrival to the leader's copy of `barrier`. Both blocks use cluster scope, including the leader
    /// itself. The caller selects one thread per block and emits this only after the work that the signal announces.
    pub(in crate::kernels::gpu::lowering) fn signal_leader(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        barrier: KernelValue<'c, 't>,
    ) -> Result<(), Error> {
        let leader = self.leader_barrier(block, barrier)?;
        let one = self.integer(block, 32, 1)?;

        // The mapped pointer selects the destination. Disable multicast and leave the CTA mask empty.
        let mask = self.integer(block, 32, 0)?;
        let multicast = self.integer(block, 1, 0)?;
        self.barrier_intrinsic(
            block,
            "llvm.nvvm.mbarrier.arrive.scope.cluster.space.cluster",
            &[leader, one, mask, multicast],
        )
    }

    /// Waits until the phase of `barrier` with parity `phase` completes. Only a thread of the leader can run this wait,
    /// because it reads the local copy. The wait has cluster scope to acquire arrivals from both blocks. A native
    /// try-wait may resume before the phase completes, so the emitted loop retries until it succeeds.
    pub(super) fn wait_leader(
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

    /// Emits a call to the LLVM barrier intrinsic `name`, which must not return a value.
    fn barrier_intrinsic(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        name: &str,
        inputs: &[KernelValue<'c, 't>],
    ) -> Result<(), Error> {
        block.append_operation(llvm::call_intrinsic(
            inputs,
            &[],
            None,
            self.mlir_context.string_attribute(name).as_ref(),
            None,
            None,
            None,
            None,
            None,
            self.location,
        )?)?;
        Ok(())
    }
}
