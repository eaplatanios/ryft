//! Overlaps a streamed output with the next contraction on a repeated grid.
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

use ryft_core::InstructionId;
use ryft_mlir::DetachedBlock;
use ryft_mlir::dialects::arith::{self, IntegerComparisonPredicate};

use crate::kernels::gpu::Error;
use crate::kernels::gpu::lowering::tmem::Tmem;
use crate::kernels::gpu::lowering::{Buffer, DeferredStore, KernelValue, Lowered, Lowering, Plan, append};

impl<'c, 't> Lowering<'c, 't> {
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
        self.deferred_store = Some(DeferredStore { owner, slab, slots, destination, empty, offset: empty, phase });
        Ok(())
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
        self.when_active(block, active, |lowering, body| {
            let source = lowering.store_accumulator(body, true)?;
            let store = lowering.deferred_store.as_ref().unwrap();
            let mut destination = store.destination.clone();
            destination.offset = store.offset;
            lowering.store_previous_product(body, store.slab, store.slots, &source, &destination)
        })
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use pretty_assertions::assert_eq;

    use ryft_kernels::KernelSchedule;
    use ryft_mlir::{Context, Operation};

    use crate::kernels::gpu::lowering::products::streamed_product;
    use crate::kernels::gpu::lowering::tests::{assert_serializes, integer_constant};
    use crate::kernels::gpu::scheduling::{LoopSchedule, LoopWork, Schedule};
    use crate::kernels::gpu::tests::{named_operations, operations};
    use crate::kernels::gpu::{Compiler, Options, Target};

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
