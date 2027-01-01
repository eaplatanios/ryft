//! Streaming a two-block reduction through a ring of contiguous four-word fragments.
//!
//! Lane t holds row t mod 64 of one block and column half floor(t/64). The explicit view checked by ProductLoop maps
//! each successive four columns to a 128-lane sector. A sector is 2048 bytes. Adjacent sectors share a transfer, and
//! four transfers fit in the existing 16 KiB allocation.

use ryft_core::ReferenceAccessMode;
use ryft_mlir::dialects::nvvm::{Tcgen05FenceKind, Tcgen05LdStShape, Tcgen05WaitKind};
use ryft_mlir::dialects::vector::ShuffleArguments;
use ryft_mlir::dialects::{arith, llvm, nvvm, vector};
use ryft_mlir::{Block, DetachedBlock, Type};

use crate::kernels::gpu::Error;
use crate::kernels::gpu::lowering::dual::split_products::SplitProductBarriers;
use crate::kernels::gpu::lowering::memory::Reduction;
use crate::kernels::gpu::lowering::{KernelValue, Lowering, Reference, append};
use crate::kernels::gpu::scheduling::placement::Completion;

/// Number of four-element vectors per tensor lane in one transfer.
const VECTORS: usize = 2;
const THREADS: usize = 128;
const VECTOR_BYTES: usize = 4 * size_of::<f32>();

pub(super) const BYTES: usize = THREADS * VECTORS * VECTOR_BYTES;
pub(super) const SLOTS: usize = Reduction::SPLIT_PRODUCT_SHARED_BYTES / BYTES;
pub(super) const GROUPS: usize = 64 / (4 * VECTORS);

const _: () = {
    assert!(GROUPS.is_multiple_of(SLOTS));
    assert!(SLOTS * BYTES == Reduction::SPLIT_PRODUCT_SHARED_BYTES);
};

impl<'c, 't> Lowering<'c, 't> {
    /// Issues one additive transfer. Both pointers must be 16-byte aligned. The elected issuer must commit the group
    /// and retain the shared input until a read wait completes.
    pub(super) fn reduce_contiguous_f32(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        global: KernelValue<'c, 't>,
        slot: KernelValue<'c, 't>,
        bytes: usize,
    ) -> Result<(), Error> {
        assert!(bytes != 0 && bytes.is_multiple_of(16) && u32::try_from(bytes).is_ok());
        let word = self.mlir_context.signless_integer_type(32);
        let shared = append(block, llvm::ptrtoint(slot, word, self.location)?)?;
        let size = self.integer(block, 32, bytes as u64)?;

        // Tie the unused output to the size input, as in the multicast store. The memory clobber orders the issue with
        // respect to staging and group management.
        self.inline_assembly(
            block,
            "cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [$1], [$2], $0;",
            "=r,l,r,0,~{memory}",
            &[global, shared, size],
            word.as_ref(),
        )?;

        Ok(())
    }

    /// The reducing pipeline has proved all starts aligned and complete, including the captured row bound.
    /// The full-width check in ProductLoop rules out padding between adjacent rows.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn reduce_fragments(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        destination: &Reference<'c, 't>,
        tensor: KernelValue<'c, 't>,
        rank: KernelValue<'c, 't>,
        slots: KernelValue<'c, 't>,
        issuer: KernelValue<'c, 't>,
        barriers: &SplitProductBarriers<'_, 'c, 't>,
    ) -> Result<(), Error> {
        let location = self.location;

        debug_assert_eq!(destination.shape.as_slice(), [128, 128]);
        debug_assert_eq!(destination.strides.as_slice(), [128, 1]);

        self.record_access(&destination.buffer, ReferenceAccessMode::Write);
        let base = self.tmem_lane(block, tensor)?;
        let shape = Tcgen05LdStShape::Shape32x32b;
        let words =
            [self.tmem_issue_load(block, base, 0, 32, shape)?, self.tmem_issue_load(block, base, 32, 32, shape)?];
        self.tmem_complete(block, Tcgen05WaitKind::Load)?;
        self.tmem_fence(block, Tcgen05FenceKind::Before)?;
        self.join_split_product_reductions(block, barriers)?;
        self.when(block, issuer, |body| self.signal_leader(body, barriers, Completion::Released))?;

        let lane = self.index(block, THREADS - 1)?;
        let lane = append(block, arith::andi(self.thread, lane, location)?)?;
        let stride = self.index(block, VECTOR_BYTES)?;
        let local = append(block, arith::muli(lane, stride, location)?)?;
        let word = self.mlir_context.signless_integer_type(32);
        let local = append(block, arith::index_castui(local, word, location)?)?;
        let local = append(block, arith::addi(slots, local, location)?)?;
        let rank = append(block, arith::index_castui(rank, self.mlir_context.index_type(), location)?)?;
        let extent = self.index(block, GROUPS * BYTES / size_of::<f32>())?;
        let offset = append(block, arith::muli(rank, extent, location)?)?;
        let offset = append(block, arith::addi(destination.offset, offset, location)?)?;
        let result_type = self.tmem_words(4)?;
        for group in 0..GROUPS {
            let start = group % SLOTS * BYTES;
            for sector in 0..VECTORS {
                let first = (group * VECTORS + sector) * 4;
                let words = words[first / 32];
                let mask = [0, 1, 2, 3].map(|i| (first % 32 + i) as i64);
                let mask = self.mlir_context.dense_i64_array_attribute(&mask)?;
                let arguments = ShuffleArguments { first: words, second: words, result_type, mask };
                let value = append(block, vector::shuffle(arguments, location)?)?;
                let address = self.add_offset(block, local, start + sector * THREADS * VECTOR_BYTES)?;
                let destination = self.shared_pointer_at(block, address)?;
                block.append_operation(llvm::store(value, destination, Some(16), false, location)?)?;
            }

            self.fence_async_shared(block)?;
            self.join_split_product_reductions(block, barriers)?;
            self.when(block, issuer, |body| {
                let delta = self.index(body, group * BYTES / size_of::<f32>())?;
                let element = append(body, arith::addi(offset, delta, location)?)?;
                let global = self.element_pointer(body, destination.buffer.memref(), element, size_of::<f32>(), 1)?;
                let slot = self.add_offset(body, slots, start)?;
                let slot = self.shared_pointer_at(body, slot)?;
                self.reduce_contiguous_f32(body, global, slot, BYTES)?;
                body.append_operation(nvvm::cp_async_bulk_commit_group(&[], &[], &[], false, location)?)?;
                self.wait_stores(body, SLOTS - 1, true)
            })?;
            self.join_split_product_reductions(block, barriers)?;
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use ryft_kernels::KernelSchedule;
    use ryft_mlir::{Block, Context, Operation, OperationRef, Region, Value};

    use crate::kernels::gpu::Compiler;
    use crate::kernels::gpu::lowering::dual::tests::{cluster_options, target, terminal_definition};
    use crate::kernels::gpu::lowering::tests::{evaluate, integer_constant, producer};
    use crate::kernels::gpu::scheduling::split_products::SPLIT_PRODUCT_THREADS;
    use crate::kernels::gpu::scheduling::{LoopSchedule, ProductSchedule};
    use crate::kernels::gpu::tests::{named_operations, operations};

    /// Returns the bulk additions for the in-loop reduction, before either terminal accumulation.
    fn transfers<'o, 'c, 't>(all: &[OperationRef<'o, 'c, 't>]) -> Vec<OperationRef<'o, 'c, 't>> {
        all.iter()
            .copied()
            .filter(|op| {
                op.name().as_str() == Ok("llvm.inline_asm")
                    && op
                        .string_attribute("asm_string")
                        .unwrap()
                        .string()
                        .as_str()
                        .unwrap()
                        .starts_with("cp.reduce.async.bulk.")
            })
            .take(8)
            .collect()
    }

    #[test]
    fn test_lowering_reduce_contiguous_f32() {
        let options = cluster_options(SPLIT_PRODUCT_THREADS)
            .with_loop_schedule(LoopSchedule::Products(ProductSchedule::SplitProducts));
        let definition = terminal_definition::<0>();
        let kernel = definition.verify().unwrap();
        let context = Context::new();
        let module = Compiler.module(&context, &kernel, &target(), &options, &KernelSchedule::new()).unwrap();
        let issues = transfers(&operations(&module));
        assert_eq!(issues.len(), 8);
        for issue in issues {
            assert_eq!(
                issue.string_attribute("asm_string").unwrap().string().as_str().unwrap(),
                "cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [$1], [$2], $0;",
            );
            assert_eq!(integer_constant(issue.operand_value(2).unwrap()), 4096);
            assert_eq!(producer(issue.operand_value(1).unwrap()).name().as_str(), Ok("llvm.ptrtoint"));
        }
    }

    #[test]
    fn test_lowering_reduce_fragments() {
        let options = cluster_options(SPLIT_PRODUCT_THREADS)
            .with_loop_schedule(LoopSchedule::Products(ProductSchedule::SplitProducts));
        let definition = terminal_definition::<0>();
        let kernel = definition.verify().unwrap();
        let context = Context::new();
        let module = Compiler.module(&context, &kernel, &target(), &options, &KernelSchedule::new()).unwrap();
        let [launch] = named_operations(&module, "gpu.launch");
        let body = launch.region(0).unwrap().blocks().unwrap().next().unwrap().unwrap();
        let thread = body.argument(3).unwrap().as_ref();
        let all = operations(&module);
        let issues = transfers(&all);
        assert_eq!(issues.len(), 8);
        let base = evaluate(issues[0].operand_value(1).unwrap(), vec![(thread, 0)]);
        let mut stores = Vec::new();
        let mut groups = 0;
        for operation in all {
            if operation.name().as_str() == Ok("llvm.store") {
                stores.push(operation.operand_value(1).unwrap());
            } else if operation == issues[groups] {
                // Two consecutive 2 KiB sectors feed each addition. The fifth addition reuses the first slot.
                let slot = evaluate(operation.operand_value(1).unwrap(), vec![(thread, 0)]);
                assert_eq!(slot, base + groups % 4 * 4096);
                for (sector, &pointer) in stores[stores.len() - 2..].iter().enumerate() {
                    for lane in 0..128 {
                        let address = evaluate(pointer, vec![(thread, lane)]);
                        assert_eq!(address, slot + sector * 2048 + lane * 16);
                    }
                }
                groups += 1;
                if groups == issues.len() {
                    break;
                }
            }
        }
        assert_eq!(groups, 8);
    }
}
