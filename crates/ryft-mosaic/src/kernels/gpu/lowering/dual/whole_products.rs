//! Whole-product schedule for [`DualProducts`]. Each block owns its copy and product barriers. The only shared
//! state between them is the pair of transformed tiles that the first block writes into the peer. The two cluster
//! barriers of each iteration delimit the interval when the peer can read those tiles.
//!
//! The [schedule diagram](crate::kernels::gpu::lowering::dual#whole-product-schedule) shows how matrices map to slots.

use ryft_core::{Array, ArrayIrValue, ArrayMemberType, AtomId, DataType, RegionRef, Typed};
use ryft_kernels::{KernelExtension, KernelOperation};
use ryft_mlir::DetachedBlock;
use ryft_mlir::dialects::arith::IntegerComparisonPredicate;
use ryft_mlir::dialects::nvvm::{SharedSpace, Tcgen05FenceKind, Tcgen05WaitKind};
use ryft_mlir::dialects::{arith, memref};

use crate::kernels::gpu::Error;
use crate::kernels::gpu::lowering::dual::accumulation::SumOutput;
use crate::kernels::gpu::lowering::dual::{DualProducts, Sources, TILE_BYTES};
use crate::kernels::gpu::lowering::memory::Reduction;
use crate::kernels::gpu::lowering::placement::slot;
use crate::kernels::gpu::lowering::tiles::TileLayout;
use crate::kernels::gpu::lowering::tmem::ProductInput;
use crate::kernels::gpu::lowering::{KernelValue, Lowered, Lowering, append, element_type};
use crate::kernels::gpu::scheduling::placement::TENSOR_COLUMNS;
use crate::kernels::gpu::scheduling::whole_products::{
    INPUT_OFFSETS, WholeProductDrain, WholeProductSetup, WholeProductStep,
};

/// The first block stages both changing inputs here, one at a time.
const MATRIX: usize = INPUT_OFFSETS[0];

/// The first block writes the transpose here before the reduction consumes it.
const TRANSPOSE: usize = INPUT_OFFSETS[1];

/// Two reduction buffers follow the transpose in the first block.
const REDUCTION: usize = TRANSPOSE + TILE_BYTES;

/// Byte offset of the tiles with one value per row in the whole-product schedule. They follow the matrices and the
/// reduction buffers.
///
/// The first block needs four tiles for two full matrices (i.e., the invariant input and the current changing input),
/// one tile for the transposed rows and [`Reduction::SHARED_BYTES`] for two asynchronous reduction buffers. The peer
/// needs two tiles for the transformed rows and four for two full matrices, which also fit below this offset. Both
/// blocks use the same offsets for their barriers.
pub(super) const ROWS: usize = REDUCTION + Reduction::SHARED_BYTES;

impl<'c, 't> Lowering<'c, 't> {
    /// Emits the first block's projections and reduction and the peer's two updates. Each pair has its own
    /// issue order. A product keeps its physical slot when it moves, but takes the phase of its new position.
    ///
    /// Each block owns its tensor memory allocation, barriers and TMA transactions, and thread zero of each block
    /// issues all copies and products. Cluster barriers protect the tiles in the peer between their publication and
    /// their last use.
    ///
    /// # Parameters
    ///
    ///   - `block`: MLIR block that receives the operations.
    ///   - `products`: Plan of the loop, which must use the whole-product schedule.
    ///   - `body`: Body region of the loop.
    ///   - `values`: Lowered values of the entry region, indexed by atom. It must contain the references to the kernel
    ///     parameters and the outputs of all retained setup instructions.
    ///   - `captures`: Lowered loop inputs, indexed by their position in the loop state.
    ///   - `inputs`: Uniform inputs of the row computation, paired with the body atoms that they supply. The function
    ///     adds the inputs with one value per row and the counter.
    ///   - `count`: Number of iterations as a 32-bit integer, which must be equal in both blocks.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn whole_products<Extension: KernelExtension>(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        products: &DualProducts,
        body: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        values: &[Option<Lowered<'c, 't>>],
        captures: &[Option<Lowered<'c, 't>>],
        mut inputs: Vec<(AtomId, KernelValue<'c, 't>)>,
        count: KernelValue<'c, 't>,
    ) -> Result<(), Error> {
        let location = self.location;
        let word = self.mlir_context.signless_integer_type(32);
        let copies = &products.copies;
        let channels = products.channels;
        let Sources::WholeProducts { invariant, additional, loads, plan, .. } = &products.sources else {
            unreachable!()
        };

        for (position, initial) in &products.row_inputs {
            inputs.push((body.input_ids()[*position], self.initialize_row(block, initial, values)?));
        }

        let columns = plan.columns();
        let rank = self.pair_rank.take().unwrap();
        let zero = self.index(block, 0)?;
        let producer = append(block, arith::cmpi(rank, zero, IntegerComparisonPredicate::Equal, location)?)?;
        let consumer = append(block, arith::cmpi(rank, zero, IntegerComparisonPredicate::NotEqual, location)?)?;
        let address = self.storage[&slot(0)].memref();
        let tensor = self.tmem_allocate_columns(block, address, TENSOR_COLUMNS)?;

        // `lane` is the tensor memory address of column 0 in the rows that belong to the current warp.
        let lane = self.tmem_lane(block, tensor)?;
        let shared =
            append(block, memref::extract_aligned_pointer_as_index(self.pipeline_barriers.unwrap(), location)?)?;
        let shared = append(block, arith::index_castui(shared, word, location)?)?;
        let matrix = self.add_offset(block, shared, MATRIX)?;
        let transpose = self.add_offset(block, shared, TRANSPOSE)?;
        let peer = plan.inputs([matrix, transpose]);
        let slots = self.add_offset(block, shared, REDUCTION)?;
        let barrier = self.add_offset(block, shared, products.bytes() - 16)?;
        let copy = self.add_offset(block, barrier, 8)?;
        let barrier = self.shared_pointer_at(block, barrier)?;
        let copy = self.shared_pointer_at(block, copy)?;
        self.initialize_barrier(block, barrier)?;

        self.tmem_fence(block, Tcgen05FenceKind::After)?;
        for setup in plan.setup() {
            match setup {
                WholeProductSetup::StageInvariants => self.when_active(block, producer, |this, block| {
                    let source = values[invariant.input().atom().index()].as_ref().unwrap().reference();
                    let pointer = this.shared_pointer_at(block, shared)?;
                    this.stage_matrices(block, &[(*invariant, source, pointer)], copy)?;
                    this.initialize_matrix(block, lane, 256, additional, values)
                })?,
                WholeProductSetup::InitializeSums => self.when_active(block, consumer, |this, block| {
                    for (i, update) in products.updates.iter().enumerate() {
                        this.initialize_matrix(block, lane, columns[i], &update.initial, values)?;
                    }
                    Ok(())
                })?,
                WholeProductSetup::Join => {
                    self.tmem_complete(block, Tcgen05WaitKind::Store)?;
                    self.publish_products(block, rank)?;
                }
            }
        }

        let layout = |value, contiguous| TileLayout::swizzled_matrix(value, 128, channels, contiguous, DataType::BF16);
        let loads = loads.map(|index| &copies.loads()[index]);
        let left = self.tmem_swizzled_input(block, shared, layout(invariant.input(), false))?;
        let right = ProductInput::Tensor(self.tmem_address(block, tensor, 256)?);
        self.product_iterations(block, count, &[], |this, block, iteration, _| {
            let index = append(block, arith::index_castui(iteration, this.mlir_context.index_type(), location)?)?;

            // The producer completes three products per iteration, so the phase of its first product alternates between
            // iterations. The peer completes two, so its first product always starts in phase zero.
            let one = this.integer(block, 32, 1)?;
            let phase = append(block, arith::andi(iteration, one, location)?)?;
            let alternate = append(block, arith::xori(phase, one, location)?)?;
            let windows = [
                this.pipeline_window(block, loads[0], |position| captures[position].as_ref().unwrap(), index)?,
                this.pipeline_window(block, loads[1], |position| captures[position].as_ref().unwrap(), index)?,
            ];

            for &step in plan.steps() {
                match step {
                    WholeProductStep::Project(order) => this.when_active(block, producer, |this, block| {
                        let counter = body.input_ids()[copies.counter()];
                        let data_type = body.atoms()[counter.index()].r#type().as_array_type().unwrap().data_type();
                        let r#type = element_type(this.mlir_context, data_type)?;
                        inputs.push((counter, append(block, arith::index_castui(index, r#type, location)?)?));
                        let mut offset = ROWS;
                        for load in copies.loads().iter().filter(|load| load.matrix().is_none()) {
                            let source = this.pipeline_window(
                                block,
                                load,
                                |position| captures[position].as_ref().unwrap(),
                                index,
                            )?;
                            let address = this.add_offset(block, shared, offset)?;
                            let pointer = this.shared_pointer_at(block, address)?;
                            this.stage_rows(block, &source, pointer)?;
                            inputs.push((load.output().atom(), address));
                            offset += load.bytes();
                        }

                        // Both projections copy their changing input to the same shared memory, one after the other.
                        // The peer stages the right-hand side inputs of both updates together.
                        let pointer = this.shared_pointer_at(block, matrix)?;
                        for (issue, i) in order.map(usize::from).into_iter().enumerate() {
                            this.stage_matrices(block, &[(loads[i].matrix().unwrap(), &windows[i], pointer)], copy)?;
                            let destination = this.add_offset(block, tensor, i * 128)?;
                            this.tmem_local_product(
                                block,
                                [left, right][i],
                                matrix,
                                destination,
                                layout(loads[i].output(), false),
                                128,
                                DataType::BF16,
                                false,
                                barrier,
                                [phase, alternate][issue],
                            )?;
                        }
                        this.publish_product_rows(block, body, &products.rows, &inputs, lane, transpose, shared)?;
                        this.fence_async_shared_space(block, SharedSpace::Cluster)
                    })?,
                    WholeProductStep::StageUpdates(order) => this.when_active(block, consumer, |this, block| {
                        let pointers =
                            [this.shared_pointer_at(block, peer[0])?, this.shared_pointer_at(block, peer[1])?];
                        let tiles =
                            order.map(usize::from).map(|i| (loads[i].matrix().unwrap(), &windows[i], pointers[i]));
                        this.stage_matrices(block, &tiles, copy)
                    })?,
                    WholeProductStep::Publish => this.publish_products(block, rank)?,
                    WholeProductStep::Reduce => this.when_active(block, producer, |this, block| {
                        // The last of the three products has the same phase as the first. Reductions drain only
                        // before slot reuse or exit.
                        let input = this.tmem_packed_input(block, transpose, 128)?;
                        this.tmem_local_product(
                            block,
                            input,
                            shared,
                            tensor,
                            layout(invariant.input(), true),
                            channels,
                            DataType::BF16,
                            false,
                            barrier,
                            phase,
                        )?;
                        let destination = this.pipeline_store_window(
                            block,
                            &copies.stores()[0],
                            |position| captures[position].as_ref().unwrap(),
                            index,
                        )?;
                        this.reduce_product(block, products.reduction, &destination, tensor, slots)
                    })?,
                    WholeProductStep::Update(order) => this.when_active(block, consumer, |this, block| {
                        for (issue, i) in order.map(usize::from).into_iter().enumerate() {
                            let address = this.add_offset(block, shared, i * TILE_BYTES)?;
                            let input = this.tmem_packed_input(block, address, 128)?;
                            let destination = this.add_offset(block, tensor, columns[i])?;
                            let phase = this.integer(block, 32, issue as u64)?;
                            this.tmem_local_product(
                                block,
                                input,
                                peer[i],
                                destination,
                                layout(loads[i].output(), true),
                                channels,
                                DataType::BF16,
                                true,
                                barrier,
                                phase,
                            )?;
                        }
                        Ok(())
                    })?,
                    WholeProductStep::Release => this.publish_products(block, rank)?,
                }
            }

            Ok(Vec::new())
        })?;

        for drain in plan.drain() {
            match drain {
                WholeProductDrain::WaitReductions => {
                    self.when_active(block, producer, |this, block| this.wait_reductions(block))?;
                }
                WholeProductDrain::StoreSums => self.when_active(block, consumer, |this, block| {
                    for (i, update) in products.updates.iter().enumerate() {
                        let base = this.add_offset(block, lane, columns[i])?;
                        let SumOutput::Store(output) = &update.output else {
                            unreachable!("only split products accumulate terminal sums")
                        };
                        this.store_outputs(block, base, None, output, &[], values)?;
                    }
                    Ok(())
                })?,
                WholeProductDrain::Retire => {
                    self.tmem_fence(block, Tcgen05FenceKind::Before)?;
                    self.tmem_finish_products(block, barrier)?;
                    self.tmem_release_columns(block, tensor, TENSOR_COLUMNS)?;
                }
            }
        }

        Ok(())
    }

    /// Joins both blocks of the whole-product schedule with a block barrier followed by a cluster barrier.
    ///
    /// Everywhere else in this schedule [`Self::pair_rank`] is unset, so barriers stay local to a block and
    /// transfers and products complete independently. This function restores `rank` only for the duration of the
    /// rendezvous. All threads of both blocks must reach it.
    fn publish_products(&mut self, block: &mut DetachedBlock<'c, 't>, rank: KernelValue<'c, 't>) -> Result<(), Error> {
        self.pair_rank = Some(rank);
        self.global_barrier(block)?;
        self.pair_rank = None;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use pretty_assertions::assert_eq;

    use ryft_kernels::KernelSchedule;
    use ryft_mlir::{Context, Operation};

    use crate::kernels::gpu::Compiler;
    use crate::kernels::gpu::lowering::dual::tests::{cluster_options, lower, project_definition, target};
    use crate::kernels::gpu::lowering::tests::{assert_serializes, integer_constant, producer};
    use crate::kernels::gpu::scheduling::{LoopSchedule, LoopWork, ProductSchedule, Schedule, WholeProductOrder};
    use crate::kernels::gpu::tests::{named_operations, operations};

    #[test]
    fn test_lowering_whole_products() {
        let context = Context::new();
        let module = lower(&context, &project_definition::<256>(), ProductSchedule::WholeProducts);

        // Each CTA issues its own products. Both projections must be available before the updates begin.
        let mut products = Vec::new();
        let mut issued = 0;
        let mut exchange = Vec::new();
        let mut reductions = 0;
        for operation in operations(&module) {
            match operation.name().as_str().unwrap() {
                "llvm.call_intrinsic" => match operation.string_attribute("intrin").unwrap().string().as_str().unwrap()
                {
                    "llvm.nvvm.tcgen05.mma.tensor" | "llvm.nvvm.tcgen05.mma.shared" => {
                        assert_eq!(integer_constant(operation.operand_value(6).unwrap()), 1);
                        issued += 1;
                    }
                    "llvm.nvvm.cp.async.bulk.tensor.reduce.tile.3d" => reductions += 1,
                    _ => {}
                },
                "nvvm.tcgen05.commit" => products.push(std::mem::take(&mut issued)),
                "nvvm.cluster.arrive" if !products.is_empty() => exchange.push((products.len(), "arrive")),
                "nvvm.cluster.wait" if !products.is_empty() => exchange.push((products.len(), "wait")),
                _ => {}
            }
        }
        assert_eq!(products, [16, 16, 8, 8, 8]);
        assert_eq!(exchange, [(2, "arrive"), (2, "wait"), (5, "arrive"), (5, "wait")]);

        // The reduction streams four groups of 64 columns through two slots, then drains the last transfer.
        assert_eq!(reductions, 4);
        let waits = named_operations::<5>(&module, "nvvm.cp.async.bulk.wait_group");
        assert_eq!(waits.map(|wait| wait.integer_attribute("group").unwrap().signless_value()), [1, 1, 1, 1, 0]);
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_whole_products_reversed() {
        let definition = project_definition::<256>();
        let kernel = definition.verify().unwrap();
        let work = LoopWork::new(&kernel).unwrap();
        let step = work.entry().only_loop().unwrap();
        let body = step.body();
        let order = WholeProductOrder::new(&step, |blocks| {
            blocks.stage_invariants()?;
            blocks.initialize_sums()?;
            blocks.join()?;

            blocks.stage_projection(&body.load(1)?)?;
            blocks.project(&body.product(1)?)?;
            blocks.stage_projection(&body.load(0)?)?;
            blocks.project(&body.product(0)?)?;
            blocks.write_rows()?;
            blocks.stage_updates([&body.product(2)?, &body.product(3)?])?;
            blocks.publish()?;
            blocks.reduce(&body.product(4)?)?;
            blocks.update(&body.product(3)?)?;
            blocks.update(&body.product(2)?)?;
            blocks.release()?;

            blocks.wait_reductions()?;
            blocks.store_sums()?;
            blocks.retire()
        })
        .unwrap();
        let plan = Schedule::whole_products(order);
        let options = cluster_options(128).with_loop_schedule(LoopSchedule::Explicit(plan));
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(2).unwrap());
        let context = Context::new();
        let module = Compiler.module(&context, &kernel, &target(), &options, &schedule).unwrap();

        // Both projections trade places, so the first one now uses the resident tensor memory input.
        let issue = operations(&module)
            .into_iter()
            .find(|operation| {
                if operation.name().as_str() != Ok("llvm.call_intrinsic") {
                    return false;
                }
                let name = operation.string_attribute("intrin").unwrap().string();
                matches!(name.as_str(), Ok("llvm.nvvm.tcgen05.mma.shared" | "llvm.nvvm.tcgen05.mma.tensor"))
            })
            .unwrap();
        assert_eq!(issue.string_attribute("intrin").unwrap().string().as_str(), Ok("llvm.nvvm.tcgen05.mma.tensor"));

        // The copy order of the projections follows their issue order. The peer stages the inputs in the
        // original order, independently of the updates. Its two transfers credit a single transaction.
        let transfers = named_operations::<5>(&module, "nvvm.cp.async.bulk.tensor.shared.cluster.global");
        let sources = transfers.map(|operation| {
            let descriptor = producer(operation.operand_value(1).unwrap());
            descriptor.dense_integer_32_array_attribute_usize_value("rawConstantIndices", 0).unwrap() / 128
        });
        assert_eq!(sources, [0, 2, 1, 1, 2]);
        assert_eq!(transfers[3].operand_value(5).unwrap(), transfers[4].operand_value(5).unwrap());

        // Every product waits in issue order. The first block advances three times per iteration, its peer twice.
        let [_, _, first, _, second, _, reduction, update, other] =
            named_operations(&module, "nvvm.mbarrier.try_wait.parity");
        let phase = first.operand_value(1).unwrap();
        let alternate = producer(second.operand_value(1).unwrap());
        assert_eq!(producer(phase).name().as_str(), Ok("arith.andi"));
        assert_eq!(alternate.name().as_str(), Ok("arith.xori"));
        assert_eq!(alternate.operand_value(0).unwrap(), phase);
        assert_eq!(integer_constant(alternate.operand_value(1).unwrap()), 1);
        assert_eq!(reduction.operand_value(1).unwrap(), phase);
        assert_eq!(integer_constant(update.operand_value(1).unwrap()), 0);
        assert_eq!(integer_constant(other.operand_value(1).unwrap()), 1);
    }
}
