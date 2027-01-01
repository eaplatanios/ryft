//! Accumulate both running sums in a layout that keeps four neighboring tensor columns together.
//!
//! Each block owns 128 rows. Each group of four row warps owns 64 columns and writes two panels. In a panel, a quartet
//! of columns occupies 128 consecutive vectors of four floats, one per thread. The caller retires the last reads of
//! both fixed inputs. Reusing their slots lets the issuers commit both panels together without raising the shared
//! memory requirement.

use ryft_core::{
    ArrayIrOperation, ArrayMemberType, ArrayOperation, AtomId, DataType, InstructionId, ReferenceAccessMode, Typed,
};
use ryft_kernels::{KernelExtension, KernelOperation, VerifiedKernel};
use ryft_mlir::dialects::arith::IntegerComparisonPredicate;
use ryft_mlir::dialects::vector::ShuffleArguments;
use ryft_mlir::dialects::{arith, llvm, nvvm, vector};
use ryft_mlir::{Block, DetachedBlock};

use crate::kernels::gpu::Error;
use crate::kernels::gpu::lowering::dual::split_products::SplitProductBarriers;
use crate::kernels::gpu::lowering::epilogue::Epilogue;
use crate::kernels::gpu::lowering::pipeline::capture_starts;
use crate::kernels::gpu::lowering::{KernelValue, Lowered, Lowering, append};
use crate::kernels::gpu::scheduling::split_products::TILE_BYTES;

const ROWS: usize = 128;
const COLUMNS: usize = 128;
const PANEL: usize = COLUMNS / 4;
const ELEMENTS: usize = ROWS * PANEL;
const BYTES: usize = ELEMENTS * size_of::<f32>();
const VECTOR_BYTES: usize = 4 * size_of::<f32>();

const _: () = assert!(2 * BYTES == TILE_BYTES);

/// How the loop publishes one complete running sum.
pub(super) enum SumOutput {
    /// Write a converted or scaled matrix.
    Store(Epilogue),

    /// Add the transposed groups of columns to a shared destination.
    Add(Accumulation),
}

/// Direct, full-width global parameter and the first row of an aligned 256-row tile.
pub(super) struct Accumulation {
    /// Entry reference updated by the global addition.
    destination: AtomId,

    /// First output row of this program.
    row: AtomId,
}

impl Accumulation {
    /// Proves both stores, every intervening instruction and the permutation of each sum. The caller checks that each
    /// coordinate marked for setup is independent of the loop. The split-product reduction planner has ruled out all
    /// other accesses to these parameters.
    pub(super) fn pair<Extension: KernelExtension>(
        kernel: &VerifiedKernel<'_, Extension>,
        id: InstructionId,
        sums: [AtomId; 2],
        setup: &mut [bool],
    ) -> Option<[Self; 2]> {
        let definition = kernel.definition();
        let entry = definition.body().entry_region_ref();
        let producers = kernel.producers(entry.id())?;
        let starts = capture_starts(entry, None);
        let array = |atom: AtomId| entry.atoms()[atom.index()].r#type().as_array_type().ok().cloned();
        let source = |atom| {
            let index = producers.get(atom)?;
            let op = &entry.instructions()[index];
            let [input] = op.inputs() else { return None };
            let KernelOperation::Portable(ArrayIrOperation::Array(operation)) = op.operation() else { return None };
            (index > id.index()).then_some((*input, operation))
        };

        let mut outputs = [None, None];
        let mut permutations = 0;
        for (i, op) in entry.instructions().iter().enumerate().skip(id.index() + 1) {
            if !op.regions().is_empty() {
                return None;
            }

            let store = match op.operation() {
                KernelOperation::Portable(
                    ArrayIrOperation::Dimension(_) | ArrayIrOperation::DimensionFromScalar(_),
                ) => {
                    setup[i] = true;
                    continue;
                }
                KernelOperation::Portable(ArrayIrOperation::Array(
                    ArrayOperation::Reshape(_) | ArrayOperation::Transpose(_),
                )) => {
                    permutations += 1;
                    continue;
                }
                KernelOperation::TileStore(store) => store,
                _ => return None,
            };

            let &[destination, row, column, value] = op.inputs() else { return None };
            let position = entry.input_ids().iter().position(|&atom| atom == destination)?;
            let parameter = definition.operation().parameters().get(position)?;
            let shape = parameter.r#type().static_shape()?;
            if !store.is_reduction()
                || !store.transforms().is_empty()
                || store.block_shape() != [2 * ROWS, COLUMNS]
                || parameter.r#type().data_type() != DataType::F32
                || !matches!(shape.dimensions(), [rows, COLUMNS] if *rows != 0 && rows.is_multiple_of(2 * ROWS))
                || shape.dimensions() != parameter.mapping().block_shape()
                || !parameter.mapping().has_complete_tiles(definition.operation().grid(), shape.dimensions())
                || !starts[row.index()]?.is_multiple_of(2 * ROWS)
                || !starts[column.index()]?.is_zero()
            {
                return None;
            }

            let (transposed, ArrayOperation::Reshape(_)) = source(value)? else { return None };
            let (packed, ArrayOperation::Transpose(transpose)) = source(transposed)? else { return None };
            let (sum, ArrayOperation::Reshape(_)) = source(packed)? else { return None };
            let index = sums.iter().position(|&atom| atom == sum)?;
            if outputs[index].is_some()
                || array(sum)?.data_type() != DataType::F32
                || array(sum)?.static_dimensions()?.as_slice() != [2 * ROWS, COLUMNS]
                || array(packed)?.static_dimensions()?.as_slice() != [2, ROWS, COLUMNS / 4, 4]
                || transpose.permutation().normalize(4).ok()?.as_ref() != [0, 2, 1, 3]
            {
                return None;
            }

            outputs[index] = Some(Self { destination, row });
        }

        let [first, second] = outputs;
        let outputs = [first?, second?];
        (permutations == 6 && outputs[0].destination != outputs[1].destination).then_some(outputs)
    }

    /// The caller has retired all reads of both fixed matrices. All 256 row threads stage their vectors and publish
    /// them through the same named barrier as the row computations. Each issuer waits for both global writes before any
    /// thread can reuse the panels for the other sum.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit<'c, 't>(
        &self,
        lowering: &Lowering<'c, 't>,
        block: &mut DetachedBlock<'c, 't>,
        tensor: KernelValue<'c, 't>,
        rank: KernelValue<'c, 't>,
        fixed: [KernelValue<'c, 't>; 2],
        values: &[Option<Lowered<'c, 't>>],
        barriers: &SplitProductBarriers<'_, 'c, 't>,
    ) -> Result<(), Error> {
        let location = lowering.location;
        let context = lowering.mlir_context;
        let word = context.signless_integer_type(32);
        let destination = values[self.destination.index()].as_ref().unwrap().reference();
        let row = values[self.row.index()].as_ref().unwrap().dimension();
        debug_assert_eq!(destination.strides.as_slice(), [COLUMNS, 1]);
        lowering.record_access(&destination.buffer, ReferenceAccessMode::Write);

        let threads = lowering.index(block, ROWS)?;
        let group = append(block, arith::divui(lowering.thread, threads, location)?)?;
        let lane = append(block, arith::remui(lowering.thread, threads, location)?)?;
        let width = lowering.index(block, 2 * PANEL)?;
        let column = append(block, arith::muli(group, width, location)?)?;
        let column = append(block, arith::index_castui(column, word, location)?)?;
        let tensor = append(block, arith::addi(tensor, column, location)?)?;
        let bytes = lowering.index(block, BYTES)?;
        let stride = lowering.index(block, VECTOR_BYTES)?;
        let local = append(block, arith::muli(lane, stride, location)?)?;
        let local = lowering.row_major_index(block, group, bytes, local)?;
        let local = append(block, arith::index_castui(local, word, location)?)?;
        let result_type = lowering.tmem_words(4)?;
        for (panel, base) in fixed.into_iter().enumerate() {
            let floats = lowering.tmem_load_vector(block, tensor, panel * PANEL, PANEL)?;
            let words = lowering.tmem_pack_vector(block, floats, DataType::F32, PANEL)?;
            let start = append(block, arith::addi(base, local, location)?)?;
            for quartet in 0..PANEL / 4 {
                let mask = [0, 1, 2, 3].map(|i| (quartet * 4 + i) as i64);
                let mask = context.dense_i64_array_attribute(&mask)?;
                let arguments = ShuffleArguments { first: words, second: words, result_type, mask };
                let value = append(block, vector::shuffle(arguments, location)?)?;
                let address = lowering.add_offset(block, start, quartet * ROWS * VECTOR_BYTES)?;
                let ptr = lowering.shared_pointer_at(block, address)?;
                block.append_operation(llvm::store(value, ptr, Some(16), false, location)?)?;
            }
        }

        lowering.fence_async_shared(block)?;
        lowering.join_split_product_rows(block, barriers, None)?;

        let zero = lowering.index(block, 0)?;
        let leader = append(block, arith::cmpi(lane, zero, IntegerComparisonPredicate::Equal, location)?)?;
        let height = lowering.index(block, destination.shape[0])?;
        let valid = append(block, arith::cmpi(row, height, IntegerComparisonPredicate::UnsignedLessThan, location)?)?;
        let issue = append(block, arith::andi(leader, valid, location)?)?;

        lowering.when(block, issue, |body| {
            let rank = append(body, arith::index_castui(rank, context.index_type(), location)?)?;
            let row = lowering.row_major_index(body, rank, threads, row)?;
            let columns = lowering.index(body, COLUMNS)?;
            let start = lowering.row_major_index(body, row, columns, destination.offset)?;
            let span = lowering.index(body, 2 * ELEMENTS)?;
            let start = lowering.row_major_index(body, group, span, start)?;
            let offset = append(body, arith::muli(group, bytes, location)?)?;
            let offset = append(body, arith::index_castui(offset, word, location)?)?;
            for (panel, base) in fixed.into_iter().enumerate() {
                let delta = lowering.index(body, panel * ELEMENTS)?;
                let element = append(body, arith::addi(start, delta, location)?)?;
                let global =
                    lowering.element_pointer(body, destination.buffer.memref(), element, size_of::<f32>(), 1)?;
                let slot = append(body, arith::addi(base, offset, location)?)?;
                let shared = lowering.shared_pointer_at(body, slot)?;
                lowering.reduce_contiguous_f32(body, global, shared, BYTES)?;
            }

            body.append_operation(nvvm::cp_async_bulk_commit_group(&[], &[], &[], false, location)?)?;
            lowering.wait_stores(body, 0, false)
        })?;

        lowering.join_split_product_rows(block, barriers, None)
    }
}

#[cfg(test)]
mod tests {
    use std::mem::replace;

    use ryft_kernels::KernelSchedule;
    use ryft_mlir::{Block, Context, Operation, Region, Value};

    use crate::kernels::gpu::Compiler;
    use crate::kernels::gpu::lowering::dual::tests::{cluster_options, target, terminal_definition};
    use crate::kernels::gpu::lowering::tests::{evaluate, producer};
    use crate::kernels::gpu::lowering::{EntrySchedule, Plan};
    use crate::kernels::gpu::scheduling::split_products::SPLIT_PRODUCT_THREADS;
    use crate::kernels::gpu::scheduling::{LoopSchedule, ProductSchedule};
    use crate::kernels::gpu::tests::{named_operations, operations};

    use super::SumOutput;

    #[test]
    fn test_accumulation_pair() {
        let options = cluster_options(SPLIT_PRODUCT_THREADS)
            .with_loop_schedule(LoopSchedule::Products(ProductSchedule::SplitProducts));
        let schedule = KernelSchedule::new();
        let valid = terminal_definition::<0>();
        let kernel = valid.verify().unwrap();
        let plan = Plan::new(&kernel, &target(), &options, &schedule).unwrap();
        let EntrySchedule::Dual(products) = plan.entry else { panic!("expected split products") };
        assert!(products.updates.iter().all(|sum| matches!(sum.output, SumOutput::Add(_))));

        for invalid in [
            terminal_definition::<1>(),
            terminal_definition::<2>(),
            terminal_definition::<3>(),
            terminal_definition::<4>(),
        ] {
            assert!(Plan::new(&invalid.verify().unwrap(), &target(), &options, &schedule).is_err());
        }
    }

    // Recover every scalar's global destination from the emitted vector store and bulk pointers. The reference order is
    // `[block, quartet, row, inner]`. Two blocks cover a complete output.
    #[test]
    fn test_accumulation_emit() {
        let options = cluster_options(SPLIT_PRODUCT_THREADS)
            .with_loop_schedule(LoopSchedule::Products(ProductSchedule::SplitProducts));
        let valid = terminal_definition::<0>();
        let kernel = valid.verify().unwrap();
        let context = Context::new();
        let module = Compiler.module(&context, &kernel, &target(), &options, &KernelSchedule::new()).unwrap();
        let [launch] = named_operations(&module, "gpu.launch");
        let body = launch.region(0).unwrap().blocks().unwrap().next().unwrap().unwrap();
        let block = body.argument(0).unwrap().as_ref();
        let thread = body.argument(3).unwrap().as_ref();
        let cluster = body.argument(12).unwrap().as_ref();
        let all = operations(&module);
        let issues = all
            .iter()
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
            .skip(8)
            .collect::<Vec<_>>();
        assert_eq!(issues.len(), 4);
        let stores = all.iter().filter(|op| op.name().as_str() == Ok("llvm.store")).collect::<Vec<_>>();
        let stores = &stores[stores.len() - 32..];

        for sum in 0..2 {
            let mut covered = vec![false; 256 * 128];
            for rank in 0..2 {
                for group in 0..2 {
                    for panel in 0..2 {
                        let issue = issues[2 * sum + panel];
                        let target = issue.operand_value(0).unwrap();
                        let mut address = target;
                        for _ in 0..3 {
                            address = producer(address).operand_value(0).unwrap();
                        }
                        assert_eq!(
                            producer(address).name().as_str().unwrap(),
                            "memref.extract_aligned_pointer_as_index"
                        );
                        let leader = vec![(block, 2 + rank), (thread, group * 128), (address, 0), (cluster, 1)];
                        let global = evaluate(target, leader.clone());
                        let shared = evaluate(issue.operand_value(1).unwrap(), leader);
                        for quartet in 0..8 {
                            let store = stores[sum * 16 + panel * 8 + quartet];
                            let ptr = store.operand_value(1).unwrap();
                            for row in 0..128 {
                                let slot = evaluate(ptr, vec![(block, rank), (thread, group * 128 + row)]);
                                let delta = slot - shared;
                                assert!(delta < 16384 && delta.is_multiple_of(16));
                                for inner in 0..4 {
                                    let column = group * 64 + panel * 32 + quartet * 4 + inner;
                                    let expected = ((rank * 32 + column / 4) * 128 + row) * 4 + column % 4;
                                    let scalar = (global + delta) / 4 + inner - 256 * 128;
                                    assert_eq!(scalar, expected);
                                    assert!(!replace(&mut covered[scalar], true));
                                }
                            }
                        }
                    }
                }
            }
            assert!(covered.into_iter().all(|seen| seen));
        }
    }
}
