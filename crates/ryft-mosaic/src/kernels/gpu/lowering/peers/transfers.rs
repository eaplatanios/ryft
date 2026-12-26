//! Copies and reductions over contiguous output windows of a verified peer protocol.
//!
//! Each thread reads one element from every source in mesh order, combines the values in a register and writes the
//! result to every destination. Source and destination addresses stay uniform across the block. The same loop handles
//! unicast, multicast and reductions, including when a rank writes into a window it is also reading.

use ryft_core::{ArrayAddressing, DataType, ReductionKind};
use ryft_kernels::{PeerAccess, PeerReduction, PeerTransfer};
use ryft_mlir::dialects::arith::{FloatingPointComparisonPredicate, IntegerComparisonPredicate};
use ryft_mlir::dialects::builtin::VectorTypeDimension;
use ryft_mlir::dialects::{arith, gpu, llvm, math};
use ryft_mlir::{Block, DetachedBlock, Type};

use crate::kernels::gpu::Error;
use crate::kernels::gpu::lowering::module::element_type;
use crate::kernels::gpu::lowering::peers::PeerMemory;
use crate::kernels::gpu::lowering::{KernelValue, Lowering, append};

impl<'c, 't> PeerMemory<'c, 't> {
    /// Emits the transfer on the issuing rank. All threads enter and join before the next step.
    ///
    /// Disjoint windows and exact in-place updates let threads advance independently. With a partial overlap,
    /// the block visits the window in strips of one element per thread, backwards for a shift to higher addresses
    /// and forwards otherwise. Reading the whole strip before any thread writes preserves the snapshot with just
    /// one element per thread.
    ///
    /// ```text
    ///                     strip 2   strip 1   strip 0
    ///   source           [a b c d | e f g h | i j k l]
    ///   destination        [a b c d | e f g h | i j k l]
    ///                                   ◀─── order
    /// ```
    pub(super) fn transfer(
        &self,
        lowering: &mut Lowering<'c, 't>,
        block: &mut DetachedBlock<'c, 't>,
        transfer: &PeerTransfer,
        input_count: usize,
    ) -> Result<(), Error> {
        let location = lowering.location;
        let source = transfer.source();
        let destination = transfer.destination();
        let data_type = source.data_type();
        let element = element_type(lowering.mlir_context, data_type)?;
        let bytes = ArrayAddressing::element_byte_width_for_data_type(data_type);
        let alignment = Some(bytes as i64);
        let count = source.elements().len();

        // The metadata table starts with all inputs. Each access numbers only the outputs and identifies
        // the owners of the physical storage, regardless of which ranks wrote it during the kernel body.
        let mut addresses = |access: &PeerAccess| {
            (0..self.ranks)
                .filter(|rank| access.owners() & (1 << rank) != 0)
                .map(|rank| {
                    let base = self.address(lowering, block, input_count + access.slot(), rank)?;
                    let offset = lowering.integer(block, 64, access.bytes().start as u64)?;
                    append(block, arith::addi(base, offset, location)?)
                })
                .collect::<Result<Vec<_>, Error>>()
        };

        let sources = addresses(source)?;
        let destinations = addresses(destination)?;

        let overlap = source.overlaps(destination) && source.bytes() != destination.bytes();
        let reverse = destination.bytes().start > source.bytes().start;
        let first = if overlap { lowering.index(block, 0)? } else { lowering.thread };
        lowering.strided(block, first, count, lowering.threads, |lowering, body, index| {
            let (index, active) = if overlap {
                // Even the last, possibly short strip must execute the barrier uniformly. Extra threads read its
                // final element and skip their stores. Reversing the index also reverses the order of the strips.
                let index = append(body, arith::addi(index, lowering.thread, location)?)?;
                let last = lowering.index(body, count - 1)?;
                let active = append(
                    body,
                    arith::cmpi(index, last, IntegerComparisonPredicate::UnsignedLessThanOrEqual, location)?,
                )?;
                let index = append(body, arith::minui(index, last, location)?)?;
                let index = if reverse { append(body, arith::subi(last, index, location)?)? } else { index };
                (index, Some(active))
            } else {
                (index, None)
            };

            let context = lowering.mlir_context;
            let index = append(body, arith::index_castui(index, context.signless_integer_type(64), location)?)?;
            let width = lowering.integer(body, 64, bytes as u64)?;
            let offset = append(body, arith::muli(index, width, location)?)?;
            let pointer = |body: &mut DetachedBlock<'c, 't>, base| {
                let address = append(body, arith::addi(base, offset, location)?)?;
                append(body, llvm::inttoptr(address, context.llvm_pointer_type(1)?, location)?)
            };

            // Preserve the individual peer accesses across protocol steps. The enclosing signal and wait provide
            // the system-scope ordering. Volatile loads and stores alone would not publish a transfer.
            let read = |body: &mut DetachedBlock<'c, 't>, base| {
                let pointer = pointer(body, base)?;
                let value = append(body, llvm::load(pointer, element, alignment, true, location)?)?;
                if transfer.reduction().is_some() {
                    lowering.peer_reduction_input(body, data_type, value)
                } else {
                    Ok(value)
                }
            };

            let mut value = read(body, sources[0])?;
            if let Some(reduction) = transfer.reduction() {
                let accumulator = if data_type.is_floating_point() { DataType::F32 } else { data_type };
                for &source in &sources[1..] {
                    let input = read(body, source)?;
                    value = match reduction {
                        PeerReduction::Sum => lowering.add(body, accumulator, value, input)?,
                        PeerReduction::Min => {
                            lowering.combine(body, ReductionKind::Min, accumulator, None, value, input)?
                        }
                        PeerReduction::Max => {
                            lowering.combine(body, ReductionKind::Max, accumulator, None, value, input)?
                        }
                        PeerReduction::And => append(body, arith::andi(value, input, location)?)?,
                        PeerReduction::Or => append(body, arith::ori(value, input, location)?)?,
                        PeerReduction::Xor => append(body, arith::xori(value, input, location)?)?,
                    };
                }
                value = lowering.peer_reduction_result(body, data_type, value)?;
            }

            let write = |body: &mut DetachedBlock<'c, 't>| {
                for &destination in &destinations {
                    let pointer = pointer(body, destination)?;
                    body.append_operation(llvm::store(value, pointer, alignment, true, location)?)?;
                }
                Ok(())
            };

            if let Some(active) = active {
                body.append_operation(gpu::barrier(None, location)?)?;
                lowering.when(body, active, write)
            } else {
                write(body)
            }
        })?;

        block.append_operation(gpu::barrier(None, location)?)?;

        Ok(())
    }
}

impl<'c, 't> Lowering<'c, 't> {
    /// Widens a narrow floating-point input exactly. The rank-ordered sum rounds only once to the output type.
    /// Extrema can use the same representation because widening preserves the ordering, including signed zeros.
    fn peer_reduction_input(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        data_type: DataType,
        value: KernelValue<'c, 't>,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let context = self.mlir_context;
        let location = self.location;
        let value = match data_type {
            DataType::F8E4M3FN | DataType::F8E5M2 => {
                let name = if data_type == DataType::F8E4M3FN {
                    "llvm.nvvm.e4m3x2.to.f16x2.rn"
                } else {
                    "llvm.nvvm.e5m2x2.to.f16x2.rn"
                };
                let half = context.float16_type();
                let pair = context.vector_type(half, &[VectorTypeDimension::Fixed(2)], location)?;
                let code = append(block, arith::extui(value, context.signless_integer_type(16), location)?)?;
                let decoded = self.intrinsic(block, name, &[code], pair.as_ref())?;
                let low = self.integer(block, 32, 0)?;
                append(block, llvm::extract_element(decoded, low, half.as_ref(), location)?)?
            }
            DataType::F16 | DataType::BF16 => value,
            _ => return Ok(value),
        };
        append(block, arith::extf(value, context.float32_type(), location)?)
    }

    /// Rounds a completed reduction to its storage type, preserving the overflow behavior of [`PeerTransfer::read`].
    fn peer_reduction_result(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        data_type: DataType,
        value: KernelValue<'c, 't>,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let location = self.location;
        let element = element_type(self.mlir_context, data_type)?;
        let (pair, midpoint, predicate, overflow) = match data_type {
            DataType::F8E4M3FN => {
                let pair = self.e4m3_pair(block, value, value)?;
                let nan = self.integer(block, 8, 0x7f)?;
                (pair, 464.0f32, FloatingPointComparisonPredicate::UnorderedOrGreaterThan, nan)
            }
            DataType::F8E5M2 => {
                let zero = self.integer(block, 1, 0)?;
                let pair = self.integer_intrinsic(block, "llvm.nvvm.ff.to.e5m2x2.rn", &[value, value, zero], 16)?;
                let invalid =
                    append(block, arith::cmpf(value, value, FloatingPointComparisonPredicate::Unordered, location)?)?;
                let nan = self.integer(block, 8, 0x7e)?;
                let infinity = self.integer(block, 8, 0x7c)?;
                let exceptional = append(block, arith::select(invalid, nan, infinity, location)?)?;
                (pair, 61440.0f32, FloatingPointComparisonPredicate::UnorderedGreaterThanOrEqual, exceptional)
            }
            DataType::F16 | DataType::BF16 => return append(block, arith::truncf(value, element, location)?),
            _ => return Ok(value),
        };

        // Native `FP8` conversions saturate. At the midpoint above the last finite code, ties round down for `F8E4M3FN`
        // (even `0x7e`) and up for `F8E5M2` (odd `0x7b`). Preserve the sign of the accumulator for both overflow and
        // canonical NaN encodings.
        let code = append(block, arith::trunci(pair, element, location)?)?;
        let magnitude = append(block, math::absf(value, location)?)?;
        let midpoint = self.literal(block, DataType::F32, u64::from(midpoint.to_bits()))?;
        let exceeds = append(block, arith::cmpf(magnitude, midpoint, predicate, location)?)?;
        let bits = append(block, arith::bitcast(value, self.mlir_context.signless_integer_type(32), location)?)?;
        let shift = self.integer(block, 32, 24)?;
        let high = append(block, arith::shrui(bits, shift, location)?)?;
        let high = append(block, arith::trunci(high, element, location)?)?;
        let mask = self.integer(block, 8, 0x80)?;
        let sign = append(block, arith::andi(high, mask, location)?)?;
        let exceptional = append(block, arith::ori(sign, overflow, location)?)?;
        append(block, arith::select(exceeds, exceptional, code, location)?)
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use ryft_kernels::{KernelSchedule, PeerSignal, PeerStep, PeerWindow};
    use ryft_mlir::{Context, Module, Operation, OperationRef, Value};

    use crate::kernels::gpu::lowering::peers::tests::{mesh, pair};
    use crate::kernels::gpu::lowering::tests::{assert_serializes, integer_constant, producer};
    use crate::kernels::gpu::tests::{named_operations, operations};
    use crate::kernels::gpu::{Compiler, Options, PeerPlan, Target};

    use super::*;

    /// Rank zero issues the transfer after both ranks initialize their outputs. Rank one observes its completion.
    fn transfer_module<'c, 't>(context: &'c Context<'t>, data_type: DataType, step: PeerStep<'_>) -> Module<'c, 't> {
        let kernel = pair(data_type, 258);
        let mesh = mesh(2);
        let publish = PeerStep::Signal(&[PeerSignal::Multicast { semaphore: 0, count: 1 }]);
        let ready = PeerStep::Wait { semaphore: 0, count: 2 };
        let done = PeerStep::Signal(&[PeerSignal::Single { rank: 1, semaphore: 1, count: 1 }]);
        let first = [PeerStep::Run, publish, ready, step, done];
        let second = [PeerStep::Run, publish, ready, PeerStep::Wait { semaphore: 1, count: 1 }];
        let protocol = kernel.verify_protocol(&mesh, [&first, &second]).unwrap();
        let options = Options::default().with_peers(PeerPlan::new(&protocol).unwrap());
        let target = Target::new(10, 0).unwrap().with_threads_per_block(128).unwrap();
        let verified = kernel.definition().verify().unwrap();
        Compiler.module(context, &verified, &target, &options, &KernelSchedule::default()).unwrap()
    }

    /// Selects only the stores to peer windows, excluding the local kernel and the metadata accesses.
    fn stores<'o, 'c, 't, const N: usize>(module: &'o Module<'c, 't>) -> [OperationRef<'o, 'c, 't>; N] {
        let mut stores = operations(module);
        stores.retain(|op| op.name().as_str() == Ok("llvm.store") && op.has_attribute(llvm::VOLATILE_ATTRIBUTE));
        stores.try_into().unwrap()
    }

    #[test]
    fn test_peer_memory_transfer() {
        // The windows intersect in index space but live on different devices. Threads may advance independently.
        let context = Context::new();
        let step = PeerStep::Load {
            rank: 1,
            source: PeerWindow::new(1, 0),
            destination: PeerWindow::new(1, 1),
            elements: 257,
        };
        let module = transfer_module(&context, DataType::BF16, step);
        let [store] = stores(&module);
        let load = producer(store.operand_value(0).unwrap());
        assert_eq!(load.name().as_str(), Ok("llvm.load"));
        assert_eq!(load.parent_block().unwrap(), store.parent_block().unwrap());
        assert_eq!(store.parent_operation().unwrap().unwrap().name().as_str(), Ok("scf.for"));
        assert_serializes(&module);
    }

    #[test]
    fn test_peer_memory_transfer_overlapping_multicast() {
        // A one-element shift spans three strips. The last has just one active thread, but the whole block joins
        // after reading. Both destinations must receive the value from the same snapshot.
        let context = Context::new();
        for (start, end, reverse) in [(0, 1, true), (1, 0, false)] {
            let step = PeerStep::MulticastStore {
                source: PeerWindow::new(1, start),
                destination: PeerWindow::new(1, end),
                elements: 257,
            };
            let module = transfer_module(&context, DataType::F32, step);
            let [local, remote] = stores(&module);
            let value = local.operand_value(0).unwrap();
            assert_eq!(value, remote.operand_value(0).unwrap());
            let branch = local.parent_operation().unwrap().unwrap();
            assert_eq!(branch.name().as_str(), Ok("scf.if"));
            assert_eq!(remote.parent_operation().unwrap(), Some(branch));
            let load = producer(value);
            let body = load.parent_block().unwrap().unwrap();
            let statements = body.operations().unwrap().map(Result::unwrap).collect::<Vec<_>>();
            assert_eq!(statements.iter().any(|op| op.name().as_str() == Ok("arith.subi")), reverse);
            let [.., read, barrier, write, _] = statements[..] else { panic!("missing transfer") };
            assert_eq!(read, load);
            assert_eq!(barrier.name().as_str(), Ok("gpu.barrier"));
            assert_eq!(write, branch);
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_peer_memory_transfer_load_reduce() {
        let context = Context::new();
        let window = PeerWindow::new(1, 1);
        for (data_type, reduction, operation) in [
            (DataType::U32, PeerReduction::Sum, "arith.addi"),
            (DataType::I64, PeerReduction::Min, "arith.minsi"),
            (DataType::U64, PeerReduction::Min, "arith.minui"),
            (DataType::I32, PeerReduction::Max, "arith.maxsi"),
            (DataType::U32, PeerReduction::Max, "arith.maxui"),
            (DataType::I32, PeerReduction::And, "arith.andi"),
            (DataType::U64, PeerReduction::Or, "arith.ori"),
            (DataType::U32, PeerReduction::Xor, "arith.xori"),
            (DataType::F32, PeerReduction::Sum, "arith.addf"),
        ] {
            let step = PeerStep::LoadReduce { source: window, destination: window, elements: 257, reduction };
            let module = transfer_module(&context, data_type, step);
            let [store] = stores(&module);
            let result = producer(store.operand_value(0).unwrap());
            assert_eq!(result.name().as_str(), Ok(operation));
            for operand in result.operand_values().map(Result::unwrap) {
                assert_eq!(producer(operand).name().as_str(), Ok("llvm.load"));
            }
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_peer_memory_transfer_narrow_sum() {
        let context = Context::new();
        let window = PeerWindow::new(1, 0);
        let step =
            PeerStep::LoadReduce { source: window, destination: window, elements: 258, reduction: PeerReduction::Sum };
        for data_type in [DataType::F16, DataType::BF16, DataType::F8E4M3FN, DataType::F8E5M2] {
            let module = transfer_module(&context, data_type, step);
            let [sum] = named_operations(&module, "arith.addf");
            assert_eq!(sum.result(0).unwrap().r#type().unwrap(), context.float32_type().as_ref());
            for input in sum.operand_values().map(Result::unwrap) {
                assert_eq!(producer(input).name().as_str(), Ok("arith.extf"));
            }

            let [store] = stores(&module);
            let result = producer(store.operand_value(0).unwrap());
            if data_type.bit_width() == 16 {
                assert_eq!(result.name().as_str(), Ok("arith.truncf"));
                assert_eq!(producer(result.operand_value(0).unwrap()), sum);
            } else {
                // Overflow at a tie differs because the last finite E4M3 code is even and the last E5M2 code is odd.
                assert_eq!(result.name().as_str(), Ok("arith.select"));
                let check = producer(result.operand_value(0).unwrap());
                let (midpoint, predicate) = if data_type == DataType::F8E4M3FN {
                    (464.0f32, FloatingPointComparisonPredicate::UnorderedOrGreaterThan)
                } else {
                    (61440.0f32, FloatingPointComparisonPredicate::UnorderedGreaterThanOrEqual)
                };
                let threshold = producer(check.operand_value(1).unwrap());
                assert_eq!(integer_constant(threshold.operand_value(0).unwrap()), i64::from(midpoint.to_bits()));
                assert_eq!(check.integer_attribute("predicate").unwrap().signless_value(), predicate as i64);
            }

            assert_serializes(&module);
        }
    }
}
