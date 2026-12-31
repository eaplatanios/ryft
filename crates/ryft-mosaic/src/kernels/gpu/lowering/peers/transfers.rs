//! Copies and reductions between contiguous windows of a verified peer protocol.
//!
//! Each thread reads from the sources in mesh order, combines the values in registers and writes the result to
//! every destination. With symmetric memory, a single `multimem` instruction can replace all the reads of an integer
//! reduction or all the writes of a multicast. Except in such a reduction, transfers between disjoint, aligned windows
//! move 16 bytes per thread at a time, regardless of the element type. Floating-point reductions keep their original
//! order.

use ryft_core::{ArrayAddressing, DataType, ReductionKind};
use ryft_kernels::{PeerAccess, PeerBuffer, PeerReduction, PeerTransfer};
use ryft_mlir::dialects::arith::{FloatingPointComparisonPredicate, IntegerComparisonPredicate};
use ryft_mlir::dialects::builtin::VectorTypeDimension;
use ryft_mlir::dialects::{arith, gpu, llvm, math, memref, nvvm};
use ryft_mlir::{Attribute, Block, DetachedBlock, IntegerAttributeRef, Type};

use crate::kernels::gpu::Error;
use crate::kernels::gpu::lowering::module::element_type;
use crate::kernels::gpu::lowering::peers::{ACQUIRE_RELEASE, HEADER_WORDS, PeerMemory, PeerPlan, Step};
use crate::kernels::gpu::lowering::{KernelValue, Lowering, append};

impl PeerPlan {
    /// Returns the ordinary output slots that transfers access through multicast addresses, in result order.
    /// With `shared`, several blocks share the leading transfers through ordinary addresses, so these do not count.
    pub(super) fn multimem_outputs(&self, shared: bool) -> Vec<usize> {
        let mut outputs = Vec::new();
        for program in self.programs.iter() {
            for step in program.phases.iter().flatten().skip(if shared { program.leading } else { 0 }) {
                if let Step::Transfer(transfer) = step
                    && let Some(access) = multimem_access(transfer, self.ranks())
                    && let PeerBuffer::Output(slot) = access.buffer()
                {
                    outputs.push(slot);
                }
            }
        }

        outputs.sort_unstable();
        outputs.dedup();
        outputs
    }
}

/// Returns the side of a transfer that one `multimem` instruction can access on all ranks, if any. A partial overlap
/// needs the strip order of [`PeerMemory::transfer`] and ordinary accesses. In-place updates of exactly the same
/// elements need no such order.
pub(super) fn multimem_access(transfer: &PeerTransfer, ranks: usize) -> Option<&PeerAccess> {
    let source = transfer.source();
    let destination = transfer.destination();
    if ranks < 2 || source.overlaps(destination) && source.bytes() != destination.bytes() {
        return None;
    }

    let integer = matches!(source.data_type(), DataType::I32 | DataType::U32 | DataType::I64 | DataType::U64);
    let access = match transfer.reduction() {
        // XLA maps only outputs symmetrically.
        Some(_) if integer && matches!(source.buffer(), PeerBuffer::Output(_)) => source,
        None if integer
            || matches!(source.data_type(), DataType::F32 | DataType::F64)
            || moves_words(transfer, false) =>
        {
            destination
        }
        _ => return None,
    };

    (access.owners().count_ones() as usize == ranks).then_some(access)
}

/// Checks whether each access of a transfer can move four 32-bit words. Such an access can hold elements of any type,
/// and the threads combine each element of a reduction separately, so only the alignment of the disjoint windows
/// matters. XLA aligns every buffer to at least 16 bytes, and symmetric mappings preserve the displacement of a buffer
/// within its allocation. With `native`, a single `multimem.ld_reduce` performs the reduction. It has no vector form
/// for integers ([PTX ISA 9.5] §9.7.10.15).
///
/// [PTX ISA 9.5]: https://docs.nvidia.com/cuda/parallel-thread-execution/#data-movement-and-conversion-instructions-multimem
fn moves_words(transfer: &PeerTransfer, native: bool) -> bool {
    let source = transfer.source();
    let destination = transfer.destination();
    !native
        && !source.overlaps(destination)
        && source.bytes().start.is_multiple_of(16)
        && destination.bytes().start.is_multiple_of(16)
        && source.bytes().len().is_multiple_of(16)
}

/// Divides a transfer without overlap into groups that `threads` threads move in one iteration. `native` has the same
/// meaning as for [`moves_words`] and is `false` for a transfer that several blocks share. Returns the number of
/// accesses that each thread performs at once and the number of groups.
///
/// Each group of reads costs one round trip to a peer, so a short transfer uses the largest group that fits. A thread
/// holds up to eight accesses of a copy, but only eight elements of a reduction or one access with more elements,
/// because it needs registers for each element. The last group can be shorter if its threads perform one access each.
///
/// Blocks that share a multicast issue one ordinary store per destination for each read. Halving the reads doubles
/// the groups and leaves fewer values live. Stop at sixteen stores per thread or when another split would need more
/// than the available `blocks`. On eight B200s this spread a 256² gather over 64 blocks and cut register use from
/// 68 to 44 per thread. A 1024² gather already used every processor and took longer with smaller groups.
pub(super) fn groups(transfer: &PeerTransfer, native: bool, threads: usize, blocks: usize) -> (usize, usize) {
    let source = transfer.source();
    let width = ArrayAddressing::element_byte_width_for_data_type(source.data_type());
    let bytes = if moves_words(transfer, native) { 16 } else { width };
    let count = source.bytes().len() / bytes;
    let limit = if transfer.reduction().is_some() { (8 * width / bytes).max(1) } else { 8 };
    let mut rounds = if count.is_multiple_of(threads) {
        1 << (count / threads).trailing_zeros().min(limit.trailing_zeros())
    } else {
        1
    };

    // With more than one round, the group size divides the transfer exactly.
    let mut groups = count.div_ceil(rounds * threads);
    let destinations = transfer.destination().owners().count_ones() as usize;
    while rounds > 1 && rounds * destinations > 16 && groups <= blocks / 2 {
        rounds /= 2;
        groups *= 2;
    }

    (rounds, groups)
}

impl<'c, 't> PeerMemory<'c, 't> {
    /// The XLA adapter registers an entire symmetric allocation. Its peer and multicast addresses therefore
    /// point to the start of the allocation, even for a buffer that starts partway through it. Compute the offset
    /// from the original local memref before the body redirects any peer parameters.
    pub(super) fn map_buffers(
        &mut self,
        lowering: &Lowering<'c, 't>,
        block: &mut DetachedBlock<'c, 't>,
        rank: KernelValue<'c, 't>,
        globals: &[KernelValue<'c, 't>],
        outputs: &[usize],
    ) -> Result<(), Error> {
        if outputs.is_empty() {
            return Ok(());
        }

        let location = lowering.location;
        let owner = append(block, arith::index_castui(rank, lowering.mlir_context.index_type(), location)?)?;
        // The ordinary arguments omit the counter input. Its local memref follows all the ordinary outputs.
        let counters = (self.counters, *globals.last().unwrap());
        let buffers = outputs.iter().map(|&output| {
            let buffer = self.counters + output;
            (buffer + 1, globals[buffer])
        });
        for (slot, argument) in buffers.chain([counters]) {
            let allocation = self.address_on(lowering, block, slot, owner)?;
            let pointer = append(block, memref::extract_aligned_pointer_as_index(argument, location)?)?;
            let word = lowering.mlir_context.signless_integer_type(64);
            let address = append(block, arith::index_castui(pointer, word, location)?)?;
            let offset = append(block, arith::subi(address, allocation, location)?)?;
            self.offsets.push((slot, offset));
        }

        Ok(())
    }

    /// Translates a peer or multicast allocation address to the base of the corresponding buffer.
    pub(super) fn parameter_address(
        &self,
        lowering: &Lowering<'c, 't>,
        block: &mut DetachedBlock<'c, 't>,
        slot: usize,
        base: KernelValue<'c, 't>,
    ) -> Result<KernelValue<'c, 't>, Error> {
        if let Some(&(_, offset)) = self.offsets.iter().find(|&&(index, _)| index == slot) {
            append(block, arith::addi(base, offset, lowering.location)?)
        } else {
            Ok(base)
        }
    }

    /// Returns the row of a buffer in the address table, which starts with the inputs and the counters.
    pub(super) fn slot(&self, access: &PeerAccess) -> usize {
        match access.buffer() {
            PeerBuffer::Input(_) => self.parameters[access.parameter()],
            PeerBuffer::Output(index) => self.counters + 1 + index,
        }
    }

    /// Checks whether a transfer reads or writes all ranks through the multicast address of a symmetric buffer.
    pub(super) fn multicasts(&self, transfer: &PeerTransfer) -> bool {
        multimem_access(transfer, self.ranks)
            .is_some_and(|access| self.offsets.iter().any(|&(slot, _)| slot == self.slot(access)))
    }

    /// Checks whether two transfers access the same bytes through a multicast address in one and an ordinary address in
    /// the other. A block barrier alone does not order such accesses.
    pub(super) fn aliases(&self, first: &PeerTransfer, second: &PeerTransfer) -> bool {
        let [first, second] = [first, second].map(|transfer| {
            let multicast = self.multicasts(transfer);
            let reduction = transfer.reduction().is_some();
            [(transfer.source(), multicast && reduction), (transfer.destination(), multicast && !reduction)]
        });

        first.iter().any(|(access, multicast)| {
            second.iter().any(|(other, other_multicast)| multicast != other_multicast && access.overlaps(other))
        })
    }

    /// Emits the transfer on the issuing rank. All threads enter, and the caller joins them before the next step.
    /// If `share` has the index of the calling block and the number of blocks, the block moves only its own groups and
    /// uses ordinary addresses. With many blocks on four or eight B200, one store per device takes less time than a
    /// multicast, and it needs no alias fence.
    ///
    /// For disjoint windows each thread reads a group of independent elements before writing any of them.
    /// Exact in-place updates also let threads advance independently, one element at a time. With a partial overlap,
    /// the block visits the window in strips of one element per thread, backwards for a shift to higher addresses
    /// and forwards otherwise. Reading the whole strip before any thread writes preserves the snapshot with just
    /// one element per thread.
    ///
    /// ```text
    ///                     Strip 2   Strip 1   Strip 0
    ///   Source           [a b c d | e f g h | i j k l]
    ///   Destination        [a b c d | e f g h | i j k l]
    ///                                   ◀─── order
    /// ```
    ///
    /// [`Self::steps`] orders the transfer with other accesses to the same memory. Only an update in place needs
    /// a fence here, because its reads and writes use different addresses.
    pub(super) fn transfer(
        &self,
        lowering: &mut Lowering<'c, 't>,
        block: &mut DetachedBlock<'c, 't>,
        transfer: &PeerTransfer,
        share: Option<(KernelValue<'c, 't>, usize)>,
        shard: Option<KernelValue<'c, 't>>,
    ) -> Result<(), Error> {
        let location = lowering.location;
        let source = transfer.source();
        let destination = transfer.destination();
        let data_type = source.data_type();
        let multimem = share.is_none() && self.multicasts(transfer);
        let reduce = multimem && transfer.reduction().is_some();
        let broadcast = multimem && transfer.reduction().is_none();
        let wide = moves_words(transfer, reduce);
        let width = ArrayAddressing::element_byte_width_for_data_type(data_type);
        let bytes = if wide { 16 } else { width };
        let columns = bytes / width;
        let element = element_type(lowering.mlir_context, data_type)?;
        let access = match transfer.reduction() {
            _ if !wide => element,
            Some(_) => {
                let dimensions = [VectorTypeDimension::Fixed(columns)];
                lowering.mlir_context.vector_type(element, &dimensions, location)?.as_ref()
            }
            None => {
                // A copy does not need the elements, and a native multicast stores 32-bit words.
                lowering.tmem_words(4)?
            }
        };

        let alignment = Some(bytes as i64);
        let count = source.bytes().len() / bytes;

        // Each access identifies the owners of the physical storage, regardless of which ranks wrote it during the
        // kernel body.
        let mut addresses = |access: &PeerAccess, multicast: bool| {
            let slot = self.slot(access);
            // Only the window shared by all ranks moves with the executing rank. The local argument already belongs
            // to this device and the verified shard starts at byte zero in that argument.
            let offset = match shard {
                Some(rank) if access.owners().count_ones() > 1 => {
                    Self::rank_offset(lowering, block, rank, access.bytes().len())?
                }
                _ => lowering.integer(block, 64, access.bytes().start as u64)?,
            };

            if multicast {
                // One address per buffer follows all the rows of unicast addresses.
                let index = lowering.index(block, HEADER_WORDS + self.buffers * self.ranks + slot)?;
                let allocation = self.word(lowering, block, index)?;
                let base = self.parameter_address(lowering, block, slot, allocation)?;
                return Ok(vec![append(block, arith::addi(base, offset, location)?)?]);
            }

            (0..self.ranks)
                .filter(|rank| access.owners() & (1 << rank) != 0)
                .map(|rank| {
                    let base = self.address(lowering, block, slot, rank)?;
                    append(block, arith::addi(base, offset, location)?)
                })
                .collect::<Result<Vec<_>, Error>>()
        };

        let sources = addresses(source, reduce)?;
        let destinations = addresses(destination, broadcast)?;

        let emit = |lowering: &mut Lowering<'c, 't>,
                    body: &mut DetachedBlock<'c, 't>,
                    indices: &[KernelValue<'c, 't>],
                    active: Option<KernelValue<'c, 't>>| {
            let context = lowering.mlir_context;
            let pointer = |body: &mut DetachedBlock<'c, 't>, base, offset| {
                let address = append(body, arith::addi(base, offset, location)?)?;
                append(body, llvm::inttoptr(address, context.llvm_pointer_type(1)?, location)?)
            };

            let mut values = Vec::with_capacity(indices.len());
            let width = lowering.integer(body, 64, bytes as u64)?;
            for &index in indices {
                let index = append(body, arith::index_castui(index, context.signless_integer_type(64), location)?)?;
                let offset = append(body, arith::muli(index, width, location)?)?;

                // Preserve the individual peer accesses across protocol steps. The enclosing signal and wait provide
                // the system-scope ordering. Volatile loads and stores alone would not publish a transfer.
                let read = |body: &mut DetachedBlock<'c, 't>, base| {
                    let pointer = pointer(body, base, offset)?;
                    append(body, llvm::load(pointer, access, alignment, true, location)?)
                };

                let value = match transfer.reduction() {
                    None => read(body, sources[0])?,
                    Some(reduction) if reduce => {
                        let pointer = pointer(body, sources[0], offset)?;
                        lowering.multimem_load(body, pointer, data_type, reduction)?
                    }
                    Some(reduction) => {
                        // Every element has its own accumulator, which combines the sources in mesh order.
                        let inputs = |body: &mut DetachedBlock<'c, 't>, base| {
                            let value = read(body, base)?;
                            (0..columns)
                                .map(|column| {
                                    let input = if wide {
                                        let position = lowering.integer(body, 32, column as u64)?;
                                        append(body, llvm::extract_element(value, position, element, location)?)?
                                    } else {
                                        value
                                    };

                                    lowering.peer_reduction_input(body, data_type, input)
                                })
                                .collect::<Result<Vec<_>, Error>>()
                        };

                        let accumulator = if data_type.is_floating_point() { DataType::F32 } else { data_type };
                        let mut results = inputs(body, sources[0])?;
                        for &source in &sources[1..] {
                            for (result, input) in results.iter_mut().zip(inputs(body, source)?) {
                                *result = match reduction {
                                    PeerReduction::Sum => lowering.add(body, accumulator, *result, input)?,
                                    PeerReduction::Min => {
                                        lowering.combine(body, ReductionKind::Min, accumulator, None, *result, input)?
                                    }
                                    PeerReduction::Max => {
                                        lowering.combine(body, ReductionKind::Max, accumulator, None, *result, input)?
                                    }
                                    PeerReduction::And => append(body, arith::andi(*result, input, location)?)?,
                                    PeerReduction::Or => append(body, arith::ori(*result, input, location)?)?,
                                    PeerReduction::Xor => append(body, arith::xori(*result, input, location)?)?,
                                };
                            }
                        }

                        for result in &mut results {
                            *result = lowering.peer_reduction_result(body, data_type, *result)?;
                        }

                        if wide { lowering.register_vector(body, &results, data_type)? } else { results[0] }
                    }
                };

                values.push((offset, value));
            }

            // In place, the read and write within one iteration also use different aliases.
            if multimem && source.overlaps(destination) {
                lowering.fence_alias(body)?;
            }

            let write = |body: &mut DetachedBlock<'c, 't>| {
                for (offset, value) in values {
                    if broadcast {
                        let pointer = pointer(body, destinations[0], offset)?;
                        if wide {
                            lowering.multimem_store_vector(body, pointer, value)?;
                        } else {
                            lowering.multimem_store(body, pointer, value, data_type)?;
                        }
                    } else {
                        for &destination in &destinations {
                            let pointer = pointer(body, destination, offset)?;
                            body.append_operation(llvm::store(value, pointer, alignment, true, location)?)?;
                        }
                    }
                }

                Ok(())
            };

            if let Some(active) = active {
                body.append_operation(gpu::barrier(None, location)?)?;
                lowering.when(body, active, write)
            } else {
                write(body)
            }
        };

        if !source.overlaps(destination) {
            let threads = lowering.synchronization[0].participants().get() as usize;
            let blocks = share.map_or(1, |(_, blocks)| blocks);
            let (rounds, _) = groups(transfer, reduce, threads, blocks);
            lowering.strided_rounds(block, count, threads, 1, rounds, share, |lowering, body, indices| {
                emit(lowering, body, indices, None)
            })?;
        } else {
            let partial = source.bytes() != destination.bytes();
            let reverse = destination.bytes().start > source.bytes().start;
            let first = if partial { lowering.index(block, 0)? } else { lowering.thread };
            lowering.strided(block, first, count, lowering.threads, |lowering, body, index| {
                if !partial {
                    return emit(lowering, body, &[index], None);
                }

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
                emit(lowering, body, &[index], Some(active))
            })?;
        }

        Ok(())
    }
}

impl<'c, 't> Lowering<'c, 't> {
    /// Orders accesses through different virtual addresses of the same memory.
    pub(super) fn fence_alias(&self, block: &mut DetachedBlock<'c, 't>) -> Result<(), Error> {
        let kind = self.mlir_context.nvvm_proxy_kind_attribute(nvvm::ProxyKind::Alias)?;
        block.append_operation(nvvm::fence_proxy(&[], &[], &[("kind", kind.as_ref())], false, self.location)?)?;
        Ok(())
    }

    /// Emits a fence at the scope of the entire system, which is the default of the LLVM dialect.
    ///
    /// The `ordering` is [`RELEASE`](super::RELEASE) before the relaxed stores of a signal and
    /// [`ACQUIRE`](super::ACQUIRE) after the relaxed loads of a wait, which are a
    /// [release pattern and an acquire pattern][patterns]. A fence that does both would also make a wait last until the
    /// earlier stores of the thread have completed, which can take two microseconds. Toolchains before PTX 8.6 only
    /// have this fence.
    ///
    /// [patterns]: https://docs.nvidia.com/cuda/parallel-thread-execution/#release-acquire-patterns
    pub(super) fn fence_system(&self, block: &mut DetachedBlock<'c, 't>, ordering: i64) -> Result<(), Error> {
        let ordering = self.atomic_attribute(if self.one_sided_fences { ordering } else { ACQUIRE_RELEASE });
        block.append_operation(llvm::fence(ordering.as_ref(), None, self.location)?)?;
        Ok(())
    }

    /// Returns the 64-bit integer attribute that the LLVM dialect uses for atomic orderings, operations and alignments.
    pub(super) fn atomic_attribute(&self, value: i64) -> IntegerAttributeRef<'c, 't> {
        self.mlir_context.integer_attribute(self.mlir_context.signless_integer_type(64), value)
    }

    /// Reduces one integer per rank. Modular addition and the bitwise operations are independent of signedness.
    /// Only the extrema compare signed values differently.
    fn multimem_load(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        pointer: KernelValue<'c, 't>,
        data_type: DataType,
        reduction: PeerReduction,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let integer = if matches!(data_type, DataType::I32 | DataType::I64) { 's' } else { 'u' };
        let (operation, kind) = match reduction {
            PeerReduction::Sum => ("add", 'u'),
            PeerReduction::Min => ("min", integer),
            PeerReduction::Max => ("max", integer),
            PeerReduction::And => ("and", 'b'),
            PeerReduction::Or => ("or", 'b'),
            PeerReduction::Xor => ("xor", 'b'),
        };

        let width = data_type.bit_width();
        let assembly = format!("multimem.ld_reduce.relaxed.sys.global.{operation}.{kind}{width} $0, [$1];");
        let constraints = if width == 32 { "=r,l,~{memory}" } else { "=l,l,~{memory}" };
        let element = element_type(self.mlir_context, data_type)?;
        self.inline_assembly(block, &assembly, constraints, &[pointer], element)
    }

    /// Stores one word on every rank, preserving the bit pattern of floating-point values. The inline assembly
    /// ties its unused output to the input register, so the store needs no extra register or move.
    fn multimem_store(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        pointer: KernelValue<'c, 't>,
        value: KernelValue<'c, 't>,
        data_type: DataType,
    ) -> Result<(), Error> {
        let width = data_type.bit_width();
        let word = self.mlir_context.signless_integer_type(width);
        let bits = if data_type.is_floating_point() {
            append(block, arith::bitcast(value, word, self.location)?)?
        } else {
            value
        };

        let assembly = format!("multimem.st.relaxed.sys.global.u{width} [$1], $0;");
        let constraints = if width == 32 { "=r,l,0,~{memory}" } else { "=l,l,0,~{memory}" };
        self.inline_assembly(block, &assembly, constraints, &[pointer, bits], word.as_ref())?;
        Ok(())
    }

    /// Broadcasts four adjacent 32-bit words. PTX has no integer form of this vector store. The `F32` form preserves
    /// all bits, so the words can hold elements of any type. The first input word also serves as the unused output of
    /// the inline assembly, just as in [`Self::multimem_store`].
    fn multimem_store_vector(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        pointer: KernelValue<'c, 't>,
        value: KernelValue<'c, 't>,
    ) -> Result<(), Error> {
        let word = self.mlir_context.signless_integer_type(32);
        let mut inputs = [pointer; 5];
        for (index, input) in inputs[1..].iter_mut().enumerate() {
            let position = self.integer(block, 32, index as u64)?;
            *input = append(block, llvm::extract_element(value, position, word.as_ref(), self.location)?)?;
        }

        let assembly = "multimem.st.relaxed.sys.global.v4.f32 [$1], {$0, $3, $4, $5};";
        self.inline_assembly(block, assembly, "=r,l,0,r,r,r,~{memory}", &inputs, word.as_ref())?;
        Ok(())
    }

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

    use ryft_core::{Add, ArrayType, ReferenceRead, ReferenceWrite};
    use ryft_kernels::{
        Grid, KernelCallOperation, KernelDefinition, KernelParameter, KernelParameterAccess, KernelSchedule,
        PeerBinding, PeerKernel, PeerSignal, PeerStep, PeerWindow,
    };
    use ryft_mlir::{Context, Module, Operation, OperationRef, Value};

    use crate::kernels::gpu::lowering::peers::tests::{mesh, pair};
    use crate::kernels::gpu::lowering::tests::{assert_serializes, evaluate, integer_constant, producer};
    use crate::kernels::gpu::tests::{named_operations, operations};
    use crate::kernels::gpu::{Compiler, GpuOperation, Launch, Options, Target};

    use super::*;

    /// Lowers the transfers for a kernel that copies its input of 8192 elements to the other device.
    fn transfer_module<'c, 't>(
        context: &'c Context<'t>,
        data_type: DataType,
        steps: &[PeerStep<'_>],
        multimem: bool,
    ) -> Module<'c, 't> {
        kernel_module(context, &pair(data_type, 8192), steps, multimem)
    }

    /// Rank zero issues the transfers after both ranks initialize their outputs. Rank one observes their completion.
    fn kernel_module<'c, 't>(
        context: &'c Context<'t>,
        kernel: &PeerKernel<GpuOperation>,
        steps: &[PeerStep<'_>],
        multimem: bool,
    ) -> Module<'c, 't> {
        let mesh = mesh(2);
        let publish = PeerStep::Signal(&[PeerSignal::Multicast { semaphore: 0, count: 1 }]);
        let ready = PeerStep::Wait { semaphore: 0, count: 2 };
        let done = PeerStep::Signal(&[PeerSignal::Single { rank: 1, semaphore: 1, count: 1 }]);
        let mut first = vec![PeerStep::Run, publish, ready];
        first.extend_from_slice(steps);
        first.push(done);
        let second = [PeerStep::Run, publish, ready, PeerStep::Wait { semaphore: 1, count: 1 }];
        let protocol = kernel.verify_protocol(&mesh, [&first, &second]).unwrap();
        let target = Target::new(10, 0).unwrap();
        let plan = PeerPlan::new(&protocol).unwrap();
        let plan = if multimem { plan.with_multimem(&target).unwrap() } else { plan };
        let options = Options::default().with_launch(Launch::new(128).unwrap()).with_peers(plan);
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
        let module = transfer_module(&context, DataType::BF16, &[step], false);
        let [store] = stores(&module);
        let load = producer(store.operand_value(0).unwrap());
        assert_eq!(load.name().as_str(), Ok("llvm.load"));
        assert_eq!(load.parent_block().unwrap(), store.parent_block().unwrap());
        assert_eq!(store.parent_operation().unwrap().unwrap().name().as_str(), Ok("scf.for"));
        assert_serializes(&module);
    }

    #[test]
    fn test_peer_memory_transfer_input_source() {
        // The second kernel also reads the first input of its peer, which has its own row in the address table.
        let array = ArrayType::new_static(DataType::U32, [2048]);
        let input = KernelParameter::whole_array(array, KernelParameterAccess::ReadOnly).unwrap();
        let output = input.clone().with_access(KernelParameterAccess::WriteOnly);
        let parameters = vec![input.clone(), input.clone(), input, output];
        let operation = KernelCallOperation::new(Grid::empty(), parameters).unwrap();
        let definition = KernelDefinition::trace(operation, |(references, _)| {
            references[3].write(&references[0].read()?.add(&references[1].read()?)?.add(&references[2].read()?)?)
        });

        let peers = vec![PeerBinding::Input { parameter: 1, source: 0 }];
        let peer_input = PeerKernel::new(definition.unwrap(), peers).unwrap();
        let pair = pair(DataType::U32, 8192);

        // The address table starts with the inputs. The counters and the outputs follow.
        let context = Context::new();
        for (kernel, parameter, output, row) in
            [(&pair, 0, 1, 0), (&pair, 1, 1, 2), (&peer_input, 0, 3, 0), (&peer_input, 2, 3, 2)]
        {
            let (source, destination) = (PeerWindow::new(parameter, 0), PeerWindow::new(output, 1024));
            let step = PeerStep::Load { rank: 1, source, destination, elements: 4 };
            let module = kernel_module(&context, kernel, &[step], false);
            let [store] = stores(&module);
            let mut address = producer(producer(store.operand_value(0).unwrap()).operand_value(0).unwrap());
            while address.name().as_str() != Ok("memref.load") {
                address = producer(address.operand_value(0).unwrap());
            }
            let index = integer_constant(address.operand_value(1).unwrap());
            assert_eq!(index, (HEADER_WORDS + 2 * row + 1) as i64);
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_peer_memory_transfer_groups() {
        let context = Context::new();
        let source = PeerWindow::new(1, 0);
        let destination = PeerWindow::new(1, 4096);
        let load = |elements| PeerStep::Load { rank: 1, source, destination, elements };
        let broadcast = PeerStep::MulticastStore { source, destination, elements: 1024 };
        let reduction = PeerReduction::Sum;
        let sum = |destination, elements| PeerStep::LoadReduce { source, destination, elements, reduction };

        // Each thread of a block of 128 threads performs up to eight reads before its first store. Aligned windows move
        // four elements per access. A thread then holds only two results of a reduction, which have eight elements. The
        // native reduction and misaligned windows move one element per access. An ordinary reduction reads twice as
        // many values, and an ordinary broadcast writes twice as many. In place, a reduction still takes one element at
        // a time.
        for (step, multimem, accesses, reads, writes) in [
            (load(4096), false, 1024, 8, 8),
            (load(1024), false, 256, 2, 2),
            (load(1536), false, 384, 1, 1),
            (load(516), false, 129, 1, 1),
            (broadcast, false, 256, 2, 4),
            (broadcast, true, 256, 2, 2),
            (sum(destination, 1024), false, 256, 4, 2),
            (sum(destination, 516), false, 129, 2, 1),
            (sum(PeerWindow::new(1, 4097), 1024), false, 1024, 16, 8),
            (sum(destination, 1024), true, 1024, 8, 8),
            (sum(source, 1024), true, 1024, 1, 1),
        ] {
            let module = transfer_module(&context, DataType::U32, &[step], multimem);
            let mut transfers = operations(&module);
            transfers.retain(|operation| match operation.name().as_str().unwrap() {
                "llvm.load" | "llvm.store" => operation.has_attribute(llvm::VOLATILE_ATTRIBUTE),
                name => name == "llvm.inline_asm",
            });

            let sequence = transfers
                .iter()
                .map(|operation| match operation.name().as_str().unwrap() {
                    "llvm.load" => "load",
                    "llvm.inline_asm" if step != broadcast => "load",
                    _ => "store",
                })
                .collect::<Vec<_>>();
            assert_eq!(sequence, [vec!["load"; reads], vec!["store"; writes]].concat());

            // The loop covers every element of the window.
            let group = transfers[0].parent_operation().unwrap().unwrap();
            assert_eq!(integer_constant(group.operand_value(1).unwrap()), accesses);

            if step == load(4096) {
                // Thread 127 reads the last element of the first half and writes the last of the second.
                let [.., last] = stores::<8>(&module);
                let index = last.parent_block().unwrap().unwrap().argument(0).unwrap().as_ref();
                let read = producer(last.operand_value(0).unwrap());
                assert_eq!(integer_constant(group.operand_value(2).unwrap()), 1024);
                assert_eq!(evaluate(read.operand_value(0).unwrap(), vec![(index, 127)]), 16 * 1023);
                assert_eq!(evaluate(last.operand_value(1).unwrap(), vec![(index, 127)]), 16 * 2047);
            }
            assert_serializes(&module);
        }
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
            let module = transfer_module(&context, DataType::F32, &[step], false);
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
            let module = transfer_module(&context, data_type, &[step], false);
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
    fn test_peer_memory_transfer_load_reduce_vectors() {
        let context = Context::new();
        for (data_type, columns, operation) in [
            (DataType::U32, 4, "arith.addi"),
            (DataType::I64, 2, "arith.addi"),
            (DataType::F32, 4, "arith.addf"),
            (DataType::BF16, 8, "arith.addf"),
            (DataType::F8E4M3FN, 16, "arith.addf"),
        ] {
            let reduce = |source, destination, elements| PeerStep::LoadReduce {
                source: PeerWindow::new(1, source),
                destination: PeerWindow::new(1, destination),
                elements,
                reduction: PeerReduction::Sum,
            };

            let module = transfer_module(&context, data_type, &[reduce(0, columns, columns)], false);
            let [store] = stores(&module);
            assert_eq!(store.integer_attribute("alignment").unwrap().signless_value(), 16);

            // Each element of the stored vector is the sum of the elements at the same position on both ranks. The
            // chain of insertions starts with the last element.
            let mut vector = store.operand_value(0).unwrap();
            let mut sources = Vec::new();
            for column in (0..columns).rev() {
                let insert = producer(vector);
                assert_eq!(insert.name().as_str(), Ok("llvm.insertelement"));
                assert_eq!(integer_constant(insert.operand_value(2).unwrap()), column as i64);
                let mut sum = producer(insert.operand_value(1).unwrap());
                while sum.name().as_str() != Ok(operation) {
                    // A narrow result has a conversion, which selects the code of the sum for `FP8`.
                    let operand = if sum.name().as_str() == Ok("arith.select") { 2 } else { 0 };
                    sum = producer(sum.operand_value(operand).unwrap());
                }

                let loads = [0, 1].map(|operand| {
                    let mut input = producer(sum.operand_value(operand).unwrap());
                    while input.name().as_str() != Ok("llvm.load") {
                        if input.name().as_str() == Ok("llvm.extractelement")
                            && producer(input.operand_value(0).unwrap()).name().as_str() == Ok("llvm.load")
                        {
                            assert_eq!(integer_constant(input.operand_value(1).unwrap()), column as i64);
                        }

                        input = producer(input.operand_value(0).unwrap());
                    }

                    input
                });

                sources.push(loads);
                vector = insert.operand_value(0).unwrap();
            }

            assert_eq!(producer(vector).name().as_str(), Ok("llvm.mlir.undef"));
            assert!(sources.iter().all(|loads| *loads == sources[0]));

            // The sum starts with the first rank. The address table has two inputs before the output.
            let words = sources[0].map(|mut address| {
                while address.name().as_str() != Ok("memref.load") {
                    address = producer(address.operand_value(0).unwrap());
                }

                integer_constant(address.operand_value(1).unwrap())
            });

            assert_eq!(words, [0, 1].map(|rank| (HEADER_WORDS + 2 * 2 + rank) as i64));
            assert_serializes(&module);

            // A window that starts or ends within a group of 16 bytes moves one element at a time.
            for step in
                [reduce(1, 2 * columns, columns), reduce(0, columns + 1, columns), reduce(0, columns, columns - 1)]
            {
                let module = transfer_module(&context, data_type, &[step], false);
                let [store] = stores(&module);
                assert_eq!(
                    store.integer_attribute("alignment").unwrap().signless_value(),
                    data_type.bit_width() as i64 / 8
                );
            }
        }
    }

    #[test]
    fn test_peer_memory_transfer_multimem() {
        let context = Context::new();
        let window = PeerWindow::new(1, 1);
        let alias = context.nvvm_proxy_kind_attribute(nvvm::ProxyKind::Alias).unwrap();
        for (data_type, reduction, suffix, constraints) in [
            (DataType::U32, Some(PeerReduction::Sum), "add.u32", "=r,l,~{memory}"),
            (DataType::I64, Some(PeerReduction::Min), "min.s64", "=l,l,~{memory}"),
            (DataType::U32, Some(PeerReduction::Max), "max.u32", "=r,l,~{memory}"),
            (DataType::I32, Some(PeerReduction::And), "and.b32", "=r,l,~{memory}"),
            (DataType::U64, Some(PeerReduction::Or), "or.b64", "=l,l,~{memory}"),
            (DataType::I64, Some(PeerReduction::Xor), "xor.b64", "=l,l,~{memory}"),
            (DataType::F32, None, "u32", "=r,l,0,~{memory}"),
            (DataType::U64, None, "u64", "=l,l,0,~{memory}"),
            (DataType::F64, None, "u64", "=l,l,0,~{memory}"),
        ] {
            let (step, expected) = match reduction {
                Some(reduction) => (
                    PeerStep::LoadReduce { source: window, destination: window, elements: 257, reduction },
                    format!("multimem.ld_reduce.relaxed.sys.global.{suffix} $0, [$1];"),
                ),
                None => (
                    PeerStep::MulticastStore { source: window, destination: window, elements: 257 },
                    format!("multimem.st.relaxed.sys.global.{suffix} [$1], $0;"),
                ),
            };
            let module = transfer_module(&context, data_type, &[step], true);
            assert!(module.as_operation().unwrap().has_attribute("mosaic_gpu.multimem_used"));
            let [native] = named_operations(&module, "llvm.inline_asm");
            assert_eq!(native.string_attribute("asm_string").unwrap().string().as_str(), Ok(expected.as_str()));
            assert_eq!(native.string_attribute("constraints").unwrap().string().as_str(), Ok(constraints));

            // Both the multicast address and the ordinary address of this rank use the buffer's displacement
            // within its allocation. The window starts one element further along.
            let ordinary = if reduction.is_some() {
                let [store] = stores(&module);
                assert_eq!(producer(store.operand_value(0).unwrap()), native);
                store.operand_value(1).unwrap()
            } else {
                let [] = stores(&module);
                let bits = producer(native.operand_value(1).unwrap());
                let load = if data_type.is_floating_point() {
                    assert_eq!(bits.name().as_str(), Ok("arith.bitcast"));
                    producer(bits.operand_value(0).unwrap())
                } else {
                    bits
                };
                assert_eq!(load.name().as_str(), Ok("llvm.load"));
                load.operand_value(0).unwrap()
            };
            let [multicast, unicast] = [native.operand_value(0).unwrap(), ordinary].map(|pointer| {
                let address = producer(producer(pointer).operand_value(0).unwrap());
                let start = producer(address.operand_value(0).unwrap());
                assert_eq!(integer_constant(start.operand_value(1).unwrap()), (data_type.bit_width() / 8) as i64);
                producer(start.operand_value(0).unwrap())
            });
            let offset = producer(multicast.operand_value(1).unwrap());
            assert_eq!(offset.name().as_str(), Ok("arith.subi"));
            assert_eq!(producer(unicast.operand_value(1).unwrap()), offset);

            // The header has four words, followed by four rows of two addresses. Slot two holds the output.
            let indices = [multicast, unicast].map(|base| {
                let word = producer(base.operand_value(0).unwrap());
                integer_constant(word.operand_value(1).unwrap())
            });
            assert_eq!(indices, [14, 8]);
            let loop_body = native.parent_block().unwrap().unwrap();
            let fences = loop_body
                .operations()
                .unwrap()
                .map(Result::unwrap)
                .filter(|operation| operation.name().as_str() == Ok("nvvm.fence.proxy"));
            assert_eq!(fences.count(), 1);
            for operation in operations(&module) {
                if operation.name().as_str() == Ok("nvvm.fence.proxy") {
                    assert_eq!(operation.attribute("kind").unwrap(), Some(alias.as_ref()));
                }
            }
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_peer_memory_transfer_multimem_vectors() {
        let context = Context::new();
        for (data_type, source, destination, elements, vector) in [
            (DataType::F32, 0, 8, 4, true),
            (DataType::F32, 1, 8, 4, false),
            (DataType::F32, 0, 9, 4, false),
            (DataType::F32, 0, 8, 3, false),
            (DataType::F32, 0, 0, 4, false),
            (DataType::U64, 0, 8, 2, true),
            (DataType::BF16, 0, 8, 8, true),
            (DataType::F8E4M3FN, 0, 16, 16, true),
        ] {
            let step = PeerStep::MulticastStore {
                source: PeerWindow::new(1, source),
                destination: PeerWindow::new(1, destination),
                elements,
            };
            let module = transfer_module(&context, data_type, &[step], true);
            let [store] = named_operations(&module, "llvm.inline_asm");
            let (assembly, constraints) = if vector {
                ("multimem.st.relaxed.sys.global.v4.f32 [$1], {$0, $3, $4, $5};", "=r,l,0,r,r,r,~{memory}")
            } else {
                ("multimem.st.relaxed.sys.global.u32 [$1], $0;", "=r,l,0,~{memory}")
            };
            assert_eq!(store.string_attribute("asm_string").unwrap().string().as_str(), Ok(assembly));
            assert_eq!(store.string_attribute("constraints").unwrap().string().as_str(), Ok(constraints));

            // The first word is tied to the output `$0`. The inputs `$3` to `$5` supply the other three in order.
            if vector {
                let [pointer, words @ ..] = &store.operand_values().map(Result::unwrap).collect::<Vec<_>>()[..] else {
                    panic!("missing store inputs")
                };
                assert_eq!(producer(*pointer).name().as_str(), Ok("llvm.inttoptr"));
                let words = words.iter().map(|&word| producer(word)).collect::<Vec<_>>();
                assert!(words.iter().all(|word| word.name().as_str() == Ok("llvm.extractelement")));
                let load = words[0].operand_value(0).unwrap();
                assert_eq!(producer(load).name().as_str(), Ok("llvm.load"));
                assert!(words.iter().all(|word| word.operand_value(0).unwrap() == load));
                let positions = words.iter().map(|word| integer_constant(word.operand_value(1).unwrap()));
                assert_eq!(positions.collect::<Vec<_>>(), [0, 1, 2, 3]);
            }

            assert_serializes(&module);
        }
    }

    #[test]
    fn test_peer_memory_transfer_multimem_ordered_sum() {
        let context = Context::new();
        let source = PeerWindow::new(1, 0);
        let destination = PeerWindow::new(1, 129);
        let steps = [
            PeerStep::MulticastStore { source, destination, elements: 129 },
            PeerStep::LoadReduce {
                source: destination,
                destination: source,
                elements: 129,
                reduction: PeerReduction::Sum,
            },
        ];
        let module = transfer_module(&context, DataType::F32, &steps, true);
        let [native] = named_operations(&module, "llvm.inline_asm");
        let [store] = stores(&module);
        assert_eq!(producer(store.operand_value(0).unwrap()).name().as_str(), Ok("arith.addf"));

        // Only the multicast uses the native instruction. The ordered sum reads the same elements through ordinary peer
        // addresses, so an alias fence separates the transfers.
        let rank = native.parent_operation().unwrap().unwrap().parent_block().unwrap().unwrap();
        let sequence = rank
            .operations()
            .unwrap()
            .map(Result::unwrap)
            .filter_map(|operation| match operation.name().as_str().unwrap() {
                "nvvm.fence.proxy" => Some("fence"),
                "scf.for" => Some("transfer"),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(sequence, ["transfer", "fence", "transfer"]);
        assert_serializes(&module);
    }

    #[test]
    fn test_peer_memory_transfer_narrow_sum() {
        let context = Context::new();
        let window = PeerWindow::new(1, 0);
        let step =
            PeerStep::LoadReduce { source: window, destination: window, elements: 258, reduction: PeerReduction::Sum };
        for data_type in [DataType::F16, DataType::BF16, DataType::F8E4M3FN, DataType::F8E5M2] {
            let module = transfer_module(&context, data_type, &[step], false);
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

                // `F8E4M3FN` has no infinity, so both overflow and NaN produce its only NaN code.
                let exceptional = producer(result.operand_value(1).unwrap());
                assert_eq!(exceptional.name().as_str(), Ok("arith.ori"));
                let code = exceptional.operand_value(1).unwrap();
                if data_type == DataType::F8E4M3FN {
                    assert_eq!(integer_constant(code), 0x7f);
                } else {
                    let select = producer(code);
                    assert_eq!(select.name().as_str(), Ok("arith.select"));
                    assert_eq!(integer_constant(select.operand_value(1).unwrap()), 0x7e);
                    assert_eq!(integer_constant(select.operand_value(2).unwrap()), 0x7c);
                }
            }

            assert_serializes(&module);
        }
    }
}
