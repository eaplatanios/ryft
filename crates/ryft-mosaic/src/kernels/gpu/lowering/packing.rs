//! Packing for block-scaled matrix instructions. The computation warps pack the invariant input from global
//! memory. The matrix warp packs changing inputs from the copy ring. The caller publishes the complete tiles
//! to the asynchronous proxy before issuing the corresponding copies and products.

use ryft_mlir::dialects::{arith, llvm, vector};
use ryft_mlir::{Block, DetachedBlock};

use crate::kernels::gpu::Error;
use crate::kernels::gpu::lowering::{KernelValue, Lowering, Reference, append};

/// A contiguous byte matrix, including the origin of its mapped input window or shared slot.
#[derive(Copy, Clone)]
pub(super) enum Source<'a, 'c, 't> {
    Global(&'a Reference<'c, 't>),
    Shared(KernelValue<'c, 't>),
}

impl<'c, 't> Lowering<'c, 't> {
    /// Writes the current computation lane's quantized row directly from registers. Unused bytes of the scale word are
    /// already zero.
    pub(super) fn store_scaled_row(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        codes: KernelValue<'c, 't>,
        scale: KernelValue<'c, 't>,
        destination: KernelValue<'c, 't>,
        scale_destination: KernelValue<'c, 't>,
        width: usize,
    ) -> Result<(), Error> {
        debug_assert!(matches!(width, 32 | 64 | 128));
        let result_type = self.tmem_words(width / 4)?;
        let arguments = vector::BitCastArguments { source: codes, result_type };
        let words = append(block, vector::bit_cast(arguments, self.location)?)?;
        for offset in (0..width).step_by(32) {
            let column = self.index(block, offset)?;
            let index = self.mma_swizzled_index(block, self.thread, column, width, 1)?;
            self.store_scaled_sectors(block, destination, index, words, offset / 4)?;
        }

        let zero = self.index(block, 0)?;
        self.store_scale_word(block, scale_destination, self.thread, zero, 1, scale)
    }

    /// One lane moves 32 contiguous bytes. For `NVFP4` these correspond to exactly four scales, so the same load
    /// provides both the scale word and the signs for all 64 elements. When the source already uses native cells,
    /// only the scales need a destination.
    pub(super) fn pack_scaled(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        [data, scales]: [Source<'_, 'c, 't>; 2],
        (destination, scale_destination): (Option<KernelValue<'c, 't>>, KernelValue<'c, 't>),
        rows: usize,
        contraction_bytes: usize,
        packed: bool,
    ) -> Result<(), Error> {
        let location = self.location;
        let (threads, lane) = match data {
            Source::Global(_) => (128, self.thread),
            Source::Shared(_) => {
                let warp = self.index(block, 32)?;
                (32, append(block, arith::remui(self.thread, warp, location)?)?)
            }
        };
        debug_assert!(rows.is_multiple_of(threads) && contraction_bytes.is_multiple_of(32));
        debug_assert!(!packed || destination.is_some());

        let blocks = contraction_bytes / if packed { 8 } else { 32 };
        let groups = blocks.div_ceil(4);
        let word = self.mlir_context.signless_integer_type(32);

        if let Some(destination) = destination {
            let chunks = self.index(block, contraction_bytes / 32)?;
            let bytes = self.index(block, 32)?;
            let four = self.index(block, 4)?;
            let vector = self.tmem_words(8)?;

            for start in (0..rows * contraction_bytes / 32).step_by(threads) {
                let start = self.index(block, start)?;
                let chunk = append(block, arith::addi(start, lane, location)?)?;
                let row = append(block, arith::divui(chunk, chunks, location)?)?;
                let group = append(block, arith::remui(chunk, chunks, location)?)?;
                let column = append(block, arith::muli(group, bytes, location)?)?;
                let index = self.mma_swizzled_index(block, row, column, contraction_bytes, 1)?;
                let offset = append(block, arith::muli(chunk, bytes, location)?)?;
                let pointer = self.packing_pointer(block, data, offset)?;
                let mut values = append(block, llvm::load(pointer, vector, Some(16), false, location)?)?;
                if packed {
                    let offset = append(block, arith::muli(chunk, four, location)?)?;
                    let pointer = self.packing_pointer(block, scales, offset)?;
                    let factors = append(block, llvm::load(pointer, word, Some(4), false, location)?)?;
                    let mask = self.integer(block, 32, 0x7f7f7f7f)?;
                    let magnitudes = append(block, arith::andi(factors, mask, location)?)?;
                    self.store_scale_word(block, scale_destination, row, group, groups, magnitudes)?;

                    // Each scale sign flips both nibbles in each byte of two consecutive words.
                    let mut signs = append(block, llvm::undef(vector, location)?)?;
                    let one = self.integer(block, 32, 1)?;
                    let mask = self.integer(block, 32, 0x88888888)?;
                    for i in 0..4 {
                        let shift = self.integer(block, 32, i * 8 + 7)?;
                        let sign = append(block, arith::shrui(factors, shift, location)?)?;
                        let sign = append(block, arith::andi(sign, one, location)?)?;
                        let bits = append(block, arith::muli(sign, mask, location)?)?;
                        for position in [2 * i, 2 * i + 1] {
                            let position = self.integer(block, 32, position)?;
                            signs = append(block, llvm::insert_element(signs, bits, position, vector, location)?)?;
                        }
                    }
                    values = append(block, arith::xori(values, signs, location)?)?;
                }

                self.store_scaled_sectors(block, destination, index, values, 0)?;
            }
        }

        // MXFP8 has just one scale per 32 bytes. Read adjacent bytes together, without extending short
        // rows into the next row. Both formats must initialize all 128 rows of the last scale tile.
        let first = if packed { rows } else { 0 };
        for start in (first..rows.next_multiple_of(128)).step_by(threads) {
            let base = self.index(block, start)?;
            let row = append(block, arith::addi(base, lane, location)?)?;
            for column in (0..blocks).step_by(4) {
                let group = self.index(block, column / 4)?;
                let value = if start < rows {
                    let stride = self.index(block, blocks)?;
                    let offset = self.index(block, column)?;
                    let offset = self.row_major_index(block, row, stride, offset)?;
                    let pointer = self.packing_pointer(block, scales, offset)?;
                    let count = (blocks - column).min(4);
                    let r#type = self.mlir_context.signless_integer_type(8 * count);
                    let alignment = if blocks.is_multiple_of(4) { 4 } else { 1 };
                    let value = append(block, llvm::load(pointer, r#type, Some(alignment), false, location)?)?;
                    if count == 4 { value } else { append(block, arith::extui(value, word, location)?)? }
                } else {
                    self.integer(block, 32, 0)?
                };

                self.store_scale_word(block, scale_destination, row, group, groups, value)?;
            }
        }

        Ok(())
    }

    /// Adds a byte offset to the base of a global window or a shared tile.
    fn packing_pointer(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        source: Source<'_, 'c, 't>,
        offset: KernelValue<'c, 't>,
    ) -> Result<KernelValue<'c, 't>, Error> {
        match source {
            Source::Global(window) => {
                let index = append(block, arith::addi(window.offset, offset, self.location)?)?;
                self.element_pointer(block, window.buffer.memref(), index, 1, 1)
            }
            Source::Shared(address) => {
                let word = self.mlir_context.signless_integer_type(32);
                let offset = append(block, arith::index_castui(offset, word, self.location)?)?;
                let address = append(block, arith::addi(address, offset, self.location)?)?;
                self.shared_pointer_at(block, address)
            }
        }
    }

    /// The 32-byte swizzle can exchange the two 16-byte sectors but preserves their contents.
    fn store_scaled_sectors(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        destination: KernelValue<'c, 't>,
        index: KernelValue<'c, 't>,
        words: KernelValue<'c, 't>,
        first: usize,
    ) -> Result<(), Error> {
        let result_type = self.tmem_words(4)?;
        let sixteen = self.index(block, 16)?;
        let second = append(block, arith::xori(index, sixteen, self.location)?)?;
        for (offset, index) in [(first, index), (first + 4, second)] {
            let mask = [0, 1, 2, 3].map(|i| (offset + i) as i64);
            let mask = self.mlir_context.dense_i64_array_attribute(&mask)?;
            let arguments = vector::ShuffleArguments { first: words, second: words, result_type, mask };
            let values = append(block, vector::shuffle(arguments, self.location)?)?;
            let pointer = self.packing_pointer(block, Source::Shared(destination), index)?;
            block.append_operation(llvm::store(values, pointer, Some(16), false, self.location)?)?;
        }
        Ok(())
    }

    /// Each 128-row tile stores groups of four scale bytes in `[group, row % 32, row / 32, byte]` order.
    fn store_scale_word(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        destination: KernelValue<'c, 't>,
        row: KernelValue<'c, 't>,
        group: KernelValue<'c, 't>,
        groups: usize,
        value: KernelValue<'c, 't>,
    ) -> Result<(), Error> {
        let location = self.location;
        let rows = self.index(block, 128)?;
        let warp = self.index(block, 32)?;
        let four = self.index(block, 4)?;
        let groups = self.index(block, groups)?;
        let tile = append(block, arith::divui(row, rows, location)?)?;
        let tile = self.row_major_index(block, tile, groups, group)?;
        let lane = append(block, arith::remui(row, warp, location)?)?;
        let within = append(block, arith::remui(row, rows, location)?)?;
        let quarter = append(block, arith::divui(within, warp, location)?)?;
        let local = self.row_major_index(block, lane, four, quarter)?;
        let index = self.row_major_index(block, tile, rows, local)?;
        let offset = append(block, arith::muli(index, four, location)?)?;
        let pointer = self.packing_pointer(block, Source::Shared(destination), offset)?;
        block.append_operation(llvm::store(value, pointer, Some(4), false, location)?)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use ryft_mlir::dialects::{builtin, func};
    use ryft_mlir::{Context, Module, Operation, OperationRef, Type, Value, VectorTypeDimension};

    use crate::kernels::gpu::lowering::tests::{integer_constant, lowering, producer};
    use crate::kernels::gpu::tests::named_operations;

    use super::*;

    /// Fold the addresses for thread 36. It owns row 36 during computation and lane 4 during warp packing.
    fn packing_module<'c, 't>(
        context: &'c Context<'t>,
        pack: impl FnOnce(&Lowering<'c, 't>, &mut DetachedBlock<'c, 't>),
    ) -> Module<'c, 't> {
        let location = context.unknown_location();
        let mut block = context.block_with_no_arguments();
        let thread = context.integer_attribute(context.index_type(), 36);
        let thread = append(&mut block, arith::constant(thread, location).unwrap()).unwrap();
        let lowering = lowering(context, thread, thread);
        pack(&lowering, &mut block);

        block.append_operation(func::r#return(&[] as &[KernelValue], location).unwrap()).unwrap();
        let module = context.module(location).unwrap();
        let function = func::func("pack", Default::default(), block.try_into().unwrap(), location).unwrap();
        module.body().unwrap().append_operation(function).unwrap();
        let mut manager = context.pass_manager().unwrap();
        manager.add_pass(builtin::create_transforms_canonicalizer_pass().unwrap());
        assert!(manager.run(&module.as_operation().unwrap()).is_success());
        module
    }

    fn store_address(store: OperationRef<'_, '_, '_>) -> i64 {
        let pointer = producer(store.operand_value(1).unwrap());
        integer_constant(pointer.operand_value(0).unwrap())
    }

    #[test]
    fn test_lowering_store_scaled_row() {
        let context = Context::new();
        let module = packing_module(&context, |lowering, block| {
            let pairs = context
                .vector_type(context.signless_integer_type(16), &[VectorTypeDimension::Fixed(32)], lowering.location)
                .unwrap();
            let codes = append(block, llvm::undef(pairs, lowering.location).unwrap()).unwrap();
            let scale = lowering.integer(block, 32, 0x807f).unwrap();
            let data = lowering.integer(block, 32, 0).unwrap();
            let scales = lowering.integer(block, 32, 8192).unwrap();
            lowering.store_scaled_row(block, codes, scale, data, scales, 64).unwrap();
        });

        // Both 32-byte chunks swap their sectors. The scale word follows row 4 in the second quarter.
        let stores = named_operations(&module, "llvm.store");
        assert_eq!(stores.map(store_address), [2192, 2176, 2448, 2432, 8192 + 68]);
        assert_eq!(integer_constant(stores[4].operand_value(0).unwrap()), 0x807f);
    }

    #[test]
    fn test_lowering_pack_scaled() {
        let context = Context::new();
        let module = packing_module(&context, |lowering, block| {
            let data = Source::Shared(lowering.integer(block, 32, 0).unwrap());
            let scales = Source::Shared(lowering.integer(block, 32, 2048).unwrap());
            let destination = lowering.integer(block, 32, 4096).unwrap();
            lowering.pack_scaled(block, [data, scales], (None, destination), 32, 64, false).unwrap();
        });

        // Native cells stay in the copy slot. Read exactly two scale bytes and zero the other three quarters.
        let [load] = named_operations(&module, "llvm.load");
        assert_eq!(load.result_type(0).unwrap(), context.signless_integer_type(16).as_ref());
        let stores = named_operations(&module, "llvm.store");
        assert_eq!(stores.map(store_address), [4096 + 64, 4096 + 68, 4096 + 72, 4096 + 76]);
        let word = producer(stores[0].operand_value(0).unwrap());
        assert_eq!(word.name().as_str(), Ok("arith.extui"));
        assert_eq!(word.operand_value(0).unwrap(), load.result(0).unwrap().as_ref());
        assert_eq!(
            stores[1..]
                .iter()
                .map(|store| integer_constant(store.operand_value(0).unwrap()))
                .collect::<Vec<_>>(),
            [0; 3]
        );
    }

    #[test]
    fn test_lowering_pack_scaled_nvfp4() {
        let context = Context::new();
        let module = packing_module(&context, |lowering, block| {
            let data = Source::Shared(lowering.integer(block, 32, 0).unwrap());
            let scales = Source::Shared(lowering.integer(block, 32, 1024).unwrap());
            let destination = lowering.integer(block, 32, 2048).unwrap();
            let factors = lowering.integer(block, 32, 3072).unwrap();
            lowering.pack_scaled(block, [data, scales], (Some(destination), factors), 32, 32, true).unwrap();
        });

        // Move each scale sign to the nibbles of two adjacent words, keeping only the magnitude in the scale tile.
        let [data, scales] = named_operations(&module, "llvm.load");
        let [scale, first, second, _, _, _] = named_operations(&module, "llvm.store");
        let magnitude = producer(scale.operand_value(0).unwrap());
        assert_eq!(magnitude.name().as_str(), Ok("arith.andi"));
        assert_eq!(magnitude.operand_value(0).unwrap(), scales.result(0).unwrap().as_ref());
        assert_eq!(integer_constant(magnitude.operand_value(1).unwrap()), 0x7f7f7f7f);

        let [fold] = named_operations(&module, "arith.xori");
        assert_eq!(fold.operand_value(0).unwrap(), data.result(0).unwrap().as_ref());
        for sector in [first, second] {
            let shuffle = producer(sector.operand_value(0).unwrap());
            assert_eq!(shuffle.operand_value(0).unwrap(), fold.result(0).unwrap().as_ref());
        }
        let shifts = named_operations(&module, "arith.shrui");
        assert_eq!(shifts.map(|shift| integer_constant(shift.operand_value(1).unwrap())), [7, 15, 23, 31]);
        let masks = named_operations(&module, "arith.muli");
        assert_eq!(masks.map(|mask| integer_constant(mask.operand_value(1).unwrap()) as u32), [0x88888888; 4]);
    }
}
