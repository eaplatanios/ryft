//! Packing of elements and scales for block-scaled matrix instructions.
//!
//! A block-scaled product reads its packed elements from shared memory in the 32-byte swizzle and its scales from
//! tensor memory. Neither matches the row-major arrays of a kernel. During emission, this module rearranges both. The
//! elements go directly to the layout of [`mma`](crate::kernels::gpu::lowering::mma) and the scales to shared tiles
//! that a native copy then moves to tensor memory. For `NVFP4`, packing also folds the sign of each scale into its
//! elements, because the instruction reads only the magnitude.
//!
//! # Who Packs What
//!
//! The product pipeline and the split-product schedule of two blocks use this module.
//!
//!   | Input                          | Read From     | Packed By              | Function                           |
//!   | ------------------------------ | ------------- | ---------------------- | ---------------------------------- |
//!   | Invariant left-hand side input | Global memory | Four computation warps | [`Lowering::pack_scaled`]          |
//!   | Changing right-hand side input | Copy ring     | Matrix warp            | [`Lowering::pack_scaled`]          |
//!   | Quantized row of an update     | Registers     | Thread owning the row  | [`Lowering::store_scaled_row`]     |
//!   | Split-product parameter input  | Global memory | First 128 threads      | [`Lowering::pack_split_input`]     |
//!   | Quantized split-product rows   | Registers     | Pointwise warps        | [`Lowering::store_scaled_sectors`] |
//!
//! No function in this module synchronizes. The caller must publish the complete tiles to the asynchronous proxy before
//! issuing the corresponding scale copies and products. It emits a proxy fence in every packing thread and then a
//! barrier or signal that the issuer waits for.
//!
//! # Scale Tiles
//!
//! Scales travel in groups of four, one byte each, so a 32-bit word holds the scales of one row for one group. A tile
//! holds the words of 128 rows. Adjacent words select rows that are 32 apart.
//!
//! ```text
//!            word 0     word 1     word 2     word 3
//! line 0     row 0      row 32     row 64     row 96
//! line 1     row 1      row 33     row 65     row 97
//!   ⋮
//! line 31    row 31     row 63     row 95     row 127
//! ```
//!
//! [`ScaleOrder`] determines how the tiles of several scale groups follow one another.

use ryft_core::ReferenceAccessMode;
use ryft_mlir::dialects::arith::IntegerComparisonPredicate;
use ryft_mlir::dialects::{arith, llvm, nvvm, vector};
use ryft_mlir::{Block, DetachedBlock, Type};

use crate::kernels::gpu::Error;
use crate::kernels::gpu::lowering::{KernelValue, Lowering, Reference, append};

/// A contiguous byte matrix to pack, including the origin of its mapped input window or shared slot. The variant of the
/// element source also determines which threads share the work.
#[derive(Copy, Clone)]
pub(super) enum Source<'a, 'c, 't> {
    /// Window of a global parameter. The first 128 threads of the block pack it.
    Global(&'a Reference<'c, 't>),

    /// Byte address of a slot in shared memory. A single warp packs it.
    Shared(KernelValue<'c, 't>),
}

/// Order of the scale tiles in shared memory. Each scale group occupies one 128-word tile, or two consecutive tiles for
/// the right-hand side input of a 128-row split product.
///
/// The following example lists the tiles of two scale groups, `g0` and `g1`:
///
/// ```text
///                       tile 0           tile 1             tile 2             tile 3
/// `Matrix`, 256 rows    g0, rows 0–127   g1, rows 0–127     g0, rows 128–255   g1, rows 128–255
/// `Left`                g0, own rows     g1, own rows
/// `Right`, 256 rows     g0, rows 0–127   g0, rows 128–255   g1, rows 0–127     g1, rows 128–255
/// ```
///
/// Rows of a right-hand side input are output columns because packing expects that input transposed.
#[derive(Copy, Clone)]
enum ScaleOrder {
    /// Whole matrix read by a single block. The tiles of all `groups` scale groups for the first 128 rows precede those
    /// for the next 128 rows.
    Matrix { groups: usize },

    /// Left-hand side input of a split product. Each block stores one tile per group for its own 64 rows, which
    /// fill the first two words of each line.
    Left,

    /// Right-hand side input of a split product. Each group has one tile for the first `half` rows, followed by
    /// one for the other `half`. A half has 64 or 128 rows, and one with 64 rows fills only the first two words of each
    /// line. Both blocks store the scales of all rows.
    Right { half: usize },
}

impl<'c, 't> Lowering<'c, 't> {
    /// Stores the quantized row of the current computation thread directly from registers.
    ///
    /// The index of the thread is also the index of its row. The caller must fence the writes and publish the rows
    /// before a product reads them.
    ///
    /// # Parameters
    ///
    ///   - `codes`: Vector of `width` quantized `MXFP8` elements.
    ///   - `scale`: Word with one scale per 32 elements. Its unused bytes are already zero.
    ///   - `destination`: Shared byte address of the packed matrix.
    ///   - `scale_destination`: Shared byte address of the only scale tile.
    ///   - `width`: Number of elements in the row, i.e., 32, 64 or 128.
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
            let index = self.swizzled_index(block, self.thread, column, width, 1, 32)?;
            self.store_scaled_sectors(block, destination, index, words, offset / 4, None)?;
        }

        let zero = self.index(block, 0)?;
        self.store_scale_word(block, scale_destination, self.thread, zero, ScaleOrder::Matrix { groups: 1 }, scale)
    }

    /// Packs a complete matrix and its scales for a product of a single block.
    ///
    /// One thread moves 32 contiguous bytes at a time. For `NVFP4` these correspond to exactly four scales, so the same
    /// load provides both the scale word and the signs for all 64 elements. Missing rows of the last scale tile are
    /// filled with zeros.
    ///
    /// # Parameters
    ///
    ///   - `sources`: Elements and scales, both contiguous and with the contraction varying fastest.
    ///   - `destinations`: Shared byte addresses of the packed elements and of the scale tiles. When the source already
    ///     uses native cells, only the scales need a destination. `NVFP4` always needs both.
    ///   - `rows`: Number of matrix rows, a multiple of the number of packing threads (i.e., 128 for a global source
    ///     and 32 for a shared source).
    ///   - `contraction_bytes`: Bytes per matrix row, a multiple of 32.
    ///   - `packed`: Whether the elements are `NVFP4`, with two elements per byte and a signed scale for every 8 bytes.
    ///     Otherwise, they are `MXFP8` with a scale for every 32 bytes.
    pub(super) fn pack_scaled(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        sources: [Source<'_, 'c, 't>; 2],
        destinations: (Option<KernelValue<'c, 't>>, KernelValue<'c, 't>),
        rows: usize,
        contraction_bytes: usize,
        packed: bool,
    ) -> Result<(), Error> {
        self.pack_scaled_rows(block, sources, destinations, None, rows, contraction_bytes, packed)
    }

    /// Packs one block's half of an input of a split product, together with the scales that the block needs.
    ///
    /// The first 128 threads pack this block's half of a contiguous matrix. Each block needs the scales of its own 64
    /// rows on the left-hand side and the scales of both column halves on the right-hand side. Both source windows
    /// start at row zero of the matrix.
    ///
    /// # Parameters
    ///
    ///   - `data`: Global window of the elements.
    ///   - `scales`: Global window of the scales.
    ///   - `destination`: Shared byte address of the packed elements.
    ///   - `scale_destination`: Shared byte address of the scale tiles.
    ///   - `first_row`: First row of this block's half.
    ///   - `rows`: Number of rows of the whole matrix across both blocks, either 128 or 256. A left-hand side input
    ///     always has 128.
    ///   - `bytes`: Bytes per matrix row.
    ///   - `packed`: Whether the elements are `NVFP4` instead of `MXFP8`.
    ///   - `left`: Whether the matrix is the left-hand side input.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn pack_split_input(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        [data, scales]: [&Reference<'c, 't>; 2],
        [destination, scale_destination]: [KernelValue<'c, 't>; 2],
        first_row: KernelValue<'c, 't>,
        rows: usize,
        bytes: usize,
        packed: bool,
        left: bool,
    ) -> Result<(), Error> {
        debug_assert!(matches!(rows, 128 | 256) && matches!(bytes, 64 | 128 | 256 | 512));
        debug_assert!(!left || rows == 128);
        let sources = [Source::Global(data), Source::Global(scales)];
        let destinations = (Some(destination), scale_destination);
        self.pack_scaled_rows(block, sources, destinations, Some((first_row, left)), rows, bytes, packed)
    }

    /// Implements [`Self::pack_scaled`] and [`Self::pack_split_input`].
    ///
    /// `partition` is `None` for a whole matrix. For a split product, it holds the first row of this block's
    /// half and whether the matrix is the left-hand side input. The function then selects that half in the source
    /// before packing local cells. `NVFP4` scales are stored along with their elements. `MXFP8` scales take a second
    /// pass over the rows.
    #[allow(clippy::too_many_arguments)]
    fn pack_scaled_rows(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        [data, scales]: [Source<'_, 'c, 't>; 2],
        (destination, scale_destination): (Option<KernelValue<'c, 't>>, KernelValue<'c, 't>),
        partition: Option<(KernelValue<'c, 't>, bool)>,
        rows: usize,
        contraction_bytes: usize,
        packed: bool,
    ) -> Result<(), Error> {
        let location = self.location;
        let (threads, thread) = match data {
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
        let layout = match partition {
            None => ScaleOrder::Matrix { groups },
            Some((_, true)) => ScaleOrder::Left,
            Some((_, false)) => ScaleOrder::Right { half: rows / 2 },
        };
        let word = self.mlir_context.signless_integer_type(32);

        if let Some(destination) = destination {
            let local_rows = if partition.is_some() { rows / 2 } else { rows };
            let count = local_rows * contraction_bytes / 32;
            debug_assert!(count.is_multiple_of(threads));
            let chunks = self.index(block, contraction_bytes / 32)?;
            let bytes = self.index(block, 32)?;
            let vector = self.tmem_words(8)?;
            let first = partition.map(|(row, _)| append(block, arith::muli(row, chunks, location)?)).transpose()?;

            for start in (0..count).step_by(threads) {
                let start = self.index(block, start)?;
                let chunk = append(block, arith::addi(start, thread, location)?)?;
                let row = append(block, arith::divui(chunk, chunks, location)?)?;
                let group = append(block, arith::remui(chunk, chunks, location)?)?;
                let column = append(block, arith::muli(group, bytes, location)?)?;
                let index = self.swizzled_index(block, row, column, contraction_bytes, 1, 32)?;
                let chunk = match first {
                    Some(base) => append(block, arith::addi(base, chunk, location)?)?,
                    None => chunk,
                };
                let offset = append(block, arith::muli(chunk, bytes, location)?)?;
                let pointer = self.packing_pointer(block, data, offset)?;
                let mut values = append(block, llvm::load(pointer, vector, Some(16), false, location)?)?;
                if packed {
                    let factors = self.pack_signed_scales(block, scales, scale_destination, chunk, groups, layout)?;
                    if let ScaleOrder::Right { .. } = layout {
                        // The two equal halves differ by one bit of the chunk index. Only the local signs
                        // participate in the fold, but both blocks need the peer's scale magnitudes.
                        debug_assert!(count.is_power_of_two());
                        let half = self.index(block, count)?;
                        let peer = append(block, arith::xori(chunk, half, location)?)?;
                        self.pack_signed_scales(block, scales, scale_destination, peer, groups, layout)?;
                    }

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

                self.store_scaled_sectors(block, destination, index, values, 0, None)?;
            }
        }

        // `MXFP8` has just one scale per 32 bytes. Read adjacent bytes together, without extending short rows into the
        // next row. The loop above already stored all `NVFP4` scales, so that format starts at the first missing row.
        // Only the ordinary layout needs zero padding for incomplete tiles.
        let first = if packed { rows } else { 0 };
        for start in (first..rows.next_multiple_of(128)).step_by(threads) {
            let base = self.index(block, start)?;
            let row = append(block, arith::addi(base, thread, location)?)?;
            let copy = |block: &mut DetachedBlock<'c, 't>, row| -> Result<(), Error> {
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

                    self.store_scale_word(block, scale_destination, row, group, layout, value)?;
                }
                Ok(())
            };
            if let Some((first, true)) = partition {
                let half = self.index(block, 64)?;
                let active =
                    append(block, arith::cmpi(row, half, IntegerComparisonPredicate::UnsignedLessThan, location)?)?;
                let row = append(block, arith::addi(first, row, location)?)?;
                self.when(block, active, |block| copy(block, row))?;
            } else {
                copy(block, row)?;
            }
        }

        Ok(())
    }

    /// Stores the magnitudes of four signed `NVFP4` scales and returns the original bytes for sign folding. `chunk`
    /// numbers the 32-byte chunks of the source matrix in row-major order. Each has its own four scales, so `groups`
    /// is also the number of chunks per row.
    fn pack_signed_scales(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        scales: Source<'_, 'c, 't>,
        destination: KernelValue<'c, 't>,
        chunk: KernelValue<'c, 't>,
        groups: usize,
        layout: ScaleOrder,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let four = self.index(block, 4)?;
        let offset = append(block, arith::muli(chunk, four, self.location)?)?;
        let pointer = self.packing_pointer(block, scales, offset)?;
        let word = self.mlir_context.signless_integer_type(32);
        let factors = append(block, llvm::load(pointer, word, Some(4), false, self.location)?)?;
        let mask = self.integer(block, 32, 0x7f7f7f7f)?;
        let magnitudes = append(block, arith::andi(factors, mask, self.location)?)?;
        let stride = self.index(block, groups)?;
        let row = append(block, arith::divui(chunk, stride, self.location)?)?;
        let group = append(block, arith::remui(chunk, stride, self.location)?)?;
        self.store_scale_word(block, destination, row, group, layout, magnitudes)?;
        Ok(factors)
    }

    /// Returns a pointer at a byte offset from the base of a global window or a shared tile.
    fn packing_pointer(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        source: Source<'_, 'c, 't>,
        offset: KernelValue<'c, 't>,
    ) -> Result<KernelValue<'c, 't>, Error> {
        match source {
            Source::Global(window) => {
                self.record_global_access(&window.buffer, ReferenceAccessMode::Read);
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

    /// Stores a 32-byte chunk in local shared memory or in the block selected by `rank`. The swizzle can exchange the
    /// two 16-byte sectors but preserves their contents.
    ///
    /// # Parameters
    ///
    ///   - `destination`: Shared byte address of the packed matrix, which must be the same in both blocks for a remote
    ///     store.
    ///   - `index`: Swizzled byte offset of the first sector, from [`Self::swizzled_index`].
    ///   - `words`: Vector of 32-bit words that contains the chunk.
    ///   - `first`: Position in `words` of the first of the chunk's eight words.
    ///   - `rank`: Cluster rank of the destination block, or `None` for the local block.
    pub(super) fn store_scaled_sectors(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        destination: KernelValue<'c, 't>,
        index: KernelValue<'c, 't>,
        words: KernelValue<'c, 't>,
        first: usize,
        rank: Option<KernelValue<'c, 't>>,
    ) -> Result<(), Error> {
        let result_type = self.tmem_words(4)?;
        let sixteen = self.index(block, 16)?;
        let second = append(block, arith::xori(index, sixteen, self.location)?)?;
        for (offset, index) in [(first, index), (first + 4, second)] {
            let mask = [0, 1, 2, 3].map(|i| (offset + i) as i64);
            let mask = self.mlir_context.dense_i64_array_attribute(&mask)?;
            let arguments = vector::ShuffleArguments { first: words, second: words, result_type, mask };
            let values = append(block, vector::shuffle(arguments, self.location)?)?;
            let mut pointer = self.packing_pointer(block, Source::Shared(destination), index)?;
            if let Some(rank) = rank {
                let remote = self.mlir_context.llvm_pointer_type(7)?;
                pointer = append(block, nvvm::mapa(&[pointer, rank], &[remote.as_ref()], &[], false, self.location)?)?;
            }
            block.append_operation(llvm::store(values, pointer, Some(16), false, self.location)?)?;
        }
        Ok(())
    }

    /// Stores `value`, the word with four scales of one `row` in one scale `group`, at the position given by `layout`.
    ///
    /// Within each tile, adjacent words select rows 32 apart. A 64-row half uses the first two of the four words in
    /// each line. The other two words are never selected by the product.
    fn store_scale_word(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        destination: KernelValue<'c, 't>,
        row: KernelValue<'c, 't>,
        group: KernelValue<'c, 't>,
        layout: ScaleOrder,
        value: KernelValue<'c, 't>,
    ) -> Result<(), Error> {
        let location = self.location;
        let rows = self.index(block, 128)?;
        let warp = self.index(block, 32)?;
        let four = self.index(block, 4)?;
        let (tile, height) = match layout {
            ScaleOrder::Matrix { groups } => {
                let groups = self.index(block, groups)?;
                let tile = append(block, arith::divui(row, rows, location)?)?;
                (self.row_major_index(block, tile, groups, group)?, rows)
            }
            ScaleOrder::Left => (group, self.index(block, 64)?),
            ScaleOrder::Right { half } => {
                let height = self.index(block, half)?;
                let half = append(block, arith::divui(row, height, location)?)?;
                let two = self.index(block, 2)?;
                (self.row_major_index(block, group, two, half)?, height)
            }
        };
        let line = append(block, arith::remui(row, warp, location)?)?;
        let within = append(block, arith::remui(row, height, location)?)?;
        let quarter = append(block, arith::divui(within, warp, location)?)?;
        let local = self.row_major_index(block, line, four, quarter)?;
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

    use ryft_core::{ArrayType, AtomId, DataType, RegionId, ValueId};
    use ryft_mlir::dialects::{builtin, func, memref};
    use ryft_mlir::{Context, Module, Operation, OperationRef, Value, VectorTypeDimension};

    use crate::kernels::gpu::lowering::module::memref_type;
    use crate::kernels::gpu::lowering::tests::{integer_constant, lowering, producer};
    use crate::kernels::gpu::lowering::{Buffer, Storage};
    use crate::kernels::gpu::tests::named_operations;

    use super::*;

    /// Folds the addresses for thread 36, which owns row 36 during computation and packs as thread 4 of its warp.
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

    #[test]
    fn test_lowering_pack_split_input() {
        let context = Context::new();
        let pack = |left| {
            packing_module(&context, |lowering, block| {
                let [data, scales] =
                    [(0, DataType::U8, 128), (1, DataType::F8E4M3FN, 16)].map(|(index, data_type, width)| {
                        let r#type = ArrayType::new_static(data_type, [1, 128, width]);
                        let owner = ValueId::new(RegionId::new(0), AtomId::new(index));
                        let (buffer, _) = memref_type(&context, &r#type, false).unwrap();
                        let allocation = memref::alloca(&[], &[], buffer, Some(16), lowering.location).unwrap();
                        let storage = Storage::Global(append(block, allocation).unwrap());
                        lowering.reference(block, Buffer { owner, storage, r#type }).unwrap()
                    });
                let destinations = [0, 8192].map(|offset| lowering.integer(block, 32, offset).unwrap());
                let first = lowering.index(block, 64).unwrap();
                lowering
                    .pack_split_input(block, [&data, &scales], destinations, first, 128, 128, true, left)
                    .unwrap();
            })
        };

        // Thread 36 reads rows 73 and 105. Both inputs pack the data at local rows 9 and 41. Only the right input needs
        // the peer's scales, with one tile per column half.
        let left = pack(true);
        let stores = named_operations(&left, "llvm.store");
        assert_eq!(stores.map(store_address), [8192 + 144, 1056, 1072, 8192 + 148, 5152, 5168]);
        let right = pack(false);
        let stores = named_operations(&right, "llvm.store");
        assert_eq!(stores.map(store_address), [8704 + 144, 8192 + 144, 1056, 1072, 8704 + 148, 8192 + 148, 5152, 5168]);
    }
}
