//! Native `NVFP4` matrix products for one Blackwell warp.
//!
//! Emission calls this module for [`GpuOperation::Nvfp4`] and [`GpuOperation::Nvfp4Sparse`], after planning has checked
//! that the block is a single warp of 32 threads and that the matrices divide into complete native tiles. The threads
//! load the packed inputs directly into registers, so the product needs no packing buffer in shared memory.
//!
//! The warp processes 16-by-8 output tiles in row-major order and accumulates four `F32` values per thread. A thread
//! owns two adjacent columns in each of two rows that are 8 apart. The entries below are thread indices. The four
//! values of a thread hold both columns of its upper row, followed by both columns of its lower row.
//!
//! ```text
//! column            0   1   2   3   4   5   6   7
//! rows 0 and 8      0   0   1   1   2   2   3   3
//! rows 1 and 9      4   4   5   5   6   6   7   7
//!   ⋮
//! rows 7 and 15    28  28  29  29  30  30  31  31
//! ```
//!
//! # Contraction Chunks
//!
//! Each instruction contracts one chunk of 64 elements in a dense product or 128 in a sparse product. Both forms
//! consume four scales per row and column. A fragment is one 32-bit register with 8 consecutive `E2M1` values that
//! share a scale. The thread rows below show which thread of each group of four supplies which fragment.
//!
//! ```text
//! dense chunk of either input, or 64 stored values of a sparse left-hand side input
//! element   0       16      32      48      64
//!           ├───────┼───────┼───────┼───────┤
//! scale     │   0   │   1   │   2   │   3   │
//! thread    │ 0 │ 1 │ 2 │ 3 │ 0 │ 1 │ 2 │ 3 │
//!
//! sparse chunk of the right-hand side input
//! element   0               32              64              96              128
//!           ├───────────────┼───────────────┼───────────────┼───────────────┤
//! scale     │       0       │       1       │       2       │       3       │
//! thread    │ 0 │ 1 │ 2 │ 3 │ 0 │ 1 │ 2 │ 3 │ 0 │ 1 │ 2 │ 3 │ 0 │ 1 │ 2 │ 3 │
//! ```
//!
//! A sparse left-hand side input stores 64 of the 128 logical elements, so each of its scales still covers 16 stored
//! values. The pair selectors name the logical elements that were retained.
//!
//! # Signs, Selectors and Outer Scaling
//!
//! The scales are signed `F8E4M3FN` values, but the instruction reads them as unsigned `E4M3`. Packing folds each
//! scale's sign into its block of `E2M1` values so the hardware receives only the magnitude.
//!
//! Sparse [pair selectors](crate::kernels::gpu::operations::GpuOperation::Nvfp4Sparse) are checked before any product
//! issues, and an invalid selector traps. After the last chunk the optional tensor scale multiplies the product before
//! the addend is read and added. The multiplication and the addition are separate `F32` operations.
//!
//! [`GpuOperation::Nvfp4`]: crate::kernels::gpu::operations::GpuOperation::Nvfp4
//! [`GpuOperation::Nvfp4Sparse`]: crate::kernels::gpu::operations::GpuOperation::Nvfp4Sparse

use ryft_core::DataType;
use ryft_mlir::dialects::{arith, llvm, scf};
use ryft_mlir::{Attribute, Block, DetachedBlock, Operation, Type, TypeRef, UnknownLocationRef, Value};

use crate::kernels::gpu::Error;
use crate::kernels::gpu::lowering::{Buffer, KernelValue, Lowering, append, shape};

/// LLVM intrinsic for the dense `E2M1` instruction with unsigned `E4M3` scales.
///
/// Emission calls both intrinsics of this module by name because Mosaic's stable dialect decoder cannot reconstruct
/// `mma.block_scale` attributes. The intrinsic retains the same typed operands and results.
const NVFP4_INTRINSIC: &str = "llvm.nvvm.mma.block.scale.m16n8k64.row.col.mxf4nvf4.scale.4x.f32.e2m1.e2m1.f32.ue4m3";

/// LLVM intrinsic for the sparse instruction with four packed fragments per input and one metadata register. Emission
/// calls it by name for the same reason as [`NVFP4_INTRINSIC`].
const NVFP4_SPARSE_INTRINSIC: &str =
    "llvm.nvvm.mma.sp.ordered.metadata.block.scale.m16n8k128.row.col.mxf4nvf4.scale.4x.f32.e2m1.e2m1.f32.ue4m3";

impl<'c, 't> Lowering<'c, 't> {
    /// Emits one warp's product, including the ordered selector check when the left-hand side input is sparse, and
    /// stores `tensor_scale * product + addend` in `output`. A final block barrier publishes the result.
    ///
    /// # Parameters
    ///
    ///   - `inputs`: The packed left-hand side input, the packed and transposed right-hand side input, their scales in
    ///     the same order and the `F32` addend. A sparse product continues with the selectors. The tensor scale comes
    ///     last if there is one.
    ///   - `output`: Array of shape `[M, N]` that receives the result.
    ///   - `tensor_scale`: Whether the last input is a scalar that multiplies the product.
    ///   - `metadata`: Pair selectors of a sparse product. `None` selects the dense instruction.
    pub(super) fn nvfp4(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        inputs: &[Buffer<'c, 't>],
        output: &Buffer<'c, 't>,
        tensor_scale: bool,
        metadata: Option<&Buffer<'c, 't>>,
    ) -> Result<(), Error> {
        if let Some(metadata) = metadata {
            self.validate_nvfp4_metadata(block, metadata)?;
        }

        let sparse = metadata.is_some();
        let dimensions = shape(&output.r#type)?;
        let packed = shape(&inputs[1].r#type)?;
        let rows = dimensions[0];
        let columns = dimensions[1];
        let contraction = packed[1] * 2;
        let instruction_width = if sparse { 128 } else { 64 };

        let zero = self.index(block, 0)?;
        let one = self.index(block, 1)?;
        let two = self.index(block, 2)?;
        let four = self.index(block, 4)?;
        let eight = self.index(block, 8)?;
        let tile_height = self.index(block, 16)?;
        let column_tiles = self.index(block, columns / 8)?;
        let tiles = self.index(block, rows / 16 * (columns / 8))?;
        let chunks = self.index(block, contraction / instruction_width)?;

        // Each group of four threads handles one row in each half of the tile and one column of the output. The
        // transposed right-hand side input stores that column as a row.
        let group = append(block, arith::divui(self.thread, four, self.location)?)?;
        let within = append(block, arith::remui(self.thread, four, self.location)?)?;

        let mut tile_body = self.mlir_context.block(&[(self.mlir_context.index_type().as_ref(), self.location)]);
        let tile = tile_body.argument(0)?.as_ref();
        let tile_row = append(&mut tile_body, arith::divui(tile, column_tiles, self.location)?)?;
        let tile_row = append(&mut tile_body, arith::muli(tile_row, tile_height, self.location)?)?;
        let tile_column = append(&mut tile_body, arith::remui(tile, column_tiles, self.location)?)?;
        let tile_column = append(&mut tile_body, arith::muli(tile_column, eight, self.location)?)?;
        let row = append(&mut tile_body, arith::addi(tile_row, group, self.location)?)?;
        let column = append(&mut tile_body, arith::addi(tile_column, group, self.location)?)?;

        let float_type = self.mlir_context.float32_type().as_ref();
        let float_zero = self.literal(&mut tile_body, DataType::F32, 0)?;
        let mut contraction_body = self.mlir_context.block(&[
            (self.mlir_context.index_type().as_ref(), self.location),
            (float_type, self.location),
            (float_type, self.location),
            (float_type, self.location),
            (float_type, self.location),
        ]);

        let operands = self.nvfp4_operands(&mut contraction_body, inputs, metadata, row, column, within)?;
        let result_type = self.mlir_context.llvm_literal_struct_type(&[float_type; 4], false)?.as_ref();
        let result = append(
            &mut contraction_body,
            llvm::call_intrinsic(
                &operands,
                &[],
                result_type,
                self.mlir_context
                    .string_attribute(if sparse { NVFP4_SPARSE_INTRINSIC } else { NVFP4_INTRINSIC })
                    .as_ref(),
                None,
                None,
                None,
                None,
                None,
                self.location,
            )?,
        )?;
        let results = (0..4)
            .map(|index| {
                append(
                    &mut contraction_body,
                    llvm::extract_value(
                        result,
                        float_type,
                        self.mlir_context.dense_i64_array_attribute(&[index])?.as_ref(),
                        self.location,
                    )?,
                )
            })
            .collect::<Result<Vec<_>, Error>>()?;
        contraction_body.append_operation(scf::r#yield(&results, self.location)?)?;
        let contraction_loop = tile_body.append_operation(scf::r#for(
            zero,
            chunks,
            one,
            &[float_zero; 4],
            false,
            contraction_body.try_into()?,
            self.location,
        )?)?;

        let scale = if tensor_scale { Some(self.load(&mut tile_body, inputs.last().unwrap(), zero)?) } else { None };

        // A thread owns two adjacent columns in each of two rows separated by eight.
        let second_row = append(&mut tile_body, arith::addi(row, eight, self.location)?)?;
        let offset = append(&mut tile_body, arith::muli(within, two, self.location)?)?;
        let first_column = append(&mut tile_body, arith::addi(tile_column, offset, self.location)?)?;
        let second_column = append(&mut tile_body, arith::addi(first_column, one, self.location)?)?;
        let width = self.index(&mut tile_body, columns)?;
        for index in 0..4 {
            let mut value = contraction_loop.result(index)?.as_ref();
            let result_row = [row, second_row][index / 2];
            let result_column = [first_column, second_column][index % 2];
            let address = self.row_major_index(&mut tile_body, result_row, width, result_column)?;
            if let Some(scale) = scale {
                value = append(&mut tile_body, arith::mulf(value, scale, self.location)?)?;
            }
            let accumulator = self.load(&mut tile_body, &inputs[4], address)?;
            let value = append(&mut tile_body, arith::addf(value, accumulator, self.location)?)?;
            self.store(&mut tile_body, output, address, value)?;
        }

        tile_body.append_operation(scf::r#yield(&[], self.location)?)?;
        block.append_operation(scf::r#for(zero, tiles, one, &[], false, tile_body.try_into()?, self.location)?)?;
        self.barrier(block)
    }

    /// Emits a loop that traps if any selector byte fails to encode two increasing pair indices. Every thread scans the
    /// same range, so all threads either reach the sparse instruction or fail the same check.
    fn validate_nvfp4_metadata(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        metadata: &Buffer<'c, 't>,
    ) -> Result<(), Error> {
        let zero = self.index(block, 0)?;
        let one = self.index(block, 1)?;
        let count = self.index(block, metadata.r#type.element_count()?.unwrap())?;
        let mut body = self.mlir_context.block(&[(self.mlir_context.index_type().as_ref(), self.location)]);
        let index = body.argument(0)?.as_ref();
        let byte = self.load(&mut body, metadata, index)?;

        // `GpuOperation::Nvfp4Sparse` places the first pair in bits 0–1 and the second in bits 2–3. Compare the
        // entire byte to reject non-zero upper bits before packing two selectors into one byte.
        let mut invalid = None;
        for code in [0x4, 0x8, 0x9, 0xc, 0xd, 0xe] {
            let code = self.integer(&mut body, 8, code)?;
            let differs = append(
                &mut body,
                arith::cmpi(byte, code, arith::IntegerComparisonPredicate::NotEqual, self.location)?,
            )?;
            invalid = Some(match invalid {
                Some(previous) => append(&mut body, arith::andi(previous, differs, self.location)?)?,
                None => differs,
            });
        }

        let mut failure = self.mlir_context.block::<TypeRef<'c, 't>, UnknownLocationRef<'c, 't>>(&[]);
        failure.append_operation(llvm::intr_trap(self.location)?)?;
        failure.append_operation(scf::r#yield(&[], self.location)?)?;
        body.append_operation(scf::r#if(invalid.unwrap(), &[], failure.try_into()?, None, self.location)?)?;
        body.append_operation(scf::r#yield(&[], self.location)?)?;
        block.append_operation(scf::r#for(zero, count, one, &[], false, body.try_into()?, self.location)?)?;
        Ok(())
    }

    /// Emits the loads that assemble the operands of one instruction and returns them in intrinsic order.
    ///
    ///   | Operands                  | Dense | Sparse | Contents                                                  |
    ///   | ------------------------- | ----- | ------ | --------------------------------------------------------- |
    ///   | Left-hand side fragments  | 4     | 4      | Rows `row` and `row + 8` at two positions along the chunk |
    ///   | Right-hand side fragments | 2     | 4      | Column `column` at two or four positions along the chunk  |
    ///   | Incoming accumulators     | 4     | 4      | Block arguments one through four                          |
    ///   | Pair selectors            | 0     | 2      | Eight 4-bit selectors in one register and a constant zero |
    ///   | Left-hand side scales     | 3     | 3      | Four magnitudes and two byte selectors                    |
    ///   | Right-hand side scales    | 3     | 3      | Four magnitudes and two byte selectors                    |
    ///
    /// The first argument of `block` selects the contraction chunk and the next four carry the sums. `row` is the upper
    /// output row that the thread owns, `column` the output column whose right-hand side elements it supplies and
    /// `within` the index of the thread in its group of four.
    fn nvfp4_operands(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        inputs: &[Buffer<'c, 't>],
        metadata: Option<&Buffer<'c, 't>>,
        row: KernelValue<'c, 't>,
        column: KernelValue<'c, 't>,
        within: KernelValue<'c, 't>,
    ) -> Result<Vec<KernelValue<'c, 't>>, Error> {
        let sparse = metadata.is_some();
        let two = self.index(block, 2)?;
        let four = self.index(block, 4)?;
        let eight = self.index(block, 8)?;
        let left_chunk_width = self.index(block, 64)?;
        let lane_base = append(block, arith::muli(within, eight, self.location)?)?;
        let chunk = block.argument(0)?.as_ref();

        // Compression halves the physical width of the left-hand side input. Both formats supply 64 stored values per
        // chunk.
        let contraction_base = append(block, arith::muli(chunk, left_chunk_width, self.location)?)?;
        let base = append(block, arith::addi(contraction_base, lane_base, self.location)?)?;

        let mut operands = Vec::with_capacity(if sparse { 20 } else { 16 });
        for register in 0..4 {
            let row_offset = self.index(block, (register % 2) * 8)?;
            let source_row = append(block, arith::addi(row, row_offset, self.location)?)?;
            let offset = self.index(block, (register / 2) * 32)?;
            let source_base = append(block, arith::addi(base, offset, self.location)?)?;
            operands.push(self.nvfp4_fragment(block, &inputs[0], &inputs[2], source_row, source_base, 16)?);
        }

        // The right-hand side input always stores the full logical contraction dimension.
        let base = if sparse {
            let instruction_width = self.index(block, 128)?;
            let logical_base = append(block, arith::muli(chunk, instruction_width, self.location)?)?;
            append(block, arith::addi(logical_base, lane_base, self.location)?)?
        } else {
            base
        };

        for register in 0..if sparse { 4 } else { 2 } {
            let offset = self.index(block, register * 32)?;
            let source_base = append(block, arith::addi(base, offset, self.location)?)?;
            operands.push(self.nvfp4_fragment(
                block,
                &inputs[1],
                &inputs[3],
                column,
                source_base,
                if sparse { 32 } else { 16 },
            )?);
        }

        for index in 1..=4 {
            operands.push(block.argument(index)?.as_ref());
        }

        let scale_row_offset = append(block, arith::remui(within, two, self.location)?)?;
        let scale_row_offset = append(block, arith::muli(scale_row_offset, eight, self.location)?)?;
        let scale_row = append(block, arith::addi(row, scale_row_offset, self.location)?)?;
        if let Some(metadata) = metadata {
            let half = append(block, arith::divui(within, two, self.location)?)?;
            let half = append(block, arith::muli(half, eight, self.location)?)?;
            let selectors = self.index(block, 128 / 8)?;
            let start = self.row_major_index(block, chunk, selectors, half)?;
            let metadata = self.nvfp4_register(block, metadata, scale_row, start, 4)?;
            operands.extend([metadata, self.integer(block, 32, 0)?]);
        }

        // Each register supplies the four scale magnitudes in block order. Both selectors start at byte zero.
        let scale_base = append(block, arith::muli(chunk, four, self.location)?)?;
        let mask = self.integer(block, 32, 0x7f7f_7f7f)?;
        let selector = self.integer(block, 16, 0)?;
        for (scales, row) in [(&inputs[2], scale_row), (&inputs[3], column)] {
            let packed = self.nvfp4_register(block, scales, row, scale_base, 8)?;
            let magnitudes = append(block, arith::andi(packed, mask, self.location)?)?;
            operands.extend([magnitudes, selector, selector]);
        }

        Ok(operands)
    }

    /// Packs eight `E2M1` elements from a single scale block and applies the sign of their common scale.
    ///
    /// `base` is the index of the first element along the stored contraction and `scale_span` the number of stored
    /// elements that share a scale. The fragment must not cross a scale block.
    fn nvfp4_fragment(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        packed: &Buffer<'c, 't>,
        scales: &Buffer<'c, 't>,
        row: KernelValue<'c, 't>,
        base: KernelValue<'c, 't>,
        scale_span: usize,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let scale_width = self.index(block, scale_span)?;
        let group = append(block, arith::divui(base, scale_width, self.location)?)?;
        let stride = self.index(block, scales.r#type.shape().dimensions()[1].value().unwrap())?;
        let scale_address = self.row_major_index(block, row, stride, group)?;
        let scale = self.load(block, scales, scale_address)?;
        let scale = append(block, arith::extui(scale, self.mlir_context.signless_integer_type(32), self.location)?)?;
        let seven = self.integer(block, 32, 7)?;
        let sign = append(block, arith::shrui(scale, seven, self.location)?)?;

        // Replicate the sign into bit 3 of each nibble. A negative scale flips all eight signs, including zeros.
        let signs = self.integer(block, 32, 0x8888_8888)?;
        let mask = append(block, arith::muli(sign, signs, self.location)?)?;
        let two = self.index(block, 2)?;
        let byte_base = append(block, arith::divui(base, two, self.location)?)?;
        let fragment = self.nvfp4_register(block, packed, row, byte_base, 8)?;
        append(block, arith::xori(fragment, mask, self.location)?)
    }

    /// Packs four bytes of data or scales, or eight validated 4-bit selectors, into a 32-bit register with the earliest
    /// input in the low bits. The source bytes are consecutive in `row` from `column`. Each contributes `bits` bits,
    /// i.e., 8 for data and scales and 4 for selectors.
    fn nvfp4_register(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        source: &Buffer<'c, 't>,
        row: KernelValue<'c, 't>,
        column: KernelValue<'c, 't>,
        bits: usize,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let width = self.index(block, source.r#type.shape().dimensions()[1].value().unwrap())?;
        let start = self.row_major_index(block, row, width, column)?;
        let mut register = self.integer(block, 32, 0)?;
        for position in 0..32 / bits {
            let offset = self.index(block, position)?;
            let address = append(block, arith::addi(start, offset, self.location)?)?;
            let value = self.load(block, source, address)?;
            let value =
                append(block, arith::extui(value, self.mlir_context.signless_integer_type(32), self.location)?)?;
            let shift = self.integer(block, 32, (position * bits) as u64)?;
            let value = append(block, arith::shli(value, shift, self.location)?)?;
            register = append(block, arith::ori(register, value, self.location)?)?;
        }
        Ok(register)
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use ryft_core::{ArrayType, Context as CoreContext, ReferenceRead, ReferenceWrite};
    use ryft_kernels::{
        Grid, KernelCallOperation, KernelDefinition, KernelOperation, KernelParameter, KernelParameterAccess,
        KernelSchedule,
    };
    use ryft_macros::kernel;
    use ryft_mlir::{Context, ValueRef};

    #[cfg(feature = "xla")]
    use ryft_core::{Array, f8e4m3fn};

    use crate::kernels::gpu::authoring::nvfp4_matmul;
    use crate::kernels::gpu::lowering::tests::{assert_serializes, integer_constant, producer};
    use crate::kernels::gpu::operations::GpuOperation;
    use crate::kernels::gpu::tests::{dense_definition, operations};
    use crate::kernels::gpu::{Compiler, Options, Target};

    #[cfg(feature = "xla")]
    use crate::kernels::gpu::tests::{check_gpu_kernel, gpu_binding, gpu_session, is_trap, try_run_gpu_kernel};

    use super::*;

    /// Calls the native array helper in a conditional inside a loop. The accumulator is a carried array.
    #[kernel(crate = "ryft_kernels", extension = self::GpuOperation)]
    fn nested(
        #[input(data_type = U8, rank = 2)] left: &Array,
        #[input(data_type = U8, rank = 2)] right: &Array,
        #[input(data_type = F8E4M3FN, rank = 2)] left_scales: &Array,
        #[input(data_type = F8E4M3FN, rank = 2)] right_scales: &Array,
        #[input(data_type = F32, rank = 2)] accumulator: &Array,
        #[input(data_type = F32, rank = 0)] tensor_scale: &Array,
        #[output(data_type = F32, shape = [left.shape()[0], right.shape()[0]])] output: &mut Array,
    ) {
        let mut result = accumulator.load();
        for index in 0..2 {
            if index == 0 {
                result = nvfp4_matmul(
                    left.load(),
                    right.load(),
                    left_scales.load(),
                    right_scales.load(),
                    result,
                    tensor_scale.load(),
                );
            }
        }
        output.store(result);
    }

    /// Stages a dense or sparse product with the given number of packed bytes per left input row.
    fn definition(
        operation: GpuOperation,
        rows: usize,
        columns: usize,
        packed_width: usize,
    ) -> KernelDefinition<GpuOperation> {
        let sparse = matches!(operation, GpuOperation::Nvfp4Sparse { .. });
        let output_type = ArrayType::new_static(DataType::F32, [rows, columns]);
        let mut input_types = vec![
            ArrayType::new_static(DataType::U8, [rows, packed_width]),
            ArrayType::new_static(DataType::U8, [columns, if sparse { 2 * packed_width } else { packed_width }]),
            ArrayType::new_static(DataType::F8E4M3FN, [rows, packed_width / 8]),
            ArrayType::new_static(DataType::F8E4M3FN, [columns, packed_width / 8]),
            output_type.clone(),
        ];
        if sparse {
            input_types.push(ArrayType::new_static(DataType::U8, [rows, packed_width / 2]));
        }
        if matches!(
            operation,
            GpuOperation::Nvfp4 { tensor_scale: true } | GpuOperation::Nvfp4Sparse { tensor_scale: true },
        ) {
            input_types.push(ArrayType::scalar(DataType::F32));
        }

        let mut parameters = input_types
            .into_iter()
            .map(|r#type| KernelParameter::whole_array(r#type, KernelParameterAccess::ReadOnly).unwrap())
            .collect::<Vec<_>>();
        parameters.push(KernelParameter::whole_array(output_type, KernelParameterAccess::WriteOnly).unwrap());
        let call = KernelCallOperation::new(Grid::empty(), parameters).unwrap();
        KernelDefinition::trace(call, |(references, _)| {
            let (output, inputs) = references.split_last().unwrap();
            let values = inputs.iter().map(ReferenceRead::read).collect::<Result<Vec<_>, _>>()?;
            let result = output.context().bind(KernelOperation::Extension(operation), vec![], &values)?;
            output.write(&result[0])
        })
        .unwrap()
    }

    /// Returns inputs for a kernel from [`definition`] whose products and sums are exact in `F32`. Exchanging rows,
    /// elements, scales or sparse selectors changes the result.
    #[cfg(feature = "xla")]
    fn inputs(operation: GpuOperation, rows: usize, columns: usize, packed_width: usize) -> Vec<Array> {
        let (sparse, tensor_scale) = match operation {
            GpuOperation::Nvfp4 { tensor_scale } => (false, tensor_scale),
            GpuOperation::Nvfp4Sparse { tensor_scale } => (true, tensor_scale),
            _ => unreachable!(),
        };
        let packed = |rows: usize, width: usize, seed: usize| {
            let hash = |row: usize, byte: usize| {
                let row = ((row * seed + 1) as u32).wrapping_mul(0x9e37_79b1);
                ((row ^ ((byte + seed) as u32).wrapping_mul(0x85eb_ca77)) >> 13) as u8
            };
            let values = (0..rows * width).map(|index| hash(index / width, index % width)).collect();
            Array::matrix(rows, width, values).unwrap()
        };
        let scales = |rows: usize, seed: usize, values: [f32; 4]| {
            let width = packed_width / 8;
            let scale = |index: usize| {
                let (row, group) = (index / width, index % width);
                f8e4m3fn::from_f32(values[(row * seed + row / 8 + group * seed + group / 4) % 4]).unwrap()
            };
            Array::matrix(rows, width, (0..rows * width).map(scale).collect()).unwrap()
        };

        let mut inputs = vec![
            packed(rows, packed_width, 3),
            packed(columns, if sparse { 2 * packed_width } else { packed_width }, 7),
            scales(rows, 1, [0.5, -1.0, 2.0, -3.0]),
            scales(columns, 3, [1.0, -0.5, 3.0, -2.0]),
            Array::matrix(rows, columns, (0..rows * columns).map(|index| (index % 5) as f32 - 2.0).collect()).unwrap(),
        ];
        if sparse {
            let width = packed_width / 2;
            let selector = |index: usize| {
                let (row, chunk) = (index / width, index % width);
                [0x4u8, 0x8, 0x9, 0xc, 0xd, 0xe][(row + row / 8 + chunk) % 6]
            };
            inputs.push(Array::matrix(rows, width, (0..rows * width).map(selector).collect()).unwrap());
        }
        if tensor_scale {
            inputs.push(Array::scalar(0.5f32).unwrap());
        }
        inputs
    }

    /// Checks that successive source bytes feed the register from the least significant bits upward.
    fn assert_register(mut value: ValueRef<'_, '_, '_>, shifts: &[i64]) {
        for (position, &bits) in shifts.iter().enumerate().rev() {
            let combined = producer(value);
            assert_eq!(combined.name().as_str(), Ok("arith.ori"));
            let shift = producer(combined.operand_value(1).unwrap());
            assert_eq!(shift.name().as_str(), Ok("arith.shli"));
            assert_eq!(integer_constant(shift.operand_value(1).unwrap()), bits);

            let extended = producer(shift.operand_value(0).unwrap());
            assert_eq!(extended.name().as_str(), Ok("arith.extui"));
            let load = producer(extended.operand_value(0).unwrap());
            assert_eq!(load.name().as_str(), Ok("memref.load"));
            let index = producer(load.operand_value(1).unwrap());
            assert_eq!(index.name().as_str(), Ok("arith.addi"));
            assert_eq!(integer_constant(index.operand_value(1).unwrap()), position as i64);
            value = combined.operand_value(0).unwrap();
        }
        assert_eq!(integer_constant(value), 0);
    }

    #[test]
    fn test_lowering_nvfp4() {
        let mlir_context = Context::new();
        let definition = dense_definition();
        let kernel = definition.verify().unwrap();
        let module = Compiler
            .module(
                &mlir_context,
                &kernel,
                &Target::new(12, 1).unwrap(),
                &Options::default(),
                &KernelSchedule::default(),
            )
            .unwrap();
        assert_eq!(module.verify(), Ok(true));

        let mut instructions = Vec::new();
        let mut epilogue = Vec::new();
        for operation in operations(&module) {
            match operation.name().as_str().unwrap() {
                "llvm.call_intrinsic" => {
                    assert_eq!(operation.string_attribute("intrin").unwrap().string().as_str(), Ok(NVFP4_INTRINSIC));
                    assert_eq!(operation.result_type(0).unwrap().to_string(), "!llvm.struct<(f32, f32, f32, f32)>");
                    instructions.push(
                        operation
                            .operand_values()
                            .map(|value| value.unwrap().r#type().unwrap().to_string())
                            .collect::<Vec<_>>(),
                    );
                }
                "arith.addf" => {
                    let product = producer(operation.operand_value(0).unwrap());
                    let addend = producer(operation.operand_value(1).unwrap());
                    epilogue.push((product.name().to_string(), addend.name().to_string()));
                }
                _ => {}
            }
        }
        assert_eq!(instructions.len(), 1);
        assert_eq!(
            instructions[0],
            [
                "i32", "i32", "i32", "i32", "i32", "i32", "f32", "f32", "f32", "f32", "i32", "i16", "i16", "i32",
                "i16", "i16",
            ]
            .map(str::to_owned),
        );
        assert_eq!(epilogue, vec![("arith.mulf".to_owned(), "memref.load".to_owned()); 4]);
    }

    #[test]
    fn test_lowering_nvfp4_rejects_other_targets() {
        let mlir_context = Context::new();
        let definition = dense_definition();
        let kernel = definition.verify().unwrap();
        let target = Target::new(9, 0).unwrap();
        let result = Compiler.module(&mlir_context, &kernel, &target, &Options::default(), &KernelSchedule::default());
        let Err(Error::Instruction { location, source }) = result else {
            panic!("expected a diagnostic on the NVFP4 operation");
        };
        assert_eq!(location.instruction().index(), 6);
        assert_eq!(location.provenance(), definition.body().instructions()[6].provenance());
        assert!(matches!(
            *source,
            Error::Unsupported { operation: "mosaic_gpu.nvfp4", reason }
                if reason == "native block scaled warp MMA requires compute capability 12.0 or 12.1 and exactly 32 \
                              threads per block",
        ));
    }

    #[test]
    fn test_lowering_nvfp4_nested() {
        let definition = nested::definition(
            &ArrayType::new_static(DataType::U8, [16, 32]),
            &ArrayType::new_static(DataType::U8, [8, 32]),
            &ArrayType::new_static(DataType::F8E4M3FN, [16, 4]),
            &ArrayType::new_static(DataType::F8E4M3FN, [8, 4]),
            &ArrayType::new_static(DataType::F32, [16, 8]),
            &ArrayType::scalar(DataType::F32),
        )
        .unwrap();
        let kernel = definition.verify().unwrap();
        let entry = definition.body().entry_region_ref();
        let products = entry
            .instructions_in_closure()
            .filter_map(|(id, instruction)| {
                if let KernelOperation::Extension(operation) = instruction.operation() {
                    Some((id.region(), operation))
                } else {
                    None
                }
            })
            .collect::<Vec<_>>();
        assert_eq!(products.len(), 1);
        assert_ne!(products[0].0, entry.id());
        assert_eq!(products[0].1, &GpuOperation::Nvfp4 { tensor_scale: true });
        assert_eq!(definition.operation().output_types(), dense_definition().operation().output_types());

        let mlir_context = Context::new();
        let module = Compiler
            .module(
                &mlir_context,
                &kernel,
                &Target::new(12, 1).unwrap(),
                &Options::default(),
                &KernelSchedule::default(),
            )
            .unwrap();

        let mut products = Vec::new();
        for operation in operations(&module) {
            if operation.name().as_str() == Ok("llvm.call_intrinsic") {
                products.push(operation.string_attribute("intrin").unwrap().string().to_string());
            }
        }
        assert_eq!(products, [NVFP4_INTRINSIC]);
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_nvfp4_sparse() {
        let mlir_context = Context::new();
        let definition = definition(GpuOperation::Nvfp4Sparse { tensor_scale: true }, 16, 8, 32);
        let kernel = definition.verify().unwrap();
        let source = Compiler
            .module(
                &mlir_context,
                &kernel,
                &Target::new(12, 1).unwrap(),
                &Options::default(),
                &KernelSchedule::default(),
            )
            .unwrap();
        assert_eq!(source.verify(), Ok(true));

        let mut ordered = Vec::new();
        for operation in operations(&source) {
            if operation.name().as_str() == Ok("llvm.intr.trap") {
                // The trap must fire only when the entire metadata byte differs from every valid selector.
                let guard = operation.parent_operation().unwrap().unwrap();
                assert_eq!(guard.name().as_str(), Ok("scf.if"));
                assert_eq!(
                    operation.parent_block().unwrap().unwrap().parent_region().unwrap(),
                    guard.region(0).unwrap(),
                );
                let mut condition = producer(guard.operand_value(0).unwrap());
                let mut comparisons = Vec::new();
                while condition.name().as_str() == Ok("arith.andi") {
                    comparisons.push(producer(condition.operand_value(1).unwrap()));
                    condition = producer(condition.operand_value(0).unwrap());
                }
                comparisons.push(condition);

                let selector = comparisons[0].operand_value(0).unwrap();
                assert_eq!(producer(selector).name().as_str(), Ok("memref.load"));
                assert_eq!(selector.r#type().unwrap().to_string(), "i8");
                let mut accepted = Vec::new();
                for comparison in comparisons {
                    assert_eq!(comparison.name().as_str(), Ok("arith.cmpi"));
                    assert_eq!(
                        comparison.integer_attribute("predicate").unwrap().signless_value(),
                        arith::IntegerComparisonPredicate::NotEqual as i64,
                    );
                    assert_eq!(comparison.operand_value(0).unwrap(), selector);
                    accepted.push(integer_constant(comparison.operand_value(1).unwrap()));
                }
                accepted.sort_unstable();
                assert_eq!(accepted, [0x4, 0x8, 0x9, 0xc, 0xd, 0xe]);
                ordered.push("trap");
            }
            if operation.name().as_str() == Ok("llvm.call_intrinsic") {
                let intrinsic = operation.string_attribute("intrin").unwrap();
                assert_eq!(intrinsic.string().as_str(), Ok(NVFP4_SPARSE_INTRINSIC));
                assert_eq!(
                    operation
                        .operand_values()
                        .map(|value| value.unwrap().r#type().unwrap().to_string())
                        .collect::<Vec<_>>(),
                    [
                        "i32", "i32", "i32", "i32", "i32", "i32", "i32", "i32", "f32", "f32", "f32", "f32", "i32",
                        "i32", "i32", "i16", "i16", "i32", "i16", "i16",
                    ]
                    .map(str::to_owned),
                );
                assert_eq!(operation.result_type(0).unwrap().to_string(), "!llvm.struct<(f32, f32, f32, f32)>");
                assert_register(operation.operand_value(12).unwrap(), &[0, 4, 8, 12, 16, 20, 24, 28]);
                assert_eq!(integer_constant(operation.operand_value(13).unwrap()), 0);
                ordered.push("sparse");
            }
        }
        assert_eq!(ordered, ["trap", "sparse"]);
    }

    #[test]
    fn test_lowering_nvfp4_multiple_tiles_without_tensor_scale() {
        let mlir_context = Context::new();
        let target = Target::new(12, 1).unwrap();
        for (operation, fragments) in
            [(GpuOperation::Nvfp4 { tensor_scale: false }, 6), (GpuOperation::Nvfp4Sparse { tensor_scale: false }, 8)]
        {
            let definition = definition(operation, 32, 16, 64);
            let kernel = definition.verify().unwrap();
            let module = Compiler
                .module(&mlir_context, &kernel, &target, &Options::default(), &KernelSchedule::default())
                .unwrap();

            let mut products = Vec::new();
            let mut addends = Vec::new();
            for operation in operations(&module) {
                match operation.name().as_str().unwrap() {
                    "llvm.call_intrinsic" => {
                        let chunks = operation.parent_operation().unwrap().unwrap();
                        let tiles = chunks.parent_operation().unwrap().unwrap();
                        products.push((
                            integer_constant(tiles.operand_value(1).unwrap()),
                            integer_constant(chunks.operand_value(1).unwrap()),
                        ));

                        for input in 0..fragments {
                            let fragment = producer(operation.operand_value(input).unwrap());
                            assert_eq!(fragment.name().as_str(), Ok("arith.xori"));
                            assert_register(fragment.operand_value(0).unwrap(), &[0, 8, 16, 24]);
                            let mask = producer(fragment.operand_value(1).unwrap());
                            assert_eq!(mask.name().as_str(), Ok("arith.muli"));
                            assert_eq!(integer_constant(mask.operand_value(1).unwrap()) as u32, 0x8888_8888);
                            let sign = producer(mask.operand_value(0).unwrap());
                            assert_eq!(sign.name().as_str(), Ok("arith.shrui"));
                            assert_eq!(integer_constant(sign.operand_value(1).unwrap()), 7);
                        }

                        let scales = operation.operand_count() - 6;
                        for index in [scales, scales + 3] {
                            let magnitude = producer(operation.operand_value(index).unwrap());
                            assert_eq!(magnitude.name().as_str(), Ok("arith.andi"));
                            assert_register(magnitude.operand_value(0).unwrap(), &[0, 8, 16, 24]);
                            assert_eq!(integer_constant(magnitude.operand_value(1).unwrap()), 0x7f7f_7f7f);
                            assert_eq!(integer_constant(operation.operand_value(index + 1).unwrap()), 0);
                            assert_eq!(integer_constant(operation.operand_value(index + 2).unwrap()), 0);
                        }
                    }
                    "arith.addf" => addends.push(producer(operation.operand_value(0).unwrap()).name().to_string()),
                    _ => {}
                }
            }
            assert_eq!(products, [(4, 2)]);
            assert_eq!(addends, ["scf.for"; 4]);
            assert_serializes(&module);
        }
    }

    #[cfg(feature = "xla")]
    #[test]
    #[ignore = "requires a GPU with compute capability 12.0 or 12.1 and PJRT_PLUGIN_CUDA_13_LIB"]
    fn test_lowering_nvfp4_gpu() {
        let session = gpu_session();
        let binding = gpu_binding(&session, Options::default(), KernelSchedule::default());
        for (rows, columns, packed_width, tensor_scale) in
            [(16, 8, 32, true), (32, 16, 64, true), (16, 8, 32, false), (32, 16, 64, false)]
        {
            for operation in [GpuOperation::Nvfp4 { tensor_scale }, GpuOperation::Nvfp4Sparse { tensor_scale }] {
                let mut inputs = inputs(operation, rows, columns, packed_width);
                let definition = definition(operation, rows, columns, packed_width);
                check_gpu_kernel(&session, &definition, binding.clone(), &inputs, 0.0);

                // The lowering folds the sign of each scale into the packed elements. A negative NaN must survive.
                let mut scales = inputs[2].elements::<f8e4m3fn>().unwrap();
                scales[0] = f8e4m3fn::from_bits(0xff);
                inputs[2] = Array::matrix(rows, packed_width / 8, scales).unwrap();
                check_gpu_kernel(&session, &definition, binding.clone(), &inputs, 0.0);
            }
        }
    }

    #[cfg(feature = "xla")]
    #[test]
    #[ignore = "traps on a GPU with compute capability 12.0 or 12.1, so run it alone with PJRT_PLUGIN_CUDA_13_LIB"]
    fn test_lowering_nvfp4_sparse_invalid_metadata_gpu() {
        let operation = GpuOperation::Nvfp4Sparse { tensor_scale: true };
        let mut inputs = inputs(operation, 16, 8, 32);
        let definition = definition(operation, 16, 8, 32);

        // Both selectors of the first group name the same pair.
        let mut selectors = inputs[5].elements::<u8>().unwrap();
        selectors[0] = 0x5;
        inputs[5] = Array::matrix(16, 16, selectors).unwrap();

        let session = gpu_session();
        let binding = gpu_binding(&session, Options::default(), KernelSchedule::default());
        assert!(is_trap(&try_run_gpu_kernel(&session, &definition, binding, &inputs).unwrap_err()));
    }
}
