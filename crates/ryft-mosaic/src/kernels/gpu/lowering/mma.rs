//! Warp matrix multiplication, Hopper WGMMA lowering and shared memory layouts for native matrix products.
//!
//! This module covers three related pieces. Planning calls its checks to decide whether a product fits the native
//! instruction and how much shared memory its packed inputs need. Emission then calls one of two complete lowerings,
//! and the tensor memory and packing modules reuse its index and descriptor arithmetic.
//!
//!   | Piece                 | Used For                                   | Inputs                                |
//!   | --------------------- | ------------------------------------------ | ------------------------------------- |
//!   | Warp products         | [`Mma::Warp`]                              | Loaded into registers without packing |
//!   | WGMMA products        | [`Mma::Wgmma`] and [`GpuOperation::Wgmma`] | Packed into two shared buffers        |
//!   | Layout and descriptor | WGMMA and tensor memory products           | Any matrix in shared memory           |
//!
//! # Packed Shared Memory Layout
//!
//! For WGMMA, the compiler packs both inputs into shared memory with the contracting dimension `K` varying fastest.
//! The packed rows are the rows of the left-hand side input and the columns of the right-hand side input, which is
//! therefore stored transposed. Memory is divided into atoms of 8 rows that hold 32 bytes per row. The following
//! example packs 16 rows of 2-byte elements with `K = 32`.
//!
//! ```text
//!              K = 0–15              K = 16–31
//!            ┌─────────────────────┬─────────────────────┐
//! rows 0–7   │ atom 0 at byte 0    │ atom 1 at byte 256  │
//!            ├─────────────────────┼─────────────────────┤
//! rows 8–15  │ atom 2 at byte 512  │ atom 3 at byte 768  │
//!            └─────────────────────┴─────────────────────┘
//!
//! one atom     bytes 0–15      bytes 16–31
//!            ┌───────────────┬───────────────┐
//! rows 0–3   │ K = 0–7       │ K = 8–15      │  bit 7 of the byte address is 0
//!            ├───────────────┼───────────────┤
//! rows 4–7   │ K = 8–15      │ K = 0–7       │  bit 7 of the byte address is 1
//!            └───────────────┴───────────────┘
//! ```
//!
//! The lower half of the figure is the 32-byte swizzle. It exchanges the two 16-byte sectors of a row whenever bit 7 of
//! the byte address is set. Aligning the buffers to 256 bytes makes that bit depend only on the row within the atom, so
//! the descriptor can use a zero base offset. The [PTX reference][ptx] defines this layout, the asynchronous groups,
//! and the `F32` accumulator registers owned by each thread.
//!
//! # Matrix Descriptors
//!
//! A native instruction finds a matrix in shared memory through a 64-bit descriptor. The address and all distances are
//! in units of 16 bytes.
//!
//! ```text
//!  63     61 60    47  46  45          32 31 30 29          16 15 14 13           0
//! ┌─────────┬────────┬────┬──────────────┬─────┬──────────────┬─────┬──────────────┐
//! │ swizzle │   0    │ v1 │    stride    │  0  │   leading    │  0  │   address    │
//! └─────────┴────────┴────┴──────────────┴─────┴──────────────┴─────┴──────────────┘
//! ```
//!
//! In the packed layout, the stride is the distance between consecutive groups of 8 rows, which equals `K` for 2-byte
//! elements. Its 14 bits limit `K` to 16,383 elements. The leading dimension stays zero there. Tensor memory products
//! that read a tile without packing it use the leading dimension as a second distance between cells or swizzle groups.
//!
//! Tensor memory products use the same swizzle and encode the starting address in the same 16-byte units. The
//! instruction family determines the high bits of the descriptor. WGMMA writes the swizzle code 3 to bits 62–63 and
//! leaves bit 46 clear. Tensor memory instructions set bit 46 (descriptor version one) and use bits 61–63 for the
//! swizzle, where 6 selects 32 bytes.
//!
//! # Results in Registers
//!
//! Both lowerings accumulate `F32` sums in registers. Each warp divides its output into tiles of 16 rows and 8 columns,
//! and every thread owns four elements of a tile, namely a pair of adjacent columns in two rows that are 8 apart. The
//! entries below are thread indices within the warp.
//!
//! ```text
//! column            0   1   2   3   4   5   6   7
//! rows 0 and 8      0   0   1   1   2   2   3   3
//! rows 1 and 9      4   4   5   5   6   6   7   7
//!   ⋮
//! rows 7 and 15    28  28  29  29  30  30  31  31
//! ```
//!
//! A warp product computes one such tile at a time. A WGMMA product computes 64 rows at once. Each of the four warps
//! owns 16 consecutive rows across all `N` columns, so each thread holds `N / 2` accumulator registers.
//!
//! [`Mma::Warp`]: crate::kernels::gpu::Mma::Warp
//! [`Mma::Wgmma`]: crate::kernels::gpu::Mma::Wgmma
//! [`GpuOperation::Wgmma`]: crate::kernels::gpu::operations::GpuOperation::Wgmma
//! [ptx]: https://docs.nvidia.com/cuda/parallel-thread-execution/#asynchronous-warpgroup-level-matrix-instructions

use ryft_core::{
    ArrayReferenceTransform, ArraySliceAxis, ArrayType, DataType, DotOperation, Operation as CoreOperation,
    ScaledDotOperation,
};
use ryft_mlir::dialects::{arith, llvm, memref, nvvm, scf};
use ryft_mlir::{Attribute, Block, DetachedBlock, Operation as MlirOperation, Type, Value};

use crate::kernels::gpu::lowering::{Buffer, KernelValue, Lowering, append, shape};
use crate::kernels::gpu::synchronization::SynchronizationEvent;
use crate::kernels::gpu::{Error, Target, WGMMA_GROUP_WIDTH};

/// Largest representable stride in 16-byte units in the 14-bit field of a shared memory matrix descriptor.
pub(super) const MAX_DESCRIPTOR_STRIDE: usize = (1 << 14) - 1;

/// Checks that `mma.sync` can compute a portable product, which planning requires before it selects
/// [`Lowering::warp_matmul`] under [`Mma::Warp`](crate::kernels::gpu::Mma::Warp).
///
/// The instruction consumes complete register fragments, so the block must consist of whole warps, `M` and `K` must be
/// positive multiples of 16 and `N` a positive multiple of 8. Both inputs must be `BF16`, with ordinary matrix
/// multiplication dimensions, default precision and explicit `F32` accumulation. The threads load their fragments
/// directly from the input arrays, so no shared packing buffers are needed.
pub(super) fn validate_warp(
    target: &Target,
    operation: &DotOperation,
    inputs: &[ArrayType],
    output: &ArrayType,
) -> Result<(), Error> {
    let left = shape(&inputs[0])?;
    let right = shape(&inputs[1])?;
    if !target.threads_per_block().is_multiple_of(32)
        || operation.dimensions() != DotOperation::matmul().dimensions()
        || !operation.precision().is_default()
        || operation.accumulation_type() != Some(DataType::F32)
        || inputs.iter().any(|input| input.data_type() != DataType::BF16)
        || !matches!(left.as_slice(), [m, k] if *m > 0 && *k > 0 && m.is_multiple_of(16) && k.is_multiple_of(16))
        || !matches!(right.as_slice(), [_, n] if *n > 0 && n.is_multiple_of(8))
        || operation.infer_output_types(inputs, &[])?.as_slice() != std::slice::from_ref(output)
    {
        return Err(Error::Unsupported {
            operation: operation.name(),
            reason: "`mma.sync` requires whole warps and ordinary `BF16` matmul with explicit `F32` accumulation \
                     and positive M, N and K divisible by 16, 8 and 16 respectively"
                .to_owned(),
        });
    }
    Ok(())
}

impl<'c, 't> Lowering<'c, 't> {
    /// Loads two `BF16` elements and packs them into one 32-bit input register of `mma.sync`.
    ///
    /// The element at flat index `first` occupies the low half of the register and the element at `first + stride` the
    /// high half. The two elements must be adjacent along the contracting dimension. The stride is therefore one for
    /// the left-hand side input and the number of columns for the right-hand side input.
    fn warp_pair(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        buffer: &Buffer<'c, 't>,
        first: KernelValue<'c, 't>,
        stride: KernelValue<'c, 't>,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let second = append(block, arith::addi(first, stride, self.location)?)?;
        let mut load = |index| {
            let value = self.load(block, buffer, index)?;
            let bits =
                append(block, arith::bitcast(value, self.mlir_context.signless_integer_type(16), self.location)?)?;
            append(block, arith::extui(bits, self.mlir_context.signless_integer_type(32), self.location)?)
        };
        let low = load(first)?;
        let high = load(second)?;
        let shift = self.integer(block, 32, 16)?;
        let high = append(block, arith::shli(high, shift, self.location)?)?;
        append(block, arith::ori(low, high, self.location)?)
    }

    /// Emits a `BF16` matrix product that accumulates in `F32` registers, one 16-by-8 output tile per warp at a time.
    ///
    /// The tiles are dealt to the warps in turn. For each tile, a warp loops over the contraction 16 elements at a time
    /// and adds each partial product to four `F32` registers per thread. The [module documentation](self) shows which
    /// output elements those registers hold. The left-hand side fragment follows the same thread layout, with the
    /// contraction in place of the columns, and has 16 instead of 8 of them. The right-hand side fragment exchanges the
    /// two axes, so each group of four threads reads one output column.
    ///
    /// When `sum` is present, the function adds its elements to the finished product before storing the result in
    /// `output`. This lets an addition consume a deferred product without materializing it. A final block barrier
    /// publishes `output`. The caller must have validated the product with [`validate_warp`].
    pub(super) fn warp_matmul(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        inputs: &[Buffer<'c, 't>],
        sum: Option<&Buffer<'c, 't>>,
        output: &Buffer<'c, 't>,
    ) -> Result<(), Error> {
        let location = self.location;
        let left = shape(&inputs[0].r#type)?;
        let columns = shape(&inputs[1].r#type)?[1];
        let width = self.index(block, 32)?;
        let warp = append(block, arith::divui(self.thread, width, location)?)?;
        let warps = append(block, arith::divui(self.threads, width, location)?)?;
        let lane = append(block, arith::remui(self.thread, width, location)?)?;
        let four = self.index(block, 4)?;
        let group = append(block, arith::divui(lane, four, location)?)?;
        let pair = append(block, arith::remui(lane, four, location)?)?;
        let two = self.index(block, 2)?;
        let pair = append(block, arith::muli(pair, two, location)?)?;

        self.strided(block, warp, (left[0] / 16) * (columns / 8), warps, |lowering, body, tile| {
            let tiles = lowering.index(body, columns / 8)?;
            let rows = append(body, arith::divui(tile, tiles, location)?)?;
            let cols = append(body, arith::remui(tile, tiles, location)?)?;
            let eight = lowering.index(body, 8)?;
            let step = lowering.index(body, 16)?;
            let row = lowering.row_major_index(body, rows, step, group)?;
            let column = lowering.row_major_index(body, cols, eight, group)?;
            let result_column = lowering.row_major_index(body, cols, eight, pair)?;
            let stride = lowering.index(body, columns)?;
            let lower = lowering.index(body, 0)?;
            let upper = lowering.index(body, left[1])?;
            let context = lowering.mlir_context;
            let float = context.float32_type();
            let zero = lowering.literal(body, DataType::F32, 0)?;
            let mut arguments = vec![(context.index_type().as_ref(), location)];
            arguments.extend([(float.as_ref(), location); 4]);
            let mut reduction = context.block(&arguments);
            let k = reduction.argument(0)?.as_ref();
            let k = append(&mut reduction, arith::addi(k, pair, location)?)?;
            let high = append(&mut reduction, arith::addi(k, eight, location)?)?;
            let bottom = append(&mut reduction, arith::addi(row, eight, location)?)?;
            let one = lowering.index(&mut reduction, 1)?;
            let mut registers = Vec::with_capacity(10);

            // Pack consecutive BF16 values along K in PTX m16n8k16 row.col register order.
            for offset in [k, high] {
                for r in [row, bottom] {
                    let start = lowering.row_major_index(&mut reduction, r, upper, offset)?;
                    registers.push(lowering.warp_pair(&mut reduction, &inputs[0], start, one)?);
                }
            }
            for offset in [k, high] {
                let start = lowering.row_major_index(&mut reduction, offset, stride, column)?;
                registers.push(lowering.warp_pair(&mut reduction, &inputs[1], start, stride)?);
            }
            for index in 1..=4 {
                registers.push(reduction.argument(index)?.as_ref());
            }

            let result = append(
                &mut reduction,
                llvm::call_intrinsic(
                    &registers,
                    &[],
                    Some(context.llvm_literal_struct_type(&[float; 4], false)?.as_ref()),
                    context.string_attribute("llvm.nvvm.mma.m16n8k16.row.col.bf16").as_ref(),
                    None,
                    None,
                    None,
                    None,
                    None,
                    location,
                )?,
            )?;
            let mut sums = Vec::with_capacity(4);
            for index in 0..4 {
                let position = context.dense_i64_array_attribute(&[index])?;
                sums.push(append(
                    &mut reduction,
                    llvm::extract_value(result, float.as_ref(), position.as_ref(), location)?,
                )?);
            }
            reduction.append_operation(scf::r#yield(&sums, location)?)?;
            let result = body.append_operation(scf::r#for(
                lower,
                upper,
                step,
                &[zero; 4],
                false,
                reduction.try_into()?,
                location,
            )?)?;

            for index in 0..4 {
                let dr = lowering.index(body, (index / 2) * 8)?;
                let dc = lowering.index(body, index % 2)?;
                let r = append(body, arith::addi(row, dr, location)?)?;
                let c = append(body, arith::addi(result_column, dc, location)?)?;
                let address = lowering.row_major_index(body, r, stride, c)?;

                // A deferred dot feeds exactly one addition. Add after the contraction so the existing sum
                // does not change the rounding of the product.
                let mut value = result.result(index)?.as_ref();
                if let Some(sum) = sum {
                    let previous = lowering.load(body, sum, address)?;
                    value = append(body, arith::addf(previous, value, location)?)?;
                }
                lowering.store(body, output, address, value)?;
            }
            Ok(())
        })?;

        self.barrier(block)
    }
}

/// Checks that WGMMA can compute a matrix product and returns the types of its two flat shared packing buffers, with
/// `64 * K` elements for the left-hand side input and `K * N` for the right-hand side input.
///
/// Planning calls this function for portable products under [`Mma::Wgmma`](crate::kernels::gpu::Mma::Wgmma) and for the
/// explicit [`GpuOperation::Wgmma`](crate::kernels::gpu::operations::GpuOperation::Wgmma) operation. It accepts `F16`
/// or `BF16` inputs of equal type, `M = 64`, `N` divisible by 8 in `[8, 256]` and `K` divisible by 16 in `[16, 16368]`,
/// where [`MAX_DESCRIPTOR_STRIDE`] sets the last bound. The operation must explicitly request `F32` accumulation. The
/// caller must provide one complete 128-thread warpgroup and align both allocations to 256 bytes.
pub(super) fn requirements(
    operation: &DotOperation,
    inputs: &[ArrayType],
    output: &ArrayType,
) -> Result<[ArrayType; 2], Error> {
    if operation.dimensions() != DotOperation::matmul().dimensions()
        || !operation.precision().is_default()
        || operation.accumulation_type() != Some(DataType::F32)
        || !matches!(inputs[0].data_type(), DataType::F16 | DataType::BF16)
        || inputs[0].data_type() != inputs[1].data_type()
    {
        return Err(Error::Unsupported {
            operation: operation.name(),
            reason: "`wgmma` requires ordinary `F16` or `BF16` matmul with explicit `F32` accumulation".to_owned(),
        });
    }

    if operation.infer_output_types(inputs, &[])?.as_slice() != std::slice::from_ref(output) {
        return Err(Error::Unsupported {
            operation: operation.name(),
            reason: "`wgmma` output type differs from canonical `dot` inference".to_owned(),
        });
    }

    let left = shape(&inputs[0])?;
    let right = shape(&inputs[1])?;
    if left.len() != 2
        || right.len() != 2
        || left[0] != 64
        || right[0] != left[1]
        || left[1] == 0
        || left[1] % WGMMA_GROUP_WIDTH != 0
        || right[1] == 0
        || right[1] > 256
        || right[1] % 8 != 0
    {
        return Err(Error::Unsupported {
            operation: operation.name(),
            reason: "`wgmma` requires `M = 64`, `N` divisible by 8 in [8, 256], and positive `K` divisible by 16"
                .to_owned(),
        });
    }

    // Eight rows of `F16` or `BF16` occupy `16 * K` bytes, so the encoded stride is exactly `K`.
    if left[1] > MAX_DESCRIPTOR_STRIDE {
        return Err(Error::Unsupported {
            operation: operation.name(),
            reason: "`wgmma` shared memory stride exceeds the descriptor encoding".to_owned(),
        });
    }

    Ok([
        ArrayType::new_static(inputs[0].data_type(), [64 * left[1]]),
        ArrayType::new_static(inputs[1].data_type(), [left[1] * right[1]]),
    ])
}

/// Checks that WGMMA can compute a scaled matrix product and returns the same packing buffers as [`requirements`].
///
/// The matrices and scales must be `BF16` with explicit `F32` accumulation. Packing into shared memory expands the
/// scales and rounds each scaled input to `BF16`, so the scales need no packing buffer of their own.
pub(super) fn scaled_requirements(
    operation: &ScaledDotOperation,
    inputs: &[ArrayType],
    output: &ArrayType,
) -> Result<[ArrayType; 2], Error> {
    if operation.dimensions() != DotOperation::matmul().dimensions()
        || operation.accumulation_type() != DataType::F32
        || inputs.iter().any(|input| input.data_type() != DataType::BF16)
    {
        return Err(Error::Unsupported {
            operation: operation.name(),
            reason: "`wgmma` scaled dot requires ordinary `BF16` matrices and scales with `F32` accumulation"
                .to_owned(),
        });
    }

    if operation.infer_output_types(inputs, &[])?.as_slice() != std::slice::from_ref(output) {
        return Err(Error::Unsupported {
            operation: operation.name(),
            reason: "`wgmma` output type differs from canonical `scaled_dot` inference".to_owned(),
        });
    }

    requirements(&DotOperation::matmul().with_accumulation_type(DataType::F32), &inputs[..2], output)
}

impl<'c, 't> Lowering<'c, 't> {
    /// Emits a complete WGMMA product with `M = 64` and an `F32` result.
    ///
    /// The function packs the inputs into the shared buffers sized by [`requirements`], issues one WGMMA group for each
    /// 16 elements of the contraction, waits for all of them and stores the accumulator registers in `output`. A final
    /// block barrier publishes the result. Each optional `BF16` scale is expanded along its input's contracting
    /// dimension during packing.
    ///
    /// A group is one asynchronous instruction followed by its commit. All 128 threads issue it together, and the
    /// groups finish in the order of their commits. The number of stages, [`Lowering::mma_stages`], bounds how many
    /// committed groups can be outstanding. The following example has two stages and `K = 64`.
    ///
    /// ```text
    /// group 0   issue   commit
    /// group 1   issue   commit   wait(1)   group 0 has finished
    /// group 2   issue   commit   wait(1)   group 1 has finished
    /// group 3   issue   commit
    ///                            wait(0)   groups 2 and 3 have finished
    /// ```
    ///
    /// The accumulator passes from each issue to the next, and the threads can read it only after the last wait.
    /// The function records every fence, issue, commit and wait as a [`SynchronizationEvent`] so that the simulated
    /// protocol matches the emitted instructions.
    pub(super) fn wgmma(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        inputs: &[Buffer<'c, 't>],
        output: &Buffer<'c, 't>,
        scales: [Option<&Buffer<'c, 't>>; 2],
    ) -> Result<(), Error> {
        let scratch = &self.instruction_scratch[&self.current_instruction.unwrap()];
        let scratch = [scratch[0], scratch[1]];
        let shapes = [shape(&inputs[0].r#type)?, shape(&inputs[1].r#type)?];
        let contraction = shapes[0][1];
        let columns = shapes[1][1];

        self.wgmma_pack(block, inputs, &shapes, scratch, scales)?;
        self.fence_async_shared(block)?;
        self.record_uniform_synchronization(SynchronizationEvent::AsyncProxyFence)?;
        self.barrier(block)?;

        // PTX 8.8 section 9.7.15.5.1.2.2 puts the stride in bits 32–45 and the 32-byte swizzle code of 3 in bits 62–63.
        let fields = ((contraction as u64) << 32) | (3 << 62);
        let descriptors =
            [self.mma_descriptor(block, scratch[0], fields)?, self.mma_descriptor(block, scratch[1], fields)?];
        let input_type = match inputs[0].r#type.data_type() {
            DataType::F16 => nvvm::WgmmaType::F16,
            DataType::BF16 => nvvm::WgmmaType::Bf16,
            _ => unreachable!(),
        };

        let float = self.mlir_context.float32_type();
        let accumulator_type = self.mlir_context.llvm_literal_struct_type(&vec![float; columns / 2], false)?;
        let mut accumulator = append(block, llvm::undef(accumulator_type, self.location)?)?;
        let zero = append(block, arith::constant(self.mlir_context.float_attribute(float, 0.0), self.location)?)?;
        for register in 0..columns / 2 {
            accumulator = append(
                block,
                llvm::insert_value(
                    accumulator,
                    zero,
                    accumulator_type.as_ref(),
                    self.mlir_context.dense_i64_array_attribute(&[register as i64])?.as_ref(),
                    self.location,
                )?,
            )?;
        }

        block.append_operation(nvvm::wgmma_fence_aligned(&[], &[], &[], false, self.location)?)?;
        self.record_uniform_synchronization(SynchronizationEvent::WgmmaFence { accumulator: output.owner })?;

        let attributes = [
            (
                "shape",
                self.mlir_context
                    .nvvm_mma_shape_attribute(nvvm::MmaShape { m: 64, n: columns as i32, k: WGMMA_GROUP_WIDTH as i32 })?
                    .as_ref(),
            ),
            ("typeA", self.mlir_context.nvvm_wgmma_type_attribute(input_type)?.as_ref()),
            ("typeB", self.mlir_context.nvvm_wgmma_type_attribute(input_type)?.as_ref()),
            ("typeD", self.mlir_context.nvvm_wgmma_type_attribute(nvvm::WgmmaType::F32)?.as_ref()),
            ("scaleD", self.mlir_context.nvvm_wgmma_scale_out_attribute(nvvm::WgmmaScaleOut::One)?.as_ref()),
            ("scaleA", self.mlir_context.nvvm_wgmma_scale_in_attribute(nvvm::WgmmaScaleIn::One)?.as_ref()),
            ("scaleB", self.mlir_context.nvvm_wgmma_scale_in_attribute(nvvm::WgmmaScaleIn::One)?.as_ref()),
            ("layoutA", self.mlir_context.nvvm_mma_layout_attribute(nvvm::MmaLayout::Row)?.as_ref()),
            ("layoutB", self.mlir_context.nvvm_mma_layout_attribute(nvvm::MmaLayout::Col)?.as_ref()),
        ];

        let groups = contraction / WGMMA_GROUP_WIDTH;
        for group in 0..groups {
            // Consecutive `K` atoms are 256 bytes apart. The descriptor encodes addresses in units of 16 bytes.
            let offset = self.integer(block, 64, (group * 16) as u64)?;
            let left = append(block, arith::addi(descriptors[0], offset, self.location)?)?;
            let right = append(block, arith::addi(descriptors[1], offset, self.location)?)?;
            accumulator = append(
                block,
                nvvm::wgmma_mma_async(
                    &[accumulator, left, right],
                    &[accumulator_type.as_ref()],
                    &attributes,
                    false,
                    self.location,
                )?,
            )?;

            let reduction = ArraySliceAxis::new(group * WGMMA_GROUP_WIDTH, WGMMA_GROUP_WIDTH, 1);
            self.record_uniform_synchronization(SynchronizationEvent::WgmmaIssue {
                accumulator: output.owner,
                left: (
                    inputs[0].owner,
                    ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(0, 64, 1), reduction] },
                ),
                right: (
                    inputs[1].owner,
                    ArrayReferenceTransform::Slice { axes: vec![reduction, ArraySliceAxis::new(0, columns, 1)] },
                ),
            })?;

            block.append_operation(nvvm::wgmma_commit_group_sync_aligned(&[], &[], &[], false, self.location)?)?;
            self.record_uniform_synchronization(SynchronizationEvent::WgmmaCommit)?;

            // Make room for the next commit within the selected depth, even when it is the maximum of eight.
            if group + 1 >= self.mma_stages && group + 1 < groups {
                self.wgmma_wait(block, self.mma_stages - 1)?;
            }
        }

        self.wgmma_wait(block, 0)?;

        // In each 16-row warp tile a thread owns adjacent pairs in two rows eight apart. This follows PTX 8.8 section
        // 9.7.15.5.1.1.1 and LLVM's `NVGPUToNVVM.cpp` at `979b722373384babff6ea2befe17c5c1c93b64bd`.
        let warp_size = self.index(block, 32)?;
        let four = self.index(block, 4)?;
        let sixteen = self.index(block, 16)?;
        let two = self.index(block, 2)?;
        let warp = append(block, arith::divui(self.thread, warp_size, self.location)?)?;
        let lane = append(block, arith::remui(self.thread, warp_size, self.location)?)?;
        let lane_row = append(block, arith::divui(lane, four, self.location)?)?;
        let warp_row = append(block, arith::muli(warp, sixteen, self.location)?)?;
        let row_base = append(block, arith::addi(warp_row, lane_row, self.location)?)?;
        let lane_column = append(block, arith::remui(lane, four, self.location)?)?;
        let column_base = append(block, arith::muli(lane_column, two, self.location)?)?;
        let width = self.index(block, columns)?;
        for register in 0..columns / 2 {
            let row_offset = self.index(block, (register / 2 % 2) * 8)?;
            let column_offset = self.index(block, (register / 4) * 8 + register % 2)?;
            let row = append(block, arith::addi(row_base, row_offset, self.location)?)?;
            let column = append(block, arith::addi(column_base, column_offset, self.location)?)?;
            let index = self.row_major_index(block, row, width, column)?;
            let value = append(
                block,
                llvm::extract_value(
                    accumulator,
                    float.as_ref(),
                    self.mlir_context.dense_i64_array_attribute(&[register as i64])?.as_ref(),
                    self.location,
                )?,
            )?;
            self.store(block, output, index, value)?;
        }

        self.barrier(block)
    }

    /// Returns the flat index `row * stride + column` of an element in a row-major matrix, where `stride` is the number
    /// of elements between the starts of consecutive rows.
    pub(super) fn row_major_index(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        row: KernelValue<'c, 't>,
        stride: KernelValue<'c, 't>,
        column: KernelValue<'c, 't>,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let start = append(block, arith::muli(row, stride, self.location)?)?;
        append(block, arith::addi(start, column, self.location)?)
    }

    /// Returns the position of an element in the packed layout with 8-row atoms, 32 bytes per row and the native
    /// 32-byte swizzle, as shown in the [module documentation](self).
    ///
    /// The result counts elements from the start of the packed matrix. It is valid only if the matrix starts at a
    /// multiple of 256 bytes, because the swizzle depends on bit 7 of the byte address.
    ///
    /// # Parameters
    ///
    ///   - `major`: Index along the dimension that is not contracted, i.e., the row of a left-hand side input or the
    ///     column of a right-hand side input.
    ///   - `reduction`: Index along the contracting dimension.
    ///   - `contraction`: Extent of the contracting dimension in elements. Each row must fill whole 32-byte groups.
    ///   - `element_bytes`: Size of an element in bytes. Callers that move packed bytes pass one and count the other
    ///     arguments in bytes.
    pub(super) fn mma_swizzled_index(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        major: KernelValue<'c, 't>,
        reduction: KernelValue<'c, 't>,
        contraction: usize,
        element_bytes: usize,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let eight = self.index(block, 8)?;
        let row_elements = self.index(block, 32 / element_bytes)?;
        let atom_elements = self.index(block, 256 / element_bytes)?;
        let reduction_atoms = self.index(block, contraction / (32 / element_bytes))?;
        let major_atom = append(block, arith::divui(major, eight, self.location)?)?;
        let reduction_atom = append(block, arith::divui(reduction, row_elements, self.location)?)?;
        let atom = self.row_major_index(block, major_atom, reduction_atoms, reduction_atom)?;
        let atom_start = append(block, arith::muli(atom, atom_elements, self.location)?)?;
        let atom_row = append(block, arith::remui(major, eight, self.location)?)?;
        let atom_column = append(block, arith::remui(reduction, row_elements, self.location)?)?;
        let local = self.row_major_index(block, atom_row, row_elements, atom_column)?;
        let packed = append(block, arith::addi(atom_start, local, self.location)?)?;

        // XOR the 16-byte sector with bit 7 of the byte address.
        let group_elements = self.index(block, 128 / element_bytes)?;
        let sector_elements = self.index(block, 16 / element_bytes)?;
        let two = self.index(block, 2)?;
        let group = append(block, arith::divui(packed, group_elements, self.location)?)?;
        let parity = append(block, arith::remui(group, two, self.location)?)?;
        let bits = append(block, arith::muli(parity, sector_elements, self.location)?)?;
        append(block, arith::xori(packed, bits, self.location)?)
    }

    /// Builds the descriptor of a matrix that starts at the beginning of an aligned shared memory buffer. See
    /// [`Self::mma_descriptor_at`] for `fields`.
    pub(super) fn mma_descriptor(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        buffer: KernelValue<'c, 't>,
        fields: u64,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let pointer = self.shared_address(block, buffer)?;
        self.mma_descriptor_at(block, pointer, fields)
    }

    /// Builds a 64-bit matrix descriptor from a shared memory byte address and the constant `fields`.
    ///
    /// Bits 4 through 17 of the byte address encode the tile's starting position in units of 16 bytes and become the
    /// low 14 bits of the descriptor. The caller supplies the strides, version and swizzle in `fields` and must leave
    /// those low bits clear. To advance the start of the matrix, callers add the distance in units of 16 bytes to the
    /// descriptor.
    pub(super) fn mma_descriptor_at(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        pointer: KernelValue<'c, 't>,
        fields: u64,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let mask = self.integer(block, 64, 0x3ffff)?;
        let shift = self.integer(block, 64, 4)?;
        let address = append(block, arith::andi(pointer, mask, self.location)?)?;
        let address = append(block, arith::shrui(address, shift, self.location)?)?;
        let fields = self.integer(block, 64, fields)?;
        append(block, arith::ori(address, fields, self.location)?)
    }

    /// Packs both WGMMA inputs into `scratch` with the contracting dimension varying fastest and multiplies them by any
    /// scales. Transposing the right-hand side input makes the descriptor stride advance by eight columns there and by
    /// eight rows on the left-hand side.
    ///
    /// The threads of the block divide the elements. The caller must fence the writes for the asynchronous proxy and
    /// issue a block barrier before any thread issues a product.
    fn wgmma_pack(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        inputs: &[Buffer<'c, 't>],
        shapes: &[Vec<usize>; 2],
        scratch: [KernelValue<'c, 't>; 2],
        scales: [Option<&Buffer<'c, 't>>; 2],
    ) -> Result<(), Error> {
        let contraction = shapes[0][1];
        for (operand, source) in inputs.iter().enumerate() {
            let scratch = scratch[operand];
            let dimensions = &shapes[operand];
            self.distributed(block, dimensions.iter().product(), |lowering, body, index| {
                let width = lowering.index(body, dimensions[1])?;
                let row = append(body, arith::divui(index, width, lowering.location)?)?;
                let column = append(body, arith::remui(index, width, lowering.location)?)?;
                let (major, reduction) = if operand == 0 { (row, column) } else { (column, row) };
                let swizzled = lowering.mma_swizzled_index(body, major, reduction, contraction, 2)?;

                let mut value = lowering.load(body, source, index)?;
                if let Some(scale) = scales[operand] {
                    let scale_shape = shape(&scale.r#type)?;
                    let scale_width = lowering.index(body, scale_shape[1])?;
                    let block_size = contraction / scale_shape[if operand == 0 { 1 } else { 0 }];
                    let block_size = lowering.index(body, block_size)?;
                    let (scale_row, scale_column) = if operand == 0 {
                        (row, append(body, arith::divui(column, block_size, lowering.location)?)?)
                    } else {
                        (append(body, arith::divui(row, block_size, lowering.location)?)?, column)
                    };
                    let scale_index = lowering.row_major_index(body, scale_row, scale_width, scale_column)?;
                    let scale_value = lowering.load(body, scale, scale_index)?;

                    // Multiply in `F32` and round the scaled input to `BF16` before the matrix multiply.
                    let float = lowering.mlir_context.float32_type();
                    let element = append(body, arith::extf(value, float, lowering.location)?)?;
                    let scale_value = append(body, arith::extf(scale_value, float, lowering.location)?)?;
                    let product = append(body, arith::mulf(element, scale_value, lowering.location)?)?;
                    value = append(
                        body,
                        arith::truncf(product, lowering.mlir_context.bfloat16_type(), lowering.location)?,
                    )?;
                }

                body.append_operation(memref::store(value, scratch, &[swizzled], false, None, lowering.location)?)?;

                Ok(())
            })?;
        }

        Ok(())
    }

    /// Waits until at most `remaining` previously committed WGMMA groups remain outstanding and records the wait. Zero
    /// drains all groups, after which the threads can read the accumulator registers.
    fn wgmma_wait(&mut self, block: &mut DetachedBlock<'c, 't>, remaining: usize) -> Result<(), Error> {
        block.append_operation(nvvm::wgmma_wait_group_sync_aligned(
            &[],
            &[],
            &[(
                "group",
                self.mlir_context
                    .integer_attribute(self.mlir_context.signless_integer_type(64), remaining as i64)
                    .as_ref(),
            )],
            false,
            self.location,
        )?)?;
        self.record_uniform_synchronization(SynchronizationEvent::WgmmaWait { remaining })
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use pretty_assertions::assert_eq;

    use ryft_core::{ArrayIrOperation, ArrayOperation, Context as CoreContext, ReferenceRead, ReferenceWrite};
    use ryft_kernels::{
        Grid, KernelCallOperation, KernelDefinition, KernelOperation, KernelParameter, KernelParameterAccess,
        KernelSchedule,
    };
    use ryft_mlir::{BlockArgumentRef, Context, IntegerAttributeRef, Operation, Value, ValueRef};

    use crate::kernels::gpu::lowering::module;
    use crate::kernels::gpu::lowering::tests::{assert_serializes, integer_constant, producer};
    use crate::kernels::gpu::operations::GpuOperation;
    use crate::kernels::gpu::tests::{named_operations, operations};
    use crate::kernels::gpu::{Compiler, Mma, Options, Target};

    use super::*;

    /// Stages the same matrix product through either the native extension or the portable operation.
    fn definition(
        operation: KernelOperation<GpuOperation>,
        data_type: DataType,
        contraction: usize,
        columns: usize,
    ) -> KernelDefinition<GpuOperation> {
        let left = ArrayType::new_static(data_type, [64, contraction]);
        let right = ArrayType::new_static(data_type, [contraction, columns]);
        let output = ArrayType::new_static(DataType::F32, [64, columns]);
        let parameters = vec![
            KernelParameter::whole_array(left, KernelParameterAccess::ReadOnly).unwrap(),
            KernelParameter::whole_array(right, KernelParameterAccess::ReadOnly).unwrap(),
            KernelParameter::whole_array(output, KernelParameterAccess::WriteOnly).unwrap(),
        ];
        let call = KernelCallOperation::new(Grid::empty(), parameters).unwrap();
        KernelDefinition::trace(call, |(references, _)| {
            let inputs = [references[0].read()?, references[1].read()?];
            let result = references[0].context().bind(operation, vec![], &inputs)?;
            references[2].write(&result[0])
        })
        .unwrap()
    }

    /// Evaluates a flat address for a given loop iteration and thread in the launch block.
    fn index_at(value: ValueRef<'_, '_, '_>, iteration: usize, thread: usize) -> usize {
        if let Some(variable) = value.cast::<BlockArgumentRef>() {
            return match variable.argument_index() {
                0 => iteration,
                3 => thread,
                index => panic!("unexpected block argument {index}"),
            };
        }

        let operation = producer(value);
        if operation.name().as_str() == Ok("arith.constant") {
            return integer_constant(value) as usize;
        }

        let left = index_at(operation.operand_value(0).unwrap(), iteration, thread);
        let right = index_at(operation.operand_value(1).unwrap(), iteration, thread);
        match operation.name().as_str().unwrap() {
            "arith.addi" => left + right,
            "arith.muli" => left * right,
            "arith.divui" => left / right,
            "arith.remui" => left % right,
            "arith.xori" => left ^ right,
            _ => panic!("unexpected address calculation {operation}"),
        }
    }

    #[test]
    fn test_validate_warp() {
        let target = Target::new(10, 0).unwrap();
        let dot = DotOperation::matmul().with_accumulation_type(DataType::F32);
        for (threads, rows, columns, contraction) in [(48, 16, 8, 16), (32, 8, 8, 16), (32, 16, 4, 16), (32, 16, 8, 8)]
        {
            let target = target.clone().with_threads_per_block(threads).unwrap();
            let inputs = [
                ArrayType::new_static(DataType::BF16, [rows, contraction]),
                ArrayType::new_static(DataType::BF16, [contraction, columns]),
            ];
            let output = ArrayType::new_static(DataType::F32, [rows, columns]);
            assert!(matches!(validate_warp(&target, &dot, &inputs, &output), Err(Error::Unsupported { .. })));
        }
    }

    #[test]
    fn test_lowering_warp_matmul() {
        let dot = DotOperation::matmul().with_accumulation_type(DataType::F32);
        let operation = KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Dot(dot)));
        let definition = definition(operation, DataType::BF16, 32, 24);
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap().with_threads_per_block(160).unwrap();
        let options = Options::default().with_mma(Mma::Warp);
        let context = Context::new();
        let module = Compiler.module(&context, &kernel, &target, &options, &KernelSchedule::default()).unwrap();
        let [mma] = named_operations(&module, "llvm.call_intrinsic");
        assert_eq!(
            mma.string_attribute("intrin").unwrap().string().as_str(),
            Ok("llvm.nvvm.mma.m16n8k16.row.col.bf16")
        );
        assert_eq!(mma.operand_count(), 10);
        assert_eq!(mma.result_type(0).unwrap().to_string(), "!llvm.struct<(f32, f32, f32, f32)>");

        // Warp one visits fragments 1, 6 and 11. Lane 11 writes the last column pair of rows 2 and 10.
        let mut stores = Vec::new();
        for operation in operations(&module) {
            if operation.name().as_str() == Ok("memref.store")
                && producer(operation.operand_value(0).unwrap()).name().as_str() == Ok("scf.for")
            {
                stores.push(index_at(operation.operand_value(2).unwrap(), 11, 43));
            }
        }
        assert_eq!(stores, [50 * 24 + 22, 50 * 24 + 23, 58 * 24 + 22, 58 * 24 + 23]);
        assert_serializes(&module);
    }

    #[test]
    fn test_requirements() {
        let operation = DotOperation::matmul().with_accumulation_type(DataType::F32);
        for data_type in [DataType::F16, DataType::BF16] {
            let inputs = [ArrayType::new_static(data_type, [64, 32]), ArrayType::new_static(data_type, [32, 24])];
            let output = ArrayType::new_static(DataType::F32, [64, 24]);
            assert_eq!(
                requirements(&operation, &inputs, &output).unwrap(),
                [ArrayType::new_static(data_type, [2048]), ArrayType::new_static(data_type, [768])],
            );
        }
    }

    #[test]
    fn test_requirements_rejects_incompatible_contracts() {
        let inputs = [ArrayType::new_static(DataType::BF16, [64, 16]), ArrayType::new_static(DataType::BF16, [16, 8])];
        let output = ArrayType::new_static(DataType::BF16, [64, 8]);
        assert!(matches!(
            requirements(&DotOperation::matmul(), &inputs, &output),
            Err(Error::Unsupported { operation: "dot", reason })
                if reason == "`wgmma` requires ordinary `F16` or `BF16` matmul with explicit `F32` accumulation",
        ));

        let operation = DotOperation::matmul().with_accumulation_type(DataType::F32);
        assert!(matches!(
            requirements(&operation, &inputs, &output),
            Err(Error::Unsupported { operation: "dot", reason })
                if reason == "`wgmma` output type differs from canonical `dot` inference",
        ));

        for (rows, contraction, columns) in [(32, 16, 8), (64, 8, 8), (64, 16, 7), (64, 16, 264), (64, 0, 8)] {
            let inputs = [
                ArrayType::new_static(DataType::F16, [rows, contraction]),
                ArrayType::new_static(DataType::F16, [contraction, columns]),
            ];
            assert!(matches!(
                requirements(&operation, &inputs, &ArrayType::new_static(DataType::F32, [rows, columns])),
                Err(Error::Unsupported { operation: "dot", reason })
                    if reason == "`wgmma` requires `M = 64`, `N` divisible by 8 in [8, 256], and positive `K` \
                                  divisible by 16",
            ));
        }

        let inputs =
            [ArrayType::new_static(DataType::BF16, [64, 16_384]), ArrayType::new_static(DataType::BF16, [16_384, 8])];
        assert!(matches!(
            requirements(&operation, &inputs, &ArrayType::new_static(DataType::F32, [64, 8])),
            Err(Error::Unsupported { operation: "dot", reason })
                if reason == "`wgmma` shared memory stride exceeds the descriptor encoding",
        ));
    }

    #[test]
    fn test_scaled_requirements() {
        let left = ArrayType::new_static(DataType::BF16, [64, 32]);
        let right = ArrayType::new_static(DataType::BF16, [32, 8]);
        let left_scale = ArrayType::new_static(DataType::BF16, [64, 2]);
        let right_scale = ArrayType::new_static(DataType::BF16, [4, 8]);
        let output = ArrayType::new_static(DataType::F32, [64, 8]);
        for (has_left, has_right, inputs) in [
            (false, false, vec![left.clone(), right.clone()]),
            (true, false, vec![left.clone(), right.clone(), left_scale.clone()]),
            (false, true, vec![left.clone(), right.clone(), right_scale.clone()]),
            (true, true, vec![left.clone(), right.clone(), left_scale, right_scale]),
        ] {
            let operation = ScaledDotOperation::new(
                DotOperation::matmul().dimensions().clone(),
                DataType::F32,
                has_left,
                has_right,
            );
            assert_eq!(
                scaled_requirements(&operation, &inputs, &output).unwrap(),
                [ArrayType::new_static(DataType::BF16, [2048]), ArrayType::new_static(DataType::BF16, [256])],
            );
        }
    }

    #[test]
    fn test_scaled_requirements_rejects_other_element_contracts() {
        let operation =
            ScaledDotOperation::new(DotOperation::matmul().dimensions().clone(), DataType::F32, true, false);
        let mut inputs = [
            ArrayType::new_static(DataType::BF16, [64, 32]),
            ArrayType::new_static(DataType::BF16, [32, 8]),
            ArrayType::new_static(DataType::F32, [64, 2]),
        ];
        let output = ArrayType::new_static(DataType::F32, [64, 8]);
        assert!(matches!(
            scaled_requirements(&operation, &inputs, &output),
            Err(Error::Unsupported { operation: "scaled_dot", reason })
                if reason == "`wgmma` scaled dot requires ordinary `BF16` matrices and scales with `F32` accumulation",
        ));

        inputs[2] = ArrayType::new_static(DataType::BF16, [64, 2]);
        assert!(matches!(
            scaled_requirements(&operation, &inputs, &ArrayType::new_static(DataType::F32, [64, 16])),
            Err(Error::Unsupported { operation: "scaled_dot", reason })
                if reason == "`wgmma` output type differs from canonical `scaled_dot` inference",
        ));
    }

    #[test]
    fn test_lowering_wgmma() {
        let dot = DotOperation::matmul().with_accumulation_type(DataType::F32);
        let portable = KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Dot(dot)));
        let explicit = KernelOperation::Extension(GpuOperation::Wgmma);
        let options = Options::default().with_mma(Mma::Wgmma);
        let target = Target::new(9, 0).unwrap().with_threads_per_block(128).unwrap();

        // Each entry specifies the wait immediately after one commit. Nine groups fit in shared memory but exceed
        // the maximum of eight outstanding groups, even when the operation is selected explicitly.
        let nine_groups = [None, None, None, None, None, None, None, Some(7), Some(0)];
        for (operation, options, data_type, stages, waits, bytes) in [
            (portable.clone(), &options, DataType::F16, 1, &[Some(0), Some(0)][..], 11_264),
            (portable.clone(), &options, DataType::F16, 2, &[None, Some(0)], 11_264),
            (portable, &options, DataType::BF16, 2, &[None, Some(1), Some(0)], 15_872),
            (explicit, &Options::default(), DataType::BF16, 8, &nine_groups, 43_520),
        ] {
            let definition = definition(operation, data_type, waits.len() * 16, 8);
            let kernel = definition.verify().unwrap();
            let schedule = KernelSchedule::default().with_pipeline_stages(NonZeroUsize::new(stages).unwrap());
            let mlir_context = Context::new();
            let (module, _, _, shared) = module(&mlir_context, &kernel, &target, options, &schedule).unwrap();
            assert_eq!(shared, bytes);

            let mut issued = Vec::new();
            for operation in operations(&module) {
                let name = operation.name().to_string();
                if name == "nvvm.wgmma.mma_async" {
                    assert_eq!(
                        operation.attribute("shape").unwrap().unwrap().to_string(),
                        "#nvvm.shape<m = 64, n = 8, k = 16>",
                    );
                    assert_eq!(operation.attribute("layoutA").unwrap().unwrap().to_string(), "#nvvm.mma_layout<row>");
                    assert_eq!(operation.attribute("layoutB").unwrap().unwrap().to_string(), "#nvvm.mma_layout<col>");
                }
                if name.starts_with("nvvm.wgmma") || name == "nvvm.fence.proxy" {
                    let group = operation
                        .attribute("group")
                        .unwrap()
                        .map(|group| group.cast::<IntegerAttributeRef>().unwrap().signless_value());
                    issued.push((name, group));
                }
            }

            let mut expected =
                vec![("nvvm.fence.proxy".to_owned(), None), ("nvvm.wgmma.fence.aligned".to_owned(), None)];
            for &wait in waits {
                expected.push(("nvvm.wgmma.mma_async".to_owned(), None));
                expected.push(("nvvm.wgmma.commit.group.sync.aligned".to_owned(), None));
                if wait.is_some() {
                    expected.push(("nvvm.wgmma.wait.group.sync.aligned".to_owned(), wait));
                }
            }
            assert_eq!(issued, expected);
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_lowering_wgmma_layout() {
        let definition = definition(KernelOperation::Extension(GpuOperation::Wgmma), DataType::BF16, 32, 16);
        let kernel = definition.verify().unwrap();
        let target = Target::new(9, 0).unwrap().with_threads_per_block(128).unwrap();
        let mlir_context = Context::new();
        let module = Compiler
            .module(&mlir_context, &kernel, &target, &Options::default(), &KernelSchedule::default())
            .unwrap();
        assert!(module.verify().unwrap());

        let mut packed = Vec::new();
        let mut descriptors = Vec::new();
        let mut stores = Vec::new();
        for operation in operations(&module) {
            match operation.name().as_str().unwrap() {
                "nvvm.wgmma.mma_async" => {
                    for input in [1, 2] {
                        let addition = producer(operation.operand_value(input).unwrap());
                        assert_eq!(addition.name().as_str(), Ok("arith.addi"));
                        let descriptor = producer(addition.operand_value(0).unwrap());
                        assert_eq!(descriptor.name().as_str(), Ok("arith.ori"));
                        let address = producer(descriptor.operand_value(0).unwrap());
                        assert_eq!(address.name().as_str(), Ok("arith.shrui"));
                        assert_eq!(integer_constant(address.operand_value(1).unwrap()), 4);
                        let masked = producer(address.operand_value(0).unwrap());
                        assert_eq!(masked.name().as_str(), Ok("arith.andi"));
                        assert_eq!(integer_constant(masked.operand_value(1).unwrap()), 0x3ffff);

                        let fields = integer_constant(descriptor.operand_value(1).unwrap()) as u64;
                        let offset = integer_constant(addition.operand_value(1).unwrap());
                        descriptors.push((fields, offset));
                    }
                }
                "memref.store" => {
                    let index = operation.operand_value(2).unwrap();
                    if index.cast::<BlockArgumentRef>().is_none() && producer(index).name().as_str() == Ok("arith.xori")
                    {
                        // Sample row 4 of the second atom. The right input has transposed storage.
                        let input = [4 * 32 + 16, 20 * 16 + 4][packed.len()];
                        packed.push(index_at(index, input, 0));
                    }
                    let value = producer(operation.operand_value(0).unwrap());
                    if value.name().as_str() == Ok("llvm.extractvalue") {
                        let register = value.dense_integer_64_array_attribute("position").unwrap();
                        assert_eq!(register.len(), 1);
                        assert_eq!(register.value(0), stores.len() as i64);
                        stores.push(index_at(index, 0, 43));
                    }
                }
                _ => {}
            }
        }

        assert_eq!(packed, [200, 204]);
        let fields = 0xc000_0020_0000_0000;
        assert_eq!(descriptors, [(fields, 0), (fields, 0), (fields, 16), (fields, 16)]);

        // Thread 43 belongs to warp 1, lane 11. It owns rows 18 and 26, columns 6 and 7 in each 8-column tile.
        assert_eq!(stores, [294, 295, 422, 423, 302, 303, 430, 431]);
    }

    #[test]
    fn test_lowering_wgmma_scaled_operands() {
        let types = [
            ArrayType::new_static(DataType::BF16, [64, 32]),
            ArrayType::new_static(DataType::BF16, [32, 8]),
            ArrayType::new_static(DataType::BF16, [64, 2]),
            ArrayType::new_static(DataType::BF16, [4, 8]),
            ArrayType::new_static(DataType::F32, [64, 8]),
        ];
        let parameters = types
            .into_iter()
            .enumerate()
            .map(|(index, r#type)| {
                KernelParameter::whole_array(
                    r#type,
                    if index == 4 { KernelParameterAccess::WriteOnly } else { KernelParameterAccess::ReadOnly },
                )
                .unwrap()
            })
            .collect();
        let call = KernelCallOperation::new(Grid::empty(), parameters).unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let inputs = references[..4].iter().map(ReferenceRead::read).collect::<Result<Vec<_>, _>>()?;
            let result = inputs[0]
                .context()
                .bind(
                    ArrayIrOperation::Array(ArrayOperation::ScaledDot(ScaledDotOperation::new(
                        DotOperation::matmul().dimensions().clone(),
                        DataType::F32,
                        true,
                        true,
                    ))),
                    vec![],
                    &inputs,
                )?
                .remove(0);
            references[4].write(&result)
        })
        .unwrap();

        let mlir_context = Context::new();
        let target = Target::new(9, 0).unwrap().with_threads_per_block(128).unwrap();
        let kernel = definition.verify().unwrap();
        let options = Options::default().with_mma(Mma::Wgmma);
        let schedule = KernelSchedule::default();
        let module = Compiler.module(&mlir_context, &kernel, &target, &options, &schedule).unwrap();

        let mut scaling = Vec::new();
        for operation in operations(&module) {
            let name = operation.name().to_string();
            if matches!(name.as_str(), "arith.extf" | "arith.mulf" | "arith.truncf" | "nvvm.wgmma.mma_async") {
                scaling.push((name, operation.result_type(0).unwrap().to_string()));
            }
        }
        assert_eq!(
            scaling,
            vec![
                ("arith.extf".to_owned(), "f32".to_owned()),
                ("arith.extf".to_owned(), "f32".to_owned()),
                ("arith.mulf".to_owned(), "f32".to_owned()),
                ("arith.truncf".to_owned(), "bf16".to_owned()),
                ("arith.extf".to_owned(), "f32".to_owned()),
                ("arith.extf".to_owned(), "f32".to_owned()),
                ("arith.mulf".to_owned(), "f32".to_owned()),
                ("arith.truncf".to_owned(), "bf16".to_owned()),
                ("nvvm.wgmma.mma_async".to_owned(), "!llvm.struct<(f32, f32, f32, f32)>".to_owned()),
                ("nvvm.wgmma.mma_async".to_owned(), "!llvm.struct<(f32, f32, f32, f32)>".to_owned()),
            ],
        );

        assert_serializes(&module);
    }
}
