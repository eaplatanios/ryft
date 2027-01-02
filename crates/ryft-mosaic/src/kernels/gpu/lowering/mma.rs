//! Warp matrix multiplication, Hopper WGMMA lowering and shared memory layouts for native matrix products.
//!
//! This module covers three related pieces. Planning calls its checks to decide whether a product fits the native
//! instruction and how much shared memory its packed inputs need. Emission then calls one of two complete lowerings,
//! and the tensor memory and packing modules reuse its index and descriptor arithmetic.
//!
//!   | Piece                 | Used For                                    | Inputs                                |
//!   | --------------------- | ------------------------------------------- | ------------------------------------- |
//!   | Warp Products         | [`Mma::Warp`] and [`GpuOperation::WarpMma`] | Loaded into registers without packing |
//!   | WGMMA Products        | [`Mma::Wgmma`] and [`GpuOperation::Wgmma`]  | Copied into two shared buffers        |
//!   | Layout and Descriptor | WGMMA and tensor memory products            | Any matrix in shared memory           |
//!
//! # Packed Shared Memory Layout
//!
//! The threads of a WGMMA product pack both inputs into shared memory with the contracting dimension `K` varying
//! fastest. Inputs that [TMA writes](#direct-transfers) have a different layout. The packed rows are the rows of the
//! left-hand side input and the columns of the right-hand side input, which is therefore stored transposed. Memory is
//! divided into atoms of 8 rows that hold 32 bytes per row. The following example packs 16 rows of 2-byte elements with
//! `K = 32`.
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
//! and the accumulator registers owned by each thread.
//!
//! With `I8` or `FP8` inputs the two adjacent atoms in each group of eight rows cover `K = 64`. Each atom row holds 32
//! elements. The left and right matrices can use different `FP8` formats because each retains its own element bits and
//! instruction type.
//!
//! # Direct Transfers
//!
//! With [`Options::with_tma`], TMA can copy both inputs from global memory straight into the buffers that the product
//! reads. This replaces the snapshot of each input and the packing loop. `Plan::plan_wgmma_transfers` selects products
//! whose inputs are complete windows of read-only parameters and describes each input as a `MatrixCopy`.
//! `Lowering::wgmma_transfer` then copies all inputs of a product or a pair in one transaction, and
//! `TileLayout` supplies the matrix descriptors. All other products keep the packing loop.
//!
//! ```text
//! packed by threads   global window ─▶ shared snapshot ─▶ packed buffer ─▶ WGMMA
//! direct transfer     global window ────────TMA───────▶ swizzled buffer ─▶ WGMMA
//! ```
//!
//! A tensor map keeps the rows of the parameter, so the right-hand side input is not transposed in shared memory. Its
//! rows contract and each row holds consecutive output columns, which the instruction reads with a transposed layout.
//! PTX only allows this for 16-bit elements.
//!
//!   | Matrix          | Memory Rows | Memory Columns | Bytes per Row of a Group                          |
//!   | --------------- | ----------- | -------------- | ------------------------------------------------- |
//!   | Left, `[M, K]`  | Output rows | Contraction    | Largest of 128, 64 and 32 that divides `2 * K`    |
//!   | Right, `[K, N]` | Contraction | Output columns | Largest of 128, 64 and 32 that divides `2 * N`    |
//!
//! The pattern of a 128-byte swizzle repeats every 1,024 bytes, so these buffers are aligned to 1,024 bytes instead of
//! the 256 bytes of a packed one.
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
//! In the packed layout, the stride is the distance between consecutive groups of 8 rows. In the descriptor's 16-byte
//! units the stride is `K` for 2-byte elements and `K / 2` for 1-byte elements. Its 14 bits limit the stride to 16,383
//! units. The leading dimension stays zero there. Products that read a matrix without packing it use the leading
//! dimension as a second distance between cells or swizzle groups.
//!
//! Tensor memory products use the same swizzles and encode the starting address in the same 16-byte units. The
//! instruction family determines the high bits of the descriptor. WGMMA writes the swizzle code to bits 62–63, where 1,
//! 2 and 3 select 128, 64 and 32 bytes, and leaves bit 46 clear. Tensor memory instructions set bit 46 (descriptor
//! version one) and use bits 61–63 for the swizzle, where 2, 4 and 6 select the same widths.
//! `TileLayout::wgmma_descriptor` returns the fields for WGMMA.
//!
//! # Results in Registers
//!
//! Both lowerings accumulate sums in registers. Each warp divides its output into tiles of 16 rows and 8 columns, and
//! every thread owns four elements of a tile, namely a pair of adjacent columns in two rows that are 8 apart. An `F32`
//! or `I32` element fills one register. The explicit WGMMA operation can also accumulate in `F16`, which packs each
//! pair of columns into one register. The entries below are thread indices within the warp.
//!
//! ```text
//! column            0   1   2   3   4   5   6   7
//! rows 0 and 8      0   0   1   1   2   2   3   3
//! rows 1 and 9      4   4   5   5   6   6   7   7
//!   ⋮
//! rows 7 and 15    28  28  29  29  30  30  31  31
//! ```
//!
//! A warp product computes one such tile at a time. A WGMMA instruction computes 64 rows at once. Each of the four
//! warps owns 16 consecutive rows across all `N` columns, so each thread holds `N / 2` accumulator registers. A product
//! with a larger multiple of 64 rows repeats the instructions for every 64 rows, one after another, with the same
//! registers.
//!
//! [`Mma::Warp`]: crate::kernels::gpu::Mma::Warp
//! [`Mma::Wgmma`]: crate::kernels::gpu::Mma::Wgmma
//! [ptx]: https://docs.nvidia.com/cuda/parallel-thread-execution/#asynchronous-warpgroup-level-matrix-instructions
//! [`GpuOperation::WarpMma`]: crate::kernels::gpu::operations::GpuOperation::WarpMma
//! [`GpuOperation::Wgmma`]: crate::kernels::gpu::operations::GpuOperation::Wgmma

use std::ops::Range;

use ryft_core::{
    Array, ArrayIrOperation, ArrayIrValue, ArrayOperation, ArrayReferenceTransform, ArraySliceAxis, ArrayType, AtomId,
    DataType, DotOperation, InstructionId, Operation as CoreOperation, RegionRef, ScaledDotOperation, ValueId,
};
use ryft_kernels::{KernelExtension, KernelOperation, VerifiedKernel};
use ryft_mlir::dialects::builtin::VectorTypeDimension;
use ryft_mlir::dialects::vector::{BitCastArguments, BroadcastArguments};
use ryft_mlir::dialects::{arith, llvm, memref, nvvm, scf, vector};
use ryft_mlir::{Attribute, AttributeRef, Block, DetachedBlock, Operation as MlirOperation, Type, TypeRef, Value};

use crate::kernels::gpu::lowering::memory::TmaLoad;
use crate::kernels::gpu::lowering::module::element_type;
use crate::kernels::gpu::lowering::pipeline::{MatrixCopy, capture_starts};
use crate::kernels::gpu::lowering::tiles::TileLayout;
use crate::kernels::gpu::lowering::validation::{array_type, atom_use_counts, records_trace_event};
use crate::kernels::gpu::lowering::{
    Buffer, KernelValue, Lowered, Lowering, Participants, Plan, ScalarView, Storage, append, shape,
};
use crate::kernels::gpu::operations::{GpuExtension, supports_warp_mma};
use crate::kernels::gpu::scheduling::wgmma::WgmmaStep;
use crate::kernels::gpu::synchronization::SynchronizationEvent;
use crate::kernels::gpu::{Error, Launch, Options, wgmma_issue_width};

/// Largest representable stride in 16-byte units in the 14-bit field of a shared memory matrix descriptor.
pub(super) const MAX_DESCRIPTOR_STRIDE: usize = (1 << 14) - 1;

/// Each `mma.sync.m16n8k16` fragment spans this many rows. Only a partial fragment predicates row accesses.
pub(super) const WARP_ROWS: usize = 16;

/// Number of output rows of every WGMMA instruction. A larger product repeats the instructions for each 64 rows.
const WGMMA_ROWS: usize = 64;

/// 32-bit registers that one thread can address.
const THREAD_REGISTERS: usize = 255;

/// 32-bit registers of a streaming multiprocessor, which all threads of a block share.
const BLOCK_REGISTERS: usize = 65_536;

/// Number of threads to which `ptxas` rounds up the size of a block before it divides [`BLOCK_REGISTERS`].
const REGISTER_THREADS: usize = 128;

pub(super) fn partial_warp(output: &ArrayType) -> bool {
    matches!(output.static_dimensions().as_deref(), Some([rows, _]) if (1..WARP_ROWS).contains(rows))
}

/// Returns the contracting axis of each matrix in an unbatched product. The caller checks both input ranks.
pub(super) fn matrix_axes(operation: &DotOperation) -> Option<[usize; 2]> {
    let dimensions = operation.dimensions();
    match (
        dimensions.lhs_contracting_dimensions(),
        dimensions.rhs_contracting_dimensions(),
        dimensions.lhs_batching_dimensions(),
        dimensions.rhs_batching_dimensions(),
    ) {
        ([left], [right], [], []) if *left < 2 && *right < 2 => Some([*left, *right]),
        _ => None,
    }
}

/// Checks that `mma.sync` can compute a portable product, which planning requires before it selects
/// [`Lowering::warp_matmul`] under [`Mma::Warp`](crate::kernels::gpu::Mma::Warp).
///
/// The block must consist of whole warps, `K` must be a positive multiple of 16 and `N` a positive multiple of 8.
/// A short matrix can fill a single 16-row fragment. Larger matrices require complete fragments. Both inputs must be
/// `F16` or both `BF16` matrices with default precision and explicit `F32` accumulation. Threads read either
/// contracting axis directly into registers, so transposed inputs need no shared packing buffers.
pub(super) fn validate_warp(
    launch: Launch,
    operation: &DotOperation,
    inputs: &[ArrayType],
    output: &ArrayType,
) -> Result<(), Error> {
    if !launch.threads_per_block().is_multiple_of(32)
        || !operation.precision().is_default()
        || operation.accumulation_type() != Some(DataType::F32)
        || !matrix_axes(operation).is_some_and(|axes| supports_warp_mma(&inputs[0], &inputs[1], axes, true))
        || operation.infer_output_types(inputs, &[])?.as_slice() != std::slice::from_ref(output)
    {
        return Err(Error::Unsupported {
            operation: operation.name(),
            reason: "`mma.sync` requires whole warps and a product of two `F16` or two `BF16` matrices with explicit \
                     `F32` accumulation and positive M, N and K. M must be at most 16 or divisible by 16, N \
                     divisible by 8 and K divisible by 16"
                .to_owned(),
        });
    }
    Ok(())
}

/// Returns the largest number of registers that `ptxas` gives each thread of a block with `threads` threads.
///
/// The allocation is a multiple of eight. For example, `ptxas` 13.0 spills beyond 168 registers with 288 threads, which
/// is the share of a block with 384 threads.
pub(super) fn register_limit(threads: usize) -> usize {
    let share = BLOCK_REGISTERS / threads.next_multiple_of(REGISTER_THREADS);
    (share / 8 * 8).min(THREAD_REGISTERS)
}

/// Returns the largest number of 32-bit registers that the results in the body of a product loop need at once.
///
/// A result counts from the instruction that computes it through the last one that reads it. If that last one is a
/// store or another instruction whose output needs no registers, the result counts until the end of the body, because
/// the thread can write it after all other operations. A result that only the body returns, e.g., the next value of a
/// scalar in the loop state, counts only at the instruction that computes it. The caller adds the loop state, which is
/// live in the whole body, and the registers that no result accounts for.
///
/// # Parameters
///
///   - `body`: Body of the loop.
///   - `registers`: Returns the registers that a thread needs for the output of the instruction with the given index,
///     followed by the additional ones that it needs only while it computes that output. Returns `None` if a thread
///     does not keep the output in registers.
pub(super) fn peak_registers<Extension: KernelExtension>(
    body: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
    registers: impl Fn(usize, AtomId) -> Option<[usize; 2]>,
) -> usize {
    let mut last = vec![0; body.atoms().len()];
    for (index, instruction) in body.instructions().iter().enumerate() {
        for input in instruction.inputs() {
            last[input.index()] = index;
        }
    }

    let mut live = 0;
    let mut peak = 0;
    let mut ending = vec![0; body.instructions().len()];
    for (index, instruction) in body.instructions().iter().enumerate() {
        let Some(&output) = instruction.outputs().first() else { continue };
        let Some([size, temporary]) = registers(index, output) else { continue };
        live += size;
        ending[last[output.index()].max(index)] += size;
        peak = peak.max(live + temporary);
        live -= ending[index];
    }

    peak
}

impl<'c, 't> Lowering<'c, 't> {
    /// Loads two 16-bit elements and packs them into one 32-bit register, either an input of `mma.sync` or an `F16`
    /// accumulator of WGMMA.
    ///
    /// The element at flat index `first` occupies the low half of the register and the element at `first + stride`
    /// the high half. An input packs adjacent elements along the contracting axis, whose stride is either one or
    /// the number of columns. An accumulator packs adjacent columns.
    fn pack_pair(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        buffer: &Buffer<'c, 't>,
        first: KernelValue<'c, 't>,
        stride: KernelValue<'c, 't>,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let second = append(block, arith::addi(first, stride, self.location)?)?;
        let low = self.load(block, buffer, first)?;
        let low = self.extend_half(block, low)?;
        let high = self.load(block, buffer, second)?;
        let high = self.extend_half(block, high)?;
        self.join_halves(block, low, high)
    }

    /// Returns the bits of a 16-bit floating-point value in the lower half of a 32-bit integer.
    fn extend_half(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        value: KernelValue<'c, 't>,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let bits = append(block, arith::bitcast(value, self.mlir_context.signless_integer_type(16), self.location)?)?;
        append(block, arith::extui(bits, self.mlir_context.signless_integer_type(32), self.location)?)
    }

    /// Joins two results of [`Self::extend_half`] in one register.
    fn join_halves(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        low: KernelValue<'c, 't>,
        high: KernelValue<'c, 't>,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let shift = self.integer(block, 32, 16)?;
        let high = append(block, arith::shli(high, shift, self.location)?)?;
        append(block, arith::ori(low, high, self.location)?)
    }

    /// Joins two 16-bit values of `data_type` that follow each other along the contraction in one input register of
    /// [`Self::warp_product`].
    pub(super) fn warp_input(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        data_type: DataType,
        [low, high]: [KernelValue<'c, 't>; 2],
    ) -> Result<KernelValue<'c, 't>, Error> {
        let low = self.extend_half(block, low)?;
        let high = self.extend_half(block, high)?;
        let bits = self.join_halves(block, low, high)?;
        self.warp_operand(block, data_type, bits)
    }

    /// Gives a packed pair the type that the intrinsic expects.
    fn warp_operand(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        data_type: DataType,
        bits: KernelValue<'c, 't>,
    ) -> Result<KernelValue<'c, 't>, Error> {
        if data_type != DataType::F16 {
            return Ok(bits);
        }

        // The intrinsic takes `BF16` pairs as integers but requires vectors for `F16`.
        let (context, location) = (self.mlir_context, self.location);
        let word = context.signless_integer_type(32);
        let words = context.vector_type(word, &[VectorTypeDimension::Fixed(1)], location)?.as_ref();
        let arguments = BroadcastArguments { source: bits, result_type: words };
        let source = append(block, vector::broadcast(arguments, location)?)?;
        let pair = context.vector_type(context.float16_type(), &[VectorTypeDimension::Fixed(2)], location)?;
        let arguments = BitCastArguments { source, result_type: pair.as_ref() };
        append(block, vector::bit_cast(arguments, location)?)
    }

    /// Issues one `mma.sync.m16n8k16` and returns the four updated sums of the calling thread.
    ///
    /// All 32 threads of a warp must run the emitted code. The `registers` hold four pairs of the left-hand side input,
    /// two pairs of the right-hand side input and four `F32` sums, in the order of the
    /// [module documentation](self).
    pub(super) fn warp_product(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        data_type: DataType,
        registers: &[KernelValue<'c, 't>],
    ) -> Result<[KernelValue<'c, 't>; 4], Error> {
        let (context, location) = (self.mlir_context, self.location);
        let float = context.float32_type();

        // Serialization loses the attributes of `nvvm.mma.sync`, so call the intrinsic directly. LLVM names it after
        // the inputs for `BF16` and after the accumulator and the result for `F16`.
        let intrinsic = match data_type {
            DataType::F16 => "llvm.nvvm.mma.m16n8k16.row.col.f32.f32",
            _ => "llvm.nvvm.mma.m16n8k16.row.col.bf16",
        };
        let r#type = context.llvm_literal_struct_type(&[float; 4], false)?;
        let result = self.intrinsic(block, intrinsic, registers, r#type.as_ref())?;
        let mut sum = |index| {
            let position = context.dense_i64_array_attribute(&[index])?;
            append(block, llvm::extract_value(result, float.as_ref(), position.as_ref(), location)?)
        };
        Ok([sum(0)?, sum(1)?, sum(2)?, sum(3)?])
    }

    /// Emits an `F16` or `BF16` matrix product that accumulates in `F32` registers, one 16-by-8 output tile per warp at
    /// a time.
    ///
    /// The tiles are dealt to the warps in turn. For each tile, a warp loops over the contraction 16 elements at a time
    /// and adds each partial product to four `F32` registers per thread. The [module documentation](self) shows which
    /// output elements those registers hold. The left-hand side fragment follows the same thread layout, with the
    /// contraction in place of the columns, and has 16 instead of 8 of them. The right-hand side fragment exchanges the
    /// two axes, so each group of four threads reads one output column.
    ///
    /// A portable product takes two matrices and starts at zero. It can add `sum` after the contraction to consume a
    /// deferred product without materializing it. An explicit warp product takes an initial accumulator before the two
    /// matrices. Its four registers start with the corresponding elements of that accumulator. The caller publishes
    /// `output` with a block barrier. Only the portable product can have fewer than 16 rows.
    pub(super) fn warp_matmul(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        inputs: &[Buffer<'c, 't>],
        [left_axis, right_axis]: [usize; 2],
        sum: Option<&Buffer<'c, 't>>,
        output: &Buffer<'c, 't>,
    ) -> Result<(), Error> {
        let location = self.location;
        let (accumulator, lhs, rhs) = match inputs {
            [lhs, rhs] => (None, lhs, rhs),
            [accumulator, lhs, rhs] => (Some(accumulator), lhs, rhs),
            _ => unreachable!(),
        };

        let left = shape(&lhs.r#type)?;
        let right = shape(&rhs.r#type)?;
        let output_shape = shape(&output.r#type)?;
        let height = output_shape[0];
        let columns = output_shape[1];
        let contraction = left[left_axis];

        let width = self.index(block, 32)?;
        let warp = append(block, arith::divui(self.thread, width, location)?)?;
        let warps = append(block, arith::divui(self.threads, width, location)?)?;
        let lane = append(block, arith::remui(self.thread, width, location)?)?;
        let four = self.index(block, 4)?;
        let group = append(block, arith::divui(lane, four, location)?)?;
        let pair = append(block, arith::remui(lane, four, location)?)?;
        let two = self.index(block, 2)?;
        let pair = append(block, arith::muli(pair, two, location)?)?;

        self.strided(block, warp, height.div_ceil(WARP_ROWS) * (columns / 8), warps, |lowering, body, tile| {
            let tiles = lowering.index(body, columns / 8)?;
            let rows = append(body, arith::divui(tile, tiles, location)?)?;
            let cols = append(body, arith::remui(tile, tiles, location)?)?;
            let eight = lowering.index(body, 8)?;
            let step = lowering.index(body, 16)?;
            let row = lowering.row_major_index(body, rows, step, group)?;
            let mut column = lowering.row_major_index(body, cols, eight, group)?;
            let result_column = lowering.row_major_index(body, cols, eight, pair)?;
            let stride = lowering.index(body, columns)?;
            let lower = lowering.index(body, 0)?;
            let upper = lowering.index(body, contraction)?;
            let context = lowering.mlir_context;
            let float = context.float32_type();

            // Every lane must issue the instruction. Repeat valid rows for the unused lanes of a short product.
            // With eight rows or fewer, both halves can use the same registers.
            let mut top = row;
            let mut bottom = append(body, arith::addi(row, eight, location)?)?;
            if height < WARP_ROWS {
                let limit = lowering.index(body, height)?;
                let partial = if height <= 8 { &mut top } else { &mut bottom };
                *partial = append(body, arith::remui(*partial, limit, location)?)?;
            }

            // A channel group owns local output rows or columns. Shift only the corresponding input coordinates after
            // wrapping short rows. Both inputs retain their full contraction and strides.
            if let Some(first) = lowering.first_channel {
                if height != left[1 - left_axis] {
                    top = append(body, arith::addi(top, first, location)?)?;
                    bottom = append(body, arith::addi(bottom, first, location)?)?;
                }

                if columns != right[1 - right_axis] {
                    column = append(body, arith::addi(column, first, location)?)?;
                }
            }

            let address = |body: &mut DetachedBlock<'c, 't>, index: usize| {
                let dr = lowering.index(body, (index / 2) * 8)?;
                let dc = lowering.index(body, index % 2)?;
                let r = append(body, arith::addi(row, dr, location)?)?;
                let c = append(body, arith::addi(result_column, dc, location)?)?;
                lowering.row_major_index(body, r, stride, c)
            };

            let initial = if let Some(accumulator) = accumulator {
                let mut load = |index| {
                    let index = address(body, index)?;
                    lowering.load(body, accumulator, index)
                };
                [load(0)?, load(1)?, load(2)?, load(3)?]
            } else {
                [lowering.literal(body, DataType::F32, 0)?; 4]
            };

            let mut arguments = vec![(context.index_type().as_ref(), location)];
            arguments.extend([(float.as_ref(), location); 4]);
            let mut reduction = context.block(&arguments);
            let k = reduction.argument(0)?.as_ref();
            let k = append(&mut reduction, arith::addi(k, pair, location)?)?;
            let high = append(&mut reduction, arith::addi(k, eight, location)?)?;
            let one = lowering.index(&mut reduction, 1)?;
            let mut registers = Vec::with_capacity(10);

            // Pack consecutive values along K in PTX m16n8k16 row.col register order. A transposed input changes which
            // axis has unit stride in memory but leaves the register order unchanged.
            let left_stride = if left_axis == 0 { Some(lowering.index(&mut reduction, left[1])?) } else { None };
            let right_stride = match right_axis {
                0 if right[1] == columns => Some(stride),
                0 => Some(lowering.index(&mut reduction, right[1])?),
                _ => None,
            };

            let mut pack = |input, row_stride, index, offset| {
                let (start, step) = if let Some(width) = row_stride {
                    (lowering.row_major_index(&mut reduction, offset, width, index)?, width)
                } else {
                    (lowering.row_major_index(&mut reduction, index, upper, offset)?, one)
                };
                let bits = lowering.pack_pair(&mut reduction, input, start, step)?;
                lowering.warp_operand(&mut reduction, input.r#type.data_type(), bits)
            };

            for offset in [k, high] {
                let first = pack(lhs, left_stride, top, offset)?;
                registers.push(first);
                registers.push(if height <= 8 { first } else { pack(lhs, left_stride, bottom, offset)? });
            }

            for offset in [k, high] {
                registers.push(pack(rhs, right_stride, column, offset)?);
            }

            for index in 1..=4 {
                registers.push(reduction.argument(index)?.as_ref());
            }

            let sums = lowering.warp_product(&mut reduction, lhs.r#type.data_type(), &registers)?;
            reduction.append_operation(scf::r#yield(&sums, location)?)?;
            let result = body.append_operation(scf::r#for(
                lower,
                upper,
                step,
                &initial,
                false,
                reduction.try_into()?,
                location,
            )?)?;

            // Each lane owns a pair of columns in each half. Ignore the replicated rows, including when
            // reading the addend. Adding after the contraction preserves the rounding of the product.
            for half in 0..height.div_ceil(8).min(2) {
                let store = |body: &mut DetachedBlock<'c, 't>| {
                    for index in [2 * half, 2 * half + 1] {
                        let address = address(body, index)?;
                        let mut value = result.result(index)?.as_ref();
                        if let Some(sum) = sum {
                            let previous = lowering.load(body, sum, address)?;
                            value = append(body, arith::addf(previous, value, location)?)?;
                        }
                        lowering.store(body, output, address, value)?;
                    }
                    Ok(())
                };

                let rows = height - 8 * half;
                if rows < 8 {
                    let limit = lowering.index(body, rows)?;
                    let less = arith::IntegerComparisonPredicate::UnsignedLessThan;
                    let active = append(body, arith::cmpi(group, limit, less, location)?)?;
                    lowering.when(body, active, store)?;
                } else {
                    store(body)?;
                }
            }

            Ok(())
        })
    }
}

/// Checks a portable dot selected for [`Mma::Wgmma`](crate::kernels::gpu::Mma::Wgmma) and returns its
/// [packing buffers](wgmma_buffers). Portable products require matching `F16` or `BF16` inputs and explicit `F32`
/// accumulation. Explicit warpgroup products check their own input formats before planning storage.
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

    wgmma_buffers(operation.name(), inputs)
}

/// Checks the shapes of an explicit or portable WGMMA product and returns the types of its two flat shared packing
/// buffers, with `M * K` elements for the left-hand side input and `K * N` for the right-hand side input.
///
/// The product requires `M` divisible by 64 and `N` divisible by 8 in `[8, 256]`. One issue contracts 32 bytes, so `K`
/// must be divisible by 16 in `[16, 16368]` for 16-bit elements and by 32 in `[32, 32736]` for 8-bit elements, where
/// [`MAX_DESCRIPTOR_STRIDE`] sets the last bound. Both input types must have the same element width. The caller must
/// provide one complete 128-thread warpgroup and align both allocations to 256 bytes.
pub(super) fn wgmma_buffers(operation: &'static str, inputs: &[ArrayType]) -> Result<[ArrayType; 2], Error> {
    let left = shape(&inputs[0])?;
    let right = shape(&inputs[1])?;
    let width = wgmma_issue_width(inputs[0].data_type());
    if left.len() != 2
        || right.len() != 2
        || left[0] == 0
        || !left[0].is_multiple_of(WGMMA_ROWS)
        || right[0] != left[1]
        || left[1] == 0
        || left[1] % width != 0
        || right[1] == 0
        || right[1] > 256
        || right[1] % 8 != 0
    {
        return Err(Error::Unsupported {
            operation,
            reason: format!(
                "`wgmma` requires positive `M` divisible by 64, `N` divisible by 8 in [8, 256], and positive `K` \
                 divisible by {width}",
            ),
        });
    }

    if inputs[0].data_type() == DataType::I8 && right[1] > 32 && right[1] % 16 != 0 {
        return Err(Error::Unsupported {
            operation,
            reason: "`wgmma` with `I8` inputs requires `N` divisible by 16 above 32".to_owned(),
        });
    }

    // Each contraction slice occupies one 256-byte atom, or 16 descriptor units.
    if left[1] / width > MAX_DESCRIPTOR_STRIDE / 16 {
        return Err(Error::Unsupported {
            operation,
            reason: "`wgmma` shared memory stride exceeds the descriptor encoding".to_owned(),
        });
    }

    Ok([
        ArrayType::new_static(inputs[0].data_type(), [left[0] * left[1]]),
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

/// Number of instructions for one verified contraction. Each instruction consumes 32 bytes from each row.
fn wgmma_issues(left: &ArrayType) -> usize {
    left.dimension(1).value().unwrap() / wgmma_issue_width(left.data_type())
}

/// Each thread owns half a row of the result, with two elements per register for a packed accumulator.
fn wgmma_register_count(output: &ArrayType) -> usize {
    output.dimension(1).value().unwrap() / if output.data_type() == DataType::F16 { 4 } else { 2 }
}

/// Unscaled products pack identical inputs in the same way only when they occur on the same side.
/// The last two inputs are the matrices, optionally preceded by an initial accumulator.
fn shared_wgmma_inputs(first: &[AtomId], second: &[AtomId]) -> [bool; 2] {
    [0, 1].map(|i| first[first.len() - 2 + i] == second[second.len() - 2 + i])
}

impl Plan {
    /// Selects the WGMMA products of a region whose inputs TMA can copy directly into the packed buffers.
    ///
    /// Both inputs must be 16-bit matrices that the region reads or loads from a complete, read-only parameter window
    /// and that [`MatrixCopy`] can describe. Every use of such a matrix must be on the same side of a selected product,
    /// so nothing needs the snapshot in shared memory that the read or load would otherwise create. All other products
    /// keep the snapshots and the packing loop.
    ///
    /// The copy happens at the product instead of the read. A read that has its own warps or whose time a later trace
    /// marker records therefore keeps its place and its snapshot.
    ///
    /// # Parameters
    ///
    ///   - `counter`: Position and range of the enclosing loop's counter in the region inputs, if known.
    ///   - `capacity`: Number of products whose pairs of tensor maps fit in the kernel arguments.
    ///   - `skip_storage`: Receives `true` for each atom of the region that no longer needs storage.
    pub(super) fn plan_wgmma_transfers<Extension: GpuExtension>(
        &mut self,
        kernel: &VerifiedKernel<'_, Extension>,
        options: &Options,
        region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        counter: Option<(usize, Range<usize>)>,
        capacity: usize,
        skip_storage: &mut [bool],
    ) {
        if self.launch.blocks_per_program() != 1 {
            return;
        }

        let instructions = region.instructions();
        let starts = capture_starts(region, counter);
        let transfer = |input: AtomId, product: usize| {
            let index = instructions[..product].iter().position(|instruction| instruction.outputs() == [input])?;
            let id = InstructionId::new(region.id(), index);
            if self.choices.rows().contains_key(&id) || records_trace_event(region, index..product) {
                return None;
            }

            let copy = match instructions[index].operation() {
                KernelOperation::Portable(ArrayIrOperation::ReferenceRead(read)) if read.transforms().is_empty() => {
                    MatrixCopy::entry(kernel, ValueId::new(region.id(), instructions[index].inputs()[0]))?
                }
                KernelOperation::TileLoad(_) => MatrixCopy::tile(kernel, id, &starts, 1, 1)?,
                _ => return None,
            };
            matches!(copy.data_type(), DataType::F16 | DataType::BF16).then_some(copy)
        };

        let mut products = Vec::new();
        for (index, instruction) in instructions.iter().enumerate() {
            if let Some(left) = options.wgmma_lhs_index(instruction.operation())
                && let &[left, right] = &instruction.inputs()[left..]
                && let (Some(rows), Some(columns)) = (transfer(left, index), transfer(right, index))
            {
                products.push((InstructionId::new(region.id(), index), [left, right], [rows, columns]));
            }
        }
        products.truncate(capacity.saturating_sub(self.matrix.transfers.len()));

        // Dropping a product leaves its inputs with an ordinary use, which can disqualify another product.
        let uses = atom_use_counts(region);
        let mut previous = Vec::new();
        while previous.len() != products.len() {
            previous.clone_from(&products);
            products.retain(|(_, inputs, _)| {
                [0, 1].into_iter().all(|side| {
                    let shared = previous.iter().filter(|(_, other, _)| other[side] == inputs[side]);
                    shared.count() == uses[inputs[side].index()]
                })
            });
        }

        for (id, inputs, copies) in products {
            self.matrix.transfers.insert(id, copies);
            for input in inputs {
                self.matrix.wgmma_inputs.insert(ValueId::new(region.id(), input), array_type(region, input));
                skip_storage[input.index()] = true;
            }
        }
    }

    /// Gives two consecutive independent products a common final wait. Require private output storage and keep the
    /// combined accumulator footprint within that of a single 256-column product. A selected commit order always keeps
    /// its own final wait, even if it matched the default order before pairing.
    pub(super) fn plan_wgmma_pairs<Extension: GpuExtension>(
        &mut self,
        region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        options: &Options,
        buffers: Range<usize>,
        first_scratch: usize,
    ) {
        let scratch = &mut self.instruction_scratch[first_scratch..];
        let choices = options.loop_schedule().ordinary_choices();
        let buffers = &self.storage[buffers];
        let mut previous = None;
        for (index, instruction) in region.instructions().iter().enumerate() {
            let id = InstructionId::new(region.id(), index);
            let Some(left) = options.wgmma_lhs_index(instruction.operation()) else {
                previous = None;
                continue;
            };
            let output = instruction.outputs()[0];
            let owner = ValueId::new(region.id(), output);
            if matches!(
                instruction.operation(),
                KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::ScaledDot(_)))
            ) || choices.is_some_and(|choices| choices.wgmma().contains_key(&id))
                || buffers.binary_search_by_key(&owner, |(id, _)| *id).is_err()
            {
                previous = None;
                continue;
            }

            let explicit = matches!(instruction.operation(), KernelOperation::Extension(_));
            let issues = wgmma_issues(&array_type(region, instruction.inputs()[left]));
            let array = array_type(region, output);
            let registers = wgmma_register_count(&array);

            // A taller product already repeats its instructions with the same registers.
            if array.dimension(0).value() != Some(WGMMA_ROWS) {
                previous = None;
                continue;
            }

            // Both operations must have the same ordering with respect to outstanding copy groups. The
            // second cannot use the first result, including as an initial value for its own accumulation.
            if let Some((first, native, value, count, live)) = previous.take()
                && native == explicit
                && !instruction.inputs().contains(&value)
                && live + registers <= 128
            {
                self.wgmma_pairs.insert(first, count + issues);

                // Each packed input stays live through the common wait. The second product only allocates the inputs
                // that the first has not already packed. It needs no barrier if the transaction of the first product
                // covers both.
                let shared = shared_wgmma_inputs(region.instructions()[index - 1].inputs(), instruction.inputs());
                let slot = scratch.binary_search_by_key(&id, |(owner, _)| *owner).unwrap();
                if self.matrix.transfers.contains_key(&first) {
                    scratch[slot].1.truncate(2);
                }

                for position in [1, 0] {
                    if shared[position] {
                        scratch[slot].1.remove(position);
                    }
                }
            } else {
                previous = Some((id, explicit, output, issues, registers));
            }
        }
    }
}

/// The matrices, packing buffers and accumulator of one warpgroup product. For a product with an explicit
/// order the instruction identifies the boundaries of its commit groups.
struct Wgmma<'a, 'c, 't> {
    /// Instruction that the product lowers, which also selects its explicit order if the schedule has one.
    instruction: InstructionId,

    /// Shared memory that receives the packed left and right matrices.
    packed: [KernelValue<'c, 't>; 2],

    /// Copies that write the packed matrices directly from their global windows, or `None` if the threads pack them.
    transfers: Option<[MatrixCopy; 2]>,

    /// Shared memory of the transaction barrier for the transfers. The second product of a pair has none if the
    /// transaction of the first one covers both.
    barrier: Option<KernelValue<'c, 't>>,

    /// Left and right matrices before packing. The input of a transfer is a view of its global window.
    inputs: [&'a Buffer<'c, 't>; 2],

    /// Initial value of the accumulator. Without it the accumulator starts at zero.
    initial: Option<&'a Buffer<'c, 't>>,

    /// Destination of the accumulator, whose type selects the type of the accumulator.
    output: &'a Buffer<'c, 't>,

    /// Block scales of the left and right matrices of a scaled product.
    scales: [Option<&'a Buffer<'c, 't>>; 2],
}

impl<'c, 't> Lowering<'c, 't> {
    /// Emits a complete WGMMA product. The type of `output` selects the type of the accumulator. A product with a
    /// larger multiple of 64 rows becomes one sequence of instructions for every 64 rows. All of them read the same
    /// packed inputs, and each one finishes and stores its registers before the next one starts.
    ///
    /// The function packs or [transfers](self#direct-transfers) the inputs into the shared buffers sized by
    /// [`wgmma_buffers`], issues one instruction per 32 bytes of the contraction, waits for all groups and stores the
    /// accumulator registers in `output`. A final block barrier publishes the result. Each optional `BF16` scale is
    /// expanded along its input's contracting dimension during packing.
    ///
    /// All 128 threads issue the same instructions together. One commit closes a group of one or more issues. By
    /// default, each issue closes a group and [`Lowering::mma_stages`] bounds how many groups can be outstanding. An
    /// explicit schedule can choose both commit and wait positions. The following example uses the default grouping
    /// with two stages and `K = 64` for `BF16` inputs.
    ///
    /// ```text
    /// group 0   issue   commit
    /// group 1   issue   commit   wait(1)   group 0 has finished
    /// group 2   issue   commit   wait(1)   group 1 has finished
    /// group 3   issue   commit
    ///                            wait(0)   groups 2 and 3 have finished
    /// ```
    ///
    /// Each thread initializes its registers from `initial` or zero before the warpgroup fence. The accumulator passes
    /// from each issue to the next, and the threads can read it only after the last wait. The function records every
    /// fence, issue, commit and wait as a [`SynchronizationEvent`] so that the simulated protocol matches the emitted
    /// instructions.
    pub(super) fn wgmma(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        plan: &Plan,
        inputs: &[Buffer<'c, 't>],
        initial: Option<&Buffer<'c, 't>>,
        output: &Buffer<'c, 't>,
        scales: [Option<&Buffer<'c, 't>>; 2],
    ) -> Result<(), Error> {
        let instruction = self.current_instruction.unwrap();
        let scratch = &self.instruction_scratch[&instruction];
        let product = Wgmma {
            instruction,
            packed: [scratch[0], scratch[1]],
            transfers: plan.matrix.transfers.get(&instruction).copied(),
            barrier: scratch.get(2).copied(),
            inputs: [&inputs[0], &inputs[1]],
            initial,
            output,
            scales,
        };
        self.wgmma_products(block, plan, &[product], wgmma_issues(&inputs[0].r#type))
    }

    /// Packs and issues two adjacent independent products. Both results are available after the common wait.
    pub(super) fn wgmma_pair<Extension: GpuExtension>(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        plan: &Plan,
        region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        index: usize,
        values: &mut [Option<Lowered<'c, 't>>],
        groups: usize,
    ) -> Result<(), Error> {
        if !self.copy_groups.is_empty()
            && matches!(region.instructions()[index].operation(), KernelOperation::Extension(_))
        {
            self.wait_groups(block, 0)?;
            self.barrier(block)?;
        }

        let outputs = [index, index + 1].map(|i| {
            let atom = region.instructions()[i].outputs()[0];
            self.storage[&ValueId::new(region.id(), atom)].clone()
        });
        let first = &self.instruction_scratch[&InstructionId::new(region.id(), index)];
        let shared =
            shared_wgmma_inputs(region.instructions()[index].inputs(), region.instructions()[index + 1].inputs());
        let products = [0, 1].map(|i| {
            let id = InstructionId::new(region.id(), index + i);
            let mut scratch = self.instruction_scratch[&id].iter();
            let packed = [0, 1].map(|j| if i == 1 && shared[j] { first[j] } else { *scratch.next().unwrap() });
            let instruction = &region.instructions()[index + i];
            let input = |position: usize| values[instruction.inputs()[position].index()].as_ref().unwrap().array();
            let initial = (instruction.inputs().len() == 3).then(|| input(0));
            let left = usize::from(initial.is_some());
            Wgmma {
                instruction: id,
                packed,
                transfers: plan.matrix.transfers.get(&id).copied(),
                barrier: scratch.next().copied(),
                inputs: [input(left), input(left + 1)],
                initial,
                output: &outputs[i],
                scales: [None, None],
            }
        });

        self.wgmma_products(block, plan, &products, groups)?;

        for output in outputs {
            let index = output.owner.atom().index();
            values[index] = Some(Lowered::Array(output));
        }

        Ok(())
    }

    /// Publishes all packed inputs together and initializes all accumulator registers before the warpgroup fence.
    /// The two products of a pair occupy one sequence of commit groups. Even if a partial wait completes one
    /// product early, neither its registers nor its packed inputs are overwritten before the final wait.
    fn wgmma_products(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        plan: &Plan,
        products: &[Wgmma<'_, 'c, 't>],
        groups: usize,
    ) -> Result<(), Error> {
        let mut previous = None;
        for product in products {
            self.current_instruction = Some(product.instruction);
            if product.transfers.is_none() {
                self.wgmma_pack(block, product, previous)?;
            }
            previous = Some(product);
        }

        if let Some(barrier) = products.iter().find_map(|product| product.barrier) {
            self.wgmma_transfer(block, products, barrier)?;
        } else {
            self.fence_async_shared(block)?;
            self.record_uniform_synchronization(SynchronizationEvent::AsyncProxyFence)?;
            self.barrier(block)?;
        }

        // Only a product that is not part of a pair can have more than 64 rows.
        let rows = products[0].output.r#type.dimension(0).value().unwrap();
        for first_row in (0..rows).step_by(WGMMA_ROWS) {
            let mut accumulators = Vec::with_capacity(products.len());
            for product in products {
                self.current_instruction = Some(product.instruction);
                accumulators.push(self.wgmma_accumulator(block, product, first_row)?);
            }

            block.append_operation(nvvm::wgmma_fence_aligned(&[], &[], &[], false, self.location)?)?;

            for product in products {
                self.current_instruction = Some(product.instruction);
                self.record_uniform_synchronization(SynchronizationEvent::WgmmaFence {
                    accumulator: product.output.owner,
                })?;
            }

            let mut start = 0;
            for (product, accumulator) in products.iter().zip(&mut accumulators) {
                self.current_instruction = Some(product.instruction);
                *accumulator = self.wgmma_issue(block, plan, product, first_row, *accumulator, start, groups)?;
                start += wgmma_issues(&product.inputs[0].r#type);
            }

            for (product, accumulator) in products.iter().zip(accumulators) {
                self.current_instruction = Some(product.instruction);
                self.wgmma_store(block, product.output, first_row, accumulator)?;
            }
        }

        self.barrier(block)
    }

    /// Initializes the accumulator tuple of one thread from the input matrix or zeros. The registers cover the 64
    /// output rows that start at `first_row`.
    fn wgmma_accumulator(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        product: &Wgmma<'_, 'c, 't>,
        first_row: usize,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let Wgmma { initial, output, .. } = *product;
        let columns = output.r#type.dimension(1).value().unwrap();
        let data_type = output.r#type.data_type();
        let element = element_type(self.mlir_context, data_type)?;

        // Each `F16` register holds two adjacent columns of a row, with the earlier one in the low half.
        let packed = data_type == DataType::F16;
        let register_type = if packed { self.mlir_context.signless_integer_type(32).as_ref() } else { element };
        let registers = wgmma_register_count(&output.r#type);
        let accumulator_type = self.mlir_context.llvm_literal_struct_type(&vec![register_type; registers], false)?;
        let mut values = Vec::with_capacity(registers);
        if let Some(initial) = initial {
            self.wgmma_registers(block, first_row, columns, |block, position, index| {
                if !packed {
                    values.push(self.load(block, initial, index)?);
                } else if position % 2 == 0 {
                    let stride = self.index(block, 1)?;
                    values.push(self.pack_pair(block, initial, index, stride)?);
                }
                Ok(())
            })?;
        } else {
            let zero = if data_type == DataType::F32 {
                let zero = self.mlir_context.float_attribute(self.mlir_context.float32_type(), 0.0);
                append(block, arith::constant(zero, self.location)?)?
            } else {
                self.integer(block, 32, 0)?
            };
            values.resize(registers, zero);
        }

        self.tie_registers(block, &values, accumulator_type.as_ref())
    }

    /// Returns a WGMMA accumulator of type `result` whose registers hold `values` before the next fence.
    ///
    /// The NVVM fence takes no register operands. Tie each initial value to its own output register before the fence,
    /// even when all are zero. Otherwise, LLVM can materialize the second accumulator between products, forcing the
    /// assembler to drain the first product before the second can issue.
    pub(super) fn tie_registers(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        values: &[KernelValue<'c, 't>],
        result: TypeRef<'c, 't>,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let outputs = "=r,".repeat(values.len());
        let inputs = (0..values.len()).map(|i| i.to_string()).collect::<Vec<_>>().join(",");
        self.inline_assembly(block, "", &(outputs + &inputs), values, result)
    }

    /// Returns the attributes of an instruction that adds the product of 64 rows and `width` contracted elements to
    /// `columns` columns.
    ///
    /// # Parameters
    ///
    ///   - `columns`: Number of output columns.
    ///   - `width`: Number of contracted elements, which occupy 32 bytes per row.
    ///   - `types`: Element types of the left-hand side input, the right-hand side input and the sum.
    ///   - `contiguous_columns`: Whether consecutive elements of a right-hand side row belong to consecutive output
    ///     columns. The instruction then transposes that input.
    pub(super) fn wgmma_attributes(
        &self,
        columns: usize,
        width: usize,
        types: [nvvm::WgmmaType; 3],
        contiguous_columns: bool,
    ) -> Result<[(&'static str, AttributeRef<'c, 't>); 9], Error> {
        let [left, right, sum] = types;
        let layout = if contiguous_columns { nvvm::MmaLayout::Row } else { nvvm::MmaLayout::Col };
        let shape = nvvm::MmaShape { m: 64, n: columns as i32, k: width as i32 };
        Ok([
            ("shape", self.mlir_context.nvvm_mma_shape_attribute(shape)?.as_ref()),
            ("typeA", self.mlir_context.nvvm_wgmma_type_attribute(left)?.as_ref()),
            ("typeB", self.mlir_context.nvvm_wgmma_type_attribute(right)?.as_ref()),
            ("typeD", self.mlir_context.nvvm_wgmma_type_attribute(sum)?.as_ref()),
            ("scaleD", self.mlir_context.nvvm_wgmma_scale_out_attribute(nvvm::WgmmaScaleOut::One)?.as_ref()),
            ("scaleA", self.mlir_context.nvvm_wgmma_scale_in_attribute(nvvm::WgmmaScaleIn::One)?.as_ref()),
            ("scaleB", self.mlir_context.nvvm_wgmma_scale_in_attribute(nvvm::WgmmaScaleIn::One)?.as_ref()),
            ("layoutA", self.mlir_context.nvvm_mma_layout_attribute(nvvm::MmaLayout::Row)?.as_ref()),
            ("layoutB", self.mlir_context.nvvm_mma_layout_attribute(layout)?.as_ref()),
        ])
    }

    /// Issues the native instructions of one contraction in order for the 64 output rows that start at `first_row`.
    /// `start` counts the groups issued by a preceding independent product, if any. Only the final issue of the
    /// sequence drains the group queue.
    #[allow(clippy::too_many_arguments)]
    fn wgmma_issue(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        plan: &Plan,
        product: &Wgmma<'_, 'c, 't>,
        first_row: usize,
        mut accumulator: KernelValue<'c, 't>,
        start: usize,
        groups: usize,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let Wgmma { instruction, inputs, output, .. } = *product;
        let order = plan.choices.wgmma().get(&instruction);
        let scratch = product.packed;
        let columns = output.r#type.dimension(1).value().unwrap();
        let data_type = output.r#type.data_type();

        let width = wgmma_issue_width(inputs[0].r#type.data_type());
        let issues = wgmma_issues(&inputs[0].r#type);
        let layouts = [0, 1].map(|side| {
            let (owner, data_type) = (inputs[side].owner, inputs[side].r#type.data_type());
            if let Some(copies) = product.transfers {
                let [rows, columns] = copies[side].shape();
                TileLayout::swizzled_matrix(owner, rows, columns, side == 1, data_type)
            } else {
                let rows = output.r#type.dimension(side).value().unwrap();
                TileLayout::packed_matrix(owner, rows, issues * width, data_type)
            }
        });
        let descriptors = [
            self.mma_descriptor(block, scratch[0], layouts[0].wgmma_descriptor())?,
            self.mma_descriptor(block, scratch[1], layouts[1].wgmma_descriptor())?,
        ];
        let [left_type, right_type] = [0, 1].map(|index| match inputs[index].r#type.data_type() {
            DataType::I8 => nvvm::WgmmaType::S8,
            DataType::F16 => nvvm::WgmmaType::F16,
            DataType::BF16 => nvvm::WgmmaType::Bf16,
            DataType::F8E4M3FN => nvvm::WgmmaType::E4m3,
            DataType::F8E5M2 => nvvm::WgmmaType::E5m2,
            _ => unreachable!(),
        });

        let accumulation_type = match data_type {
            DataType::I32 => nvvm::WgmmaType::S32,
            DataType::F16 => nvvm::WgmmaType::F16,
            DataType::F32 => nvvm::WgmmaType::F32,
            _ => unreachable!(),
        };

        let attributes = self.wgmma_attributes(
            columns,
            width,
            [left_type, right_type, accumulation_type],
            layouts[1].contiguous_columns(),
        )?;

        for issue in 0..issues {
            // Each issue starts at the next 32 bytes of the contraction. Packed inputs are the same distance apart.
            let mut offsets = layouts.map(|layout| layout.offset(issue, 32 / width));
            offsets[0] += layouts[0].row_offset(first_row);
            let offset = self.integer(block, 64, offsets[0] as u64)?;
            let left = append(block, arith::addi(descriptors[0], offset, self.location)?)?;
            let offset = if offsets[1] == offsets[0] { offset } else { self.integer(block, 64, offsets[1] as u64)? };
            let right = append(block, arith::addi(descriptors[1], offset, self.location)?)?;
            accumulator = append(
                block,
                nvvm::wgmma_mma_async(
                    &[accumulator, left, right],
                    &[accumulator.r#type()?],
                    &attributes,
                    false,
                    self.location,
                )?,
            )?;

            let reduction = ArraySliceAxis::new(issue * width, width, 1);
            self.record_uniform_synchronization(SynchronizationEvent::WgmmaIssue {
                accumulator: output.owner,
                left: (
                    inputs[0].owner,
                    ArrayReferenceTransform::Slice {
                        axes: vec![ArraySliceAxis::new(first_row, WGMMA_ROWS, 1), reduction],
                    },
                ),
                right: (
                    inputs[1].owner,
                    ArrayReferenceTransform::Slice { axes: vec![reduction, ArraySliceAxis::new(0, columns, 1)] },
                ),
            })?;

            // An explicit order replaces both the groups and the waits of the enclosing pipeline.
            let step = match order {
                Some(order) => order.steps()[issue],
                None => WgmmaStep::for_stages(start + issue, groups, self.mma_stages),
            };
            let wait = match step {
                WgmmaStep::Issue => continue,
                WgmmaStep::Commit => None,
                WgmmaStep::CommitAndWait(remaining) => Some(remaining),
            };

            block.append_operation(nvvm::wgmma_commit_group_sync_aligned(&[], &[], &[], false, self.location)?)?;
            self.record_uniform_synchronization(SynchronizationEvent::WgmmaCommit)?;
            if let Some(remaining) = wait {
                self.wgmma_wait(block, remaining)?;
            }
        }

        Ok(accumulator)
    }

    /// Writes the completed accumulator registers of one product to the 64 rows of its output buffer that start at
    /// `first_row`.
    fn wgmma_store(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        output: &Buffer<'c, 't>,
        first_row: usize,
        accumulator: KernelValue<'c, 't>,
    ) -> Result<(), Error> {
        let columns = output.r#type.dimension(1).value().unwrap();
        let data_type = output.r#type.data_type();
        let element = element_type(self.mlir_context, data_type)?;
        let packed = data_type == DataType::F16;
        let register_type = if packed { self.mlir_context.signless_integer_type(32).as_ref() } else { element };
        self.wgmma_registers(block, first_row, columns, |block, position, index| {
            let register = if packed { position / 2 } else { position };
            let mut value = append(
                block,
                llvm::extract_value(
                    accumulator,
                    register_type,
                    self.mlir_context.dense_i64_array_attribute(&[register as i64])?.as_ref(),
                    self.location,
                )?,
            )?;
            if packed {
                let shift = self.integer(block, 32, position as u64 % 2 * 16)?;
                let bits = append(block, arith::shrui(value, shift, self.location)?)?;
                let half =
                    append(block, arith::trunci(bits, self.mlir_context.signless_integer_type(16), self.location)?)?;
                value = append(block, arith::bitcast(half, element, self.location)?)?;
            }

            self.store(block, output, index, value)
        })
    }

    /// Visits each accumulator element of the calling thread with its position and its flat index in the row-major
    /// matrix. The thread reads its initial values and writes its results in the same order. An element of 32 bits
    /// fills the register at its position. Two consecutive `F16` elements share a register. The registers belong to the
    /// 64 rows that start at `first_row`.
    fn wgmma_registers(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        first_row: usize,
        columns: usize,
        mut visit: impl FnMut(&mut DetachedBlock<'c, 't>, usize, KernelValue<'c, 't>) -> Result<(), Error>,
    ) -> Result<(), Error> {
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
            let row_offset = self.index(block, first_row + (register / 2 % 2) * 8)?;
            let column_offset = self.index(block, (register / 4) * 8 + register % 2)?;
            let row = append(block, arith::addi(row_base, row_offset, self.location)?)?;
            let column = append(block, arith::addi(column_base, column_offset, self.location)?)?;
            let index = self.row_major_index(block, row, width, column)?;
            visit(block, register, index)?;
        }

        Ok(())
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

    /// Returns the position of an element in the packed layout with 8-row atoms and `swizzle` bytes per row, as shown
    /// for 32 bytes in the [module documentation](self).
    ///
    /// The result counts elements from the start of the packed matrix. The first 16-byte sector of each atom is aligned
    /// to the period of the swizzle, so the same calculation works for every atom. The matrix must therefore start at a
    /// multiple of `8 * swizzle` bytes.
    ///
    /// # Parameters
    ///
    ///   - `major`: Index along the dimension that is not contracted, i.e., the row of a left-hand side input or the
    ///     column of a right-hand side input.
    ///   - `reduction`: Index along the contracting dimension.
    ///   - `contraction`: Extent of the contracting dimension in elements. Each row must fill whole atoms.
    ///   - `element_bytes`: Size of an element in bytes. Callers that move packed bytes pass one and count the other
    ///     arguments in bytes.
    ///   - `swizzle`: Number of contraction bytes in each row of an atom, which is 16, 32, 64 or 128. A single 16-byte
    ///     sector needs no swizzle.
    pub(super) fn swizzled_index(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        major: KernelValue<'c, 't>,
        reduction: KernelValue<'c, 't>,
        contraction: usize,
        element_bytes: usize,
        swizzle: usize,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let eight = self.index(block, 8)?;
        let row_elements = self.index(block, swizzle / element_bytes)?;
        let atom_elements = self.index(block, 8 * swizzle / element_bytes)?;
        let reduction_atoms = self.index(block, contraction / (swizzle / element_bytes))?;
        let major_atom = append(block, arith::divui(major, eight, self.location)?)?;
        let reduction_atom = append(block, arith::divui(reduction, row_elements, self.location)?)?;
        let atom = self.row_major_index(block, major_atom, reduction_atoms, reduction_atom)?;
        let atom_start = append(block, arith::muli(atom, atom_elements, self.location)?)?;
        let atom_row = append(block, arith::remui(major, eight, self.location)?)?;
        let atom_column = append(block, arith::remui(reduction, row_elements, self.location)?)?;
        let local = self.row_major_index(block, atom_row, row_elements, atom_column)?;
        let packed = append(block, arith::addi(atom_start, local, self.location)?)?;

        // XOR the sector number with the 128-byte group within the atom. For 32 bytes this uses only bit 7.
        let group_elements = self.index(block, 128 / element_bytes)?;
        let sector_elements = self.index(block, 16 / element_bytes)?;
        let sectors = self.index(block, swizzle / 16)?;
        let group = append(block, arith::divui(packed, group_elements, self.location)?)?;
        let local_group = append(block, arith::remui(group, sectors, self.location)?)?;
        let bits = append(block, arith::muli(local_group, sector_elements, self.location)?)?;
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

    /// Copies the inputs of all products with [transfers](Wgmma::transfers) from global memory into their packed
    /// buffers and publishes every packed input to the asynchronous proxy.
    ///
    /// All copies belong to one transaction, which a pair of products shares. A matrix that the preceding product
    /// already transfers is skipped. The events show the same protocol to the synchronization checker.
    ///
    /// ```text
    /// thread 0        initialize   fence   barrier   expect, copy inputs, wait   barrier   invalidate
    /// other threads                fence   barrier                               barrier
    /// ```
    ///
    /// The first fence and barrier also cover what the threads packed for a product without transfers. TMA and WGMMA
    /// both access shared memory through the asynchronous proxy, so the inputs need no other fence after the wait.
    fn wgmma_transfer(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        products: &[Wgmma<'_, 'c, 't>],
        barrier: KernelValue<'c, 't>,
    ) -> Result<(), Error> {
        let mut copies = Vec::with_capacity(2 * products.len());
        let mut events = Vec::with_capacity(2 * products.len());
        let owner = products[0].output.owner;
        let mut previous: Option<&Wgmma<'_, 'c, 't>> = None;
        for product in products {
            for (position, matrix) in product.transfers.into_iter().flatten().enumerate() {
                let packed = product.packed[position];
                if previous.is_some_and(|previous| previous.packed[position] == packed) {
                    continue;
                }

                let input = product.inputs[position];
                let Storage::View(view) = &input.storage else { unreachable!() };
                let ScalarView::Tile { window, .. } = view.as_ref() else { unreachable!() };
                copies.push((matrix, window, self.shared_pointer(block, packed)?));

                // The parameter is read-only, so any window of the same shape represents the source.
                let axes = matrix.shape().map(|extent| ArraySliceAxis::new(0, extent, 1)).to_vec();
                let tile = ArrayReferenceTransform::Slice { axes };
                events.push(SynchronizationEvent::TmaCopy {
                    barrier: owner,
                    source: (window.buffer.owner, tile.clone()),
                    destination: (input.owner, tile),
                });
            }
            previous = Some(product);
        }

        let barrier = self.shared_pointer(block, barrier)?;
        self.record_synchronization(
            None,
            0,
            SynchronizationEvent::InitializeBarrier { barrier: owner, arrival_count: 1 },
        )?;
        self.record_uniform_synchronization(SynchronizationEvent::AsyncProxyFence)?;
        self.initialize_barrier(block, barrier)?;

        let bytes = copies.iter().map(|(matrix, _, _)| matrix.bytes()).sum();
        self.record_synchronization(None, 0, SynchronizationEvent::ArriveExpectTransaction { barrier: owner, bytes })?;

        for event in events {
            self.record_synchronization(None, 0, event)?;
        }

        self.record_synchronization(None, 0, SynchronizationEvent::WaitBarrier { barrier: owner, generation: 0 })?;
        self.with_participants(block, Participants::FirstThread, |lowering, body| {
            lowering.transfer_matrices(body, &copies, barrier, TmaLoad::Tile)
        })?;
        self.barrier(block)?;

        // The checker accepts the invalidation only after a block barrier has published the completion, so it cannot
        // join the transaction above as in `stage_matrices`.
        self.record_synchronization(None, 0, SynchronizationEvent::InvalidateBarrier { barrier: owner })?;
        self.with_participants(block, Participants::FirstThread, |lowering, body| {
            body.append_operation(nvvm::mbarrier_inval(&[barrier], &[], &[], false, lowering.location)?)?;
            Ok(())
        })
    }

    /// Packs the WGMMA inputs with the contracting dimension varying fastest, applying any scales and skipping matrices
    /// already packed for the preceding product. Transposing the right-hand side input makes the descriptor stride
    /// advance by eight columns there and by eight rows on the left-hand side.
    ///
    /// The threads of the block divide the elements. The caller must fence the writes for the asynchronous proxy and
    /// issue a block barrier before any thread issues a product.
    fn wgmma_pack(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        product: &Wgmma<'_, 'c, 't>,
        previous: Option<&Wgmma<'_, 'c, 't>>,
    ) -> Result<(), Error> {
        let contraction = product.inputs[0].r#type.dimension(1).value().unwrap();
        for (position, source) in product.inputs.into_iter().enumerate() {
            let scratch = product.packed[position];
            if previous.is_some_and(|previous| previous.packed[position] == scratch) {
                continue;
            }

            let dimensions = shape(&source.r#type)?;
            let element_bytes = source.r#type.data_type().bit_width() / 8;
            self.distributed(block, dimensions.iter().product(), |lowering, body, index| {
                let width = lowering.index(body, dimensions[1])?;
                let row = append(body, arith::divui(index, width, lowering.location)?)?;
                let column = append(body, arith::remui(index, width, lowering.location)?)?;
                let (major, reduction) = if position == 0 { (row, column) } else { (column, row) };
                let swizzled = lowering.swizzled_index(body, major, reduction, contraction, element_bytes, 32)?;

                let mut value = lowering.load(body, source, index)?;
                if let Some(scale) = product.scales[position] {
                    let scale_shape = shape(&scale.r#type)?;
                    let scale_width = lowering.index(body, scale_shape[1])?;
                    let block_size = contraction / scale_shape[if position == 0 { 1 } else { 0 }];
                    let block_size = lowering.index(body, block_size)?;
                    let (scale_row, scale_column) = if position == 0 {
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

    use ryft_core::{
        Add, ArrayIrOperation, ArrayOperation, Context as CoreContext, EagerContext, EmptyRegionDriver,
        InterpretableOperation, ReferenceRead, ReferenceWrite, bf16,
    };
    use ryft_kernels::{
        BoundaryPolicy, Grid, GridAxis, KernelCallOperation, KernelCompiler, KernelCompilerConfiguration,
        KernelContextExtension, KernelDefinition, KernelOperation, KernelParameter, KernelParameterAccess,
        KernelSchedule, KernelSetting, MappingExpression, ParameterWindow,
    };
    use ryft_macros::kernel;
    use ryft_mlir::{BlockArgumentRef, Context, IntegerAttributeRef, Module, Operation, Region, Value, ValueRef};

    #[cfg(feature = "xla")]
    use ryft_core::{Array, ConvertElementType, DotDimensionNumbers, Typed};

    use crate::kernels::gpu::authoring::{ExplicitKernel, trace_event};
    use crate::kernels::gpu::lowering::module::TmaWindow;
    use crate::kernels::gpu::lowering::tests::{assert_serializes, deserialize, evaluate, integer_constant, producer};
    use crate::kernels::gpu::lowering::{module, serialize};
    use crate::kernels::gpu::operations::GpuOperation;
    use crate::kernels::gpu::scheduling::{LoopSchedule, LoopWork, Schedule};
    use crate::kernels::gpu::tests::{
        accumulator_call, is_named, named_operations, operations, warp_mma_definition, wgmma_accumulate_definition,
    };
    use crate::kernels::gpu::{Compiler, Mma, Options, Target, accumulation_type};

    #[cfg(feature = "xla")]
    use crate::kernels::gpu::tests::{attention_inputs, check_gpu_kernel, gpu_binding, gpu_session};

    use super::*;

    /// Stages the same matrix product through either the native extension or the portable operation.
    fn definition(
        operation: KernelOperation<GpuOperation>,
        data_types: [DataType; 2],
        contraction: usize,
        columns: usize,
    ) -> KernelDefinition<GpuOperation> {
        let left = ArrayType::new_static(data_types[0], [64, contraction]);
        let right = ArrayType::new_static(data_types[1], [contraction, columns]);
        let output = ArrayType::new_static(accumulation_type(data_types[0], None), [64, columns]);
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

    /// Multiplies matrices whose left-hand side input can have any multiple of 64 rows.
    #[kernel(crate = "ryft_kernels", extension = self::GpuOperation)]
    fn product(
        #[input(data_type = BF16, rank = 2)] left: &Array,
        #[input(data_type = BF16, rank = 2)] right: &Array,
        #[output(data_type = F32, shape = [left.shape()[0], right.shape()[1]])] output: &mut Array,
    ) {
        output.store(left.load().dot::<f32>(right.load()));
    }

    /// Multiplies by a matrix whose rows contract.
    #[kernel(crate = "ryft_kernels", extension = self::GpuOperation)]
    fn transposed_product(
        #[input(data_type = BF16, rank = 2)] left: &Array,
        #[input(data_type = BF16, rank = 2)] right: &Array,
        #[output(data_type = F32, shape = [left.shape()[0], right.shape()[0]])] output: &mut Array,
    ) {
        output.store(left.load().dot::<f32>(right.load().transpose([1, 0])));
    }

    /// Two adjacent products sharing the left matrix. The accumulating case shares both matrices and
    /// reads a separate initial value. The dependent case uses the first result as that initial value.
    #[derive(Clone, Copy)]
    enum WgmmaPair {
        Explicit,
        Portable,
        Accumulating,
        Dependent,
    }

    fn wgmma_pair(columns: usize, pair: WgmmaPair) -> KernelDefinition<GpuOperation> {
        let input = |shape| {
            KernelParameter::whole_array(ArrayType::new_static(DataType::BF16, shape), KernelParameterAccess::ReadOnly)
                .unwrap()
        };
        let result = ArrayType::new_static(DataType::F32, [64, columns]);
        let third = if matches!(pair, WgmmaPair::Accumulating) {
            KernelParameter::whole_array(result.clone(), KernelParameterAccess::ReadOnly).unwrap()
        } else {
            input([32, columns])
        };
        let output = KernelParameter::whole_array(result, KernelParameterAccess::WriteOnly).unwrap();
        let parameters = vec![input([64, 32]), input([32, columns]), third, output.clone(), output];
        let call = KernelCallOperation::new(Grid::empty(), parameters).unwrap();

        KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            let left = references[0].read()?;
            let right = references[1].read()?;
            let other = references[2].read()?;
            let operation = if matches!(pair, WgmmaPair::Portable) {
                let dot = DotOperation::matmul().with_accumulation_type(DataType::F32);
                KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Dot(dot)))
            } else {
                KernelOperation::Extension(GpuOperation::Wgmma { accumulate: false })
            };
            let first = context.bind(operation.clone(), vec![], &[left.clone(), right.clone()])?;
            let accumulate = KernelOperation::Extension(GpuOperation::Wgmma { accumulate: true });
            let second = match pair {
                WgmmaPair::Accumulating => context.bind(accumulate, vec![], &[other, left, right])?,
                WgmmaPair::Dependent => context.bind(accumulate, vec![], &[first[0].clone(), left, other])?,
                _ => context.bind(operation, vec![], &[left, other])?,
            };
            references[3].write(&first[0])?;
            references[4].write(&second[0])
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

    /// Consecutive products of `BF16` matrices. Product `i` has shape `[64, 32] × [32, columns[i]]` and reads
    /// parameters `2 * i` and `2 * i + 1`. If `shared` is true, all products read the left matrix of the first one.
    fn wgmma_products(columns: &[usize], shared: bool) -> KernelDefinition<GpuOperation> {
        let input = |shape| {
            KernelParameter::whole_array(ArrayType::new_static(DataType::BF16, shape), KernelParameterAccess::ReadOnly)
                .unwrap()
        };
        let mut parameters = columns.iter().flat_map(|&n| [input([64, 32]), input([32, n])]).collect::<Vec<_>>();
        parameters.extend(columns.iter().map(|&n| {
            let result = ArrayType::new_static(DataType::F32, [64, n]);
            KernelParameter::whole_array(result, KernelParameterAccess::WriteOnly).unwrap()
        }));

        KernelDefinition::trace(KernelCallOperation::new(Grid::empty(), parameters).unwrap(), |(references, _)| {
            let mut inputs = Vec::new();
            for index in 0..columns.len() {
                let left = if shared && index > 0 { Clone::clone(&inputs[0]) } else { references[2 * index].read()? };
                inputs.extend([left, references[2 * index + 1].read()?]);
            }

            // Consecutive products can form pairs.
            let mut results = Vec::new();
            for inputs in inputs.chunks(2) {
                let operation = KernelOperation::Extension(GpuOperation::Wgmma { accumulate: false });
                results.extend(references[0].context().bind(operation, vec![], inputs)?);
            }
            for (output, result) in references[2 * columns.len()..].iter().zip(&results) {
                output.write(result)?;
            }

            Ok(())
        })
        .unwrap()
    }

    /// Returns the constant fields and the offset of both descriptors of each issue, in units of 16 bytes. The checks
    /// cover the encoding of the address.
    fn wgmma_descriptors(module: &Module<'_, '_>) -> Vec<(u64, usize)> {
        let mut descriptors = Vec::new();
        for operation in operations(module) {
            if operation.name().as_str() != Ok("nvvm.wgmma.mma_async") {
                continue;
            }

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
                descriptors.push((fields, integer_constant(addition.operand_value(1).unwrap()) as usize));
            }
        }
        descriptors
    }

    /// Checks both descriptors and the accumulator stores for two 32-byte groups. The samples address row four of the
    /// second atom in each packed input. The right matrix has transposed storage.
    fn assert_wgmma_layout(module: &Module<'_, '_>, samples: [usize; 2], expected: [usize; 2]) {
        let mut packed = Vec::new();
        let mut stores = Vec::new();
        for operation in operations(module) {
            if operation.name().as_str() == Ok("memref.store") {
                let index = operation.operand_value(2).unwrap();
                if index.cast::<BlockArgumentRef>().is_none() && producer(index).name().as_str() == Ok("arith.xori") {
                    packed.push(index_at(index, samples[packed.len()], 0));
                }
                let value = producer(operation.operand_value(0).unwrap());
                if value.name().as_str() == Ok("llvm.extractvalue") {
                    let register = value.dense_integer_64_array_attribute("position").unwrap();
                    assert_eq!(register.len(), 1);
                    assert_eq!(register.value(0), stores.len() as i64);
                    stores.push(index_at(index, 0, 43));
                }
            }
        }

        assert_eq!(packed, expected);
        let fields = 0xc000_0020_0000_0000;
        assert_eq!(wgmma_descriptors(module), [(fields, 0), (fields, 0), (fields, 16), (fields, 16)]);

        // Thread 43 is thread 11 of warp 1. It owns rows 18 and 26, columns 6 and 7 in each 8-column tile.
        assert_eq!(stores, [294, 295, 422, 423, 302, 303, 430, 431]);
    }

    /// Stages a `BF16` product of 64×32 and 32×16 matrices with separate scales for blocks of both inputs.
    fn scaled_definition() -> KernelDefinition<GpuOperation> {
        let types = [
            ArrayType::new_static(DataType::BF16, [64, 32]),
            ArrayType::new_static(DataType::BF16, [32, 16]),
            ArrayType::new_static(DataType::BF16, [64, 2]),
            ArrayType::new_static(DataType::BF16, [4, 16]),
            ArrayType::new_static(DataType::F32, [64, 16]),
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
        KernelDefinition::trace(call, |(references, _)| {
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
        .unwrap()
    }

    #[test]
    fn test_validate_warp() {
        let dot = DotOperation::matmul().with_accumulation_type(DataType::F32);
        for (threads, rows, columns, contraction, data_types) in [
            (48, 16, 8, 16, [DataType::BF16; 2]),
            (32, 0, 8, 16, [DataType::BF16; 2]),
            (32, 17, 8, 16, [DataType::F16; 2]),
            (32, 16, 4, 16, [DataType::BF16; 2]),
            (32, 16, 8, 8, [DataType::F16; 2]),
            (32, 16, 8, 16, [DataType::F32; 2]),
            (32, 16, 8, 16, [DataType::F8E4M3FN; 2]),
        ] {
            let launch = Launch::new(threads).unwrap();
            let inputs = [
                ArrayType::new_static(data_types[0], [rows, contraction]),
                ArrayType::new_static(data_types[1], [contraction, columns]),
            ];
            let output = ArrayType::new_static(DataType::F32, [rows, columns]);
            assert!(matches!(
                validate_warp(launch, &dot, &inputs, &output),
                Err(Error::Unsupported { operation: "dot", reason })
                    if reason == "`mma.sync` requires whole warps and a product of two `F16` or two `BF16` matrices \
                                  with explicit `F32` accumulation and positive M, N and K. M must be at most 16 or \
                                  divisible by 16, N divisible by 8 and K divisible by 16",
            ));
        }
    }

    #[test]
    fn test_register_limit() {
        // `ptxas` divides the registers of a block among a multiple of 128 threads.
        for (threads, expected) in [(32, 255), (128, 255), (160, 255), (256, 255), (257, 168), (288, 168), (384, 168)] {
            assert_eq!(register_limit(threads), expected);
        }
        assert_eq!((register_limit(385), register_limit(512), register_limit(544)), (128, 128, 96));
    }

    #[test]
    fn test_peak_registers() {
        // Two loads and their product, whose store precedes a third load.
        let parameter = |shape, data_type, access| {
            KernelParameter::whole_array(ArrayType::new_static(data_type, shape), access).unwrap()
        };
        let parameters = vec![
            parameter([64, 64], DataType::BF16, KernelParameterAccess::ReadOnly),
            parameter([64, 64], DataType::BF16, KernelParameterAccess::ReadOnly),
            parameter([64, 64], DataType::F32, KernelParameterAccess::WriteOnly),
        ];
        let call = KernelCallOperation::new(Grid::empty(), parameters).unwrap();
        let definition: KernelDefinition<GpuOperation> = KernelDefinition::trace(call, |(references, _)| {
            let dot = DotOperation::matmul().with_accumulation_type(DataType::F32);
            let operation = KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Dot(dot)));
            let inputs = [references[0].read()?, references[1].read()?];
            let product = references[0].context().bind(operation, vec![], &inputs)?;
            references[2].write(&product[0])?;
            references[0].read()?;
            Ok(())
        })
        .unwrap();

        let body = definition.body().entry_region_ref();
        assert_eq!(body.instructions().len(), 5);
        let peak = |sizes: [Option<[usize; 2]>; 5]| peak_registers(body, |index, _| sizes[index]);

        // Both inputs are live until the product, which also needs temporary registers.
        assert_eq!(peak([Some([10, 0]), Some([20, 0]), Some([5, 3]), None, None]), 38);
        assert_eq!(peak([Some([10, 0]), None, Some([5, 3]), None, None]), 18);

        // The store does not end the product, but the product ends its inputs.
        assert_eq!(peak([Some([10, 0]), Some([20, 0]), Some([5, 3]), None, Some([40, 0])]), 45);

        // Inputs of an instruction whose output needs no registers also stay live.
        assert_eq!(peak([Some([10, 0]), Some([20, 0]), None, None, Some([40, 0])]), 70);
        assert_eq!(peak([None; 5]), 0);
    }

    #[test]
    fn test_lowering_warp_matmul() {
        let dot = DotOperation::matmul().with_accumulation_type(DataType::F32);
        let operation = KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Dot(dot)));
        for (data_type, intrinsic, input) in [
            (DataType::BF16, "llvm.nvvm.mma.m16n8k16.row.col.bf16", "i32"),
            (DataType::F16, "llvm.nvvm.mma.m16n8k16.row.col.f32.f32", "vector<2xf16>"),
        ] {
            let definition = definition(operation.clone(), [data_type; 2], 32, 24);
            let kernel = definition.verify().unwrap();
            let options = Options::default().with_launch(Launch::new(160).unwrap()).with_mma(Mma::Warp);
            for (major, minor) in [(10, 0), (12, 0), (12, 1)] {
                let target = Target::new(major, minor).unwrap();
                let context = Context::new();
                let module = Compiler.module(&context, &kernel, &target, &options, &KernelSchedule::default()).unwrap();
                let [mma] = named_operations(&module, "llvm.call_intrinsic");
                assert_eq!(mma.string_attribute("intrin").unwrap().string().as_str(), Ok(intrinsic));
                assert_eq!(mma.operand_count(), 10);
                for index in 0..6 {
                    assert_eq!(mma.operand_value(index).unwrap().r#type().unwrap().to_string(), input);
                }
                assert_eq!(mma.result_type(0).unwrap().to_string(), "!llvm.struct<(f32, f32, f32, f32)>");

                // Warp one visits fragments 1, 6 and 11. Lane 11 writes the last column pair of rows 2 and 10.
                let stores = operations(&module)
                    .into_iter()
                    .filter(|operation| {
                        operation.name().as_str() == Ok("memref.store")
                            && producer(operation.operand_value(0).unwrap()).name().as_str() == Ok("scf.for")
                    })
                    .map(|operation| operation.operand_value(2).unwrap())
                    .collect::<Vec<_>>();
                let indices = stores.iter().map(|&index| index_at(index, 11, 43)).collect::<Vec<_>>();
                assert_eq!(indices, [50 * 24 + 22, 50 * 24 + 23, 58 * 24 + 22, 58 * 24 + 23]);

                // The five warps divide the twelve fragments, so each element has exactly one owner.
                let mut elements = (0..12)
                    .flat_map(|tile| (0..32).map(move |lane| (tile, 32 * (tile % 5) + lane)))
                    .flat_map(|(tile, thread)| stores.iter().map(move |&index| index_at(index, tile, thread)))
                    .collect::<Vec<_>>();
                elements.sort_unstable();
                assert_eq!(elements, (0..64 * 24).collect::<Vec<_>>());
                assert_serializes(&module);
            }
        }
    }

    #[test]
    fn test_lowering_warp_matmul_transposed_inputs() {
        /// A deferred product must retain the contracting axes of both inputs.
        #[kernel(crate = "ryft_kernels")]
        fn update(
            #[input(data_type = BF16, rank = 2)] left: &Array,
            #[input(data_type = BF16, rank = 2)] right: &Array,
            #[inout(data_type = F32, rank = 2)] result: &mut Array,
        ) {
            let sum = result.load();
            result.store(sum + left.load().dot::<f32>(right.load(), contracting = ([0], [1])));
        }

        let left = ArrayType::new_static(DataType::BF16, [32, 11]);
        let right = ArrayType::new_static(DataType::BF16, [8, 32]);
        let sum = ArrayType::new_static(DataType::F32, [11, 8]);
        let definition = update::definition(&left, &right, &sum).unwrap();
        let kernel = definition.verify().unwrap();
        let context = Context::new();
        let target = Target::new(10, 0).unwrap();
        let options = Options::default().with_mma(Mma::Warp);
        let module = Compiler.module(&context, &kernel, &target, &options, &KernelSchedule::default()).unwrap();

        // Lane 11 reads rows 2 and 10 of the logical left matrix and column 2 of the right matrix. Along the
        // contraction it reads pairs 6–7 and 14–15, with strides of 11 and 1 respectively.
        let [mma] = named_operations(&module, "llvm.call_intrinsic");
        let reduction = mma.parent_operation().unwrap();
        let indices = operations(&module)
            .into_iter()
            .filter(|op| op.name().as_str() == Ok("memref.load") && op.parent_operation().unwrap() == reduction)
            .map(|op| index_at(op.operand_value(1).unwrap(), 0, 11))
            .collect::<Vec<_>>();
        assert_eq!(indices, [68, 79, 76, 87, 156, 167, 164, 175, 70, 71, 78, 79]);
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_warp_matmul_short_rows() {
        /// The final addition can consume the product in registers.
        #[kernel(crate = "ryft_kernels")]
        fn update(
            #[input(data_type = BF16, rank = 2)] left: &Array,
            #[input(data_type = BF16, rank = 2)] right: &Array,
            #[inout(data_type = F32, rank = 2)] result: &mut Array,
        ) {
            let sum = result.load();
            result.store(sum + left.load().dot::<f32>(right.load()));
        }

        let context = Context::new();
        let target = Target::new(10, 0).unwrap();
        let options = Options::default().with_mma(Mma::Warp);
        for (rows, contraction, columns, threads) in
            [(1, 16, 8, 32), (4, 128, 16, 64), (4, 16, 128, 512), (8, 16, 8, 32), (11, 16, 136, 512)]
        {
            let left = ArrayType::new_static(DataType::BF16, [rows, contraction]);
            let right = ArrayType::new_static(DataType::BF16, [contraction, columns]);
            let sum = ArrayType::new_static(DataType::F32, [rows, columns]);
            let definition = update::definition(&left, &right, &sum).unwrap();
            let kernel = definition.verify().unwrap();

            let schedule = KernelSchedule::new();
            let report = Compiler.report(&kernel, &target, &options, &schedule);
            assert_eq!(report.settings()["threads_per_block"], KernelSetting::Applied(threads.to_string()));

            let module = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();
            let [mma] = named_operations(&module, "llvm.call_intrinsic");
            let reduction = mma.parent_operation().unwrap().unwrap();
            assert_eq!(reduction.name().as_str(), Ok("scf.for"));

            // Each group of four lanes supplies one row of each half. Check all lanes in the first tile.
            let ops = operations(&module);
            let loads = ops.iter().filter(|op| {
                op.name().as_str() == Ok("memref.load") && op.parent_operation().unwrap() == Some(reduction)
            });
            let halves = rows.div_ceil(8);
            assert_eq!(loads.clone().count(), 4 * halves + 4);
            for (i, load) in loads.take(4 * halves).enumerate() {
                let half = (i / 2) % halves;
                let offset = 8 * (i / (2 * halves)) + i % 2;
                for thread in 0..32 {
                    let row = (thread / 4 + 8 * half) % rows;
                    let index = index_at(load.operand_value(1).unwrap(), 0, thread);
                    assert_eq!(index, row * contraction + 2 * (thread % 4) + offset);
                }
            }

            // Each valid address in the first eight columns receives one store. The row half and the position
            // within a column pair select the lane's result register.
            let [launch] = named_operations(&module, "gpu.launch");
            let body = launch.region(0).unwrap().blocks().unwrap().next().unwrap().unwrap();
            let lane = body.argument(3).unwrap().as_ref();
            let mut stores = Vec::new();
            for op in ops.iter().filter(|op| op.name().as_str() == Ok("memref.store")) {
                let add = producer(op.operand_value(0).unwrap());
                if add.name().as_str() != Ok("arith.addf") {
                    continue;
                }
                let load = producer(add.operand_value(0).unwrap());
                assert_eq!(load.name().as_str(), Ok("memref.load"));
                assert_eq!(load.operand_value(1).unwrap(), op.operand_value(2).unwrap());
                let parent = op.parent_operation().unwrap().unwrap();
                assert_eq!(load.parent_operation().unwrap(), Some(parent));
                for thread in 0..32 {
                    if parent.name().as_str() != Ok("scf.if")
                        || evaluate(parent.operand_value(0).unwrap(), vec![(lane, thread)]) != 0
                    {
                        let address = index_at(op.operand_value(2).unwrap(), 0, thread);
                        let register = 2 * (address / columns / 8) + address % 2;
                        assert_eq!(add.operand_value(1).unwrap(), reduction.result(register).unwrap().as_ref());
                        stores.push(address);
                    }
                }
            }
            stores.sort_unstable();
            let expected = (0..rows).flat_map(|row| row * columns..row * columns + 8).collect::<Vec<_>>();
            assert_eq!(stores, expected);
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_lowering_warp_matmul_scaled_accumulator() {
        /// A read-only branch scales the old accumulator and adds a short product.
        #[kernel(crate = "ryft_kernels")]
        fn update(
            #[input(data_type = BF16, rank = 2)] left: &Array,
            #[input(data_type = BF16, rank = 2)] right: &Array,
            #[input(data_type = U32, rank = 0)] length: &Array,
            #[inout(data_type = F32, rank = 2)] result: &mut Array,
        ) {
            let mut sum = result.load();
            let count = length.load();
            if count > 0u32 {
                let tile = left.tiles([4, 16]).pad(0.0);
                let masked = select(sum > 0.0, sum * (sum - 1.0).exp(), 0.0);
                let scaled = masked * masked;
                sum = scaled + tile.load([0u32, 0u32]).dot::<f32>(right.load());
            }
            result.store(sum);
        }

        let left = ArrayType::new_static(DataType::BF16, [4, 16]);
        let right = ArrayType::new_static(DataType::BF16, [16, 8]);
        let length = ArrayType::new_static(DataType::U32, []);
        let sum = ArrayType::new_static(DataType::F32, [4, 8]);
        let definition = update::definition(&left, &right, &length, &sum).unwrap();
        let kernel = definition.verify().unwrap();
        let context = Context::new();
        let target = Target::new(10, 0).unwrap();
        let options = Options::default().with_mma(Mma::Warp);
        let module = Compiler.module(&context, &kernel, &target, &options, &KernelSchedule::default()).unwrap();

        let [scale] = named_operations(&module, "math.exp");
        assert_eq!(producer(scale.operand_value(0).unwrap()).name().as_str(), Ok("arith.subf"));
        let selections = operations(&module)
            .into_iter()
            .filter(|op| op.name().as_str() == Ok("arith.select") && op.result_type(0).unwrap().to_string() == "f32")
            .collect::<Vec<_>>();
        assert_eq!(selections.len(), 1);
        assert_eq!(producer(selections[0].operand_value(1).unwrap()).name().as_str(), Ok("arith.mulf"));

        let [mma] = named_operations(&module, "llvm.nvvm.mma.m16n8k16.row.col.bf16");
        let reduction = mma.parent_operation().unwrap().unwrap();
        for (index, sum) in named_operations::<2>(&module, "arith.addf").into_iter().enumerate() {
            let scaled = producer(sum.operand_value(0).unwrap());
            assert_eq!(scaled.name().as_str(), Ok("arith.mulf"));
            assert_eq!(scaled.parent_operation().unwrap(), sum.parent_operation().unwrap());
            assert_eq!(sum.operand_value(1).unwrap(), reduction.result(index).unwrap().as_ref());
        }
        assert_serializes(&module);

        // Giving the ordinary schedule no explicit assignments must preserve both placement and emitted code.
        let work = LoopWork::new(&kernel).unwrap();
        let schedule = KernelSchedule::default();
        let lower = |options: Options| {
            let report = Compiler.report(&kernel, &target, &options, &schedule);
            let module = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();
            (report.settings()["shared_bytes"].clone(), serialize(&module).unwrap())
        };
        let ordinary = lower(options.clone().with_loop_schedule(LoopSchedule::Ordinary));
        let explicit = lower(options.with_loop_schedule(Schedule::ordinary(&work)));
        assert_eq!(ordinary.0, explicit.0);
        assert_eq!(ordinary.1, explicit.1);
    }

    #[test]
    fn test_lowering_warp_matmul_initial_accumulator() {
        let definition = warp_mma_definition([DataType::BF16; 2]);
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap();
        let context = Context::new();
        let module = Compiler
            .module(&context, &kernel, &target, &Options::default(), &KernelSchedule::default())
            .unwrap();
        let [mma] = named_operations(&module, "llvm.call_intrinsic");
        assert_eq!(
            mma.string_attribute("intrin").unwrap().string().as_str(),
            Ok("llvm.nvvm.mma.m16n8k16.row.col.bf16"),
        );

        // The first fragment comes from the accumulator, before either step along K. In the last tile, thread 43 starts
        // with the last pair of columns in rows 18 and 26.
        let contraction = operations(&module)
            .into_iter()
            .find(|operation| operation.name().as_str() == Ok("scf.for") && operation.result_count() == 4)
            .unwrap();
        let addresses = [3, 4, 5, 6].map(|index| {
            let load = producer(contraction.operand_value(index).unwrap());
            assert_eq!(load.name().as_str(), Ok("memref.load"));
            index_at(load.operand_value(1).unwrap(), 3, 11)
        });
        assert_eq!(addresses, [18 * 16 + 14, 18 * 16 + 15, 26 * 16 + 14, 26 * 16 + 15]);
        assert_serializes(&module);

        let options = Options::default().with_launch(Launch::new(48).unwrap());
        let result = Compiler.module(&context, &kernel, &target, &options, &KernelSchedule::default());
        assert!(matches!(
            result.map_err(Error::into_cause),
            Err(Error::Unsupported { operation: "mosaic_gpu.warp_mma", reason })
                if reason == "`mma.sync` requires whole warps",
        ));
    }

    #[cfg(feature = "xla")]
    #[test]
    #[ignore = "requires a GPU with compute capability 9.0 or newer and PJRT_PLUGIN_CUDA_13_LIB"]
    fn test_lowering_warp_matmul_gpu() {
        // All partial sums are exact in `F32`, except for the accumulator that the last products cancel.
        let array = |data_type: DataType, [rows, columns]: [usize; 2], period: usize| {
            let value = |index| ((index + index / 23 + index / 13) % period) as f32 - 3.0;
            let values = Array::matrix(rows, columns, (0..rows * columns).map(value).collect()).unwrap();
            values.convert_element_type(data_type).unwrap()
        };

        let session = gpu_session();
        let options = Options::default().with_mma(Mma::Warp);
        for data_type in [DataType::F16, DataType::BF16] {
            for ([rows, contraction, columns], [left_axis, right_axis], threads) in [
                ([16, 16, 8], [1, 0], Some(32)),
                ([64, 48, 24], [1, 0], Some(32)),
                ([64, 48, 24], [1, 0], Some(160)),
                ([32, 64, 40], [0, 0], None),
                ([32, 64, 40], [1, 1], None),
                ([48, 32, 16], [0, 1], None),
                ([11, 32, 24], [0, 1], None),
            ] {
                let mut left = [rows, contraction];
                left.rotate_left(1 - left_axis);
                let mut right = [contraction, columns];
                right.rotate_left(right_axis);
                let dimensions = DotDimensionNumbers::new(vec![left_axis], vec![right_axis], vec![], vec![]);
                let dot = DotOperation::new(dimensions).with_accumulation_type(DataType::F32);
                let inputs =
                    [array(data_type, left, 9), array(data_type, right, 7), array(DataType::F32, [rows, columns], 11)];

                // The addition consumes the product without storing it first.
                let parameters = [
                    KernelParameterAccess::ReadOnly,
                    KernelParameterAccess::ReadOnly,
                    KernelParameterAccess::ReadWrite,
                ]
                .into_iter()
                .zip(&inputs)
                .map(|(access, input)| KernelParameter::whole_array(input.r#type().into_owned(), access).unwrap())
                .collect();
                let call = KernelCallOperation::new(Grid::empty(), parameters).unwrap();
                let definition = KernelDefinition::trace(call, |(references, _)| {
                    let inputs = [references[0].read()?, references[1].read()?];
                    let operation = ArrayIrOperation::Array(ArrayOperation::Dot(dot.clone()));
                    let product = references[0].context().bind(operation, vec![], &inputs)?;
                    references[2].write(&(references[2].read()? + product[0].clone()))
                })
                .unwrap();
                let options = match threads {
                    Some(threads) => options.clone().with_launch(Launch::new(threads).unwrap()),
                    None => options.clone(),
                };
                let binding = gpu_binding(&session, options, KernelSchedule::default());
                check_gpu_kernel(&session, &definition, binding, &inputs, 0.0);
            }

            // The first step cancels the accumulator exactly. Adding the accumulator to the completed product would
            // round away the contribution of the second step.
            let accumulator = Array::matrix(32, 16, vec![1_048_576.0f32; 32 * 16]).unwrap();
            let left = Array::matrix(32, 32, vec![256.0f32; 32 * 32]).unwrap().convert_element_type(data_type).unwrap();
            let mut right = vec![1.0f32 / 65_536.0; 32 * 16];
            right[..16 * 16].fill(-256.0);
            let right = Array::matrix(32, 16, right).unwrap().convert_element_type(data_type).unwrap();
            let definition = warp_mma_definition([data_type; 2]);
            let binding = gpu_binding(&session, Options::default(), KernelSchedule::default());
            check_gpu_kernel(&session, &definition, binding, &[accumulator, left, right], 0.0);
        }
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

        for (rows, contraction, columns) in
            [(0, 16, 8), (32, 16, 8), (96, 16, 8), (64, 8, 8), (64, 16, 7), (64, 16, 264), (64, 0, 8)]
        {
            let inputs = [
                ArrayType::new_static(DataType::F16, [rows, contraction]),
                ArrayType::new_static(DataType::F16, [contraction, columns]),
            ];
            assert!(matches!(
                requirements(&operation, &inputs, &ArrayType::new_static(DataType::F32, [rows, columns])),
                Err(Error::Unsupported { operation: "dot", reason })
                    if reason == "`wgmma` requires positive `M` divisible by 64, `N` divisible by 8 in [8, 256], and \
                                  positive `K` divisible by 16",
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
        let explicit = KernelOperation::Extension(GpuOperation::Wgmma { accumulate: false });
        let target = Target::new(9, 0).unwrap();
        let defaults = Options::default().with_launch(Launch::new(128).unwrap());
        let options = defaults.clone().with_mma(Mma::Wgmma);

        // Each entry specifies the wait immediately after one commit. Nine groups fit in shared memory but exceed
        // the maximum of eight outstanding groups, even when the operation is selected explicitly.
        let nine_groups = [None, None, None, None, None, None, None, Some(7), Some(0)];
        for (operation, options, data_type, stages, waits, bytes) in [
            (portable.clone(), &options, DataType::F16, 1, &[Some(0), Some(0)][..], 11_264),
            (portable.clone(), &options, DataType::F16, 2, &[None, Some(0)], 11_264),
            (portable, &options, DataType::BF16, 2, &[None, Some(1), Some(0)], 15_872),
            (explicit, &defaults, DataType::BF16, 8, &nine_groups, 43_520),
        ] {
            let definition = definition(operation, [data_type; 2], waits.len() * 16, 8);
            let kernel = definition.verify().unwrap();
            let schedule = KernelSchedule::default().with_pipeline_stages(NonZeroUsize::new(stages).unwrap());
            let mlir_context = Context::new();
            let lowered = module(&mlir_context, &kernel, &target, options, &schedule).unwrap();
            let shared = lowered.shared_memory_bytes();
            let module = lowered.into_module();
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
    fn test_lowering_wgmma_rows() {
        let target = Target::new(9, 0).unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap()).with_mma(Mma::Wgmma);

        // The packed rows hold 64 bytes in two swizzled atoms. A direct transfer stores complete rows of one group.
        for (rows, transposed, tma, row_bytes) in
            [(64, false, false, 64), (128, false, false, 64), (192, true, false, 64), (128, false, true, 64)]
        {
            let (left, right) = (ArrayType::new_static(DataType::BF16, [rows, 32]), [32, 24]);
            let right = ArrayType::new_static(DataType::BF16, if transposed { [24, 32] } else { right });
            let definition = if transposed {
                transposed_product::definition(&left, &right).unwrap()
            } else {
                product::definition(&left, &right).unwrap()
            };
            let context = Context::new();
            let options = options.clone().with_tma(tma);
            let kernel = definition.verify().unwrap();
            let module = Compiler.module(&context, &kernel, &target, &options, &KernelSchedule::default()).unwrap();

            // Every 64 rows repeat both issues. Only the start of the left-hand side input changes.
            let descriptors = wgmma_descriptors(&module);
            let offsets = descriptors.chunks(2).map(|inputs| [inputs[0].1, inputs[1].1]).collect::<Vec<_>>();
            let steps = [offsets[0], offsets[1]];
            let expected =
                (0..rows / 64).flat_map(|part| steps.map(|[left, right]| [left + part * 64 * row_bytes / 16, right]));
            assert_eq!(offsets, expected.collect::<Vec<_>>());
            assert!(descriptors.chunks(2).all(|inputs| inputs[0].0 == descriptors[0].0));

            // Each sequence starts from new registers and completes before the next one.
            let sequence = operations(&module)
                .iter()
                .filter_map(|operation| match operation.name().as_str().unwrap() {
                    "nvvm.wgmma.fence.aligned" => Some("fence"),
                    "nvvm.wgmma.mma_async" => Some("issue"),
                    "nvvm.wgmma.commit.group.sync.aligned" => Some("commit"),
                    "nvvm.wgmma.wait.group.sync.aligned" => Some("wait"),
                    _ => None,
                })
                .collect::<Vec<_>>();
            assert_eq!(sequence, ["fence", "issue", "commit", "wait", "issue", "commit", "wait"].repeat(rows / 64));

            // The 128 threads write every element of the result exactly once.
            let mut elements = vec![0; rows * 24];
            for store in operations(&module).iter().filter(|operation| is_named(operation, "memref.store")) {
                if producer(store.operand_value(0).unwrap()).name().as_str() == Ok("llvm.extractvalue") {
                    for thread in 0..128 {
                        elements[index_at(store.operand_value(2).unwrap(), 0, thread)] += 1;
                    }
                }
            }
            assert!(elements.iter().all(|&count| count == 1));
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_lowering_wgmma_pair() {
        let context = Context::new();
        let target = Target::new(9, 0).unwrap();
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(4).unwrap());
        for pair in [WgmmaPair::Explicit, WgmmaPair::Portable, WgmmaPair::Accumulating] {
            let definition = wgmma_pair(16, pair);
            let kernel = definition.verify().unwrap();
            let options = match pair {
                WgmmaPair::Portable => Options::default().with_mma(Mma::Wgmma),
                _ => Options::default(),
            };
            let plan = Plan::new(&kernel, &target, &options, &schedule).unwrap();
            let (&id, &issues) = plan.wgmma_pairs.first_key_value().unwrap();
            assert_eq!(issues, 4);
            let report = Compiler.report(&kernel, &target, &options, &schedule);
            let setting = format!("wgmma_pair[{},{}]", id.region().index(), id.index());
            assert_eq!(report.settings()[&setting], KernelSetting::Applied("4 issues with a shared final wait".into()));
            assert_eq!(report.effective_schedule(), schedule);

            // A shared matrix is packed only once. The second product can share both matrices and
            // still use a distinct initial accumulator.
            let shared = matches!(pair, WgmmaPair::Accumulating);
            if shared {
                assert!(plan.instruction_scratch[1].1.is_empty());
            } else {
                assert_eq!(plan.instruction_scratch[1].1, [ArrayType::new_static(DataType::BF16, [32 * 16])]);
            }

            let bytes = plan.shared_memory.bytes;
            let schedule = schedule.with_maximum_scratch_bytes(bytes);
            for (stages, expected) in [(2, &[(2, 1), (3, 1), (4, 0)][..]), (4, &[(4, 0)])] {
                let schedule = schedule.with_pipeline_stages(NonZeroUsize::new(stages).unwrap());
                let module = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();
                let [a, b, c, d] = named_operations(&module, "nvvm.wgmma.mma_async");
                assert_eq!(producer(b.operand_value(0).unwrap()), a);
                assert_eq!(producer(d.operand_value(0).unwrap()), c);
                let [first, second] = named_operations(&module, "llvm.inline_asm");
                assert_eq!(producer(a.operand_value(0).unwrap()), first);
                assert_eq!(producer(c.operand_value(0).unwrap()), second);

                // Follows the copies between buffers from `buffer` to a kernel parameter, either back to the source or
                // forward to the destination, and returns the position of that parameter.
                let copies = operations(&module)
                    .into_iter()
                    .filter(|operation| operation.name().as_str() == Ok("memref.store"))
                    .filter_map(|store| {
                        let mut value = producer(store.operand_value(0).unwrap());
                        if value.name().as_str() == Ok("scf.if") {
                            let taken = value.region(0).unwrap().blocks().unwrap().next().unwrap().unwrap();
                            value = producer(taken.terminator().unwrap().unwrap().operand_value(0).unwrap());
                        }
                        let copied = value.name().as_str() == Ok("memref.load");
                        copied.then(|| [value.operand_value(0).unwrap(), store.operand_value(1).unwrap()])
                    })
                    .collect::<Vec<_>>();
                let parameter = |mut buffer, forward: bool| loop {
                    if let Ok(index) = producer(buffer).integer_attribute("mosaic_gpu.from_kernel_arg_idx") {
                        return index.signless_value();
                    }
                    let [from, to] = if forward { [0, 1] } else { [1, 0] };
                    buffer = copies.iter().find(|copy| copy[from] == buffer).unwrap()[to];
                };

                // Both products read the first parameter through one packed copy. Only the accumulating pair also
                // shares the right matrix, and only its second product starts from the third parameter.
                let packed = |mut descriptor| {
                    while producer(descriptor).name().as_str() != Ok("memref.extract_aligned_pointer_as_index") {
                        descriptor = producer(descriptor).operand_value(0).unwrap();
                    }
                    producer(descriptor).operand_value(0).unwrap()
                };
                let inputs =
                    [a, b, c, d].map(|product| [1, 2].map(|input| packed(product.operand_value(input).unwrap())));
                assert_eq!(inputs[0], inputs[1]);
                assert_eq!(inputs[2], inputs[3]);
                assert_eq!(inputs[0][0], inputs[2][0]);
                assert_eq!(inputs[0][1] == inputs[2][1], shared);
                assert_eq!(inputs[0].map(|buffer| parameter(buffer, false)), [0, 1]);
                assert_eq!(inputs[2].map(|buffer| parameter(buffer, false)), [0, if shared { 1 } else { 2 }]);
                for register in 0..8 {
                    let initial = producer(first.operand_value(register).unwrap());
                    assert_eq!(initial.name().as_str(), Ok("arith.constant"));
                    let initial = producer(second.operand_value(register).unwrap());
                    if shared {
                        assert_eq!(initial.name().as_str(), Ok("memref.load"));
                        assert_eq!(parameter(initial.operand_value(0).unwrap(), false), 2);
                    } else {
                        assert_eq!(initial.name().as_str(), Ok("arith.constant"));
                    }
                }

                // The last issue of each product supplies the matching output.
                let mut outputs = Vec::new();
                for store in operations(&module) {
                    if store.name().as_str() == Ok("memref.store") {
                        let result = producer(store.operand_value(0).unwrap());
                        if result.name().as_str() == Ok("llvm.extractvalue") {
                            let product = producer(result.operand_value(0).unwrap());
                            outputs.push((product, parameter(store.operand_value(1).unwrap(), true)));
                        }
                    }
                }
                assert_eq!(outputs, [[(b, 3); 8], [(d, 4); 8]].concat());

                // A fence with no register operands cannot keep LLVM from moving register initialization
                // into the middle of the issue sequence. Both tied tuples must precede the common fence.
                let [fence] = named_operations(&module, "nvvm.wgmma.fence.aligned");
                let preparation = operations(&module)
                    .into_iter()
                    .filter(|operation| [first, second, fence, a].contains(operation))
                    .collect::<Vec<_>>();
                assert_eq!(preparation, [first, second, fence, a]);

                let mut commits = 0;
                let mut waits = Vec::new();
                let mut packed = 0;
                let mut stores = [0; 2];
                for operation in operations(&module) {
                    match operation.name().as_str().unwrap() {
                        "nvvm.wgmma.commit.group.sync.aligned" => commits += 1,
                        "nvvm.wgmma.wait.group.sync.aligned" => {
                            let bound =
                                operation.attribute("group").unwrap().unwrap().cast::<IntegerAttributeRef>().unwrap();
                            waits.push((commits, bound.signless_value()));
                        }
                        "memref.store" => {
                            let index = operation.operand_value(2).unwrap();
                            if index.cast::<BlockArgumentRef>().is_none()
                                && producer(index).name().as_str() == Ok("arith.xori")
                            {
                                packed += 1;
                            }
                        }
                        "llvm.extractvalue" => {
                            assert_eq!(waits.last(), Some(&(4, 0)));
                            let source = producer(operation.operand_value(0).unwrap());
                            let index = [b, d].iter().position(|&last| last == source).unwrap();
                            stores[index] += 1;
                        }
                        _ => (),
                    }
                }
                assert_eq!(waits, expected);
                assert_eq!(packed, if shared { 2 } else { 3 });
                assert_eq!(stores, [8, 8]);
                assert_serializes(&module);
            }
        }
    }

    #[test]
    fn test_lowering_wgmma_transfer() {
        /// Returns the packed order that a TMA copy produces for a row-major matrix of 16-bit elements. The copy writes
        /// one group of columns after the other, each in the order of [`GpuOperation::Swizzle`]. Every element of the
        /// result holds its row-major index in the source.
        fn pack(shape: [usize; 2], swizzle: usize) -> Vec<usize> {
            let [rows, columns] = shape;
            let group = swizzle / 2;
            let operation = GpuOperation::Swizzle { bytes: swizzle as u8, inverse: false };
            (0..columns / group)
                .flat_map(|index| {
                    let start = index * group;
                    let elements = (0..rows * group).map(|i| (i / group * columns + start + i % group) as u16);
                    let elements = elements.flat_map(u16::to_ne_bytes).collect::<Vec<_>>();
                    let r#type = ArrayType::new_static(DataType::U16, [rows, group]);
                    let input = ArrayIrValue::Array(Array::from_logical_bytes(r#type, &elements).unwrap());
                    let output = operation.interpret(&EagerContext::new(), &EmptyRegionDriver, &[input]).unwrap();
                    let ArrayIrValue::Array(output) = &output[0] else { unreachable!() };
                    let elements = output.logical_bytes();
                    elements
                        .chunks(2)
                        .map(|bytes| usize::from(u16::from_ne_bytes([bytes[0], bytes[1]])))
                        .collect::<Vec<_>>()
                })
                .collect()
        }

        /// Returns the element that a WGMMA instruction reads through a descriptor, following the strided layouts and
        /// swizzle modes of the PTX documentation. The offsets are in bytes from the start of the matrix.
        fn read(descriptor: (u64, usize), transposed: bool, major: usize, contraction: usize) -> usize {
            let (fields, offset) = descriptor;
            assert_eq!(fields & 0x3fff_c000_c000_ffff, 0);
            let swizzle = 256 >> (fields >> 62);
            let [leading, stride] = [16, 32].map(|shift| (fields >> shift & 0x3fff) as usize * 16);
            let linear = if transposed {
                let group = swizzle / 2;
                major / group * leading + contraction / 8 * stride + contraction % 8 * swizzle + major % group * 2
            } else {
                major / 8 * stride + major % 8 * swizzle + contraction * 2
            };
            let address = offset * 16 + linear;
            (address ^ (address / 128 % (swizzle / 16) * 16)) / 2
        }

        let context = Context::new();
        let target = Target::new(9, 0).unwrap().with_maximum_shared_memory_bytes(227 * 1024).unwrap();
        let options = Options::default().with_tma(true);
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(4).unwrap());
        for (columns, swizzle) in [(16, 32), (32, 64), (48, 32), (64, 128), (128, 128)] {
            let definition = wgmma_products(&[columns; 2], true);
            let kernel = definition.verify().unwrap();
            let module = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();

            // One transaction covers the shared left matrix and both right matrices. Hopper rejects a block group.
            let copies: [_; 3] = named_operations(&module, "nvvm.cp.async.bulk.tensor.shared.cluster.global");
            assert!(copies.iter().all(|copy| copy.attribute("group").unwrap().is_none()));
            let [charge] = named_operations(&module, "nvvm.mbarrier.arrive.expect_tx");
            assert_eq!(integer_constant(charge.operand_value(1).unwrap()), (64 * 32 + 2 * 32 * columns as i64) * 2);

            // The threads pack nothing. The barrier after the wait of the first thread precedes every product.
            let mut protocol = Vec::new();
            for operation in operations(&module) {
                protocol.push(match operation.name().as_str().unwrap() {
                    "arith.xori" => "pack",
                    "nvvm.mbarrier.init" => "initialize",
                    "nvvm.fence.proxy" => "fence",
                    "nvvm.barrier" | "gpu.barrier" => "barrier",
                    "nvvm.cp.async.bulk.tensor.shared.cluster.global" => "copy",
                    "nvvm.mbarrier.try_wait.parity" => "wait",
                    "nvvm.mbarrier.inval" => "invalidate",
                    "nvvm.wgmma.mma_async" => "product",
                    _ => continue,
                });
            }
            let transaction =
                ["initialize", "fence", "barrier", "copy", "copy", "copy", "wait", "barrier", "invalidate"];
            assert_eq!(protocol[..13], [&transaction[..], &["product"; 4]].concat());

            // Each issue must read 16 consecutive elements of the contraction for every output row and column.
            let packed = [pack([64, 32], 64), pack([32, columns], swizzle)];
            let descriptors = wgmma_descriptors(&module);
            for product in named_operations::<4>(&module, "nvvm.wgmma.mma_async") {
                for layout in ["layoutA", "layoutB"] {
                    assert_eq!(product.attribute(layout).unwrap().unwrap().to_string(), "#nvvm.mma_layout<row>");
                }
            }
            assert_eq!(descriptors[..4], descriptors[4..]);
            for (issue, inputs) in descriptors[..4].chunks(2).enumerate() {
                for contraction in 0..16 {
                    let position = issue * 16 + contraction;
                    for row in 0..64 {
                        assert_eq!(packed[0][read(inputs[0], false, row, contraction)], row * 32 + position);
                    }
                    for column in 0..columns {
                        let element = packed[1][read(inputs[1], true, column, contraction)];
                        assert_eq!(element, position * columns + column);
                    }
                }
            }
            assert_serializes(&module);
        }

        // Only the second product of this pair can use TMA. The fence and the first barrier publish what the threads
        // pack for the first one.
        let definition = wgmma_products(&[24, 16], false);
        let kernel = definition.verify().unwrap();
        let module = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();
        let [_, _] = named_operations(&module, "nvvm.cp.async.bulk.tensor.shared.cluster.global");
        let [_, _] = named_operations(&module, "arith.xori");
        let [_] = named_operations(&module, "nvvm.fence.proxy");
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_wgmma_transfer_tiles() {
        // Iteration `i` multiplies rows `[64 * i, 64 * i + 64)` of the left matrix by columns `[32 * i, 32 * i + 32)`
        // of the right one and adds the product to the sum.
        let parameters = [
            (ArrayType::new_static(DataType::BF16, [192, 32]), KernelParameterAccess::ReadOnly),
            (ArrayType::new_static(DataType::BF16, [32, 96]), KernelParameterAccess::ReadOnly),
            (ArrayType::new_static(DataType::F32, [64, 32]), KernelParameterAccess::ReadWrite),
        ]
        .map(|(array, access)| KernelParameter::whole_array(array, access).unwrap());
        let call = KernelCallOperation::new(Grid::empty(), parameters.into()).unwrap();
        let definition = KernelDefinition::trace(call, |(references, _)| {
            let state = vec![references[0].clone(), references[1].clone(), references[2].read()?];
            let state = references[0].context().for_loop(0..3, None, state, |index, mut state| {
                let context = index.context();
                let zero = context.scalar::<i64>(0)?;
                let left = context.tile_load(&state[0], [64, 32], &[index.clone(), zero.clone()], None::<bf16>)?;
                let right = context.tile_load(&state[1], [32, 32], &[zero, index.clone()], None::<bf16>)?;
                let operation = KernelOperation::Extension(GpuOperation::Wgmma { accumulate: true });
                state[2] = context.bind(operation, vec![], &[state[2].clone(), left, right])?.remove(0);
                Ok(state)
            })?;
            references[2].write(&state[2])
        })
        .unwrap();
        let kernel = definition.verify().unwrap();

        let context = Context::new();
        let target = Target::new(9, 0).unwrap();
        let options = Options::default().with_tma(true);
        let module = Compiler.module(&context, &kernel, &target, &options, &KernelSchedule::new()).unwrap();
        let copies = named_operations::<2>(&module, "nvvm.cp.async.bulk.tensor.shared.cluster.global");
        for (copy, coordinates) in copies.iter().zip([[0, 128, 0], [0, 0, 2]]) {
            // The only block argument that the coordinates depend on is the loop counter.
            let coordinate = |axis: usize| copy.operand_value(2 + axis).unwrap();
            let mut pending = (0..3).map(coordinate).collect::<Vec<_>>();
            let mut counters = Vec::new();
            while let Some(value) = pending.pop() {
                if value.cast::<BlockArgumentRef>().is_some() {
                    counters.push((value, 2));
                } else {
                    let operation = producer(value);
                    pending.extend((0..operation.operand_count()).map(|index| operation.operand_value(index).unwrap()));
                }
            }
            assert_eq!([0, 1, 2].map(|axis| evaluate(coordinate(axis), counters.clone())), coordinates);
        }
        assert_serializes(&module);

        // Loads that run ahead already own the slots of a copy ring.
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(2).unwrap());
        let plan = Plan::new(&kernel, &target, &options, &schedule).unwrap();
        assert!(plan.matrix.transfers.is_empty());
        assert_eq!(plan.pipelines.len(), 1);
    }

    #[test]
    fn test_plan_plan_wgmma_transfers() {
        let target = Target::new(9, 0).unwrap().with_maximum_shared_memory_bytes(227 * 1024).unwrap();
        let options = Options::default().with_tma(true);
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(4).unwrap());
        let plan = |definition: &KernelDefinition<GpuOperation>, options: &Options| {
            Plan::new(&definition.verify().unwrap(), &target, options, &schedule).unwrap()
        };

        // The transfers replace the snapshots of all three matrices and add one barrier for the pair.
        let definition = wgmma_products(&[16; 2], true);
        let direct = plan(&definition, &options);
        let packed = plan(&definition, &Options::default());
        let windows = direct.matrix.transfers.values().map(|copies| copies.map(MatrixCopy::window)).collect::<Vec<_>>();
        assert_eq!(windows, [[TmaWindow::Swizzled([64, 32]), TmaWindow::Swizzled([32, 16])]; 2]);
        assert!(packed.matrix.transfers.is_empty());
        assert_eq!(
            direct.instruction_scratch.iter().map(|(_, buffers)| buffers.clone()).collect::<Vec<_>>(),
            [
                vec![
                    ArrayType::new_static(DataType::BF16, [64 * 32]),
                    ArrayType::new_static(DataType::BF16, [32 * 16]),
                    ArrayType::scalar(DataType::U64),
                ],
                vec![ArrayType::new_static(DataType::BF16, [32 * 16])],
            ],
        );
        assert_eq!([packed.shared_memory.bytes, direct.shared_memory.bytes], [20_480, 14_352]);

        // The report names the copies, so the kernels with and without TMA have different keys.
        let kernel = definition.verify().unwrap();
        let report = Compiler.report(&kernel, &target, &options, &schedule);
        assert_eq!(report.settings()["tma"], KernelSetting::Applied("TMA".into()));
        assert_eq!(report.settings()["instruction[0]"], KernelSetting::Applied("cp.async.bulk.tensor".into()));

        // Each case keeps the packing loop. The first four products have rows without whole swizzle groups, a
        // contraction of more than 256 rows or elements that WGMMA cannot read transposed. In the fifth case the
        // ordinary product still needs the snapshot of the shared left matrix. The descriptors of eleven products do
        // not fit in the kernel arguments, and dropping one of them has the same effect.
        let wgmma = KernelOperation::Extension(GpuOperation::Wgmma { accumulate: false });
        let product =
            |data_type, contraction, columns| self::definition(wgmma.clone(), [data_type; 2], contraction, columns);
        for definition in [
            product(DataType::BF16, 32, 24),
            product(DataType::BF16, 272, 16),
            product(DataType::F8E4M3FN, 32, 32),
            product(DataType::I8, 32, 32),
            wgmma_products(&[16, 24], true),
            wgmma_products(&[16; 11], true),
        ] {
            assert!(plan(&definition, &options).matrix.transfers.is_empty());

            // The report shows that nothing in the kernel uses TMA.
            let report = Compiler.report(&definition.verify().unwrap(), &target, &options, &schedule);
            assert_eq!(report.settings()["tma"], KernelSetting::Ignored("TMA".into()));
        }
        for (definition, products) in [
            (product(DataType::F16, 256, 256), 1),
            (wgmma_products(&[16, 24], false), 1),
            (wgmma_products(&[16; 10], true), 10),
        ] {
            assert_eq!(plan(&definition, &options).matrix.transfers.len(), products);
        }

        // Each of two cooperating blocks would need its own part of the matrices.
        let launch = Launch::new(128).unwrap().with_blocks_per_cluster(2).unwrap();
        let paired = plan(&definition, &options.clone().with_launch(launch));
        assert_eq!(paired.launch.blocks_per_program(), 2);
        assert!(paired.matrix.transfers.is_empty());

        // The nine sources of the loop need a tensor map each in blocks with separate programs. The 26 parameters leave
        // room for 23 maps, one of which stays reserved for a bulk reduction. Only six of the eight products can
        // therefore use a pair of them.
        let input = |r#type| (r#type, KernelParameterAccess::ReadOnly, ParameterWindow::WholeArray);
        let mut parameters = vec![input(ArrayType::new_static(DataType::F32, [8, 192])); 9];
        for _ in 0..8 {
            parameters.push(input(ArrayType::new_static(DataType::BF16, [64, 32])));
            parameters.push(input(ArrayType::new_static(DataType::BF16, [32, 16])));
        }
        let output = ParameterWindow::BlockIndices {
            block_shape: vec![64, 16],
            boundary: BoundaryPolicy::InBounds,
            indices: vec![MappingExpression::GridCoordinate(0), MappingExpression::Constant(0)],
        };
        parameters.push((ArrayType::new_static(DataType::F32, [128, 16]), KernelParameterAccess::WriteOnly, output));
        let grid = Grid::new(vec![GridAxis::parallel(2usize)]).unwrap();
        let call = KernelCallOperation::from_windows(grid, parameters, vec![]).unwrap();
        let shared = KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            context.for_loop(0..3, None, references[..9].to_vec(), |index, state| {
                let zero = index.context().scalar::<i64>(0)?;
                for source in &state {
                    index.context().tile_load(source, [8, 64], &[zero.clone(), index.clone()], Some(0f32))?;
                }
                Ok(state)
            })?;

            let mut products = Vec::new();
            for inputs in references[9..25].chunks(2) {
                let inputs = [inputs[0].read()?, inputs[1].read()?];
                products.extend(context.bind(wgmma.clone(), vec![], &inputs)?);
            }
            let (first, others) = products.split_first().unwrap();
            let sum = others.iter().try_fold(first.clone(), |sum, product| sum.add(product))?;
            references[25].write(&sum)
        })
        .unwrap();
        let launch = launch.with_blocks_per_program(1).unwrap();
        assert_eq!(plan(&shared, &options.clone().with_launch(launch)).matrix.transfers.len(), 6);

        // The warps of a role publish their own snapshots, and a marker after a read must include its time, even if a
        // loop records it. A marker that both reads follow leaves the copies in the interval of the reads.
        for (roles, marker, looped, products) in [
            (true, None, false, 0),
            (false, Some(1), false, 0),
            (false, Some(2), false, 0),
            (false, Some(2), true, 0),
            (false, Some(0), false, 1),
            (false, Some(0), true, 1),
        ] {
            let parameters = [
                (ArrayType::new_static(DataType::BF16, [64, 32]), KernelParameterAccess::ReadOnly),
                (ArrayType::new_static(DataType::BF16, [32, 16]), KernelParameterAccess::ReadOnly),
                (ArrayType::new_static(DataType::F32, [64, 16]), KernelParameterAccess::WriteOnly),
                (ArrayType::new_static(DataType::U64, [3]), KernelParameterAccess::ReadWrite),
            ]
            .map(|(array, access)| KernelParameter::whole_array(array, access).unwrap());
            let call = KernelCallOperation::new(Grid::empty(), parameters.into()).unwrap();
            let launch = Launch::new(128).unwrap();
            let (definition, choice) = ExplicitKernel::trace(call, launch, |kernel, references, _| {
                let context = references[0].context();
                let record = || {
                    if !looped {
                        return trace_event(&references[3], 1);
                    }

                    context.for_loop(0..2, None, vec![references[3].clone()], |_, state| {
                        trace_event(&state[0], 1)?;
                        Ok(state)
                    })?;
                    Ok(())
                };

                let mut inputs = Vec::new();
                for (index, reference) in references[..2].iter().enumerate() {
                    if marker == Some(index) {
                        record()?;
                    }
                    let start = 2 * index as u32;
                    inputs.push(if roles {
                        kernel.warps(start..start + 2, || reference.read())?
                    } else {
                        reference.read()?
                    });
                }
                if marker == Some(2) {
                    record()?;
                }

                references[2].write(&context.bind(wgmma.clone(), vec![], &inputs)?[0])
            })
            .unwrap();
            let options = if roles { options.clone().with_loop_schedule(choice) } else { options.clone() };
            assert_eq!(plan(&definition, &options).matrix.transfers.len(), products);
        }
    }

    #[test]
    fn test_plan_plan_wgmma_pairs() {
        let target = Target::new(9, 0).unwrap().with_maximum_shared_memory_bytes(227 * 1024).unwrap();
        let options = Options::default();
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(2).unwrap());
        let independent = wgmma_pair(16, WgmmaPair::Explicit);
        let kernel = independent.verify().unwrap();
        let work = LoopWork::new(&kernel).unwrap();
        let first = work.entry().product(0).unwrap();
        let choice = Schedule::ordinary(&work)
            .with_wgmma(&first, |groups| {
                for _ in 0..2 {
                    groups.issue()?;
                    groups.commit()?;
                }
                groups.wait(0)
            })
            .unwrap();

        // The explicit order matches one product's default boundaries but requires its own final wait.
        let ordered = options.clone().with_loop_schedule(choice);
        let key = |options| {
            let report = Compiler.report(&kernel, &target, options, &schedule);
            Compiler.code_generation_key(&target, options, &report).unwrap()
        };
        assert_ne!(key(&options), key(&ordered));
        let ordinary = Plan::new(&kernel, &target, &ordered, &schedule).unwrap();
        assert!(ordinary.wgmma_pairs.is_empty());
        let paired = Plan::new(&kernel, &target, &options, &schedule).unwrap();
        assert_eq!(ordinary.shared_memory.bytes, paired.shared_memory.bytes + 64 * 32 * 2);
        let serial = KernelSchedule::new();
        assert!(Plan::new(&kernel, &target, &options, &serial).unwrap().wgmma_pairs.is_empty());

        // The second accumulator either depends on the first or needs more registers than a single wide product.
        for definition in [wgmma_pair(16, WgmmaPair::Dependent), wgmma_pair(136, WgmmaPair::Explicit)] {
            let kernel = definition.verify().unwrap();
            let plan = Plan::new(&kernel, &target, &options, &schedule).unwrap();
            assert!(plan.wgmma_pairs.is_empty());
        }
    }

    #[test]
    fn test_lowering_wgmma_initial_accumulator() {
        let definition = wgmma_accumulate_definition(64, [DataType::BF16; 2]);
        let kernel = definition.verify().unwrap();
        let target = Target::new(9, 0).unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap());
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(3).unwrap());
        let report = Compiler.report(&kernel, &target, &options, &schedule);
        assert_eq!(report.effective_schedule().pipeline_stages(), NonZeroUsize::new(2));

        let context = Context::new();
        let module = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();
        let [first, second] = named_operations(&module, "nvvm.wgmma.mma_async");
        assert_eq!(producer(second.operand_value(0).unwrap()), first);

        // Thread 43 starts with the same four pairs in rows 18 and 26 that it will store after the last wait.
        let registers = producer(first.operand_value(0).unwrap());
        assert_eq!(registers.name().as_str(), Ok("llvm.inline_asm"));
        assert_eq!(
            registers.string_attribute("constraints").unwrap().string().as_str(),
            Ok("=r,=r,=r,=r,=r,=r,=r,=r,0,1,2,3,4,5,6,7"),
        );
        for (register, address) in [294, 295, 422, 423, 302, 303, 430, 431].into_iter().enumerate() {
            let load = producer(registers.operand_value(register).unwrap());
            assert_eq!(load.name().as_str(), Ok("memref.load"));
            assert_eq!(index_at(load.operand_value(1).unwrap(), 0, 43), address);
        }
        assert_serializes(&module);

        // The matrix types agree, but 32 rows cannot fill a warpgroup.
        let short = wgmma_accumulate_definition(32, [DataType::BF16; 2]);
        let result = Compiler.module(&context, &short.verify().unwrap(), &target, &options, &schedule);
        assert!(matches!(
            result.map_err(Error::into_cause),
            Err(Error::Unsupported { operation: "mosaic_gpu.wgmma", reason })
                if reason.contains("positive `M` divisible by 64"),
        ));

        let target = Target::new(10, 0).unwrap();
        let result = Compiler.module(&context, &kernel, &target, &options, &schedule);
        assert!(matches!(
            result.map_err(Error::into_cause),
            Err(Error::Unsupported { operation: "mosaic_gpu.wgmma", .. }),
        ));
    }

    #[test]
    fn test_lowering_wgmma_accumulation_type() {
        /// Appends the address of every element that forms a register, starting with the element in the low half.
        fn collect_loads(value: ValueRef<'_, '_, '_>, addresses: &mut Vec<usize>) {
            let operation = producer(value);
            match operation.name().as_str().unwrap() {
                "memref.load" => addresses.push(index_at(operation.operand_value(1).unwrap(), 0, 43)),
                "arith.ori" => {
                    collect_loads(operation.operand_value(0).unwrap(), addresses);
                    let high = producer(operation.operand_value(1).unwrap());
                    assert_eq!(high.name().as_str(), Ok("arith.shli"));
                    assert_eq!(integer_constant(high.operand_value(1).unwrap()), 16);
                    collect_loads(high.operand_value(0).unwrap(), addresses);
                }
                "arith.extui" | "arith.bitcast" => collect_loads(operation.operand_value(0).unwrap(), addresses),
                name => panic!("unexpected accumulator operation {name}"),
            }
        }

        let target = Target::new(9, 0).unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap());
        let schedule = KernelSchedule::default();
        let addresses = [294, 295, 422, 423, 302, 303, 430, 431];
        for (data_types, accumulator_type, registers, instruction) in [
            ([DataType::F16; 2], DataType::F16, 4, "wgmma.mma_async.sync.aligned.m64n16k16.f16.f16.f16"),
            ([DataType::I8; 2], DataType::I32, 8, "wgmma.mma_async.sync.aligned.m64n16k32.s32.s8.s8"),
            (
                [DataType::F8E4M3FN, DataType::F8E5M2],
                DataType::F16,
                4,
                "wgmma.mma_async.sync.aligned.m64n16k32.f16.e4m3.e5m2",
            ),
        ] {
            let call = accumulator_call(64, data_types, accumulator_type);
            let definition = KernelDefinition::trace(call, |(references, _)| {
                let inputs = [references[0].read()?, references[1].read()?, references[2].read()?];
                let operation = KernelOperation::Extension(GpuOperation::Wgmma { accumulate: true });
                let result = references[0].context().bind(operation, vec![], &inputs)?;
                references[0].write(&result[0])
            })
            .unwrap();
            let context = Context::new();
            let module =
                Compiler.module(&context, &definition.verify().unwrap(), &target, &options, &schedule).unwrap();
            let [first, second] = named_operations(&module, "nvvm.wgmma.mma_async");
            assert_eq!(producer(second.operand_value(0).unwrap()), first);

            // Thread 43 owns the same elements for every accumulator type. A register holds two adjacent `F16` columns.
            let initial = producer(first.operand_value(0).unwrap());
            let mut loads = Vec::new();
            for register in 0..registers {
                let mut elements = Vec::new();
                collect_loads(initial.operand_value(register).unwrap(), &mut elements);
                loads.push(elements);
            }
            assert_eq!(loads, addresses.chunks(8 / registers).map(<[usize]>::to_vec).collect::<Vec<_>>());

            let mut stores = Vec::new();
            for store in operations(&module) {
                if store.name().as_str() != Ok("memref.store") {
                    continue;
                }

                let mut value = producer(store.operand_value(0).unwrap());
                let mut shift = 0;
                if accumulator_type == DataType::F16 && value.name().as_str() == Ok("arith.bitcast") {
                    let word = producer(value.operand_value(0).unwrap());
                    assert_eq!(word.name().as_str(), Ok("arith.trunci"));
                    let shifted = producer(word.operand_value(0).unwrap());
                    assert_eq!(shifted.name().as_str(), Ok("arith.shrui"));
                    shift = integer_constant(shifted.operand_value(1).unwrap());
                    value = producer(shifted.operand_value(0).unwrap());
                }
                if value.name().as_str() == Ok("llvm.extractvalue") {
                    let register = value.dense_integer_64_array_attribute("position").unwrap().value(0);
                    stores.push((register, shift, index_at(store.operand_value(2).unwrap(), 0, 43)));
                }
            }
            let expected = addresses.into_iter().enumerate().map(|(position, address)| {
                if accumulator_type == DataType::F16 {
                    (position as i64 / 2, position as i64 % 2 * 16, address)
                } else {
                    (position as i64, 0, address)
                }
            });
            assert_eq!(stores, expected.collect::<Vec<_>>());

            let restored_context = Context::new();
            let restored = deserialize(&restored_context, &serialize(&module).unwrap());
            let [_, first, second] = named_operations(&restored, "llvm.inline_asm");
            for operation in [first, second] {
                let assembly = operation.string_attribute("asm_string").unwrap().string().to_string();
                assert!(assembly.contains(instruction), "{assembly}");
            }
        }

        // Without an initial value, the integer product starts from zero and uses the same packed layout as `FP8`.
        let operation = KernelOperation::Extension(GpuOperation::Wgmma { accumulate: false });
        let definition = definition(operation, [DataType::I8; 2], 64, 16);
        let context = Context::new();
        let module = Compiler.module(&context, &definition.verify().unwrap(), &target, &options, &schedule).unwrap();
        let [first, _] = named_operations(&module, "nvvm.wgmma.mma_async");
        let initial = producer(first.operand_value(0).unwrap());
        assert_eq!(integer_constant(initial.operand_value(0).unwrap()), 0);
        assert_wgmma_layout(&module, [4 * 64 + 32, 36 * 16 + 4], [400, 404]);
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_wgmma_i8_rejects_incompatible_contracts() {
        let target = Target::new(9, 0).unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap());
        for (contraction, columns, expected) in [
            (32, 24, None),
            (32, 48, None),
            (32, 40, Some("`wgmma` with `I8` inputs requires `N` divisible by 16 above 32")),
            (
                16,
                16,
                Some(
                    "`wgmma` requires positive `M` divisible by 64, `N` divisible by 8 in [8, 256], and positive `K` \
                     divisible by 32",
                ),
            ),
        ] {
            let operation = KernelOperation::Extension(GpuOperation::Wgmma { accumulate: false });
            let definition = definition(operation, [DataType::I8; 2], contraction, columns);
            let kernel = definition.verify().unwrap();
            let context = Context::new();
            let result = Compiler.module(&context, &kernel, &target, &options, &KernelSchedule::default());
            let reason = result.err().map(|error| match error.into_cause() {
                Error::Unsupported { operation: "mosaic_gpu.wgmma", reason } => reason,
                error => panic!("unexpected error {error}"),
            });
            assert_eq!(reason.as_deref(), expected);
        }
    }

    #[test]
    fn test_lowering_wgmma_groups() {
        let operation = KernelOperation::Extension(GpuOperation::Wgmma { accumulate: false });
        let definition = definition(operation, [DataType::F8E5M2, DataType::F8E4M3FN], 160, 8);
        let kernel = definition.verify().unwrap();
        let work = LoopWork::new(&kernel).unwrap();
        let product = work.entry().product(0).unwrap();
        let order = Schedule::ordinary(&work)
            .with_wgmma(&product, |groups| {
                for _ in 0..2 {
                    groups.issue()?;
                    groups.issue()?;
                    groups.commit()?;
                }
                groups.wait(1)?;
                groups.issue()?;
                groups.commit()?;
                groups.wait(0)
            })
            .unwrap();

        // The default pipeline depth affects no instructions once the schedule specifies every wait.
        let options = Options::default().with_launch(Launch::new(128).unwrap()).with_loop_schedule(order);
        let target = Target::new(9, 0).unwrap();
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(9).unwrap());
        let report = Compiler.report(&kernel, &target, &options, &schedule);
        assert_eq!(report.effective_schedule().pipeline_stages(), None);

        let context = Context::new();
        let module = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();
        let mut issues = 0;
        let mut commits = Vec::new();
        let mut waits = Vec::new();
        for operation in operations(&module) {
            match operation.name().as_str().unwrap() {
                "nvvm.wgmma.mma_async" => issues += 1,
                "nvvm.wgmma.commit.group.sync.aligned" => commits.push(issues),
                "nvvm.wgmma.wait.group.sync.aligned" => {
                    let bound = operation.attribute("group").unwrap().unwrap().cast::<IntegerAttributeRef>().unwrap();
                    waits.push((issues, commits.len(), bound.signless_value()));
                }
                _ => {}
            }
        }
        assert_eq!(issues, 5);
        assert_eq!(commits, [2, 4, 5]);
        assert_eq!(waits, [(4, 2, 1), (5, 3, 0)]);
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_wgmma_fp8() {
        let target = Target::new(9, 0).unwrap();
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(3).unwrap());
        let options = Options::default().with_launch(Launch::new(128).unwrap());
        let formats = [(DataType::F8E4M3FN, "e4m3"), (DataType::F8E5M2, "e5m2")];
        for (left, a) in formats {
            for (right, b) in formats {
                let operation = KernelOperation::Extension(GpuOperation::Wgmma { accumulate: false });
                let definition = definition(operation, [left, right], 64, 16);
                let kernel = definition.verify().unwrap();
                let report = Compiler.report(&kernel, &target, &options, &schedule);
                assert_eq!(report.effective_schedule().pipeline_stages(), NonZeroUsize::new(2));

                let context = Context::new();
                let module = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();
                assert_wgmma_layout(&module, [4 * 64 + 32, 36 * 16 + 4], [400, 404]);

                // Serialization lowers typed NVVM instructions to inline PTX. Both type tags must survive
                // independently, including when the left and right formats differ.
                let restored_context = Context::new();
                let restored = deserialize(&restored_context, &serialize(&module).unwrap());
                let expected = format!("wgmma.mma_async.sync.aligned.m64n16k32.f32.{a}.{b}");
                let assembly = operations(&restored)
                    .into_iter()
                    .filter(|operation| operation.name().as_str() == Ok("llvm.inline_asm"))
                    .map(|operation| operation.string_attribute("asm_string").unwrap().string().to_string())
                    .filter(|assembly| assembly.contains("wgmma.mma_async"))
                    .collect::<Vec<_>>();
                assert_eq!(assembly.len(), 2);
                for instruction in assembly {
                    assert!(instruction.contains(&expected), "{instruction}");
                }
            }
        }
    }

    #[test]
    fn test_lowering_wgmma_fp8_rejects_incompatible_contracts() {
        let target = Target::new(9, 0).unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap());
        let schedule = KernelSchedule::default();
        let types = [DataType::F8E5M2, DataType::F8E4M3FN];
        let operation = KernelOperation::Extension(GpuOperation::Wgmma { accumulate: false });
        let short = definition(operation, types, 16, 8);
        let context = Context::new();
        let result = Compiler.module(&context, &short.verify().unwrap(), &target, &options, &schedule);
        assert!(matches!(
            result.map_err(Error::into_cause),
            Err(Error::Unsupported { operation: "mosaic_gpu.wgmma", reason })
                if reason.ends_with("positive `K` divisible by 32"),
        ));

        // Portable dot selection still requires matching 16-bit inputs.
        let dot = DotOperation::matmul().with_accumulation_type(DataType::F32);
        let operation = KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Dot(dot)));
        let portable = definition(operation, types, 32, 8);
        let result =
            Compiler.module(&context, &portable.verify().unwrap(), &target, &options.with_mma(Mma::Wgmma), &schedule);
        assert!(matches!(result.map_err(Error::into_cause), Err(Error::Unsupported { operation: "dot", .. })));
    }

    #[test]
    fn test_lowering_wgmma_layout() {
        let definition = definition(
            KernelOperation::Extension(GpuOperation::Wgmma { accumulate: false }),
            [DataType::BF16; 2],
            32,
            16,
        );
        let kernel = definition.verify().unwrap();
        let target = Target::new(9, 0).unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap());
        let mlir_context = Context::new();
        let module = Compiler.module(&mlir_context, &kernel, &target, &options, &KernelSchedule::default()).unwrap();
        assert!(module.verify().unwrap());

        assert_wgmma_layout(&module, [4 * 32 + 16, 20 * 16 + 4], [200, 204]);
    }

    #[test]
    fn test_lowering_wgmma_scaled_inputs() {
        let definition = scaled_definition();

        let mlir_context = Context::new();
        let target = Target::new(9, 0).unwrap();
        let kernel = definition.verify().unwrap();
        let schedule = KernelSchedule::default();

        // TMA cannot apply the scales, so the threads pack these inputs even with the option.
        let options = Options::default().with_launch(Launch::new(128).unwrap()).with_mma(Mma::Wgmma).with_tma(true);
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
                (
                    "nvvm.wgmma.mma_async".to_owned(),
                    "!llvm.struct<(f32, f32, f32, f32, f32, f32, f32, f32)>".to_owned(),
                ),
                (
                    "nvvm.wgmma.mma_async".to_owned(),
                    "!llvm.struct<(f32, f32, f32, f32, f32, f32, f32, f32)>".to_owned(),
                ),
            ],
        );

        assert_serializes(&module);
    }

    /// Stages scaled dot-product attention with a stable softmax. Rounding the probabilities to `F16` allows WGMMA to
    /// compute both products.
    #[kernel(crate = "ryft_kernels", extension = self::GpuOperation)]
    fn attention(
        #[input(data_type = F16, rank = 2)] query: &Array,
        #[input(data_type = F16, rank = 2)] key: &Array,
        #[input(data_type = F16, rank = 2)] value: &Array,
        #[output(data_type = F32, shape = [query.shape()[0], value.shape()[1]])] output: &mut Array,
    ) {
        let scores = query.load().dot::<f32>(key.load()) * 0.25f32;
        let exponentials = (scores - scores.reduce_max_keep_dims([1])).exp();
        let probabilities = (exponentials / exponentials.sum_keep_dims([1])) as f16;
        output.store(probabilities.dot::<f32>(value.load()));
    }

    #[test]
    fn test_lowering_wgmma_attention() {
        let options = Options::default().with_launch(Launch::new(128).unwrap()).with_mma(Mma::Wgmma);
        let target = Target::new(9, 0).unwrap();

        // The first case fits the default limit of XLA. The second product of the other case has four groups.
        for (columns, products, target) in
            [(16, 2, target.clone()), (64, 5, target.with_maximum_shared_memory_bytes(192 * 1024).unwrap())]
        {
            let [query, key, value] =
                [[64, 16], [16, columns], [columns, 16]].map(|shape| ArrayType::new_static(DataType::F16, shape));
            let definition = attention::definition(&query, &key, &value).unwrap();
            let kernel = definition.verify().unwrap();
            let mlir_context = Context::new();
            let module =
                Compiler.module(&mlir_context, &kernel, &target, &options, &KernelSchedule::default()).unwrap();
            let operations = operations(&module);
            let named = |name| operations.iter().filter(move |operation| is_named(operation, name));
            assert_eq!(named("nvvm.wgmma.mma_async").count(), products);

            // A single loop computes all exponentials, several of them in each iteration.
            let mut loops =
                named("math.exp").map(|operation| operation.parent_operation().unwrap()).collect::<Vec<_>>();
            loops.dedup();
            assert_eq!(loops.len(), 1);
            assert_serializes(&module);
        }
    }

    // TODO(eaplatanios): Run this test on a device with compute capability 9.0. Products with more than 64 rows have
    //  only been compiled so far.
    #[cfg(feature = "xla")]
    #[test]
    #[ignore = "requires a GPU with compute capability 9.0 and PJRT_PLUGIN_CUDA_13_LIB"]
    fn test_lowering_wgmma_gpu() {
        // The values vary along every axis, and all partial sums are exact in `F32`.
        let array = |r#type: &ArrayType, period: usize| {
            let [rows, columns] = [0, 1].map(|axis| r#type.dimension(axis).value().unwrap());
            let value = |index| ((index + index / 23 + index / 13) % period) as f32 - 3.0;
            let values = Array::matrix(rows, columns, (0..rows * columns).map(value).collect()).unwrap();
            values.convert_element_type(r#type.data_type()).unwrap()
        };

        let session = gpu_session();
        let defaults = Options::default().with_launch(Launch::new(128).unwrap());
        let options = defaults.clone().with_mma(Mma::Wgmma);
        let dot = DotOperation::matmul().with_accumulation_type(DataType::F32);
        let portable = KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Dot(dot)));
        let explicit = KernelOperation::Extension(GpuOperation::Wgmma { accumulate: false });
        for (operation, options, data_type, contraction, stages) in [
            (portable.clone(), &options, DataType::F16, 32, 1),
            (portable.clone(), &options, DataType::F16, 32, 2),
            // Three groups and two stages need a partial wait before the last group.
            (portable, &options, DataType::BF16, 48, 2),
            (explicit, &defaults, DataType::F16, 32, 8),
        ] {
            let definition = definition(operation, [data_type; 2], contraction, 8);
            let types = definition.operation().parameter_input_types().cloned().collect::<Vec<_>>();
            let inputs = [array(&types[0], 9), array(&types[1], 7)];
            let schedule = KernelSchedule::default().with_pipeline_stages(NonZeroUsize::new(stages).unwrap());
            let binding = gpu_binding(&session, options.clone(), schedule);
            check_gpu_kernel(&session, &definition, binding, &inputs, 0.0);
        }

        // Two sequences of 64 rows reproduce one exact product for either orientation of the right-hand side input.
        for transposed in [false, true] {
            let left = ArrayType::new_static(DataType::BF16, [128, 32]);
            let right = ArrayType::new_static(DataType::BF16, if transposed { [24, 32] } else { [32, 24] });
            let definition = if transposed {
                transposed_product::definition(&left, &right).unwrap()
            } else {
                product::definition(&left, &right).unwrap()
            };
            let binding = gpu_binding(&session, options.clone(), KernelSchedule::default());
            check_gpu_kernel(&session, &definition, binding, &[array(&left, 9), array(&right, 7)], 0.0);
        }

        // These scales round some `BF16` elements before the product.
        let definition = scaled_definition();
        let types = definition.operation().parameter_input_types().cloned().collect::<Vec<_>>();
        let scales = |r#type: &ArrayType| {
            let [rows, columns] = [0, 1].map(|axis| r#type.dimension(axis).value().unwrap());
            let value = |index| (1.0 + (index % 5) as f32 / 128.0) * if index % 2 == 0 { 1.0 } else { -1.0 };
            let values = Array::matrix(rows, columns, (0..rows * columns).map(value).collect()).unwrap();
            values.convert_element_type(r#type.data_type()).unwrap()
        };
        let inputs = [array(&types[0], 9), array(&types[1], 7), scales(&types[2]), scales(&types[3])];
        let binding = gpu_binding(&session, options.clone(), KernelSchedule::default());
        check_gpu_kernel(&session, &definition, binding.clone(), &inputs, 0.0);

        let inputs = attention_inputs(DataType::F16, 64, 16);
        let [query, key, value] = inputs.each_ref().map(|input| input.r#type());
        let definition = attention::definition(&query, &key, &value).unwrap();
        check_gpu_kernel(&session, &definition, binding, &inputs, 2e-6);
    }
}
