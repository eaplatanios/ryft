//! Emits the encoding of `F32` and `BF16` values into the block-scaled formats `NVFP4` and `MXFP8`, and the
//! reconstruction of `BF16` tiles from them.
//!
//! This module belongs to the emission phase. It implements every [`QuantizationOperation`] on tiles, and it encodes
//! rows that a product pipeline holds in registers. Its only part in planning is to recognize the inputs that the
//! encoder reads exactly once, so that a pointwise expression can feed the encoder without being stored first.
//!
//! # Formats
//!
//! Both formats divide each row into blocks of consecutive elements and store one scale per block. An `NVFP4` block has
//! 16 `F4E2M1FN` elements, packed two per byte with the earlier element in the low four bits, and one `F8E4M3FN` scale.
//! An outer `F32` scale per row or per tile multiplies the reconstructed values.
//!
//! ```text
//!               byte 0    byte 1    byte 2             byte 7
//!             ┌────┬────┬────┬────┬────┬────┬─────┬─────┬─────┐
//!   elements  │ q1 │ q0 │ q3 │ q2 │ q5 │ q4 │ ... │ q15 │ q14 │   8 bytes, high four bits first
//!             └────┴────┴────┴────┴────┴────┴─────┴─────┴─────┘
//!             ┌─────────┐
//!   scale     │    s    │   1 byte, `F8E4M3FN`                    x[i] ≈ (q[i] * s) * outer
//!             └─────────┘
//! ```
//!
//! An `MXFP8` block has 32 `F8E4M3FN` elements and one `F8E8M0FNU` scale. A scale byte `c < 255` represents
//! `2^(c - 127)`, so even byte zero denotes a positive scale. Byte `255` denotes NaN. There is no outer scale.
//!
//! ```text
//!               byte 0    byte 1    byte 2        byte 31
//!             ┌─────────┬─────────┬─────────┬─────┬─────────┐
//!   elements  │   q0    │   q1    │   q2    │ ... │   q31   │   32 bytes
//!             └─────────┴─────────┴─────────┴─────┴─────────┘
//!             ┌─────────┐
//!   scale     │    c    │   1 byte, `F8E8M0FNU`                 c < 255 ⇒ x[i] ≈ q[i] * 2^(c-127)
//!             └─────────┘
//! ```
//!
//! # Scale Selection
//!
//! `NVFP4` first finds the largest magnitude `amax` of each group, which is a row for [`Nvfp4GlobalScaling::PerSlice`]
//! and the whole tile for [`Nvfp4GlobalScaling::PerGroup`]. The caller can also supply the maximum of a group that
//! spans several tiles. Three factors follow from `amax`, and each one rounds separately.
//!
//!   | Factor      | `PerSlice`              | `PerGroup`              |
//!   | ----------- | ----------------------- | ----------------------- |
//!   | Outer scale | `amax * (1 / 1536)`     | `amax / 2688`           |
//!   | Encoder `e` | `1536 / amax`           | `2688 / amax`           |
//!   | Decoder `d` | `1 / e`                 | `1 / e`                 |
//!
//! For a target element magnitude `t`, the scale `s` of a block with largest magnitude `bmax` is `bmax * (e * (1 / t))`
//! rounded to `F8E4M3FN`. Each element is `x * (1 / (s * d))` rounded to `F4E2M1FN`. [`Nvfp4ScaleSelection::Six`] uses
//! `t = 6`. [`Nvfp4ScaleSelection::FourOverSix`] encodes the block for both 6 and 4, and it keeps 4 only if the sum of
//! the absolute reconstruction errors is strictly smaller.
//!
//! `MXFP8` lowers the biased `F32` exponent of `bmax` by eight, because the largest finite `F8E4M3FN` value has
//! exponent eight, and never goes below one. The scale and its reciprocal are therefore exact powers of two.
//!
//! # Rounding and Saturation
//!
//! Inputs must be finite. The encoder widens `BF16` inputs to `F32` exactly. Elements and `F8E4M3FN` scales round once
//! to the nearest value with ties to even, saturate at the largest finite magnitude of the format (6 for `F4E2M1FN` and
//! 448 for `F8E4M3FN`) and keep the sign of zero. The encoder `e` and the reciprocal `1 / (s * d)` saturate at
//! `f32::MAX`, so a group or a block of zeros still has finite factors.
//!
//! These rules follow the recipes of [`ryft_core::BlockScaleRule`], which are `Nvfp4` for `NVFP4` and `Standard` for
//! `MXFP8`. For `NVFP4`, each division also rounds to nearest, and the errors are summed in adjacent pairs as a
//! balanced binary tree. Other rounding or another summation order can change the scale that wins near a boundary.
//!
//! # Division of Work
//!
//! Only the computation threads take part. Statistics of a block or a group combine through warp shuffles, so encoding
//! a tile requires whole warps, and a thread without a value to store still takes part in the shuffles.
//!
//! When a warp packs a row of 64 `NVFP4` elements with `PerSlice` scaling, thread `i` of the warp reads elements `2i`
//! and `2i + 1` and writes byte `i`. When each thread encodes just one `NVFP4` element, threads `2i` and `2i + 1` of
//! the warp cooperate to write byte `i` of its output.
//!
//!   | Encoded Input                                             | Values per Thread | Threads per Block of Elements |
//!   | --------------------------------------------------------- | ----------------- | ----------------------------- |
//!   | `NVFP4`, `PerSlice`, rows of 64 elements                  | 2, read once      | 8                             |
//!   | `NVFP4`, `PerSlice`, `BF16` rows of a multiple of 64      | 2, read again     | 8                             |
//!   | `NVFP4`, any other tile                                   | 1                 | 16                            |
//!   | `MXFP8` tile                                              | 1                 | 32                            |
//!   | `MXFP8` register row of 32, 64 or 128 elements            | the complete row  | 1                             |
//!
//! The first `NVFP4` entry keeps its values in registers while it finds the maximum of the row. The other two first
//! make a pass over the group to find its maximum, unless the caller supplies it, and then read the values again. When
//! one group covers a whole tile of more than 32 elements, the available computation warps share that first pass and
//! exchange their partial maxima through shared memory.
//!
//! A register row needs no communication between threads. Neither does reconstruction, because each element depends
//! only on its own code, its block scale and its outer scale, all of which any thread can read.

use ryft_core::{ArrayType, DataType, Nvfp4GlobalScaling, Nvfp4ScaleSelection};
use ryft_mlir::dialects::arith::{FloatingPointComparisonPredicate, IntegerComparisonPredicate};
use ryft_mlir::dialects::builtin::VectorTypeDimension;
use ryft_mlir::dialects::{arith, gpu, llvm, math, memref, vector};
use ryft_mlir::{Attribute, DetachedBlock, Type};

use crate::kernels::gpu::Error;
use crate::kernels::gpu::lowering::module::memref_type;
use crate::kernels::gpu::lowering::{
    Buffer, KernelValue, Lowered, Lowering, Participants, Storage, append, element_count, shape,
};
use crate::kernels::gpu::quantization::QuantizationOperation;

/// Returns whether `NVFP4` quantization of `input` reads each element exactly once. This holds for rows of 64 elements
/// with one outer scale per row. Each of the 32 threads of a warp then retains two consecutive values in registers
/// while the warp finds the maximum of the row, and it encodes them without reading the input again.
///
/// Planning uses the answer to let the encoder consume a deferred pointwise expression without repeating its work.
/// Emission uses it to select the single-pass encoder.
pub(super) fn single_pass_nvfp4(input: &ArrayType, scaling: Nvfp4GlobalScaling) -> bool {
    scaling == Nvfp4GlobalScaling::PerSlice && matches!(input.static_dimensions().as_deref(), Some([_, 64]))
}

impl<'c, 't> Lowering<'c, 't> {
    /// Emits a complete [`QuantizationOperation`] on a tile and returns its outputs in the order of the operation's
    /// results. The computation threads write the outputs, and the closing block barrier publishes them to the next
    /// consumer in the kernel.
    ///
    /// Planning must have assigned a buffer to every output. `inputs` holds the arrays of the instruction, which are
    /// the tile and the optional group maximum when encoding, or the elements, block scales and outer scales (`NVFP4`
    /// only) when reconstructing.
    pub(super) fn quantization(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        operation: QuantizationOperation,
        inputs: &[Lowered<'c, 't>],
        outputs: &[Option<Buffer<'c, 't>>],
    ) -> Result<Vec<Lowered<'c, 't>>, Error> {
        let input = inputs[0].array();
        let output = |index: usize| outputs[index].as_ref().unwrap();
        match operation {
            QuantizationOperation::Nvfp4Quantize { global_scaling, scale_selection } => {
                self.quantize_nvfp4(block, inputs, [output(0), output(1), output(2)], global_scaling, scale_selection)?;
            }
            QuantizationOperation::Nvfp4QuantizeWithMaximum(scale_selection) => {
                self.quantize_nvfp4(
                    block,
                    inputs,
                    [output(0), output(1), output(2)],
                    Nvfp4GlobalScaling::PerGroup,
                    scale_selection,
                )?;
            }
            QuantizationOperation::Mxfp8Quantize => self.quantize_mxfp8(block, input, output(0), output(1))?,
            QuantizationOperation::Nvfp4Dequantize | QuantizationOperation::Mxfp8Dequantize => {
                self.dequantize(block, input, inputs[1].array(), inputs.get(2).map(Lowered::array), output(0))?;
            }
        }

        self.barrier(block)?;
        Ok(outputs.iter().map(|buffer| Lowered::Array(buffer.clone().unwrap())).collect())
    }

    /// Rounds two range-limited `F32` values to `F8E4M3FN` with ties to even, preserving signed zeros. Returns an `i16`
    /// with the code of `low` in the low byte and the code of `high` in the high byte.
    ///
    /// The native instruction saturates on overflow. It packs its first operand into the high byte, which is why the
    /// operands appear in reverse order.
    pub(super) fn e4m3_pair(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        low: KernelValue<'c, 't>,
        high: KernelValue<'c, 't>,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let positive_zero = self.integer(block, 1, 0)?;
        self.integer_intrinsic(block, "llvm.nvvm.ff.to.e4m3x2.rn", &[high, low, positive_zero], 16)
    }

    /// Encodes the row of finite `F32` values that the current thread holds in registers as `MXFP8`. Returns the
    /// `F8E4M3FN` codes as a vector of `width` bytes, followed by a 32-bit word with one `F8E8M0FNU` scale per block of
    /// 32 elements. The scale of the first block occupies the low byte of the word. Unused bytes are zero.
    ///
    /// `values` must be a vector of `width` elements, where `width` is 32, 64 or 128. The thread owns every element of
    /// each block, so this function needs no communication between threads and writes no memory. The caller stores the
    /// result in the layout of its product.
    pub(super) fn quantize_mxfp8_row(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        values: KernelValue<'c, 't>,
        width: usize,
    ) -> Result<(KernelValue<'c, 't>, KernelValue<'c, 't>), Error> {
        debug_assert!(matches!(width, 32 | 64 | 128));
        let location = self.location;
        let float = self.mlir_context.float32_type();
        let pair = self.mlir_context.signless_integer_type(16);
        let dimensions = [VectorTypeDimension::Fixed(width / 2)];
        let pairs = self.mlir_context.vector_type(pair, &dimensions, location)?;

        let mut codes = append(block, llvm::undef(pairs, location)?)?;
        let mut scales = self.integer(block, 32, 0)?;

        for group in 0..width / 32 {
            let mut elements = Vec::with_capacity(32);
            let mut maxima = Vec::with_capacity(32);
            for column in group * 32..(group + 1) * 32 {
                let index = self.integer(block, 32, column as u64)?;
                let value = append(block, llvm::extract_element(values, index, float.as_ref(), location)?)?;
                elements.push(value);
                maxima.push(append(block, math::absf(value, location)?)?);
            }

            // Reduce independent pairs at each level to keep the dependency chain to five maxima.
            for offset in [16, 8, 4, 2, 1] {
                for i in 0..offset {
                    maxima[i] = append(block, arith::maximumf(maxima[i], maxima[i + offset], location)?)?;
                }
            }

            let (exponent, inverse) = self.mxfp8_scale(block, maxima[0])?;
            let shift = self.integer(block, 32, (group * 8) as u64)?;
            let byte = append(block, arith::shli(exponent, shift, location)?)?;
            scales = append(block, arith::ori(scales, byte, location)?)?;

            for (i, &[low, high]) in elements.as_chunks::<2>().0.iter().enumerate() {
                let low = append(block, arith::mulf(low, inverse, location)?)?;
                let high = append(block, arith::mulf(high, inverse, location)?)?;
                let code = self.e4m3_pair(block, low, high)?;

                let index = self.integer(block, 32, (group * 16 + i) as u64)?;
                codes = append(block, llvm::insert_element(codes, code, index, pairs.as_ref(), location)?)?;
            }
        }

        let dimensions = [VectorTypeDimension::Fixed(width)];
        let bytes = self.mlir_context.vector_type(self.mlir_context.signless_integer_type(8), &dimensions, location)?;
        let arguments = vector::BitCastArguments { source: codes, result_type: bytes.as_ref() };

        Ok((append(block, vector::bit_cast(arguments, location)?)?, scales))
    }

    /// Encodes a tile as `NVFP4`. Writes the packed elements, the block scales and one outer scale per group to the
    /// three output buffers, without the block barrier that publishes them.
    ///
    /// A group is a row or the whole tile, as determined by the leading extent of the outer scales. The function
    /// computes three separately rounded factors per group (i.e., the outer scale, the encoder and the decoder) and
    /// then encodes the blocks of the group through [`Self::nvfp4_codes`]. The group maximum comes from one of four
    /// places.
    ///
    ///   - Rows that satisfy [`single_pass_nvfp4`] reduce the two values that each thread already holds.
    ///   - A second input supplies the maximum directly.
    ///   - A single group with more than 32 elements is split among the computation warps. Each warp stores its partial
    ///     maximum in shared memory, and every warp then combines all of them.
    ///   - Otherwise, one warp owns each group and keeps its maximum in registers. A warp encodes several groups in
    ///     turn if the tile has more groups than there are computation warps.
    fn quantize_nvfp4(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        inputs: &[Lowered<'c, 't>],
        [elements, scales, outer]: [&Buffer<'c, 't>; 3],
        global_scaling: Nvfp4GlobalScaling,
        scale_selection: Nvfp4ScaleSelection,
    ) -> Result<(), Error> {
        let input = inputs[0].array();
        let groups = shape(&outer.r#type)?[0];
        let count = element_count(&shape(&input.r#type)?) / groups;
        let threads = if self.specialized { 128 } else { self.synchronization[0].participants().get() as usize };
        let warps = if groups == 1 { count.div_ceil(32).min(threads / 32) } else { 1 };
        let location = self.location;
        let zero = self.index(block, 0)?;
        let warp = self.index(block, 32)?;
        let stride = self.index(block, warps * 32)?;
        let width = self.index(block, count)?;
        let last = self.index(block, count - 1)?;

        // The number of elements in a group is a multiple of 16 but not always of 32, so half of the final warp may
        // have no block to encode. Clamp the reads of those threads to the last element, which keeps all 32 threads in
        // the shuffles without changing the maximum. The encoder masks their stores.
        let position = |body: &mut DetachedBlock<'c, 't>, start, offset| {
            let offset = append(body, arith::minui(offset, last, location)?)?;
            append(body, arith::addi(start, offset, location)?)
        };
        let maximum = |lowering: &Self, body: &mut DetachedBlock<'c, 't>, start, first| {
            let steps = count.div_ceil(warps * 32);
            let maximum = lowering.accumulate(body, steps, DataType::F32, 0, |body, step, maximum| {
                let offset = append(body, arith::muli(step, stride, location)?)?;
                let offset = append(body, arith::addi(offset, first, location)?)?;
                let index = position(body, start, offset)?;
                let value = lowering.quantization_input(body, input, index)?;
                let magnitude = append(body, math::absf(value, location)?)?;
                append(body, arith::maximumf(maximum, magnitude, location)?)
            })?;
            lowering.reduce_lanes(body, maximum, 32, false)
        };

        let factors = |lowering: &Self, body: &mut DetachedBlock<'c, 't>, group, first, maximum| {
            // Compute the encoder from the maximum. Taking the reciprocal of the stored outer scale instead changes the
            // winning target near rounding boundaries.
            let shared = global_scaling == Nvfp4GlobalScaling::PerGroup;
            let denominator = lowering.float32(body, if shared { 2688.0 } else { 1536.0 })?;
            let scale = if shared {
                lowering.precise_divide(body, maximum, denominator)?
            } else {
                let reciprocal = lowering.float32(body, 1.0 / 1536.0)?;
                append(body, arith::mulf(maximum, reciprocal, location)?)?
            };
            let encoder = lowering.saturated_divide(body, denominator, maximum)?;
            let one = lowering.float32(body, 1.0)?;
            let decoder = lowering.precise_divide(body, one, encoder)?;
            let leader = append(body, arith::cmpi(first, zero, IntegerComparisonPredicate::Equal, location)?)?;
            lowering.when(body, leader, |body| lowering.store(body, outer, group, scale))?;

            Ok::<_, Error>([scale, encoder, decoder])
        };

        let load_pair = |lowering: &Self, body: &mut DetachedBlock<'c, 't>, index| {
            let low = append(body, arith::addi(index, index, location)?)?;
            let one = lowering.index(body, 1)?;
            let high = append(body, arith::addi(low, one, location)?)?;
            let low = lowering.quantization_input(body, input, low)?;
            let high = lowering.quantization_input(body, input, high)?;
            Ok::<_, Error>([low, high])
        };
        let store_pair =
            |lowering: &Self, body: &mut DetachedBlock<'c, 't>, index, values: [KernelValue<'c, 't>; 2], factors| {
                let (bits, packed) = lowering.nvfp4_codes(body, &values, factors, scale_selection)?;
                let byte =
                    append(body, arith::trunci(packed, lowering.mlir_context.signless_integer_type(8), location)?)?;
                lowering.store(body, elements, index, byte)?;
                lowering.store_group(body, scales, index, bits, 8)
            };

        if single_pass_nvfp4(&input.r#type, global_scaling) {
            return self.distributed(block, groups * 32, |lowering, body, thread| {
                let group = append(body, arith::divui(thread, warp, location)?)?;
                let lane = append(body, arith::remui(thread, warp, location)?)?;
                let [low, high] = load_pair(lowering, body, thread)?;
                let a = append(body, math::absf(low, location)?)?;
                let b = append(body, math::absf(high, location)?)?;
                let maximum = append(body, arith::maximumf(a, b, location)?)?;
                let maximum = lowering.reduce_lanes(body, maximum, 32, false)?;
                let factors = factors(lowering, body, group, lane, maximum)?;
                store_pair(lowering, body, thread, [low, high], factors)
            });
        }

        let encode = |lowering: &mut Self, body: &mut DetachedBlock<'c, 't>, group, start, first, maximum| {
            let factors = factors(lowering, body, group, first, maximum)?;

            // A full warp packs 64 values. On wider rows each thread reads its pair again after the maximum pass and
            // adds the two adjacent errors locally before reducing across eight threads.
            if input.r#type.data_type() == DataType::BF16
                && global_scaling == Nvfp4GlobalScaling::PerSlice
                && count.is_multiple_of(64)
            {
                let bytes = lowering.index(body, count / 2)?;
                return lowering.strided(body, first, count / 2, stride, |lowering, body, offset| {
                    let index = lowering.row_major_index(body, group, bytes, offset)?;
                    let values = load_pair(lowering, body, index)?;
                    store_pair(lowering, body, index, values, factors)
                });
            }

            // Each thread encodes one value here. The thread with the even element fetches the code of the odd element
            // from its neighbor and stores the packed byte for both.
            lowering.strided(body, first, count.next_multiple_of(32), stride, |lowering, body, offset| {
                let index = position(body, start, offset)?;
                let value = lowering.quantization_input(body, input, index)?;
                let (bits, code) = lowering.nvfp4_codes(body, &[value], factors, scale_selection)?;
                let high = lowering.shuffle(body, code, 1)?;
                let shift = lowering.integer(body, 32, 4)?;
                let high = append(body, arith::shli(high, shift, location)?)?;
                let packed = append(body, arith::ori(code, high, location)?)?;

                let active =
                    append(body, arith::cmpi(offset, width, IntegerComparisonPredicate::UnsignedLessThan, location)?)?;
                lowering.when(body, active, |body| {
                    lowering.store_group(body, elements, index, packed, 2)?;
                    lowering.store_group(body, scales, index, bits, 16)
                })
            })
        };

        if let Some(maximum) = inputs.get(1) {
            // Either sign of zero must give a positive zero scale and a positive encoder.
            let maximum = self.load(block, maximum.array(), zero)?;
            let maximum = append(block, math::absf(maximum, location)?)?;
            self.with_participants(block, Participants::Compute, |lowering, body| {
                encode(lowering, body, zero, zero, lowering.thread, maximum)
            })
        } else if warps > 1 {
            // Borrow the output buffer of the packed elements for the partial maxima. Each participating warp owns at
            // least 16 elements, so its 8 or more packed bytes can hold an `F32` maximum. All readers must finish
            // before the encoder overwrites the buffer, which the second block barrier below ensures.
            let r#type = ArrayType::new_static(DataType::F32, [warps]);
            let (view, _) = memref_type(self.mlir_context, &r#type, true)?;
            let view = append(block, memref::view(elements.memref(), zero, &[], view, location)?)?;
            let maxima = Buffer { owner: elements.owner, storage: Storage::Shared(view), r#type };
            self.distributed(block, warps * 32, |lowering, body, thread| {
                let value = maximum(lowering, body, zero, thread)?;
                let lane = append(body, arith::remui(thread, warp, location)?)?;
                let leader = append(body, arith::cmpi(lane, zero, IntegerComparisonPredicate::Equal, location)?)?;
                lowering.when(body, leader, |body| {
                    let index = append(body, arith::divui(thread, warp, location)?)?;
                    lowering.store(body, &maxima, index, value)
                })
            })?;

            // Cycling through the slots gives every shuffle group all of the maxima, possibly with repeats, even when
            // the number of warps is not a power of two.
            let slots = self.index(block, warps)?;
            let index = append(block, arith::remui(self.thread, slots, location)?)?;
            self.barrier(block)?;
            let partial = self.load(block, &maxima, index)?;
            self.barrier(block)?;
            self.with_participants(block, Participants::Compute, |lowering, body| {
                let maximum = lowering.reduce_lanes(body, partial, warps.next_power_of_two(), false)?;
                encode(lowering, body, zero, zero, lowering.thread, maximum)
            })
        } else {
            self.distributed(block, groups * 32, |lowering, body, thread| {
                let group = append(body, arith::divui(thread, warp, location)?)?;
                let lane = append(body, arith::remui(thread, warp, location)?)?;
                let start = append(body, arith::muli(group, width, location)?)?;
                let maximum = maximum(lowering, body, start, lane)?;
                encode(lowering, body, group, start, lane, maximum)
            })
        }
    }

    /// Encodes the current thread's part of a 16-element `NVFP4` block. Returns the `F8E4M3FN` scale of the block,
    /// which is the same in every participating thread, followed by the `F4E2M1FN` codes of the thread's own values.
    /// Both are 32-bit words with the result in the low bits. Two codes share the low byte, with the first in its low
    /// four bits.
    ///
    /// `values` holds either one value or a pair of consecutive values, so a block spans 16 or 8 consecutive threads,
    /// all of which must call this function together. The factors are the outer scale, the encoder and the decoder of
    /// the group.
    ///
    /// For [`Nvfp4ScaleSelection::FourOverSix`] the sum of the absolute errors must follow the same balanced tree over
    /// adjacent elements as the reference, because another order can round differently and change the selected target.
    /// Each block therefore reduces adjacent errors first. A thread with a pair adds its two errors locally, which is
    /// the first level of the tree, and the shuffles perform the remaining levels in the same order.
    ///
    /// ```text
    ///                                                                 One Value   Pair of Values
    ///                                                                 per Thread  per Thread
    ///   elements  0     1     2     3     4     5     6     7    ...
    ///   pairs     └──┬──┘     └──┬──┘     └──┬──┘     └──┬──┘         distance 1  local
    ///   fours        └─────┬─────┘           └─────┬─────┘            distance 2  distance 1
    ///   eights             └───────────┬───────────┘                  distance 4  distance 2
    ///   block                          └────────────────────── ...    distance 8  distance 4
    /// ```
    fn nvfp4_codes(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        values: &[KernelValue<'c, 't>],
        [scale, encoder, decoder]: [KernelValue<'c, 't>; 3],
        selection: Nvfp4ScaleSelection,
    ) -> Result<(KernelValue<'c, 't>, KernelValue<'c, 't>), Error> {
        debug_assert!(matches!(values.len(), 1 | 2));

        let location = self.location;
        let lanes = 16 / values.len();

        let mut maximum = append(block, math::absf(values[0], location)?)?;
        if let [_, high] = values {
            let high = append(block, math::absf(*high, location)?)?;
            maximum = append(block, arith::maximumf(maximum, high, location)?)?;
        }

        let maximum = self.reduce_lanes(block, maximum, lanes, false)?;
        let one = self.float32(block, 1.0)?;
        let candidate = |body: &mut DetachedBlock<'c, 't>, reciprocal| {
            let reciprocal = self.float32(body, reciprocal)?;
            let factor = append(body, arith::mulf(encoder, reciprocal, location)?)?;
            let scaled = append(body, arith::mulf(maximum, factor, location)?)?;
            let bits = self.encode(body, scaled, DataType::F8E4M3FN)?;
            let block_scale = self.decode(body, bits, DataType::F8E4M3FN)?;
            let divisor = append(body, arith::mulf(block_scale, decoder, location)?)?;
            let inverse = self.saturated_divide(body, one, divisor)?;

            let mut packed = None;
            let mut error = None;
            for &value in values {
                let scaled = append(body, arith::mulf(value, inverse, location)?)?;
                let code = self.encode(body, scaled, DataType::F4E2M1FN)?;
                packed = Some(if let Some(low) = packed {
                    let shift = self.integer(body, 32, 4)?;
                    let high = append(body, arith::shli(code, shift, location)?)?;
                    append(body, arith::ori(low, high, location)?)?
                } else {
                    code
                });

                if selection == Nvfp4ScaleSelection::FourOverSix {
                    // The restored value has the sign of the input, so the difference of the magnitudes gives the
                    // error. Taking the magnitude also keeps the final multiplication separate from the subtraction.
                    // Fusing the two would round differently.
                    let restored = self.decode(body, code, DataType::F4E2M1FN)?;
                    let restored = append(body, arith::mulf(restored, block_scale, location)?)?;
                    let restored = append(body, arith::mulf(restored, scale, location)?)?;
                    let restored = append(body, math::absf(restored, location)?)?;
                    let magnitude = append(body, math::absf(value, location)?)?;
                    let difference = append(body, arith::subf(restored, magnitude, location)?)?;
                    let difference = append(body, math::absf(difference, location)?)?;
                    error = Some(if let Some(previous) = error {
                        append(body, arith::addf(previous, difference, location)?)?
                    } else {
                        difference
                    });
                }
            }

            let error = error.map(|error| self.reduce_lanes(body, error, lanes, true)).transpose()?;
            Ok::<_, Error>((bits, packed.unwrap(), error))
        };

        let (bits, code, error) = candidate(block, 1.0 / 6.0)?;
        let Some(six) = error else { return Ok((bits, code)) };
        let (four_bits, four_code, four) = candidate(block, 0.25)?;
        let better =
            append(block, arith::cmpf(four.unwrap(), six, FloatingPointComparisonPredicate::LessThan, location)?)?;
        let bits = append(block, arith::select(better, four_bits, bits, location)?)?;
        let code = append(block, arith::select(better, four_code, code, location)?)?;
        Ok((bits, code))
    }

    /// Encodes a tile as `MXFP8`. Each warp encodes one block of 32 elements at a time with one element per thread, and
    /// it finds the maximum of the block through warp shuffles. The first thread of the warp stores the block scale.
    /// The caller publishes both outputs with a block barrier.
    fn quantize_mxfp8(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        input: &Buffer<'c, 't>,
        elements: &Buffer<'c, 't>,
        scales: &Buffer<'c, 't>,
    ) -> Result<(), Error> {
        let location = self.location;
        self.distributed(block, element_count(&shape(&input.r#type)?), |lowering, body, index| {
            let value = lowering.quantization_input(body, input, index)?;
            let magnitude = append(body, math::absf(value, location)?)?;
            let maximum = lowering.reduce_lanes(body, magnitude, 32, false)?;
            let (exponent, inverse) = lowering.mxfp8_scale(body, maximum)?;
            lowering.store_group(body, scales, index, exponent, 32)?;

            let scaled = append(body, arith::mulf(value, inverse, location)?)?;
            let code = lowering.encode(body, scaled, DataType::F8E4M3FN)?;
            let byte = append(body, arith::trunci(code, lowering.mlir_context.signless_integer_type(8), location)?)?;
            lowering.store(body, elements, index, byte)
        })
    }

    /// Computes the standard `MXFP8` scale of a block from the non-negative `F32` maximum of its magnitudes. Returns
    /// the `F8E8M0FNU` code of the scale as a 32-bit word, followed by the reciprocal of the scale as an `F32` value.
    ///
    /// The code comes directly from the biased exponent of the maximum, minus eight because the largest finite
    /// `F8E4M3FN` value has exponent eight. The least scale is `2^-126` even for zero and subnormal blocks.
    fn mxfp8_scale(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        maximum: KernelValue<'c, 't>,
    ) -> Result<(KernelValue<'c, 't>, KernelValue<'c, 't>), Error> {
        let location = self.location;
        let shift = self.integer(block, 32, 23)?;
        let eight = self.integer(block, 32, 8)?;
        let one = self.integer(block, 32, 1)?;
        let bits = append(block, arith::bitcast(maximum, self.mlir_context.signless_integer_type(32), location)?)?;
        let exponent = append(block, arith::shrui(bits, shift, location)?)?;
        let exponent = append(block, arith::subi(exponent, eight, location)?)?;
        let exponent = append(block, arith::maxsi(exponent, one, location)?)?;

        // Both the scale and its reciprocal are normal powers of two. Their biased exponents sum to 254.
        let twice_bias = self.integer(block, 32, 254)?;
        let inverse = append(block, arith::subi(twice_bias, exponent, location)?)?;
        let bits = append(block, arith::shli(inverse, shift, location)?)?;
        let inverse = append(block, arith::bitcast(bits, self.mlir_context.float32_type(), location)?)?;

        Ok((exponent, inverse))
    }

    /// Loads one element of the unquantized tile as `F32`. A `BF16` element widens exactly, so all group statistics and
    /// roundings use `F32` arithmetic. The caller must establish that `index` is in bounds.
    fn quantization_input(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        input: &Buffer<'c, 't>,
        index: KernelValue<'c, 't>,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let value = self.load(block, input, index)?;
        if input.r#type.data_type() == DataType::BF16 {
            append(block, arith::extf(value, self.mlir_context.float32_type(), self.location)?)
        } else {
            Ok(value)
        }
    }

    /// Reduces one `F32` value per thread over aligned groups of `lanes` consecutive threads of a warp. Every thread of
    /// the group receives the sum if `sum` is set and the maximum otherwise. All threads of the group must participate.
    ///
    /// `lanes` must be a power of two of at most 32. The threads exchange values at distances 1, 2, 4 and so on, which
    /// combines adjacent pairs first and matches the summation order used by four-over-six scale selection.
    fn reduce_lanes(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        mut value: KernelValue<'c, 't>,
        lanes: usize,
        sum: bool,
    ) -> Result<KernelValue<'c, 't>, Error> {
        for bit in 0..lanes.ilog2() {
            let peer = self.shuffle(block, value, 1 << bit)?;
            value = if sum {
                append(block, arith::addf(value, peer, self.location)?)?
            } else {
                append(block, arith::maximumf(value, peer, self.location)?)?
            };
        }
        Ok(value)
    }

    /// Exchanges a register with another thread of the same warp and returns the value of that peer. The index of the
    /// peer within the warp is the index of the current thread with the bits of `bit` flipped, so `bit` is a mask
    /// (e.g., 4 for the peer at distance four) and not a bit position. Both threads must participate.
    pub(super) fn shuffle(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        value: KernelValue<'c, 't>,
        bit: u64,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let offset = self.integer(block, 32, bit)?;
        let width = self.integer(block, 32, 32)?;
        append(block, gpu::shuffle(value, offset, width, gpu::ShuffleMode::Xor, self.location)?)
    }

    /// Stores one byte for each group of `count` consecutive values of `index`. Only the thread whose `index` is a
    /// multiple of `count` stores the low byte of its `value`, at position `index / count` of `output`. The caller uses
    /// this function for results that all threads of a group share, such as a block scale.
    fn store_group(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        output: &Buffer<'c, 't>,
        index: KernelValue<'c, 't>,
        value: KernelValue<'c, 't>,
        count: usize,
    ) -> Result<(), Error> {
        let zero = self.index(block, 0)?;
        let count = self.index(block, count)?;
        let offset = append(block, arith::remui(index, count, self.location)?)?;
        let first = append(block, arith::cmpi(offset, zero, IntegerComparisonPredicate::Equal, self.location)?)?;
        self.when(block, first, |body| {
            let index = append(body, arith::divui(index, count, self.location)?)?;
            let byte = append(body, arith::trunci(value, self.mlir_context.signless_integer_type(8), self.location)?)?;
            self.store(body, output, index, byte)
        })
    }

    /// Divides a positive numerator by a non-negative denominator and limits the quotient to `f32::MAX`. This is the
    /// same finite saturation as in the host encoder. It gives blocks and groups of zeros a finite factor.
    fn saturated_divide(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        numerator: KernelValue<'c, 't>,
        denominator: KernelValue<'c, 't>,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let maximum = self.float32(block, f32::MAX)?;
        let quotient = self.precise_divide(block, numerator, denominator)?;
        append(block, arith::minimumf(quotient, maximum, self.location)?)
    }

    /// Divides two `F32` values and rounds the quotient to nearest. Mosaic lowers ordinary division to `div.full.f32`
    /// and reciprocals to `rcp.approx.f32`. An error of a single ulp can change the winning block scale, so this
    /// function requests round-to-nearest explicitly through `llvm.nvvm.div.rn.f`.
    pub(super) fn precise_divide(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        numerator: KernelValue<'c, 't>,
        denominator: KernelValue<'c, 't>,
    ) -> Result<KernelValue<'c, 't>, Error> {
        append(
            block,
            llvm::call_intrinsic(
                &[numerator, denominator],
                &[],
                Some(self.mlir_context.float32_type().as_ref()),
                self.mlir_context.string_attribute("llvm.nvvm.div.rn.f").as_ref(),
                None,
                None,
                None,
                None,
                None,
                self.location,
            )?,
        )
    }

    /// Emits an `F32` constant with the exact bits of `value`. The compiler has already rounded the value once to
    /// `F32`, which is the type of all computations in this module.
    fn float32(&self, block: &mut DetachedBlock<'c, 't>, value: f32) -> Result<KernelValue<'c, 't>, Error> {
        self.literal(block, DataType::F32, u64::from(value.to_bits()))
    }

    /// Encodes a finite `F32` value as `F4E2M1FN` or `F8E4M3FN`. The magnitude saturates at the largest finite value of
    /// the format and rounds once to nearest with ties to even. The sign is retained, including the sign of zero.
    ///
    /// Returns the code in the low bits of an `i32`, with zeros above it. The code keeps this type until packing so
    /// that it can cross a warp shuffle.
    fn encode(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        value: KernelValue<'c, 't>,
        data_type: DataType,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let location = self.location;
        let integer = self.mlir_context.signless_integer_type(32);
        let (maximum, minimum, mantissa) = format_parameters(data_type);
        let bits = append(block, arith::bitcast(value, integer, location)?)?;
        let sign = self.integer(block, 32, 1 << 31)?;
        let sign = append(block, arith::andi(bits, sign, location)?)?;
        let shift = self.integer(block, 32, (32 - data_type.bit_width()) as u64)?;
        let sign = append(block, arith::shrui(sign, shift, location)?)?;

        // Round the discarded tail by adding just under half a unit, plus one when the last retained bit is odd. The
        // subtraction that follows converts the `F32` exponent bias to the bias of the target format.
        let maximum = self.float32(block, maximum)?;
        let magnitude = append(block, math::absf(value, location)?)?;
        let magnitude = append(block, arith::minimumf(magnitude, maximum, location)?)?;
        let bits = append(block, arith::bitcast(magnitude, integer, location)?)?;
        let shift = self.integer(block, 32, 23 - mantissa)?;
        let one = self.integer(block, 32, 1)?;
        let retained = append(block, arith::shrui(bits, shift, location)?)?;
        let odd = append(block, arith::andi(retained, one, location)?)?;
        let bias = self.integer(block, 32, (1 << (22 - mantissa)) - 1)?;
        let bias = append(block, arith::addi(bias, odd, location)?)?;
        let rounded = append(block, arith::addi(bits, bias, location)?)?;
        let rounded = append(block, arith::shrui(rounded, shift, location)?)?;
        let offset = self.integer(block, 32, ((minimum.to_bits() as u64 >> 23) - 1) << mantissa)?;
        let normal = append(block, arith::subi(rounded, offset, location)?)?;

        // At this power of two an `F32` ulp is exactly one subnormal in the target format. The addition performs the
        // rounding once, even for values just above or below a midpoint.
        let base = minimum * (1u32 << (23 - mantissa)) as f32;
        let base_bits = self.integer(block, 32, u64::from(base.to_bits()))?;
        let base = self.float32(block, base)?;
        let shifted = append(block, arith::addf(magnitude, base, location)?)?;
        let shifted = append(block, arith::bitcast(shifted, integer, location)?)?;
        let subnormal = append(block, arith::subi(shifted, base_bits, location)?)?;
        let minimum = self.float32(block, minimum)?;
        let small =
            append(block, arith::cmpf(magnitude, minimum, FloatingPointComparisonPredicate::LessThan, location)?)?;
        let code = append(block, arith::select(small, subnormal, normal, location)?)?;
        append(block, arith::ori(sign, code, location)?)
    }

    /// Expands the sign, exponent and mantissa of one `F4E2M1FN` or `F8E4M3FN` code to `F32` without rounding.
    ///
    /// `code` is an `i32` with the code in its low bits. Higher bits are ignored, so a packed byte can supply its low
    /// four bits directly. Subnormal codes have the same spacing as the smallest normal ones. The two `F8E4M3FN` codes
    /// with all magnitude bits set decode to NaN. `F4E2M1FN` has no NaN.
    fn decode(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        code: KernelValue<'c, 't>,
        data_type: DataType,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let location = self.location;
        let float = self.mlir_context.float32_type();
        let integer = self.mlir_context.signless_integer_type(32);
        let (_, minimum, mantissa) = format_parameters(data_type);
        let mask = 1 << (data_type.bit_width() - 1);
        let magnitude_mask = self.integer(block, 32, mask - 1)?;
        let magnitude = append(block, arith::andi(code, magnitude_mask, location)?)?;
        let sign_mask = self.integer(block, 32, mask)?;
        let sign = append(block, arith::andi(code, sign_mask, location)?)?;
        let shift = self.integer(block, 32, (32 - data_type.bit_width()) as u64)?;
        let sign = append(block, arith::shli(sign, shift, location)?)?;

        let first = self.integer(block, 32, 1 << mantissa)?;
        let small =
            append(block, arith::cmpi(magnitude, first, IntegerComparisonPredicate::UnsignedLessThan, location)?)?;
        let shift = self.integer(block, 32, 23 - mantissa)?;
        let fraction = append(block, arith::shli(magnitude, shift, location)?)?;
        let normal = self.integer(block, 32, u64::from(minimum.to_bits() - (1 << 23)))?;
        let normal = append(block, arith::addi(fraction, normal, location)?)?;
        let base = self.integer(block, 32, u64::from(minimum.to_bits()))?;
        let shifted = append(block, arith::addi(fraction, base, location)?)?;
        let shifted = append(block, arith::bitcast(shifted, float, location)?)?;
        let minimum = self.float32(block, minimum)?;
        let subnormal = append(block, arith::subf(shifted, minimum, location)?)?;
        let subnormal = append(block, arith::bitcast(subnormal, integer, location)?)?;
        let mut bits = append(block, arith::select(small, subnormal, normal, location)?)?;
        if data_type == DataType::F8E4M3FN {
            let invalid =
                append(block, arith::cmpi(magnitude, magnitude_mask, IntegerComparisonPredicate::Equal, location)?)?;
            let nan = self.integer(block, 32, u64::from(f32::NAN.to_bits()))?;
            bits = append(block, arith::select(invalid, nan, bits, location)?)?;
        }
        let bits = append(block, arith::ori(sign, bits, location)?)?;
        append(block, arith::bitcast(bits, float, location)?)
    }

    /// Reconstructs a tile directly into the consumer's `BF16` buffer. The input is `NVFP4` if `outer` is present and
    /// `MXFP8` otherwise.
    ///
    /// Each computation thread reconstructs whole elements on its own. It multiplies the element by its block scale and
    /// then by its outer scale in `F32` and rounds to `BF16` once at the end. Invalid codes and scales produce NaN. No
    /// step communicates between threads, and the caller publishes the output with a block barrier.
    fn dequantize(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        elements: &Buffer<'c, 't>,
        scales: &Buffer<'c, 't>,
        outer: Option<&Buffer<'c, 't>>,
        output: &Buffer<'c, 't>,
    ) -> Result<(), Error> {
        let location = self.location;
        let integer = self.mlir_context.signless_integer_type(32);
        let dimensions = shape(&output.r#type)?;
        let count = element_count(&dimensions);
        let group = match outer {
            Some(outer) => count / shape(&outer.r#type)?[0],
            None => count,
        };
        let block_size = self.index(block, if outer.is_some() { 16 } else { 32 })?;
        self.distributed(block, count, |lowering, body, index| {
            let position = append(body, arith::divui(index, block_size, location)?)?;
            let scale = lowering.load(body, scales, position)?;
            let scale = append(body, arith::extui(scale, integer, location)?)?;
            let result = if let Some(outer) = outer {
                let scale = lowering.decode(body, scale, DataType::F8E4M3FN)?;
                let two = lowering.index(body, 2)?;
                let position = append(body, arith::divui(index, two, location)?)?;
                let packed = lowering.load(body, elements, position)?;
                let packed = append(body, arith::extui(packed, integer, location)?)?;
                let four = lowering.integer(body, 32, 4)?;
                let high = append(body, arith::shrui(packed, four, location)?)?;
                let offset = append(body, arith::remui(index, two, location)?)?;
                let zero = lowering.index(body, 0)?;
                let first = append(body, arith::cmpi(offset, zero, IntegerComparisonPredicate::Equal, location)?)?;
                let code = append(body, arith::select(first, packed, high, location)?)?;
                let element = lowering.decode(body, code, DataType::F4E2M1FN)?;
                let value = append(body, arith::mulf(element, scale, location)?)?;
                let group = lowering.index(body, group)?;
                let position = append(body, arith::divui(index, group, location)?)?;
                let outer = lowering.load(body, outer, position)?;
                append(body, arith::mulf(value, outer, location)?)?
            } else {
                // `F8E8M0FNU` uses exponent zero for `2^-127` and reserves 255 for NaN.
                let zero = lowering.integer(body, 32, 0)?;
                let maximum = lowering.integer(body, 32, 255)?;
                let smallest = lowering.integer(body, 32, 1 << 22)?;
                let nan = lowering.integer(body, 32, u64::from(f32::NAN.to_bits()))?;
                let shift = lowering.integer(body, 32, 23)?;
                let bits = append(body, arith::shli(scale, shift, location)?)?;
                let small = append(body, arith::cmpi(scale, zero, IntegerComparisonPredicate::Equal, location)?)?;
                let bits = append(body, arith::select(small, smallest, bits, location)?)?;
                let invalid = append(body, arith::cmpi(scale, maximum, IntegerComparisonPredicate::Equal, location)?)?;
                let bits = append(body, arith::select(invalid, nan, bits, location)?)?;
                let scale = append(body, arith::bitcast(bits, lowering.mlir_context.float32_type(), location)?)?;
                let code = lowering.load(body, elements, index)?;
                let code = append(body, arith::extui(code, integer, location)?)?;
                let element = lowering.decode(body, code, DataType::F8E4M3FN)?;
                append(body, arith::mulf(element, scale, location)?)?
            };
            let result = append(body, arith::truncf(result, lowering.mlir_context.bfloat16_type(), location)?)?;
            lowering.store(body, output, index, result)
        })
    }
}

/// Returns the largest finite magnitude, the smallest normal magnitude and the number of fraction bits of `F4E2M1FN` or
/// `F8E4M3FN`. No other data type is valid.
fn format_parameters(data_type: DataType) -> (f32, f32, u64) {
    match data_type {
        DataType::F4E2M1FN => (6.0, 1.0, 1),
        DataType::F8E4M3FN => (448.0, 1.0 / 64.0, 3),
        _ => unreachable!("the block format determines its element and scale types"),
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use ryft_core::{ArrayElement, bf16, f4e2m1fn, f8e4m3fn};
    use ryft_kernels::KernelSchedule;
    use ryft_macros::kernel;
    use ryft_mlir::dialects::{builtin, func};
    use ryft_mlir::{Block, Context, Operation, Type, Value};

    use crate::kernels::gpu::lowering::tests::{assert_serializes, integer_constant, is_shared, lowering, producer};
    use crate::kernels::gpu::operations::GpuOperation;
    use crate::kernels::gpu::quantization::{
        mxfp8_dequantize, mxfp8_quantize, nvfp4_dequantize, nvfp4_quantize, nvfp4_quantize_with_maximum,
    };
    use crate::kernels::gpu::tests::{named_operations, operations};
    use crate::kernels::gpu::{Compiler, Launch, Options, Target};

    use super::*;

    /// Reuses both kinds of outer scale in the same launch, with one consumer in each orientation.
    #[kernel(crate = "ryft_kernels", extension = self::GpuOperation)]
    fn nvfp4<T: ArrayElement>(
        #[input(data_type = T, rank = 2)] input: &Array,
        #[output(data_type = BF16, shape = [input.shape()[0], input.shape()[1]])] activations: &mut Array,
        #[output(data_type = BF16, shape = [input.shape()[1], input.shape()[0]])] weights: &mut Array,
    ) {
        let tile = input.load();
        let (elements, scales, outer) =
            nvfp4_quantize(tile, Nvfp4GlobalScaling::PerSlice, Nvfp4ScaleSelection::FourOverSix);
        activations.store(nvfp4_dequantize(elements, scales, outer));
        let (packed, blocks, group) =
            nvfp4_quantize(tile, Nvfp4GlobalScaling::PerGroup, Nvfp4ScaleSelection::FourOverSix);
        weights.store(nvfp4_dequantize(packed, blocks, group).transpose([1, 0]));
    }

    #[test]
    fn test_lowering_quantization_nvfp4() {
        let context = Context::new();
        let definition = nvfp4::definition::<f32>(&ArrayType::new_static(DataType::F32, [1, 48])).unwrap();
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap();
        let options = Options::default().with_launch(Launch::new(32).unwrap());
        let module = Compiler.module(&context, &kernel, &target, &options, &KernelSchedule::default()).unwrap();
        assert_eq!(module.verify(), Ok(true));

        let mut comparisons = 0;
        let mut pairs = 0;
        let mut writes = 0;
        let mut factors = Vec::new();
        for operation in operations(&module) {
            match operation.name().as_str().unwrap() {
                "arith.cmpf" => {
                    let left = producer(operation.operand_value(0).unwrap());
                    if left.name().as_str() == Ok("arith.addf") {
                        let right = producer(operation.operand_value(1).unwrap());
                        assert_eq!(right.name().as_str(), Ok("arith.addf"));
                        comparisons += 1;
                    }
                }
                "arith.ori" => {
                    // The even lane keeps its own low nibble and takes the upper nibble from its adjacent odd lane.
                    let high = producer(operation.operand_value(1).unwrap());
                    if high.name().as_str() != Ok("arith.shli") {
                        continue;
                    }
                    assert_eq!(integer_constant(high.operand_value(1).unwrap()), 4);
                    let shuffle = producer(high.operand_value(0).unwrap());
                    assert_eq!(shuffle.name().as_str(), Ok("gpu.shuffle"));
                    assert_eq!(integer_constant(shuffle.operand_value(1).unwrap()), 1);
                    assert_eq!(operation.operand_value(0).unwrap(), shuffle.operand_value(0).unwrap());
                    pairs += 1;
                }
                "memref.store" if !is_shared(operation.operand_value(1).unwrap()) => writes += 1,
                "memref.store" => {
                    let value = operation.operand_value(0).unwrap();
                    if value.r#type().unwrap() == context.float32_type().as_ref() {
                        let scale = producer(value);
                        if matches!(scale.name().as_str(), Ok("arith.mulf" | "llvm.call_intrinsic")) {
                            let factor = producer(scale.operand_value(1).unwrap());
                            factors.push(integer_constant(factor.operand_value(0).unwrap()));
                        }
                    }
                }
                _ => {}
            }
        }

        assert_eq!(comparisons, 2);
        assert_eq!(pairs, 2);
        assert_eq!(writes, 2);

        // The two rules produce identical outer scale shapes for one row, but their rounding and range still differ.
        assert_eq!(factors, [i64::from((1.0f32 / 1536.0).to_bits()), i64::from(2688.0f32.to_bits())]);
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_quantization_nvfp4_pairs() {
        let context = Context::new();
        let target = Target::new(10, 0).unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap());

        // For a single 192-element row all four warps find the maximum, but only three pack the result.
        for definition in [
            nvfp4::definition::<f32>(&ArrayType::new_static(DataType::F32, [2, 64])).unwrap(),
            nvfp4::definition::<bf16>(&ArrayType::new_static(DataType::BF16, [2, 128])).unwrap(),
            nvfp4::definition::<bf16>(&ArrayType::new_static(DataType::BF16, [1, 192])).unwrap(),
        ] {
            let kernel = definition.verify().unwrap();
            let module = Compiler.module(&context, &kernel, &target, &options, &KernelSchedule::default()).unwrap();

            assert_eq!(module.verify(), Ok(true));

            // Each per-row candidate packs two local nibbles before selection. The shared maximum still
            // uses one element per lane and obtains the high nibble from its neighbor after selection.
            let sources = operations(&module)
                .into_iter()
                .filter(|op| op.name().as_str() == Ok("arith.ori"))
                .map(|op| producer(op.operand_value(1).unwrap()))
                .filter(|op| op.name().as_str() == Ok("arith.shli"))
                .map(|op| {
                    assert_eq!(integer_constant(op.operand_value(1).unwrap()), 4);
                    producer(op.operand_value(0).unwrap()).name().as_str().unwrap().to_owned()
                })
                .collect::<Vec<_>>();
            assert_eq!(sources, ["arith.ori", "arith.ori", "gpu.shuffle"]);
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_lowering_quantization_shared_maximum() {
        let context = Context::new();
        let definition = nvfp4::definition::<f32>(&ArrayType::new_static(DataType::F32, [3, 48])).unwrap();
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap();
        let reductions = |threads| {
            let options = Options::default().with_launch(Launch::new(threads).unwrap());
            let module = Compiler.module(&context, &kernel, &target, &options, &KernelSchedule::default()).unwrap();
            assert_eq!(module.verify(), Ok(true));

            let operations = operations(&module);
            let steps = operations
                .iter()
                .filter(|operation| operation.name().as_str() == Ok("scf.for") && operation.result_count() == 1)
                .map(|operation| integer_constant(operation.operand_value(1).unwrap()))
                .collect::<Vec<_>>();

            // The packed output may only overwrite the partial maxima once all warps have read them.
            let slots = operations
                .windows(3)
                .filter(|window| {
                    window[0].name().as_str() == Ok("gpu.barrier")
                        && window[1].name().as_str() == Ok("memref.load")
                        && is_shared(window[1].operand_value(0).unwrap())
                        && window[2].name().as_str() == Ok("gpu.barrier")
                })
                .map(|window| {
                    let index = producer(window[1].operand_value(1).unwrap());
                    assert_eq!(index.name().as_str(), Ok("arith.remui"));
                    integer_constant(index.operand_value(1).unwrap())
                })
                .collect::<Vec<_>>();
            (steps, slots)
        };

        // Activation rows keep their own maxima. At most five warps can share the 144 weights.
        assert_eq!(reductions(32), (vec![2, 5], vec![]));
        assert_eq!(reductions(96), (vec![2, 2], vec![3]));
        assert_eq!(reductions(192), (vec![2, 1], vec![5]));
    }

    #[test]
    fn test_lowering_quantization_supplied_maximum() {
        #[kernel(crate = "ryft_kernels", extension = self::GpuOperation)]
        fn weights(
            #[input(data_type = F32, rank = 2)] input: &Array,
            #[input(data_type = F32, rank = 2)] maximum: &Array,
            #[output(data_type = U8, shape = [3, 24])] output: &mut Array,
        ) {
            let (elements, _, _) = nvfp4_quantize_with_maximum(input.load(), maximum.load(), Nvfp4ScaleSelection::Six);
            output.store(elements);
        }

        let context = Context::new();
        let input = ArrayType::new_static(DataType::F32, [3, 48]);
        let maximum = ArrayType::new_static(DataType::F32, [1, 1]);
        let definition = weights::definition(&input, &maximum).unwrap();
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap();
        let options = Options::default().with_launch(Launch::new(96).unwrap());
        let module = Compiler.module(&context, &kernel, &target, &options, &KernelSchedule::default()).unwrap();
        assert_eq!(module.verify(), Ok(true));

        // Both divisions use the same normalized maximum. Taking the reciprocal of the scale changes rounding.
        let [scale, encoder, _, _] = named_operations(&module, "llvm.call_intrinsic");
        let maximum = scale.operand_value(0).unwrap();
        let magnitude = producer(maximum);
        assert_eq!(magnitude.name().as_str(), Ok("math.absf"));
        assert_eq!(producer(magnitude.operand_value(0).unwrap()).name().as_str(), Ok("memref.load"));
        assert_eq!(encoder.operand_value(1).unwrap(), maximum);
        assert_eq!(encoder.operand_value(0).unwrap(), scale.operand_value(1).unwrap());

        // Six compares only against the two formats' normal thresholds and decodes only the block scale.
        let [_, _] = named_operations(&module, "arith.cmpf");
        let [_] = named_operations(&module, "arith.subf");
    }

    #[test]
    fn test_lowering_quantization_partial_warp() {
        let context = Context::new();
        let definition = nvfp4::definition::<f32>(&ArrayType::new_static(DataType::F32, [1, 16])).unwrap();
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap();
        let options = Options::default().with_launch(Launch::new(16).unwrap());
        let result = Compiler.module(&context, &kernel, &target, &options, &KernelSchedule::default());
        let Err(Error::Instruction { source, .. }) = result else {
            panic!("expected a diagnostic on the quantization instruction");
        };
        assert!(matches!(
            *source,
            Error::Unsupported { operation: "mosaic_gpu.nvfp4_quantize", reason }
                if reason == "block quantization requires whole warps",
        ));
    }

    #[test]
    fn test_lowering_quantization_mxfp8() {
        #[kernel(crate = "ryft_kernels", extension = self::GpuOperation)]
        fn mxfp8(
            #[input(data_type = BF16, rank = 2)] input: &Array,
            #[output(data_type = BF16, shape = [input.shape()[0], input.shape()[1]])] output: &mut Array,
        ) {
            let (elements, scales) = mxfp8_quantize(input.load());
            output.store(mxfp8_dequantize(elements, scales));
        }

        let context = Context::new();
        let definition = mxfp8::definition(&ArrayType::new_static(DataType::BF16, [3, 64])).unwrap();
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap();
        let module = Compiler
            .module(&context, &kernel, &target, &Options::default(), &KernelSchedule::default())
            .unwrap();
        assert_eq!(module.verify(), Ok(true));

        let [scale] = named_operations(&module, "arith.maxsi");
        let difference = producer(scale.operand_value(0).unwrap());
        assert_eq!(difference.name().as_str(), Ok("arith.subi"));
        assert_eq!(integer_constant(difference.operand_value(1).unwrap()), 8);
        assert_eq!(integer_constant(scale.operand_value(1).unwrap()), 1);

        let inverse = operations(&module)
            .into_iter()
            .find(|operation| {
                operation.name().as_str() == Ok("arith.subi")
                    && operation.operand_value(1).unwrap() == scale.result(0).unwrap().as_ref()
            })
            .unwrap();
        assert_eq!(integer_constant(inverse.operand_value(0).unwrap()), 254);
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_encode() {
        let context = Context::new();
        let location = context.unknown_location();
        let index = context.index_type().as_ref();
        let mut block = context.block(&[(index, location), (index, location)]);
        let lowering = lowering(&context, block.argument(0).unwrap().as_ref(), block.argument(1).unwrap().as_ref());
        let integer = context.signless_integer_type(32);
        let mut results = Vec::new();
        let mut expected = Vec::new();

        // Check both midpoint directions, values next to the first midpoint, signed zero and finite saturation.
        for data_type in [DataType::F4E2M1FN, DataType::F8E4M3FN] {
            let half = if data_type == DataType::F4E2M1FN { 0.25f32 } else { 1.0 / 1024.0 };
            for value in [-0.0, half.next_down(), half, half.next_up(), -3.0 * half, 1.0625, 1.25, -1.75, 5.0, -512.0] {
                let input = lowering.float32(&mut block, value).unwrap();
                let code = lowering.encode(&mut block, input, data_type).unwrap();
                let output = lowering.decode(&mut block, code, data_type).unwrap();
                let bits = append(&mut block, arith::bitcast(output, integer, location).unwrap()).unwrap();
                results.extend([code, bits]);

                let (code, restored) = if data_type == DataType::F4E2M1FN {
                    let rounded = f4e2m1fn::from_f32(value).unwrap();
                    (rounded.to_bits(), rounded.to_f32())
                } else {
                    let rounded = f8e4m3fn::from_f32(value.clamp(-448.0, 448.0)).unwrap();
                    (rounded.to_bits(), rounded.to_f32())
                };
                expected.extend([u32::from(code), restored.to_bits()]);
            }
        }

        // Fold the actual emitted arithmetic so this test also runs without a GPU.
        let attributes = func::FuncAttributes {
            arguments: vec![index.into(), index.into()],
            results: vec![integer.as_ref().into(); results.len()],
            ..Default::default()
        };
        block.append_operation(func::r#return(&results, location).unwrap()).unwrap();
        let module = context.module(location).unwrap();
        let function = func::func("round", attributes, block.try_into().unwrap(), location).unwrap();
        module.body().unwrap().append_operation(function).unwrap();
        let mut manager = context.pass_manager().unwrap();
        manager.add_pass(builtin::create_transforms_canonicalizer_pass().unwrap());
        assert!(manager.run(&module.as_operation().unwrap()).is_success());

        let [result] = named_operations(&module, "func.return");
        let values = result.operand_values().map(|value| integer_constant(value.unwrap()) as u32).collect::<Vec<_>>();
        assert_eq!(values, expected);
    }
}
