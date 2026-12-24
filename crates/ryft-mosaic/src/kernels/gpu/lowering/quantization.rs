//! Block quantization. A lane encodes one or two values of a distributed tile or a complete register row.
//! Each `NVFP4` block reduces adjacent errors first. Reconstruction needs no collective.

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

/// Each lane retains two consecutive values while the warp reduces a 64-element row.
pub(super) fn pairs_nvfp4(input: &ArrayType, scaling: Nvfp4GlobalScaling) -> bool {
    scaling == Nvfp4GlobalScaling::PerSlice && matches!(input.static_dimensions().as_deref(), Some([_, 64]))
}

impl<'c, 't> Lowering<'c, 't> {
    /// Emits the complete tile operation and publishes its outputs to the next consumer in the kernel.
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

    /// Encodes one lane's row of finite `F32` values. The first block's `E8M0` scale occupies the low byte of the
    /// returned word. Unused bytes are zero.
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
        let convert = self.mlir_context.string_attribute("llvm.nvvm.ff.to.e4m3x2.rn");

        // Keep the sign of a rounded zero. LLVM requires an explicit `pzo` operand on this intrinsic.
        let positive_zero = self.integer(block, 1, 0)?;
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

            // PTX packs the first operand into the high byte. The earlier column belongs in the low byte.
            for (i, &[low, high]) in elements.as_chunks::<2>().0.iter().enumerate() {
                let low = append(block, arith::mulf(low, inverse, location)?)?;
                let high = append(block, arith::mulf(high, inverse, location)?)?;
                let code = append(
                    block,
                    llvm::call_intrinsic(
                        &[high, low, positive_zero],
                        &[],
                        Some(pair.as_ref()),
                        convert.as_ref(),
                        None,
                        None,
                        None,
                        None,
                        None,
                        location,
                    )?,
                )?;

                let index = self.integer(block, 32, (group * 16 + i) as u64)?;
                codes = append(block, llvm::insert_element(codes, code, index, pairs.as_ref(), location)?)?;
            }
        }

        let dimensions = [VectorTypeDimension::Fixed(width)];
        let bytes = self.mlir_context.vector_type(self.mlir_context.signless_integer_type(8), &dimensions, location)?;
        let arguments = vector::BitCastArguments { source: codes, result_type: bytes.as_ref() };

        Ok((append(block, vector::bit_cast(arguments, location)?)?, scales))
    }

    /// Computes three separately rounded scale factors per group. Compute warps reduce a single group together.
    /// Independent groups keep their maxima in registers.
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

        // The final half warp may have no block to encode. Keep all lanes in the shuffle and mask its stores.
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
            // Taking the reciprocal of the stored outer scale changes the winning target near rounding boundaries.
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

        if pairs_nvfp4(&input.r#type, global_scaling) {
            return self.distributed(block, groups * 32, |lowering, body, thread| {
                let group = append(body, arith::divui(thread, warp, location)?)?;
                let lane = append(body, arith::remui(thread, warp, location)?)?;
                let low = append(body, arith::addi(thread, thread, location)?)?;
                let one = lowering.index(body, 1)?;
                let high = append(body, arith::addi(low, one, location)?)?;
                let low = lowering.quantization_input(body, input, low)?;
                let high = lowering.quantization_input(body, input, high)?;
                let a = append(body, math::absf(low, location)?)?;
                let b = append(body, math::absf(high, location)?)?;
                let maximum = append(body, arith::maximumf(a, b, location)?)?;
                let maximum = lowering.reduce_lanes(body, maximum, 32, false)?;
                let factors = factors(lowering, body, group, lane, maximum)?;
                let (bits, packed) = lowering.nvfp4_codes(body, &[low, high], factors, scale_selection)?;
                let byte =
                    append(body, arith::trunci(packed, lowering.mlir_context.signless_integer_type(8), location)?)?;
                lowering.store(body, elements, thread, byte)?;
                lowering.store_group(body, scales, thread, bits, 8)
            });
        }

        let encode = |lowering: &mut Self, body: &mut DetachedBlock<'c, 't>, group, start, first, maximum| {
            let factors = factors(lowering, body, group, first, maximum)?;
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
            // Each participating warp owns at least 16 elements, so its packed bytes can hold an `F32` maximum.
            // All readers must finish before the encoder reuses the buffer.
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

            // Cycling through the slots gives every power-of-two shuffle group all maxima, possibly with repeats.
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

    /// Chooses the scale for a 16-element block. A lane contributes either one value or a pair of consecutive values.
    /// In the latter case it performs the first step of each reduction locally, in the same order.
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
                    // Comparing magnitudes keeps the final multiply separate from subtraction.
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

    /// Encodes one distributed `MXFP8` block per warp.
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

    /// Computes the standard `MXFP8` scale directly from the biased exponent. The least scale is `2^-126` even for zero
    /// and subnormal blocks. The largest finite `F8E4M3FN` value has exponent eight.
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

    /// Widens a single input exactly before computing group statistics and rounding.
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

    /// Combines adjacent pairs first, matching the summation order used by four-over-six scale selection.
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

    /// Exchanges a register with the peer whose lane differs in the specified bit.
    fn shuffle(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        value: KernelValue<'c, 't>,
        bit: u64,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let offset = self.integer(block, 32, bit)?;
        let width = self.integer(block, 32, 32)?;
        append(block, gpu::shuffle(value, offset, width, gpu::ShuffleMode::Xor, self.location)?)
    }

    /// Stores the low byte from the first lane of each contiguous group.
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

    /// Divides positive factors with the same finite saturation as the host encoder, including all-zero blocks.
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

    /// Mosaic lowers ordinary division to `div.full.f32` and reciprocals to `rcp.approx.f32`. An error of a single ulp
    /// can change the winning block scale, so request round-to-nearest explicitly.
    fn precise_divide(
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

    /// Emits a constant rounded once to the computation type.
    fn float32(&self, block: &mut DetachedBlock<'c, 't>, value: f32) -> Result<KernelValue<'c, 't>, Error> {
        self.literal(block, DataType::F32, u64::from(value.to_bits()))
    }

    /// Encodes a finite magnitude with saturation and round-to-nearest-even, retaining the original sign of zero. Keep
    /// the low bits of an `i32` until packing so the same code can cross a warp shuffle.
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

        // Round the discarded tail by adding just under half a unit, plus one when the retained bit is odd.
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

    /// Expands one sign, exponent and mantissa to `F32`. Subnormals share the first normal binade's spacing.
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

    /// Reconstructs a tile directly into the consumer's `BF16` buffer. The outer scale applies after the block scale.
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

/// Returns the largest finite magnitude, smallest normal magnitude and number of fraction bits.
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

    use ryft_core::{f4e2m1fn, f8e4m3fn};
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
    use crate::kernels::gpu::{Compiler, Options, Target};

    use super::*;

    /// Reuses both kinds of outer scale in the same launch, with one consumer in each orientation.
    #[kernel(crate = "ryft_kernels", extension = self::GpuOperation)]
    fn nvfp4(
        #[input(data_type = F32, rank = 2)] input: &Array,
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
        let definition = nvfp4::definition(&ArrayType::new_static(DataType::F32, [1, 48])).unwrap();
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap().with_threads_per_block(32).unwrap();
        let module = Compiler
            .module(&context, &kernel, &target, &Options::default(), &KernelSchedule::default())
            .unwrap();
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
        let definition = nvfp4::definition(&ArrayType::new_static(DataType::F32, [2, 64])).unwrap();
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap().with_threads_per_block(32).unwrap();
        let module = Compiler
            .module(&context, &kernel, &target, &Options::default(), &KernelSchedule::default())
            .unwrap();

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

    #[test]
    fn test_lowering_quantization_shared_maximum() {
        let context = Context::new();
        let definition = nvfp4::definition(&ArrayType::new_static(DataType::F32, [3, 48])).unwrap();
        let kernel = definition.verify().unwrap();
        let reductions = |threads| {
            let target = Target::new(10, 0).unwrap().with_threads_per_block(threads).unwrap();
            let module = Compiler
                .module(&context, &kernel, &target, &Options::default(), &KernelSchedule::default())
                .unwrap();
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
        let target = Target::new(10, 0).unwrap().with_threads_per_block(96).unwrap();
        let module = Compiler
            .module(&context, &kernel, &target, &Options::default(), &KernelSchedule::default())
            .unwrap();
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
        let definition = nvfp4::definition(&ArrayType::new_static(DataType::F32, [1, 16])).unwrap();
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap().with_threads_per_block(16).unwrap();
        let result = Compiler.module(&context, &kernel, &target, &Options::default(), &KernelSchedule::default());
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
