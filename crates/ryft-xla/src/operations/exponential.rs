use ryft_core::{
    ArrayType, ComparisonDirection, ConvertElementTypeOperation, DataType, ExpM1Operation, ExpOperation, Ln1pOperation,
    LogAddExpOperation, LogOperation, LogisticOperation,
};
use ryft_mlir::dialects::stable_hlo;
use ryft_mlir::dialects::stable_hlo::Accuracy;
use ryft_mlir::{
    Block, BlockRef, Context as MlirContext, LocationRef, Operation as MlirOperation, Value as MlirValue, ValueRef,
};

use crate::operations::arithmetic::{
    arithmetic_carrier_data_type, lower_float_splat_like, lower_unary_arithmetic, validate_unary_arithmetic_input,
};
use crate::operations::comparisons::ComparisonDirectionLoweringExtension;
use crate::operations::complex::lower_select_wrapped_phase_if_out_of_range;
use crate::operations::manipulation::conversions::lower_convert_element_type;
use crate::operations::{AccuracyLoweringExtension, lower_subnormal_fraction, normalize_binary_elementwise_inputs};
use crate::{ArrayTypeLoweringExtension, Error, LowerableOperation, LoweringContext, ProgramLoweringOperation};

impl LowerableOperation for ExpOperation<ArrayType> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let input = validate_unary_arithmetic_input(input_values, input_types, output_types)?;
        let output_type = &output_types[0];
        if output_type.data_type().is_complex() {
            return Ok(vec![lower_complex_exp(
                input,
                output_type,
                self.accuracy().lower(),
                &mut context.block(),
                context.location(),
            )?]);
        }

        if matches!(output_type.data_type(), DataType::F32 | DataType::F64) {
            return Ok(vec![lower_real_exponential(
                input,
                output_type,
                self.accuracy().lower(),
                &mut context.block(),
                context.location(),
            )?]);
        }

        lower_unary_arithmetic(context, input, output_type, exponential_carrier_data_type, |input, location| {
            stable_hlo::exponential(input, self.accuracy().lower(), location)
        })
    }
}

impl LowerableOperation for ExpM1Operation<ArrayType> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let input = validate_unary_arithmetic_input(input_values, input_types, output_types)?;
        let output_type = &output_types[0];
        if output_type.data_type().is_complex() {
            // Computes the complex exponential minus one with a real component that resists cancellation near zero.
            let accuracy = self.accuracy().lower();
            let block = &mut context.block();
            let location = context.location();
            let exponential = lower_complex_exp(input, output_type, accuracy, block, location)?;
            let exponential_real =
                block.append_operation(stable_hlo::real(exponential, location)?)?.result(0)?.as_ref();
            let imaginary = block.append_operation(stable_hlo::imag(exponential, location)?)?.result(0)?.as_ref();
            let real = block.append_operation(stable_hlo::real(input, location)?)?.result(0)?.as_ref();
            let phase = block.append_operation(stable_hlo::imag(input, location)?)?.result(0)?.as_ref();
            let part_type = complex_component_type(output_type);

            let mut splat = |value| lower_float_splat_like(value, real, &part_type, block, location);

            let zero = splat(0.0)?;
            let half = splat(0.5)?;
            let one = splat(1.0)?;
            let two = splat(2.0)?;
            let tiny = splat(2f64.powi(if part_type.data_type() == DataType::F32 { -76 } else { -538 }))?;

            // `exp(a) cos(b) - 1 = expm1(a) cos(b) - 2 sin²(b/2)`. This retains the small real correction even when
            // `cos(b)` rounds to one. Away from zero the exponential already has the correct component scaling.
            let expm1 = block
                .append_operation(stable_hlo::exponential_minus_one(real, accuracy, location)?)?
                .result(0)?
                .as_ref();
            let cosine = block.append_operation(stable_hlo::cosine(phase, accuracy, location)?)?.result(0)?.as_ref();
            let half_phase = block.append_operation(stable_hlo::multiply(phase, half, location)?)?.result(0)?.as_ref();
            let sine = block.append_operation(stable_hlo::sine(half_phase, accuracy, location)?)?.result(0)?.as_ref();
            let sine_squared = block.append_operation(stable_hlo::multiply(sine, sine, location)?)?.result(0)?.as_ref();
            let correction =
                block.append_operation(stable_hlo::multiply(two, sine_squared, location)?)?.result(0)?.as_ref();
            let product = block.append_operation(stable_hlo::multiply(expm1, cosine, location)?)?.result(0)?.as_ref();
            let small =
                block.append_operation(stable_hlo::subtract(product, correction, location)?)?.result(0)?.as_ref();
            let ordinary =
                block.append_operation(stable_hlo::subtract(exponential_real, one, location)?)?.result(0)?.as_ref();
            let magnitude = block.append_operation(stable_hlo::abs(real, location)?)?.result(0)?.as_ref();
            let near_zero = ComparisonDirection::LessThanOrEqual.lower_comparison(magnitude, half, block, location)?;
            let result = block
                .append_operation(stable_hlo::select(near_zero, small, ordinary, location)?)?
                .result(0)?
                .as_ref();

            // On the real axis the scalar primitive also avoids rounding `exp(real)` before subtracting one.
            let real_axis = ComparisonDirection::Equal.lower_comparison(phase, zero, block, location)?;
            let result =
                block.append_operation(stable_hlo::select(real_axis, expm1, result, location)?)?.result(0)?.as_ref();
            let result = block.append_operation(stable_hlo::complex(result, imaginary, location)?)?.result(0)?.as_ref();

            // Here `|exp(z) - 1 - z| ≤ |z|² exp(|z|) / 2` is less than half the smallest subnormal. Returning `z` keeps
            // the bits of both components, even if arithmetic on them would flush to zero.
            let abs_phase = block.append_operation(stable_hlo::abs(phase, location)?)?.result(0)?.as_ref();
            let largest =
                block.append_operation(stable_hlo::maximum(magnitude, abs_phase, location)?)?.result(0)?.as_ref();
            let linear = ComparisonDirection::LessThanOrEqual.lower_comparison(largest, tiny, block, location)?;
            return Ok(vec![
                block.append_operation(stable_hlo::select(linear, input, result, location)?)?.result(0)?.as_ref(),
            ]);
        }

        // `BF16` `exp_m1` retains tiny inputs in `F32`, and its negative tail rounds to -1.
        let carrier = if output_type.data_type() == DataType::BF16 {
            arithmetic_carrier_data_type
        } else {
            exponential_carrier_data_type
        };

        lower_unary_arithmetic(context, input, output_type, carrier, |input, location| {
            stable_hlo::exponential_minus_one(input, self.accuracy().lower(), location)
        })
    }
}

impl LowerableOperation for LogOperation<ArrayType> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let input = validate_unary_arithmetic_input(input_values, input_types, output_types)?;
        let output_type = &output_types[0];
        if output_type.data_type().is_complex() {
            // Lowers the principal complex logarithm. When the larger coordinate magnitude is at least one half, the
            // `log1p` of its displacement from one retains near-unit perturbations and avoids overflow of a large norm.
            let accuracy = self.accuracy().lower();
            let block = &mut context.block();
            let location = context.location();
            let (logarithm, [abs_real, abs_imaginary, largest]) =
                lower_scaled_complex_log(input, output_type, accuracy, block, location)?;
            let magnitude = block.append_operation(stable_hlo::real(logarithm, location)?)?.result(0)?.as_ref();
            let angle = block.append_operation(stable_hlo::imag(logarithm, location)?)?.result(0)?.as_ref();
            let part_type = complex_component_type(output_type);
            let mut splat = |value| lower_float_splat_like(value, largest, &part_type, block, location);
            let one = splat(1.0)?;
            let half = splat(0.5)?;
            let infinity = splat(f64::INFINITY)?;
            let smallest =
                block.append_operation(stable_hlo::minimum(abs_real, abs_imaginary, location)?)?.result(0)?.as_ref();
            let delta = block.append_operation(stable_hlo::subtract(largest, one, location)?)?.result(0)?.as_ref();
            let relative = block.append_operation(stable_hlo::complex(delta, smallest, location)?)?.result(0)?.as_ref();
            let relative =
                block.append_operation(stable_hlo::log_plus_one(relative, accuracy, location)?)?.result(0)?.as_ref();
            let relative_magnitude = block.append_operation(stable_hlo::real(relative, location)?)?.result(0)?.as_ref();
            let use_relative =
                ComparisonDirection::GreaterThanOrEqual.lower_comparison(largest, half, block, location)?;
            let magnitude = block
                .append_operation(stable_hlo::select(use_relative, relative_magnitude, magnitude, location)?)?
                .result(0)?
                .as_ref();

            // The modulus is infinite even when the other component is NaN. The phase keeps its native NaN
            // in that case.
            let undefined_phase = ComparisonDirection::NotEqual.lower_comparison(angle, angle, block, location)?;
            let magnitude = block
                .append_operation(stable_hlo::select(undefined_phase, angle, magnitude, location)?)?
                .result(0)?
                .as_ref();
            let real_infinite = ComparisonDirection::Equal.lower_comparison(abs_real, infinity, block, location)?;
            let imaginary_infinite =
                ComparisonDirection::Equal.lower_comparison(abs_imaginary, infinity, block, location)?;
            let infinite = block
                .append_operation(stable_hlo::or(real_infinite, imaginary_infinite, location)?)?
                .result(0)?
                .as_ref();
            let magnitude = block
                .append_operation(stable_hlo::select(infinite, infinity, magnitude, location)?)?
                .result(0)?
                .as_ref();
            return Ok(vec![
                block.append_operation(stable_hlo::complex(magnitude, angle, location)?)?.result(0)?.as_ref(),
            ]);
        }

        if matches!(output_type.data_type(), DataType::F32 | DataType::F64) {
            return Ok(vec![lower_real_logarithm(
                input,
                output_type,
                false,
                self.accuracy().lower(),
                &mut context.block(),
                context.location(),
            )?]);
        }

        lower_unary_arithmetic(context, input, output_type, exponential_carrier_data_type, |input, location| {
            stable_hlo::log(input, self.accuracy().lower(), location)
        })
    }
}

impl LowerableOperation for Ln1pOperation<ArrayType> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let input = validate_unary_arithmetic_input(input_values, input_types, output_types)?;
        let output_type = &output_types[0];
        if output_type.data_type().is_complex() {
            // Lowers the principal complex logarithm of one plus the input. The native `log1p` retains small
            // perturbations of the unit circle. Near its branch point, take the logarithm of the shifted coordinates
            // to avoid squaring a tiny distance to `-1` before taking its logarithm.
            let accuracy = self.accuracy().lower();
            let block = &mut context.block();
            let location = context.location();
            let part_type = complex_component_type(output_type);
            let real = block.append_operation(stable_hlo::real(input, location)?)?.result(0)?.as_ref();
            let imaginary = block.append_operation(stable_hlo::imag(input, location)?)?.result(0)?.as_ref();
            let mut splat = |value| lower_float_splat_like(value, real, &part_type, block, location);
            let one = splat(1.0)?;
            let half = splat(0.5)?;
            let minimum = splat(if part_type.data_type() == DataType::F32 {
                f64::from(f32::MIN_POSITIVE)
            } else {
                f64::MIN_POSITIVE
            })?;
            let nan = splat(f64::NAN)?;
            let negative_zero = splat(-0.0)?;
            let shifted_real = block.append_operation(stable_hlo::add(real, one, location)?)?.result(0)?.as_ref();
            let shifted =
                block.append_operation(stable_hlo::complex(shifted_real, imaginary, location)?)?.result(0)?.as_ref();
            let (branch_log, [_, abs_imaginary, distance]) =
                lower_scaled_complex_log(shifted, output_type, accuracy, block, location)?;
            let native =
                block.append_operation(stable_hlo::log_plus_one(input, accuracy, location)?)?.result(0)?.as_ref();
            let abs_real = block.append_operation(stable_hlo::abs(real, location)?)?.result(0)?.as_ref();
            let branch = ComparisonDirection::LessThan.lower_comparison(distance, half, block, location)?;
            let result = block
                .append_operation(stable_hlo::select(branch, branch_log, native, location)?)?
                .result(0)?
                .as_ref();

            // For subnormal coordinates the quadratic terms round to zero. The log norm at a purely imaginary
            // displacement rounds to positive zero. Match the exact bits of negative zero to preserve subnormal
            // real parts.
            let largest =
                block.append_operation(stable_hlo::maximum(abs_real, abs_imaginary, location)?)?.result(0)?.as_ref();
            let tiny = ComparisonDirection::LessThan.lower_comparison(largest, minimum, block, location)?;
            let bits_data_type = if part_type.data_type() == DataType::F32 { DataType::U32 } else { DataType::U64 };
            let bits_tensor = part_type.with_data_type(bits_data_type).lower(block.context(), location)?;
            let mut bits = |value| -> Result<_, Error> {
                Ok(block
                    .append_operation(stable_hlo::bitcast_convert(value, bits_tensor, location)?)?
                    .result(0)?
                    .as_ref())
            };
            let real_bits = bits(real)?;
            let negative_zero_bits = bits(negative_zero)?;
            let negative_zero_real =
                ComparisonDirection::Equal.lower_comparison(real_bits, negative_zero_bits, block, location)?;
            let tiny_real = block
                .append_operation(stable_hlo::select(negative_zero_real, abs_real, real, location)?)?
                .result(0)?
                .as_ref();
            let tiny_value =
                block.append_operation(stable_hlo::complex(tiny_real, imaginary, location)?)?.result(0)?.as_ref();
            let result =
                block.append_operation(stable_hlo::select(tiny, tiny_value, result, location)?)?.result(0)?.as_ref();
            let real_nan = ComparisonDirection::NotEqual.lower_comparison(real, real, block, location)?;
            let imaginary_nan =
                ComparisonDirection::NotEqual.lower_comparison(imaginary, imaginary, block, location)?;
            let has_nan =
                block.append_operation(stable_hlo::or(real_nan, imaginary_nan, location)?)?.result(0)?.as_ref();
            let nan = block.append_operation(stable_hlo::complex(nan, nan, location)?)?.result(0)?.as_ref();
            return Ok(vec![
                block.append_operation(stable_hlo::select(has_nan, nan, result, location)?)?.result(0)?.as_ref(),
            ]);
        }

        if matches!(output_type.data_type(), DataType::F32 | DataType::F64) {
            return Ok(vec![lower_real_logarithm(
                input,
                output_type,
                true,
                self.accuracy().lower(),
                &mut context.block(),
                context.location(),
            )?]);
        }

        lower_unary_arithmetic(context, input, output_type, exponential_carrier_data_type, |input, location| {
            stable_hlo::log_plus_one(input, self.accuracy().lower(), location)
        })
    }
}

impl LowerableOperation for LogAddExpOperation<ArrayType> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let [left, right] = normalize_binary_elementwise_inputs(
            input_values,
            input_types,
            output_types,
            &mut context.block(),
            context.mlir_context(),
            context.location(),
        )?;

        let value = lower_log_add_exp(
            left,
            right,
            &output_types[0],
            &mut context.block(),
            context.mlir_context(),
            context.location(),
        )?;

        Ok(vec![value])
    }
}

impl LowerableOperation for LogisticOperation<ArrayType> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let input = validate_unary_arithmetic_input(input_values, input_types, output_types)?;
        let output_type = &output_types[0];
        let data_type = output_type.data_type();
        let location = context.location();
        let mlir_context = context.mlir_context();
        let block = &mut context.block();
        let accuracy = self.accuracy().lower();
        if data_type.is_complex() {
            // Use `(1 - t)² + 4t cos²(y/2)`, with `t = exp(-|x|)`, as the squared denominator. This preserves the
            // distance to a pole even when `cos(y)` rounds to minus one.
            let part_type = complex_component_type(output_type);
            let x = block.append_operation(stable_hlo::real(input, location)?)?.result(0)?.as_ref();
            let y = block.append_operation(stable_hlo::imag(input, location)?)?.result(0)?.as_ref();
            let zero = lower_float_splat_like(0.0, x, &part_type, block, location)?;
            let half = lower_float_splat_like(0.5, x, &part_type, block, location)?;
            let non_negative = ComparisonDirection::GreaterThanOrEqual.lower_comparison(x, zero, block, location)?;
            let absolute = block.append_operation(stable_hlo::abs(x, location)?)?.result(0)?.as_ref();
            let negative = block.append_operation(stable_hlo::negate(absolute, location)?)?.result(0)?.as_ref();
            let t = lower_real_exponential(negative, &part_type, accuracy, block, location)?;
            let exp_m1 = block
                .append_operation(stable_hlo::exponential_minus_one(negative, accuracy, location)?)?
                .result(0)?
                .as_ref();
            let one_minus_t = block.append_operation(stable_hlo::negate(exp_m1, location)?)?.result(0)?.as_ref();
            let half_y = block.append_operation(stable_hlo::multiply(y, half, location)?)?.result(0)?.as_ref();
            let cos_half = block.append_operation(stable_hlo::cosine(half_y, accuracy, location)?)?.result(0)?.as_ref();
            let twice_cos_half =
                block.append_operation(stable_hlo::add(cos_half, cos_half, location)?)?.result(0)?.as_ref();
            let phase = block
                .append_operation(stable_hlo::multiply(twice_cos_half, cos_half, location)?)?
                .result(0)?
                .as_ref();
            let weighted_phase = block.append_operation(stable_hlo::multiply(t, phase, location)?)?.result(0)?.as_ref();
            let twice_phase = block
                .append_operation(stable_hlo::add(weighted_phase, weighted_phase, location)?)?
                .result(0)?
                .as_ref();
            let square = block
                .append_operation(stable_hlo::multiply(one_minus_t, one_minus_t, location)?)?
                .result(0)?
                .as_ref();
            let denominator =
                block.append_operation(stable_hlo::add(square, twice_phase, location)?)?.result(0)?.as_ref();

            // For `x >= 0` the real numerator is `1 + t cos(y) = (1 - t) + 2t cos²(y/2)`. For `x < 0` it is
            // `t(t + cos(y))`. Near a pole, evaluate `t + cos(y)` as `2 cos²(y/2) - (1 - t)` to retain both
            // small terms.
            let positive =
                block.append_operation(stable_hlo::add(one_minus_t, weighted_phase, location)?)?.result(0)?.as_ref();
            let cosine = block.append_operation(stable_hlo::cosine(y, accuracy, location)?)?.result(0)?.as_ref();
            let minus_half = block.append_operation(stable_hlo::negate(half, location)?)?.result(0)?.as_ref();
            let near_pole = ComparisonDirection::LessThan.lower_comparison(cosine, minus_half, block, location)?;
            let direct = block.append_operation(stable_hlo::add(t, cosine, location)?)?.result(0)?.as_ref();
            let corrected =
                block.append_operation(stable_hlo::subtract(phase, one_minus_t, location)?)?.result(0)?.as_ref();
            let factor = block
                .append_operation(stable_hlo::select(near_pole, corrected, direct, location)?)?
                .result(0)?
                .as_ref();
            let negative = block.append_operation(stable_hlo::multiply(t, factor, location)?)?.result(0)?.as_ref();
            let real = block
                .append_operation(stable_hlo::select(non_negative, positive, negative, location)?)?
                .result(0)?
                .as_ref();
            let sine = block.append_operation(stable_hlo::sine(y, accuracy, location)?)?.result(0)?.as_ref();
            let imaginary = block.append_operation(stable_hlo::multiply(t, sine, location)?)?.result(0)?.as_ref();
            let real = block.append_operation(stable_hlo::divide(real, denominator, location)?)?.result(0)?.as_ref();
            let imaginary =
                block.append_operation(stable_hlo::divide(imaginary, denominator, location)?)?.result(0)?.as_ref();
            let result = block.append_operation(stable_hlo::complex(real, imaginary, location)?)?.result(0)?.as_ref();

            // On the real axis, once `1 + t` rounds to one the quotient is exactly its numerator. Return the amplitude
            // directly so the complex arithmetic cannot flush its subnormal bits. Total-order equality on `|y|`
            // distinguishes an exact zero from a subnormal phase, and copying `y` retains the sign of either zero.
            let one = lower_float_splat_like(1.0, x, &part_type, block, location)?;
            let one_plus_t = block.append_operation(stable_hlo::add(one, t, location)?)?.result(0)?.as_ref();
            let unit = ComparisonDirection::Equal.lower_comparison(one_plus_t, one, block, location)?;
            let abs_y = block.append_operation(stable_hlo::abs(y, location)?)?.result(0)?.as_ref();
            let on_axis = block
                .append_operation(stable_hlo::compare(
                    abs_y,
                    zero,
                    stable_hlo::ComparisonDirection::Equal,
                    stable_hlo::ComparisonType::TotalOrder,
                    location,
                )?)?
                .result(0)?
                .as_ref();
            let tail = block.append_operation(stable_hlo::and(unit, on_axis, location)?)?.result(0)?.as_ref();
            let real = block.append_operation(stable_hlo::select(non_negative, one, t, location)?)?.result(0)?.as_ref();
            let axis_result = block.append_operation(stable_hlo::complex(real, y, location)?)?.result(0)?.as_ref();
            return Ok(vec![
                block
                    .append_operation(stable_hlo::select(tail, axis_result, result, location)?)?
                    .result(0)?
                    .as_ref(),
            ]);
        }

        // Widen narrow inputs for the entire sigmoid. `BF16` needs the `F64` exponent range here so an `F32`
        // exponential cannot flush its representable negative tail before conversion back to `BF16`.
        let carrier = match data_type {
            DataType::F64 | DataType::BF16 => DataType::F64,
            _ => DataType::F32,
        };
        let working_type = output_type.clone().with_data_type(carrier);
        let input = if data_type == carrier {
            input
        } else {
            let converted = block.append_operation(stable_hlo::convert(
                input,
                working_type.lower(mlir_context, location)?,
                location,
            )?)?;
            converted.result(0)?.as_ref()
        };

        let one = lower_float_splat_like(1.0, input, &working_type, block, location)?;
        let zero = lower_float_splat_like(0.0, input, &working_type, block, location)?;
        let non_negative = ComparisonDirection::GreaterThanOrEqual.lower_comparison(input, zero, block, location)?;

        // Both tails use `t = exp(-|x|)`, so neither the positive nor the negative branch overflows.
        let absolute = block.append_operation(stable_hlo::abs(input, location)?)?.result(0)?.as_ref();
        let negative = block.append_operation(stable_hlo::negate(absolute, location)?)?.result(0)?.as_ref();
        let t = if matches!(data_type, DataType::F32 | DataType::F64) {
            lower_real_exponential(negative, &working_type, accuracy, block, location)?
        } else {
            block.append_operation(stable_hlo::exponential(negative, accuracy, location)?)?.result(0)?.as_ref()
        };

        let denominator = block.append_operation(stable_hlo::add(one, t, location)?)?.result(0)?.as_ref();
        let numerator =
            block.append_operation(stable_hlo::select(non_negative, one, t, location)?)?.result(0)?.as_ref();
        let output = block.append_operation(stable_hlo::divide(numerator, denominator, location)?)?.result(0)?.as_ref();

        if data_type == carrier {
            // When `1 + t` rounds to one, the numerator is already the result. A divide can flush its subnormal bits.
            let unit = ComparisonDirection::Equal.lower_comparison(denominator, one, block, location)?;
            return Ok(vec![
                block.append_operation(stable_hlo::select(unit, numerator, output, location)?)?.result(0)?.as_ref(),
            ]);
        }

        ConvertElementTypeOperation::new(data_type, false).lower(context, &[output], &[working_type], output_types)
    }
}

/// Selects the precision for a unary real exponential or logarithm. The `F64` carrier retains representable `BF16`
/// exponential tails. `F32` avoids premature rounding in signed `FP8` formats and allows `FP4` domain errors to
/// follow the same conversion rule as other finite-only formats.
fn exponential_carrier_data_type(data_type: DataType) -> DataType {
    let carrier = arithmetic_carrier_data_type(data_type);
    if data_type == DataType::BF16 {
        DataType::F64
    } else if carrier.is_floating_point() && carrier.bit_width() <= 8 {
        DataType::F32
    } else {
        carrier
    }
}

/// Returns the component tensor type of a `C64` or `C128` tensor, preserving its shape and placement.
fn complex_component_type(complex_type: &ArrayType) -> ArrayType {
    let component = if complex_type.data_type() == DataType::C64 { DataType::F32 } else { DataType::F64 };
    complex_type.clone().with_data_type(component)
}

/// Computes the real `F32` or `F64` exponential, retaining the subnormal result even when backend arithmetic
/// flushes it.
fn lower_real_exponential<'b, 'c: 'b, 't: 'c>(
    input: ValueRef<'b, 'c, 't>,
    input_type: &ArrayType,
    accuracy: Accuracy,
    block: &mut BlockRef<'b, 'c, 't>,
    location: LocationRef<'c, 't>,
) -> Result<ValueRef<'b, 'c, 't>, Error> {
    // The cutoff is `log(MIN_NORMAL)` rounded to the working precision. The scale is `exp(cutoff) / MIN_SUBNORMAL`,
    // rounded once at high precision. Multiplying by it retains the cutoff's rounding residual. Throughout the
    // non-zero tail, `x - cutoff` is exact by Sterbenz's lemma and `exp(x - cutoff)` is normal.
    let (cutoff, scale, bits_data_type) = if input_type.data_type() == DataType::F32 {
        (-87.336_547_851_562_5, 8_388_582.0, DataType::U32)
    } else {
        (-708.396_418_532_264_1, 4_503_599_627_370_620.0, DataType::U64)
    };

    let mut splat = |value| lower_float_splat_like(value, input, input_type, block, location);
    let cutoff = splat(cutoff)?;
    let scale = splat(scale)?;
    let zero = splat(0.0)?;
    let tail = ComparisonDirection::LessThanOrEqual.lower_comparison(input, cutoff, block, location)?;
    let reduced = block.append_operation(stable_hlo::subtract(input, cutoff, location)?)?.result(0)?.as_ref();
    let argument = block.append_operation(stable_hlo::select(tail, reduced, input, location)?)?.result(0)?.as_ref();
    let exponential =
        block.append_operation(stable_hlo::exponential(argument, accuracy, location)?)?.result(0)?.as_ref();

    // In the tail, `exp(reduced)` is measured in units of `exp(cutoff)`. Round it to an integral number of smallest
    // subnormals, whose unsigned integer representation is exactly the floating-point result's bit pattern.
    // Exclude ordinary results, infinities and NaNs from the integer conversion.
    let fraction = block.append_operation(stable_hlo::select(tail, exponential, zero, location)?)?.result(0)?.as_ref();
    let units = block.append_operation(stable_hlo::multiply(fraction, scale, location)?)?.result(0)?.as_ref();
    let rounded = block
        .append_operation(stable_hlo::round_with_nearest_even_tie_break(units, location)?)?
        .result(0)?
        .as_ref();
    let bits_tensor = input_type.clone().with_data_type(bits_data_type).lower(block.context(), location)?;
    let bits = block.append_operation(stable_hlo::convert(rounded, bits_tensor, location)?)?.result(0)?.as_ref();
    let float_tensor = input_type.lower(block.context(), location)?;
    let result = block
        .append_operation(stable_hlo::bitcast_convert(bits, float_tensor, location)?)?
        .result(0)?
        .as_ref();
    Ok(block
        .append_operation(stable_hlo::select(tail, result, exponential, location)?)?
        .result(0)?
        .as_ref())
}

/// Computes a complex exponential, preserving signed zeros on the real axis and finite amplified subnormal phases.
fn lower_complex_exp<'b, 'c: 'b, 't: 'c>(
    input: ValueRef<'b, 'c, 't>,
    output_type: &ArrayType,
    accuracy: Accuracy,
    block: &mut BlockRef<'b, 'c, 't>,
    location: LocationRef<'c, 't>,
) -> Result<ValueRef<'b, 'c, 't>, Error> {
    let part_type = complex_component_type(output_type);
    let (bits_data_type, minimum_normal) = if part_type.data_type() == DataType::F32 {
        (DataType::U32, f64::from(f32::MIN_POSITIVE))
    } else {
        (DataType::U64, f64::MIN_POSITIVE)
    };

    let part_tensor = part_type.lower(block.context(), location)?;
    let bits_tensor = output_type.clone().with_data_type(bits_data_type).lower(block.context(), location)?;
    let real = block.append_operation(stable_hlo::real(input, location)?)?.result(0)?.as_ref();
    let phase = block.append_operation(stable_hlo::imag(input, location)?)?.result(0)?.as_ref();
    let mut splat = |value| lower_float_splat_like(value, real, &part_type, block, location);
    let zero = splat(0.0)?;
    let one = splat(1.0)?;
    let quarter = splat(0.25)?;
    let infinity = splat(f64::INFINITY)?;
    let minimum_normal = splat(minimum_normal)?;
    let units_per_normal = splat(2f64.powi(if part_type.data_type() == DataType::F32 { 23 } else { 52 }))?;

    // Native complex exp scales its components even if `exp(real)` overflows. A subnormal phase can still flush before
    // multiplication. For these phases `sin(phase)` rounds to phase, so recover its signed fraction and compute
    // `(fraction * MIN_NORMAL) * exp(real)` in quarters. The quarter exponential is finite throughout the range
    // where any non-zero phase can produce a finite imaginary result.
    let exponential = block.append_operation(stable_hlo::exponential(input, accuracy, location)?)?.result(0)?.as_ref();
    let native_real = block.append_operation(stable_hlo::real(exponential, location)?)?.result(0)?.as_ref();
    let native_imaginary = block.append_operation(stable_hlo::imag(exponential, location)?)?.result(0)?.as_ref();
    let abs_phase = block.append_operation(stable_hlo::abs(phase, location)?)?.result(0)?.as_ref();

    let mut bits = |value| -> Result<ValueRef<'b, 'c, 't>, Error> {
        Ok(block
            .append_operation(stable_hlo::bitcast_convert(value, bits_tensor, location)?)?
            .result(0)?
            .as_ref())
    };

    let phase_bits = bits(phase)?;
    let magnitude_bits = bits(abs_phase)?;
    let minimum_bits = bits(minimum_normal)?;
    let zero_bits = bits(zero)?;
    let one_bits = bits(one)?;

    let is_zero = ComparisonDirection::Equal.lower_comparison(magnitude_bits, zero_bits, block, location)?;
    let subnormal = ComparisonDirection::LessThan.lower_comparison(magnitude_bits, minimum_bits, block, location)?;
    let real_exp = lower_real_exponential(real, &part_type, accuracy, block, location)?;
    let real_output = block
        .append_operation(stable_hlo::select(is_zero, real_exp, native_real, location)?)?
        .result(0)?
        .as_ref();
    let fraction = lower_subnormal_fraction(phase_bits, one_bits, one, part_tensor, block, location)?;
    let quarter_real = block.append_operation(stable_hlo::multiply(real, quarter, location)?)?.result(0)?.as_ref();
    let scale = block
        .append_operation(stable_hlo::exponential(quarter_real, accuracy, location)?)?
        .result(0)?
        .as_ref();

    // Amplify both factors before combining them. Multiplying the fraction by `MIN_NORMAL` too early can flush the
    // first product even when the final imaginary component is normal.
    let mut scale_twice = |value| -> Result<ValueRef<'b, 'c, 't>, Error> {
        let first = block.append_operation(stable_hlo::multiply(value, scale, location)?)?.result(0)?.as_ref();
        Ok(block.append_operation(stable_hlo::multiply(first, scale, location)?)?.result(0)?.as_ref())
    };
    let fraction = scale_twice(fraction)?;
    let minimum = scale_twice(minimum_normal)?;
    let scaled = block.append_operation(stable_hlo::multiply(fraction, minimum, location)?)?.result(0)?.as_ref();

    // When the imaginary result itself is subnormal, its ordinary product can flush. The magnitude bits of a subnormal
    // phase count its minimum subnormals exactly. Scale that count and restore its sign bit.
    let phase_units = block
        .append_operation(stable_hlo::convert(magnitude_bits, part_tensor, location)?)?
        .result(0)?
        .as_ref();
    let units = block.append_operation(stable_hlo::multiply(phase_units, real_exp, location)?)?.result(0)?.as_ref();
    let tail = ComparisonDirection::LessThanOrEqual.lower_comparison(units, units_per_normal, block, location)?;
    let units = block.append_operation(stable_hlo::select(tail, units, zero, location)?)?.result(0)?.as_ref();
    let rounded = block
        .append_operation(stable_hlo::round_with_nearest_even_tie_break(units, location)?)?
        .result(0)?
        .as_ref();
    let magnitude = block.append_operation(stable_hlo::convert(rounded, bits_tensor, location)?)?.result(0)?.as_ref();
    let sign = block.append_operation(stable_hlo::xor(phase_bits, magnitude_bits, location)?)?.result(0)?.as_ref();
    let signed_bits = block.append_operation(stable_hlo::or(sign, magnitude, location)?)?.result(0)?.as_ref();
    let tiny = block
        .append_operation(stable_hlo::bitcast_convert(signed_bits, part_tensor, location)?)?
        .result(0)?
        .as_ref();
    let scaled = block.append_operation(stable_hlo::select(tail, tiny, scaled, location)?)?.result(0)?.as_ref();
    let imaginary = block
        .append_operation(stable_hlo::select(subnormal, scaled, native_imaginary, location)?)?
        .result(0)?
        .as_ref();
    let imaginary = block
        .append_operation(stable_hlo::select(is_zero, phase, imaginary, location)?)?
        .result(0)?
        .as_ref();

    // With a non-finite phase, a real part of `+infinity` gives `infinity + NaN i`, and `-infinity` gives zero.
    let finite_phase = block.append_operation(stable_hlo::is_finite(phase, location)?)?.result(0)?.as_ref();
    let non_finite_phase = block.append_operation(stable_hlo::not(finite_phase, location)?)?.result(0)?.as_ref();
    let abs_real = block.append_operation(stable_hlo::abs(real, location)?)?.result(0)?.as_ref();
    let infinite_real = ComparisonDirection::Equal.lower_comparison(abs_real, infinity, block, location)?;
    let exceptional = block
        .append_operation(stable_hlo::and(non_finite_phase, infinite_real, location)?)?
        .result(0)?
        .as_ref();
    let limit = block.append_operation(stable_hlo::maximum(real, zero, location)?)?.result(0)?.as_ref();
    let real_output = block
        .append_operation(stable_hlo::select(exceptional, limit, real_output, location)?)?
        .result(0)?
        .as_ref();
    let negative = ComparisonDirection::LessThan.lower_comparison(real, zero, block, location)?;
    let vanishes = block.append_operation(stable_hlo::and(exceptional, negative, location)?)?.result(0)?.as_ref();
    let imaginary = block
        .append_operation(stable_hlo::select(vanishes, zero, imaginary, location)?)?
        .result(0)?
        .as_ref();
    Ok(block.append_operation(stable_hlo::complex(real_output, imaginary, location)?)?.result(0)?.as_ref())
}

/// Evaluates `log` or `log1p` on an `F32` or `F64` tensor, including when XLA flushes subnormal arithmetic inputs.
fn lower_real_logarithm<'b, 'c: 'b, 't: 'c>(
    input: ValueRef<'b, 'c, 't>,
    input_type: &ArrayType,
    plus_one: bool,
    accuracy: Accuracy,
    block: &mut BlockRef<'b, 'c, 't>,
    location: LocationRef<'c, 't>,
) -> Result<ValueRef<'b, 'c, 't>, Error> {
    let (bits_data_type, minimum_normal) = if input_type.data_type() == DataType::F32 {
        (DataType::U32, f64::from(f32::MIN_POSITIVE))
    } else {
        (DataType::U64, f64::MIN_POSITIVE)
    };

    let mlir_context = block.context();
    let threshold = lower_float_splat_like(minimum_normal, input, input_type, block, location)?;
    let magnitude = block.append_operation(stable_hlo::abs(input, location)?)?.result(0)?.as_ref();
    let small = ComparisonDirection::LessThan.lower_comparison(magnitude, threshold, block, location)?;
    if plus_one {
        // `log1p(x)` rounds to `x` throughout the subnormal range, including both signs of zero.
        let ordinary =
            block.append_operation(stable_hlo::log_plus_one(input, accuracy, location)?)?.result(0)?.as_ref();
        return Ok(block.append_operation(stable_hlo::select(small, input, ordinary, location)?)?.result(0)?.as_ref());
    }

    // For `|x|` below `MIN_NORMAL`, recover `x / MIN_NORMAL` from its bits before any arithmetic can flush `x`.
    // Its logarithm has the same domain as `log(x)`, including for negative subnormals and either zero.
    let one = lower_float_splat_like(1.0, input, input_type, block, location)?;
    let bits_tensor = input_type.clone().with_data_type(bits_data_type).lower(mlir_context, location)?;
    let bits = block
        .append_operation(stable_hlo::bitcast_convert(input, bits_tensor, location)?)?
        .result(0)?
        .as_ref();
    let one_bits = block
        .append_operation(stable_hlo::bitcast_convert(one, bits_tensor, location)?)?
        .result(0)?
        .as_ref();
    let fraction =
        lower_subnormal_fraction(bits, one_bits, one, input_type.lower(mlir_context, location)?, block, location)?;
    let argument = block.append_operation(stable_hlo::select(small, fraction, input, location)?)?.result(0)?.as_ref();
    let logarithm = block.append_operation(stable_hlo::log(argument, accuracy, location)?)?.result(0)?.as_ref();
    let correction = lower_float_splat_like(minimum_normal.ln(), input, input_type, block, location)?;
    let corrected = block.append_operation(stable_hlo::add(logarithm, correction, location)?)?.result(0)?.as_ref();
    Ok(block
        .append_operation(stable_hlo::select(small, corrected, logarithm, location)?)?
        .result(0)?
        .as_ref())
}

/// Normalizes subnormal coordinates before the principal logarithm so the phase and magnitude survive backends that
/// flush subnormal arithmetic to zero. Also returns the absolute real and imaginary parts and their maximum, which
/// determine the numerical range used by both callers.
fn lower_scaled_complex_log<'b, 'c: 'b, 't: 'c>(
    input: ValueRef<'b, 'c, 't>,
    output_type: &ArrayType,
    accuracy: Accuracy,
    block: &mut BlockRef<'b, 'c, 't>,
    location: LocationRef<'c, 't>,
) -> Result<(ValueRef<'b, 'c, 't>, [ValueRef<'b, 'c, 't>; 3]), Error> {
    let part_type = complex_component_type(output_type);
    let (bits_data_type, fraction_bits, minimum_normal) = if part_type.data_type() == DataType::F32 {
        (DataType::U32, 23, f64::from(f32::MIN_POSITIVE))
    } else {
        (DataType::U64, 52, f64::MIN_POSITIVE)
    };

    let part_tensor = part_type.lower(block.context(), location)?;
    let bits_tensor = output_type.clone().with_data_type(bits_data_type).lower(block.context(), location)?;
    let real = block.append_operation(stable_hlo::real(input, location)?)?.result(0)?.as_ref();
    let imaginary = block.append_operation(stable_hlo::imag(input, location)?)?.result(0)?.as_ref();

    let mut splat = |value| lower_float_splat_like(value, real, &part_type, block, location);

    let boost = 2.0f64.powi(fraction_bits);
    let one = splat(1.0)?;
    let minimum = splat(minimum_normal)?;
    let scaled_minimum = splat(minimum_normal * boost)?;
    let factor = splat(boost)?;
    let offset = splat(boost.ln())?;
    let threshold = splat(1.0 / boost)?;

    let one_bits = block
        .append_operation(stable_hlo::bitcast_convert(one, bits_tensor, location)?)?
        .result(0)?
        .as_ref();
    let mut component = |value| -> Result<_, Error> {
        let magnitude = block.append_operation(stable_hlo::abs(value, location)?)?.result(0)?.as_ref();
        let small = ComparisonDirection::LessThan.lower_comparison(magnitude, minimum, block, location)?;
        let bits = block
            .append_operation(stable_hlo::bitcast_convert(value, bits_tensor, location)?)?
            .result(0)?
            .as_ref();
        let fraction = lower_subnormal_fraction(bits, one_bits, one, part_tensor, block, location)?;
        let raised_fraction = block
            .append_operation(stable_hlo::multiply(fraction, scaled_minimum, location)?)?
            .result(0)?
            .as_ref();
        let raised_normal = block.append_operation(stable_hlo::multiply(value, factor, location)?)?.result(0)?.as_ref();
        let raised = block
            .append_operation(stable_hlo::select(small, raised_fraction, raised_normal, location)?)?
            .result(0)?
            .as_ref();
        Ok((magnitude, small, raised))
    };

    let (abs_real, small_real, raised_real) = component(real)?;
    let (abs_imaginary, small_imaginary, raised_imaginary) = component(imaginary)?;

    let largest = block.append_operation(stable_hlo::maximum(abs_real, abs_imaginary, location)?)?.result(0)?.as_ref();
    let small_component =
        block.append_operation(stable_hlo::or(small_real, small_imaginary, location)?)?.result(0)?.as_ref();
    let below_one = ComparisonDirection::LessThanOrEqual.lower_comparison(largest, one, block, location)?;
    let raise = block.append_operation(stable_hlo::and(small_component, below_one, location)?)?.result(0)?.as_ref();
    let raised = block
        .append_operation(stable_hlo::complex(raised_real, raised_imaginary, location)?)?
        .result(0)?
        .as_ref();
    let argument = block.append_operation(stable_hlo::select(raise, raised, input, location)?)?.result(0)?.as_ref();
    let logarithm = block.append_operation(stable_hlo::log(argument, accuracy, location)?)?.result(0)?.as_ref();
    let magnitude = block.append_operation(stable_hlo::real(logarithm, location)?)?.result(0)?.as_ref();
    let angle = block.append_operation(stable_hlo::imag(logarithm, location)?)?.result(0)?.as_ref();

    // For two tiny components, undo the exponent shift in the logarithm. If only the smaller coordinate is tiny and
    // the larger exceeds `1/boost`, its square contributes less than one ULP and `log(largest)` avoids cancellation.
    let restored = block.append_operation(stable_hlo::subtract(magnitude, offset, location)?)?.result(0)?.as_ref();
    let dominant = block.append_operation(stable_hlo::log(largest, accuracy, location)?)?.result(0)?.as_ref();
    let tiny = ComparisonDirection::LessThan.lower_comparison(largest, threshold, block, location)?;
    let restored = block.append_operation(stable_hlo::select(tiny, restored, dominant, location)?)?.result(0)?.as_ref();
    let magnitude = block
        .append_operation(stable_hlo::select(raise, restored, magnitude, location)?)?
        .result(0)?
        .as_ref();

    let logarithm = block.append_operation(stable_hlo::complex(magnitude, angle, location)?)?.result(0)?.as_ref();
    Ok((logarithm, [abs_real, abs_imaginary, largest]))
}

/// Computes the logarithm of the sum of exponentials for two operands of the same tensor type. The elementwise
/// operation normalizes its operands before calling this helper, and the cumulative log-sum-exp reducer calls it with
/// scalar block arguments. The real formula factors out the larger value and uses the plain sum when the difference is
/// NaN, preserving infinities of equal sign and propagating NaNs.
pub(super) fn lower_log_add_exp<'b, 'c: 'b, 't: 'c>(
    left: ValueRef<'b, 'c, 't>,
    right: ValueRef<'b, 'c, 't>,
    output_type: &ArrayType,
    block: &mut BlockRef<'b, 'c, 't>,
    mlir_context: &'c MlirContext<'t>,
    location: LocationRef<'c, 't>,
) -> Result<ValueRef<'b, 'c, 't>, Error> {
    let data_type = output_type.data_type();
    if data_type.is_complex() {
        // Subtract a common real shift to control overflow. Factoring the relative phase retains the magnitude and
        // angle of nearly canceling terms.
        let part_type = complex_component_type(output_type);
        let left_real = block.append_operation(stable_hlo::real(left, location)?)?.result(0)?.as_ref();
        let left_imaginary = block.append_operation(stable_hlo::imag(left, location)?)?.result(0)?.as_ref();
        let right_real = block.append_operation(stable_hlo::real(right, location)?)?.result(0)?.as_ref();
        let right_imaginary = block.append_operation(stable_hlo::imag(right, location)?)?.result(0)?.as_ref();

        // Complementary selections retain both operands even when a component is NaN.
        let greater = ComparisonDirection::GreaterThan.lower_comparison(left_real, right_real, block, location)?;
        let equal = ComparisonDirection::Equal.lower_comparison(left_real, right_real, block, location)?;
        let greater_phase =
            ComparisonDirection::GreaterThan.lower_comparison(left_imaginary, right_imaginary, block, location)?;
        let left_larger = block
            .append_operation(stable_hlo::select(equal, greater_phase, greater, location)?)?
            .result(0)?
            .as_ref();
        let larger_real = block
            .append_operation(stable_hlo::select(left_larger, left_real, right_real, location)?)?
            .result(0)?
            .as_ref();
        let smaller_real = block
            .append_operation(stable_hlo::select(left_larger, right_real, left_real, location)?)?
            .result(0)?
            .as_ref();
        let larger_imaginary = block
            .append_operation(stable_hlo::select(left_larger, left_imaginary, right_imaginary, location)?)?
            .result(0)?
            .as_ref();
        let smaller_imaginary = block
            .append_operation(stable_hlo::select(left_larger, right_imaginary, left_imaginary, location)?)?
            .result(0)?
            .as_ref();

        // Represent half the relative phase as an error-free sum. Halving first prevents overflow, while `FastTwoSum`
        // recovers the small phase lost when the two magnitudes differ. This also resolves nearly opposite phases
        // without subtracting separately rounded sine and cosine products.
        let mut constant = |value| lower_float_splat_like(value, larger_real, &part_type, block, location);
        let half = constant(0.5)?;
        let zero = constant(0.0)?;
        let one = constant(1.0)?;
        let a = block
            .append_operation(stable_hlo::multiply(smaller_imaginary, half, location)?)?
            .result(0)?
            .as_ref();
        let b = block.append_operation(stable_hlo::multiply(larger_imaginary, half, location)?)?.result(0)?.as_ref();
        let b = block.append_operation(stable_hlo::negate(b, location)?)?.result(0)?.as_ref();
        let abs_a = block.append_operation(stable_hlo::abs(a, location)?)?.result(0)?.as_ref();
        let abs_b = block.append_operation(stable_hlo::abs(b, location)?)?.result(0)?.as_ref();
        let a_larger = ComparisonDirection::GreaterThanOrEqual.lower_comparison(abs_a, abs_b, block, location)?;
        let big = block.append_operation(stable_hlo::select(a_larger, a, b, location)?)?.result(0)?.as_ref();
        let small = block.append_operation(stable_hlo::select(a_larger, b, a, location)?)?.result(0)?.as_ref();
        let high = block.append_operation(stable_hlo::add(big, small, location)?)?.result(0)?.as_ref();
        let rounded_small = block.append_operation(stable_hlo::subtract(high, big, location)?)?.result(0)?.as_ref();
        let low = block.append_operation(stable_hlo::subtract(small, rounded_small, location)?)?.result(0)?.as_ref();

        // Reduce each part of the compensated difference at its full angle, retaining small sines near π and small
        // cosines near π/2. If doubling overflows, reduce the half angle and square its rotation instead.
        let twice_high = block.append_operation(stable_hlo::add(high, high, location)?)?.result(0)?.as_ref();
        let twice_low = block.append_operation(stable_hlo::add(low, low, location)?)?.result(0)?.as_ref();
        let finite = block.append_operation(stable_hlo::is_finite(twice_high, location)?)?.result(0)?.as_ref();
        let high = block.append_operation(stable_hlo::select(finite, twice_high, high, location)?)?.result(0)?.as_ref();
        let low = block.append_operation(stable_hlo::select(finite, twice_low, low, location)?)?.result(0)?.as_ref();
        let mut cis = |angle| -> Result<_, Error> {
            let phase = block.append_operation(stable_hlo::complex(zero, angle, location)?)?.result(0)?.as_ref();
            Ok(block
                .append_operation(stable_hlo::exponential(phase, Accuracy::Default, location)?)?
                .result(0)?
                .as_ref())
        };
        let high_rotation = cis(high)?;
        let low_rotation = cis(low)?;
        let rotation = cis(larger_imaginary)?;
        let relative = block
            .append_operation(stable_hlo::multiply(high_rotation, low_rotation, location)?)?
            .result(0)?
            .as_ref();
        let doubled = block.append_operation(stable_hlo::multiply(relative, relative, location)?)?.result(0)?.as_ref();
        let phase = block
            .append_operation(stable_hlo::select(finite, relative, doubled, location)?)?
            .result(0)?
            .as_ref();
        let cosine = block.append_operation(stable_hlo::real(phase, location)?)?.result(0)?.as_ref();
        let sine = block.append_operation(stable_hlo::imag(phase, location)?)?.result(0)?.as_ref();
        let difference = block
            .append_operation(stable_hlo::subtract(smaller_real, larger_real, location)?)?
            .result(0)?
            .as_ref();
        let amplitude = lower_real_exponential(difference, &part_type, Accuracy::Default, block, location)?;
        let ratio_real =
            block.append_operation(stable_hlo::multiply(amplitude, cosine, location)?)?.result(0)?.as_ref();
        let ratio_imaginary =
            block.append_operation(stable_hlo::multiply(amplitude, sine, location)?)?.result(0)?.as_ref();
        let ratio = block
            .append_operation(stable_hlo::complex(ratio_real, ratio_imaginary, location)?)?
            .result(0)?
            .as_ref();

        // Near cancellation, `1 + r cos(d) = -expm1(log r) + r sin²(d)/(1 - cos(d))`, whose denominator
        // is at least `1.5`.
        let divisor = block.append_operation(stable_hlo::subtract(one, cosine, location)?)?.result(0)?.as_ref();
        let residual = block.append_operation(stable_hlo::divide(sine, divisor, location)?)?.result(0)?.as_ref();
        let residual = block
            .append_operation(stable_hlo::multiply(ratio_imaginary, residual, location)?)?
            .result(0)?
            .as_ref();
        let amplitude_minus_one = block
            .append_operation(stable_hlo::exponential_minus_one(difference, Accuracy::Default, location)?)?
            .result(0)?
            .as_ref();
        let unit_real = block
            .append_operation(stable_hlo::subtract(residual, amplitude_minus_one, location)?)?
            .result(0)?
            .as_ref();
        let unit = block
            .append_operation(stable_hlo::complex(unit_real, ratio_imaginary, location)?)?
            .result(0)?
            .as_ref();
        let minus_half = block.append_operation(stable_hlo::negate(half, location)?)?.result(0)?.as_ref();
        let canceling = ComparisonDirection::LessThan.lower_comparison(ratio_real, minus_half, block, location)?;

        // Outside the cancellation arm, `1 + ratio` has real part at least `1/2`. The native `log1p` is accurate here.
        // If the amplitude is at most twice the smallest normal, all quadratic terms underflow in the component type.
        let minimum =
            if part_type.data_type() == DataType::F32 { f64::from(f32::MIN_POSITIVE) } else { f64::MIN_POSITIVE };
        let tiny = lower_float_splat_like(2.0 * minimum, amplitude, &part_type, block, location)?;
        let tiny = ComparisonDirection::LessThanOrEqual.lower_comparison(amplitude, tiny, block, location)?;
        let native = block
            .append_operation(stable_hlo::log_plus_one(ratio, Accuracy::Default, location)?)?
            .result(0)?
            .as_ref();
        let regular = block.append_operation(stable_hlo::select(tiny, ratio, native, location)?)?.result(0)?.as_ref();
        let canceled = block.append_operation(stable_hlo::log(unit, Accuracy::Default, location)?)?.result(0)?.as_ref();
        let correction = block
            .append_operation(stable_hlo::select(canceling, canceled, regular, location)?)?
            .result(0)?
            .as_ref();
        let correction_real = block.append_operation(stable_hlo::real(correction, location)?)?.result(0)?.as_ref();
        let correction_imaginary = block.append_operation(stable_hlo::imag(correction, location)?)?.result(0)?.as_ref();
        let equal_phase =
            ComparisonDirection::Equal.lower_comparison(larger_imaginary, smaller_imaginary, block, location)?;
        let real = lower_log_add_exp_shift(
            larger_real,
            amplitude,
            correction_real,
            Some(equal_phase),
            &part_type,
            block,
            location,
        )?;
        let imaginary = block
            .append_operation(stable_hlo::add(larger_imaginary, correction_imaginary, location)?)?
            .result(0)?
            .as_ref();

        // Rotate the scaled sum back to the original frame only when its phase leaves the principal branch.
        let ordinary_real = block.append_operation(stable_hlo::add(ratio_real, one, location)?)?.result(0)?.as_ref();
        let ordinary = block
            .append_operation(stable_hlo::complex(ordinary_real, ratio_imaginary, location)?)?
            .result(0)?
            .as_ref();
        let scaled_sum = block
            .append_operation(stable_hlo::select(canceling, unit, ordinary, location)?)?
            .result(0)?
            .as_ref();
        let rotated =
            block.append_operation(stable_hlo::multiply(rotation, scaled_sum, location)?)?.result(0)?.as_ref();
        let rotated_real = block.append_operation(stable_hlo::real(rotated, location)?)?.result(0)?.as_ref();
        let rotated_imaginary = block.append_operation(stable_hlo::imag(rotated, location)?)?.result(0)?.as_ref();
        let wrapped_phase = block
            .append_operation(stable_hlo::atan2(rotated_imaginary, rotated_real, location)?)?
            .result(0)?
            .as_ref();
        let imaginary =
            lower_select_wrapped_phase_if_out_of_range(imaginary, wrapped_phase, &part_type, block, location)?;
        return Ok(block.append_operation(stable_hlo::complex(real, imaginary, location)?)?.result(0)?.as_ref());
    }

    let output_tensor_type = output_type.lower(mlir_context, location)?;
    let narrow = !matches!(data_type, DataType::F32 | DataType::F64);
    let bf16_working_type = (data_type == DataType::BF16).then(|| output_type.clone().with_data_type(DataType::F64));
    let (left, right) = if let Some(working_type) = bf16_working_type.as_ref() {
        // `BF16` subnormals and exponential tails can flush to zero in an `F32` working type.
        (
            lower_convert_element_type(left, output_type, working_type, block, mlir_context, location)?,
            lower_convert_element_type(right, output_type, working_type, block, mlir_context, location)?,
        )
    } else if narrow {
        let working_type = output_type.clone().with_data_type(DataType::F32).lower(mlir_context, location)?;
        let left = block.append_operation(stable_hlo::convert(left, working_type, location)?)?.result(0)?.as_ref();
        let right = block.append_operation(stable_hlo::convert(right, working_type, location)?)?.result(0)?.as_ref();
        (left, right)
    } else {
        (left, right)
    };

    let difference = block.append_operation(stable_hlo::subtract(left, right, location)?)?;
    let difference = difference.result(0)?.as_ref();
    let is_nan = ComparisonDirection::NotEqual.lower_comparison(difference, difference, block, location)?;
    let naive = block.append_operation(stable_hlo::add(left, right, location)?)?;
    let naive = naive.result(0)?.as_ref();
    let magnitude = block.append_operation(stable_hlo::abs(difference, location)?)?;
    let magnitude = magnitude.result(0)?.as_ref();
    let negated = block.append_operation(stable_hlo::negate(magnitude, location)?)?;
    let negated = negated.result(0)?.as_ref();
    let exponential = if narrow {
        block
            .append_operation(stable_hlo::exponential(negated, Accuracy::Default, location)?)?
            .result(0)?
            .as_ref()
    } else {
        lower_real_exponential(negated, output_type, Accuracy::Default, block, location)?
    };

    let correction = block
        .append_operation(stable_hlo::log_plus_one(exponential, Accuracy::Default, location)?)?
        .result(0)?
        .as_ref();

    let stable = if narrow {
        let shift = block.append_operation(stable_hlo::maximum(left, right, location)?)?.result(0)?.as_ref();
        block.append_operation(stable_hlo::add(shift, correction, location)?)?.result(0)?.as_ref()
    } else {
        // Selecting the original operand also preserves a subnormal maximum beside a large negative input.
        let left_larger = ComparisonDirection::GreaterThanOrEqual.lower_comparison(left, right, block, location)?;
        let shift =
            block.append_operation(stable_hlo::select(left_larger, left, right, location)?)?.result(0)?.as_ref();
        lower_log_add_exp_shift(shift, exponential, correction, None, output_type, block, location)?
    };

    let result = block.append_operation(stable_hlo::select(is_nan, naive, stable, location)?)?;
    let output = result.result(0)?.as_ref();
    if let Some(working_type) = bf16_working_type.as_ref() {
        return lower_convert_element_type(output, working_type, output_type, block, mlir_context, location);
    }

    let output = if data_type == DataType::F6E2M3FN {
        // This finite-only format can exceed its rounding range at the top of a log-add-exp sum.
        let largest =
            lower_float_splat_like(7.5, output, &output_type.clone().with_data_type(DataType::F32), block, location)?;
        block.append_operation(stable_hlo::minimum(output, largest, location)?)?.result(0)?.as_ref()
    } else {
        output
    };

    if narrow {
        Ok(block
            .append_operation(stable_hlo::convert(output, output_tensor_type, location)?)?
            .result(0)?
            .as_ref())
    } else {
        Ok(output)
    }
}

/// Adds the larger real operand and its `log1p` correction. Below the scale where subnormals can change the rounded
/// sum, express both inputs in units of the smallest normal before adding them.
fn lower_log_add_exp_shift<'b, 'c: 'b, 't: 'c>(
    shift: ValueRef<'b, 'c, 't>,
    exponential: ValueRef<'b, 'c, 't>,
    correction: ValueRef<'b, 'c, 't>,
    equal_phase: Option<ValueRef<'b, 'c, 't>>,
    output_type: &ArrayType,
    block: &mut BlockRef<'b, 'c, 't>,
    location: LocationRef<'c, 't>,
) -> Result<ValueRef<'b, 'c, 't>, Error> {
    let (minimum, fraction_bits, bits_data_type) = if output_type.data_type() == DataType::F32 {
        (f64::from(f32::MIN_POSITIVE), 23, DataType::U32)
    } else {
        (f64::MIN_POSITIVE, 52, DataType::U64)
    };

    let real_tensor = output_type.lower(block.context(), location)?;
    let bits_tensor = output_type.clone().with_data_type(bits_data_type).lower(block.context(), location)?;
    let units = 2.0f64.powi(fraction_bits);

    let mut constant = |value| lower_float_splat_like(value, shift, output_type, block, location);

    let one = constant(1.0)?;
    let minimum_normal = constant(minimum)?;
    let fraction_units = constant(units)?;
    let maximum = constant(2.0 * units * minimum)?;

    let simple = block.append_operation(stable_hlo::add(shift, correction, location)?)?.result(0)?.as_ref();

    // Throughout this interval `log1p(exponential)` rounds to exponential. Native `log1p` and addition may flush
    // either a subnormal operand or a subnormal result even when both inputs are normal.
    let one_bits = block
        .append_operation(stable_hlo::bitcast_convert(one, bits_tensor, location)?)?
        .result(0)?
        .as_ref();
    let mut scale = |value| -> Result<_, Error> {
        let magnitude = block.append_operation(stable_hlo::abs(value, location)?)?.result(0)?.as_ref();
        let below_normal =
            ComparisonDirection::LessThan.lower_comparison(magnitude, minimum_normal, block, location)?;
        let bits = block
            .append_operation(stable_hlo::bitcast_convert(value, bits_tensor, location)?)?
            .result(0)?
            .as_ref();
        let fraction = lower_subnormal_fraction(bits, one_bits, one, real_tensor, block, location)?;
        let normal = block.append_operation(stable_hlo::divide(value, minimum_normal, location)?)?.result(0)?.as_ref();
        let scaled = block
            .append_operation(stable_hlo::select(below_normal, fraction, normal, location)?)?
            .result(0)?
            .as_ref();
        Ok((scaled, magnitude))
    };
    let (shift_scaled, abs_shift) = scale(shift)?;
    let (correction_scaled, _) = scale(exponential)?;
    let scaled = block
        .append_operation(stable_hlo::add(shift_scaled, correction_scaled, location)?)?
        .result(0)?
        .as_ref();
    let magnitude = block.append_operation(stable_hlo::abs(scaled, location)?)?.result(0)?.as_ref();
    let below_normal = ComparisonDirection::LessThan.lower_comparison(magnitude, one, block, location)?;
    let fraction = block
        .append_operation(stable_hlo::select(below_normal, magnitude, one, location)?)?
        .result(0)?
        .as_ref();
    let fraction = block
        .append_operation(stable_hlo::multiply(fraction, fraction_units, location)?)?
        .result(0)?
        .as_ref();
    let bits = block.append_operation(stable_hlo::convert(fraction, bits_tensor, location)?)?.result(0)?.as_ref();
    let subnormal = block
        .append_operation(stable_hlo::bitcast_convert(bits, real_tensor, location)?)?
        .result(0)?
        .as_ref();
    let negative = ComparisonDirection::LessThan.lower_comparison(scaled, magnitude, block, location)?;
    let negated = block.append_operation(stable_hlo::negate(subnormal, location)?)?.result(0)?.as_ref();
    let signed = block
        .append_operation(stable_hlo::select(negative, negated, subnormal, location)?)?
        .result(0)?
        .as_ref();
    let normal = block.append_operation(stable_hlo::multiply(scaled, minimum_normal, location)?)?.result(0)?.as_ref();
    let restored = block
        .append_operation(stable_hlo::select(below_normal, signed, normal, location)?)?
        .result(0)?
        .as_ref();
    let largest = block.append_operation(stable_hlo::maximum(abs_shift, exponential, location)?)?.result(0)?.as_ref();
    let small = ComparisonDirection::LessThanOrEqual.lower_comparison(largest, maximum, block, location)?;

    // For complex inputs, the relative exponential equals the real amplitude only when the phases agree.
    let small = if let Some(equal_phase) = equal_phase {
        block.append_operation(stable_hlo::and(small, equal_phase, location)?)?.result(0)?.as_ref()
    } else {
        small
    };
    Ok(block.append_operation(stable_hlo::select(small, restored, simple, location)?)?.result(0)?.as_ref())
}

#[cfg(test)]
mod tests {
    use std::f64::consts::{FRAC_PI_2, LN_2, PI};

    use half::{bf16, f16};
    use indoc::indoc;
    use num_complex::Complex;
    use pretty_assertions::assert_eq;

    use ryft_core::{
        Accuracy, ArrayOperation, ComplexOperation, ConvertElementType, Exp, ExpM1, ImaginaryOperation, Ln1p, Log,
        LogAddExp, Logistic, Placeholder, RealOperation, Shape, Tolerance, Typed, differentiate_at,
    };

    use crate::lowering::tests::{
        MixedValue, ProgramBuilder, dynamic_dimension, execute_mixed_program, lowered_binary_module,
        lowered_unary_module, unproject_plain_program,
    };
    use crate::sessions::tests::domain_mesh;
    use crate::tests::{execution_client, replicated_array, values_to_bytes};
    use crate::{CompilationOptions, CompiledFunction, Session};

    use super::*;

    #[test]
    fn test_exp_operation_lower() -> Result<(), Error> {
        let operation = ExpOperation::new().with_accuracy(Accuracy::Highest);
        assert_eq!(
            lowered_unary_module(ArrayOperation::Exp(operation), DataType::F16, vec![4])?,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<4xf16>) -> tensor<4xf16> {
                    %0 = stablehlo.exponential %arg0 {result_accuracy = \
                        #stablehlo.result_accuracy<mode = #stablehlo.result_accuracy_mode<HIGHEST>>} : tensor<4xf16>
                    return %0 : tensor<4xf16>
                  }
                }
            "},
        );
        Ok(())
    }

    #[test]
    fn test_exp_operation_lower_bf16() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let input = replicated_array(&session, &mesh, DataType::BF16, &[2], &values_to_bytes(&[0x3f80u16, 0x4000]));
        let compiled = CompiledFunction::<ArrayType, ArrayType>::compile(
            |_, _, input| Ok(input.exp()?.convert_element_type(DataType::F32)?),
            Vec::new(),
            input.r#type().into_owned(),
            &session,
            CompilationOptions::new(mesh.clone()),
        )?;

        // The fused consumer must still see exp(1) and exp(2) rounded to `BF16`.
        assert_eq!(
            compiled.executable().execute(&session, input)?.copy_to_host()?.elements::<f32>()?,
            [2.71875, 7.375],
        );

        // These negative arguments have positive `BF16` subnormal exponentials.
        let values = [-88.0, -90.0, -92.0].map(bf16::from_f32);
        let input = replicated_array(&session, &mesh, DataType::BF16, &[3], &values_to_bytes(&values));
        let result = input.exp()?.copy_to_host()?.elements::<bf16>()?;
        assert_eq!(result.into_iter().map(bf16::to_bits).collect::<Vec<_>>(), [0x0042, 0x0009, 0x0001]);
        Ok(())
    }

    #[test]
    fn test_exp_m1_operation_lower() -> Result<(), Error> {
        let operation = ExpM1Operation::new().with_accuracy(Accuracy::Tolerance(Tolerance::new(0.0, 0.0, 2)?));
        assert_eq!(
            lowered_unary_module(ArrayOperation::ExpM1(operation), DataType::F32, vec![4])?,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
                    %0 = stablehlo.exponential_minus_one %arg0 {result_accuracy = \
                        #stablehlo.result_accuracy<ulps = 2, mode = #stablehlo.result_accuracy_mode<TOLERANCE>>} : tensor<4xf32>
                    return %0 : tensor<4xf32>
                  }
                }
            "},
        );
        Ok(())
    }

    #[test]
    fn test_exp_m1_operation_lower_small_inputs() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let tiny = 2f64.powi(-60);
        let values = [-0.0, 0.0, -tiny, tiny, f64::NEG_INFINITY];
        let input = replicated_array(&session, &mesh, DataType::F64, &[values.len()], &values_to_bytes(&values));
        let values = input.exp_m1()?.copy_to_host()?.elements::<f64>()?;

        // Subtracting one from a rounded exponential would lose both tiny results.
        assert_eq!(
            values.into_iter().map(f64::to_bits).collect::<Vec<_>>(),
            [-0.0, 0.0, -tiny, tiny, -1.0].map(f64::to_bits),
        );
        Ok(())
    }

    #[test]
    fn test_exp_m1_operation_lower_bf16_subnormal() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let bits = [0x0001u16, 0x007f, 0x8001, 0x807f];
        let bytes = values_to_bytes(&bits);
        let input = replicated_array(&session, &mesh, DataType::BF16, &[bits.len()], &bytes);
        assert_eq!(input.exp_m1()?.copy_to_host_bytes()?, bytes);
        Ok(())
    }

    #[test]
    fn test_log_operation_lower() -> Result<(), Error> {
        let operation = LogOperation::new().with_accuracy(Accuracy::Highest);
        assert_eq!(
            lowered_unary_module(ArrayOperation::Log(operation), DataType::F16, vec![4])?,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<4xf16>) -> tensor<4xf16> {
                    %0 = stablehlo.log %arg0 {result_accuracy = \
                        #stablehlo.result_accuracy<mode = #stablehlo.result_accuracy_mode<HIGHEST>>} : tensor<4xf16>
                    return %0 : tensor<4xf16>
                  }
                }
            "},
        );
        Ok(())
    }

    #[test]
    fn test_log_operation_lower_subnormal() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);

        // The positive inputs are the minimum subnormal and one quarter of the minimum normal.
        // Their exact base-two exponents give independent references for the natural logarithms.
        for (data_type, bytes, exponents, tolerance) in [
            (DataType::BF16, values_to_bytes(&[1u16, 0x0020, 0x8001, 0x8000]), [-133, -128], 0.25),
            (DataType::F32, values_to_bytes(&[1u32, 0x0020_0000, 0x8000_0001, 0x8000_0000]), [-149, -128], 1e-5),
            (DataType::F64, values_to_bytes(&[1u64, 1 << 50, (1 << 63) | 1, 1 << 63]), [-1074, -1024], 2e-13),
        ] {
            let input = replicated_array(&session, &mesh, data_type, &[4], &bytes);
            let actual = input.log()?.convert_element_type(DataType::F64)?.copy_to_host()?.elements::<f64>()?;
            for (actual, exponent) in actual.iter().zip(exponents) {
                assert!((actual - f64::from(exponent) * LN_2).abs() <= tolerance, "{data_type}: {actual}");
            }
            assert!(actual[2].is_nan(), "{data_type}: {}", actual[2]);
            assert_eq!(actual[3], f64::NEG_INFINITY);
        }
        Ok(())
    }

    #[test]
    fn test_log_operation_lower_exponent_only() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);

        // `E8M0` cannot encode the zero logarithm of one. log(2) rounds to 1/2 and log(4) rounds to 1.
        let input = replicated_array(&session, &mesh, DataType::F8E8M0FNU, &[3], &[127, 128, 129]);
        assert_eq!(input.log()?.copy_to_host_bytes()?, [255, 126, 127]);
        Ok(())
    }

    #[test]
    fn test_ln_1p_operation_lower() -> Result<(), Error> {
        let operation = Ln1pOperation::new().with_accuracy(Accuracy::Tolerance(Tolerance::new(0.0, 0.0, 2)?));
        assert_eq!(
            lowered_unary_module(ArrayOperation::Ln1p(operation), DataType::F16, vec![4])?,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<4xf16>) -> tensor<4xf16> {
                    %0 = stablehlo.log_plus_one %arg0 {result_accuracy = \
                        #stablehlo.result_accuracy<ulps = 2, mode = #stablehlo.result_accuracy_mode<TOLERANCE>>} : tensor<4xf16>
                    return %0 : tensor<4xf16>
                  }
                }
            "},
        );
        Ok(())
    }

    #[test]
    fn test_ln_1p_operation_lower_domain() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let tiny = 2f64.powi(-60);
        let inputs = [-2.0, -1.0, -0.0, 0.0, -tiny, tiny, f64::INFINITY];
        let input = replicated_array(&session, &mesh, DataType::F64, &[inputs.len()], &values_to_bytes(&inputs));
        let values = input.ln_1p()?.copy_to_host()?.elements::<f64>()?;

        assert_eq!(values.len(), inputs.len());
        assert!(values[0].is_nan());
        assert_eq!(
            values[1..].iter().copied().map(f64::to_bits).collect::<Vec<_>>(),
            [f64::NEG_INFINITY, -0.0, 0.0, -tiny, tiny, f64::INFINITY].map(f64::to_bits),
        );
        Ok(())
    }

    #[test]
    fn test_ln_1p_operation_lower_subnormal() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);

        // Both signs of the smallest and largest subnormals round to the original input.
        for (data_type, bytes) in [
            (DataType::BF16, values_to_bytes(&[1u16, 0x007f, 0x8001, 0x807f])),
            (DataType::F32, values_to_bytes(&[1u32, 0x007f_ffff, 0x8000_0001, 0x807f_ffff])),
            (DataType::F64, values_to_bytes(&[1u64, (1 << 52) - 1, (1 << 63) | 1, (1 << 63) | ((1 << 52) - 1)])),
        ] {
            let input = replicated_array(&session, &mesh, data_type, &[4], &bytes);
            assert_eq!(input.ln_1p()?.copy_to_host_bytes()?, bytes, "{data_type}");
        }
        Ok(())
    }

    #[test]
    fn test_log_add_exp_operation_lower() -> Result<(), Error> {
        assert_eq!(
            lowered_binary_module(LogAddExpOperation::new(), [(DataType::F16, &[4]); 2])?,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<4xf16>, %arg1: tensor<4xf16>) -> tensor<4xf16> {
                    %0 = stablehlo.convert %arg0 : (tensor<4xf16>) -> tensor<4xf32>
                    %1 = stablehlo.convert %arg1 : (tensor<4xf16>) -> tensor<4xf32>
                    %2 = stablehlo.subtract %0, %1 : tensor<4xf32>
                    %3 = stablehlo.compare NE, %2, %2, FLOAT : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
                    %4 = stablehlo.add %0, %1 : tensor<4xf32>
                    %5 = stablehlo.abs %2 : tensor<4xf32>
                    %6 = stablehlo.negate %5 : tensor<4xf32>
                    %7 = stablehlo.exponential %6 : tensor<4xf32>
                    %8 = stablehlo.log_plus_one %7 : tensor<4xf32>
                    %9 = stablehlo.maximum %0, %1 : tensor<4xf32>
                    %10 = stablehlo.add %9, %8 : tensor<4xf32>
                    %11 = stablehlo.select %3, %4, %10 : tensor<4xi1>, tensor<4xf32>
                    %12 = stablehlo.convert %11 : (tensor<4xf32>) -> tensor<4xf16>
                    return %12 : tensor<4xf16>
                  }
                }
            "},
        );
        Ok(())
    }

    #[test]
    fn test_logistic_operation_lower() -> Result<(), Error> {
        let operation = LogisticOperation::new().with_accuracy(Accuracy::Highest);
        assert_eq!(
            lowered_unary_module(ArrayOperation::Logistic(operation), DataType::F16, vec![])?,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<f16>) -> tensor<f16> {
                    %0 = stablehlo.convert %arg0 : (tensor<f16>) -> tensor<f32>
                    %cst = stablehlo.constant dense<1.000000e+00> : tensor<f32>
                    %cst_0 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
                    %1 = stablehlo.compare GE, %0, %cst_0, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
                    %2 = stablehlo.abs %0 : tensor<f32>
                    %3 = stablehlo.negate %2 : tensor<f32>
                    %4 = stablehlo.exponential %3 {result_accuracy = \
                        #stablehlo.result_accuracy<mode = #stablehlo.result_accuracy_mode<HIGHEST>>} : tensor<f32>
                    %5 = stablehlo.add %cst, %4 : tensor<f32>
                    %6 = stablehlo.select %1, %cst, %4 : tensor<i1>, tensor<f32>
                    %7 = stablehlo.divide %6, %5 : tensor<f32>
                    %8 = stablehlo.convert %7 : (tensor<f32>) -> tensor<f16>
                    return %8 : tensor<f16>
                  }
                }
            "},
        );
        Ok(())
    }

    #[test]
    fn test_logistic_operation_lower_dynamic_shape() -> Result<(), Error> {
        let mut builder = ProgramBuilder::new();
        let shape = Shape::new(vec![dynamic_dimension("n", Some(5))]);
        let input = builder.add_input(ArrayType::new(DataType::F64, shape));
        let output = builder.add_instruction(LogisticOperation::new(), Vec::new(), vec![input], None)?[0];
        let program = unproject_plain_program(builder.build(vec![output], vec![Placeholder], vec![Placeholder])?);

        // Only the first three elements belong to the logical vector.
        let inputs = [MixedValue::Array(vec![f64::NEG_INFINITY, 0.0, f64::INFINITY, f64::NAN], vec![4])];
        assert_eq!(
            execute_mixed_program(execution_client(), &program, &inputs, &[3], None)?,
            [MixedValue::Array(vec![0.0, 0.5, 1.0], vec![3]), MixedValue::Dimension(3)],
        );
        Ok(())
    }

    #[test]
    fn test_logistic_operation_lower_saturated() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);

        // The derivative logistic(x) · logistic(-x) retains both tails after the positive primal has rounded to one.
        // These finite tails are normal in `F64`, and infinite inputs have zero derivative.
        let expected = (-700f64).exp();
        let input = replicated_array(
            &session,
            &mesh,
            DataType::F64,
            &[5],
            &values_to_bytes(&[-700f64, 700.0, f64::NEG_INFINITY, f64::INFINITY, f64::NAN]),
        );
        let tangent = replicated_array(&session, &mesh, DataType::F64, &[5], &values_to_bytes(&[1f64; 5]));
        let (output, derivative) = differentiate_at(input).jvp(tangent, |input| input.logistic())?;
        let output = output.copy_to_host()?.elements::<f64>()?;
        let derivative = derivative.copy_to_host()?.elements::<f64>()?;
        assert!((output[0] / expected - 1.0).abs() < 1e-12);
        assert_eq!(output[1..4], [1.0, 0.0, 1.0]);
        assert!(output[4].is_nan());
        assert!((derivative[0] / expected - 1.0).abs() < 1e-12);
        assert!((derivative[1] / expected - 1.0).abs() < 1e-12);
        assert_eq!(derivative[2..4], [0.0, 0.0]);
        assert!(derivative[4].is_nan());
        Ok(())
    }

    #[test]
    fn test_logistic_operation_lower_subnormal_tail() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let input = replicated_array(&session, &mesh, DataType::F32, &[2], &values_to_bytes(&[-90f32, -100.0]));
        assert_eq!(input.logistic()?.copy_to_host_bytes()?, values_to_bytes(&[0x0008_ec28u32, 0x1b]));
        let input = replicated_array(&session, &mesh, DataType::F64, &[2], &values_to_bytes(&[-710f64, -720.0]));
        assert_eq!(
            input.logistic()?.copy_to_host_bytes()?,
            values_to_bytes(&[0x0003_3802_fd28_b3c3u64, 0x0000_0009_93b4_dc95]),
        );
        Ok(())
    }

    #[test]
    fn test_logistic_operation_lower_bf16_subnormal_tail() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);

        // These negative arguments have positive `BF16` subnormal sigmoids, which an `F32` exponential would flush.
        let values = [-88.0, -90.0, -92.0].map(bf16::from_f32);
        let input = replicated_array(&session, &mesh, DataType::BF16, &[3], &values_to_bytes(&values));
        assert_eq!(input.logistic()?.copy_to_host_bytes()?, values_to_bytes(&[0x0042u16, 0x0009, 0x0001]));
        Ok(())
    }

    #[test]
    fn test_exponential_carrier_data_type() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);

        // Both `FP6` formats can represent the input 4. Its exponential saturates to their largest positive value.
        for (data_type, four) in [(DataType::F6E2M3FN, 0x18), (DataType::F6E3M2FN, 0x14)] {
            let input = replicated_array(&session, &mesh, data_type, &[1], &[four]);
            assert_eq!(input.exp()?.copy_to_host_bytes()?, [0x1f]);
        }

        // Native `E3M4` evaluation misses the nearest result by one ULP for these three inputs.
        let input = |byte| replicated_array(&session, &mesh, DataType::F8E3M4, &[1], &[byte]);
        assert_eq!(input(0x3d).exp()?.copy_to_host_bytes()?, [0x59]);
        assert_eq!(input(0x30).exp_m1()?.copy_to_host_bytes()?, [0x3b]);
        assert_eq!(input(0x4d).ln_1p()?.copy_to_host_bytes()?, [0x39]);

        // The compiled `FP4` conversion maps an unrepresentable NaN to the largest finite encoding.
        let input = replicated_array(&session, &mesh, DataType::F4E2M1FN, &[1], &[0x0c]);
        assert_eq!(input.log()?.copy_to_host_bytes()?, [0x07]);
        assert_eq!(input.ln_1p()?.copy_to_host_bytes()?, [0x07]);

        // The smallest `E8M0` input, 2^-127, is also the correctly rounded log(1 + 2^-127).
        let input = replicated_array(&session, &mesh, DataType::F8E8M0FNU, &[1], &[0]);
        assert_eq!(input.ln_1p()?.copy_to_host_bytes()?, [0]);
        Ok(())
    }

    #[test]
    fn test_lower_real_exponential() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);

        // Adjacent inputs straddle the normal/subnormal boundary and the rounding boundary between zero and
        // the smallest subnormal. The interior inputs exercise additional mantissa bits.
        let inputs = [
            f32::from_bits(0xc2ae_ac4f),
            f32::from_bits(0xc2ae_ac50),
            -90.0,
            f32::from_bits(0xc2cf_f1b4),
            f32::from_bits(0xc2cf_f1b5),
            f32::NEG_INFINITY,
            f32::INFINITY,
            f32::NAN,
        ];
        let input = replicated_array(&session, &mesh, DataType::F32, &[inputs.len()], &values_to_bytes(&inputs));
        let output = input.exp()?.copy_to_host()?.elements::<f32>()?;
        assert_eq!(output.len(), inputs.len());
        assert_eq!(
            output[..7].iter().map(|value| value.to_bits()).collect::<Vec<_>>(),
            [0x0080_0026, 0x007f_ffe6, 0x0008_ec28, 1, 0, 0, f32::INFINITY.to_bits()],
        );
        assert!(output[7].is_nan());

        let inputs = [
            f64::from_bits(0xc086_232b_dd7a_bcd2),
            f64::from_bits(0xc086_232b_dd7a_bcd3),
            -720.0,
            f64::from_bits(0xc087_4910_d52d_3051),
            f64::from_bits(0xc087_4910_d52d_3052),
            f64::NEG_INFINITY,
            f64::INFINITY,
            f64::NAN,
        ];
        let input = replicated_array(&session, &mesh, DataType::F64, &[inputs.len()], &values_to_bytes(&inputs));
        let output = input.exp()?.copy_to_host()?.elements::<f64>()?;
        assert_eq!(output.len(), inputs.len());
        assert_eq!(
            output[..7].iter().map(|value| value.to_bits()).collect::<Vec<_>>(),
            [0x0010_0000_0000_007c, 0x000f_ffff_ffff_fe7c, 0x0000_0009_93b4_dc95, 1, 0, 0, f64::INFINITY.to_bits()],
        );
        assert!(output[7].is_nan());
        Ok(())
    }

    #[test]
    fn test_lower_complex_exp() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let inputs = [
            Complex::new(1430.0f64, -f64::from_bits(1)),
            Complex::new(710.0, -0.0),
            Complex::new(f64::NAN, -0.0),
            Complex::new(f64::INFINITY, f64::NAN),
            Complex::new(f64::NEG_INFINITY, f64::INFINITY),
        ];
        let input = replicated_array(&session, &mesh, DataType::C128, &[inputs.len()], &values_to_bytes(&inputs));
        let values = input.exp()?.copy_to_host()?.elements::<Complex<f64>>()?;
        assert_eq!(values.len(), inputs.len());
        // A subnormal phase can give a finite, non-zero component even after exp(real) overflows.
        assert_eq!(values[0].re, f64::INFINITY);
        assert!((values[0].im / -5.431_174_774_208_59e297 - 1.0).abs() < 2e-15);
        assert_eq!(values[1].re, f64::INFINITY);
        assert_eq!(values[1].im.to_bits(), (-0.0f64).to_bits());
        assert!(values[2].re.is_nan());
        assert_eq!(values[2].im.to_bits(), (-0.0f64).to_bits());
        assert_eq!(values[3].re, f64::INFINITY);
        assert!(values[3].im.is_nan());
        assert_eq!(values[4], Complex::new(0.0, 0.0));
        Ok(())
    }

    #[test]
    fn test_lower_complex_exp_subnormal_real_axis() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);

        // On the real axis the real component has the bits of the real exponential's subnormal tail, and the
        // imaginary component keeps the sign of its zero.
        let tail = f32::from_bits(0x0008_ec28);
        let inputs = [Complex::new(-90.0f32, 0.0), Complex::new(-90.0, -0.0)];
        let input = replicated_array(&session, &mesh, DataType::C64, &[inputs.len()], &values_to_bytes(&inputs));
        assert_eq!(
            input.exp()?.copy_to_host_bytes()?,
            values_to_bytes(&[Complex::new(tail, 0.0), Complex::new(tail, -0.0)]),
        );

        let tail = f64::from_bits(0x0000_0009_93b4_dc95);
        let inputs = [Complex::new(-720.0f64, -0.0), Complex::new(-720.0, 0.0)];
        let input = replicated_array(&session, &mesh, DataType::C128, &[inputs.len()], &values_to_bytes(&inputs));
        assert_eq!(
            input.exp()?.copy_to_host_bytes()?,
            values_to_bytes(&[Complex::new(tail, -0.0), Complex::new(tail, 0.0)]),
        );
        Ok(())
    }

    #[test]
    fn test_lower_complex_exp_subnormal_phase() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);

        // The imaginary component can grow into the normal range, round to another subnormal, or retain
        // the original phase. Both operations have the same imaginary component.
        let phase = f64::from_bits(1);
        let inputs = [
            Complex::new(100.0, phase),
            Complex::new(0.0, -phase),
            Complex::new(1e-20, phase),
            Complex::new(1.0, phase),
            Complex::new(-0.25, phase),
            Complex::new(-0.125, -phase),
        ];
        let input = replicated_array(&session, &mesh, DataType::C128, &[inputs.len()], &values_to_bytes(&inputs));
        for output in [input.exp()?, input.exp_m1()?] {
            let values = output.copy_to_host()?.elements::<Complex<f64>>()?;
            assert_eq!(values.len(), inputs.len());
            assert!((values[0].im / 1.328_106_331_768_314_8e-280 - 1.0).abs() < 2e-15);
            assert_eq!(values[1].im.to_bits(), (-phase).to_bits());
            assert_eq!(values[2].im.to_bits(), phase.to_bits());
            assert_eq!(values[3].im.to_bits(), 3);
            assert_eq!(values[4].im.to_bits(), 1);
            assert_eq!(values[5].im.to_bits(), (-phase).to_bits());
        }

        let phase = f32::from_bits(1);
        let inputs = [
            Complex::new(30.0, -phase),
            Complex::new(0.0, phase),
            Complex::new(1e-9, -phase),
            Complex::new(1.0, phase),
            Complex::new(-0.25, phase),
            Complex::new(-0.125, -phase),
        ];
        let input = replicated_array(&session, &mesh, DataType::C64, &[inputs.len()], &values_to_bytes(&inputs));
        for output in [input.exp()?, input.exp_m1()?] {
            let values = output.copy_to_host()?.elements::<Complex<f32>>()?;
            assert_eq!(values.len(), inputs.len());
            assert!((values[0].im / -1.497_494e-32 - 1.0).abs() < 5e-7);
            assert_eq!(values[1].im.to_bits(), phase.to_bits());
            assert_eq!(values[2].im.to_bits(), (-phase).to_bits());
            assert_eq!(values[3].im.to_bits(), 3);
            assert_eq!(values[4].im.to_bits(), 1);
            assert_eq!(values[5].im.to_bits(), (-phase).to_bits());
        }
        Ok(())
    }

    #[test]
    fn test_exp_m1_operation_lower_complex() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);

        // Tiny arguments keep both tiny components, and the real component keeps the `cos - 1` cancellation through
        // `-2 sin²(imaginary / 2)`. The imaginary component keeps its tail after the real component has rounded to -1.
        let input = replicated_array(
            &session,
            &mesh,
            DataType::C128,
            &[3],
            &values_to_bytes(&[Complex::new(1e-20f64, 1e-20), Complex::new(0.0, 1e-10), Complex::new(-40.0, 1.0)]),
        );
        let output = input.exp_m1()?.copy_to_host()?.elements::<Complex<f64>>()?;
        assert_eq!(output.len(), 3);
        assert_eq!(output[..2], [Complex::new(1e-20, 1e-20), Complex::new(-2.0 * (5e-11 * 5e-11), 1e-10)]);
        assert!((output[2].re + 1.0).abs() <= f64::EPSILON);
        assert!((output[2].im - (-40f64).exp() * 1f64.sin()).abs() < 1e-32);
        let extremes =
            [Complex::new(710.0f64, 0.75), Complex::new(1400.0, -1e-300), Complex::new(f64::NEG_INFINITY, f64::NAN)];
        let input = replicated_array(&session, &mesh, DataType::C128, &[extremes.len()], &values_to_bytes(&extremes));
        let values = input.exp_m1()?.copy_to_host()?.elements::<Complex<f64>>()?;
        assert_eq!(values.len(), extremes.len());

        // Subtracting one from the scaled complex exponential preserves both finite components of the first input.
        assert!((values[0].re / 1.634_589_103_522_898_2e308 - 1.0).abs() < 2e-15);
        assert!((values[0].im / 1.522_777_422_305_086_8e308 - 1.0).abs() < 2e-15);
        assert_eq!(values[1].re, f64::INFINITY);
        assert!((values[1].im / -1.028_666_660_851_989_3e308 - 1.0).abs() < 2e-15);
        assert_eq!(values[2], Complex::new(-1.0, 0.0));

        // The linear term rounds exactly to the input, including subnormal coordinates and signs of zero.
        let tiny = f64::from_bits(1);
        let inputs = [
            Complex::new(tiny, 0.0),
            Complex::new(-tiny, -0.0),
            Complex::new(-tiny, 2f64.powi(-540)),
            Complex::new(2f64.powi(-540), -tiny),
        ];
        let input = replicated_array(&session, &mesh, DataType::C128, &[inputs.len()], &values_to_bytes(&inputs));
        assert_eq!(input.exp_m1()?.copy_to_host_bytes()?, values_to_bytes(&inputs));

        let tiny = f32::from_bits(1);
        let inputs = [Complex::new(tiny, -0.0), Complex::new(-tiny, 2f32.powi(-79))];
        let input = replicated_array(&session, &mesh, DataType::C64, &[inputs.len()], &values_to_bytes(&inputs));
        assert_eq!(input.exp_m1()?.copy_to_host_bytes()?, values_to_bytes(&inputs));
        Ok(())
    }

    #[test]
    fn test_exp_m1_operation_lower_complex_dynamic_shape() -> Result<(), Error> {
        let mut builder = ProgramBuilder::new();
        let shape = Shape::new(vec![dynamic_dimension("rows", Some(3)), dynamic_dimension("columns", Some(4))]);
        let real = builder.add_input(ArrayType::new(DataType::F64, shape.clone()));
        let imaginary = builder.add_input(ArrayType::new(DataType::F64, shape));
        let input = builder.add_instruction(ComplexOperation::new(), Vec::new(), vec![real, imaginary], None)?[0];
        let exponential = builder.add_instruction(ExpM1Operation::new(), Vec::new(), vec![input], None)?[0];
        let logarithm = builder.add_instruction(Ln1pOperation::new(), Vec::new(), vec![input], None)?[0];
        let exponential = builder.add_instruction(RealOperation::new(), Vec::new(), vec![exponential], None)?[0];
        let logarithm = builder.add_instruction(ImaginaryOperation::new(), Vec::new(), vec![logarithm], None)?[0];
        let program = unproject_plain_program(builder.build(
            vec![exponential, logarithm],
            vec![Placeholder; 2],
            vec![Placeholder; 2],
        )?);

        // Each component function splats its constants at the two live extents of the padded complex tensor.
        let tiny = 2f64.powi(-60);
        let inputs = [
            MixedValue::Array(vec![tiny, -tiny, 1.0, 1.0, 1.0, 1.0], vec![2, 3]),
            MixedValue::Array(vec![-tiny, tiny, 2.0, 2.0, 2.0, 2.0], vec![2, 3]),
        ];
        assert_eq!(
            execute_mixed_program(execution_client(), &program, &inputs, &[1, 2, 1, 2], None)?,
            [
                MixedValue::Array(vec![tiny, -tiny], vec![1, 2]),
                MixedValue::Array(vec![-tiny, tiny], vec![1, 2]),
                MixedValue::Dimension(1),
                MixedValue::Dimension(2),
                MixedValue::Dimension(1),
                MixedValue::Dimension(2),
            ],
        );
        Ok(())
    }

    #[test]
    fn test_log_operation_lower_complex() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let tiny = f32::from_bits(1);
        let inputs = [
            Complex::new(tiny, tiny),
            Complex::new(-tiny, -tiny),
            Complex::new(1.0, 1e-16),
            Complex::new(f32::MAX, f32::MAX),
            Complex::new(f32::INFINITY, f32::NAN),
            Complex::new(f32::NAN, f32::INFINITY),
            Complex::new(f32::NAN, 1.0),
        ];
        let input = replicated_array(&session, &mesh, DataType::C64, &[inputs.len()], &values_to_bytes(&inputs));
        let outputs = input.log_with_accuracy(Accuracy::Highest)?.copy_to_host()?.elements::<Complex<f32>>()?;
        assert_eq!(outputs.len(), inputs.len());

        // Even at the smallest subnormal the angle distinguishes the quadrants and the logarithm stays finite.
        assert!((outputs[0].re + 102.93236).abs() < 1e-5, "{}", outputs[0]);
        assert!((outputs[0].im - std::f32::consts::FRAC_PI_4).abs() < 1e-6, "{}", outputs[0]);
        assert_eq!(outputs[1].re, outputs[0].re);
        assert!((outputs[1].im + 3.0 * std::f32::consts::FRAC_PI_4).abs() < 1e-6, "{}", outputs[1]);
        assert!((outputs[2].re / 5e-33 - 1.0).abs() < 2e-6, "{}", outputs[2]);
        assert!((outputs[3].re - 89.06941).abs() < 1e-5, "{}", outputs[3]);
        assert!((outputs[3].im - std::f32::consts::FRAC_PI_4).abs() < 1e-6, "{}", outputs[3]);
        for output in &outputs[4..6] {
            assert_eq!(output.re, f32::INFINITY);
            assert!(output.im.is_nan());
        }
        assert!(outputs[6].re.is_nan() && outputs[6].im.is_nan());
        Ok(())
    }

    #[test]
    fn test_lower_scaled_complex_log() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);

        // A zero coordinate beside an ordinary one takes the logarithm of the larger magnitude directly, so the
        // real component has the bits of the real logarithm and the phase keeps the sign of its zero.
        let inputs = [Complex::new(0.25f64, 0.0), Complex::new(0.25, -0.0)];
        let input = replicated_array(&session, &mesh, DataType::C128, &[inputs.len()], &values_to_bytes(&inputs));
        let magnitude = 0.25f64.ln();
        assert_eq!(
            input.log()?.copy_to_host_bytes()?,
            values_to_bytes(&[Complex::new(magnitude, 0.0), Complex::new(magnitude, -0.0)]),
        );
        Ok(())
    }

    #[test]
    fn test_lower_scaled_complex_log_accuracy() -> Result<(), Error> {
        for operation in [
            ArrayOperation::Log(LogOperation::new().with_accuracy(Accuracy::Highest)),
            ArrayOperation::Ln1p(Ln1pOperation::new().with_accuracy(Accuracy::Highest)),
        ] {
            let module = lowered_unary_module(operation, DataType::C128, vec![])?;
            // The scaled logarithm and each caller's near-unit path receive the requested accuracy.
            let annotated = module
                .lines()
                .filter(|line| line.contains("#stablehlo.result_accuracy_mode<HIGHEST>"))
                .filter_map(|line| line.split_whitespace().nth(2))
                .collect::<Vec<_>>();
            assert_eq!(annotated, ["stablehlo.log", "stablehlo.log", "stablehlo.log_plus_one"]);
        }
        Ok(())
    }

    #[test]
    fn test_ln_1p_operation_lower_complex() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let tiny = f64::from_bits(1);
        let inputs = [
            Complex::new(1e-20f64, 1e-20),
            Complex::new(-2.0, 0.0),
            Complex::new(-2.0, -0.0),
            Complex::new(-1.0, 1e-300),
            Complex::new(-1.0, -tiny),
            Complex::new(tiny, -tiny),
            Complex::new(-5e-17, 1e-8),
            Complex::new(-0.0, -tiny),
            Complex::new(f64::NAN, 0.0),
            Complex::new(f64::INFINITY, f64::NAN),
        ];
        let input = replicated_array(&session, &mesh, DataType::C128, &[inputs.len()], &values_to_bytes(&inputs));
        let outputs = input.ln_1p()?.copy_to_host()?.elements::<Complex<f64>>()?;
        assert_eq!(outputs.len(), inputs.len());
        assert_eq!(outputs[..3], [Complex::new(1e-20, 1e-20), Complex::new(0.0, PI), Complex::new(0.0, -PI)]);

        // Displacements above and below the branch point keep their magnitudes and phase, down to one subnormal.
        assert!((outputs[3].re + 690.7755278982137).abs() < 1e-12, "{}", outputs[3]);
        assert_eq!(outputs[3].im, FRAC_PI_2);
        assert!((outputs[4].re + 744.4400719213813).abs() < 1e-12, "{}", outputs[4]);
        assert_eq!(outputs[4].im, -FRAC_PI_2);
        assert_eq!(outputs[5].re.to_bits(), tiny.to_bits());
        assert_eq!(outputs[5].im.to_bits(), (-tiny).to_bits());

        // A near cancellation of 2·re(z) and im(z)² leaves a small, non-zero real part.
        assert!((outputs[6].re / 4.3873667468111174e-33 - 1.0).abs() < 1e-14, "{}", outputs[6]);
        assert_eq!(outputs[7].re.to_bits(), 0.0f64.to_bits());
        assert_eq!(outputs[7].im.to_bits(), (-tiny).to_bits());
        for output in &outputs[8..] {
            assert!(output.re.is_nan() && output.im.is_nan());
        }
        Ok(())
    }

    #[test]
    fn test_lower_log_add_exp() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);

        // The exponent-only format cannot encode the negative intermediate, and `FP6` saturates at its maximum.
        let left = replicated_array(&session, &mesh, DataType::F8E8M0FNU, &[1], &[127]);
        let right = replicated_array(&session, &mesh, DataType::F8E8M0FNU, &[1], &[126]);
        assert_eq!(left.log_add_exp(&right)?.copy_to_host_bytes()?, [127]);
        let maximum = replicated_array(&session, &mesh, DataType::F6E2M3FN, &[1], &[0x1f]);
        assert_eq!(maximum.log_add_exp(&maximum)?.copy_to_host_bytes()?, [0x1f]);
        let left = replicated_array(
            &session,
            &mesh,
            DataType::F16,
            &[2],
            &values_to_bytes(&[f16::from_f32(0.5), f16::from_f32(-5.0)]),
        );
        let right =
            replicated_array(&session, &mesh, DataType::F16, &[2], &values_to_bytes(&[f16::ONE, f16::from_f32(-5.0)]));
        assert_eq!(
            left.log_add_exp(&right)?.copy_to_host()?.elements::<f16>()?,
            [f16::from_f32(1.473_632_8), f16::from_f32(-4.308_593_8)],
        );

        // Both a subnormal correction and a subnormal input survive `BF16` computation and promotion to `F64`.
        let zero = replicated_array(&session, &mesh, DataType::BF16, &[], &values_to_bytes(&[0u16]));
        let negative =
            replicated_array(&session, &mesh, DataType::BF16, &[1], &values_to_bytes(&[bf16::from_f32(-88.0)]));
        assert_eq!(zero.log_add_exp(&negative)?.copy_to_host_bytes()?, values_to_bytes(&[0x0042u16]));
        let tiny = replicated_array(&session, &mesh, DataType::BF16, &[1], &values_to_bytes(&[1u16]));
        let bf16_identity =
            replicated_array(&session, &mesh, DataType::BF16, &[], &values_to_bytes(&[bf16::NEG_INFINITY]));
        assert_eq!(tiny.log_add_exp(&bf16_identity)?.copy_to_host_bytes()?, values_to_bytes(&[1u16]));
        let identity = replicated_array(&session, &mesh, DataType::F64, &[], &values_to_bytes(&[f64::NEG_INFINITY]));
        assert_eq!(tiny.log_add_exp(&identity)?.copy_to_host()?.elements::<f64>()?, [2.0f64.powi(-133)]);

        let left = [f32::INFINITY, f32::NEG_INFINITY, f32::INFINITY, f32::NAN, 1.25];
        let right = [f32::INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY, 1.25, f32::NAN];
        let left = replicated_array(&session, &mesh, DataType::F32, &[left.len()], &values_to_bytes(&left));
        let right = replicated_array(&session, &mesh, DataType::F32, &[right.len()], &values_to_bytes(&right));
        let output = left.log_add_exp(&right)?.copy_to_host()?.elements::<f32>()?;
        assert_eq!(output.len(), 5);
        assert_eq!(output[..3], [f32::INFINITY, f32::NEG_INFINITY, f32::INFINITY]);
        assert!(output[3].is_nan() && output[4].is_nan());
        Ok(())
    }

    #[test]
    fn test_lower_log_add_exp_shift() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);

        // exp(-90) and exp(-720) are subnormal. Adding the correction to the largest subnormal crosses into
        // the normal range, and subtracting a correction one unit larger leaves the smallest negative subnormal.
        let f32_tail = 0x0008_ec28u32;
        let f64_tail = 0x0000_0009_93b4_dc95u64;
        for (data_type, left, right, expected) in [
            (
                DataType::F32,
                values_to_bytes(&[0u32, (1 << 23) - 1, (1 << 31) | (f32_tail + 1), (1 << 31) | 1]),
                values_to_bytes(&[-90f32, -90.0, -90.0, f32::NEG_INFINITY]),
                values_to_bytes(&[f32_tail, (1 << 23) - 1 + f32_tail, (1 << 31) | 1, (1 << 31) | 1]),
            ),
            (
                DataType::F64,
                values_to_bytes(&[0u64, (1 << 52) - 1, (1 << 63) | (f64_tail + 1), (1 << 63) | 1]),
                values_to_bytes(&[-720f64, -720.0, -720.0, f64::NEG_INFINITY]),
                values_to_bytes(&[f64_tail, (1 << 52) - 1 + f64_tail, (1 << 63) | 1, (1 << 63) | 1]),
            ),
        ] {
            let left = replicated_array(&session, &mesh, data_type, &[4], &left);
            let right = replicated_array(&session, &mesh, data_type, &[4], &right);
            assert_eq!(left.log_add_exp(&right)?.copy_to_host_bytes()?, expected, "{data_type}");
        }
        Ok(())
    }

    #[test]
    fn test_log_add_exp_operation_lower_complex() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let large_phase = Complex::new(0.0f64, 1e16);
        let finite = Complex::new(-1.0, 1.0);
        let nan = Complex::new(f64::NAN, 0.0);
        let positive = Complex::new(f64::INFINITY, 0.25);
        let negative = Complex::new(f64::NEG_INFINITY, 0.0);
        let left = [
            Complex::new(0.0, 4.0),
            Complex::new(0.0, 0.0),
            large_phase,
            Complex::new(0.0, 0.1),
            nan,
            finite,
            positive,
            negative,
            positive,
            negative,
            Complex::new(0.0, 0.0),
        ];
        let right = [
            left[0],
            Complex::new(-40.0, 0.0),
            finite,
            Complex::new(0.0, 0.1 + PI),
            finite,
            nan,
            finite,
            finite,
            positive,
            negative,
            Complex::new(-40.0, FRAC_PI_2),
        ];
        let left = replicated_array(&session, &mesh, DataType::C128, &[left.len()], &values_to_bytes(&left));
        let right = replicated_array(&session, &mesh, DataType::C128, &[right.len()], &values_to_bytes(&right));
        let output = left.log_add_exp(&right)?.copy_to_host()?.elements::<Complex<f64>>()?;
        assert_eq!(output.len(), 11);

        // A phase outside the principal interval wraps, and a tiny correction to a larger real operand survives.
        assert!((output[0].re - LN_2).abs() < 1e-15);
        assert!((output[0].im - (4.0 - 2.0 * PI)).abs() < 1e-15);
        assert!((output[1].re / (-40f64).exp() - 1.0).abs() < 1e-13);
        assert_eq!(output[1].im, 0.0);
        let expected = (large_phase.exp() + finite.exp()).ln();
        assert!((output[2] - expected).norm() < 1e-15);

        // The exact difference between 0.1 and the rounded 0.1 + π differs from π by 3.919795306784858e-17.
        // Evaluating log(2 cos(d/2)) at that exact difference gives the real part below.
        assert!((output[3].re + 37.77790714611672).abs() < 1e-14);
        assert!((output[3].im - (0.1 + FRAC_PI_2)).abs() < 1e-15);
        for index in [4, 5, 8, 9] {
            assert!(output[index].re.is_nan() && output[index].im.is_nan());
        }
        assert_eq!(output[6], positive);
        assert_eq!(output[7], finite);

        // The small cosine at π/2 still contributes to the real correction for nearly orthogonal phases.
        let amplitude = (-40f64).exp();
        let expected = 0.5 * (2.0 * amplitude * FRAC_PI_2.cos() + amplitude * amplitude).ln_1p();
        assert!((output[10].re / expected - 1.0).abs() < 1e-14);

        // A tiny principal phase stays exact despite being smaller than one unit in the last place of π.
        let input =
            replicated_array(&session, &mesh, DataType::C64, &[1], &values_to_bytes(&[Complex::new(0f32, 1e-20)]));
        let output = input.log_add_exp(&input)?.copy_to_host()?.elements::<Complex<f32>>()?;
        assert!((output[0].re - std::f32::consts::LN_2).abs() <= f32::EPSILON);
        assert_eq!(output[0].im, 1e-20);

        // Doubling the half difference of these phases overflows, so the relative rotation squares the half angle.
        let left = Complex::new(0.0f64, 1e308);
        let right = Complex::new(-1.0f64, -1e308);
        let expected = (left.exp() + right.exp()).ln();
        let left = replicated_array(&session, &mesh, DataType::C128, &[1], &values_to_bytes(&[left]));
        let right = replicated_array(&session, &mesh, DataType::C128, &[1], &values_to_bytes(&[right]));
        let output = left.log_add_exp(&right)?.copy_to_host()?.elements::<Complex<f64>>()?;
        assert!((output[0] - expected).norm() < 1e-15, "{} vs {expected}", output[0]);
        Ok(())
    }

    #[test]
    fn test_log_add_exp_operation_lower_complex_real_axis() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);

        // Complex inputs on the real axis retain the same subnormal correction and signed difference as real inputs.
        for (data_type, left, right, expected) in [
            (
                DataType::C64,
                values_to_bytes(&[0u32, 0, 0x8008_ec29, 0]),
                values_to_bytes(&[Complex::new(-90f32, 0.0); 2]),
                values_to_bytes(&[0x0008_ec28u32, 0, 0x8000_0001, 0]),
            ),
            (
                DataType::C128,
                values_to_bytes(&[0u64, 0, 0x8000_0009_93b4_dc96, 0]),
                values_to_bytes(&[Complex::new(-720f64, 0.0); 2]),
                values_to_bytes(&[0x0000_0009_93b4_dc95u64, 0, 0x8000_0000_0000_0001, 0]),
            ),
        ] {
            let left = replicated_array(&session, &mesh, data_type, &[2], &left);
            let right = replicated_array(&session, &mesh, data_type, &[2], &right);
            assert_eq!(left.log_add_exp(&right)?.copy_to_host_bytes()?, expected, "{data_type}");
        }
        Ok(())
    }

    #[test]
    fn test_log_add_exp_operation_lower_complex_dynamic_shape() -> Result<(), Error> {
        let mut builder = ProgramBuilder::new();
        let shape = Shape::new(vec![dynamic_dimension("rows", Some(3)), dynamic_dimension("columns", Some(4))]);
        let real = builder.add_input(ArrayType::new(DataType::F64, shape.clone()));
        let imaginary = builder.add_input(ArrayType::new(DataType::F64, shape));
        let input = builder.add_instruction(ComplexOperation::new(), Vec::new(), vec![real, imaginary], None)?[0];
        let sum = builder.add_instruction(LogAddExpOperation::new(), Vec::new(), vec![input, input], None)?[0];
        let phase = builder.add_instruction(ImaginaryOperation::new(), Vec::new(), vec![sum], None)?[0];
        let program = unproject_plain_program(builder.build(vec![phase], vec![Placeholder; 2], vec![Placeholder])?);
        let inputs = [
            MixedValue::Array(vec![0.0; 6], vec![2, 3]),
            MixedValue::Array(vec![0.0, 0.125, 1.0, 2.0, 3.0, 4.0], vec![2, 3]),
        ];
        assert_eq!(
            execute_mixed_program(execution_client(), &program, &inputs, &[1, 2, 1, 2], None)?,
            [MixedValue::Array(vec![0.0, 0.125], vec![1, 2]), MixedValue::Dimension(1), MixedValue::Dimension(2)],
        );
        Ok(())
    }

    #[test]
    fn test_logistic_operation_lower_complex() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let perturbation = 2f64.powi(-68);
        let inputs = [Complex::new(0.0, PI), Complex::new(perturbation, PI), Complex::new(-perturbation, PI)];
        let input = replicated_array(&session, &mesh, DataType::C128, &[3], &values_to_bytes(&inputs));
        let values = input.logistic()?.copy_to_host()?.elements::<Complex<f64>>()?;

        // On the imaginary axis, logistic(iy) = (1 + i tan(y/2))/2.
        assert_eq!(values[0].re, 0.5);
        assert!((values[0].im / (0.5 * (PI * 0.5).tan()) - 1.0).abs() < 1e-14);

        // At iπ + w the sigmoid is 1/w + 1/2 + O(w). For the floating-point value PI the imaginary part of w
        // equals -sin(PI) to working precision. The omitted term is below one ULP of either expected component.
        for (value, real) in values[1..].iter().zip([perturbation, -perturbation]) {
            let offset = Complex::new(real, -PI.sin());
            let expected = offset.inv() + 0.5;
            assert!((value.re / expected.re - 1.0).abs() < 1e-14);
            assert!((value.im / expected.im - 1.0).abs() < 1e-14);
        }
        Ok(())
    }

    #[test]
    fn test_logistic_operation_lower_complex_real_axis_tail() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);

        // Real-axis tails retain the real sigmoid's subnormal or saturated amplitude and the input phase's zero sign.
        let input = [Complex::new(-90f32, -0.0), Complex::new(90.0, 0.0)];
        let input = replicated_array(&session, &mesh, DataType::C64, &[2], &values_to_bytes(&input));
        let expected = [Complex::new(f32::from_bits(0x0008_ec28), -0.0), Complex::new(1.0, 0.0)];
        assert_eq!(input.logistic()?.copy_to_host_bytes()?, values_to_bytes(&expected));

        let input = [Complex::new(-720f64, 0.0), Complex::new(720.0, -0.0)];
        let input = replicated_array(&session, &mesh, DataType::C128, &[2], &values_to_bytes(&input));
        let expected = [Complex::new(f64::from_bits(0x0000_0009_93b4_dc95), 0.0), Complex::new(1.0, -0.0)];
        assert_eq!(input.logistic()?.copy_to_host_bytes()?, values_to_bytes(&expected));
        Ok(())
    }

    #[test]
    fn test_logistic_operation_lower_complex_saturated() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);

        // Complex inputs select the branch by their real component and keep exact zero imaginary components.
        // The derivative logistic(z) · logistic(-z) retains both tails after the positive primal has rounded to one.
        let expected = (-700f64).exp();
        let input = replicated_array(
            &session,
            &mesh,
            DataType::C128,
            &[2],
            &values_to_bytes(&[Complex::new(-700f64, 0.0), Complex::new(700.0, 0.0)]),
        );
        let tangent = replicated_array(
            &session,
            &mesh,
            DataType::C128,
            &[2],
            &values_to_bytes(&[Complex::new(1f64, 0.0), Complex::new(1.0, 0.0)]),
        );
        let (output, derivative) = differentiate_at(input).jvp(tangent, |input| input.logistic())?;
        let output = output.copy_to_host()?.elements::<Complex<f64>>()?;
        let derivative = derivative.copy_to_host()?.elements::<Complex<f64>>()?;
        assert!((output[0].re / expected - 1.0).abs() < 1e-12);
        assert_eq!([output[0].im, output[1].re, output[1].im], [0.0, 1.0, 0.0]);
        assert!((derivative[0].re / expected - 1.0).abs() < 1e-12);
        assert!((derivative[1].re / expected - 1.0).abs() < 1e-12);
        assert_eq!([derivative[0].im, derivative[1].im], [0.0, 0.0]);
        Ok(())
    }
}
