use ryft_core::macros::check_count;
use ryft_core::{
    ArrayType, Atan2Operation, ComparisonDirection, ConvertElementTypeOperation, CosOperation, DataType, SinOperation,
    TanOperation, TanhOperation,
};
use ryft_mlir::dialects::stable_hlo;
use ryft_mlir::dialects::stable_hlo::Accuracy;
use ryft_mlir::{Block, BlockRef, LocationRef, Operation as MlirOperation, Value as MlirValue, ValueRef};

use crate::operations::arithmetic::{
    arithmetic_carrier_data_type, lower_float_splat_like, lower_subnormal_ratio, lower_unary_arithmetic,
    validate_unary_arithmetic_input,
};
use crate::operations::comparisons::ComparisonDirectionLoweringExtension;
use crate::operations::{
    AccuracyLoweringExtension, broadcast_scalar_like, lower_subnormal_fraction, normalize_binary_elementwise_inputs,
};
use crate::{ArrayTypeLoweringExtension, Error, LowerableOperation, LoweringContext, ProgramLoweringOperation};

impl LowerableOperation for SinOperation<ArrayType> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let input = validate_unary_arithmetic_input(input_values, input_types, output_types)?;
        if output_types[0].data_type().is_complex() {
            return Ok(vec![lower_complex_sine_or_cosine(
                input,
                &output_types[0],
                true,
                self.accuracy().lower(),
                &mut context.block(),
                context.location(),
            )?]);
        }
        let output_type = &output_types[0];
        let sine =
            lower_unary_arithmetic(context, input, output_type, arithmetic_carrier_data_type, |input, location| {
                stable_hlo::sine(input, self.accuracy().lower(), location)
            })?;
        Ok(vec![lower_subnormal_identity(input, sine[0], output_type, &mut context.block(), context.location())?])
    }
}

impl LowerableOperation for CosOperation<ArrayType> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let input = validate_unary_arithmetic_input(input_values, input_types, output_types)?;
        if output_types[0].data_type().is_complex() {
            return Ok(vec![lower_complex_sine_or_cosine(
                input,
                &output_types[0],
                false,
                self.accuracy().lower(),
                &mut context.block(),
                context.location(),
            )?]);
        }
        lower_unary_arithmetic(context, input, &output_types[0], arithmetic_carrier_data_type, |input, location| {
            stable_hlo::cosine(input, self.accuracy().lower(), location)
        })
    }
}

impl LowerableOperation for TanOperation<ArrayType> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let input = validate_unary_arithmetic_input(input_values, input_types, output_types)?;
        let output_type = &output_types[0];
        let tangent =
            lower_unary_arithmetic(context, input, output_type, tangent_carrier_data_type, |input, location| {
                stable_hlo::tan(input, self.accuracy().lower(), location)
            })?;
        Ok(vec![lower_subnormal_identity(input, tangent[0], output_type, &mut context.block(), context.location())?])
    }
}

impl LowerableOperation for Atan2Operation<ArrayType> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        check_count!("output", output_types, 1, ProgramError);
        let output_type = &output_types[0];
        let carrier = tangent_carrier_data_type(output_type.data_type());
        let carrier_type = output_type.clone().with_data_type(carrier);
        let [left, right] = normalize_binary_elementwise_inputs(
            input_values,
            input_types,
            std::slice::from_ref(&carrier_type),
            &mut context.block(),
            context.mlir_context(),
            context.location(),
        )?;

        if output_type.data_type().is_complex() {
            return Ok(vec![lower_complex_atan2(left, right, output_type, &mut context.block(), context.location())?]);
        }

        let location = context.location();
        let block = &mut context.block();

        let value = if matches!(output_type.data_type(), DataType::BF16 | DataType::F32 | DataType::F64) {
            lower_real_atan2(left, right, &carrier_type, block, location)?
        } else {
            block.append_operation(stable_hlo::atan2(left, right, location)?)?.result(0)?.as_ref()
        };

        if carrier == output_type.data_type() {
            return Ok(vec![value]);
        }

        ConvertElementTypeOperation::new(output_type.data_type(), false).lower(
            context,
            &[value],
            &[carrier_type],
            output_types,
        )
    }
}

impl LowerableOperation for TanhOperation<ArrayType> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let input = validate_unary_arithmetic_input(input_values, input_types, output_types)?;
        lower_unary_arithmetic(context, input, &output_types[0], arithmetic_carrier_data_type, |input, location| {
            stable_hlo::tanh(input, self.accuracy().lower(), location)
        })
    }
}

/// Lowers sine or cosine of a complex tensor into real trigonometric and hyperbolic factors. A zero real input has
/// an exact positive zero real sine component or imaginary cosine component, including at infinity and NaN. Each
/// underlying transcendental operation receives the requested accuracy.
fn lower_complex_sine_or_cosine<'b, 'c: 'b, 't: 'c>(
    input: ValueRef<'b, 'c, 't>,
    output_type: &ArrayType,
    sine: bool,
    accuracy: Accuracy,
    block: &mut BlockRef<'b, 'c, 't>,
    location: LocationRef<'c, 't>,
) -> Result<ValueRef<'b, 'c, 't>, Error> {
    let part_data_type = if output_type.data_type() == DataType::C64 { DataType::F32 } else { DataType::F64 };
    let part_type = output_type.clone().with_data_type(part_data_type);
    let real = block.append_operation(stable_hlo::real(input, location)?)?.result(0)?.as_ref();
    let imaginary = block.append_operation(stable_hlo::imag(input, location)?)?.result(0)?.as_ref();

    let mut splat = |value| -> Result<ValueRef<'b, 'c, 't>, Error> {
        let scalar = ArrayType::scalar(part_data_type).lower_f64_splat(value, block, location)?;
        broadcast_scalar_like(scalar, real, &part_type, block, location)
    };

    let zero = splat(0.0)?;
    let two = splat(2.0)?;
    let half = splat(0.5)?;
    let quarter = splat(0.25)?;

    // Keep the `expm1` formula below `floor(log(MAX))`, where both exponentials are representable.
    let threshold = splat(if part_data_type == DataType::F32 { 88.0 } else { 709.0 })?;
    let one = splat(1.0)?;
    let smallest_normal =
        splat(if part_data_type == DataType::F32 { f64::from(f32::MIN_POSITIVE) } else { f64::MIN_POSITIVE })?;

    // `sin(a + ib) = sin(a) cosh(b) + i cos(a) sinh(b)`
    // `cos(a + ib) = cos(a) cosh(b) - i sin(a) sinh(b)`
    let real_sine = block.append_operation(stable_hlo::sine(real, accuracy, location)?)?.result(0)?.as_ref();
    let real_cosine = block.append_operation(stable_hlo::cosine(real, accuracy, location)?)?.result(0)?.as_ref();

    // For a subnormal real input, `sin(a)` rounds to `a`, but a floating multiply can flush it even when the hyperbolic
    // product would be normal. Decode it as a fraction of `MIN_NORMAL` and restore `MIN_NORMAL` later, after
    // multiplication by the growing factor.
    let bits_type = part_type
        .clone()
        .with_data_type(if part_data_type == DataType::F32 { DataType::U32 } else { DataType::U64 })
        .lower(block.context(), location)?;
    let abs = block.append_operation(stable_hlo::abs(real, location)?)?.result(0)?.as_ref();

    let mut bits = |value| -> Result<ValueRef<'b, 'c, 't>, Error> {
        Ok(block
            .append_operation(stable_hlo::bitcast_convert(value, bits_type, location)?)?
            .result(0)?
            .as_ref())
    };

    let abs_bits = bits(abs)?;
    let zero_bits = bits(zero)?;
    let smallest_normal_bits = bits(smallest_normal)?;
    let real_bits = bits(real)?;
    let one_bits = bits(one)?;

    let real_is_zero = ComparisonDirection::Equal.lower_comparison(abs_bits, zero_bits, block, location)?;
    let subnormal = ComparisonDirection::LessThan.lower_comparison(abs_bits, smallest_normal_bits, block, location)?;
    let fraction = lower_subnormal_fraction(
        real_bits,
        one_bits,
        one,
        part_type.lower(block.context(), location)?,
        block,
        location,
    )?;
    let real_sine = block
        .append_operation(stable_hlo::select(subnormal, fraction, real_sine, location)?)?
        .result(0)?
        .as_ref();
    let sine_scale = block
        .append_operation(stable_hlo::select(subnormal, smallest_normal, one, location)?)?
        .result(0)?
        .as_ref();
    let (even_factor, odd_factor) = if sine {
        (real_sine, real_cosine)
    } else {
        (real_cosine, block.append_operation(stable_hlo::negate(real_sine, location)?)?.result(0)?.as_ref())
    };

    // Subtract `expm1(-b)` from `expm1(b)` to retain small imaginary components that `exp(b) - exp(-b)` would lose.
    let negative_imaginary = block.append_operation(stable_hlo::negate(imaginary, location)?)?.result(0)?.as_ref();
    let positive_expm1 = block
        .append_operation(stable_hlo::exponential_minus_one(imaginary, accuracy, location)?)?
        .result(0)?
        .as_ref();
    let negative_expm1 = block
        .append_operation(stable_hlo::exponential_minus_one(negative_imaginary, accuracy, location)?)?
        .result(0)?
        .as_ref();
    let difference = block
        .append_operation(stable_hlo::subtract(positive_expm1, negative_expm1, location)?)?
        .result(0)?
        .as_ref();
    let sinh = block.append_operation(stable_hlo::multiply(difference, half, location)?)?.result(0)?.as_ref();
    let sum = block
        .append_operation(stable_hlo::add(positive_expm1, negative_expm1, location)?)?
        .result(0)?
        .as_ref();
    let sum = block.append_operation(stable_hlo::add(sum, two, location)?)?.result(0)?.as_ref();
    let cosh = block.append_operation(stable_hlo::multiply(sum, half, location)?)?.result(0)?.as_ref();

    // Near overflow the decaying exponential is negligible. Multiply the trigonometric factor by `exp(|b|/4)` four
    // times. If that exponential overflows, the product overflows for every nonzero factor. Apply the half after the
    // first product to avoid premature underflow.
    let magnitude = block.append_operation(stable_hlo::abs(imaginary, location)?)?.result(0)?.as_ref();
    let large = ComparisonDirection::GreaterThan.lower_comparison(magnitude, threshold, block, location)?;
    let quarter_magnitude =
        block.append_operation(stable_hlo::multiply(magnitude, quarter, location)?)?.result(0)?.as_ref();
    let scale = block
        .append_operation(stable_hlo::exponential(quarter_magnitude, accuracy, location)?)?
        .result(0)?
        .as_ref();
    let negative = ComparisonDirection::LessThan.lower_comparison(imaginary, zero, block, location)?;
    let negated = block.append_operation(stable_hlo::negate(odd_factor, location)?)?.result(0)?.as_ref();
    let signed_odd_factor = block
        .append_operation(stable_hlo::select(negative, negated, odd_factor, location)?)?
        .result(0)?
        .as_ref();

    let mut component = |factor, hyperbolic, signed_factor, uses_sine_factor| -> Result<ValueRef<'b, 'c, 't>, Error> {
        let ordinary = block.append_operation(stable_hlo::multiply(factor, hyperbolic, location)?)?.result(0)?.as_ref();
        let (ordinary, first_scale) = if uses_sine_factor {
            let ordinary =
                block.append_operation(stable_hlo::multiply(ordinary, sine_scale, location)?)?.result(0)?.as_ref();
            let first_scale =
                block.append_operation(stable_hlo::multiply(scale, sine_scale, location)?)?.result(0)?.as_ref();
            (ordinary, first_scale)
        } else {
            (ordinary, scale)
        };
        let first = block
            .append_operation(stable_hlo::multiply(signed_factor, first_scale, location)?)?
            .result(0)?
            .as_ref();
        let mut scaled = block.append_operation(stable_hlo::multiply(first, half, location)?)?.result(0)?.as_ref();
        for _ in 0..3 {
            scaled = block.append_operation(stable_hlo::multiply(scaled, scale, location)?)?.result(0)?.as_ref();
        }
        Ok(block.append_operation(stable_hlo::select(large, scaled, ordinary, location)?)?.result(0)?.as_ref())
    };

    let mut real_result = component(even_factor, cosh, even_factor, sine)?;
    let mut imaginary_result = component(odd_factor, sinh, signed_odd_factor, !sine)?;

    // The hyperbolic factor can be infinite or NaN when sin(a) is zero. Select the known zero independently.
    let zero_component = if sine { &mut real_result } else { &mut imaginary_result };
    *zero_component = block
        .append_operation(stable_hlo::select(real_is_zero, zero, *zero_component, location)?)?
        .result(0)?
        .as_ref();

    Ok(block
        .append_operation(stable_hlo::complex(real_result, imaginary_result, location)?)?
        .result(0)?
        .as_ref())
}

/// Returns `input` for its elements below the smallest normal magnitude and `ordinary` elsewhere. Sine and tangent
/// round to their input throughout that range, including at both zeros, while a backend that flushes subnormal inputs
/// returns a signed zero for them (e.g., XLA's CPU backend). Data types whose values are all normal in their carrier
/// keep `ordinary`.
fn lower_subnormal_identity<'b, 'c: 'b, 't: 'c>(
    input: ValueRef<'b, 'c, 't>,
    ordinary: ValueRef<'b, 'c, 't>,
    output_type: &ArrayType,
    block: &mut BlockRef<'b, 'c, 't>,
    location: LocationRef<'c, 't>,
) -> Result<ValueRef<'b, 'c, 't>, Error> {
    let minimum_normal = match output_type.data_type() {
        DataType::BF16 | DataType::F32 => f64::from(f32::MIN_POSITIVE),
        DataType::F64 => f64::MIN_POSITIVE,
        _ => return Ok(ordinary),
    };
    let minimum_normal = lower_float_splat_like(minimum_normal, input, output_type, block, location)?;
    let magnitude = block.append_operation(stable_hlo::abs(input, location)?)?.result(0)?.as_ref();
    let small = ComparisonDirection::LessThan.lower_comparison(magnitude, minimum_normal, block, location)?;
    Ok(block.append_operation(stable_hlo::select(small, input, ordinary, location)?)?.result(0)?.as_ref())
}

/// Real tangent and two-argument arc tangent use at least `F32` for signed `FP8` inputs. Native implementations can
/// round these operations one `FP8` ULP away from the nearest representable result.
fn tangent_carrier_data_type(data_type: DataType) -> DataType {
    let carrier = arithmetic_carrier_data_type(data_type);
    if carrier.is_floating_point() && carrier.bit_width() == 8 { DataType::F32 } else { carrier }
}

/// Rescales the two complex coordinates before StableHLO evaluates the principal angle. Its formula squares both
/// coordinates, although dividing both by the same positive real scale leaves the angle unchanged.
fn lower_complex_atan2<'b, 'c: 'b, 't: 'c>(
    y: ValueRef<'b, 'c, 't>,
    x: ValueRef<'b, 'c, 't>,
    output_type: &ArrayType,
    block: &mut BlockRef<'b, 'c, 't>,
    location: LocationRef<'c, 't>,
) -> Result<ValueRef<'b, 'c, 't>, Error> {
    let mut components = |value| -> Result<_, Error> {
        let real = block.append_operation(stable_hlo::real(value, location)?)?.result(0)?.as_ref();
        let imaginary = block.append_operation(stable_hlo::imag(value, location)?)?.result(0)?.as_ref();
        let abs_real = block.append_operation(stable_hlo::abs(real, location)?)?.result(0)?.as_ref();
        let abs_imaginary = block.append_operation(stable_hlo::abs(imaginary, location)?)?.result(0)?.as_ref();
        let largest = block.append_operation(stable_hlo::maximum(abs_real, abs_imaginary, location)?)?.result(0)?;
        Ok((real, imaginary, largest.as_ref()))
    };

    let (y_real, y_imaginary, y_max) = components(y)?;
    let (x_real, x_imaginary, x_max) = components(x)?;

    let scale = block.append_operation(stable_hlo::maximum(y_max, x_max, location)?)?.result(0)?.as_ref();

    // Strip the fraction to get an exact power-of-two divisor. Dividing by the largest component itself can
    // round two distinct coordinates onto a singularity of `atan2`.
    let (part_data_type, bits_data_type, exponent_mask, minimum_normal) = if output_type.data_type() == DataType::C64 {
        (DataType::F32, DataType::U32, f32::INFINITY.to_bits() as i64, f32::MIN_POSITIVE as f64)
    } else {
        (DataType::F64, DataType::U64, f64::INFINITY.to_bits() as i64, f64::MIN_POSITIVE)
    };
    let bits_type = output_type.clone().with_data_type(bits_data_type);
    let bits_tensor = bits_type.lower(block.context(), location)?;
    let bits = block
        .append_operation(stable_hlo::bitcast_convert(scale, bits_tensor, location)?)?
        .result(0)?
        .as_ref();
    let scalar = ArrayType::scalar(bits_data_type).lower_i64_splat(exponent_mask, block, location)?;
    let mask = broadcast_scalar_like(scalar, bits, &bits_type, block, location)?;
    let exponent = block.append_operation(stable_hlo::and(bits, mask, location)?)?.result(0)?.as_ref();
    let part_type = output_type.clone().with_data_type(part_data_type);
    let part_tensor = part_type.lower(block.context(), location)?;
    let power = block
        .append_operation(stable_hlo::bitcast_convert(exponent, part_tensor, location)?)?
        .result(0)?
        .as_ref();

    // A subnormal input has a zero exponent field. The smallest normal divisor keeps zero and subnormals in range.
    // Leave nonfinite inputs at their original scale to retain the native operation's exceptional values.
    let mut splat = |value| -> Result<_, Error> {
        let scalar = ArrayType::scalar(part_data_type).lower_f64_splat(value, block, location)?;
        broadcast_scalar_like(scalar, scale, &part_type, block, location)
    };

    let minimum_normal = splat(minimum_normal)?;
    let one = splat(1.0)?;

    let power = block.append_operation(stable_hlo::maximum(power, minimum_normal, location)?)?.result(0)?.as_ref();
    let finite = block.append_operation(stable_hlo::is_finite(scale, location)?)?.result(0)?.as_ref();
    let divisor = block.append_operation(stable_hlo::select(finite, power, one, location)?)?.result(0)?.as_ref();
    let minimum_bits = block
        .append_operation(stable_hlo::bitcast_convert(minimum_normal, bits_tensor, location)?)?
        .result(0)?
        .as_ref();
    let one_bits = block
        .append_operation(stable_hlo::bitcast_convert(one, bits_tensor, location)?)?
        .result(0)?
        .as_ref();
    let subnormal_scale =
        block.append_operation(stable_hlo::divide(minimum_normal, divisor, location)?)?.result(0)?.as_ref();

    let mut normalize = |real, imaginary| -> Result<_, Error> {
        let mut component = |value| -> Result<_, Error> {
            // The CPU can flush a subnormal numerator even when the normalized quotient is an ordinary finite value.
            let bits = block
                .append_operation(stable_hlo::bitcast_convert(value, bits_tensor, location)?)?
                .result(0)?
                .as_ref();
            let abs = block.append_operation(stable_hlo::abs(value, location)?)?.result(0)?.as_ref();
            let abs_bits = block
                .append_operation(stable_hlo::bitcast_convert(abs, bits_tensor, location)?)?
                .result(0)?
                .as_ref();
            let small = ComparisonDirection::LessThan.lower_comparison(abs_bits, minimum_bits, block, location)?;
            let fraction = lower_subnormal_fraction(bits, one_bits, one, part_tensor, block, location)?;
            let scaled = block
                .append_operation(stable_hlo::multiply(fraction, subnormal_scale, location)?)?
                .result(0)?
                .as_ref();
            let ordinary = block.append_operation(stable_hlo::divide(value, divisor, location)?)?.result(0)?.as_ref();
            Ok(block.append_operation(stable_hlo::select(small, scaled, ordinary, location)?)?.result(0)?.as_ref())
        };
        let real = component(real)?;
        let imaginary = component(imaginary)?;
        Ok(block.append_operation(stable_hlo::complex(real, imaginary, location)?)?.result(0)?.as_ref())
    };

    let y = normalize(y_real, y_imaginary)?;
    let x = normalize(x_real, x_imaginary)?;

    Ok(block.append_operation(stable_hlo::atan2(y, x, location)?)?.result(0)?.as_ref())
}

/// Lowers the two-argument arc tangent of real coordinates in their `F32` or `F64` carrier. A backend that flushes
/// subnormal inputs takes the angle of a zero coordinate instead (e.g., zero rather than π/4 for two equal subnormal
/// coordinates). The angle is invariant under a common positive scale, so when either coordinate is subnormal both
/// are divided by the smallest normal magnitude. A subnormal coordinate decodes to that exact ratio, and the other
/// coordinate is multiplied by the reciprocal power of two. That product only overflows when the exact angle differs
/// from the angle of an axis by less than the smallest normal magnitude, so the result rounds to that axis or is
/// itself subnormal.
fn lower_real_atan2<'b, 'c: 'b, 't: 'c>(
    y: ValueRef<'b, 'c, 't>,
    x: ValueRef<'b, 'c, 't>,
    carrier_type: &ArrayType,
    block: &mut BlockRef<'b, 'c, 't>,
    location: LocationRef<'c, 't>,
) -> Result<ValueRef<'b, 'c, 't>, Error> {
    let (Some((y_subnormal, y_ratio)), Some((x_subnormal, x_ratio))) = (
        lower_subnormal_ratio(y, carrier_type, block, location)?,
        lower_subnormal_ratio(x, carrier_type, block, location)?,
    ) else {
        return Ok(block.append_operation(stable_hlo::atan2(y, x, location)?)?.result(0)?.as_ref());
    };

    let exponent = if carrier_type.data_type() == DataType::F64 { 1022 } else { 126 };
    let scale = lower_float_splat_like(2f64.powi(exponent), y, carrier_type, block, location)?;
    let either = block.append_operation(stable_hlo::or(y_subnormal, x_subnormal, location)?)?.result(0)?.as_ref();
    let mut rescale = |value, subnormal, ratio| -> Result<ValueRef<'b, 'c, 't>, Error> {
        let raised = block.append_operation(stable_hlo::multiply(value, scale, location)?)?.result(0)?.as_ref();
        let rescaled =
            block.append_operation(stable_hlo::select(subnormal, ratio, raised, location)?)?.result(0)?.as_ref();
        Ok(block.append_operation(stable_hlo::select(either, rescaled, value, location)?)?.result(0)?.as_ref())
    };
    let y = rescale(y, y_subnormal, y_ratio)?;
    let x = rescale(x, x_subnormal, x_ratio)?;
    Ok(block.append_operation(stable_hlo::atan2(y, x, location)?)?.result(0)?.as_ref())
}

#[cfg(test)]
mod tests {
    use indoc::indoc;
    use num_complex::Complex;
    use pretty_assertions::assert_eq;

    use ryft_core::{
        Accuracy, ArrayOperation, Atan2, ComplexOperation, ConvertElementType, Cos, ImaginaryOperation, Placeholder,
        RealOperation, Shape, Sin, Tan, Tanh, Tolerance, Typed, differentiate_at,
    };

    use crate::lowering::tests::{
        MixedValue, ProgramBuilder, dynamic_dimension, execute_mixed_program, lowered_binary_module,
        lowered_unary_module, unproject_plain_program,
    };
    use crate::sessions::tests::domain_mesh;
    use crate::tests::{execution_client, replicated_array, values_to_bytes};
    use crate::{CompiledFunction, Options, Session};

    use super::*;

    #[test]
    fn test_sin_operation_lower() -> Result<(), Error> {
        let operation = SinOperation::new().with_accuracy(Accuracy::Highest);
        assert_eq!(
            lowered_unary_module(ArrayOperation::Sin(operation), DataType::F16, vec![4])?,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<4xf16>) -> tensor<4xf16> {
                    %0 = stablehlo.sine %arg0 {result_accuracy = \
                        #stablehlo.result_accuracy<mode = #stablehlo.result_accuracy_mode<HIGHEST>>} : tensor<4xf16>
                    return %0 : tensor<4xf16>
                  }
                }
            "},
        );
        Ok(())
    }

    #[test]
    fn test_sin_operation_lower_complex() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let values = [Complex::new(0.5f64, -0.75), Complex::new(-0.0, -1e-30), Complex::new(0.0, f64::NAN)];
        let input = replicated_array(&session, &mesh, DataType::C128, &[values.len()], &values_to_bytes(&values));
        let sines = input.sin_with_accuracy(Accuracy::Highest)?.copy_to_host()?.elements::<Complex<f64>>()?;
        assert_eq!(sines.len(), values.len());
        assert!((sines[0] - values[0].sin()).norm() < 3e-16, "{}", sines[0]);
        // A tiny hyperbolic sine survives cancellation, and a zero real input keeps a positive zero even at NaN.
        assert_eq!(sines[1].re.to_bits(), 0);
        assert_eq!(sines[1].im, -1e-30);
        assert_eq!(sines[2].re.to_bits(), 0);
        assert!(sines[2].im.is_nan());
        Ok(())
    }

    #[test]
    fn test_sin_operation_lower_bf16_fused_conversion() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let input = replicated_array(&session, &mesh, DataType::BF16, &[2], &values_to_bytes(&[0x3f00u16, 0x3f80]));
        let compiled = CompiledFunction::<ArrayType, ArrayType>::compile(
            |_, _, input| Ok(input.sin()?.convert_element_type(DataType::F32)?),
            Vec::new(),
            input.r#type().into_owned(),
            &session,
            Options::new(mesh),
        )?;

        // The F32 consumer observes the BF16 rounding of sin(0.5) and sin(1), even when XLA fuses the conversion.
        assert_eq!(
            compiled.executable().execute(&session, input)?.copy_to_host()?.elements::<f32>()?,
            [0.478515625, 0.83984375],
        );
        Ok(())
    }

    #[test]
    fn test_cos_operation_lower() -> Result<(), Error> {
        let operation = CosOperation::new().with_accuracy(Accuracy::Tolerance(Tolerance::new(0.0, 0.0, 2)?));
        assert_eq!(
            lowered_unary_module(ArrayOperation::Cos(operation), DataType::F32, vec![4])?,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
                    %0 = stablehlo.cosine %arg0 {result_accuracy = \
                        #stablehlo.result_accuracy<ulps = 2, \
                        mode = #stablehlo.result_accuracy_mode<TOLERANCE>>} : tensor<4xf32>
                    return %0 : tensor<4xf32>
                  }
                }
            "},
        );
        Ok(())
    }

    #[test]
    fn test_cos_operation_lower_complex() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let values = [Complex::new(0.5f64, -0.75), Complex::new(1.0, -0.0), Complex::new(-0.0, f64::NAN)];
        let input = replicated_array(&session, &mesh, DataType::C128, &[values.len()], &values_to_bytes(&values));
        let cosines = input.cos_with_accuracy(Accuracy::Highest)?.copy_to_host()?.elements::<Complex<f64>>()?;
        assert_eq!(cosines.len(), values.len());
        assert!((cosines[0] - values[0].cos()).norm() < 3e-16, "{}", cosines[0]);
        // The imaginary component is -sin(1) * sinh(-0) on the real axis and positive zero for a zero real input.
        assert_eq!(cosines[1].im.to_bits(), 0);
        assert!(cosines[2].re.is_nan());
        assert_eq!(cosines[2].im.to_bits(), 0);
        Ok(())
    }

    #[test]
    fn test_tan_operation_lower() -> Result<(), Error> {
        let operation = TanOperation::new().with_accuracy(Accuracy::Highest);
        assert_eq!(
            lowered_unary_module(ArrayOperation::Tan(operation), DataType::F16, vec![4])?,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<4xf16>) -> tensor<4xf16> {
                    %0 = stablehlo.tan %arg0 {result_accuracy = \
                        #stablehlo.result_accuracy<mode = #stablehlo.result_accuracy_mode<HIGHEST>>} : tensor<4xf16>
                    return %0 : tensor<4xf16>
                  }
                }
            "},
        );
        Ok(())
    }

    #[test]
    fn test_tan_operation_lower_complex() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let values = [Complex::new(1.5f64, 0.125), Complex::new(0.0, 400.0), Complex::new(0.0, -400.0)];
        let input = replicated_array(&session, &mesh, DataType::C128, &[3], &values_to_bytes(&values));
        let tangents = input.tan()?.copy_to_host()?.elements::<Complex<f64>>()?;

        // The imaginary-axis values round to ±i even though the doubled hyperbolic arguments overflow.
        assert_eq!(tangents.len(), 3);
        assert!((tangents[0] - values[0].tan()).norm() < 1e-13, "{}", tangents[0]);
        assert_eq!(tangents[1..], [Complex::new(0.0, 1.0), Complex::new(0.0, -1.0)]);
        Ok(())
    }

    #[test]
    fn test_tan_operation_lower_fp6() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);

        // The tangent of ±1.5 saturates to ±7.5 in E2M3 and rounds to ±14 in E3M2.
        for (data_type, inputs, outputs) in
            [(DataType::F6E2M3FN, [0x0c, 0x2c], [0x1f, 0x3f]), (DataType::F6E3M2FN, [0x0e, 0x2e], [0x1b, 0x3b])]
        {
            let input = replicated_array(&session, &mesh, data_type, &[2], &inputs);
            assert_eq!(input.tan()?.copy_to_host_bytes()?, outputs);
        }
        Ok(())
    }

    #[test]
    fn test_atan2_operation_lower() -> Result<(), Error> {
        assert_eq!(
            lowered_binary_module(Atan2Operation::new(), [(DataType::F16, &[4]), (DataType::F16, &[])])?,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<4xf16>, %arg1: tensor<f16>) -> tensor<4xf16> {
                    %0 = stablehlo.broadcast_in_dim %arg1, dims = [] : (tensor<f16>) -> tensor<4xf16>
                    %1 = stablehlo.atan2 %arg0, %0 : tensor<4xf16>
                    return %1 : tensor<4xf16>
                  }
                }
            "},
        );
        Ok(())
    }

    #[test]
    fn test_atan2_operation_lower_signed_zeros() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let y = replicated_array(&session, &mesh, DataType::F32, &[4], &values_to_bytes(&[0f32, -0.0, 0.0, -0.0]));
        let x = replicated_array(&session, &mesh, DataType::F32, &[4], &values_to_bytes(&[1f32, 1.0, -1.0, -1.0]));
        let angles = y.atan2(&x)?.copy_to_host()?.elements::<f32>()?;

        // On the positive real axis the sign of zero survives. On the negative axis it selects the side of the cut.
        assert_eq!(angles.len(), 4);
        assert_eq!(angles[0].to_bits(), 0.0f32.to_bits());
        assert_eq!(angles[1].to_bits(), (-0.0f32).to_bits());
        assert!((angles[2] - std::f32::consts::PI).abs() <= 2.0 * f32::EPSILON);
        assert!((angles[3] + std::f32::consts::PI).abs() <= 2.0 * f32::EPSILON);
        Ok(())
    }

    #[test]
    fn test_atan2_operation_lower_complex_differentiation() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let y = Complex::new(0.7f32, -0.2);
        let x = Complex::new(-0.3f32, 0.4);
        let y_array = replicated_array(&session, &mesh, DataType::C64, &[], &values_to_bytes(&[y]));
        let x_array = replicated_array(&session, &mesh, DataType::C64, &[], &values_to_bytes(&[x]));

        // Complex `atan2(y, x)` uses the principal value and its two holomorphic partial derivatives away from
        // singularities and branch cuts. XLA's complex arithmetic may associate differently than the host's.
        let (value, (y_gradient, x_gradient)) =
            differentiate_at((y_array, x_array)).holomorphic().value_and_gradient(|(y, x)| y.atan2(&x))?;
        let denominator = x * x + y * y;
        let imaginary_unit = Complex::new(0f32, 1.0);
        let expected_value = -imaginary_unit * ((x + imaginary_unit * y) / denominator.sqrt()).ln();
        let value = value.copy_to_host()?.elements::<Complex<f32>>()?;
        assert_eq!(value.len(), 1);
        assert!((value[0] - expected_value).norm() < 1e-5, "{} vs {expected_value}", value[0]);
        let y_gradient = y_gradient.copy_to_host()?.elements::<Complex<f32>>()?;
        assert_eq!(y_gradient.len(), 1);
        assert!((y_gradient[0] - x / denominator).norm() < 1e-5, "{}", y_gradient[0]);
        let x_gradient = x_gradient.copy_to_host()?.elements::<Complex<f32>>()?;
        assert_eq!(x_gradient.len(), 1);
        assert!((x_gradient[0] + y / denominator).norm() < 1e-5, "{}", x_gradient[0]);
        Ok(())
    }

    #[test]
    fn test_atan2_operation_lower_exponent_only_dynamic_shape() -> Result<(), Error> {
        let rows = dynamic_dimension("rows", Some(3));
        let columns = dynamic_dimension("columns", Some(4));
        let mut builder = ProgramBuilder::new();
        let y = builder.add_input(ArrayType::new(DataType::F64, Shape::new(vec![rows, columns])));
        let x = builder.add_input(ArrayType::scalar(DataType::F64));
        let mut inputs = Vec::new();
        for input in [y, x] {
            inputs.push(
                builder.add_instruction(
                    ConvertElementTypeOperation::new(DataType::F8E8M0FNU, false),
                    Vec::new(),
                    vec![input],
                    None,
                )?[0],
            );
        }
        let angles = builder.add_instruction(Atan2Operation::new(), Vec::new(), inputs, None)?[0];
        let output = builder.add_instruction(
            ConvertElementTypeOperation::new(DataType::F64, false),
            Vec::new(),
            vec![angles],
            None,
        )?[0];
        let program = unproject_plain_program(builder.build(vec![output], vec![Placeholder; 2], vec![Placeholder])?);

        // The scalar broadcasts over the live prefix. Even the smallest E8M0 input contributes to the angle,
        // and each angle rounds to the exponent-only result type before it reaches the F64 consumer.
        let minimum = 2f64.powi(-127);
        let inputs = [
            MixedValue::Array(vec![minimum, 2.0 * minimum, 1.0, 1.0, 1.0, 1.0], vec![2, 3]),
            MixedValue::Array(vec![2.0 * minimum], Vec::new()),
        ];
        assert_eq!(
            execute_mixed_program(execution_client(), &program, &inputs, &[1, 2])?,
            [MixedValue::Array(vec![0.5, 1.0], vec![1, 2]), MixedValue::Dimension(1), MixedValue::Dimension(2)],
        );
        Ok(())
    }

    #[test]
    fn test_tanh_operation_lower() -> Result<(), Error> {
        let operation = TanhOperation::new().with_accuracy(Accuracy::Highest);
        assert_eq!(
            lowered_unary_module(ArrayOperation::Tanh(operation), DataType::F32, vec![4])?,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
                    %0 = stablehlo.tanh %arg0 {result_accuracy = \
                        #stablehlo.result_accuracy<mode = #stablehlo.result_accuracy_mode<HIGHEST>>} : tensor<4xf32>
                    return %0 : tensor<4xf32>
                  }
                }
            "},
        );
        Ok(())
    }

    #[test]
    fn test_tanh_operation_lower_complex_large_real() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        // Real parts large enough to overflow the intermediate exponentials saturate to `±1 + 0i` without NaN.
        let input = replicated_array(
            &session,
            &mesh,
            DataType::C128,
            &[3],
            &values_to_bytes(&[
                Complex::new(400f64, 1.0),
                Complex::new(f64::INFINITY, 1.0),
                Complex::new(-400f64, 1.0),
            ]),
        );
        assert_eq!(
            input.tanh()?.copy_to_host()?.elements::<Complex<f64>>()?,
            [Complex::new(1f64, 0.0), Complex::new(1f64, 0.0), Complex::new(-1f64, 0.0)],
        );
        Ok(())
    }

    #[test]
    fn test_lower_complex_sine_or_cosine() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);

        // Hyperbolic factors need not overflow with their exponential intermediates, and a small real factor can keep
        // one component finite beyond the range of the hyperbolic factor itself. The finite components near overflow
        // depend on the backend's exponential approximation, so they are compared within a few ulps.
        let input = replicated_array(
            &session,
            &mesh,
            DataType::C128,
            &[4],
            &values_to_bytes(&[
                Complex::new(0f64, 710.0),
                Complex::new(0f64, -710.0),
                Complex::new(1e-300f64, 1400.0),
                Complex::new(-f64::from_bits(1), -1430.0),
            ]),
        );
        let sine = input.sin()?.copy_to_host()?.elements::<Complex<f64>>()?;
        assert_eq!(sine.len(), 4);
        assert_eq!(sine[0].re, 0.0);
        assert!((sine[0].im / 1.1169973830808555e308 - 1.0).abs() < 2e-15, "{}", sine[0]);
        assert_eq!(sine[1].re, 0.0);
        assert!((sine[1].im / -1.1169973830808555e308 - 1.0).abs() < 2e-15, "{}", sine[1]);
        assert!((sine[2].re / 5.143333304259947e307 - 1.0).abs() < 2e-15, "{}", sine[2]);
        assert_eq!(sine[2].im, f64::INFINITY);

        // Even the smallest subnormal sine factor can produce a normal result.
        assert!((sine[3].re / -2.715_587_387_104_295e297 - 1.0).abs() < 2e-15, "{}", sine[3]);
        assert_eq!(sine[3].im, f64::NEG_INFINITY);
        let cosine = input.cos()?.copy_to_host()?.elements::<Complex<f64>>()?;
        assert_eq!(cosine.len(), 4);
        assert!((cosine[0].re / 1.1169973830808555e308 - 1.0).abs() < 2e-15, "{}", cosine[0]);
        assert_eq!(cosine[0].im, 0.0);
        assert!((cosine[1].re / 1.1169973830808555e308 - 1.0).abs() < 2e-15, "{}", cosine[1]);
        assert_eq!(cosine[1].im, 0.0);
        assert_eq!(cosine[2].re, f64::INFINITY);
        assert!((cosine[2].im / -5.143333304259947e307 - 1.0).abs() < 2e-15, "{}", cosine[2]);

        assert_eq!(cosine[3].re, f64::INFINITY);
        assert!((cosine[3].im / -2.715_587_387_104_295e297 - 1.0).abs() < 2e-15, "{}", cosine[3]);

        // In single precision, the hyperbolic factor of the first input is finite and that of the second overflows.
        // Both keep their exact zero component, where a naive `0 * inf` decomposition would produce NaN.
        let input = replicated_array(
            &session,
            &mesh,
            DataType::C64,
            &[2],
            &values_to_bytes(&[Complex::new(0f32, 89.0), Complex::new(0f32, 1000.0)]),
        );
        let sine = input.sin()?.copy_to_host()?.elements::<Complex<f32>>()?;
        assert_eq!(sine.len(), 2);
        assert_eq!(sine[0].re, 0.0);
        assert!((sine[0].im / 2.2448064e38 - 1.0).abs() < 2e-7, "{}", sine[0]);
        assert_eq!(sine[1], Complex::new(0f32, f32::INFINITY));
        let cosine = input.cos()?.copy_to_host()?.elements::<Complex<f32>>()?;
        assert_eq!(cosine.len(), 2);
        assert!((cosine[0].re / 2.2448064e38 - 1.0).abs() < 2e-7, "{}", cosine[0]);
        assert_eq!(cosine[0].im, 0.0);
        assert_eq!(cosine[1], Complex::new(f32::INFINITY, 0f32));
        Ok(())
    }

    #[test]
    fn test_lower_complex_sine_or_cosine_accuracy() -> Result<(), Error> {
        for operation in [
            ArrayOperation::Sin(SinOperation::new().with_accuracy(Accuracy::Highest)),
            ArrayOperation::Cos(CosOperation::new().with_accuracy(Accuracy::Highest)),
        ] {
            let module = lowered_unary_module(operation, DataType::C64, vec![])?;
            // Each component function contributes to the final complex result and receives the requested accuracy.
            let annotated = module
                .lines()
                .filter(|line| line.contains("#stablehlo.result_accuracy_mode<HIGHEST>"))
                .filter_map(|line| line.split_whitespace().nth(2))
                .collect::<Vec<_>>();
            assert_eq!(
                annotated,
                [
                    "stablehlo.sine",
                    "stablehlo.cosine",
                    "stablehlo.exponential_minus_one",
                    "stablehlo.exponential_minus_one",
                    "stablehlo.exponential",
                ],
            );
        }
        Ok(())
    }

    #[test]
    fn test_lower_complex_sine_or_cosine_dynamic_shape() -> Result<(), Error> {
        let shape = Shape::new(vec![dynamic_dimension("rows", Some(3)), dynamic_dimension("columns", Some(4))]);
        let mut builder = ProgramBuilder::new();
        let real = builder.add_input(ArrayType::new(DataType::F64, shape.clone()));
        let imaginary = builder.add_input(ArrayType::new(DataType::F64, shape));
        let input = builder.add_instruction(ComplexOperation::new(), Vec::new(), vec![real, imaginary], None)?[0];
        let sine = builder.add_instruction(SinOperation::new(), Vec::new(), vec![input], None)?[0];
        let cosine = builder.add_instruction(CosOperation::new(), Vec::new(), vec![input], None)?[0];
        let sinh = builder.add_instruction(ImaginaryOperation::new(), Vec::new(), vec![sine], None)?[0];
        let cosh = builder.add_instruction(RealOperation::new(), Vec::new(), vec![cosine], None)?[0];
        let program =
            unproject_plain_program(builder.build(vec![sinh, cosh], vec![Placeholder; 2], vec![Placeholder; 2])?);

        // Constants and intermediate products retain both live extents of the partially filled allocation.
        let inputs = [
            MixedValue::Array(vec![0.0; 6], vec![2, 3]),
            MixedValue::Array(vec![1e-30, -1e-30, 50.0, 50.0, 50.0, 50.0], vec![2, 3]),
        ];
        assert_eq!(
            execute_mixed_program(execution_client(), &program, &inputs, &[1, 2, 1, 2])?,
            [
                MixedValue::Array(vec![1e-30, -1e-30], vec![1, 2]),
                MixedValue::Array(vec![1.0, 1.0], vec![1, 2]),
                MixedValue::Dimension(1),
                MixedValue::Dimension(2),
                MixedValue::Dimension(1),
                MixedValue::Dimension(2),
            ],
        );
        Ok(())
    }

    #[test]
    fn test_lower_subnormal_identity() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);

        // The smallest and largest subnormals of either sign and both zeros are their own sine and tangent.
        for (data_type, bytes) in [
            (DataType::BF16, values_to_bytes(&[1u16, 0x007f, 0x8001, 0x807f, 0, 0x8000])),
            (DataType::F32, values_to_bytes(&[1u32, 0x007f_ffff, 0x8000_0001, 0x807f_ffff, 0, 0x8000_0000])),
            (
                DataType::F64,
                values_to_bytes(&[1u64, (1 << 52) - 1, (1 << 63) | 1, (1 << 63) | ((1 << 52) - 1), 0, 1 << 63]),
            ),
        ] {
            let input = replicated_array(&session, &mesh, data_type, &[6], &bytes);
            assert_eq!(input.sin()?.copy_to_host_bytes()?, bytes, "{data_type}");
            assert_eq!(input.tan()?.copy_to_host_bytes()?, bytes, "{data_type}");
        }
        Ok(())
    }

    #[test]
    fn test_tangent_carrier_data_type() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);

        // The tangent of ±80 rounds to ±10 in E5M2. Native FP8 evaluation returns ±8.
        let input = replicated_array(&session, &mesh, DataType::F8E5M2, &[2], &[0x55, 0xd5]);
        assert_eq!(input.tan()?.copy_to_host_bytes()?, [0x49, 0xc9]);

        // The magnitude of atan2(±3/64, 2) falls just below the midpoint between the first two positive E3M4 values.
        let y = replicated_array(&session, &mesh, DataType::F8E3M4, &[2], &[0x03, 0x83]);
        let x = replicated_array(&session, &mesh, DataType::F8E3M4, &[], &[0x40]);
        assert_eq!(y.atan2(&x)?.copy_to_host_bytes()?, [0x01, 0x81]);
        Ok(())
    }

    #[test]
    fn test_lower_complex_atan2() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);

        // x + iy is one ULP away from zero. Dividing each component by 1.125 rounds this difference to zero and
        // turns a finite principal angle into a singularity.
        let a = 1.125f64;
        let b = 0.171875f64;
        let y =
            replicated_array(&session, &mesh, DataType::C128, &[], &values_to_bytes(&[Complex::new(-b.next_up(), a)]));
        let x = replicated_array(&session, &mesh, DataType::C128, &[], &values_to_bytes(&[Complex::new(a, b)]));
        let angles = y.atan2(&x)?.copy_to_host()?.elements::<Complex<f64>>()?;
        assert_eq!(angles.len(), 1);

        // The reference evaluates (x + iy)(x - iy) before taking the principal root. StableHLO's sum of
        // squares loses precision this close to the singularity, but still gives the correct branch.
        let expected = Complex::new(-0.8612009071165847, 19.472780776760654);
        assert!((angles[0] - expected).norm() < 0.11, "{}", angles[0]);
        Ok(())
    }

    #[test]
    fn test_lower_complex_atan2_subnormal_coordinates() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);

        // Flushing either signed component to zero would lose its quadrant or make the angle undefined.
        let tiny = f32::from_bits(1);
        let y = [Complex::new(tiny, 0.0), Complex::new(-tiny, 0.0)];
        let x = [Complex::new(tiny, 0.0); 2];
        let y = replicated_array(&session, &mesh, DataType::C64, &[2], &values_to_bytes(&y));
        let x = replicated_array(&session, &mesh, DataType::C64, &[2], &values_to_bytes(&x));
        let angles = y.atan2(&x)?.copy_to_host()?.elements::<Complex<f32>>()?;
        assert_eq!(angles.len(), 2);
        assert!((angles[0] - std::f32::consts::FRAC_PI_4).norm() < 1e-6, "{}", angles[0]);
        assert!((angles[1] + std::f32::consts::FRAC_PI_4).norm() < 1e-6, "{}", angles[1]);

        // Normalizing a subnormal must also work when the other coordinate sets a larger, normal scale.
        let tiny = f64::from_bits(1);
        let y = [Complex::new(tiny, 0.0); 2];
        let x = [Complex::new(tiny, 0.0), Complex::new(2.0 * f64::MIN_POSITIVE, 0.0)];
        let y = replicated_array(&session, &mesh, DataType::C128, &[2], &values_to_bytes(&y));
        let x = replicated_array(&session, &mesh, DataType::C128, &[2], &values_to_bytes(&x));
        let angles = y.atan2(&x)?.copy_to_host()?.elements::<Complex<f64>>()?;
        assert_eq!(angles.len(), 2);
        assert!((angles[0] - std::f64::consts::FRAC_PI_4).norm() < 1e-14, "{}", angles[0]);
        assert!((angles[1] - 2.0f64.powi(-53)).norm() < 1e-30, "{}", angles[1]);
        Ok(())
    }

    #[test]
    fn test_lower_real_atan2() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);

        // Subnormal coordinates keep their quadrant, and a subnormal beside a small normal coordinate keeps their
        // ratio. A zero beside a subnormal coordinate and ordinary coordinates give the native angles.
        let tiny = f32::from_bits(1);
        let y = [tiny, -tiny, tiny, f32::from_bits(1 << 22), 0.0, tiny, 1.0];
        let x = [tiny, tiny, -tiny, f32::from_bits(0x0380_0000), tiny, 0.0, -1.0];
        let y_array = replicated_array(&session, &mesh, DataType::F32, &[y.len()], &values_to_bytes(&y));
        let x_array = replicated_array(&session, &mesh, DataType::F32, &[x.len()], &values_to_bytes(&x));
        let angles = y_array.atan2(&x_array)?.copy_to_host()?.elements::<f32>()?;
        assert_eq!(angles.len(), y.len());
        for ((angle, y), x) in angles.into_iter().zip(y).zip(x) {
            let expected = f64::from(y).atan2(f64::from(x)) as f32;
            assert!(angle.to_bits().abs_diff(expected.to_bits()) <= 2, "atan2({y:e}, {x:e}) = {angle:e}");
        }

        let tiny = f64::from_bits(1);
        let y = [tiny, -tiny, f64::from_bits(1 << 51)];
        let x = [tiny, -tiny, f64::MIN_POSITIVE * 64.0];
        let y_array = replicated_array(&session, &mesh, DataType::F64, &[y.len()], &values_to_bytes(&y));
        let x_array = replicated_array(&session, &mesh, DataType::F64, &[x.len()], &values_to_bytes(&x));
        let angles = y_array.atan2(&x_array)?.copy_to_host()?.elements::<f64>()?;
        assert_eq!(angles.len(), y.len());
        for ((angle, y), x) in angles.into_iter().zip(y).zip(x) {
            // Scale both coordinates by an exact power of two so that the host reference sees normal values.
            let expected = (y * 2f64.powi(1000)).atan2(x * 2f64.powi(1000));
            assert!(angle.to_bits().abs_diff(expected.to_bits()) <= 2, "atan2({y:e}, {x:e}) = {angle:e}");
        }

        // BF16 coordinates widen to F32, where they are subnormal as well. The angle π/4 rounds to 0x3f49.
        let coordinates = replicated_array(&session, &mesh, DataType::BF16, &[2], &values_to_bytes(&[1u16, 0x007f]));
        assert_eq!(coordinates.atan2(&coordinates)?.copy_to_host_bytes()?, values_to_bytes(&[0x3f49u16, 0x3f49]));
        Ok(())
    }
}
