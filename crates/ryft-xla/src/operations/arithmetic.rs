use ryft_core::macros::check_count;
use ryft_core::{
    AbsOperation, AddOperation, ArrayType, ComparisonDirection, ConvertElementTypeOperation, DataType, DivOperation,
    MulOperation, NegOperation, Operation, PowOperation, RemOperation, RsqrtOperation, SaturatingSubOperation,
    SignOperation, SqrtOperation, SubOperation,
};
use ryft_mlir::dialects::stable_hlo;
use ryft_mlir::{
    Block, BlockRef, DetachedOp, Error as MlirError, LocationRef, Operation as MlirOperation, Value as MlirValue,
    ValueRef,
};

use crate::operations::comparisons::ComparisonDirectionLoweringExtension;
use crate::operations::{
    AccuracyLoweringExtension, broadcast_scalar_like, lower_subnormal_fraction, normalize_binary_elementwise_inputs,
};
use crate::{
    ArrayTypeLoweringExtension, Error, LowerableOperation, LoweringContext, LoweringError, ProgramLoweringOperation,
    ValueRefExtension,
};

impl LowerableOperation for SignOperation<ArrayType> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let input = validate_unary_arithmetic_input(input_values, input_types, output_types)?;
        let output_type = &output_types[0];
        if matches!(output_type.data_type(), DataType::I1 | DataType::U1) {
            return Ok(vec![input]);
        }

        if output_type.data_type().is_unsigned() {
            // Unsigned sign is zero at zero and one for every positive value.
            let one = lower_integer_splat_like(1, input, output_type, &mut context.block(), context.location())?;
            let sign = context.block().append_operation(stable_hlo::minimum(input, one, context.location())?)?;
            return Ok(vec![sign.result(0)?.as_ref()]);
        }

        // A backend that flushes subnormal inputs takes their sign as that of a zero. Their ratio to the smallest
        // normal magnitude is normal and has the same sign.
        let location = context.location();
        let block = &mut context.block();
        let input = match lower_subnormal_ratio(input, output_type, block, location)? {
            Some((subnormal, ratio)) => {
                block.append_operation(stable_hlo::select(subnormal, ratio, input, location)?)?.result(0)?.as_ref()
            }
            None => input,
        };

        lower_unary_arithmetic(context, input, output_type, fp6_arithmetic_carrier_data_type, stable_hlo::sign)
    }
}

impl LowerableOperation for NegOperation<ArrayType> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let input = validate_unary_arithmetic_input(input_values, input_types, output_types)?;
        let output_type = &output_types[0];
        if matches!(output_type.data_type(), DataType::I1 | DataType::U1) {
            return Ok(vec![input]);
        }
        lower_unary_arithmetic(context, input, output_type, fp6_arithmetic_carrier_data_type, stable_hlo::negate)
    }
}

impl LowerableOperation for AbsOperation<ArrayType> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let input = validate_unary_arithmetic_input(input_values, input_types, output_types)?;
        let location = context.location();
        let block = &mut context.block();

        // The upper exponent is half the largest normal exponent, rounded down. The scale exponent is half the
        // distance from the smallest subnormal exponent to zero, rounded up.
        let (upper_exponent, scale_exponent) = match input_types[0].data_type() {
            DataType::C64 => (63, 75),
            DataType::C128 => (511, 537),
            _ => return Ok(vec![block.append_operation(stable_hlo::abs(input, location)?)?.result(0)?.as_ref()]),
        };
        let real = block.append_operation(stable_hlo::real(input, location)?)?.result(0)?.as_ref();
        let imaginary = block.append_operation(stable_hlo::imag(input, location)?)?.result(0)?.as_ref();
        let real = block.append_operation(stable_hlo::abs(real, location)?)?.result(0)?.as_ref();
        let imaginary = block.append_operation(stable_hlo::abs(imaginary, location)?)?.result(0)?.as_ref();
        let largest = block.append_operation(stable_hlo::maximum(real, imaginary, location)?)?.result(0)?.as_ref();

        // Compute hypot by scaling both components by an exact power of two before squaring. Below 2^upper_exponent
        // two squares can be added without overflow. The scale exponent puts even the smallest subnormal into range
        // for squaring. Between the two thresholds neither component needs scaling.
        let output_type = &output_types[0];
        let scalar_type = ArrayType::scalar(output_type.data_type());
        let mut splat = |value| -> Result<ValueRef<'b, 'c, 't>, Error> {
            let scalar = scalar_type.lower_f64_splat(value, block, location)?;
            broadcast_scalar_like(scalar, largest, output_type, block, location)
        };
        let upper = splat(2f64.powi(upper_exponent))?;
        let lower = splat(2f64.powi(upper_exponent - scale_exponent))?;
        let up = splat(2f64.powi(scale_exponent))?;
        let down = splat(2f64.powi(-scale_exponent))?;
        let one = splat(1.0)?;
        let infinity = splat(f64::INFINITY)?;
        let large = ComparisonDirection::GreaterThanOrEqual.lower_comparison(largest, upper, block, location)?;
        let small = ComparisonDirection::LessThanOrEqual.lower_comparison(largest, lower, block, location)?;

        // Select the scaled components before squaring them. Selecting a scale factor instead lets XLA reassociate
        // (component * scale)^2 into component^2 * scale^2 when the component is constant.
        let mut scaled_square = |component| -> Result<ValueRef<'b, 'c, 't>, Error> {
            let smaller = block.append_operation(stable_hlo::multiply(component, down, location)?)?.result(0)?.as_ref();
            let larger = block.append_operation(stable_hlo::multiply(component, up, location)?)?.result(0)?.as_ref();
            let scaled =
                block.append_operation(stable_hlo::select(small, larger, component, location)?)?.result(0)?.as_ref();
            let scaled =
                block.append_operation(stable_hlo::select(large, smaller, scaled, location)?)?.result(0)?.as_ref();
            Ok(block.append_operation(stable_hlo::multiply(scaled, scaled, location)?)?.result(0)?.as_ref())
        };
        let real_squared = scaled_square(real)?;
        let imaginary_squared = scaled_square(imaginary)?;
        let sum = block
            .append_operation(stable_hlo::add(real_squared, imaginary_squared, location)?)?
            .result(0)?
            .as_ref();
        let norm = block
            .append_operation(stable_hlo::sqrt(sum, stable_hlo::Accuracy::Default, location)?)?
            .result(0)?
            .as_ref();
        let inverse_scale =
            block.append_operation(stable_hlo::select(small, down, one, location)?)?.result(0)?.as_ref();
        let inverse_scale =
            block.append_operation(stable_hlo::select(large, up, inverse_scale, location)?)?.result(0)?.as_ref();
        let norm = block.append_operation(stable_hlo::multiply(norm, inverse_scale, location)?)?.result(0)?.as_ref();

        // An infinite component determines the magnitude even when its companion is NaN.
        let real_infinite = ComparisonDirection::Equal.lower_comparison(real, infinity, block, location)?;
        let imaginary_infinite = ComparisonDirection::Equal.lower_comparison(imaginary, infinity, block, location)?;
        let infinite = block
            .append_operation(stable_hlo::or(real_infinite, imaginary_infinite, location)?)?
            .result(0)?
            .as_ref();
        let result = block.append_operation(stable_hlo::select(infinite, infinity, norm, location)?)?;
        Ok(vec![result.result(0)?.as_ref()])
    }
}

impl LowerableOperation for AddOperation<ArrayType> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let [left, right] = normalize_arithmetic_inputs(context, input_values, input_types, output_types)?;
        let result = context.block().append_operation(stable_hlo::add(left, right, context.location())?)?;
        Ok(vec![lower_arithmetic_output(context, result.result(0)?.as_ref(), &output_types[0])?])
    }
}

impl LowerableOperation for SubOperation<ArrayType> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let [left, right] = normalize_arithmetic_inputs(context, input_values, input_types, output_types)?;
        let result = context.block().append_operation(stable_hlo::subtract(left, right, context.location())?)?;
        Ok(vec![lower_arithmetic_output(context, result.result(0)?.as_ref(), &output_types[0])?])
    }
}

impl LowerableOperation for SaturatingSubOperation<ArrayType> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let [left, right] = normalize_arithmetic_inputs(context, input_values, input_types, output_types)?;
        let data_type = output_types[0].data_type();
        if data_type.is_unsigned() {
            // Clamping the subtrahend first avoids unsigned wraparound, including for `U64`.
            let right = context.block().append_operation(stable_hlo::minimum(left, right, context.location())?)?;
            let difference = context.block().append_operation(stable_hlo::subtract(
                left,
                right.result(0)?.as_ref(),
                context.location(),
            )?)?;
            return Ok(vec![lower_arithmetic_output(context, difference.result(0)?.as_ref(), &output_types[0])?]);
        }

        if !data_type.is_signed() {
            return Err(Error::Lowering(LoweringError::UnsupportedDataType {
                data_type,
                context: format!("`{}` operation", self.name()),
            }));
        }

        let carrier_type = output_types[0].clone().with_data_type(arithmetic_carrier_data_type(data_type));
        let width = data_type.bit_width();
        let block = &mut context.block();
        let location = context.location();
        let minimum = lower_integer_splat_like(i64::MIN >> (64 - width), left, &carrier_type, block, location)?;
        let maximum = lower_integer_splat_like(i64::MAX >> (64 - width), left, &carrier_type, block, location)?;
        let zero = lower_integer_splat_like(0, left, &carrier_type, block, location)?;

        // Clamp the minuend to `[MIN + max(right, 0), MAX + min(right, 0)]` before subtracting. Each bound addition
        // stays in range, and the final difference cannot overflow. This also avoids assumptions about intermediate
        // wrapping in native sub-byte arithmetic, while `I64` needs no wider representation.
        let positive = block.append_operation(stable_hlo::maximum(right, zero, location)?)?;
        let negative = block.append_operation(stable_hlo::minimum(right, zero, location)?)?;
        let lower = block.append_operation(stable_hlo::add(minimum, positive.result(0)?.as_ref(), location)?)?;
        let upper = block.append_operation(stable_hlo::add(maximum, negative.result(0)?.as_ref(), location)?)?;

        // Both extrema retain the bounded tensor type. StableHLO's inferred clamp result drops its bounds.
        let clamped = block.append_operation(stable_hlo::maximum(left, lower.result(0)?.as_ref(), location)?)?;
        let clamped = block.append_operation(stable_hlo::minimum(
            clamped.result(0)?.as_ref(),
            upper.result(0)?.as_ref(),
            location,
        )?)?;
        let difference = block.append_operation(stable_hlo::subtract(clamped.result(0)?.as_ref(), right, location)?)?;

        Ok(vec![lower_arithmetic_output(context, difference.result(0)?.as_ref(), &output_types[0])?])
    }
}

impl LowerableOperation for MulOperation<ArrayType> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let [left, right] = normalize_arithmetic_inputs(context, input_values, input_types, output_types)?;
        let result = context.block().append_operation(stable_hlo::multiply(left, right, context.location())?)?;
        Ok(vec![lower_arithmetic_output(context, result.result(0)?.as_ref(), &output_types[0])?])
    }
}

impl LowerableOperation for DivOperation<ArrayType> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let [left, right] = normalize_arithmetic_inputs(context, input_values, input_types, output_types)?;
        let output_type = &output_types[0];
        let result = if output_type.data_type().is_integer() {
            IntegerDivisionResult::Quotient.lower(left, right, output_type, &mut context.block(), context.location())?
        } else {
            let result = context.block().append_operation(stable_hlo::divide(left, right, context.location())?)?;
            result.result(0)?.as_ref()
        };
        Ok(vec![lower_arithmetic_output(context, result, output_type)?])
    }
}

impl LowerableOperation for RemOperation<ArrayType> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let [left, right] = normalize_arithmetic_inputs(context, input_values, input_types, output_types)?;
        let output_type = &output_types[0];
        let result = if output_type.data_type().is_integer() {
            IntegerDivisionResult::Remainder.lower(
                left,
                right,
                output_type,
                &mut context.block(),
                context.location(),
            )?
        } else {
            let result = context.block().append_operation(stable_hlo::remainder(left, right, context.location())?)?;
            result.result(0)?.as_ref()
        };
        Ok(vec![lower_arithmetic_output(context, result, output_type)?])
    }
}

impl LowerableOperation for PowOperation<ArrayType> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let [left, right] = normalize_arithmetic_inputs(context, input_values, input_types, output_types)?;
        let result = context.block().append_operation(stable_hlo::power(left, right, context.location())?)?;
        Ok(vec![lower_arithmetic_output(context, result.result(0)?.as_ref(), &output_types[0])?])
    }
}

impl LowerableOperation for SqrtOperation<ArrayType> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let input = validate_unary_arithmetic_input(input_values, input_types, output_types)?;
        lower_square_root(context, input, &output_types[0], false, |input, location| {
            stable_hlo::sqrt(input, self.accuracy().lower(), location)
        })
    }
}

impl LowerableOperation for RsqrtOperation<ArrayType> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let input = validate_unary_arithmetic_input(input_values, input_types, output_types)?;
        lower_square_root(context, input, &output_types[0], true, |input, location| {
            stable_hlo::rsqrt(input, self.accuracy().lower(), location)
        })
    }
}

/// Result of integer division with the exceptional values specified by the core array operations.
enum IntegerDivisionResult {
    Quotient,
    Remainder,
}

impl IntegerDivisionResult {
    /// Lowers a quotient or remainder of normalized integer arrays, including division by zero and signed overflow.
    fn lower<'b, 'c: 'b, 't: 'c>(
        self,
        dividend: ValueRef<'b, 'c, 't>,
        divisor: ValueRef<'b, 'c, 't>,
        output_type: &ArrayType,
        block: &mut BlockRef<'b, 'c, 't>,
        location: LocationRef<'c, 't>,
    ) -> Result<ValueRef<'b, 'c, 't>, Error> {
        let carrier_type = output_type.clone().with_data_type(arithmetic_carrier_data_type(output_type.data_type()));
        let zero = lower_integer_splat_like(0, divisor, &carrier_type, block, location)?;
        let one = lower_integer_splat_like(1, divisor, &carrier_type, block, location)?;
        let by_zero = ComparisonDirection::Equal.lower_comparison(divisor, zero, block, location)?;

        // StableHLO leaves integer division by zero and signed overflow implementation-defined. Substitute a safe
        // divisor before the instruction so even a backend that traps on those inputs only sees valid divisions.
        let all_ones = block.append_operation(stable_hlo::not(zero, location)?)?.result(0)?.as_ref();
        let mut exceptional = by_zero;
        let mut fallback = match self {
            Self::Quotient => all_ones,
            Self::Remainder => dividend,
        };

        if output_type.data_type().is_signed() {
            // Handling every divisor of -1 also covers MIN / -1. Modular negation returns MIN in that case.
            let by_negative_one = ComparisonDirection::Equal.lower_comparison(divisor, all_ones, block, location)?;
            exceptional =
                block.append_operation(stable_hlo::or(by_zero, by_negative_one, location)?)?.result(0)?.as_ref();
            let negative_one_result = match self {
                Self::Quotient => block.append_operation(stable_hlo::negate(dividend, location)?)?.result(0)?.as_ref(),
                Self::Remainder => zero,
            };
            fallback = block
                .append_operation(stable_hlo::select(by_zero, fallback, negative_one_result, location)?)?
                .result(0)?
                .as_ref();
        }

        let safe_divisor = block
            .append_operation(stable_hlo::select(exceptional, one, divisor, location)?)?
            .result(0)?
            .as_ref();

        let result = match self {
            Self::Quotient => {
                block.append_operation(stable_hlo::divide(dividend, safe_divisor, location)?)?.result(0)?.as_ref()
            }
            Self::Remainder => block
                .append_operation(stable_hlo::remainder(dividend, safe_divisor, location)?)?
                .result(0)?
                .as_ref(),
        };

        Ok(block
            .append_operation(stable_hlo::select(exceptional, fallback, result, location)?)?
            .result(0)?
            .as_ref())
    }
}

/// Returns the carrier for sign, negation and extrema. XLA's CPU backend needs an `F32` input for these operations on
/// `FP6`, which widens to `F32` exactly.
pub(super) fn fp6_arithmetic_carrier_data_type(data_type: DataType) -> DataType {
    match data_type {
        DataType::F6E2M3FN | DataType::F6E3M2FN => DataType::F32,
        _ => data_type,
    }
}

/// Returns the StableHLO element type used for arithmetic on a logical Ryft data type.
pub(super) fn arithmetic_carrier_data_type(data_type: DataType) -> DataType {
    match data_type {
        DataType::I1 => DataType::I8,
        DataType::U1 => DataType::U8,
        DataType::BF16 => {
            // An explicit conversion back to `BF16` preserves its rounding before a fused `F32` consumer.
            DataType::F32
        }
        DataType::F8E8M0FNU => {
            // The smallest exponent-only value is 2^-127, which can flush to zero during `F32` arithmetic.
            DataType::F64
        }
        _ => fp6_arithmetic_carrier_data_type(data_type),
    }
}

/// Returns the operand of a unary arithmetic operation after checking its signature.
pub(super) fn validate_unary_arithmetic_input<'b, 'c: 'b, 't: 'c>(
    input_values: &[ValueRef<'b, 'c, 't>],
    input_types: &[ArrayType],
    output_types: &[ArrayType],
) -> Result<ValueRef<'b, 'c, 't>, Error> {
    check_count!("input", input_values, 1, ProgramError);
    check_count!("input", input_types, 1, ProgramError);
    check_count!("output", output_types, 1, ProgramError);
    Ok(input_values[0])
}

/// Emits a unary operation at its arithmetic precision and rounds its result back to the declared data type.
pub(super) fn lower_unary_arithmetic<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation, M: DetachedOp<'b, 'c, 't>>(
    context: &mut LoweringContext<'b, 'c, 't, O>,
    input: ValueRef<'b, 'c, 't>,
    output_type: &ArrayType,
    carrier: fn(DataType) -> DataType,
    operation: impl FnOnce(ValueRef<'b, 'c, 't>, LocationRef<'c, 't>) -> Result<M, MlirError>,
) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
    let data_type = output_type.data_type();
    let carrier = carrier(data_type);
    let location = context.location();
    if data_type == carrier {
        let result = context.block().append_operation(operation(input, location)?)?;
        return Ok(vec![result.result(0)?.as_ref()]);
    }
    let carrier_type = output_type.clone().with_data_type(carrier);
    let converted = ConvertElementTypeOperation::new(carrier, false).lower(
        context,
        &[input],
        std::slice::from_ref(output_type),
        std::slice::from_ref(&carrier_type),
    )?;
    let result = context.block().append_operation(operation(converted[0], location)?)?;
    ConvertElementTypeOperation::new(data_type, false).lower(
        context,
        &[result.result(0)?.as_ref()],
        &[carrier_type],
        std::slice::from_ref(output_type),
    )
}

/// Splats an integer to the logical shape of an already normalized input.
pub(super) fn lower_integer_splat_like<'b, 'c: 'b, 't: 'c>(
    value: i64,
    input: ValueRef<'b, 'c, 't>,
    carrier_type: &ArrayType,
    block: &mut BlockRef<'b, 'c, 't>,
    location: LocationRef<'c, 't>,
) -> Result<ValueRef<'b, 'c, 't>, Error> {
    if carrier_type.static_shape().is_some() {
        return carrier_type.lower_i64_splat(value, block, location);
    }
    let scalar = ArrayType::scalar(carrier_type.data_type()).lower_i64_splat(value, block, location)?;
    broadcast_scalar_like(scalar, input, carrier_type, block, location)
}

/// Splats a real value to the logical shape of an exemplar of the same type, retaining bounded dynamic dimensions.
pub(super) fn lower_float_splat_like<'b, 'c: 'b, 't: 'c>(
    value: f64,
    exemplar: ValueRef<'b, 'c, 't>,
    exemplar_type: &ArrayType,
    block: &mut BlockRef<'b, 'c, 't>,
    location: LocationRef<'c, 't>,
) -> Result<ValueRef<'b, 'c, 't>, Error> {
    if exemplar_type.static_shape().is_some() {
        return exemplar_type.lower_f64_splat(value, block, location);
    }
    let scalar = ArrayType::scalar(exemplar_type.data_type()).lower_f64_splat(value, block, location)?;
    broadcast_scalar_like(scalar, exemplar, exemplar_type, block, location)
}

/// Classifies the non-zero subnormal elements of a real floating-point `input` and decodes them as exact ratios to the
/// smallest normal magnitude. A backend can flush subnormal inputs to zero (e.g., XLA's CPU backend), so the predicate
/// uses only integer operations on the encoding of the input, and the ratios come from arithmetic on normal values
/// that are built from that encoding. Returns the predicate and the ratios, which are meaningful only where the
/// predicate holds, or `None` for data types without such elements. Narrower floating-point types evaluate in carriers
/// in which all of their values are normal.
pub(super) fn lower_subnormal_ratio<'b, 'c: 'b, 't: 'c>(
    input: ValueRef<'b, 'c, 't>,
    input_type: &ArrayType,
    block: &mut BlockRef<'b, 'c, 't>,
    location: LocationRef<'c, 't>,
) -> Result<Option<(ValueRef<'b, 'c, 't>, ValueRef<'b, 'c, 't>)>, Error> {
    let (bits_data_type, magnitude_mask, fraction_bits) = match input_type.data_type() {
        DataType::BF16 => (DataType::U16, 0x7fff, 7),
        DataType::F32 => (DataType::U32, 0x7fff_ffff, 23),
        DataType::F64 => (DataType::U64, i64::MAX, 52),
        _ => return Ok(None),
    };

    let bits_type = input_type.clone().with_data_type(bits_data_type);
    let bits_tensor = bits_type.lower(block.context(), location)?;
    let float_tensor = input_type.lower(block.context(), location)?;
    let one = lower_float_splat_like(1.0, input, input_type, block, location)?;

    let mut bits = |value| -> Result<ValueRef<'b, 'c, 't>, Error> {
        Ok(block
            .append_operation(stable_hlo::bitcast_convert(value, bits_tensor, location)?)?
            .result(0)?
            .as_ref())
    };

    let input_bits = bits(input)?;
    let one_bits = bits(one)?;

    // Subtracting one wraps a zero magnitude past the encodings of the non-zero subnormal magnitudes, which count
    // from one up to the fraction mask.
    let magnitude_mask = lower_integer_splat_like(magnitude_mask, input_bits, &bits_type, block, location)?;
    let unit = lower_integer_splat_like(1, input_bits, &bits_type, block, location)?;
    let subnormal_count = lower_integer_splat_like((1 << fraction_bits) - 1, input_bits, &bits_type, block, location)?;
    let magnitude_bits =
        block.append_operation(stable_hlo::and(input_bits, magnitude_mask, location)?)?.result(0)?.as_ref();
    let offset = block.append_operation(stable_hlo::subtract(magnitude_bits, unit, location)?)?.result(0)?.as_ref();
    let subnormal = ComparisonDirection::LessThan.lower_comparison(offset, subnormal_count, block, location)?;
    let ratio = lower_subnormal_fraction(input_bits, one_bits, one, float_tensor, block, location)?;
    Ok(Some((subnormal, ratio)))
}

/// Promotes the inputs to the arithmetic carrier and broadcasts them to the result shape. Promotion from an integer to
/// a floating-point type uses the same rounding as an explicit conversion of the element type.
fn normalize_arithmetic_inputs<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
    context: &mut LoweringContext<'b, 'c, 't, O>,
    input_values: &[ValueRef<'b, 'c, 't>],
    input_types: &[ArrayType],
    output_types: &[ArrayType],
) -> Result<[ValueRef<'b, 'c, 't>; 2], Error> {
    check_count!("input", input_values, 2, ProgramError);
    check_count!("input", input_types, 2, ProgramError);
    check_count!("output", output_types, 1, ProgramError);

    let promoted = output_types[0].data_type();
    let output_type = output_types[0].clone().with_data_type(arithmetic_carrier_data_type(promoted));
    let mut inputs = [input_values[0], input_values[1]];
    for (input, input_type) in inputs.iter_mut().zip(input_types) {
        if input_type.data_type().is_integer() && promoted.is_floating_point() {
            // Round to the promoted type before widening. An integer halfway between two `BF16` values must already
            // have its `BF16` value when the `F32` arithmetic consumes it.
            *input = ConvertElementTypeOperation::new(promoted, false).lower(
                context,
                &[*input],
                std::slice::from_ref(input_type),
                &[input_type.clone().with_data_type(promoted)],
            )?[0];
        } else if input_type.data_type() == DataType::I1 {
            *input = input.widen_i1_to_i8(&mut context.block(), context.location())?;
        }
    }

    normalize_binary_elementwise_inputs(
        &inputs,
        input_types,
        &[output_type],
        &mut context.block(),
        context.mlir_context(),
        context.location(),
    )
}

/// Rounds a floating-point carrier to the declared result type or restores wrapping one-bit arithmetic by retaining the
/// low bit before converting to the predicate carrier. The compiled conversion saturates finite-only `FP6` overflow and
/// maps an unrepresentable NaN to the positive maximum. Exponent-only conversion maps zero to NaN.
fn lower_arithmetic_output<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
    context: &mut LoweringContext<'b, 'c, 't, O>,
    output: ValueRef<'b, 'c, 't>,
    output_type: &ArrayType,
) -> Result<ValueRef<'b, 'c, 't>, Error> {
    let data_type = output_type.data_type();
    let carrier = arithmetic_carrier_data_type(data_type);
    if carrier == data_type {
        return Ok(output);
    }
    if data_type.is_floating_point() {
        let narrowed = ConvertElementTypeOperation::new(data_type, false).lower(
            context,
            &[output],
            &[output_type.clone().with_data_type(carrier)],
            std::slice::from_ref(output_type),
        )?;
        return Ok(narrowed[0]);
    }

    // A direct conversion from an integer to a predicate tests non-zero, which would incorrectly turn an even sum
    // into one.
    let carrier_type = output_type.clone().with_data_type(carrier);
    let one = lower_integer_splat_like(1, output, &carrier_type, &mut context.block(), context.location())?;
    let masked = context.block().append_operation(stable_hlo::and(output, one, context.location())?)?;

    let narrowed = context.block().append_operation(stable_hlo::convert(
        masked.result(0)?.as_ref(),
        output_type.lower(context.mlir_context(), context.location())?,
        context.location(),
    )?)?;

    Ok(narrowed.result(0)?.as_ref())
}

/// Lowers a square root, or a reciprocal square root when `reciprocal` is set, through the provided constructor of
/// its StableHLO operation. A backend that flushes subnormal inputs takes their root as that of a zero, although the
/// exact root is normal. For those inputs the operation applies to their exact ratio to the smallest normal magnitude,
/// and the result is multiplied by the same root of that magnitude (i.e., its square root or its reciprocal square
/// root), which is an exact power of two.
fn lower_square_root<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation, M: DetachedOp<'b, 'c, 't>>(
    context: &mut LoweringContext<'b, 'c, 't, O>,
    input: ValueRef<'b, 'c, 't>,
    output_type: &ArrayType,
    reciprocal: bool,
    operation: impl FnOnce(ValueRef<'b, 'c, 't>, LocationRef<'c, 't>) -> Result<M, MlirError>,
) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
    let location = context.location();
    let Some((subnormal, ratio)) = lower_subnormal_ratio(input, output_type, &mut context.block(), location)? else {
        return lower_unary_arithmetic(context, input, output_type, arithmetic_carrier_data_type, operation);
    };
    let argument = context
        .block()
        .append_operation(stable_hlo::select(subnormal, ratio, input, location)?)?
        .result(0)?
        .as_ref();
    let root = lower_unary_arithmetic(context, argument, output_type, arithmetic_carrier_data_type, operation)?[0];

    // The smallest normal magnitude is 2^-126 for `BF16` and `F32` and 2^-1022 for `F64`.
    let exponent = if output_type.data_type() == DataType::F64 { 511 } else { 63 };
    let scale = 2f64.powi(if reciprocal { exponent } else { -exponent });
    let block = &mut context.block();
    let scale = lower_float_splat_like(scale, input, output_type, block, location)?;
    let scaled = block.append_operation(stable_hlo::multiply(root, scale, location)?)?.result(0)?.as_ref();
    Ok(vec![block.append_operation(stable_hlo::select(subnormal, scaled, root, location)?)?.result(0)?.as_ref()])
}

#[cfg(test)]
mod tests {
    use indoc::indoc;
    use num_complex::Complex;
    use pretty_assertions::assert_eq;

    use ryft_core::{
        Abs, Accuracy, Add, ArrayOperation, ConvertElementType, DIV_OPERATION_NAME, Div, Instruction, MeshAxisType,
        Mul, Neg, Placeholder, Placement, Pow, ProgramError, Rem, Rsqrt, SATURATING_SUB_OPERATION_NAME, SaturatingSub,
        Shape, Sharding, Sign, Sqrt, Sub, Tolerance, TypeError, Typed, ZeroOperation, differentiate_at,
    };

    use crate::lowering::tests::{
        MixedValue, ProgramBuilder, dynamic_dimension, execute_mixed_program, lowered_binary_module,
        lowered_unary_module, unproject_plain_program,
    };
    use crate::sessions::tests::{domain_mesh, two_device_mesh};
    use crate::tests::{cpu_client, execution_client, replicated_array, values_to_bytes};
    use crate::{
        Array, ArrayConstant, CompilationOptions, CompiledFunction, LoweringOptions, ProgramLoweringExtension, Session,
    };

    use super::*;

    /// Executes saturating subtraction in the requested data types, broadcasting a single right-hand side value as a
    /// scalar. The executable accepts and returns `I64` values so sub-byte arrays stay on device. For `U64`, negative
    /// `I64` values encode the unsigned value with the same bits.
    fn execute_saturating_sub(
        session: &Session,
        data_types: [DataType; 2],
        left: &[i64],
        right: &[i64],
    ) -> Result<Vec<i64>, Error> {
        let mesh = domain_mesh(session.client(), "x", 1);
        let left = replicated_array(session, &mesh, DataType::I64, &[left.len()], &values_to_bytes(left));
        let right_shape = if right.len() == 1 { vec![] } else { vec![right.len()] };
        let right = replicated_array(session, &mesh, DataType::I64, &right_shape, &values_to_bytes(right));
        let compiled = CompiledFunction::<(ArrayType, ArrayType), ArrayType>::compile(
            |_, _, (left, right)| {
                let left = left.convert_element_type(data_types[0])?;
                let right = right.convert_element_type(data_types[1])?;
                Ok(left.saturating_sub(&right)?.convert_element_type(DataType::I64)?)
            },
            Vec::new(),
            (left.r#type().into_owned(), right.r#type().into_owned()),
            session,
            CompilationOptions::new(mesh),
        )?;
        Ok(compiled.executable().execute(session, (left, right))?.copy_to_host()?.elements::<i64>()?)
    }

    #[test]
    fn test_sign_operation_lower() -> Result<(), Error> {
        assert_eq!(
            lowered_unary_module(ArrayOperation::Sign(SignOperation::new()), DataType::F16, vec![4])?,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<4xf16>) -> tensor<4xf16> {
                    %0 = stablehlo.sign %arg0 : tensor<4xf16>
                    return %0 : tensor<4xf16>
                  }
                }
            "},
        );
        Ok(())
    }

    #[test]
    fn test_sign_operation_lower_one_bit() -> Result<(), Error> {
        for data_type in [DataType::I1, DataType::U1] {
            assert_eq!(
                lowered_unary_module(ArrayOperation::Sign(SignOperation::new()), data_type, vec![4])?,
                indoc! {"
                    module {
                      func.func @main(%arg0: tensor<4xi1>) -> tensor<4xi1> {
                        return %arg0 : tensor<4xi1>
                      }
                    }
                "},
            );
        }
        Ok(())
    }

    #[test]
    fn test_sign_operation_lower_unsigned() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let narrow = replicated_array(&session, &mesh, DataType::U2, &[3], &[0, 1, 3]);
        assert_eq!(narrow.sign()?.copy_to_host_bytes()?, [0, 1, 1]);
        let input = replicated_array(&session, &mesh, DataType::U64, &[3], &values_to_bytes(&[0u64, 1, u64::MAX]));
        assert_eq!(input.sign()?.copy_to_host()?.elements::<u64>()?, [0, 1, 1]);
        Ok(())
    }

    #[test]
    fn test_sign_operation_lower_complex_differentiation() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let point = Complex::new(0.0f32, 2.0);
        let zero = Complex::new(0.0, 0.0);
        let input = replicated_array(&session, &mesh, DataType::C64, &[2], &values_to_bytes(&[point, zero]));
        let directions = [Complex::new(1.0f32, 2.0); 2];
        let tangent = replicated_array(&session, &mesh, DataType::C64, &[2], &values_to_bytes(&directions));

        // The compiled JVP keeps the component of the direction that is tangent to the unit circle, scaled by the
        // inverse magnitude of the input, and vanishes at the origin.
        let (_, result) = differentiate_at(input).jvp(tangent, |z| z.sign())?;
        assert_eq!(result.copy_to_host()?.elements::<Complex<f32>>()?, [Complex::new(0.5, 0.0), zero]);
        Ok(())
    }

    #[test]
    fn test_neg_operation_lower() -> Result<(), Error> {
        assert_eq!(
            lowered_unary_module(ArrayOperation::Neg(NegOperation::new()), DataType::F32, vec![4])?,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
                    %0 = stablehlo.negate %arg0 : tensor<4xf32>
                    return %0 : tensor<4xf32>
                  }
                }
            "},
        );
        Ok(())
    }

    #[test]
    fn test_neg_operation_lower_one_bit() -> Result<(), Error> {
        for data_type in [DataType::I1, DataType::U1] {
            assert_eq!(
                lowered_unary_module(ArrayOperation::Neg(NegOperation::new()), data_type, vec![4])?,
                indoc! {"
                    module {
                      func.func @main(%arg0: tensor<4xi1>) -> tensor<4xi1> {
                        return %arg0 : tensor<4xi1>
                      }
                    }
                "},
            );
        }
        Ok(())
    }

    #[test]
    fn test_abs_operation_lower() -> Result<(), Error> {
        assert_eq!(
            lowered_unary_module(ArrayOperation::Abs(AbsOperation::new()), DataType::F32, vec![4])?,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
                    %0 = stablehlo.abs %arg0 : tensor<4xf32>
                    return %0 : tensor<4xf32>
                  }
                }
            "},
        );
        Ok(())
    }

    #[test]
    fn test_abs_operation_lower_complex() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);

        // Each 3-4-5 triangle has an exactly representable magnitude. Squaring its components directly would
        // overflow for the large triangle and underflow for the small one.
        let large = 2f32.powi(100);
        let small = 2f32.powi(-100);
        let values = [
            Complex::new(-3.0 * large, 4.0 * large),
            Complex::new(3.0 * small, -4.0 * small),
            Complex::new(0.7477363, 0.63371176),
            Complex::new(-0.0, -0.0),
        ];
        let input = replicated_array(&session, &mesh, DataType::C64, &[values.len()], &values_to_bytes(&values));
        let magnitudes = input.abs()?.copy_to_host()?.elements::<f32>()?;
        assert_eq!(magnitudes.len(), values.len());
        assert_eq!(magnitudes[..2], [5.0 * large, 5.0 * small]);
        // Computing max * sqrt(1 + (min / max)^2) loses two ulps on this ordinary finite input.
        let rounded = f64::from(values[2].re).hypot(f64::from(values[2].im)) as f32;
        assert!(magnitudes[2].to_bits().abs_diff(rounded.to_bits()) <= 1, "{}", magnitudes[2]);
        assert_eq!(magnitudes[3].to_bits(), 0);

        // A NaN component propagates unless the other component is infinite, in either order.
        let large = 2f64.powi(800);
        let small = 2f64.powi(-900);
        let values = [
            Complex::new(3.0 * large, 4.0 * large),
            Complex::new(3.0 * small, 4.0 * small),
            Complex::new(f64::NEG_INFINITY, f64::NAN),
            Complex::new(f64::NAN, f64::INFINITY),
            Complex::new(1.0, f64::NAN),
        ];
        let input = replicated_array(&session, &mesh, DataType::C128, &[values.len()], &values_to_bytes(&values));
        let magnitudes = input.abs()?.copy_to_host()?.elements::<f64>()?;
        assert_eq!(magnitudes.len(), values.len());
        assert_eq!(magnitudes[..4], [5.0 * large, 5.0 * small, f64::INFINITY, f64::INFINITY]);
        assert!(magnitudes[4].is_nan());
        Ok(())
    }

    #[test]
    fn test_abs_operation_lower_differentiation_at_zero() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);

        // The compiled real JVP takes the right derivative at the origin.
        let primal = replicated_array(&session, &mesh, DataType::F32, &[], &values_to_bytes(&[0f32]));
        let tangent = replicated_array(&session, &mesh, DataType::F32, &[], &values_to_bytes(&[3f32]));
        let (value, tangent) = differentiate_at(primal).jvp(tangent, |input| input.abs())?;
        assert_eq!(value.copy_to_host()?.elements::<f32>()?, [0f32]);
        assert_eq!(tangent.copy_to_host()?.elements::<f32>()?, [3f32]);

        // The complex rule yields a zero tangent at the origin.
        let primal =
            replicated_array(&session, &mesh, DataType::C64, &[], &values_to_bytes(&[Complex::new(0f32, 0.0)]));
        let tangent =
            replicated_array(&session, &mesh, DataType::C64, &[], &values_to_bytes(&[Complex::new(1f32, 2.0)]));
        let (value, tangent) = differentiate_at(primal).jvp(tangent, |input| input.abs())?;
        assert_eq!(value.copy_to_host()?.elements::<f32>()?, [0f32]);
        assert_eq!(tangent.copy_to_host()?.elements::<f32>()?, [0f32]);
        Ok(())
    }

    #[test]
    fn test_add_operation_lower() -> Result<(), Error> {
        assert_eq!(
            lowered_binary_module(AddOperation::new(), [(DataType::F32, &[4]); 2])?,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>) -> tensor<4xf32> {
                    %0 = stablehlo.add %arg0, %arg1 : tensor<4xf32>
                    return %0 : tensor<4xf32>
                  }
                }
            "},
        );
        Ok(())
    }

    #[test]
    fn test_sub_operation_lower() -> Result<(), Error> {
        assert_eq!(
            lowered_binary_module(SubOperation::new(), [(DataType::F32, &[4]); 2])?,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>) -> tensor<4xf32> {
                    %0 = stablehlo.subtract %arg0, %arg1 : tensor<4xf32>
                    return %0 : tensor<4xf32>
                  }
                }
            "},
        );
        Ok(())
    }

    #[test]
    fn test_saturating_sub_operation_lower() -> Result<(), Error> {
        assert_eq!(
            lowered_binary_module(SaturatingSubOperation::new(), [(DataType::U8, &[2]), (DataType::U8, &[])])?,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<2xui8>, %arg1: tensor<ui8>) -> tensor<2xui8> {
                    %0 = stablehlo.broadcast_in_dim %arg1, dims = [] : (tensor<ui8>) -> tensor<2xui8>
                    %1 = stablehlo.minimum %arg0, %0 : tensor<2xui8>
                    %2 = stablehlo.subtract %arg0, %1 : tensor<2xui8>
                    return %2 : tensor<2xui8>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_saturating_sub_operation_lower_signed_limits() -> Result<(), Error> {
        let session = Session::builder().client(execution_client()).build()?;
        for data_type in
            [DataType::I1, DataType::I2, DataType::I4, DataType::I8, DataType::I16, DataType::I32, DataType::I64]
        {
            let width = data_type.bit_width();
            let minimum = i64::MIN >> (64 - width);
            let maximum = i64::MAX >> (64 - width);
            let left = [minimum, maximum, minimum, maximum, 0, minimum, 0];
            let right = [maximum, minimum, minimum, maximum, minimum, 0, maximum];
            let expected = [minimum, maximum, 0, 0, maximum, minimum, -maximum];
            assert_eq!(execute_saturating_sub(&session, [data_type; 2], &left, &right)?, expected, "{data_type}");
        }
        Ok(())
    }

    #[test]
    fn test_saturating_sub_operation_lower_unsigned_limits() -> Result<(), Error> {
        let session = Session::builder().client(execution_client()).build()?;
        for data_type in
            [DataType::U1, DataType::U2, DataType::U4, DataType::U8, DataType::U16, DataType::U32, DataType::U64]
        {
            let maximum = (u64::MAX >> (64 - data_type.bit_width())) as i64;
            let left = [0, maximum, maximum, 0, maximum];
            let right = [maximum, 0, maximum, 0, 1];
            assert_eq!(
                execute_saturating_sub(&session, [data_type; 2], &left, &right)?,
                [0, maximum, 0, 0, maximum - 1],
                "{data_type}",
            );
        }
        Ok(())
    }

    #[test]
    fn test_saturating_sub_operation_lower_promoted_data_type() -> Result<(), Error> {
        let session = Session::builder().client(execution_client()).build()?;
        assert_eq!(execute_saturating_sub(&session, [DataType::I8, DataType::U8], &[-128, 127], &[255])?, [-383, -128]);
        assert_eq!(execute_saturating_sub(&session, [DataType::I1, DataType::I8], &[-1, 0], &[1])?, [-2, -1]);
        assert_eq!(execute_saturating_sub(&session, [DataType::I1, DataType::I2], &[-1, 0], &[-1])?, [0, 1]);
        assert_eq!(execute_saturating_sub(&session, [DataType::I2, DataType::I4], &[-2, 1], &[-8])?, [6, 7]);
        Ok(())
    }

    #[test]
    fn test_saturating_sub_operation_lower_rejects_floating_point() -> Result<(), Error> {
        // Saturation is only defined for integers, so unchecked programs over other data types fail to lower.
        let mut builder = ProgramBuilder::new();
        let left = builder.add_input(ArrayType::new_static(DataType::F32, [2]));
        let right = builder.add_input(ArrayType::new_static(DataType::F32, [2]));
        let output = builder.add_variable(ArrayType::new_static(DataType::F32, [2]));
        builder.add_instruction_unchecked(Instruction::new(
            ArrayOperation::SaturatingSub(SaturatingSubOperation::new()),
            vec![left, right],
            vec![output],
            Vec::new(),
        ));
        let program = builder.build(vec![output], vec![Placeholder; 2], vec![Placeholder])?;
        assert!(matches!(
            unproject_plain_program(program).to_rendered_mlir("main", &LoweringOptions::new().without_pruning()),
            Err(Error::Lowering(LoweringError::UnsupportedDataType { data_type: DataType::F32, context }))
                if context == format!("`{SATURATING_SUB_OPERATION_NAME}` operation"),
        ));
        Ok(())
    }

    #[test]
    fn test_mul_operation_lower() -> Result<(), Error> {
        assert_eq!(
            lowered_binary_module(MulOperation::new(), [(DataType::F32, &[4]); 2])?,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>) -> tensor<4xf32> {
                    %0 = stablehlo.multiply %arg0, %arg1 : tensor<4xf32>
                    return %0 : tensor<4xf32>
                  }
                }
            "},
        );
        Ok(())
    }

    #[test]
    fn test_div_operation_lower() -> Result<(), Error> {
        assert_eq!(
            lowered_binary_module(DivOperation::new(), [(DataType::F32, &[4]); 2])?,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>) -> tensor<4xf32> {
                    %0 = stablehlo.divide %arg0, %arg1 : tensor<4xf32>
                    return %0 : tensor<4xf32>
                  }
                }
            "},
        );
        Ok(())
    }

    #[test]
    fn test_div_operation_lower_integer_partial_sums() -> Result<(), Error> {
        let client = cpu_client(2);
        let session = Session::builder().client(client).build()?;
        let mesh = two_device_mesh(client, MeshAxisType::Explicit);
        let replicated = Sharding::replicated(mesh.logical_mesh().clone(), 1);
        let pending = replicated.clone().with_unreduced_axes(["x"])?;
        let reduced = replicated.with_reduced_axes(["x"])?;
        let r#type = ArrayType::new_static(DataType::I8, [2]);
        let contributions = [1u8, 64];
        let shards = mesh.devices().iter().map(|device| (device.id(), &contributions));
        let numerator = Array::from_host_shards(&session, r#type.clone(), mesh.clone(), Some(pending), shards)?;
        let denominator = Array::from_host_buffer(&session, r#type, mesh.clone(), Some(reduced.clone()), [2u8, 2])?;
        let float_denominator = denominator.convert_element_type(DataType::F32)?;
        let error = ProgramError::Type(TypeError::invalid(format!(
            "`{DIV_OPERATION_NAME}` requires the sum of an integer numerator to be completed before division",
        )));
        assert_eq!(numerator.div(&denominator).err(), Some(error.clone()));
        assert_eq!(numerator.div(&float_denominator).err(), Some(error));

        // 1 + 1 survives integer division by two only after the sum. 64 + 64 must wrap to -128 in `I8` even when
        // division then promotes it to `F32`.
        let numerator = numerator.to_placement(&session, Placement::new(mesh, reduced)?)?;
        assert_eq!(numerator.div(&denominator)?.copy_to_host()?.elements::<i8>()?, [1, -64]);
        assert_eq!(numerator.div(&float_denominator)?.copy_to_host()?.elements::<f32>()?, [1.0, -64.0]);
        Ok(())
    }

    #[test]
    fn test_rem_operation_lower() -> Result<(), Error> {
        assert_eq!(
            lowered_binary_module(RemOperation::new(), [(DataType::F32, &[4]); 2])?,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>) -> tensor<4xf32> {
                    %0 = stablehlo.remainder %arg0, %arg1 : tensor<4xf32>
                    return %0 : tensor<4xf32>
                  }
                }
            "},
        );
        Ok(())
    }

    #[test]
    fn test_pow_operation_lower() -> Result<(), Error> {
        assert_eq!(
            lowered_binary_module(PowOperation::new(), [(DataType::C64, &[2]), (DataType::F32, &[])])?,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<2xcomplex<f32>>, %arg1: tensor<f32>) -> tensor<2xcomplex<f32>> {
                    %0 = stablehlo.convert %arg1 : (tensor<f32>) -> tensor<complex<f32>>
                    %1 = stablehlo.broadcast_in_dim %0, dims = [] : (tensor<complex<f32>>) -> tensor<2xcomplex<f32>>
                    %2 = stablehlo.power %arg0, %1 : tensor<2xcomplex<f32>>
                    return %2 : tensor<2xcomplex<f32>>
                  }
                }
            "},
        );
        Ok(())
    }

    #[test]
    fn test_pow_operation_lower_integer_exponent() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let bases = replicated_array(&session, &mesh, DataType::F32, &[2, 1], &values_to_bytes(&[-1.0f32, -2.0]));
        let exponents =
            replicated_array(&session, &mesh, DataType::I64, &[1, 2], &values_to_bytes(&[-3i64, (1 << 24) + 1]));

        // Convert the `I64` exponent to `F32` before power and broadcast the two axes independently.
        let result = bases.pow(&exponents)?.copy_to_host()?;
        assert_eq!(result.r#type().static_dimensions(), Some(vec![2, 2]));
        assert_eq!(result.elements::<f32>()?, [-1.0, 1.0, -0.125, f32::INFINITY]);

        // The pole at complex zero gives two NaNs. Positive real infinity retains its zero imaginary component.
        let bases = [Complex::new(0f32, 0.0), Complex::new(f32::INFINITY, -0.0)];
        let bases = replicated_array(&session, &mesh, DataType::C64, &[2], &values_to_bytes(&bases));
        let exponents = replicated_array(&session, &mesh, DataType::I32, &[2], &values_to_bytes(&[-1i32, 2]));
        let values = bases.pow(&exponents)?.copy_to_host()?.elements::<Complex<f32>>()?;
        assert!(values[0].re.is_nan() && values[0].im.is_nan());
        assert_eq!(values[1].re, f32::INFINITY);
        assert_eq!(values[1].im.to_bits(), 0);
        Ok(())
    }

    #[test]
    fn test_pow_operation_lower_integer_exponent_dynamic_derivative() -> Result<(), Error> {
        let mut builder = ProgramBuilder::new();
        let base = builder.add_input(ArrayType::scalar(DataType::F64));
        let shape = Shape::new(vec![dynamic_dimension("n", Some(4))]);
        let exponents = builder.add_input(ArrayType::new(DataType::I32, shape));
        let power = builder.add_instruction(PowOperation::new(), Vec::new(), vec![base, exponents], None)?[0];
        let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            vec![power],
            vec![Placeholder; 2],
            vec![Placeholder],
        )?;
        let derivative = unproject_plain_program(program.jvp()?);

        // A scalar coefficient must retain its negative zero as it replicates to the exponent's runtime extent.
        // At -0 the derivatives of x^-2 and x^-1 have opposite infinity signs.
        let inputs = [
            MixedValue::Array(vec![-0.0], Vec::new()),
            MixedValue::Integers(vec![-2, -1, 42], vec![3]),
            MixedValue::Array(vec![1.0], Vec::new()),
        ];
        assert_eq!(
            execute_mixed_program(execution_client(), &derivative, &inputs, &[2], None)?,
            [
                MixedValue::Array(vec![f64::INFINITY, f64::NEG_INFINITY], vec![2]),
                MixedValue::Array(vec![f64::INFINITY, f64::NEG_INFINITY], vec![2]),
                MixedValue::Dimension(2),
                MixedValue::Dimension(2),
            ],
        );
        Ok(())
    }

    #[test]
    fn test_sqrt_operation_lower() -> Result<(), Error> {
        assert_eq!(
            lowered_unary_module(
                ArrayOperation::Sqrt(SqrtOperation::new().with_accuracy(Accuracy::Highest)),
                DataType::F16,
                vec![4],
            )?,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<4xf16>) -> tensor<4xf16> {
                    %0 = stablehlo.sqrt %arg0 {result_accuracy = \
                        #stablehlo.result_accuracy<mode = #stablehlo.result_accuracy_mode<HIGHEST>>} : tensor<4xf16>
                    return %0 : tensor<4xf16>
                  }
                }
            "},
        );
        Ok(())
    }

    #[test]
    fn test_rsqrt_operation_lower() -> Result<(), Error> {
        let accuracy = Accuracy::Tolerance(Tolerance::new(0.0, 0.0, 2)?);
        assert_eq!(
            lowered_unary_module(
                ArrayOperation::Rsqrt(RsqrtOperation::new().with_accuracy(accuracy)),
                DataType::F16,
                vec![4],
            )?,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<4xf16>) -> tensor<4xf16> {
                    %0 = stablehlo.rsqrt %arg0 {result_accuracy = \
                        #stablehlo.result_accuracy<ulps = 2, \
                        mode = #stablehlo.result_accuracy_mode<TOLERANCE>>} : tensor<4xf16>
                    return %0 : tensor<4xf16>
                  }
                }
            "},
        );
        Ok(())
    }

    #[test]
    fn test_integer_division_result_lower() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);

        // Include signed overflow, zero divisors, and truncation with either sign of the divisor.
        let left = replicated_array(
            &session,
            &mesh,
            DataType::I64,
            &[6],
            &values_to_bytes(&[i64::MIN, i64::MIN, 0, -7, -7, 7]),
        );
        let right = replicated_array(&session, &mesh, DataType::I64, &[6], &values_to_bytes(&[-1i64, 0, 0, -1, 3, -3]));
        assert_eq!(left.div(&right)?.copy_to_host()?.elements::<i64>()?, [i64::MIN, -1, -1, 7, -2, -2]);
        assert_eq!(left.rem(&right)?.copy_to_host()?.elements::<i64>()?, [0, i64::MIN, 0, 0, -1, 1]);

        // The unsigned maximum exercises all 64 bits, including when dividing by zero.
        let left =
            replicated_array(&session, &mesh, DataType::U64, &[4], &values_to_bytes(&[u64::MAX, 0, u64::MAX, 7]));
        let right = replicated_array(&session, &mesh, DataType::U64, &[4], &values_to_bytes(&[0u64, 0, 2, 3]));
        assert_eq!(left.div(&right)?.copy_to_host()?.elements::<u64>()?, [u64::MAX, u64::MAX, u64::MAX / 2, 2]);
        assert_eq!(left.rem(&right)?.copy_to_host()?.elements::<u64>()?, [u64::MAX, 0, 1, 1]);
        Ok(())
    }

    #[test]
    fn test_validate_unary_arithmetic_input() -> Result<(), Error> {
        let mut builder = ProgramBuilder::new();
        let output = builder.add_variable(ArrayType::scalar(DataType::F32));
        builder.add_instruction_unchecked(Instruction::new(
            ArrayOperation::Neg(NegOperation::new()),
            Vec::new(),
            vec![output],
            Vec::new(),
        ));
        let program = unproject_plain_program(builder.build(vec![output], Vec::new(), vec![Placeholder])?);
        assert_eq!(
            program.to_rendered_mlir("main", &LoweringOptions::new().without_pruning()).err(),
            Some(ProgramError::InvalidInputCount { expected: 1, actual: 0 }.into()),
        );
        Ok(())
    }

    #[test]
    fn test_lower_unary_arithmetic() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let input = replicated_array(&session, &mesh, DataType::BF16, &[2], &values_to_bytes(&[0x4000u16, 0x3f00]));
        let compiled = CompiledFunction::<ArrayType, ArrayType>::compile(
            |_, _, input| Ok(input.sqrt_with_accuracy(Accuracy::Highest)?.convert_element_type(DataType::F32)?),
            Vec::new(),
            input.r#type().into_owned(),
            &session,
            CompilationOptions::new(mesh),
        )?;

        // Each square root rounds to `BF16` before the `F32` consumer sees it.
        let roots = compiled.executable().execute(&session, input)?.copy_to_host()?.elements::<f32>()?;
        assert_eq!(roots, [1.4140625, 0.70703125]);
        Ok(())
    }

    #[test]
    fn test_lower_unary_arithmetic_fp6() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);

        // The two `FP6` encodings round sqrt(2) differently and encode one differently. Negation and sign are exact.
        for (data_type, sqrt_two, one) in [(DataType::F6E2M3FN, 0x0b, 0x08), (DataType::F6E3M2FN, 0x0e, 0x0c)] {
            let two = replicated_array(&session, &mesh, data_type, &[], &[0x10]);
            assert_eq!(two.sqrt_with_accuracy(Accuracy::Highest)?.copy_to_host_bytes()?, [sqrt_two]);
            assert_eq!(two.neg()?.copy_to_host_bytes()?, [0x30]);
            let input = replicated_array(&session, &mesh, data_type, &[4], &[0x10, 0x3f, 0x00, 0x20]);
            assert_eq!(input.sign()?.copy_to_host_bytes()?, [one, one | 0x20, 0x00, 0x20]);
        }
        Ok(())
    }

    #[test]
    fn test_lower_unary_arithmetic_exponent_only() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);

        // The lowest encoding represents 2^-127. Its reciprocal square root rounds to 2^63, which requires retaining
        // the full exponent range of the input.
        let input = replicated_array(&session, &mesh, DataType::F8E8M0FNU, &[3], &[0, 128, 255]);
        assert_eq!(input.rsqrt()?.copy_to_host_bytes()?, [190, 126, 255]);

        // A downstream `F32` consumer must see the rounded root of 2 even when both operations are fused.
        let compiled = CompiledFunction::<ArrayType, ArrayType>::compile(
            |_, _, input| Ok(input.sqrt()?.convert_element_type(DataType::F32)?),
            Vec::new(),
            input.r#type().into_owned(),
            &session,
            CompilationOptions::new(mesh),
        )?;
        let roots = compiled.executable().execute(&session, input)?.copy_to_host()?.elements::<f32>()?;
        assert_eq!(roots.len(), 3);
        assert_eq!(roots[..2], [2f32.powi(-64), 1.0]);
        assert!(roots[2].is_nan());
        Ok(())
    }

    #[test]
    fn test_lower_unary_arithmetic_narrow_float_dynamic_extents() -> Result<(), Error> {
        let shape = Shape::new(vec![dynamic_dimension("rows", Some(3)), dynamic_dimension("columns", Some(4))]);
        let mut builder = ProgramBuilder::new();
        let input = builder.add_input(ArrayType::new(DataType::F64, shape));
        let mut outputs = Vec::new();
        for data_type in [DataType::F6E2M3FN, DataType::F8E8M0FNU] {
            let narrow = builder.add_instruction(
                ConvertElementTypeOperation::new(data_type, false),
                Vec::new(),
                vec![input],
                None,
            )?[0];
            let root = builder.add_instruction(SqrtOperation::new(), Vec::new(), vec![narrow], None)?[0];
            outputs.push(
                builder.add_instruction(
                    ConvertElementTypeOperation::new(DataType::F64, false),
                    Vec::new(),
                    vec![root],
                    None,
                )?[0],
            );
        }
        let program = unproject_plain_program(builder.build(outputs, vec![Placeholder], vec![Placeholder; 2])?);

        // Both formats return their rounded values across the live prefix of a partially filled allocation.
        let input = MixedValue::Array(vec![2.0, 4.0, 7.0, 1.0, 1.0, 1.0], vec![2, 3]);
        assert_eq!(
            execute_mixed_program(execution_client(), &program, &[input], &[1, 2], None)?,
            vec![
                MixedValue::Array(vec![1.375, 2.0], vec![1, 2]),
                MixedValue::Array(vec![1.0, 2.0], vec![1, 2]),
                MixedValue::Dimension(1),
                MixedValue::Dimension(2),
                MixedValue::Dimension(1),
                MixedValue::Dimension(2),
            ],
        );
        Ok(())
    }

    #[test]
    fn test_lower_root() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);

        // The roots of the smallest and largest subnormals are normal, a negative subnormal has none, and both zeros
        // and the first normal value keep their native results. The square root is correctly rounded.
        let tiny = f32::from_bits(1);
        let values = [tiny, f32::from_bits(0x007f_ffff), -tiny, 0.0, -0.0, f32::MIN_POSITIVE];
        let input = replicated_array(&session, &mesh, DataType::F32, &[values.len()], &values_to_bytes(&values));
        let roots = input.sqrt()?.copy_to_host()?.elements::<f32>()?;
        let reciprocals = input.rsqrt()?.copy_to_host()?.elements::<f32>()?;
        assert_eq!(roots.len(), values.len());
        assert_eq!(reciprocals.len(), values.len());
        for ((root, reciprocal), x) in roots.into_iter().zip(reciprocals).zip(values) {
            if x.is_sign_negative() && x != 0.0 {
                assert!(root.is_nan() && reciprocal.is_nan(), "{x:e}");
            } else {
                assert_eq!(root.to_bits(), x.sqrt().to_bits(), "{x:e}");
                let expected = f64::from(x).sqrt().recip() as f32;
                assert!(reciprocal.to_bits().abs_diff(expected.to_bits()) <= 1, "{x:e}: {reciprocal:e}");
            }
        }

        let tiny = f64::from_bits(1);
        let values = [tiny, f64::from_bits((1 << 52) - 1), 0.0, f64::MIN_POSITIVE];
        let input = replicated_array(&session, &mesh, DataType::F64, &[values.len()], &values_to_bytes(&values));
        let roots = input.sqrt()?.copy_to_host()?.elements::<f64>()?;
        let reciprocals = input.rsqrt()?.copy_to_host()?.elements::<f64>()?;
        assert_eq!(roots.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), values.map(|x| x.sqrt().to_bits()));
        assert_eq!(reciprocals.len(), values.len());
        for (reciprocal, x) in reciprocals.into_iter().zip(values) {
            let expected = x.sqrt().recip();
            assert!(reciprocal.to_bits().abs_diff(expected.to_bits()) <= 1, "{x:e}: {reciprocal:e}");
        }

        // `BF16` evaluates in `F32`, where its subnormal values are subnormal as well.
        let input = replicated_array(&session, &mesh, DataType::BF16, &[3], &values_to_bytes(&[1u16, 2, 4]));
        assert_eq!(input.sqrt()?.copy_to_host_bytes()?, values_to_bytes(&[0x1e35u16, 0x1e80, 0x1eb5]));
        assert_eq!(input.rsqrt()?.copy_to_host_bytes()?, values_to_bytes(&[0x60b5u16, 0x6080, 0x6035]));
        Ok(())
    }

    #[test]
    fn test_lower_integer_splat_like() -> Result<(), Error> {
        let mut builder = ProgramBuilder::new();
        let shape = Shape::new(vec![dynamic_dimension("rows", Some(3)), dynamic_dimension("columns", Some(4))]);
        let left = builder.add_input(ArrayType::new(DataType::I32, shape));
        let right = builder.add_input(ArrayType::scalar(DataType::I32));
        let difference =
            builder.add_instruction(SaturatingSubOperation::new(), Vec::new(), vec![left, right], None)?[0];
        let program =
            unproject_plain_program(builder.build(vec![difference], vec![Placeholder; 2], vec![Placeholder])?);
        let inputs = [
            MixedValue::Integers(vec![i32::MIN, i32::MAX, 99, 0, 1, 99], vec![2, 3]),
            MixedValue::Integers(vec![1], Vec::new()),
        ];
        // The saturation bounds have the logical shape of the matrix, including when its live prefix is empty.
        let client = execution_client();
        assert_eq!(
            execute_mixed_program(client, &program, &inputs, &[2, 2], None)?,
            [
                MixedValue::Integers(vec![i32::MIN, i32::MAX - 1, -1, 0], vec![2, 2]),
                MixedValue::Dimension(2),
                MixedValue::Dimension(2),
            ],
        );
        assert_eq!(
            execute_mixed_program(client, &program, &inputs, &[0, 2], None)?,
            [MixedValue::Integers(Vec::new(), vec![0, 2]), MixedValue::Dimension(0), MixedValue::Dimension(2)],
        );
        Ok(())
    }

    #[test]
    fn test_lower_float_splat_like() -> Result<(), Error> {
        let mut builder = ProgramBuilder::new();
        let shape = Shape::new(vec![dynamic_dimension("n", Some(5))]);
        let input = builder.add_input(ArrayType::new(DataType::F64, shape));
        let root = builder.add_instruction(SqrtOperation::new(), Vec::new(), vec![input], None)?[0];
        let program = unproject_plain_program(builder.build(vec![root], vec![Placeholder], vec![Placeholder])?);

        // The scale of the subnormal root and its selection use the three live elements of the allocation.
        let tiny = f64::from_bits(1);
        let inputs = [MixedValue::Array(vec![tiny, 4.0, 0.0, 9.0], vec![4])];
        assert_eq!(
            execute_mixed_program(execution_client(), &program, &inputs, &[3], None)?,
            [MixedValue::Array(vec![tiny.sqrt(), 2.0, 0.0], vec![3]), MixedValue::Dimension(3)],
        );
        Ok(())
    }

    #[test]
    fn test_lower_subnormal_ratio() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);

        // The sign of a subnormal input is that of its ratio to the smallest normal magnitude. The smallest and
        // largest subnormals of either sign select the ratio, while both zeros and the first normal values do not.
        for (data_type, input, expected) in [
            (
                DataType::BF16,
                values_to_bytes(&[0x0001u16, 0x8001, 0x007f, 0x807f, 0x0000, 0x8000, 0x0080, 0x8080]),
                values_to_bytes(&[0x3f80u16, 0xbf80, 0x3f80, 0xbf80, 0x0000, 0x8000, 0x3f80, 0xbf80]),
            ),
            (
                DataType::F32,
                values_to_bytes(&[
                    1u32,
                    0x8000_0001,
                    0x007f_ffff,
                    0x807f_ffff,
                    0,
                    0x8000_0000,
                    0x0080_0000,
                    0x8080_0000,
                ]),
                values_to_bytes(&[1f32, -1.0, 1.0, -1.0, 0.0, -0.0, 1.0, -1.0]),
            ),
            (
                DataType::F64,
                values_to_bytes(&[
                    1u64,
                    0x8000_0000_0000_0001,
                    0x000f_ffff_ffff_ffff,
                    0x800f_ffff_ffff_ffff,
                    0,
                    0x8000_0000_0000_0000,
                    0x0010_0000_0000_0000,
                    0x8010_0000_0000_0000,
                ]),
                values_to_bytes(&[1f64, -1.0, 1.0, -1.0, 0.0, -0.0, 1.0, -1.0]),
            ),
        ] {
            let input = replicated_array(&session, &mesh, data_type, &[8], &input);
            assert_eq!(input.sign()?.copy_to_host_bytes()?, expected, "{data_type}");
        }
        Ok(())
    }

    #[test]
    fn test_normalize_arithmetic_inputs() -> Result<(), Error> {
        assert_eq!(
            lowered_binary_module(AddOperation::new(), [(DataType::I1, &[]), (DataType::I8, &[])])?,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<i1>, %arg1: tensor<i8>) -> tensor<i8> {
                    %0 = stablehlo.convert %arg0 : (tensor<i1>) -> tensor<i8>
                    %1 = stablehlo.negate %0 : tensor<i8>
                    %2 = stablehlo.add %1, %arg1 : tensor<i8>
                    return %2 : tensor<i8>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_normalize_arithmetic_inputs_signed_one_bit_promotion() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let signed = replicated_array(&session, &mesh, DataType::I1, &[2], &[1, 0]);
        let two = replicated_array(&session, &mesh, DataType::I8, &[], &[2]);

        // Implicit promotion interprets a signed set bit as -1 before doing wider arithmetic.
        assert_eq!(signed.add(&two)?.copy_to_host()?.elements::<i8>()?, [1, 2]);
        assert_eq!(signed.sub(&two)?.copy_to_host()?.elements::<i8>()?, [-3, -2]);
        assert_eq!(signed.mul(&two)?.copy_to_host()?.elements::<i8>()?, [-2, 0]);
        assert_eq!(signed.div(&two)?.copy_to_host()?.elements::<i8>()?, [0, 0]);
        assert_eq!(signed.rem(&two)?.copy_to_host()?.elements::<i8>()?, [-1, 0]);
        Ok(())
    }

    #[test]
    fn test_normalize_arithmetic_inputs_integer_to_bf16_rounding() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);

        // A conversion through a nearest-even `F32` midpoint loses the distinction between these three `U64` values.
        let midpoint = (1u64 << 60) + (1u64 << 52);
        let integers = replicated_array(
            &session,
            &mesh,
            DataType::U64,
            &[3],
            &values_to_bytes(&[midpoint - 1, midpoint, midpoint + 1]),
        );
        let zeros = replicated_array(&session, &mesh, DataType::BF16, &[3], &values_to_bytes(&[0u16; 3]));
        assert_eq!(integers.add(&zeros)?.copy_to_host_bytes()?, values_to_bytes(&[0x5d80u16, 0x5d80, 0x5d81]));

        // The promoted integer is 256 in `BF16`, so its difference from 256 must vanish in the `F32` carrier.
        let integer = replicated_array(&session, &mesh, DataType::I32, &[], &257i32.to_ne_bytes());
        let rounded = replicated_array(&session, &mesh, DataType::BF16, &[], &0x4380u16.to_ne_bytes());
        assert_eq!(integer.sub(&rounded)?.copy_to_host_bytes()?, 0u16.to_ne_bytes());
        Ok(())
    }

    #[test]
    fn test_normalize_arithmetic_inputs_integer_to_bf16_dynamic_shape() -> Result<(), Error> {
        let mut builder = ProgramBuilder::new();
        let shape = Shape::new(vec![dynamic_dimension("rows", Some(3)), dynamic_dimension("columns", Some(5))]);
        let integers = builder.add_input(ArrayType::new(DataType::I32, shape));
        let zero = builder.add_instruction(
            ZeroOperation::new(ArrayType::scalar(DataType::BF16)),
            Vec::new(),
            Vec::new(),
            None,
        )?[0];
        let sum = builder.add_instruction(AddOperation::new(), Vec::new(), vec![integers, zero], None)?[0];
        let output = builder.add_instruction(
            ConvertElementTypeOperation::new(DataType::I32, false),
            Vec::new(),
            vec![sum],
            None,
        )?[0];
        let program = unproject_plain_program(builder.build(vec![output], vec![Placeholder], vec![Placeholder])?);

        // Return rounded integer values and both logical extents. The remaining physical capacity is padding.
        let lower = 1i32 << 29;
        let upper = lower + (1 << 22);
        let midpoint = lower + (1 << 21);
        let input = MixedValue::Integers(vec![-midpoint - 1, midpoint, midpoint + 1, 0, 0, 0, 0, 0], vec![2, 4]);
        assert_eq!(
            execute_mixed_program(execution_client(), &program, &[input], &[1, 3], None)?,
            vec![
                MixedValue::Integers(vec![-upper, lower, upper], vec![1, 3]),
                MixedValue::Dimension(1),
                MixedValue::Dimension(3),
            ],
        );
        Ok(())
    }

    #[test]
    fn test_normalize_arithmetic_inputs_exponent_only() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);

        // The lowest encoding represents 2^-127. Adding it to itself produces the next encoding, which requires
        // retaining the full exponent range of the input.
        let input = replicated_array(&session, &mesh, DataType::F8E8M0FNU, &[3], &[0, 128, 255]);
        assert_eq!(input.add(&input)?.copy_to_host_bytes()?, [1, 129, 255]);
        Ok(())
    }

    #[test]
    fn test_lower_arithmetic_output() -> Result<(), Error> {
        assert_eq!(
            lowered_binary_module(AddOperation::new(), [(DataType::I1, &[]); 2])?,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<i1>, %arg1: tensor<i1>) -> tensor<i1> {
                    %0 = stablehlo.convert %arg0 : (tensor<i1>) -> tensor<i8>
                    %1 = stablehlo.negate %0 : tensor<i8>
                    %2 = stablehlo.convert %arg1 : (tensor<i1>) -> tensor<i8>
                    %3 = stablehlo.negate %2 : tensor<i8>
                    %4 = stablehlo.add %1, %3 : tensor<i8>
                    %c = stablehlo.constant dense<1> : tensor<i8>
                    %5 = stablehlo.and %4, %c : tensor<i8>
                    %6 = stablehlo.convert %5 : (tensor<i8>) -> tensor<i1>
                    return %6 : tensor<i1>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_lower_arithmetic_output_fp6() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);

        // Doubling the largest magnitude overflows in both directions and saturates on conversion back to `FP6`.
        for (data_type, four) in [(DataType::F6E2M3FN, 0x18), (DataType::F6E3M2FN, 0x14)] {
            let two = replicated_array(&session, &mesh, data_type, &[], &[0x10]);
            let input = replicated_array(&session, &mesh, data_type, &[3], &[0x10, 0x1f, 0x3f]);
            assert_eq!(input.mul(&two)?.copy_to_host_bytes()?, [four, 0x1f, 0x3f]);
            assert_eq!(two.pow(&two)?.copy_to_host_bytes()?, [four]);
        }
        Ok(())
    }

    #[test]
    fn test_lower_arithmetic_output_one_bit() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);

        // The low bit wraps modulo two for both signed and unsigned results.
        for data_type in [DataType::I1, DataType::U1] {
            let left = replicated_array(&session, &mesh, data_type, &[4], &[0, 0, 1, 1]);
            let right = replicated_array(&session, &mesh, data_type, &[4], &[0, 1, 0, 1]);
            let one = replicated_array(&session, &mesh, data_type, &[], &[1]);
            let zero = replicated_array(&session, &mesh, data_type, &[], &[0]);
            assert_eq!(left.add(&right)?.copy_to_host_bytes()?, [0, 1, 1, 0], "{data_type}");
            assert_eq!(left.sub(&right)?.copy_to_host_bytes()?, [0, 1, 1, 0], "{data_type}");
            assert_eq!(left.mul(&right)?.copy_to_host_bytes()?, [0, 0, 0, 1], "{data_type}");
            assert_eq!(left.div(&one)?.copy_to_host_bytes()?, [0, 0, 1, 1], "{data_type}");
            assert_eq!(left.rem(&one)?.copy_to_host_bytes()?, [0, 0, 0, 0], "{data_type}");
            assert_eq!(left.div(&zero)?.copy_to_host_bytes()?, [1, 1, 1, 1], "{data_type}");
            assert_eq!(left.rem(&zero)?.copy_to_host_bytes()?, [0, 0, 1, 1], "{data_type}");
        }
        Ok(())
    }
}
