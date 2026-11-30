use ryft_core::macros::check_count;
use ryft_core::{
    ArrayType, CAST_OPERATION_NAME, CONVERT_ELEMENT_TYPE_OPERATION_NAME, CastOperation, CastType, ComparisonDirection,
    ConvertElementTypeOperation, DataType, Dimension, MeshAxisType, ProgramError, ReducePrecisionOperation,
    ReductionKind, Shape, Sharding,
};
use ryft_mlir::dialects::stable_hlo;
use ryft_mlir::{
    Block, BlockRef, Context as MlirContext, LocationRef, Operation as MlirOperation, Value as MlirValue, ValueRef,
};

use crate::lowering::sharding::OpenDimensions;
use crate::operations::assertions::{lower_dependency_barrier, lower_type_relationship_checks};
use crate::operations::broadcast_scalar_like;
use crate::operations::comparisons::ComparisonDirectionLoweringExtension;
use crate::operations::control_flow::{lower_refined_region_input, lower_refined_region_outputs};
use crate::operations::extrema::FloatExtremumForm;
use crate::operations::reductions::ReductionKindLoweringExtension;
use crate::{
    ArrayTypeExtension, ArrayTypeLoweringExtension, Error, LowerableOperation, LoweringContext, LoweringError,
    PhysicalStoragePadding, ProgramLoweringOperation, Type, ValueRefExtension,
};

impl LowerableOperation for ConvertElementTypeOperation<ArrayType> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        check_count!("input", input_values, 1, ProgramError);
        check_count!("output", output_types, 1, ProgramError);
        check_count!("input", input_types, 1, ProgramError);

        let input_type = &input_types[0];
        let mut input_data_type = input_type.data_type();
        let output_data_type = output_types[0].data_type();
        let output_type = output_types[0].lower(context.mlir_context(), context.location())?;
        let mut input = input_values[0];
        if self.bitcast() {
            let output_type = &output_types[0];
            let block = &mut context.block();
            let mlir_context = context.mlir_context();
            let location = context.location();
            let input_one_bit = matches!(input_type.data_type(), DataType::I1 | DataType::U1);
            let output_one_bit = matches!(output_type.data_type(), DataType::I1 | DataType::U1);
            if input_type.data_type() == output_type.data_type() || input_one_bit && output_one_bit {
                return Ok(vec![input]);
            }

            // Equal-width bitcasts preserve every dimension and can operate directly on unbounded dynamic tensors.
            // Type inference adds or removes one trailing axis for every width-changing bitcast.
            if input_type.rank() == output_type.rank() {
                let result = block.append_operation(stable_hlo::bitcast_convert(
                    input,
                    output_type.lower(mlir_context, location)?,
                    location,
                )?)?;
                return Ok(vec![result.result(0)?.as_ref()]);
            }

            // Width-changing bitcasts need physical bounds for XLA's dynamic padding pass.
            let physical_input_type = input_type.physical_bound_type().map_err(|error| match error {
                Error::Lowering(LoweringError::UnsupportedOperation { .. }) => {
                    Error::Lowering(LoweringError::UnsupportedOperation {
                        operation: CONVERT_ELEMENT_TYPE_OPERATION_NAME.to_string(),
                        reason: "width-changing bitcast with an unbounded dynamic dimension".to_string(),
                    })
                }
                error => error,
            })?;

            let padding = if input_type.data_type() == DataType::F8E8M0FNU { 1.0 } else { 0.0 };
            let carrier_input_type =
                if input_one_bit { input_type.clone().with_data_type(DataType::Boolean) } else { input_type.clone() };
            let physical_input = if matches!(input_type.data_type(), DataType::F6E2M3FN | DataType::F6E3M2FN) {
                // XLA cannot materialize `FP6` padding constants. `FP6` sources only narrow, which keeps every input
                // axis, so unpadded storage leaks only into the padding of the output.
                carrier_input_type.lower_physical_storage(input, block, mlir_context, location)?
            } else {
                carrier_input_type.lower_padded_physical_storage(
                    input,
                    PhysicalStoragePadding::Constant(padding),
                    block,
                    mlir_context,
                    location,
                )?
            };

            let physical_output_type = output_type.physical_bound_type()?;
            let output_tensor_type = physical_output_type.lower(mlir_context, location)?;
            let result = if matches!(input_type.data_type(), DataType::F6E2M3FN | DataType::F6E3M2FN) {
                // XLA stores `FP6` in a byte and native rank-changing bitcasts expose eight bits. Recover the six
                // logical encoding bits explicitly before splitting them into one- or two-bit groups.
                let bits = {
                    // Extract the six-bit encoding through its exact `F32` representation, preserving the sign of zero.
                    let input = physical_input;
                    let r#type = &physical_input_type;
                    let (mantissa_bits, bias) = if r#type.data_type() == DataType::F6E2M3FN { (3, 1) } else { (2, 3) };
                    let integer_type = r#type.clone().with_data_type(DataType::U32);
                    let integer_tensor_type = integer_type.lower(mlir_context, location)?;
                    let float_type = r#type.clone().with_data_type(DataType::F32);
                    let float_tensor_type = float_type.lower(mlir_context, location)?;

                    // The native dependency patches the finite-only `FP6` NaN predicate, making this exact widening
                    // conversion valid.
                    let float = block.append_operation(stable_hlo::convert(input, float_tensor_type, location)?)?;
                    let float = float.result(0)?.as_ref();
                    let bits =
                        block.append_operation(stable_hlo::bitcast_convert(float, integer_tensor_type, location)?)?;
                    let bits = bits.result(0)?.as_ref();
                    let sign_shift = integer_type.lower_i64_splat(26, block, location)?;
                    let sign_mask = integer_type.lower_i64_splat(32, block, location)?;
                    let exponent_shift = integer_type.lower_i64_splat(23, block, location)?;
                    let exponent_mask = integer_type.lower_i64_splat(255, block, location)?;
                    let mantissa_shift = integer_type.lower_i64_splat(23 - mantissa_bits, block, location)?;
                    let mantissa_mask = integer_type.lower_i64_splat((1 << mantissa_bits) - 1, block, location)?;
                    let bias_offset = integer_type.lower_i64_splat(127 - bias, block, location)?;
                    let smallest_normal_exponent = integer_type.lower_i64_splat(128 - bias, block, location)?;
                    let encoding_shift = integer_type.lower_i64_splat(mantissa_bits, block, location)?;
                    let sign = block.append_operation(stable_hlo::shift_right_logical(bits, sign_shift, location)?)?;
                    let sign = sign.result(0)?.as_ref();
                    let sign = block.append_operation(stable_hlo::and(sign, sign_mask, location)?)?;
                    let sign = sign.result(0)?.as_ref();
                    let exponent =
                        block.append_operation(stable_hlo::shift_right_logical(bits, exponent_shift, location)?)?;
                    let exponent = exponent.result(0)?.as_ref();
                    let exponent = block.append_operation(stable_hlo::and(exponent, exponent_mask, location)?)?;
                    let exponent = exponent.result(0)?.as_ref();
                    let mantissa =
                        block.append_operation(stable_hlo::shift_right_logical(bits, mantissa_shift, location)?)?;
                    let mantissa = mantissa.result(0)?.as_ref();
                    let mantissa = block.append_operation(stable_hlo::and(mantissa, mantissa_mask, location)?)?;
                    let mantissa = mantissa.result(0)?.as_ref();
                    let biased = block.append_operation(stable_hlo::subtract(exponent, bias_offset, location)?)?;
                    let biased = biased.result(0)?.as_ref();
                    let biased = block.append_operation(stable_hlo::shift_left(biased, encoding_shift, location)?)?;
                    let biased = biased.result(0)?.as_ref();
                    let normal = block.append_operation(stable_hlo::or(biased, mantissa, location)?)?;
                    let normal = normal.result(0)?.as_ref();
                    let scale =
                        float_type.lower_f64_splat(2.0f64.powi((bias + mantissa_bits - 1) as i32), block, location)?;
                    let magnitude = block.append_operation(stable_hlo::abs(float, location)?)?;
                    let magnitude = magnitude.result(0)?.as_ref();
                    let scaled = block.append_operation(stable_hlo::multiply(magnitude, scale, location)?)?;
                    let scaled = scaled.result(0)?.as_ref();
                    let subnormal =
                        block.append_operation(stable_hlo::convert(scaled, integer_tensor_type, location)?)?;
                    let subnormal = subnormal.result(0)?.as_ref();
                    let is_subnormal = block.append_operation(stable_hlo::compare(
                        exponent,
                        smallest_normal_exponent,
                        stable_hlo::ComparisonDirection::LessThan,
                        stable_hlo::ComparisonType::Unsigned,
                        location,
                    )?)?;
                    let is_subnormal = is_subnormal.result(0)?.as_ref();
                    let encoding =
                        block.append_operation(stable_hlo::select(is_subnormal, subnormal, normal, location)?)?;
                    let encoding = encoding.result(0)?.as_ref();
                    let encoding = block.append_operation(stable_hlo::or(encoding, sign, location)?)?;
                    let encoding = encoding.result(0)?.as_ref();
                    let result = block.append_operation(stable_hlo::convert(
                        encoding,
                        r#type.clone().with_data_type(DataType::U8).lower(mlir_context, location)?,
                        location,
                    )?)?;
                    result.result(0)?.as_ref()
                };

                let group_width = if output_one_bit { 1 } else { 2 };
                let expanded_type = physical_output_type.clone().with_data_type(DataType::U8);
                let expanded_tensor_type = expanded_type.lower(mlir_context, location)?;
                let expanded = block.append_operation(stable_hlo::broadcast(
                    bits,
                    expanded_tensor_type,
                    &(0..input_type.rank()).collect::<Vec<_>>(),
                    location,
                )?)?;
                let offsets = block.append_operation(stable_hlo::iota(
                    expanded_tensor_type,
                    output_type.rank() - 1,
                    location,
                )?)?;
                let width = expanded_type.lower_i64_splat(group_width, block, location)?;
                let offsets =
                    block.append_operation(stable_hlo::multiply(offsets.result(0)?.as_ref(), width, location)?)?;
                let shifted = block.append_operation(stable_hlo::shift_right_logical(
                    expanded.result(0)?.as_ref(),
                    offsets.result(0)?.as_ref(),
                    location,
                )?)?;
                let mask = expanded_type.lower_i64_splat((1 << group_width) - 1, block, location)?;
                let groups = block.append_operation(stable_hlo::and(shifted.result(0)?.as_ref(), mask, location)?)?;
                let result = block.append_operation(stable_hlo::convert(
                    groups.result(0)?.as_ref(),
                    output_tensor_type,
                    location,
                )?)?;

                result.result(0)?.as_ref()
            } else if matches!(output_type.data_type(), DataType::F6E2M3FN | DataType::F6E3M2FN) {
                let group_width = if input_one_bit { 1 } else { 2 };
                let groups_type = physical_input_type.clone().with_data_type(DataType::U8);
                let groups_tensor_type = groups_type.lower(mlir_context, location)?;
                let groups =
                    block.append_operation(stable_hlo::convert(physical_input, groups_tensor_type, location)?)?;
                let mask = groups_type.lower_i64_splat((1 << group_width) - 1, block, location)?;
                let groups = block.append_operation(stable_hlo::and(groups.result(0)?.as_ref(), mask, location)?)?;
                let offsets =
                    block.append_operation(stable_hlo::iota(groups_tensor_type, input_type.rank() - 1, location)?)?;
                let width = groups_type.lower_i64_splat(group_width, block, location)?;
                let offsets =
                    block.append_operation(stable_hlo::multiply(offsets.result(0)?.as_ref(), width, location)?)?;
                let shifted = block.append_operation(stable_hlo::shift_left(
                    groups.result(0)?.as_ref(),
                    offsets.result(0)?.as_ref(),
                    location,
                )?)?;
                let bits = ReductionKind::Sum.lower(
                    &[input_type.rank() - 1],
                    shifted.result(0)?.as_ref(),
                    &physical_output_type.clone().with_data_type(DataType::U8),
                    FloatExtremumForm::TotalOrder,
                    block,
                    mlir_context,
                    location,
                )?;

                // Decode six packed bits into an exactly representable `F32` value before converting to `FP6`.
                let input = bits;
                let r#type = &physical_output_type;
                let (mantissa_bits, bias) = if r#type.data_type() == DataType::F6E2M3FN { (3, 1) } else { (2, 3) };
                let integer_type = r#type.clone().with_data_type(DataType::U32);
                let integer_tensor_type = integer_type.lower(mlir_context, location)?;
                let float_type = r#type.clone().with_data_type(DataType::F32);
                let float_tensor_type = float_type.lower(mlir_context, location)?;
                let bits = block.append_operation(stable_hlo::convert(input, integer_tensor_type, location)?)?;
                let bits = bits.result(0)?.as_ref();
                let sign_mask = integer_type.lower_i64_splat(32, block, location)?;
                let sign_shift = integer_type.lower_i64_splat(26, block, location)?;
                let encoding_shift = integer_type.lower_i64_splat(mantissa_bits, block, location)?;
                let exponent_mask = integer_type.lower_i64_splat((1 << (5 - mantissa_bits)) - 1, block, location)?;
                let mantissa_mask = integer_type.lower_i64_splat((1 << mantissa_bits) - 1, block, location)?;
                let bias_offset = integer_type.lower_i64_splat(127 - bias, block, location)?;
                let exponent_shift = integer_type.lower_i64_splat(23, block, location)?;
                let mantissa_shift = integer_type.lower_i64_splat(23 - mantissa_bits, block, location)?;
                let zero = integer_type.lower_i64_splat(0, block, location)?;
                let sign = block.append_operation(stable_hlo::and(bits, sign_mask, location)?)?;
                let sign = sign.result(0)?.as_ref();
                let sign = block.append_operation(stable_hlo::shift_left(sign, sign_shift, location)?)?;
                let sign = sign.result(0)?.as_ref();
                let exponent =
                    block.append_operation(stable_hlo::shift_right_logical(bits, encoding_shift, location)?)?;
                let exponent = exponent.result(0)?.as_ref();
                let exponent = block.append_operation(stable_hlo::and(exponent, exponent_mask, location)?)?;
                let exponent = exponent.result(0)?.as_ref();
                let mantissa = block.append_operation(stable_hlo::and(bits, mantissa_mask, location)?)?;
                let mantissa = mantissa.result(0)?.as_ref();
                let biased = block.append_operation(stable_hlo::add(exponent, bias_offset, location)?)?;
                let biased = biased.result(0)?.as_ref();
                let biased = block.append_operation(stable_hlo::shift_left(biased, exponent_shift, location)?)?;
                let biased = biased.result(0)?.as_ref();
                let normal_mantissa =
                    block.append_operation(stable_hlo::shift_left(mantissa, mantissa_shift, location)?)?;
                let normal_mantissa = normal_mantissa.result(0)?.as_ref();
                let normal = block.append_operation(stable_hlo::or(biased, normal_mantissa, location)?)?;
                let normal = normal.result(0)?.as_ref();
                let scale =
                    float_type.lower_f64_splat(2.0f64.powi((1 - bias - mantissa_bits) as i32), block, location)?;
                let subnormal = block.append_operation(stable_hlo::convert(mantissa, float_tensor_type, location)?)?;
                let subnormal = subnormal.result(0)?.as_ref();
                let subnormal = block.append_operation(stable_hlo::multiply(subnormal, scale, location)?)?;
                let subnormal = subnormal.result(0)?.as_ref();
                let subnormal =
                    block.append_operation(stable_hlo::bitcast_convert(subnormal, integer_tensor_type, location)?)?;
                let subnormal = subnormal.result(0)?.as_ref();
                let is_subnormal = block.append_operation(stable_hlo::compare(
                    exponent,
                    zero,
                    stable_hlo::ComparisonDirection::Equal,
                    stable_hlo::ComparisonType::Unsigned,
                    location,
                )?)?;
                let is_subnormal = is_subnormal.result(0)?.as_ref();
                let encoding =
                    block.append_operation(stable_hlo::select(is_subnormal, subnormal, normal, location)?)?;
                let encoding = encoding.result(0)?.as_ref();
                let encoding = block.append_operation(stable_hlo::or(encoding, sign, location)?)?;
                let encoding = encoding.result(0)?.as_ref();
                let float =
                    block.append_operation(stable_hlo::bitcast_convert(encoding, float_tensor_type, location)?)?;
                let float = float.result(0)?.as_ref();
                let result = block.append_operation(stable_hlo::convert(
                    float,
                    r#type.lower(mlir_context, location)?,
                    location,
                )?)?;

                result.result(0)?.as_ref()
            } else if output_one_bit {
                // Split into two-bit groups first, because every supported numeric encoding wider than one bit has an
                // even width, including six-bit floats. Expanding each group to two predicates avoids treating each
                // predicate as eight bits. Physical bound types are static, and narrowing adds a trailing axis.
                let mut shape = physical_output_type.static_dimensions().unwrap();
                let width = shape.pop().unwrap();
                if width > 2 {
                    shape.push(width / 2);
                }
                let groups_type =
                    ArrayType::new(DataType::U2, Shape::new(shape.iter().copied().map(Dimension::Static).collect()));
                let groups = block.append_operation(stable_hlo::bitcast_convert(
                    physical_input,
                    groups_type.lower(mlir_context, location)?,
                    location,
                )?)?;
                let groups = block.append_operation(stable_hlo::convert(
                    groups.result(0)?.as_ref(),
                    groups_type.clone().with_data_type(DataType::U8).lower(mlir_context, location)?,
                    location,
                )?)?;
                let group_rank = shape.len();
                shape.push(2);
                let expanded_type =
                    ArrayType::new(DataType::U8, Shape::new(shape.iter().copied().map(Dimension::Static).collect()));
                let expanded_tensor_type = expanded_type.lower(mlir_context, location)?;
                let expanded = block.append_operation(stable_hlo::broadcast(
                    groups.result(0)?.as_ref(),
                    expanded_tensor_type,
                    &(0..group_rank).collect::<Vec<_>>(),
                    location,
                )?)?;
                let offsets = block.append_operation(stable_hlo::iota(expanded_tensor_type, group_rank, location)?)?;
                let shifted = block.append_operation(stable_hlo::shift_right_logical(
                    expanded.result(0)?.as_ref(),
                    offsets.result(0)?.as_ref(),
                    location,
                )?)?;
                let one = expanded_type.lower_i64_splat(1, block, location)?;
                let bits = block.append_operation(stable_hlo::and(shifted.result(0)?.as_ref(), one, location)?)?;
                let bits = block.append_operation(stable_hlo::convert(
                    bits.result(0)?.as_ref(),
                    expanded_type.with_data_type(DataType::Boolean).lower(mlir_context, location)?,
                    location,
                )?)?;
                let result = block.append_operation(stable_hlo::reshape(
                    bits.result(0)?.as_ref(),
                    &physical_output_type.static_dimensions().unwrap(),
                    location,
                )?)?;
                result.result(0)?.as_ref()
            } else if input_one_bit {
                // Pack neighboring predicates into two-bit groups with disjoint shifts, so their sum is their bitwise
                // union. Physical bound types are static, and a widening bitcast consumes a trailing axis.
                let mut shape = physical_input_type.static_dimensions().unwrap();
                let width = shape.pop().unwrap();
                if width > 2 {
                    shape.push(width / 2);
                }
                shape.push(2);
                let reshaped = block.append_operation(stable_hlo::reshape(physical_input, &shape, location)?)?;
                let expanded_type =
                    ArrayType::new(DataType::U8, Shape::new(shape.iter().copied().map(Dimension::Static).collect()));
                let expanded_tensor_type = expanded_type.lower(mlir_context, location)?;
                let expanded = block.append_operation(stable_hlo::convert(
                    reshaped.result(0)?.as_ref(),
                    expanded_tensor_type,
                    location,
                )?)?;
                let bit_axis = shape.len() - 1;
                let offsets = block.append_operation(stable_hlo::iota(expanded_tensor_type, bit_axis, location)?)?;
                let shifted = block.append_operation(stable_hlo::shift_left(
                    expanded.result(0)?.as_ref(),
                    offsets.result(0)?.as_ref(),
                    location,
                )?)?;
                shape.pop();
                let groups_type =
                    ArrayType::new(DataType::U8, Shape::new(shape.into_iter().map(Dimension::Static).collect()));
                let groups = ReductionKind::Sum.lower(
                    &[bit_axis],
                    shifted.result(0)?.as_ref(),
                    &groups_type,
                    FloatExtremumForm::TotalOrder,
                    block,
                    mlir_context,
                    location,
                )?;
                let groups = block.append_operation(stable_hlo::convert(
                    groups,
                    groups_type.with_data_type(DataType::U2).lower(mlir_context, location)?,
                    location,
                )?)?;
                let result = block.append_operation(stable_hlo::bitcast_convert(
                    groups.result(0)?.as_ref(),
                    output_tensor_type,
                    location,
                )?)?;
                result.result(0)?.as_ref()
            } else {
                let result = block.append_operation(stable_hlo::bitcast_convert(
                    physical_input,
                    output_tensor_type,
                    location,
                )?)?;
                result.result(0)?.as_ref()
            };

            let sources = (0..output_type.rank()).map(|axis| (input, axis)).collect::<Vec<_>>();
            return Ok(vec![output_type.restore_dynamic_dimensions(
                result,
                &sources,
                block,
                mlir_context,
                location,
            )?]);
        }

        // Native conversions from `FP4` and `FP6` to integers saturate against the integer limits converted to the
        // source format, where a limit beyond the format's range becomes its largest value. The largest encodings then
        // equal that limit and convert to the integer limit (e.g., 6.0 to 127). Native conversions to formats without
        // negative zero also turn `FP6` negative zero into their NaN encoding. Every `FP4` and `FP6` value is exact
        // in `F32`, whose conversions to these destinations follow their rules.
        if matches!(input_data_type, DataType::F4E2M1FN | DataType::F6E2M3FN | DataType::F6E3M2FN)
            && (output_data_type.is_integer()
                || matches!(output_data_type, DataType::F8E4M3FNUZ | DataType::F8E4M3B11FNUZ | DataType::F8E5M2FNUZ))
        {
            let float_type = input_type.clone().with_data_type(DataType::F32);
            let float_tensor_type = float_type.lower(context.mlir_context(), context.location())?;
            let float =
                context
                    .block()
                    .append_operation(stable_hlo::convert(input, float_tensor_type, context.location())?)?;
            input = float.result(0)?.as_ref();
            input_data_type = DataType::F32;
        }

        if input_data_type == DataType::BF16 && matches!(output_data_type, DataType::F64 | DataType::C128) {
            input =
                lower_bf16_to_f64(input, input_type, &mut context.block(), context.mlir_context(), context.location())?;
            if output_data_type == DataType::F64 {
                return Ok(vec![input]);
            }
            input_data_type = DataType::F64;
        }

        // StableHLO's complex-to-predicate conversion discards the imaginary part. Ryft Boolean conversion tests
        // the entire value for nonzero, including purely imaginary values and NaNs in either component.
        if input_data_type.is_complex() && output_data_type == DataType::Boolean {
            let real = context.block().append_operation(stable_hlo::real(input, context.location())?)?;
            let imaginary = context.block().append_operation(stable_hlo::imag(input, context.location())?)?;
            let real = context.block().append_operation(stable_hlo::convert(
                real.result(0)?.as_ref(),
                output_type,
                context.location(),
            )?)?;
            let imaginary = context.block().append_operation(stable_hlo::convert(
                imaginary.result(0)?.as_ref(),
                output_type,
                context.location(),
            )?)?;
            let result = context.block().append_operation(stable_hlo::or(
                real.result(0)?.as_ref(),
                imaginary.result(0)?.as_ref(),
                context.location(),
            )?)?;
            return Ok(vec![result.result(0)?.as_ref()]);
        }

        // Floating destinations use the real component, retaining its precision for the rounding adjustment below.
        if input_data_type.is_complex() && output_data_type.is_floating_point() {
            let real = context.block().append_operation(stable_hlo::real(input, context.location())?)?;
            input = real.result(0)?.as_ref();
            input_data_type = if input_data_type == DataType::C128 { DataType::F64 } else { DataType::F32 };
        }

        // The shared `i1` carrier has predicate semantics in StableHLO. Recover the signed numeric value before
        // widening an `I1`, while preserving its bit directly when converting between one-bit carriers.
        if matches!(input_data_type, DataType::Boolean | DataType::I1 | DataType::U1)
            && matches!(output_data_type, DataType::Boolean | DataType::I1 | DataType::U1)
        {
            return Ok(vec![input]);
        }

        if input_data_type == DataType::I1 {
            input = input.widen_i1_to_i8(&mut context.block(), context.location())?;
        }

        if matches!(
            output_data_type,
            DataType::I1 | DataType::I2 | DataType::I4 | DataType::U1 | DataType::U2 | DataType::U4
        ) {
            // Integer narrowing retains low bits. Real inputs instead saturate to the logical integer range, and using
            // a byte carrier first also gives NaNs the integer conversion's zero value. The final mask preserves
            // one-bit signed encodings rather than invoking predicate truthiness.
            let carrier_data_type = if matches!(output_data_type, DataType::I1 | DataType::I2 | DataType::I4) {
                DataType::I8
            } else {
                DataType::U8
            };

            let carrier_type = ArrayType::new(carrier_data_type, input_type.shape().clone());
            let carrier_tensor_type = carrier_type.lower(context.mlir_context(), context.location())?;
            let converted = context.block().append_operation(stable_hlo::convert(
                input,
                carrier_tensor_type,
                context.location(),
            )?)?;
            let mut converted = converted.result(0)?.as_ref();

            // Splats follow the runtime extents of the converted value, because a static broadcast cannot produce
            // an array with more than one bounded dynamic axis.
            let scalar_type = ArrayType::scalar(carrier_data_type);
            let exemplar = converted;

            let splat = |value| -> Result<ValueRef<'b, 'c, 't>, Error> {
                let scalar = scalar_type.lower_i64_splat(value, &mut context.block(), context.location())?;
                broadcast_scalar_like(scalar, exemplar, &carrier_type, &mut context.block(), context.location())
            };

            if input_data_type.is_floating_point() || input_data_type.is_complex() {
                let (minimum, maximum) = match output_data_type {
                    DataType::I1 => (-1, 0),
                    DataType::I2 => (-2, 1),
                    DataType::I4 => (-8, 7),
                    DataType::U1 => (0, 1),
                    DataType::U2 => (0, 3),
                    _ => (0, 15),
                };
                let minimum = splat(minimum)?;
                let maximum = splat(maximum)?;
                let clamped = context.block().append_operation(stable_hlo::clamp(
                    minimum,
                    converted,
                    maximum,
                    context.location(),
                )?)?;
                converted = clamped.result(0)?.as_ref();
            }

            let mask = splat(match output_data_type {
                DataType::I1 | DataType::U1 => 1,
                DataType::I2 | DataType::U2 => 3,
                _ => 15,
            })?;

            let masked = context.block().append_operation(stable_hlo::and(converted, mask, context.location())?)?;
            input = masked.result(0)?.as_ref();
        }

        if (matches!(input_data_type, DataType::I32 | DataType::U32 | DataType::I64 | DataType::U64)
            && matches!(output_data_type, DataType::BF16 | DataType::F8E8M0FNU))
            || (input_data_type == DataType::F64
                && output_data_type.is_floating_point()
                && !matches!(output_data_type, DataType::F32 | DataType::F64))
        {
            input = lower_conversion_round_to_odd(
                input,
                &input_type.clone().with_data_type(input_data_type),
                &mut context.block(),
                context.mlir_context(),
                context.location(),
            )?;
        }

        if matches!(output_data_type, DataType::F4E2M1FN | DataType::F6E2M3FN | DataType::F6E3M2FN) {
            // These formats have no NaN or infinity encodings. Normalize exceptional values and clamp finite
            // overflow before native conversion, whose handling otherwise differs across CPU and GPU backends.
            let float_type = input_type.clone().with_data_type(DataType::F32);
            let float_tensor_type = float_type.lower(context.mlir_context(), context.location())?;
            let converted =
                context
                    .block()
                    .append_operation(stable_hlo::convert(input, float_tensor_type, context.location())?)?;
            input = converted.result(0)?.as_ref();
            let maximum = match output_data_type {
                DataType::F4E2M1FN => 6.0,
                DataType::F6E2M3FN => 7.5,
                _ => 28.0,
            };
            let scalar_type = ArrayType::scalar(DataType::F32);
            let minimum = scalar_type.lower_f64_splat(-maximum, &mut context.block(), context.location())?;
            let maximum = scalar_type.lower_f64_splat(maximum, &mut context.block(), context.location())?;
            let is_nan = context.block().append_operation(stable_hlo::compare(
                input,
                input,
                stable_hlo::ComparisonDirection::NotEqual,
                stable_hlo::ComparisonType::Float,
                context.location(),
            )?)?;
            let clamped =
                context.block().append_operation(stable_hlo::clamp(minimum, input, maximum, context.location())?)?;
            let maximum = broadcast_scalar_like(maximum, input, &float_type, &mut context.block(), context.location())?;
            let normalized = context.block().append_operation(stable_hlo::select(
                is_nan.result(0)?.as_ref(),
                maximum,
                clamped.result(0)?.as_ref(),
                context.location(),
            )?)?;
            input = normalized.result(0)?.as_ref();
        }

        let result = context.block().append_operation(stable_hlo::convert(input, output_type, context.location())?)?;
        Ok(vec![result.result(0)?.as_ref()])
    }
}

impl LowerableOperation for ReducePrecisionOperation<ArrayType> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let _ = (input_types, output_types);
        check_count!("input", input_values, 1, ProgramError);
        let result = context.block().append_operation(stable_hlo::reduce_precision(
            input_values[0],
            self.exponent_bits(),
            self.mantissa_bits(),
            context.location(),
        )?)?;
        Ok(vec![result.result(0)?.as_ref()])
    }
}

impl LowerableOperation for CastOperation<ArrayType> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        self.lower_to_mlir(context, input_values, input_types, output_types)
    }
}

impl LowerableOperation for CastOperation<Type> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[Type],
        output_types: &[Type],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        self.lower_to_mlir(context, input_values, input_types, output_types)
    }
}

// TODO(eaplatanios): Review from here onwards.

/// Lowering of casts between array IR [`Type`]s to StableHLO.
pub(crate) trait TypeCastLoweringExtension {
    /// Converts the shape of the lowered `value` of this type to that of the compatible `output_type`, following the
    /// compatibility rules of [`CastOperation`] and [`GuardOperation`](ryft_core::GuardOperation). First-class
    /// dimensions lower to `i64` scalars whatever their type. The value is converted through the type whose axes are
    /// static wherever either type is static. Narrowing a bounded dynamic axis to a static extent slices the physical
    /// buffer via [`lower_refined_region_outputs`]. Then, widening a static axis to a bounded dynamic one, or moving a
    /// dynamic axis to another identity with another physical bound, pads or slices it and restores its runtime size
    /// via [`lower_refined_region_input`]. Neither conversion checks runtime extents. Checked casts and guards validate
    /// the relationship first, and unchecked casts from transforms carry a proof of the relationship and dependencies
    /// on the values that justify it. Both conversions operate on the static physical buffer of the whole value, so a
    /// conversion of any axis is rejected when either type has an unbounded dynamic axis, whereas a value whose tensor
    /// type does not change is returned unchanged even when it has unbounded axes.
    fn lower_cast_shape<'b, 'c: 'b, 't: 'c>(
        &self,
        value: ValueRef<'b, 'c, 't>,
        output_type: &Type,
        block: &mut BlockRef<'b, 'c, 't>,
        mlir_context: &'c MlirContext<'t>,
        location: LocationRef<'c, 't>,
    ) -> Result<ValueRef<'b, 'c, 't>, Error>;
}

impl TypeCastLoweringExtension for Type {
    fn lower_cast_shape<'b, 'c: 'b, 't: 'c>(
        &self,
        value: ValueRef<'b, 'c, 't>,
        output_type: &Type,
        block: &mut BlockRef<'b, 'c, 't>,
        mlir_context: &'c MlirContext<'t>,
        location: LocationRef<'c, 't>,
    ) -> Result<ValueRef<'b, 'c, 't>, Error> {
        // Converting any axis materializes the static physical buffer of the whole value, which needs a finite physical
        // bound for every dynamic axis of both types, including axes that this conversion leaves unchanged.
        if let (Type::Array(input), Type::Array(output)) = (self, output_type) {
            let dimension_pairs =
                input.shape().dimensions().iter().zip(output.shape().dimensions()).collect::<Vec<_>>();
            let changed_axis = dimension_pairs.iter().position(|pair| match pair {
                (Dimension::Static(_), Dimension::Static(_)) => false,
                (Dimension::Dynamic(input), Dimension::Dynamic(output)) => {
                    input.bounds().upper() != output.bounds().upper()
                }
                _ => true,
            });
            let unbounded_dimension = |axis: usize| {
                let (input, output) = dimension_pairs[axis];
                [input, output].into_iter().find(|dimension| dimension.bounds().upper().is_none())
            };
            if let Some(changed_axis) = changed_axis {
                if let Some(dimension) = unbounded_dimension(changed_axis) {
                    return Err(Error::Lowering(LoweringError::UnsupportedOperation {
                        operation: CAST_OPERATION_NAME.to_string(),
                        reason: format!(
                            "shape conversion along axis {changed_axis} requires a finite physical bound, but that \
                             axis has unbounded dimension `{dimension}`",
                        ),
                    }));
                }
                if let Some((axis, dimension)) = (0..dimension_pairs.len())
                    .find_map(|axis| unbounded_dimension(axis).map(|dimension| (axis, dimension)))
                {
                    return Err(Error::Lowering(LoweringError::UnsupportedOperation {
                        operation: CAST_OPERATION_NAME.to_string(),
                        reason: format!(
                            "shape conversion along axis {changed_axis} requires finite physical bounds for every \
                             axis, but axis {axis} has unbounded dimension `{dimension}`",
                        ),
                    }));
                }
            }
        }
        let intermediate_type = match (self, output_type) {
            (Type::Array(input), Type::Array(output)) if input.rank() == output.rank() => {
                let dimensions = input
                    .shape()
                    .dimensions()
                    .iter()
                    .zip(output.shape().dimensions())
                    .map(|(input, output)| match (input, output) {
                        (Dimension::Dynamic(_), Dimension::Static(_)) => output.clone(),
                        _ => input.clone(),
                    })
                    .collect();
                Type::Array(input.clone().with_shape(Shape::new(dimensions)))
            }
            _ => self.clone(),
        };
        let value = lower_refined_region_outputs(
            vec![value],
            std::slice::from_ref(self),
            std::slice::from_ref(&intermediate_type),
            block,
            mlir_context,
            location,
        )?
        .remove(0);
        lower_refined_region_input(value, &intermediate_type, output_type, block, mlir_context, location)
    }
}

/// Lowering of conversions to the layout of an [`ArrayType`].
pub(crate) trait ArrayTypeLayoutConversionLoweringExtension {
    /// Converts the lowered `value`, whose type has the shape of this type but another layout, to the physical layout
    /// of this type, which must name one. The `LayoutConstraint` custom call that enforces the layout takes a static
    /// physical buffer, so the logical sizes of any bounded dynamic axes are kept on the converted value while that
    /// buffer is exposed and are restored after its allocation is constrained. No padding becomes logical data.
    fn lower_layout_conversion<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        lowering_context: &mut LoweringContext<'b, 'c, 't, O>,
        value: ValueRef<'b, 'c, 't>,
    ) -> Result<ValueRef<'b, 'c, 't>, Error>;
}

impl ArrayTypeLayoutConversionLoweringExtension for ArrayType {
    fn lower_layout_conversion<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        lowering_context: &mut LoweringContext<'b, 'c, 't, O>,
        value: ValueRef<'b, 'c, 't>,
    ) -> Result<ValueRef<'b, 'c, 't>, Error> {
        let physical_type = self.physical_bound_type()?;
        let physical = self.lower_physical_storage(
            value,
            &mut lowering_context.block(),
            lowering_context.mlir_context(),
            lowering_context.location(),
        )?;
        let result = physical_type.lower_layout_constraint(
            physical,
            &mut lowering_context.block(),
            lowering_context.location(),
        )?;
        let sources = (0..self.rank()).map(|axis| (value, axis)).collect::<Vec<_>>();
        self.restore_dynamic_dimensions(
            result,
            &sources,
            &mut lowering_context.block(),
            lowering_context.mlir_context(),
            lowering_context.location(),
        )
    }
}

/// Lowering of a [`CastOperation`] in any of its type universes.
trait CastOperationLoweringExtension<T> {
    /// Lowers the same complete [`CastOperation`] contract for native and array IR type families. Witness producers are
    /// explicit dependencies even for unchecked casts. A [checked](CastOperation::is_checked) cast is also ordered
    /// after preceding assertions, because its dependency barrier consumes the current assertion token, without
    /// advancing it, whether or not the cast emits a check of its own. A checked cast emits no check when the actual
    /// input types prove its relationship. An unchecked cast never consumes the assertion token.
    fn lower_to_mlir<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        lowering_context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[T],
        output_types: &[T],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error>;
}

impl<T: CastType + Into<Type>> CastOperationLoweringExtension<T> for CastOperation<T> {
    fn lower_to_mlir<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        lowering_context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[T],
        output_types: &[T],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        check_count!("output", output_types, 1, ProgramError);
        if input_values.is_empty() || input_types.is_empty() {
            return Err(ProgramError::InvalidInputCount {
                expected: 1,
                actual: input_values.len().min(input_types.len()),
            }
            .into());
        }
        // A checked cast is ordered after preceding assertions even when the actual types prove its relationship and no
        // check is emitted, so the dependency barrier follows the mode rather than the emitted check. Binding
        // normalizes proven casts to unchecked ones, so this only affects casts staged directly through a program
        // builder.
        if self.is_checked() && T::infer_cast_output_type(self, input_types).map_err(ProgramError::from)?.1.is_none() {
            // Check the source and output declarations against the same first input to preserve its nominal bindings.
            let declared_types = std::iter::once(self.output_type())
                .chain(self.input_types())
                .cloned()
                .map(Into::into)
                .collect::<Vec<_>>();
            let values = std::iter::once(input_values[0]).chain(input_values.iter().copied()).collect::<Vec<_>>();
            let actual_types = std::iter::once(input_types[0].clone())
                .chain(input_types.iter().cloned())
                .map(Into::into)
                .collect::<Vec<_>>();
            let (mut block, context, location) =
                (lowering_context.block(), lowering_context.mlir_context(), lowering_context.location());
            lower_type_relationship_checks(
                CAST_OPERATION_NAME,
                &format!("in `{CAST_OPERATION_NAME}`"),
                &declared_types,
                &values,
                &actual_types,
                lowering_context.effect_tokens_mut(),
                &mut block,
                context,
                location,
            )?;
        }
        let values = lower_dependency_barrier(
            input_values,
            if self.is_checked() { lowering_context.effect_tokens().ordered_assertion() } else { None },
            &mut lowering_context.block(),
            lowering_context.location(),
        )?;
        let value = values[0];
        let input_type = &input_types[0].clone().into();
        let output_type = &output_types[0].clone().into();
        let value = input_type.lower_cast_shape(
            value,
            output_type,
            &mut lowering_context.block(),
            lowering_context.mlir_context(),
            lowering_context.location(),
        )?;
        let (Type::Array(input_type), Type::Array(output_type)) = (input_type, output_type) else {
            return Ok(vec![value]);
        };
        let mut result = value;
        if output_type.layout().is_some() && output_type.layout() != input_type.layout() {
            // An input that already declares the requested layout was constrained by its producer.
            result = output_type.lower_layout_conversion(lowering_context, value)?;
        }
        if let Some(sharding) = output_type.sharding()
            && cast_changes_explicit_placement(input_type, output_type)
        {
            result = lowering_context.lower_sharding_constraint(
                sharding,
                result,
                OpenDimensions::All,
                &mut lowering_context.block(),
                lowering_context.location(),
            )?;
        }
        Ok(vec![result])
    }
}

/// Returns whether a cast from `input_type` to `output_type` changes the placement that the type system tracks over
/// explicit mesh axes and therefore emits a sharding constraint carrying its complete output sharding, like
/// [`ReshardOperation`](ryft_core::ReshardOperation). Carrying an existing sharding forward requests no redistribution,
/// and an output without a sharding is untracked rather than replicated. Type inference guarantees that the placement
/// over auto and manual axes is unchanged, as documented on [`CastOperation`](ryft_core::CastOperation), so the emitted
/// constraint never contradicts the type the program was checked against.
fn cast_changes_explicit_placement(input_type: &ArrayType, output_type: &ArrayType) -> bool {
    let Some(output_sharding) = output_type.sharding() else {
        return false;
    };
    let has_explicit_axis =
        |sharding: &Sharding| sharding.mesh().axes().iter().any(|axis| axis.r#type() == MeshAxisType::Explicit);
    match input_type.sharding() {
        None => has_explicit_axis(output_sharding),
        Some(input_sharding) if input_sharding.mesh() != output_sharding.mesh() => {
            has_explicit_axis(input_sharding) || has_explicit_axis(output_sharding)
        }
        Some(input_sharding) => input_sharding.conflicts_on_explicit_axes_with(output_sharding),
    }
}

/// Widens BF16 to F64 exactly, including subnormals that a native conversion through F32 can flush to zero.
pub(in crate::operations) fn lower_bf16_to_f64<'b, 'c: 'b, 't: 'c>(
    input: ValueRef<'b, 'c, 't>,
    input_type: &ArrayType,
    block: &mut BlockRef<'b, 'c, 't>,
    mlir_context: &'c MlirContext<'t>,
    location: LocationRef<'c, 't>,
) -> Result<ValueRef<'b, 'c, 't>, Error> {
    let bits_type = input_type.clone().with_data_type(DataType::U16);
    let bits_tensor = bits_type.lower(mlir_context, location)?;
    let output_type = input_type.clone().with_data_type(DataType::F64);
    let output_tensor = output_type.lower(mlir_context, location)?;
    let native = block.append_operation(stable_hlo::convert(input, output_tensor, location)?)?.result(0)?.as_ref();

    // A BF16 subnormal has magnitude equal to its seven fraction bits times 2^-133. Read the bits as integers
    // before any floating-point arithmetic, and reapply the sign to preserve negative subnormals and negative zero.
    let bits = block
        .append_operation(stable_hlo::bitcast_convert(input, bits_tensor, location)?)?
        .result(0)?
        .as_ref();
    let absolute = block.append_operation(stable_hlo::abs(input, location)?)?.result(0)?.as_ref();
    let magnitude = block
        .append_operation(stable_hlo::bitcast_convert(absolute, bits_tensor, location)?)?
        .result(0)?
        .as_ref();
    let smallest_normal = ArrayType::scalar(DataType::U16).lower_i64_splat(128, block, location)?;
    let smallest_normal = broadcast_scalar_like(smallest_normal, magnitude, &bits_type, block, location)?;
    let subnormal = ComparisonDirection::LessThan.lower_comparison(magnitude, smallest_normal, block, location)?;
    let negative = ComparisonDirection::NotEqual.lower_comparison(bits, magnitude, block, location)?;
    let fraction = block
        .append_operation(stable_hlo::convert(magnitude, output_tensor, location)?)?
        .result(0)?
        .as_ref();
    let unit = ArrayType::scalar(DataType::F64).lower_f64_splat(2f64.powi(-133), block, location)?;
    let unit = broadcast_scalar_like(unit, fraction, &output_type, block, location)?;
    let scaled = block.append_operation(stable_hlo::multiply(fraction, unit, location)?)?.result(0)?.as_ref();
    let negated = block.append_operation(stable_hlo::negate(scaled, location)?)?.result(0)?.as_ref();
    let signed = block
        .append_operation(stable_hlo::select(negative, negated, scaled, location)?)?
        .result(0)?
        .as_ref();
    Ok(block
        .append_operation(stable_hlo::select(subnormal, signed, native, location)?)?
        .result(0)?
        .as_ref())
}

/// Preserves rounding information in an intermediate `f32` before conversion to a lower precision float.
/// An inexact intermediate is truncated toward zero and its low significand bit is set, preventing a second
/// nearest-even rounding from mistaking a value adjacent to a destination midpoint for the midpoint itself.
pub(in crate::operations) fn lower_conversion_round_to_odd<'b, 'c: 'b, 't: 'c>(
    input: ValueRef<'b, 'c, 't>,
    input_type: &ArrayType,
    block: &mut BlockRef<'b, 'c, 't>,
    mlir_context: &'c MlirContext<'t>,
    location: LocationRef<'c, 't>,
) -> Result<ValueRef<'b, 'c, 't>, Error> {
    let float_type = input_type.clone().with_data_type(DataType::F32).lower(mlir_context, location)?;
    let float = block.append_operation(stable_hlo::convert(input, float_type, location)?)?;
    let float = float.result(0)?.as_ref();
    // The intermediate rounding is observable here. Prevent excess precision optimizations from cancelling
    // the narrowing and widening pair and incorrectly proving that the original conversion was exact.
    let float = block.append_operation(stable_hlo::optimization_barrier(&[float], location)?)?;
    let float = float.result(0)?.as_ref();
    let recovered =
        block.append_operation(stable_hlo::convert(float, input_type.lower(mlir_context, location)?, location)?)?;
    let recovered = recovered.result(0)?.as_ref();
    let comparison_type = if input_type.data_type().is_floating_point() {
        stable_hlo::ComparisonType::Float
    } else if input_type.data_type().is_signed() {
        stable_hlo::ComparisonType::Signed
    } else {
        stable_hlo::ComparisonType::Unsigned
    };
    let inexact = block.append_operation(stable_hlo::compare(
        input,
        recovered,
        stable_hlo::ComparisonDirection::NotEqual,
        comparison_type,
        location,
    )?)?;
    let inexact = inexact.result(0)?.as_ref();
    let increased = block.append_operation(stable_hlo::compare(
        recovered,
        input,
        stable_hlo::ComparisonDirection::GreaterThan,
        comparison_type,
        location,
    )?)?;
    let mut increased = increased.result(0)?.as_ref();
    if input_type.data_type().is_signed() || input_type.data_type().is_floating_point() {
        let zero = if input_type.data_type().is_signed() {
            // An integer XOR with itself yields zeros with the same runtime extents.
            block.append_operation(stable_hlo::xor(input, input, location)?)?.result(0)?.as_ref()
        } else {
            let zero = ArrayType::scalar(input_type.data_type()).lower_i64_splat(0, block, location)?;
            broadcast_scalar_like(zero, input, input_type, block, location)?
        };
        let negative = block.append_operation(stable_hlo::compare(
            input,
            zero,
            stable_hlo::ComparisonDirection::LessThan,
            comparison_type,
            location,
        )?)?;
        let decreased = block.append_operation(stable_hlo::compare(
            recovered,
            input,
            stable_hlo::ComparisonDirection::LessThan,
            comparison_type,
            location,
        )?)?;
        let direction = block.append_operation(stable_hlo::select(
            negative.result(0)?.as_ref(),
            decreased.result(0)?.as_ref(),
            increased,
            location,
        )?)?;
        increased = direction.result(0)?.as_ref();
    }
    let bits_type = input_type.clone().with_data_type(DataType::U32).lower(mlir_context, location)?;
    let bits = block
        .append_operation(stable_hlo::bitcast_convert(float, bits_type, location)?)?
        .result(0)?
        .as_ref();
    // Round toward zero by one F32 bit wherever the intermediate rounded away from zero, then set the low bit of
    // every inexact intermediate. Converting the predicates gives zero or one in the original runtime shape.
    let decrement = block.append_operation(stable_hlo::convert(increased, bits_type, location)?)?.result(0)?.as_ref();
    let sticky = block.append_operation(stable_hlo::convert(inexact, bits_type, location)?)?.result(0)?.as_ref();
    let truncated = block.append_operation(stable_hlo::subtract(bits, decrement, location)?)?.result(0)?.as_ref();
    let mut rounded = block.append_operation(stable_hlo::or(truncated, sticky, location)?)?.result(0)?.as_ref();
    if input_type.data_type() == DataType::F64 {
        // CPU floating-point modes may flush subnormal f32 results during the initial narrowing. Construct these
        // encodings directly from f64 bits instead. Shift the exact significand to f32 subnormal precision and
        // jam every discarded nonzero bit into its low bit, without any floating-point arithmetic.
        let wide_type = input_type.clone().with_data_type(DataType::U64);
        let wide_tensor_type = wide_type.lower(mlir_context, location)?;
        let source_bits = block.append_operation(stable_hlo::bitcast_convert(input, wide_tensor_type, location)?)?;
        let source_bits = source_bits.result(0)?.as_ref();
        let scalar_type = ArrayType::scalar(DataType::U64);
        let mut splat = |value| -> Result<ValueRef<'b, 'c, 't>, Error> {
            let scalar = scalar_type.lower_i64_splat(value, block, location)?;
            broadcast_scalar_like(scalar, source_bits, &wide_type, block, location)
        };
        let magnitude_mask = splat(i64::MAX)?;
        let exponent_shift = splat(52)?;
        // The smallest normal f32 has f64 biased exponent 1023 - 126 = 897. Its subnormal unit is 2^-149,
        // so an f64 significand at biased exponent `e` needs a right shift of 1023 + 52 - 149 - e = 926 - e.
        let smallest_normal_exponent = splat(897)?;
        let shift_offset = splat(926)?;
        let mantissa_mask = splat((1i64 << 52) - 1)?;
        let implicit_bit = splat(1i64 << 52)?;
        let wide_one = splat(1)?;
        let wide_zero = splat(0)?;
        let sign_shift = splat(32)?;
        let sign_mask = splat(1i64 << 31)?;
        let magnitude = block.append_operation(stable_hlo::and(source_bits, magnitude_mask, location)?)?;
        let magnitude = magnitude.result(0)?.as_ref();
        let exponent = block.append_operation(stable_hlo::shift_right_logical(magnitude, exponent_shift, location)?)?;
        let exponent = exponent.result(0)?.as_ref();
        let mantissa = block.append_operation(stable_hlo::and(magnitude, mantissa_mask, location)?)?;
        let mantissa = mantissa.result(0)?.as_ref();
        let significand = block.append_operation(stable_hlo::or(mantissa, implicit_bit, location)?)?;
        let significand = significand.result(0)?.as_ref();
        let shift = block.append_operation(stable_hlo::subtract(shift_offset, exponent, location)?)?;
        let shift = shift.result(0)?.as_ref();
        let truncated = block.append_operation(stable_hlo::shift_right_logical(significand, shift, location)?)?;
        let truncated = truncated.result(0)?.as_ref();
        let discarded_mask = block.append_operation(stable_hlo::shift_left(wide_one, shift, location)?)?;
        let discarded_mask = discarded_mask.result(0)?.as_ref();
        let discarded_mask = block.append_operation(stable_hlo::subtract(discarded_mask, wide_one, location)?)?;
        let discarded_mask = discarded_mask.result(0)?.as_ref();
        let discarded = block.append_operation(stable_hlo::and(significand, discarded_mask, location)?)?;
        let discarded = discarded.result(0)?.as_ref();
        let sticky = block.append_operation(stable_hlo::compare(
            discarded,
            wide_zero,
            stable_hlo::ComparisonDirection::NotEqual,
            stable_hlo::ComparisonType::Unsigned,
            location,
        )?)?;
        let sticky = sticky.result(0)?.as_ref();
        let sticky = block.append_operation(stable_hlo::convert(sticky, wide_tensor_type, location)?)?;
        let sticky = sticky.result(0)?.as_ref();
        let subnormal = block.append_operation(stable_hlo::or(truncated, sticky, location)?)?;
        let subnormal = subnormal.result(0)?.as_ref();
        // A shift beyond 63 bits gives zero and an all-ones discarded mask, so every nonzero tiny f64 jams to
        // the smallest f32 subnormal. Clear that sticky bit only for an exact signed zero.
        let is_zero = block.append_operation(stable_hlo::compare(
            magnitude,
            wide_zero,
            stable_hlo::ComparisonDirection::Equal,
            stable_hlo::ComparisonType::Unsigned,
            location,
        )?)?;
        let is_zero = is_zero.result(0)?.as_ref();
        let subnormal = block.append_operation(stable_hlo::select(is_zero, wide_zero, subnormal, location)?)?;
        let subnormal = subnormal.result(0)?.as_ref();
        let sign = block.append_operation(stable_hlo::shift_right_logical(source_bits, sign_shift, location)?)?;
        let sign = sign.result(0)?.as_ref();
        let sign = block.append_operation(stable_hlo::and(sign, sign_mask, location)?)?;
        let sign = sign.result(0)?.as_ref();
        let subnormal = block.append_operation(stable_hlo::or(subnormal, sign, location)?)?;
        let subnormal = subnormal.result(0)?.as_ref();
        let subnormal = block.append_operation(stable_hlo::convert(
            subnormal,
            input_type.clone().with_data_type(DataType::U32).lower(mlir_context, location)?,
            location,
        )?)?;
        let subnormal = subnormal.result(0)?.as_ref();
        let is_subnormal = block.append_operation(stable_hlo::compare(
            exponent,
            smallest_normal_exponent,
            stable_hlo::ComparisonDirection::LessThan,
            stable_hlo::ComparisonType::Unsigned,
            location,
        )?)?;
        let is_subnormal = is_subnormal.result(0)?.as_ref();
        let corrected = block.append_operation(stable_hlo::select(is_subnormal, subnormal, rounded, location)?)?;
        let corrected = corrected.result(0)?.as_ref();
        rounded = corrected;
    }
    // Saturating cast-back cannot detect the inexact representation of the largest positive integer. Its rounded
    // power of two is nevertheless already the correct result for both destination formats, far from a midpoint.
    let result = block.append_operation(stable_hlo::bitcast_convert(rounded, float_type, location)?)?;
    Ok(result.result(0)?.as_ref())
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, OnceLock};

    use half::{bf16, f16};
    use indoc::{formatdoc, indoc};
    use pretty_assertions::assert_eq;
    use ryft_core::{
        Add, AddOperation, Array as CoreArray, AssertOperation, BatchAxis, BatchedProgram, CallOperation, Cast,
        ConditionOperation, ConvertElementType, CustomCallOperation, Device, DeviceMesh, DimensionBounds,
        DimensionFromScalar, DimensionToScalar, DimensionType, DimensionVariable, DomainTracingContext, EffectClass,
        Error as CoreError, GuardOperation, Layout, LogicalMesh, MeshAxis, Operation as CoreOperation, Placeholder,
        Placement, PrintOperation, ProgramBatchingOutputAxesPolicy, ProgramBuilder as ArrayIrProgramBuilder,
        ProjectedValue, ReducePrecision, ScanOperation, ShardMap, ShardMapOptions, ShardingDimension, ShardingError,
        StaticShape, StridedLayout, Tile, TileDimension, TiledLayout, Tracer as CoreTracer, TracingContext, TypeError,
        Typed, ValueProjection, WhileOperation,
    };
    use ryft_mlir::{Location, OperationResultRef};
    use ryft_pjrt::extensions::ffi::{
        FfiCallFrame, FfiError, FfiExecutionStage, FfiHandler, FfiHandlerTraits, FfiInput, FfiOutput, FfiTypeId,
        XLA_FFI_CallFrame, XLA_FFI_Error, XLA_FFI_Handler,
    };
    use ryft_pjrt::{BufferType, ExecutionDeviceInputs, ExecutionInput, Program as PjrtProgram};

    use crate::lowering::contexts::ProgramLoweringContext;
    use crate::lowering::tests::{
        MixedValue, ProgramBuilder, dynamic_dimension, execute_mixed_program, shard_map_module, test_manual_mesh,
        unproject_plain_program,
    };
    use crate::operations::Operation;
    use crate::operations::debugging::with_captured_prints;
    use crate::sessions::tests::{domain_mesh, f32_vector, read_first_shard};
    use crate::tests::{
        cpu_client, execution_client, replicated_array, test_compilation_options, values_from_bytes, values_to_bytes,
    };
    use crate::{
        Array, ArrayConstant, ArrayTracer, Constant, FromPjrt, Options, ProgramLoweringExtension,
        ProgramLoweringOptions, Session, ToPjrt, Tracer,
    };

    use super::*;

    /// Compiles `module` with one SPMD partition per CPU device, executes it once with one `f64` input buffer of
    /// `dimensions` per device holding that device's entry of `shards`, and returns every device's single `f64` output
    /// as its elements in logical row-major order together with its physical layout.
    #[allow(deprecated)] // Inspect the physical output layout, independently of the declared array type.
    fn execute_sharded_module(
        module: &str,
        shards: &[Vec<f64>],
        dimensions: &[u64],
    ) -> Result<Vec<(Vec<f64>, ryft_pjrt::Layout)>, ryft_pjrt::Error> {
        let client = cpu_client(shards.len());
        let executable = client.compile(
            &PjrtProgram::Mlir { bytecode: module.as_bytes().to_vec() },
            &test_compilation_options(client, Some(shards.len())),
        )?;
        let devices = executable.addressable_devices()?;
        assert_eq!(devices.len(), shards.len());
        let inputs = devices
            .iter()
            .zip(shards)
            .map(|(device, shard)| {
                let buffer = client.buffer(
                    values_to_bytes(shard).as_slice(),
                    BufferType::F64,
                    dimensions,
                    None,
                    device.clone(),
                    None,
                )?;
                Ok(vec![ExecutionInput { buffer: Arc::new(buffer), donatable: false }])
            })
            .collect::<Result<Vec<_>, ryft_pjrt::Error>>()?;
        let outputs = executable
            .execute(
                inputs.iter().map(|inputs| ExecutionDeviceInputs { inputs, ..Default::default() }).collect(),
                Vec::new(),
                0,
                None,
                Some(file!()),
                None,
                None,
                &[],
            )?
            .block_until_ready()?;
        outputs
            .iter()
            .map(|output| {
                assert_eq!(output.outputs.len(), 1);
                let output = &output.outputs[0];
                let layout = output.layout()?;
                let bytes = output
                    .copy_to_host(Some(ryft_pjrt::Layout::dense_major_to_minor(output.dimensions()?.len())))?
                    .r#await()?;
                Ok((values_from_bytes::<f64>(bytes.as_slice()), layout))
            })
            .collect()
    }

    #[test]
    fn test_convert_element_type_operation_lower() -> Result<(), Error> {
        let mut builder = ProgramBuilder::new();
        let input = builder.add_input(ArrayType::new_static(DataType::F32, [3]));
        let output = builder.add_instruction(
            ConvertElementTypeOperation::<ArrayType>::new(DataType::F8E4M3FN, false),
            Vec::new(),
            vec![input],
            None,
        )?[0];
        let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            vec![output],
            vec![Placeholder],
            vec![Placeholder],
        )?;
        let program = unproject_plain_program(program);
        assert_eq!(
            program.to_rendered_mlir("main", &ProgramLoweringOptions::new().without_pruning())?,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<3xf32>) -> tensor<3xf8E4M3FN> {
                    %0 = stablehlo.convert %arg0 : (tensor<3xf32>) -> tensor<3xf8E4M3FN>
                    return %0 : tensor<3xf8E4M3FN>
                  }
                }
            "#},
        );

        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let input =
            replicated_array(&session, &mesh, DataType::F32, &[4], &values_to_bytes(&[0.5f32, 1.25, 2.0, 3.75]));
        let output = input.convert_element_type(DataType::F8E4M3FN)?;
        assert_eq!(output.copy_to_host_bytes()?, vec![0x30, 0x3a, 0x40, 0x47]);
        Ok(())
    }

    #[test]
    fn test_convert_element_type_operation_lower_bitcast() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let input = replicated_array(&session, &mesh, DataType::F32, &[2], &values_to_bytes(&[1f32, -0.0]));
        let integers = input.bitcast_element_type(DataType::I32)?;
        assert_eq!(integers.copy_to_host()?.elements::<i32>()?, vec![0x3f800000, i32::MIN]);

        // A narrower element type appends a trailing axis that splits each element's bits, starting from the least
        // significant ones, and widening removes that axis and restores the original bits.
        let halves = input.bitcast_element_type(DataType::U16)?;
        assert_eq!(halves.shape().dimensions(), &[2, 2]);
        assert_eq!(halves.copy_to_host()?.elements::<u16>()?, vec![0x0000, 0x3f80, 0x0000, 0x8000]);
        let restored = halves.bitcast_element_type(DataType::F32)?;
        assert_eq!(restored.shape().dimensions(), &[2]);
        assert_eq!(restored.copy_to_host_bytes()?, values_to_bytes(&[1f32, -0.0]));
        Ok(())
    }

    #[test]
    fn test_convert_element_type_operation_lower_bitcast_one_bit() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        // One-bit targets split a byte into eight elements ordered from the least significant bit.
        let input = replicated_array(&session, &mesh, DataType::U8, &[], &[0xab]);
        for data_type in [DataType::I1, DataType::U1] {
            let bits = input.bitcast_element_type(data_type)?;
            assert_eq!(bits.shape().dimensions(), &[8]);
            assert_eq!(bits.copy_to_host_bytes()?, vec![1, 1, 0, 1, 0, 1, 0, 1], "{data_type}");
            let restored = bits.bitcast_element_type(DataType::U8)?;
            assert_eq!(restored.copy_to_host_bytes()?, vec![0xab], "{data_type}");
        }
        let pair = replicated_array(&session, &mesh, DataType::U2, &[], &[3]);
        let bits = pair.bitcast_element_type(DataType::U1)?;
        assert_eq!(bits.copy_to_host_bytes()?, vec![1, 1]);
        let restored = bits.bitcast_element_type(DataType::U2)?;
        assert_eq!(restored.copy_to_host_bytes()?, vec![3]);
        Ok(())
    }

    #[test]
    fn test_convert_element_type_operation_lower_bitcast_unbounded_dimensions() -> Result<(), Error> {
        let input_type = ArrayType::new(DataType::F32, Shape::new(vec![dynamic_dimension("size", None)]));
        let mut builder = ProgramBuilder::new();
        let input = builder.add_input(input_type.clone());
        let output = builder.add_instruction(
            ConvertElementTypeOperation::<ArrayType>::new(DataType::I32, true),
            Vec::new(),
            vec![input],
            None,
        )?[0];
        let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            vec![output],
            vec![Placeholder],
            vec![Placeholder],
        )?;
        let program = unproject_plain_program(program);
        assert_eq!(
            program.to_rendered_mlir("main", &ProgramLoweringOptions::new().without_pruning())?,
            indoc! {r#"
            module {
              func.func @main(%arg0: tensor<?xf32>) -> tensor<?xi32> {
                %0 = stablehlo.bitcast_convert %arg0 : (tensor<?xf32>) -> tensor<?xi32>
                return %0 : tensor<?xi32>
              }
            }
        "#},
        );
        let mut builder = ProgramBuilder::new();
        let input = builder.add_input(input_type);
        let output = builder.add_instruction(
            ConvertElementTypeOperation::<ArrayType>::new(DataType::U16, true),
            Vec::new(),
            vec![input],
            None,
        )?[0];
        let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            vec![output],
            vec![Placeholder],
            vec![Placeholder],
        )?;
        let program = unproject_plain_program(program);
        assert!(matches!(
            program.to_rendered_mlir("main", &ProgramLoweringOptions::new().without_pruning()),
            Err(Error::Lowering(LoweringError::UnsupportedOperation { reason, .. }))
                if reason == "width-changing bitcast with an unbounded dynamic dimension",
        ));
        Ok(())
    }

    #[test]
    fn test_convert_element_type_operation_lower_bitcast_fp6() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let encodings = (0u8..64).collect::<Vec<_>>();
        for (data_type, other_data_type) in
            [(DataType::F6E2M3FN, DataType::F6E3M2FN), (DataType::F6E3M2FN, DataType::F6E2M3FN)]
        {
            let input = replicated_array(&session, &mesh, data_type, &[64], &encodings);

            // Same-width reinterpretation preserves the complete encoding, including both signed zeros.
            let output = input.bitcast_element_type(other_data_type)?;
            assert_eq!(output.shape().dimensions(), &[64]);
            assert_eq!(output.copy_to_host_bytes()?, encodings, "{data_type} to {other_data_type}");

            // Packing uses six logical bits, not the eight-bit host carrier. Splitting appends exactly six one-bit
            // or three two-bit elements, ordered from the least significant bits, and widening removes that axis.
            for (pieces_type, bit_width) in [(DataType::U1, 1), (DataType::U2, 2)] {
                let pieces = input.bitcast_element_type(pieces_type)?;
                let piece_count = 6 / bit_width;
                let expected = encodings
                    .iter()
                    .flat_map(|&encoding| {
                        (0..piece_count).map(move |piece| (encoding >> (piece * bit_width)) & ((1 << bit_width) - 1))
                    })
                    .collect::<Vec<_>>();
                assert_eq!(pieces.shape().dimensions(), &[64, piece_count]);
                assert_eq!(pieces.copy_to_host_bytes()?, expected, "{data_type} to {pieces_type}");
                let restored = pieces.bitcast_element_type(data_type)?;
                assert_eq!(restored.r#type().as_ref(), input.r#type().as_ref());
                assert_eq!(restored.copy_to_host_bytes()?, encodings, "{data_type} from {pieces_type}");
            }
        }

        // Splitting and joining a bounded dynamic FP6 array keeps its runtime extent. Its padding must not need an
        // FP6 constant, which XLA cannot materialize.
        let n = DimensionType::new("n", DimensionBounds::non_negative(Some(4))?);
        let input_type: Type = ArrayType::new(DataType::F64, Shape::new(vec![n.simplified_dimension()])).into();
        let input = MixedValue::Array(vec![1.5, -7.5, 0.25], vec![3]);
        let live_values = CoreArray::vector(vec![1.5f64, -7.5])?;
        for data_type in [DataType::F6E2M3FN, DataType::F6E3M2FN] {
            for pieces_type in [DataType::U1, DataType::U2] {
                let (_, program) = TracingContext::<Constant, Operation>::trace(
                    |inputs: Vec<CoreTracer<_>>| {
                        let value = inputs[0].convert_element_type(data_type)?;
                        let pieces = value.bitcast_element_type(pieces_type)?;
                        let restored = pieces.bitcast_element_type(data_type)?;
                        Ok(vec![
                            pieces.convert_element_type(DataType::F64)?,
                            restored.convert_element_type(DataType::F64)?,
                        ])
                    },
                    vec![input_type.clone()],
                )?;
                let value = live_values.convert_element_type(data_type)?;
                let pieces = value.bitcast_element_type(pieces_type)?.convert_element_type(DataType::F64)?;
                let restored = value.convert_element_type(DataType::F64)?;
                let piece_count = 6 / pieces_type.bit_width() as u64;
                assert_eq!(
                    execute_mixed_program(client, &program, std::slice::from_ref(&input), &[2])?,
                    vec![
                        MixedValue::Array(pieces.to_f64s(), vec![2, piece_count]),
                        MixedValue::Array(restored.to_f64s(), vec![2]),
                        MixedValue::Dimension(2),
                        MixedValue::Dimension(2),
                    ],
                    "{data_type} through {pieces_type}",
                );
            }
        }
        Ok(())
    }

    #[test]
    fn test_convert_element_type_operation_lower_bitcast_preserves_dynamic_prefix_extents() -> Result<(), Error> {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build()?.with_device_mesh(mesh.clone());
        let declared_type = ArrayType::new(
            DataType::F32,
            Shape::new(vec![Dimension::Dynamic(DimensionVariable::new("count", DimensionBounds::new(0, Some(5))?))]),
        )
        .with_sharding(Sharding::replicated(mesh.logical_mesh().clone(), 1))?;
        let mut builder = ArrayIrProgramBuilder::<Constant, Operation>::new();
        let values = builder.add_input(declared_type.into());
        let halves = builder.add_instruction(
            ConvertElementTypeOperation::<ArrayType>::new(DataType::U16, true),
            Vec::new(),
            vec![values],
            None,
        )?[0];
        let restored = builder.add_instruction(
            ConvertElementTypeOperation::<ArrayType>::new(DataType::F32, true),
            Vec::new(),
            vec![halves],
            None,
        )?[0];
        let bits = builder.add_instruction(
            ConvertElementTypeOperation::<ArrayType>::new(DataType::I1, true),
            Vec::new(),
            vec![values],
            None,
        )?[0];
        let restored_bits = builder.add_instruction(
            ConvertElementTypeOperation::<ArrayType>::new(DataType::F32, true),
            Vec::new(),
            vec![bits],
            None,
        )?[0];
        let program = builder.build::<Vec<Constant>, Vec<Constant>>(
            vec![halves, restored, bits, restored_bits],
            vec![Placeholder],
            vec![Placeholder; 4],
        )?;
        let lowered = session.lower_program(&program, 0, &Options::new(mesh.clone()))?;
        let compiled = session.compile_program(&lowered)?;
        // Splitting and joining the static bit width axis preserves an independent dynamic prefix and its live bytes.
        for count in [2usize, 4] {
            let outputs = session.execute_program(&compiled, vec![f32_vector(&session, &mesh, &vec![1.0; count])])?;
            assert_eq!(outputs[0].shape(), StaticShape::new(vec![count, 2]));
            assert_eq!(outputs[1].shape(), StaticShape::new(vec![count]));
            assert_eq!(read_first_shard::<f32>(client, &outputs[1]), vec![1.0; count]);
            assert_eq!(outputs[2].shape(), StaticShape::new(vec![count, 32]));
            assert_eq!(outputs[3].shape(), StaticShape::new(vec![count]));
            assert_eq!(read_first_shard::<f32>(client, &outputs[3]), vec![1.0; count]);
            // A single-device array has one addressable shard, whose buffer is local.
            let bytes =
                outputs[0].addressable_shards().next().unwrap().buffer().unwrap().copy_to_host(None)?.r#await()?;
            assert_eq!(bytes, values_to_bytes(&vec![1.0f32; count]));
        }
        Ok(())
    }

    #[test]
    fn test_convert_element_type_operation_lower_fp4_and_fp6_sources() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let encodings = (0u8..64).collect::<Vec<_>>();
        // Every FP6 encoding is finite. Exact F32 bytes distinguish both zeros and cover the boundary between
        // subnormal and normal values and the largest exponent, which must not be mistaken for an infinity or NaN.
        for (data_type, magnitudes) in [
            (
                DataType::F6E2M3FN,
                [
                    0f32, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0, 1.125, 1.25, 1.375, 1.5, 1.625, 1.75,
                    1.875, 2.0, 2.25, 2.5, 2.75, 3.0, 3.25, 3.5, 3.75, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5,
                ],
            ),
            (
                DataType::F6E3M2FN,
                [
                    0f32, 0.0625, 0.125, 0.1875, 0.25, 0.3125, 0.375, 0.4375, 0.5, 0.625, 0.75, 0.875, 1.0, 1.25, 1.5,
                    1.75, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0, 12.0, 14.0, 16.0, 20.0, 24.0, 28.0,
                ],
            ),
        ] {
            let input = replicated_array(&session, &mesh, data_type, &[64], &encodings);
            let output = input.convert_element_type(DataType::F32)?;
            let expected = magnitudes.into_iter().chain(magnitudes.map(|value| -value)).collect::<Vec<_>>();
            assert_eq!(output.copy_to_host_bytes()?, values_to_bytes(&expected), "{data_type}");
        }

        // Native conversions saturate the largest FP4 and FP6 encodings to the integer limits, and turn negative zero
        // into the NaN encoding of formats without negative zero. Every encoding must instead convert like its exact
        // value, including the destinations that keep the native conversion.
        for (data_type, count) in [(DataType::F4E2M1FN, 16), (DataType::F6E2M3FN, 64), (DataType::F6E3M2FN, 64)] {
            let encodings = (0..count).collect::<Vec<u8>>();
            let device_input = replicated_array(&session, &mesh, data_type, &[encodings.len()], &encodings);
            let reference_input =
                CoreArray::from_logical_bytes(ArrayType::new_static(data_type, [encodings.len()]), &encodings)?;
            for output_data_type in [
                DataType::Boolean,
                DataType::I4,
                DataType::I8,
                DataType::U8,
                DataType::I64,
                DataType::F8E4M3FNUZ,
                DataType::F8E4M3B11FNUZ,
                DataType::F8E5M2FNUZ,
                DataType::F8E8M0FNU,
                DataType::C64,
                DataType::C128,
            ] {
                assert_eq!(
                    device_input.convert_element_type(output_data_type)?.copy_to_host_bytes()?,
                    reference_input.convert_element_type(output_data_type)?.logical_bytes(),
                    "{data_type} to {output_data_type}",
                );
            }
        }
        Ok(())
    }

    #[test]
    fn test_convert_element_type_operation_lower_complex_to_boolean() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        // Purely imaginary values and NaNs in either component are nonzero, whereas signed zeros are false.
        let components = [0f32, 0.0, 0.0, 1.0, -2.0, 0.0, 0.0, f32::NAN, f32::NAN, 0.0, -0.0, -0.0];
        let input = replicated_array(&session, &mesh, DataType::C64, &[6], &values_to_bytes(&components));
        let output = input.convert_element_type(DataType::Boolean)?;
        assert_eq!(output.copy_to_host_bytes()?, vec![0, 1, 1, 1, 1, 0]);
        Ok(())
    }

    #[test]
    fn test_convert_element_type_operation_lower_sub_byte_integers() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);

        // The same physical bit represents -1 for I1 and +1 for U1 and Boolean.
        for (data_type, expected) in
            [(DataType::I1, vec![0f32, -1.0]), (DataType::U1, vec![0f32, 1.0]), (DataType::Boolean, vec![0f32, 1.0])]
        {
            let input = replicated_array(&session, &mesh, data_type, &[2], &[0, 1]);
            let output = input.convert_element_type(DataType::F32)?;
            assert_eq!(output.copy_to_host()?.elements::<f32>()?, expected, "{data_type}");
        }

        // Real inputs truncate and saturate to the logical one-bit range, unlike Boolean truthiness.
        let values = [0f32, 1.9, 2.0, 3.0, -1.9, -2.0, 128.0, -129.0];
        let input = replicated_array(&session, &mesh, DataType::F32, &[values.len()], &values_to_bytes(&values));
        for (data_type, expected) in [
            (DataType::I1, vec![0u8, 0, 0, 0, 1, 1, 0, 1]),
            (DataType::U1, vec![0, 1, 1, 1, 0, 0, 1, 0]),
            (DataType::Boolean, vec![0, 1, 1, 1, 1, 1, 1, 1]),
        ] {
            let output = input.convert_element_type(data_type)?;
            assert_eq!(output.copy_to_host_bytes()?, expected, "{data_type}");
        }

        // Integer inputs keep only their lowest bit.
        let integers = [-129i32, -2, -1, 0, 1, 2, 128, 129];
        let input = replicated_array(&session, &mesh, DataType::I32, &[integers.len()], &values_to_bytes(&integers));
        for data_type in [DataType::I1, DataType::U1] {
            let output = input.convert_element_type(data_type)?;
            assert_eq!(output.copy_to_host_bytes()?, vec![1, 0, 1, 0, 1, 0, 0, 1], "{data_type}");
        }

        // Wider carriers also saturate at their logical limits, including infinities, and NaNs convert to zero.
        let values = [
            -129f32,
            -9.0,
            -8.0,
            -3.0,
            -2.0,
            -1.9,
            0.0,
            1.0,
            2.0,
            3.0,
            7.0,
            8.0,
            15.0,
            16.0,
            127.0,
            128.0,
            255.0,
            256.0,
            f32::NEG_INFINITY,
            f32::INFINITY,
            f32::NAN,
        ];
        let input = replicated_array(&session, &mesh, DataType::F32, &[values.len()], &values_to_bytes(&values));
        for (data_type, expected) in [
            (DataType::I2, vec![2u8, 2, 2, 2, 2, 3, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 1, 0]),
            (DataType::I4, vec![8, 8, 8, 13, 14, 15, 0, 1, 2, 3, 7, 7, 7, 7, 7, 7, 7, 7, 8, 7, 0]),
            (DataType::U2, vec![0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 3, 3, 3, 3, 3, 3, 3, 3, 0, 3, 0]),
            (DataType::U4, vec![0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 7, 8, 15, 15, 15, 15, 15, 15, 0, 15, 0]),
        ] {
            let output = input.convert_element_type(data_type)?;
            assert_eq!(output.copy_to_host_bytes()?, expected, "{data_type}");
        }
        Ok(())
    }

    #[test]
    fn test_convert_element_type_operation_lower_finite_formats() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);

        // Formats without infinities or NaNs saturate infinities and finite overflow, and NaNs select the positive
        // maximum. Unsigned F8E8M0FNU has a NaN but no zero or sign, so zeros, negative values, infinities, and NaNs
        // all map to its NaN encoding.
        let values = [0f32, -0.0, 1.0, -1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 100.0, -100.0];
        let input = replicated_array(&session, &mesh, DataType::F32, &[values.len()], &values_to_bytes(&values));
        for (data_type, expected) in [
            (DataType::F4E2M1FN, vec![0x00u8, 0x08, 0x02, 0x0a, 0x07, 0x07, 0x0f, 0x07, 0x0f]),
            (DataType::F6E2M3FN, vec![0x00, 0x20, 0x08, 0x28, 0x1f, 0x1f, 0x3f, 0x1f, 0x3f]),
            (DataType::F6E3M2FN, vec![0x00, 0x20, 0x0c, 0x2c, 0x1f, 0x1f, 0x3f, 0x1f, 0x3f]),
            (DataType::F8E8M0FNU, vec![0xff, 0xff, 0x7f, 0xff, 0xff, 0xff, 0xff, 0x86, 0xff]),
        ] {
            let output = input.convert_element_type(data_type)?;
            assert_eq!(output.copy_to_host_bytes()?, expected, "{data_type}");
        }
        Ok(())
    }

    #[test]
    fn test_convert_element_type_operation_lower_f8e8m0fnu_rounding() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);

        // The lowest midpoint lies in the F32 subnormal range. F64 inputs one step to either side of it must
        // retain their rounding direction through the intermediate narrowing to F32.
        let minimum = 2f64.powi(-127);
        let midpoint = 1.5 * minimum;
        let normal_midpoint = 3.0f64;
        let f64_values = [
            minimum.next_down(),
            minimum,
            minimum.next_up(),
            midpoint.next_down(),
            midpoint,
            midpoint.next_up(),
            normal_midpoint.next_down(),
            normal_midpoint,
            normal_midpoint.next_up(),
        ];
        let minimum = minimum as f32;
        let midpoint = midpoint as f32;
        let f32_values =
            [minimum.next_down(), minimum, minimum.next_up(), midpoint.next_down(), midpoint, midpoint.next_up()];

        for (data_type, bytes, expected) in [
            (DataType::F32, values_to_bytes(&f32_values), &[0, 0, 0, 0, 1, 1][..]),
            (DataType::F64, values_to_bytes(&f64_values), &[0, 0, 0, 0, 1, 1, 128, 129, 129][..]),
        ] {
            let host_input = CoreArray::from_logical_bytes(ArrayType::new_static(data_type, [expected.len()]), &bytes)?;
            let device_input = replicated_array(&session, &mesh, data_type, &[expected.len()], &bytes);
            let host_bytes = host_input.convert_element_type(DataType::F8E8M0FNU)?.logical_bytes();
            let device_output = device_input.convert_element_type(DataType::F8E8M0FNU)?;
            assert_eq!(host_bytes, expected, "host conversion from {data_type}");
            assert_eq!(device_output.copy_to_host_bytes()?, host_bytes, "XLA conversion from {data_type}");
        }
        Ok(())
    }

    #[test]
    fn test_convert_element_type_operation_lower_dynamic_dimensions() -> Result<(), Error> {
        // Conversions that saturate, mask, or round through intermediate values keep the runtime extents of bounded
        // dynamic axes, also when an array has more than one of them, and the padding of the allocation never enters
        // the result. Each conversion returns to `f64` so that the reference conversion of the live values is the
        // expected result.
        let rows = DimensionType::new("rows", DimensionBounds::non_negative(Some(4))?);
        let columns = DimensionType::new("columns", DimensionBounds::non_negative(Some(3))?);
        let shape = Shape::new(vec![rows.simplified_dimension(), columns.simplified_dimension()]);
        let input_type: Type = ArrayType::new(DataType::F64, shape).into();
        let input = MixedValue::Array(vec![1.5, -9.0, 100.0, -0.5, -2.5, 7.0], vec![3, 2]);
        let live_values = CoreArray::vector(vec![1.5f64, 100.0])?;
        let client = execution_client();
        for path in [
            vec![DataType::I1],
            vec![DataType::I2],
            vec![DataType::I4],
            vec![DataType::U1],
            vec![DataType::U2],
            vec![DataType::U4],
            vec![DataType::F4E2M1FN],
            vec![DataType::F6E3M2FN],
            vec![DataType::BF16],
            vec![DataType::F8E8M0FNU],
            vec![DataType::Boolean],
            vec![DataType::C64, DataType::Boolean],
            vec![DataType::I64, DataType::BF16],
            vec![DataType::U32, DataType::F8E8M0FNU],
        ] {
            let (_, program) = TracingContext::<Constant, Operation>::trace(
                |inputs: Vec<CoreTracer<_>>| {
                    let mut value = inputs[0].clone();
                    for data_type in &path {
                        value = value.convert_element_type(*data_type)?;
                    }
                    Ok(vec![value.convert_element_type(DataType::F64)?])
                },
                vec![input_type.clone()],
            )?;
            let mut expected = live_values.clone();
            for data_type in path.iter().copied().chain([DataType::F64]) {
                expected = expected.convert_element_type(data_type)?;
            }
            assert_eq!(
                execute_mixed_program(client, &program, std::slice::from_ref(&input), &[2, 1])?,
                vec![
                    MixedValue::Array(expected.to_f64s(), vec![2, 1]),
                    MixedValue::Dimension(2),
                    MixedValue::Dimension(1),
                ],
                "{path:?}",
            );
            assert_eq!(
                execute_mixed_program(client, &program, std::slice::from_ref(&input), &[0, 2])?,
                vec![MixedValue::Array(Vec::new(), vec![0, 2]), MixedValue::Dimension(0), MixedValue::Dimension(2)],
                "{path:?}",
            );
        }
        Ok(())
    }

    #[test]
    fn test_reduce_precision_operation_lower() -> Result<(), Error> {
        let mut builder = ProgramBuilder::new();
        let input = builder.add_input(ArrayType::new_static(DataType::F32, [3]));
        let output =
            builder.add_instruction(ReducePrecisionOperation::<ArrayType>::new(8, 7), Vec::new(), vec![input], None)?
                [0];
        let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            vec![output],
            vec![Placeholder],
            vec![Placeholder],
        )?;
        let program = unproject_plain_program(program);
        assert_eq!(
            program.to_rendered_mlir("main", &ProgramLoweringOptions::new().without_pruning())?,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<3xf32>) -> tensor<3xf32> {
                    %0 = stablehlo.reduce_precision %arg0, format = e8m7 : tensor<3xf32>
                    return %0 : tensor<3xf32>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_reduce_precision_operation_lower_matches_reference_backend() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);

        // Each case lists element encodings covering ties, rounding carries into the exponent, overflow, underflow,
        // subnormals, signed zeros, infinities, and NaN payloads, along with the simulated formats to reduce them to.
        let f16s = [
            1.125f32,
            1.375,
            1.000_488_3,
            65504.0,
            255.875,
            256.0,
            0.015625,
            0.0078125,
            -0.0078125,
            -0.0,
            f32::INFINITY,
        ]
        .map(f16::from_f32)
        .into_iter()
        .chain([f16::from_bits(0x0001), f16::from_bits(0x0100), f16::from_bits(0x7c01), f16::from_bits(0xfe00)])
        .collect::<Vec<_>>();
        let bf16s = [1.0625f32, 1.1875, 65280.0, 65536.0, 6.1035156e-5, 3.0517578e-5, -3.0517578e-5, f32::NEG_INFINITY]
            .map(bf16::from_f32)
            .into_iter()
            .chain([bf16::from_bits(0x0001), bf16::from_bits(0x0010), bf16::from_bits(0x7f81), bf16::from_bits(0xffc0)])
            .collect::<Vec<_>>();
        let f32s = [
            1.000_488_3_f32,
            1.001_464_8,
            f32::from_bits(0x3f801008),
            65519.0,
            65520.0,
            -1e10,
            6.1035156e-5,
            3.0517578e-5,
            -3.0517578e-5,
            6.1020255e-5,
            1.5,
            3.0,
            -0.0,
            f32::INFINITY,
            f32::from_bits(1),
            f32::from_bits(0x7fc00001),
            f32::from_bits(0xff800001),
            f32::from_bits(0x7fffffff),
        ];
        let f64s = [
            1f64 + 2f64.powi(-24),
            1.0 + 3.0 * 2f64.powi(-24),
            0.1,
            f64::from(f32::MAX) + 2f64.powi(103),
            2f64.powi(-126),
            2f64.powi(-127),
            -2f64.powi(-127),
            f64::NEG_INFINITY,
            f64::from_bits(1),
            f64::from_bits(0x7ff0000000000001),
        ];
        let cases = [
            (DataType::F16, values_to_bytes(&f16s), [(5, 2), (4, 10), (3, 1), (5, 0), (5, 10)]),
            (DataType::BF16, values_to_bytes(&bf16s), [(8, 3), (5, 7), (5, 2), (8, 0), (8, 7)]),
            (DataType::F32, values_to_bytes(&f32s), [(5, 10), (8, 7), (5, 0), (11, 30), (8, 23)]),
            (DataType::F64, values_to_bytes(&f64s), [(8, 23), (11, 30), (5, 10), (5, 0), (11, 52)]),
        ];
        for (data_type, bytes, formats) in cases {
            let count = bytes.len() / (data_type.bit_width() / 8);
            let device_input = replicated_array(&session, &mesh, data_type, &[count], &bytes);
            let reference_input = CoreArray::from_logical_bytes(ArrayType::new_static(data_type, [count]), &bytes)?;
            for (exponent_bits, mantissa_bits) in formats {
                // NaN payloads are backend defined (e.g., XLA's CPU backend quiets `bf16` NaNs), so NaNs only need to
                // agree on being NaN, whereas every other encoding, including signed zeros, must agree exactly. The
                // widening to `f64` is exact for every one of these element types.
                let device_output = device_input.reduce_precision(exponent_bits, mantissa_bits)?;
                let device_output = CoreArray::from_logical_bytes(
                    ArrayType::new_static(data_type, [count]),
                    &device_output.copy_to_host_bytes()?,
                )?;
                let reference_output = reference_input.reduce_precision(exponent_bits, mantissa_bits)?;
                let encoding = |value: f64| if value.is_nan() { f64::NAN.to_bits() } else { value.to_bits() };
                assert_eq!(
                    device_output.to_f64s().into_iter().map(encoding).collect::<Vec<_>>(),
                    reference_output.to_f64s().into_iter().map(encoding).collect::<Vec<_>>(),
                    "`{data_type}` reduced to {exponent_bits} exponent and {mantissa_bits} mantissa bits",
                );
            }
        }
        Ok(())
    }

    #[test]
    fn test_cast_operation_lower() -> Result<(), Error> {
        // A checked cast asserts its relationship before converting. Narrowing `f64[n]` to `f64[2]` requires the
        // runtime extent 2, and widening `f64[2]` to `f64[n]` next to a witness of type `f64[n]` requires that the
        // witness has extent 2. An unchecked narrowing assumes the extent instead.
        let n = DimensionType::new("n", DimensionBounds::positive(Some(5))?);
        let symbolic: Type = ArrayType::new(DataType::F64, Shape::new(vec![n.simplified_dimension()])).into();
        let exact: Type = ArrayType::new_static(DataType::F64, [2]).into();
        let client = execution_client();
        let symbolic_input = MixedValue::Array(vec![1.0, 2.0, 0.0, 0.0], vec![4]);
        for checked in [true, false] {
            let (_, program) = TracingContext::<Constant, Operation>::trace(
                |inputs: Vec<CoreTracer<_>>| {
                    Ok(vec![if checked {
                        inputs[0].cast(exact.clone(), &[])?
                    } else {
                        inputs[0].cast_unchecked(exact.clone(), &[])?
                    }])
                },
                vec![symbolic.clone()],
            )?;
            assert_eq!(
                execute_mixed_program(client, &program, std::slice::from_ref(&symbolic_input), &[2])?,
                vec![MixedValue::Array(vec![1.0, 2.0], vec![2])],
            );
            let result = execute_mixed_program(client, &program, std::slice::from_ref(&symbolic_input), &[3]);
            if checked {
                let error = result.unwrap_err().to_string();
                assert_eq!(
                    error,
                    "assertion failed: input dimension `n` must have the declared extent \
                    in `cast`; expected=2, actual=3",
                );
            } else {
                assert_eq!(result?, vec![MixedValue::Array(vec![1.0, 2.0], vec![2])]);
            }
        }

        let (_, program) = TracingContext::<Constant, Operation>::trace(
            |inputs: Vec<CoreTracer<_>>| {
                let widened = inputs[0].cast(symbolic.clone(), std::slice::from_ref(&inputs[1]))?;
                Ok(vec![widened.add(&inputs[1])?])
            },
            vec![exact, symbolic.clone()],
        )?;
        let inputs = [MixedValue::Array(vec![1.0, 2.0], vec![2]), MixedValue::Array(vec![3.0, 4.0, 5.0, 0.0], vec![4])];
        assert_eq!(
            execute_mixed_program(client, &program, &inputs, &[2])?,
            vec![MixedValue::Array(vec![4.0, 6.0], vec![2]), MixedValue::Dimension(2)],
        );
        let error = execute_mixed_program(client, &program, &inputs, &[3]).unwrap_err().to_string();
        assert_eq!(error, "assertion failed: input dimension `n` must have one extent in `cast`; expected=2, actual=3");
        Ok(())
    }

    #[test]
    fn test_cast_operation_lower_dimension() -> Result<(), Error> {
        let n = DimensionType::new("n", DimensionBounds::positive(Some(8))?);
        let mut builder = ArrayIrProgramBuilder::<Constant, Operation>::new();
        let value = builder.add_input(n.clone().into());
        let output = builder.add_instruction(
            CastOperation::<Type>::checked(DimensionType::from(Dimension::Static(2)).into(), vec![n.into()])?,
            vec![],
            vec![value],
            None,
        )?[0];
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])?;
        let client = execution_client();
        assert_eq!(
            execute_mixed_program(client, &program, &[MixedValue::Dimension(2)], &[])?,
            vec![MixedValue::Dimension(2)],
        );
        let error = execute_mixed_program(client, &program, &[MixedValue::Dimension(3)], &[]).unwrap_err().to_string();
        assert_eq!(
            error,
            "assertion failed: input dimension `n` must have the declared extent in `cast`; expected=2, actual=3",
        );
        Ok(())
    }

    #[test]
    fn test_cast_operation_lower_unchecked_with_witness() -> Result<(), Error> {
        let n = DimensionType::new("n", DimensionBounds::positive(Some(5))?);
        let symbolic: Type = ArrayType::new(DataType::F64, Shape::new(vec![n.simplified_dimension()])).into();
        let (_, program) = TracingContext::<Constant, Operation>::trace(
            |(value, witness)| value.cast_unchecked(symbolic.clone(), &[witness]),
            (Type::from(ArrayType::new_static(DataType::F64, [2])), symbolic.clone()),
        )?;
        assert_eq!(
            execute_mixed_program(
                execution_client(),
                &program.to_flat_program(),
                &[MixedValue::Array(vec![1.0, 2.0], vec![2]), MixedValue::Array(vec![3.0, 4.0, 0.0, 0.0], vec![4]),],
                &[2]
            )?,
            vec![MixedValue::Array(vec![1.0, 2.0], vec![2]), MixedValue::Dimension(2)],
        );
        Ok(())
    }

    #[test]
    fn test_cast_operation_lower_check_dependencies() -> Result<(), Error> {
        let n = DimensionType::new("n", DimensionBounds::positive(Some(5))?);
        let symbolic = ArrayType::new(DataType::F32, Shape::new(vec![n.simplified_dimension()]));
        let exact = ArrayType::new_static(DataType::F32, [2]);
        let context = MlirContext::new();
        let location = context.unknown_location();
        let block = context
            .block(&[(symbolic.lower(&context, location)?, location), (exact.lower(&context, location)?, location)]);
        let source = block.argument(0)?.as_ref();
        let unrelated = block.argument(1)?.as_ref();
        let mut lowering_context: LoweringContext<'_, '_, '_, Operation> =
            LoweringContext::new(ProgramLoweringContext::new(), block.as_ref(), location.as_ref());
        let guarded = CastOperation::checked(exact.clone(), vec![symbolic.clone()])?.lower(
            &mut lowering_context,
            &[source],
            &[symbolic],
            std::slice::from_ref(&exact),
        )?[0];
        assert!(lowering_context.effect_tokens().ordered_assertion().is_some());
        let unchanged = CastOperation::unchecked(exact.clone(), vec![exact.clone()])?.lower(
            &mut lowering_context,
            &[unrelated],
            std::slice::from_ref(&exact),
            std::slice::from_ref(&exact),
        )?;
        assert_eq!(unchanged, vec![unrelated]);
        // Inspect actual operand edges, because the narrowing must consume the barrier, not merely follow it in the
        // block.
        let mut pending = vec![guarded];
        let mut found = false;
        while let Some(value) = pending.pop() {
            if let Some(result) = value.cast::<OperationResultRef>() {
                let operation = result.operation()?;
                if operation.name().as_str() == Ok("stablehlo.optimization_barrier") {
                    assert_eq!(operation.operand(0)?.value()?, source);
                    // The checked cast above has already been asserted to set the assertion token.
                    assert_eq!(
                        operation.operand(1)?.value()?,
                        lowering_context.effect_tokens().ordered_assertion().unwrap(),
                    );
                    found = true;
                    break;
                }
                // Operand indices below the operand count are valid, and the closure cannot propagate errors.
                pending.extend(
                    (0..operation.operand_count()).map(|index| operation.operand(index).unwrap().value().unwrap()),
                );
            }
        }
        assert!(found, "{block}");
        // A later print of the converted value consumes the barrier-dependent result. An unrelated print keeps
        // its independent I/O token chain, as tested in the assertion module.
        let printed = PrintOperation::<ArrayType>::new("cast result").lower(
            &mut lowering_context,
            &[guarded],
            std::slice::from_ref(&exact),
            std::slice::from_ref(&exact),
        )?;
        assert_eq!(printed, vec![guarded]);
        // The print above sets the ordered I/O token to the result of its custom call.
        let print = lowering_context
            .effect_tokens()
            .get(EffectClass::OrderedIo)
            .unwrap()
            .cast::<OperationResultRef>()
            .unwrap()
            .operation()?;
        assert_eq!(print.operand(0)?.value()?, guarded);
        Ok(())
    }

    #[test]
    fn test_cast_operation_lower_checked_token_ordering() -> Result<(), Error> {
        // Binding normalizes a proven cast to an unchecked one, so a checked cast whose relationship the actual types
        // prove only arises when staged directly through a program builder. It emits no check of its own but is still
        // ordered after preceding assertions, because its dependency barrier consumes the token of the preceding
        // assertion, without advancing it, whereas its unchecked twin converts the input directly and leaves the token
        // chain alone.
        let input_type = ArrayType::new_static(DataType::F32, [2, 3]);
        let output_type = input_type.clone().with_layout(Layout::Tiled(TiledLayout::new(vec![0, 1], vec![])));
        let cases = [
            (
                CastOperation::checked as fn(ArrayType, Vec<ArrayType>) -> Result<CastOperation<ArrayType>, TypeError>,
                indoc! {"
                    module {
                      func.func @main(%arg0: tensor<i1>, %arg1: tensor<2x3xf32>) -> \
                          (tensor<2x3xf32> {mhlo.layout_mode = \"{0,1}\"}) {
                        %0 = stablehlo.after_all  : !stablehlo.token
                        %1 = stablehlo.custom_call @ryft.assert(%arg0, %0) {api_version = 4 : i32, \
                            backend_config = {actor = \"assert\", kind = \"generic\", label_count = \"0\", \
                            message = \"precondition\"}, has_side_effect = true} : (tensor<i1>, !stablehlo.token) \
                            -> !stablehlo.token
                        %2:2 = stablehlo.optimization_barrier %arg1, %1 : tensor<2x3xf32>, !stablehlo.token
                        %3 = stablehlo.custom_call @LayoutConstraint(%2#0) {\
                            operand_layouts = [dense<[0, 1]> : tensor<2xindex>], \
                            result_layouts = [dense<[0, 1]> : tensor<2xindex>]} : (tensor<2x3xf32>) -> tensor<2x3xf32>
                        return %3 : tensor<2x3xf32>
                      }
                    }
                "},
            ),
            (
                CastOperation::unchecked,
                indoc! {"
                    module {
                      func.func @main(%arg0: tensor<i1>, %arg1: tensor<2x3xf32>) -> \
                          (tensor<2x3xf32> {mhlo.layout_mode = \"{0,1}\"}) {
                        %0 = stablehlo.after_all  : !stablehlo.token
                        %1 = stablehlo.custom_call @ryft.assert(%arg0, %0) {api_version = 4 : i32, \
                            backend_config = {actor = \"assert\", kind = \"generic\", label_count = \"0\", \
                            message = \"precondition\"}, has_side_effect = true} : (tensor<i1>, !stablehlo.token) \
                            -> !stablehlo.token
                        %2 = stablehlo.custom_call @LayoutConstraint(%arg1) {\
                            operand_layouts = [dense<[0, 1]> : tensor<2xindex>], \
                            result_layouts = [dense<[0, 1]> : tensor<2xindex>]} : (tensor<2x3xf32>) -> tensor<2x3xf32>
                        return %2 : tensor<2x3xf32>
                      }
                    }
                "},
            ),
        ];
        for (constructor, expected) in cases {
            let mut builder = ProgramBuilder::new();
            let predicate = builder.add_input(ArrayType::scalar(DataType::Boolean));
            let input = builder.add_input(input_type.clone());
            builder.add_instruction(
                AssertOperation::<ArrayType>::new("precondition"),
                Vec::new(),
                vec![predicate],
                None,
            )?;
            let output = builder.add_instruction(
                constructor(output_type.clone(), vec![input_type.clone()])?,
                Vec::new(),
                vec![input],
                None,
            )?[0];
            let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
                vec![output],
                vec![Placeholder; 2],
                vec![Placeholder],
            )?;
            let program = unproject_plain_program(program);
            assert_eq!(program.to_rendered_mlir("main", &ProgramLoweringOptions::new().without_pruning())?, expected);
        }
        Ok(())
    }

    #[test]
    fn test_cast_operation_lower_checked_region_checks() -> Result<(), Error> {
        let n = DimensionType::new("n", DimensionBounds::positive(Some(5))?);
        let symbolic: Type = ArrayType::new(DataType::F64, Shape::new(vec![n.simplified_dimension()])).into();
        let body = |index, checked| -> Result<_, Error> {
            let mut builder = ArrayIrProgramBuilder::<Constant, Operation>::new();
            if index {
                builder.add_input(ArrayType::scalar(DataType::I64).into());
            }
            let value = builder.add_input(symbolic.clone());
            if checked {
                builder.add_instruction(
                    CastOperation::<Type>::checked(
                        ArrayType::new_static(DataType::F64, [2]).into(),
                        vec![symbolic.clone()],
                    )?,
                    vec![],
                    vec![value],
                    None,
                )?;
            }
            builder
                .build::<Vec<Constant>, Vec<Constant>>(
                    vec![value],
                    vec![Placeholder; if index { 2 } else { 1 }],
                    vec![Placeholder],
                )
                .map_err(Error::from)
        };
        let client = execution_client();
        // Exercise repeated calls, selected and unselected branches, zero-trip loops, a rolled scan and a fully
        // unrolled scan. The checked cast's unused output must never make its precondition disappear.
        for wrapper in 0..5 {
            for entered in [false, true] {
                if wrapper == 0 && !entered {
                    continue;
                }
                let mut builder = ArrayIrProgramBuilder::<Constant, Operation>::new();
                let input = builder.add_input(symbolic.clone());
                let region = builder.import_program(body(wrapper >= 3, true)?);
                let output = match wrapper {
                    0 => {
                        for _ in 0..2 {
                            builder.add_instruction(
                                Operation::Call(CallOperation::new(0)),
                                vec![region],
                                vec![input],
                                None,
                            )?;
                        }
                        input
                    }
                    1 => {
                        let other = builder.import_program(body(false, false)?);
                        let predicate = builder.add_constant(Constant::Boolean(entered));
                        builder.add_instruction(
                            Operation::Condition(ConditionOperation::new()),
                            vec![region, other],
                            vec![predicate, input],
                            None,
                        )?[0]
                    }
                    2 => {
                        let mut condition = ArrayIrProgramBuilder::<Constant, Operation>::new();
                        condition.add_input(symbolic.clone());
                        let predicate = condition.add_constant(Constant::Boolean(entered));
                        let condition = condition.build::<Vec<Constant>, Vec<Constant>>(
                            vec![predicate],
                            vec![Placeholder],
                            vec![Placeholder],
                        )?;
                        let condition = builder.import_program(condition);
                        builder.add_instruction(
                            Operation::While(WhileOperation::new().with_iteration_bound(1)?),
                            vec![condition, region],
                            vec![input],
                            None,
                        )?[0]
                    }
                    _ => builder.add_instruction(
                        Operation::Scan(
                            ScanOperation::new(1, Dimension::Static(if entered { 2 } else { 0 }))
                                .with_unroll(if wrapper == 4 { 3 } else { 1 })?,
                        ),
                        vec![region],
                        vec![input],
                        None,
                    )?[0],
                };
                let program = builder.build::<Vec<Constant>, Vec<Constant>>(
                    vec![output],
                    vec![Placeholder],
                    vec![Placeholder],
                )?;
                for extent in [2, 3] {
                    let result = execute_mixed_program(
                        client,
                        &program,
                        &[MixedValue::Array(vec![1.0, 2.0, 3.0, 0.0], vec![4])],
                        &[extent],
                    );
                    if entered && extent == 3 {
                        let error = result.unwrap_err().to_string();
                        assert_eq!(
                            error,
                            "assertion failed: input dimension `n` must have the declared extent \
                            in `cast`; expected=2, actual=3",
                        );
                    } else {
                        assert_eq!(
                            result?,
                            vec![
                                MixedValue::Array(
                                    (1..=extent).map(|value| value as f64).collect(),
                                    vec![extent as u64]
                                ),
                                MixedValue::Dimension(extent as i64),
                            ],
                            "wrapper={wrapper}, entered={entered}, extent={extent}",
                        );
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn test_cast_operation_lower_checked_in_shard_map() -> Result<(), Error> {
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 1, MeshAxisType::Manual)?])?;
        let sharding = Sharding::replicated(mesh.clone(), 0);
        let scalar = ArrayType::scalar(DataType::F64);
        let extent = DimensionType::new("extent", DimensionBounds::positive(Some(8))?);
        let (_, program) = DomainTracingContext::<Session>::trace_with_context_and_named_axes(
            |context, inputs: Vec<Tracer>| {
                let inputs = inputs
                    .into_iter()
                    .map(|input| ValueProjection::<ArrayType>::into_projected(input).map_err(ProgramError::from))
                    .collect::<Result<Vec<_>, _>>()?;
                let outputs = context.shard_map(
                    |_, inputs: Vec<ArrayTracer>| {
                        let integer = inputs[0].convert_element_type(DataType::I64)?;
                        let dimension = integer.to_dimension(extent.to_variable())?;
                        let checked = dimension.cast(DimensionType::from(Dimension::Static(2)).into(), &[])?;
                        let scalar = checked.to_scalar()?.convert_element_type(DataType::F64)?;
                        Ok(vec![scalar.into_projected()?])
                    },
                    inputs,
                    mesh,
                    vec![sharding.clone()],
                    vec![sharding],
                    ShardMapOptions::new(),
                )?;
                Ok(outputs.into_iter().map(ProjectedValue::into_value).collect::<Vec<_>>())
            },
            vec![Type::Array(scalar)],
            Vec::new(),
        )?;
        let client = execution_client();
        assert_eq!(
            execute_mixed_program(client, &program, &[MixedValue::Array(vec![2.0], vec![])], &[])?,
            vec![MixedValue::Array(vec![2.0], vec![])],
        );
        let error = execute_mixed_program(client, &program, &[MixedValue::Array(vec![3.0], vec![])], &[])
            .unwrap_err()
            .to_string();
        assert_eq!(
            error,
            "assertion failed: input dimension `extent` must have the declared extent in `cast`; expected=2, actual=3",
        );
        Ok(())
    }

    #[test]
    fn test_cast_operation_lower_checked_refined_representation() -> Result<(), Error> {
        let n = DimensionType::new("n", DimensionBounds::positive(Some(5))?);
        let declared = ArrayType::new(DataType::F64, Shape::new(vec![n.simplified_dimension()]));
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 1, MeshAxisType::Explicit)?])?;
        let input = declared
            .clone()
            .with_sharding(Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x"])])?)?;
        let output = ArrayType::new_static(DataType::F64, [2]).with_sharding(Sharding::replicated(mesh, 1))?;
        let mut builder = ArrayIrProgramBuilder::<Constant, Operation>::new();
        let value = builder.add_input(input.clone().into());
        let result = builder.add_instruction(
            CastOperation::<Type>::checked(output.clone().into(), vec![declared.clone().into()])?,
            vec![],
            vec![value],
            None,
        )?[0];
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![result], vec![Placeholder], vec![Placeholder])?;
        let jvp = program.jvp()?;
        assert_eq!(
            jvp.to_string(),
            formatdoc! {"
                lambda %0:{input}, %1:{input} .
                let %2:{output} = cast [
                    type={output},
                    inputs=[{declared}],
                    checked=true,
                ] %0
                    %3:dimension<n ∈ [1, 5)> = dimension_size [axis=0] %0
                    %4:{output} = cast [
                        type={output},
                        inputs=[{input}, dimension<n ∈ [1, 5)>, {output}],
                    ] %1 %3 %2
                in (%2, %4)"},
        );

        // Distinct explicit shardings on one device exercise representation changes without moving physical buffers.
        // The tangent conversion must remain behind the primal shape check.
        let client = execution_client();
        let primal = MixedValue::Array(vec![1.0, 2.0, 0.0, 0.0], vec![4]);
        let tangent = MixedValue::Array(vec![3.0, 4.0, 0.0, 0.0], vec![4]);
        assert_eq!(
            execute_mixed_program(client, &jvp, &[primal, tangent], &[2, 2])?,
            vec![MixedValue::Array(vec![1.0, 2.0], vec![2]), MixedValue::Array(vec![3.0, 4.0], vec![2])],
        );
        let wrong = MixedValue::Array(vec![1.0, 2.0, 3.0, 0.0], vec![4]);
        let error = execute_mixed_program(client, &jvp, &[wrong.clone(), wrong], &[3, 3]).unwrap_err().to_string();
        assert_eq!(
            error,
            "assertion failed: input dimension `n` must have the declared extent in `cast`; expected=2, actual=3",
        );

        let pullback = program.linearize()?.tangent().transpose_with_respect_to(&[0], &[])?;
        assert_eq!(
            pullback.to_string(),
            formatdoc! {"
                lambda %0:{output}, %1:dimension<n ∈ [1, 5)> .
                let %2:{input} = cast [
                    type={input},
                    inputs=[{output}, dimension<n ∈ [1, 5)>],
                ] %0 %1
                in (%2)"},
        );
        assert_eq!(
            execute_mixed_program(
                client,
                &pullback,
                &[MixedValue::Array(vec![5.0, 6.0], vec![2]), MixedValue::Dimension(2)],
                &[],
            )?,
            vec![MixedValue::Array(vec![5.0, 6.0], vec![2]), MixedValue::Dimension(2)],
        );
        Ok(())
    }

    #[test]
    fn test_cast_operation_lower_bounded_dynamic_values() -> Result<(), Error> {
        // An entry guard returns its inputs narrowed behind its check, so that computations consume static values.
        let n = DimensionType::new("n", DimensionBounds::positive(Some(5))?);
        let symbolic: Type = ArrayType::new(DataType::F64, Shape::new(vec![n.simplified_dimension()])).into();
        let exact: Type = ArrayType::new_static(DataType::F64, [2]).into();
        let mut builder = ArrayIrProgramBuilder::<Constant, Operation>::new();
        let first = builder.add_input(exact);
        let second = builder.add_input(symbolic.clone());
        let narrowed = builder
            .add_instruction(
                GuardOperation::new("region", vec![symbolic.clone(), symbolic]),
                Vec::new(),
                vec![first, second],
                None,
            )?
            .to_vec();
        let sum = builder.add_instruction(AddOperation::<ArrayType>::new(), Vec::new(), narrowed, None)?[0];
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![sum], vec![Placeholder; 2], vec![Placeholder])?;
        let client = execution_client();
        let inputs = [MixedValue::Array(vec![1.0, 2.0], vec![2]), MixedValue::Array(vec![3.0, 4.0, 0.0, 0.0], vec![4])];
        assert_eq!(
            execute_mixed_program(client, &program, &inputs, &[2])?,
            vec![MixedValue::Array(vec![4.0, 6.0], vec![2])],
        );
        let error = execute_mixed_program(client, &program, &inputs, &[3]).unwrap_err().to_string();
        assert_eq!(
            error,
            "assertion failed: input dimension `n` must have one extent at the entry of `region`; expected=2, actual=3",
        );

        // The forward mode derivative retains the guard on the primal inputs and converts each tangent to the type of
        // its guarded primal with a `cast` that the guarded primal witnesses. The bounded dynamic tangent is narrowed
        // to the static extent, which slices its physical buffer, and its cast is also witnessed by the extent `n` read
        // from the primal input, which the pullback needs to restore that extent.
        let jvp = program.jvp()?;
        assert_eq!(
            jvp.to_string(),
            indoc! {"
                lambda %0:f64[2], %1:f64[n], %2:f64[2], %3:f64[n] .
                let %4:f64[2], %5:f64[2] = guard [boundary=\"region\", declared_types=[f64[n], f64[n]]] %0 %1
                    %6:f64[2] = cast [type=f64[2], inputs=[f64[2], f64[2]]] %2 %4
                    %7:dimension<n ∈ [1, 5)> = dimension_size [axis=0] %1
                    %8:f64[2] = cast [type=f64[2], inputs=[f64[n], dimension<n ∈ [1, 5)>, f64[2]]] %3 %7 %5
                    %9:f64[2] = add %4 %5
                    %10:f64[2] = add %6 %8
                in (%9, %10)"},
        );
        let tangents =
            [MixedValue::Array(vec![1.0, 1.0], vec![2]), MixedValue::Array(vec![10.0, 20.0, 0.0, 0.0], vec![4])];
        assert_eq!(
            execute_mixed_program(
                client,
                &jvp,
                &[inputs[0].clone(), inputs[1].clone(), tangents[0].clone(), tangents[1].clone()],
                &[2, 2],
            )?,
            vec![MixedValue::Array(vec![4.0, 6.0], vec![2]), MixedValue::Array(vec![11.0, 21.0], vec![2])],
        );

        // The pullback widens the static cotangent back to the bounded dynamic input with a `cast` that the residual
        // extent `n` witnesses, which pads its physical buffer and restores the logical extent.
        let pullback = program.linearize()?.tangent().transpose_with_respect_to(&[0, 1], &[])?;
        assert_eq!(
            pullback.to_string(),
            indoc! {"
                lambda %0:f64[2], %1:dimension<n ∈ [1, 5)> .
                let %2:f64[n] = cast [type=f64[n], inputs=[f64[2], dimension<n ∈ [1, 5)>]] %0 %1
                in (%0, %2)"},
        );
        assert_eq!(
            execute_mixed_program(
                client,
                &pullback,
                &[MixedValue::Array(vec![1.0, 2.0], vec![2]), MixedValue::Dimension(2)],
                &[],
            )?,
            vec![
                MixedValue::Array(vec![1.0, 2.0], vec![2]),
                MixedValue::Array(vec![1.0, 2.0], vec![2]),
                MixedValue::Dimension(2),
            ],
        );
        Ok(())
    }

    #[test]
    fn test_cast_operation_lower_guarded() -> Result<(), Error> {
        let bounds = DimensionBounds::non_negative(Some(5))?;
        let [a, b, p] = ["a", "b", "p"].map(|name| DimensionType::new(name, bounds));
        // A declared physical layout disappears when batching inserts an axis. The guard and cast must validate
        // the source declaration before lifting instead of requiring that layout on reconstructed per-item types.
        let array = ArrayType::new(DataType::F64, Shape::new(vec![a.simplified_dimension(), b.simplified_dimension()]))
            .with_layout(Layout::Tiled(TiledLayout::new(vec![1, 0], vec![])));
        let relation = ArrayType::new(DataType::F64, Shape::new(vec![p.simplified_dimension(); 2]));
        let mut builder = ArrayIrProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(array.clone().into());
        let input = builder.add_instruction(
            GuardOperation::new("square", vec![relation.clone()])
                .with_retained_identities(vec![a.to_variable(), b.to_variable()]),
            Vec::new(),
            vec![input],
            None,
        )?[0];
        // Exercise the homogeneous array rule inside the array IR program, including empty dense shapes.
        let output = builder.add_instruction(
            CastOperation::checked(array.clone(), vec![array])?,
            Vec::new(),
            vec![input],
            None,
        )?[0];
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])?;
        let client = execution_client();
        let input = MixedValue::Array(vec![1f64; 16], vec![4, 4]);
        assert_eq!(
            execute_mixed_program(client, &program, std::slice::from_ref(&input), &[2, 2])?,
            vec![MixedValue::Array(vec![1f64; 4], vec![2, 2]), MixedValue::Dimension(2), MixedValue::Dimension(2)],
        );
        assert_eq!(
            execute_mixed_program(client, &program, std::slice::from_ref(&input), &[0, 0])?,
            vec![MixedValue::Array(Vec::new(), vec![0, 0]), MixedValue::Dimension(0), MixedValue::Dimension(0)],
        );
        let error = execute_mixed_program(client, &program, std::slice::from_ref(&input), &[2, 3])
            .unwrap_err()
            .to_string();
        assert_eq!(
            error,
            "assertion failed: input dimension `p` must have one extent at the entry of `square`; expected=2, actual=3",
        );
        let error = execute_mixed_program(client, &program, std::slice::from_ref(&input), &[0, 3])
            .unwrap_err()
            .to_string();
        assert_eq!(
            error,
            "assertion failed: input dimension `p` must have one extent at the entry of `square`; expected=0, actual=3",
        );

        // Differentiation retains the checked primal relation even when the tangent already has the type of the output
        // tangent, which has no explicit layout because a tangent does not have to be stored like its primal. Both
        // sides of the tangent cast carry `a` and `b`, so it needs no identity witness, but it depends on the guarded
        // primal output so that it stays behind the check.
        let differentiated = program.jvp()?;
        assert_eq!(
            differentiated.to_string(),
            indoc! {"
                lambda %0:f64[a, b][layout=tiled{1,0}], %1:f64[a, b] .
                let %2:f64[a, b][layout=tiled{1,0}] = guard [boundary=\"square\", declared_types=[f64[p, p]], \
                    retained_identities=[a, b]] %0
                    %3:f64[a, b] = cast [type=f64[a, b], inputs=[f64[a, b], f64[a, b][layout=tiled{1,0}]]] %1 %2
                in (%2, %3)"},
        );
        let inputs = [input.clone(), input];
        assert_eq!(
            execute_mixed_program(client, &differentiated, &inputs, &[2, 2, 2, 2])?,
            vec![
                MixedValue::Array(vec![1f64; 4], vec![2, 2]),
                MixedValue::Array(vec![1f64; 4], vec![2, 2]),
                MixedValue::Dimension(2),
                MixedValue::Dimension(2),
                MixedValue::Dimension(2),
                MixedValue::Dimension(2),
            ],
        );
        let error = execute_mixed_program(client, &differentiated, &inputs, &[2, 3, 2, 3]).unwrap_err().to_string();
        assert_eq!(
            error,
            "assertion failed: input dimension `p` must have one extent at the entry of `square`; expected=2, actual=3",
        );

        // Batching adds a separate leading dimension to the guard and cast. The two item axes must still
        // agree, including when the mapped extent is zero and there are no elements to inspect.
        let batched = program
            .batched_with_threaded_extent(
                DimensionType::new("batch", DimensionBounds::non_negative(Some(4))?),
                ShardingDimension::replicated(),
                &[BatchAxis::new(0)],
                ProgramBatchingOutputAxesPolicy::Natural,
            )?
            .into_parts()
            .0;
        let inputs = [MixedValue::Dimension(2), MixedValue::Array(vec![1f64; 48], vec![3, 4, 4])];
        assert_eq!(
            execute_mixed_program(client, &batched, &inputs, &[2, 2, 2])?,
            vec![
                MixedValue::Dimension(2),
                MixedValue::Array(vec![1f64; 8], vec![2, 2, 2]),
                MixedValue::Dimension(2),
                MixedValue::Dimension(2),
                MixedValue::Dimension(2),
            ],
        );
        let error = execute_mixed_program(client, &batched, &inputs, &[2, 2, 3]).unwrap_err().to_string();
        assert_eq!(
            error,
            "assertion failed: input dimension `p` must have one extent at the entry of `square`; expected=2, actual=3",
        );
        let inputs = [MixedValue::Dimension(0), inputs[1].clone()];
        let error = execute_mixed_program(client, &batched, &inputs, &[0, 2, 3]).unwrap_err().to_string();
        assert_eq!(
            error,
            "assertion failed: input dimension `p` must have one extent at the entry of `square`; expected=2, actual=3",
        );
        Ok(())
    }

    #[test]
    fn test_cast_operation_lower_guarded_discarded_output() -> Result<(), Error> {
        let bounds = DimensionBounds::non_negative(Some(5))?;
        let [a, b, p] = ["a", "b", "p"].map(|name| DimensionType::new(name, bounds));
        let array = ArrayType::new(DataType::F64, Shape::new(vec![a.simplified_dimension(), b.simplified_dimension()]));
        let relation = ArrayType::new(DataType::F64, Shape::new(vec![p.simplified_dimension(); 2]));
        let mut builder = ArrayIrProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(array.clone().into());
        let input = builder.add_instruction(
            GuardOperation::new("square", vec![relation.clone()])
                .with_retained_identities(vec![a.to_variable(), b.to_variable()]),
            Vec::new(),
            vec![input],
            None,
        )?[0];
        builder.add_instruction(CastOperation::checked(array.clone(), vec![array])?, Vec::new(), vec![input], None)?;
        let program = builder.build::<Vec<Constant>, Vec<Constant>>(Vec::new(), vec![Placeholder], Vec::new())?;
        let client = execution_client();
        let input = MixedValue::Array(vec![1f64; 16], vec![4, 4]);
        assert_eq!(execute_mixed_program(client, &program, std::slice::from_ref(&input), &[2, 2])?, Vec::new());
        let error = execute_mixed_program(client, &program, &[input], &[2, 3]).unwrap_err().to_string();
        assert_eq!(
            error,
            "assertion failed: input dimension `p` must have one extent at the entry of `square`; expected=2, actual=3",
        );
        Ok(())
    }

    #[test]
    fn test_cast_operation_lower_omits_proven_relationship_checks() -> Result<(), Error> {
        let bounds = DimensionBounds::positive(Some(5))?;
        let [a, b] = ["a", "b"].map(|name| DimensionType::new(name, bounds));
        let input_type =
            ArrayType::new(DataType::F32, Shape::new(vec![a.simplified_dimension(), b.simplified_dimension()]));
        let output_type = input_type.clone().with_layout(Layout::Tiled(TiledLayout::new(vec![0, 1], vec![])));
        let mut builder = ProgramBuilder::new();
        let value = builder.add_input(input_type.clone());
        // Keep an explicitly checked primitive to exercise backend proof, independently of public normalization.
        let output = builder.add_instruction(
            CastOperation::checked(output_type, vec![input_type.clone()])?,
            vec![],
            vec![value],
            None,
        )?[0];
        let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            vec![output],
            vec![Placeholder],
            vec![Placeholder],
        )?;
        let program = unproject_plain_program(program);
        let module = program.to_rendered_mlir(
            "main",
            &ProgramLoweringOptions::new().without_pruning().with_output_types(&input_type),
        )?;
        assert_eq!(
            module,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<4x4xf32>, %arg1: tensor<i32>, %arg2: tensor<i32>) -> (tensor<?x?xf32, \
                      #stablehlo.bounds<4, 4>>, tensor<i64>, tensor<i64>) {
                    %0 = stablehlo.set_dimension_size %arg0, %arg1, dim = 0 : (tensor<4x4xf32>, tensor<i32>) -> \
                        tensor<?x4xf32, #stablehlo.bounds<4, ?>>
                    %1 = stablehlo.set_dimension_size %0, %arg2, dim = 1 : (tensor<?x4xf32, #stablehlo.bounds<4, ?>>, \
                        tensor<i32>) -> tensor<?x?xf32, #stablehlo.bounds<4, 4>>
                    %c = stablehlo.constant dense<4> : tensor<i32>
                    %2 = stablehlo.set_dimension_size %1, %c, dim = 0 : (tensor<?x?xf32, #stablehlo.bounds<4, 4>>, \
                        tensor<i32>) -> tensor<4x?xf32, #stablehlo.bounds<?, 4>>
                    %c_0 = stablehlo.constant dense<4> : tensor<i32>
                    %3 = stablehlo.set_dimension_size %2, %c_0, dim = 1 : (tensor<4x?xf32, #stablehlo.bounds<?, 4>>, \
                        tensor<i32>) -> tensor<4x4xf32>
                    %4 = stablehlo.custom_call @LayoutConstraint(%3) {operand_layouts = [dense<[0, 1]> : \
                        tensor<2xindex>], result_layouts = [dense<[0, 1]> : tensor<2xindex>]} : (tensor<4x4xf32>) -> \
                        tensor<4x4xf32>
                    %5 = stablehlo.get_dimension_size %1, dim = 0 : (tensor<?x?xf32, #stablehlo.bounds<4, 4>>) -> \
                        tensor<i32>
                    %6 = stablehlo.set_dimension_size %4, %5, dim = 0 : (tensor<4x4xf32>, tensor<i32>) -> \
                        tensor<?x4xf32, #stablehlo.bounds<4, ?>>
                    %7 = stablehlo.get_dimension_size %1, dim = 1 : (tensor<?x?xf32, #stablehlo.bounds<4, 4>>) -> \
                        tensor<i32>
                    %8 = stablehlo.set_dimension_size %6, %7, dim = 1 : (tensor<?x4xf32, #stablehlo.bounds<4, ?>>, \
                        tensor<i32>) -> tensor<?x?xf32, #stablehlo.bounds<4, 4>>
                    %9 = stablehlo.get_dimension_size %8, dim = 0 : (tensor<?x?xf32, #stablehlo.bounds<4, 4>>) -> \
                        tensor<i32>
                    %10 = stablehlo.convert %9 : (tensor<i32>) -> tensor<i64>
                    %11 = stablehlo.get_dimension_size %8, dim = 1 : (tensor<?x?xf32, #stablehlo.bounds<4, 4>>) -> \
                        tensor<i32>
                    %12 = stablehlo.convert %11 : (tensor<i32>) -> tensor<i64>
                    return %8, %10, %12 : tensor<?x?xf32, #stablehlo.bounds<4, 4>>, tensor<i64>, tensor<i64>
                  }
                }
            "},
        );

        let declared = ArrayType::new(DataType::F32, Shape::new(vec![a.simplified_dimension(); 2]));
        let actual = ArrayType::new(DataType::F32, Shape::new(vec![a.simplified_dimension(), Dimension::Static(3)]));
        let mut builder = ProgramBuilder::new();
        let value = builder.add_input(actual);
        let output = builder.add_instruction(
            CastOperation::checked(declared.clone(), vec![declared])?,
            vec![],
            vec![value],
            None,
        )?[0];
        let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            vec![output],
            vec![Placeholder],
            vec![Placeholder],
        )?;
        let program = unproject_plain_program(program);
        let module = program.to_rendered_mlir("main", &ProgramLoweringOptions::new().without_pruning())?;
        // The stored signature with a repeated identity proves itself, but actual [a, 3] still needs a == 3. The source
        // and output declarations repeat both observations, and that one real comparison must not emit duplicate
        // callbacks.
        assert_eq!(
            module,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<4x3xf32>, %arg1: tensor<i32>) -> (tensor<?x?xf32, #stablehlo.bounds<4, \
                      4>>, tensor<i64>, tensor<i64>) {
                    %0 = stablehlo.set_dimension_size %arg0, %arg1, dim = 0 : (tensor<4x3xf32>, tensor<i32>) -> \
                        tensor<?x3xf32, #stablehlo.bounds<4, ?>>
                    %1 = stablehlo.get_dimension_size %0, dim = 0 : (tensor<?x3xf32, #stablehlo.bounds<4, ?>>) -> \
                        tensor<i32>
                    %2 = stablehlo.convert %1 : (tensor<i32>) -> tensor<i64>
                    %c = stablehlo.constant dense<3> : tensor<i64>
                    %3 = stablehlo.compare EQ, %c, %2, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
                    %4 = stablehlo.after_all  : !stablehlo.token
                    %5 = stablehlo.custom_call @ryft.assert(%3, %2, %c, %4) {api_version = 4 : i32, backend_config = \
                        {actor = \"cast\", kind = \"generic\", label_0 = \"expected\", label_1 = \"actual\", \
                        label_count = \"2\", message = \"input dimension `a` must have one extent in `cast`\"}, \
                        has_side_effect = true} : (tensor<i1>, tensor<i64>, tensor<i64>, !stablehlo.token) -> \
                        !stablehlo.token
                    %6:2 = stablehlo.optimization_barrier %0, %5 : tensor<?x3xf32, #stablehlo.bounds<4, ?>>, \
                        !stablehlo.token
                    %7 = stablehlo.get_dimension_size %6#0, dim = 0 : (tensor<?x3xf32, #stablehlo.bounds<4, ?>>) -> \
                        tensor<i32>
                    %c_0 = stablehlo.constant dense<3> : tensor<i32>
                    %c_1 = stablehlo.constant dense<4> : tensor<i32>
                    %8 = stablehlo.set_dimension_size %6#0, %c_1, dim = 0 : (tensor<?x3xf32, #stablehlo.bounds<4, ?>>, \
                        tensor<i32>) -> tensor<4x3xf32>
                    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
                    %9 = stablehlo.pad %8, %cst, low = [0, 0], high = [0, 1], interior = [0, 0] : (tensor<4x3xf32>, \
                        tensor<f32>) -> tensor<4x4xf32>
                    %10 = stablehlo.set_dimension_size %9, %7, dim = 0 : (tensor<4x4xf32>, tensor<i32>) -> \
                        tensor<?x4xf32, #stablehlo.bounds<4, ?>>
                    %11 = stablehlo.set_dimension_size %10, %c_0, dim = 1 : (tensor<?x4xf32, #stablehlo.bounds<4, ?>>, \
                        tensor<i32>) -> tensor<?x?xf32, #stablehlo.bounds<4, 4>>
                    %12 = stablehlo.get_dimension_size %11, dim = 0 : (tensor<?x?xf32, #stablehlo.bounds<4, 4>>) -> \
                        tensor<i32>
                    %13 = stablehlo.convert %12 : (tensor<i32>) -> tensor<i64>
                    %14 = stablehlo.get_dimension_size %11, dim = 1 : (tensor<?x?xf32, #stablehlo.bounds<4, 4>>) -> \
                        tensor<i32>
                    %15 = stablehlo.convert %14 : (tensor<i32>) -> tensor<i64>
                    return %11, %13, %15 : tensor<?x?xf32, #stablehlo.bounds<4, 4>>, tensor<i64>, tensor<i64>
                  }
                }
            "},
        );

        let fixed = DimensionType::new("fixed", DimensionBounds::new(2, Some(3))?);
        let source =
            ArrayType::new(DataType::F32, Shape::new(vec![fixed.dimension().clone(), b.simplified_dimension()]));
        let mut builder = ProgramBuilder::new();
        let input = builder.add_input(source.clone());
        let output = builder.add_instruction(
            CastOperation::checked(ArrayType::new_static(DataType::F32, [2, 3]), vec![source])?,
            vec![],
            vec![input],
            None,
        )?[0];
        let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            vec![output],
            vec![Placeholder],
            vec![Placeholder],
        )?;
        let program = unproject_plain_program(program);
        let module = program.to_rendered_mlir("main", &ProgramLoweringOptions::new().without_pruning())?;
        assert_eq!(
            module,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<2x4xf32>, %arg1: tensor<i32>, %arg2: tensor<i32>) -> tensor<2x3xf32> {
                    %0 = stablehlo.set_dimension_size %arg0, %arg1, dim = 0 : (tensor<2x4xf32>, tensor<i32>) -> \
                        tensor<?x4xf32, #stablehlo.bounds<2, ?>>
                    %1 = stablehlo.set_dimension_size %0, %arg2, dim = 1 : (tensor<?x4xf32, #stablehlo.bounds<2, ?>>, \
                        tensor<i32>) -> tensor<?x?xf32, #stablehlo.bounds<2, 4>>
                    %2 = stablehlo.get_dimension_size %1, dim = 1 : (tensor<?x?xf32, #stablehlo.bounds<2, 4>>) -> \
                        tensor<i32>
                    %3 = stablehlo.convert %2 : (tensor<i32>) -> tensor<i64>
                    %c = stablehlo.constant dense<3> : tensor<i64>
                    %4 = stablehlo.compare EQ, %3, %c, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
                    %5 = stablehlo.after_all  : !stablehlo.token
                    %6 = stablehlo.custom_call @ryft.assert(%4, %c, %3, %5) {api_version = 4 : i32, backend_config = \
                        {actor = \"cast\", kind = \"generic\", label_0 = \"expected\", label_1 = \"actual\", \
                        label_count = \"2\", message = \"input dimension `b` must have the declared extent in \
                        `cast`\"}, has_side_effect = true} : (tensor<i1>, tensor<i64>, tensor<i64>, !stablehlo.token) \
                        -> !stablehlo.token
                    %7:2 = stablehlo.optimization_barrier %1, %6 : tensor<?x?xf32, #stablehlo.bounds<2, 4>>, \
                        !stablehlo.token
                    %c_0 = stablehlo.constant dense<2> : tensor<i32>
                    %8 = stablehlo.set_dimension_size %7#0, %c_0, dim = 0 : (tensor<?x?xf32, #stablehlo.bounds<2, 4>>, \
                        tensor<i32>) -> tensor<2x?xf32, #stablehlo.bounds<?, 4>>
                    %c_1 = stablehlo.constant dense<4> : tensor<i32>
                    %9 = stablehlo.set_dimension_size %8, %c_1, dim = 1 : (tensor<2x?xf32, #stablehlo.bounds<?, 4>>, \
                        tensor<i32>) -> tensor<2x4xf32>
                    %10 = stablehlo.slice %9 [0:2, 0:3] : (tensor<2x4xf32>) -> tensor<2x3xf32>
                    return %10 : tensor<2x3xf32>
                  }
                }
            "},
        );

        let source =
            ArrayType::new(DataType::F32, Shape::new(vec![a.simplified_dimension(), b.simplified_dimension()]));
        let target =
            ArrayType::new(DataType::F32, Shape::new(vec![b.simplified_dimension(), a.simplified_dimension()]));
        let mut builder = ProgramBuilder::new();
        let input = builder.add_input(source.clone());
        let output =
            builder.add_instruction(CastOperation::checked(target, vec![source])?, vec![], vec![input], None)?[0];
        let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            vec![output],
            vec![Placeholder],
            vec![Placeholder],
        )?;
        let program = unproject_plain_program(program);
        let module = program.to_rendered_mlir("main", &ProgramLoweringOptions::new().without_pruning())?;
        // Swapping axes states a == b twice, but requires just one runtime comparison.
        assert_eq!(
            module,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<4x4xf32>, %arg1: tensor<i32>, %arg2: tensor<i32>) -> (tensor<?x?xf32, \
                      #stablehlo.bounds<4, 4>>, tensor<i64>, tensor<i64>) {
                    %0 = stablehlo.set_dimension_size %arg0, %arg1, dim = 0 : (tensor<4x4xf32>, tensor<i32>) -> \
                        tensor<?x4xf32, #stablehlo.bounds<4, ?>>
                    %1 = stablehlo.set_dimension_size %0, %arg2, dim = 1 : (tensor<?x4xf32, #stablehlo.bounds<4, ?>>, \
                        tensor<i32>) -> tensor<?x?xf32, #stablehlo.bounds<4, 4>>
                    %2 = stablehlo.get_dimension_size %1, dim = 1 : (tensor<?x?xf32, #stablehlo.bounds<4, 4>>) -> \
                        tensor<i32>
                    %3 = stablehlo.convert %2 : (tensor<i32>) -> tensor<i64>
                    %4 = stablehlo.get_dimension_size %1, dim = 0 : (tensor<?x?xf32, #stablehlo.bounds<4, 4>>) -> \
                        tensor<i32>
                    %5 = stablehlo.convert %4 : (tensor<i32>) -> tensor<i64>
                    %6 = stablehlo.compare EQ, %5, %3, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
                    %7 = stablehlo.after_all  : !stablehlo.token
                    %8 = stablehlo.custom_call @ryft.assert(%6, %3, %5, %7) {api_version = 4 : i32, backend_config = \
                        {actor = \"cast\", kind = \"generic\", label_0 = \"expected\", label_1 = \"actual\", \
                        label_count = \"2\", message = \"input dimension `a` must have one extent in `cast`\"}, \
                        has_side_effect = true} : (tensor<i1>, tensor<i64>, tensor<i64>, !stablehlo.token) -> \
                        !stablehlo.token
                    %9:2 = stablehlo.optimization_barrier %1, %8 : tensor<?x?xf32, #stablehlo.bounds<4, 4>>, \
                        !stablehlo.token
                    %10 = stablehlo.get_dimension_size %9#0, dim = 0 : (tensor<?x?xf32, #stablehlo.bounds<4, 4>>) -> \
                        tensor<i32>
                    %11 = stablehlo.convert %10 : (tensor<i32>) -> tensor<i64>
                    %12 = stablehlo.get_dimension_size %9#0, dim = 1 : (tensor<?x?xf32, #stablehlo.bounds<4, 4>>) -> \
                        tensor<i32>
                    %13 = stablehlo.convert %12 : (tensor<i32>) -> tensor<i64>
                    return %9#0, %11, %13 : tensor<?x?xf32, #stablehlo.bounds<4, 4>>, tensor<i64>, tensor<i64>
                  }
                }
            "},
        );
        Ok(())
    }

    #[test]
    fn test_cast_operation_lower_omits_proven_witness_checks() -> Result<(), Error> {
        let bounds = DimensionBounds::positive(Some(5))?;
        let [a, b] = ["a", "b"].map(|name| DimensionType::new(name, bounds));
        let input_type =
            ArrayType::new(DataType::F32, Shape::new(vec![a.simplified_dimension(), b.simplified_dimension()]));
        let output_type =
            ArrayType::new(DataType::F32, Shape::new(vec![a.simplified_dimension(), Dimension::Static(2)]));
        let mut builder = ProgramBuilder::new();
        let value = builder.add_input(input_type.clone());
        let witness = builder.add_input(input_type.clone());
        let output = builder.add_instruction(
            CastOperation::checked(output_type, vec![input_type.clone(), input_type])?,
            Vec::new(),
            vec![value, witness],
            None,
        )?[0];
        let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            vec![output],
            vec![Placeholder; 2],
            vec![Placeholder],
        )?;
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f32[a, b], %1:f32[a, b] .
                let %2:f32[a, 2] = cast [type=f32[a, 2], inputs=[f32[a, b], f32[a, b]], checked=true] %0 %1
                in (%2)"},
        );
        let program = unproject_plain_program(program);
        let module = program.to_rendered_mlir("main", &ProgramLoweringOptions::new().without_pruning())?;
        // Only b == 2 is conditional. Both input arrays already carry the same a and b identities.
        assert_eq!(
            module,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<4x4xf32>, %arg1: tensor<4x4xf32>, %arg2: tensor<i32>, %arg3: \
                      tensor<i32>, %arg4: tensor<i32>, %arg5: tensor<i32>) -> (tensor<?x2xf32, #stablehlo.bounds<4, \
                      ?>>, tensor<i64>) {
                    %0 = stablehlo.set_dimension_size %arg0, %arg2, dim = 0 : (tensor<4x4xf32>, tensor<i32>) -> \
                        tensor<?x4xf32, #stablehlo.bounds<4, ?>>
                    %1 = stablehlo.set_dimension_size %0, %arg3, dim = 1 : (tensor<?x4xf32, #stablehlo.bounds<4, ?>>, \
                        tensor<i32>) -> tensor<?x?xf32, #stablehlo.bounds<4, 4>>
                    %2 = stablehlo.set_dimension_size %arg1, %arg4, dim = 0 : (tensor<4x4xf32>, tensor<i32>) -> \
                        tensor<?x4xf32, #stablehlo.bounds<4, ?>>
                    %3 = stablehlo.set_dimension_size %2, %arg5, dim = 1 : (tensor<?x4xf32, #stablehlo.bounds<4, ?>>, \
                        tensor<i32>) -> tensor<?x?xf32, #stablehlo.bounds<4, 4>>
                    %4 = stablehlo.get_dimension_size %1, dim = 1 : (tensor<?x?xf32, #stablehlo.bounds<4, 4>>) -> \
                        tensor<i32>
                    %5 = stablehlo.convert %4 : (tensor<i32>) -> tensor<i64>
                    %c = stablehlo.constant dense<2> : tensor<i64>
                    %6 = stablehlo.compare EQ, %5, %c, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
                    %7 = stablehlo.after_all  : !stablehlo.token
                    %8 = stablehlo.custom_call @ryft.assert(%6, %c, %5, %7) {api_version = 4 : i32, backend_config = \
                        {actor = \"cast\", kind = \"generic\", label_0 = \"expected\", label_1 = \"actual\", \
                        label_count = \"2\", message = \"input dimension `b` must have the declared extent in \
                        `cast`\"}, has_side_effect = true} : (tensor<i1>, tensor<i64>, tensor<i64>, !stablehlo.token) \
                        -> !stablehlo.token
                    %9:3 = stablehlo.optimization_barrier %1, %3, %8 : tensor<?x?xf32, #stablehlo.bounds<4, 4>>, \
                        tensor<?x?xf32, #stablehlo.bounds<4, 4>>, !stablehlo.token
                    %10 = stablehlo.get_dimension_size %9#0, dim = 0 : (tensor<?x?xf32, #stablehlo.bounds<4, 4>>) -> \
                        tensor<i32>
                    %c_0 = stablehlo.constant dense<4> : tensor<i32>
                    %11 = stablehlo.set_dimension_size %9#0, %c_0, dim = 0 : (tensor<?x?xf32, #stablehlo.bounds<4, 4>>, \
                        tensor<i32>) -> tensor<4x?xf32, #stablehlo.bounds<?, 4>>
                    %c_1 = stablehlo.constant dense<4> : tensor<i32>
                    %12 = stablehlo.set_dimension_size %11, %c_1, dim = 1 : (tensor<4x?xf32, #stablehlo.bounds<?, 4>>, \
                        tensor<i32>) -> tensor<4x4xf32>
                    %13 = stablehlo.slice %12 [0:4, 0:2] : (tensor<4x4xf32>) -> tensor<4x2xf32>
                    %14 = stablehlo.set_dimension_size %13, %10, dim = 0 : (tensor<4x2xf32>, tensor<i32>) -> \
                        tensor<?x2xf32, #stablehlo.bounds<4, ?>>
                    %15 = stablehlo.get_dimension_size %14, dim = 0 : (tensor<?x2xf32, #stablehlo.bounds<4, ?>>) -> \
                        tensor<i32>
                    %16 = stablehlo.convert %15 : (tensor<i32>) -> tensor<i64>
                    return %14, %16 : tensor<?x2xf32, #stablehlo.bounds<4, ?>>, tensor<i64>
                  }
                }
            "},
        );
        Ok(())
    }

    #[test]
    fn test_cast_operation_lower_repeated_static_check() -> Result<(), Error> {
        let n = DimensionType::new("n", DimensionBounds::positive(Some(5))?);
        let input_type = ArrayType::new(DataType::F64, Shape::new(vec![n.simplified_dimension(); 2]));
        let output_type = ArrayType::new_static(DataType::F64, [2, 2]);
        let mut builder = ProgramBuilder::new();
        let input = builder.add_input(input_type.clone());
        let output = builder.add_instruction(
            CastOperation::checked(output_type.clone(), vec![input_type])?,
            Vec::new(),
            vec![input],
            None,
        )?[0];
        let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            vec![output],
            vec![Placeholder],
            vec![Placeholder],
        )?;
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f64[n, n] .
                let %1:f64[2, 2] = cast [type=f64[2, 2], inputs=[f64[n, n]], checked=true] %0
                in (%1)"},
        );
        let program = unproject_plain_program(program);
        let module = program.to_rendered_mlir("main", &ProgramLoweringOptions::new().without_pruning())?;
        assert_eq!(
            module,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<4x4xf64>, %arg1: tensor<i32>, %arg2: tensor<i32>) -> tensor<2x2xf64> {
                    %0 = stablehlo.set_dimension_size %arg0, %arg1, dim = 0 : (tensor<4x4xf64>, tensor<i32>) -> \
                        tensor<?x4xf64, #stablehlo.bounds<4, ?>>
                    %1 = stablehlo.set_dimension_size %0, %arg2, dim = 1 : (tensor<?x4xf64, #stablehlo.bounds<4, ?>>, \
                        tensor<i32>) -> tensor<?x?xf64, #stablehlo.bounds<4, 4>>
                    %2 = stablehlo.get_dimension_size %1, dim = 0 : (tensor<?x?xf64, #stablehlo.bounds<4, 4>>) -> \
                        tensor<i32>
                    %3 = stablehlo.convert %2 : (tensor<i32>) -> tensor<i64>
                    %c = stablehlo.constant dense<2> : tensor<i64>
                    %4 = stablehlo.compare EQ, %3, %c, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
                    %5 = stablehlo.after_all  : !stablehlo.token
                    %6 = stablehlo.custom_call @ryft.assert(%4, %c, %3, %5) {api_version = 4 : i32, backend_config = \
                        {actor = \"cast\", kind = \"generic\", label_0 = \"expected\", label_1 = \"actual\", \
                        label_count = \"2\", message = \"input dimension `n` must have the declared extent in \
                        `cast`\"}, has_side_effect = true} : (tensor<i1>, tensor<i64>, tensor<i64>, !stablehlo.token) \
                        -> !stablehlo.token
                    %7:2 = stablehlo.optimization_barrier %1, %6 : tensor<?x?xf64, #stablehlo.bounds<4, 4>>, \
                        !stablehlo.token
                    %c_0 = stablehlo.constant dense<4> : tensor<i32>
                    %8 = stablehlo.set_dimension_size %7#0, %c_0, dim = 0 : (tensor<?x?xf64, #stablehlo.bounds<4, 4>>, \
                        tensor<i32>) -> tensor<4x?xf64, #stablehlo.bounds<?, 4>>
                    %c_1 = stablehlo.constant dense<4> : tensor<i32>
                    %9 = stablehlo.set_dimension_size %8, %c_1, dim = 1 : (tensor<4x?xf64, #stablehlo.bounds<?, 4>>, \
                        tensor<i32>) -> tensor<4x4xf64>
                    %10 = stablehlo.slice %9 [0:2, 0:2] : (tensor<4x4xf64>) -> tensor<2x2xf64>
                    return %10 : tensor<2x2xf64>
                  }
                }
            "},
        );
        let input = MixedValue::Array(vec![1f64; 16], vec![4, 4]);
        let client = execution_client();
        assert_eq!(
            execute_mixed_program(client, &program, std::slice::from_ref(&input), &[2, 2])?,
            vec![MixedValue::Array(vec![1f64; 4], vec![2, 2])],
        );
        let error = execute_mixed_program(client, &program, &[input], &[3, 3]).unwrap_err().to_string();
        assert_eq!(
            error,
            "assertion failed: input dimension `n` must have the declared extent in `cast`; expected=2, actual=3",
        );
        Ok(())
    }

    #[test]
    fn test_cast_operation_lower_dimension_witness_checks() -> Result<(), Error> {
        let bounds = DimensionBounds::positive(Some(5))?;
        let [a, b, c] = ["a", "b", "c"].map(|name| DimensionType::new(name, bounds));
        let input_type =
            ArrayType::new(DataType::F64, Shape::new(vec![a.simplified_dimension(), b.simplified_dimension()]));
        let output_type =
            ArrayType::new(DataType::F64, Shape::new(vec![a.simplified_dimension(), Dimension::Static(2)]));
        let client = execution_client();
        // An array axis and a first-class dimension can share an actual identity, so a witness of the identity `b`
        // needs no comparison beyond the declared extent of `b`. Equal non-singleton bounds on an independent identity
        // prove nothing, so a witness of `c` retains its own comparison and fails for extent 3.
        let cases = [
            (
                b.clone(),
                indoc! {"
                    module {
                      func.func @main(%arg0: tensor<i64>, %arg1: tensor<4x4xf64>, %arg2: tensor<i32>, %arg3: \
                          tensor<i32>) -> (tensor<?x2xf64, #stablehlo.bounds<4, ?>>, tensor<i64>) {
                        %0 = stablehlo.set_dimension_size %arg1, %arg2, dim = 0 : (tensor<4x4xf64>, tensor<i32>) -> \
                            tensor<?x4xf64, #stablehlo.bounds<4, ?>>
                        %1 = stablehlo.set_dimension_size %0, %arg3, dim = 1 : \
                            (tensor<?x4xf64, #stablehlo.bounds<4, ?>>, tensor<i32>) -> \
                            tensor<?x?xf64, #stablehlo.bounds<4, 4>>
                        %2 = stablehlo.get_dimension_size %1, dim = 1 : (tensor<?x?xf64, #stablehlo.bounds<4, 4>>) -> \
                            tensor<i32>
                        %3 = stablehlo.convert %2 : (tensor<i32>) -> tensor<i64>
                        %c = stablehlo.constant dense<2> : tensor<i64>
                        %4 = stablehlo.compare EQ, %3, %c, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
                        %5 = stablehlo.after_all  : !stablehlo.token
                        %6 = stablehlo.custom_call @ryft.assert(%4, %c, %3, %5) {api_version = 4 : i32, backend_config \
                            = {actor = \"cast\", kind = \"generic\", label_0 = \"expected\", label_1 = \"actual\", \
                            label_count = \"2\", message = \"input dimension `b` must have the declared extent in \
                            `cast`\"}, has_side_effect = true} : (tensor<i1>, tensor<i64>, tensor<i64>, \
                            !stablehlo.token) -> !stablehlo.token
                        %7:3 = stablehlo.optimization_barrier %1, %arg0, %6 : \
                            tensor<?x?xf64, #stablehlo.bounds<4, 4>>, tensor<i64>, !stablehlo.token
                        %8 = stablehlo.get_dimension_size %7#0, dim = 0 : (tensor<?x?xf64, #stablehlo.bounds<4, 4>>) \
                            -> tensor<i32>
                        %c_0 = stablehlo.constant dense<4> : tensor<i32>
                        %9 = stablehlo.set_dimension_size %7#0, %c_0, dim = 0 : \
                            (tensor<?x?xf64, #stablehlo.bounds<4, 4>>, tensor<i32>) -> \
                            tensor<4x?xf64, #stablehlo.bounds<?, 4>>
                        %c_1 = stablehlo.constant dense<4> : tensor<i32>
                        %10 = stablehlo.set_dimension_size %9, %c_1, dim = 1 : \
                            (tensor<4x?xf64, #stablehlo.bounds<?, 4>>, tensor<i32>) -> tensor<4x4xf64>
                        %11 = stablehlo.slice %10 [0:4, 0:2] : (tensor<4x4xf64>) -> tensor<4x2xf64>
                        %12 = stablehlo.set_dimension_size %11, %8, dim = 0 : (tensor<4x2xf64>, tensor<i32>) -> \
                            tensor<?x2xf64, #stablehlo.bounds<4, ?>>
                        %13 = stablehlo.get_dimension_size %12, dim = 0 : (tensor<?x2xf64, #stablehlo.bounds<4, ?>>) \
                            -> tensor<i32>
                        %14 = stablehlo.convert %13 : (tensor<i32>) -> tensor<i64>
                        return %12, %14 : tensor<?x2xf64, #stablehlo.bounds<4, ?>>, tensor<i64>
                      }
                    }
                "},
            ),
            (
                c,
                indoc! {"
                    module {
                      func.func @main(%arg0: tensor<i64>, %arg1: tensor<4x4xf64>, %arg2: tensor<i32>, %arg3: \
                          tensor<i32>) -> (tensor<?x2xf64, #stablehlo.bounds<4, ?>>, tensor<i64>) {
                        %0 = stablehlo.set_dimension_size %arg1, %arg2, dim = 0 : (tensor<4x4xf64>, tensor<i32>) -> \
                            tensor<?x4xf64, #stablehlo.bounds<4, ?>>
                        %1 = stablehlo.set_dimension_size %0, %arg3, dim = 1 : \
                            (tensor<?x4xf64, #stablehlo.bounds<4, ?>>, tensor<i32>) -> \
                            tensor<?x?xf64, #stablehlo.bounds<4, 4>>
                        %2 = stablehlo.get_dimension_size %1, dim = 1 : (tensor<?x?xf64, #stablehlo.bounds<4, 4>>) -> \
                            tensor<i32>
                        %3 = stablehlo.convert %2 : (tensor<i32>) -> tensor<i64>
                        %c = stablehlo.constant dense<2> : tensor<i64>
                        %4 = stablehlo.compare EQ, %3, %c, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
                        %5 = stablehlo.after_all  : !stablehlo.token
                        %6 = stablehlo.custom_call @ryft.assert(%4, %c, %3, %5) {api_version = 4 : i32, backend_config \
                            = {actor = \"cast\", kind = \"generic\", label_0 = \"expected\", label_1 = \"actual\", \
                            label_count = \"2\", message = \"input dimension `b` must have the declared extent in \
                            `cast`\"}, has_side_effect = true} : (tensor<i1>, tensor<i64>, tensor<i64>, \
                            !stablehlo.token) -> !stablehlo.token
                        %7 = stablehlo.get_dimension_size %1, dim = 1 : (tensor<?x?xf64, #stablehlo.bounds<4, 4>>) -> \
                            tensor<i32>
                        %8 = stablehlo.convert %7 : (tensor<i32>) -> tensor<i64>
                        %9 = stablehlo.compare EQ, %arg0, %8, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
                        %10 = stablehlo.custom_call @ryft.assert(%9, %8, %arg0, %6) {api_version = 4 : i32, \
                            backend_config = {actor = \"cast\", kind = \"generic\", label_0 = \"expected\", label_1 = \
                            \"actual\", label_count = \"2\", message = \"input dimension `b` must have one extent in \
                            `cast`\"}, has_side_effect = true} : (tensor<i1>, tensor<i64>, tensor<i64>, \
                            !stablehlo.token) -> !stablehlo.token
                        %11:3 = stablehlo.optimization_barrier %1, %arg0, %10 : \
                            tensor<?x?xf64, #stablehlo.bounds<4, 4>>, tensor<i64>, !stablehlo.token
                        %12 = stablehlo.get_dimension_size %11#0, dim = 0 : (tensor<?x?xf64, #stablehlo.bounds<4, 4>>) \
                            -> tensor<i32>
                        %c_0 = stablehlo.constant dense<4> : tensor<i32>
                        %13 = stablehlo.set_dimension_size %11#0, %c_0, dim = 0 : \
                            (tensor<?x?xf64, #stablehlo.bounds<4, 4>>, tensor<i32>) -> \
                            tensor<4x?xf64, #stablehlo.bounds<?, 4>>
                        %c_1 = stablehlo.constant dense<4> : tensor<i32>
                        %14 = stablehlo.set_dimension_size %13, %c_1, dim = 1 : \
                            (tensor<4x?xf64, #stablehlo.bounds<?, 4>>, tensor<i32>) -> tensor<4x4xf64>
                        %15 = stablehlo.slice %14 [0:4, 0:2] : (tensor<4x4xf64>) -> tensor<4x2xf64>
                        %16 = stablehlo.set_dimension_size %15, %12, dim = 0 : (tensor<4x2xf64>, tensor<i32>) -> \
                            tensor<?x2xf64, #stablehlo.bounds<4, ?>>
                        %17 = stablehlo.get_dimension_size %16, dim = 0 : (tensor<?x2xf64, #stablehlo.bounds<4, ?>>) \
                            -> tensor<i32>
                        %18 = stablehlo.convert %17 : (tensor<i32>) -> tensor<i64>
                        return %16, %18 : tensor<?x2xf64, #stablehlo.bounds<4, ?>>, tensor<i64>
                      }
                    }
                "},
            ),
        ];
        for (witness_type, expected_module) in cases {
            let mut builder = ArrayIrProgramBuilder::<Constant, Operation>::new();
            let witness = builder.add_input(witness_type.clone().into());
            let value = builder.add_input(input_type.clone().into());
            let output = builder.add_instruction(
                CastOperation::<Type>::checked(
                    output_type.clone().into(),
                    vec![input_type.clone().into(), b.clone().into()],
                )?,
                Vec::new(),
                vec![value, witness],
                None,
            )?[0];
            let program =
                builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder; 2], vec![Placeholder])?;
            let expected = formatdoc! {"
            lambda %0:{witness_type}, %1:f64[a, b] .
            let %2:f64[a, 2] = cast [type=f64[a, 2], inputs=[f64[a, b], dimension<b ∈ [1, 5)>], checked=true] %1 %0
            in (%2)"};
            assert_eq!(program.to_string(), expected);
            let module = program.to_rendered_mlir(
                "main",
                &ProgramLoweringOptions::new()
                    .with_input_types(&vec![ArrayType::scalar(DataType::I64), input_type.clone()])
                    .with_output_types(&vec![output_type.clone()]),
            )?;
            assert_eq!(module, expected_module);
            let input = MixedValue::Array(vec![1.0; 16], vec![4, 4]);
            assert_eq!(
                execute_mixed_program(client, &program, &[MixedValue::Dimension(2), input.clone()], &[2, 2])?,
                vec![MixedValue::Array(vec![1.0; 4], vec![2, 2]), MixedValue::Dimension(2)],
            );
            if witness_type != b {
                let error = execute_mixed_program(client, &program, &[MixedValue::Dimension(3), input], &[2, 2])
                    .unwrap_err()
                    .to_string();
                assert_eq!(
                    error,
                    "assertion failed: input dimension `b` must have one extent in `cast`; expected=2, actual=3",
                );
            }
        }
        Ok(())
    }

    #[test]
    fn test_cast_operation_lower_checked_ambient_identities() -> Result<(), Error> {
        let bounds = DimensionBounds::positive(Some(5))?;
        let [a, b] = ["a", "b"].map(|name| DimensionType::new(name, bounds));
        let array = ArrayType::new(DataType::F64, Shape::new(vec![a.simplified_dimension(), b.simplified_dimension()]));
        let swapped =
            ArrayType::new(DataType::F64, Shape::new(vec![b.simplified_dimension(), a.simplified_dimension()]));
        let mut builder = ArrayIrProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(array.clone().into());
        let output = builder.add_instruction(
            CastOperation::<Type>::checked(swapped.into(), vec![array.clone().into()])?,
            Vec::new(),
            vec![input],
            None,
        )?[0];
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])?;
        let client = execution_client();
        let input = MixedValue::Array(vec![1f64; 16], vec![4, 4]);
        assert_eq!(
            execute_mixed_program(client, &program, std::slice::from_ref(&input), &[2, 2])?,
            vec![MixedValue::Array(vec![1f64; 4], vec![2, 2]), MixedValue::Dimension(2), MixedValue::Dimension(2)],
        );
        let error = execute_mixed_program(client, &program, std::slice::from_ref(&input), &[2, 3])
            .unwrap_err()
            .to_string();
        assert_eq!(error, "assertion failed: input dimension `a` must have one extent in `cast`; expected=3, actual=2");

        // The primal of a differentiated cast retains that same source declaration. Tangent casts reverse neither
        // the ambient assignments nor their dependence on the checked primal output.
        let differentiated = program.jvp()?;
        assert_eq!(
            differentiated.to_string(),
            indoc! {"
                lambda %0:f64[a, b], %1:f64[a, b] .
                let %2:f64[b, a] = cast [type=f64[b, a], inputs=[f64[a, b]], checked=true] %0
                    %3:f64[b, a] = cast [type=f64[b, a], inputs=[f64[a, b], f64[b, a]]] %1 %2
                in (%2, %3)"},
        );
        assert_eq!(
            execute_mixed_program(client, &differentiated, &[input.clone(), input.clone()], &[2, 2, 2, 2])?,
            vec![
                MixedValue::Array(vec![1f64; 4], vec![2, 2]),
                MixedValue::Array(vec![1f64; 4], vec![2, 2]),
                MixedValue::Dimension(2),
                MixedValue::Dimension(2),
                MixedValue::Dimension(2),
                MixedValue::Dimension(2),
            ],
        );
        let error = execute_mixed_program(client, &differentiated, &[input.clone(), input.clone()], &[2, 3, 2, 3])
            .unwrap_err()
            .to_string();
        assert_eq!(error, "assertion failed: input dimension `a` must have one extent in `cast`; expected=3, actual=2");

        // Keeping the original source and output types accepts rectangular shapes.
        let mut builder = ArrayIrProgramBuilder::<Constant, Operation>::new();
        let value = builder.add_input(array.clone().into());
        let output = builder.add_instruction(
            CastOperation::<Type>::checked(array.clone().into(), vec![array.into()])?,
            Vec::new(),
            vec![value],
            None,
        )?[0];
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])?;
        assert_eq!(
            execute_mixed_program(client, &program, &[input], &[2, 3])?,
            vec![MixedValue::Array(vec![1f64; 6], vec![2, 3]), MixedValue::Dimension(2), MixedValue::Dimension(3)],
        );
        Ok(())
    }

    #[test]
    fn test_cast_operation_lower_checked_mixed_dimensions() -> Result<(), Error> {
        let bounds = DimensionBounds::positive(Some(5))?;
        let [a, b] = ["a", "b"].map(|name| DimensionType::new(name, bounds));
        let input_type =
            ArrayType::new(DataType::F64, Shape::new(vec![b.simplified_dimension(), Dimension::Static(3)]));
        let output_type =
            ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Static(3), a.simplified_dimension()]));
        let witness_type = ArrayType::new(DataType::F64, Shape::new(vec![a.simplified_dimension()]));
        let mut builder = ArrayIrProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(input_type.clone().into());
        let witness = builder.add_input(witness_type.clone().into());
        let output = builder.add_instruction(
            CastOperation::<Type>::checked(output_type.into(), vec![input_type.into(), witness_type.into()])?,
            Vec::new(),
            vec![input, witness],
            None,
        )?[0];
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder; 2], vec![Placeholder])?;
        let client = execution_client();
        let inputs = [MixedValue::Array(vec![1f64; 12], vec![4, 3]), MixedValue::Array(vec![1f64; 4], vec![4])];
        assert_eq!(
            execute_mixed_program(client, &program, &inputs, &[3, 3])?,
            vec![MixedValue::Array(vec![1f64; 9], vec![3, 3]), MixedValue::Dimension(3)],
        );
        let error = execute_mixed_program(client, &program, &inputs, &[4, 3]).unwrap_err().to_string();
        assert_eq!(
            error,
            "assertion failed: input dimension `b` must have the declared extent in `cast`; expected=3, actual=4",
        );
        let error = execute_mixed_program(client, &program, &inputs, &[3, 2]).unwrap_err().to_string();
        assert_eq!(error, "assertion failed: input dimension `a` must have one extent in `cast`; expected=3, actual=2");

        // The tangent cast is witnessed by the extent of `b`, which its output type no longer carries, read from the
        // primal input, and by the extent of `a`, which it introduces, read from the checked primal output, so that
        // the tangent also stays behind the primal check.
        assert_eq!(
            program.jvp()?.to_string(),
            indoc! {"
                lambda %0:f64[b, 3], %1:f64[a], %2:f64[b, 3], %3:f64[a] .
                let %4:f64[3, a] = cast [type=f64[3, a], inputs=[f64[b, 3], f64[a]], checked=true] %0 %1
                    %5:dimension<b ∈ [1, 5)> = dimension_size [axis=0] %0
                    %6:dimension<a ∈ [1, 5)> = dimension_size [axis=1] %4
                    %7:f64[3, a] = cast [
                        type=f64[3, a],
                        inputs=[f64[b, 3], dimension<b ∈ [1, 5)>, dimension<a ∈ [1, 5)>],
                    ] %2 %5 %6
                in (%4, %7)"},
        );
        Ok(())
    }

    #[test]
    fn test_cast_operation_lower_checked_static_witnesses() -> Result<(), Error> {
        // A static witness establishes ambient b = 3 before type inference compares the source and target dimensions.
        // The symbolic input still needs its runtime check, before conversion slices its physical bound to 3.
        let bounds = DimensionBounds::positive(Some(5))?;
        let b = DimensionType::new("b", bounds);
        let input_type =
            ArrayType::new(DataType::F64, Shape::new(vec![b.simplified_dimension(), Dimension::Static(3)]));
        let output_type = ArrayType::new_static(DataType::F64, [3, 3]);
        let witness_type = ArrayType::new(DataType::F64, Shape::new(vec![b.simplified_dimension()]));
        let mut builder = ArrayIrProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(input_type.clone().into());
        let witness = builder.add_input(ArrayType::new_static(DataType::F64, [3]).into());
        let output = builder.add_instruction(
            CastOperation::<Type>::checked(output_type.into(), vec![input_type.clone().into(), witness_type.into()])?,
            Vec::new(),
            vec![input, witness],
            None,
        )?[0];
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder; 2], vec![Placeholder])?;
        let module = program.to_rendered_mlir("main", &ProgramLoweringOptions::new())?;
        assert_eq!(
            module,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<4x3xf64>, %arg1: tensor<3xf64>, %arg2: tensor<i32>) -> tensor<3x3xf64> {
                    %0 = stablehlo.set_dimension_size %arg0, %arg2, dim = 0 : (tensor<4x3xf64>, tensor<i32>) -> \
                        tensor<?x3xf64, #stablehlo.bounds<4, ?>>
                    %1 = stablehlo.get_dimension_size %0, dim = 0 : (tensor<?x3xf64, #stablehlo.bounds<4, ?>>) -> \
                        tensor<i32>
                    %2 = stablehlo.convert %1 : (tensor<i32>) -> tensor<i64>
                    %c = stablehlo.constant dense<3> : tensor<i64>
                    %3 = stablehlo.compare EQ, %2, %c, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
                    %4 = stablehlo.after_all  : !stablehlo.token
                    %5 = stablehlo.custom_call @ryft.assert(%3, %c, %2, %4) {api_version = 4 : i32, backend_config = \
                        {actor = \"cast\", kind = \"generic\", label_0 = \"expected\", label_1 = \"actual\", \
                        label_count = \"2\", message = \"input dimension `b` must have the declared extent in \
                        `cast`\"}, has_side_effect = true} : (tensor<i1>, tensor<i64>, tensor<i64>, !stablehlo.token) \
                        -> !stablehlo.token
                    %6:3 = stablehlo.optimization_barrier %0, %arg1, %5 : tensor<?x3xf64, #stablehlo.bounds<4, ?>>, \
                        tensor<3xf64>, !stablehlo.token
                    %c_0 = stablehlo.constant dense<4> : tensor<i32>
                    %7 = stablehlo.set_dimension_size %6#0, %c_0, dim = 0 : (tensor<?x3xf64, #stablehlo.bounds<4, ?>>, \
                        tensor<i32>) -> tensor<4x3xf64>
                    %8 = stablehlo.slice %7 [0:3, 0:3] : (tensor<4x3xf64>) -> tensor<3x3xf64>
                    return %8 : tensor<3x3xf64>
                  }
                }
            "},
        );
        let client = execution_client();
        let inputs = [MixedValue::Array(vec![1f64; 12], vec![4, 3]), MixedValue::Array(vec![1f64; 3], vec![3])];
        assert_eq!(
            execute_mixed_program(client, &program, &inputs, &[3])?,
            vec![MixedValue::Array(vec![1f64; 9], vec![3, 3])],
        );
        let error = execute_mixed_program(client, &program, &inputs, &[4]).unwrap_err().to_string();
        assert_eq!(
            error,
            "assertion failed: input dimension `b` must have the declared extent in `cast`; expected=3, actual=4",
        );
        Ok(())
    }

    #[test]
    fn test_cast_operation_lower_output_layout_dynamic() -> Result<(), Error> {
        let input_type = ArrayType::new(DataType::F64, Shape::new(vec![dynamic_dimension("n", Some(5)), 3.into()]));
        let output_type = input_type.clone().with_layout(Layout::Tiled(TiledLayout::new(vec![0, 1], vec![])));
        for constructor in [CastOperation::checked, CastOperation::unchecked] {
            let mut builder = ProgramBuilder::new();
            let input = builder.add_input(input_type.clone());
            let output = builder.add_instruction(
                constructor(output_type.clone(), vec![input_type.clone()])?,
                vec![],
                vec![input],
                None,
            )?[0];
            let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
                vec![output],
                vec![Placeholder],
                vec![Placeholder],
            )?;
            let program = unproject_plain_program(program);
            assert_eq!(
                program.to_rendered_mlir(
                    "main",
                    &ProgramLoweringOptions::new().without_pruning().with_output_types(&input_type)
                )?,
                indoc! {"
                    module {
                      func.func @main(%arg0: tensor<4x3xf64>, %arg1: tensor<i32>) -> (tensor<?x3xf64, \
                          #stablehlo.bounds<4, ?>>, tensor<i64>) {
                        %0 = stablehlo.set_dimension_size %arg0, %arg1, dim = 0 : (tensor<4x3xf64>, tensor<i32>) -> \
                            tensor<?x3xf64, #stablehlo.bounds<4, ?>>
                        %c = stablehlo.constant dense<4> : tensor<i32>
                        %1 = stablehlo.set_dimension_size %0, %c, dim = 0 : (tensor<?x3xf64, #stablehlo.bounds<4, ?>>, \
                            tensor<i32>) -> tensor<4x3xf64>
                        %2 = stablehlo.custom_call @LayoutConstraint(%1) {operand_layouts = [dense<[0, 1]> : \
                            tensor<2xindex>], result_layouts = [dense<[0, 1]> : tensor<2xindex>]} : (tensor<4x3xf64>) \
                            -> tensor<4x3xf64>
                        %3 = stablehlo.get_dimension_size %0, dim = 0 : (tensor<?x3xf64, #stablehlo.bounds<4, ?>>) -> \
                            tensor<i32>
                        %4 = stablehlo.set_dimension_size %2, %3, dim = 0 : (tensor<4x3xf64>, tensor<i32>) -> \
                            tensor<?x3xf64, #stablehlo.bounds<4, ?>>
                        %5 = stablehlo.get_dimension_size %4, dim = 0 : (tensor<?x3xf64, #stablehlo.bounds<4, ?>>) -> \
                            tensor<i32>
                        %6 = stablehlo.convert %5 : (tensor<i32>) -> tensor<i64>
                        return %4, %6 : tensor<?x3xf64, #stablehlo.bounds<4, ?>>, tensor<i64>
                      }
                    }
                "},
            );
            assert!(matches!(
                program.to_rendered_mlir("main", &ProgramLoweringOptions::new()),
                Err(Error::Lowering(LoweringError::UnsupportedOperation { reason, .. }))
                    if reason == "non-row-major bounded-dynamic output layout `tiled{0,1}`",
            ));
        }
        Ok(())
    }

    #[test]
    fn test_cast_operation_lower_widening_with_output_layout() -> Result<(), Error> {
        // Widening a static axis to a bounded dynamic one pads the physical buffer to the bound, and the requested
        // layout constrains that whole physical buffer before the runtime extent is restored on the constrained value.
        // A second cast drops the layout again so that the executable boundary stays row-major.
        let n = DimensionType::new("n", DimensionBounds::positive(Some(5))?);
        let exact = ArrayType::new_static(DataType::F64, [2, 3]);
        let symbolic = ArrayType::new(DataType::F64, Shape::new(vec![n.simplified_dimension(), Dimension::Static(3)]));
        let laid_out = symbolic.clone().with_layout(Layout::Tiled(TiledLayout::new(vec![0, 1], vec![])));
        let mut builder = ArrayIrProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(exact.clone().into());
        let witness = builder.add_input(symbolic.clone().into());
        let widened = builder.add_instruction(
            CastOperation::<Type>::checked(
                laid_out.clone().into(),
                vec![exact.clone().into(), symbolic.clone().into()],
            )?,
            Vec::new(),
            vec![input, witness],
            None,
        )?[0];
        let output = builder.add_instruction(
            CastOperation::<Type>::unchecked(symbolic.clone().into(), vec![laid_out.into()])?,
            Vec::new(),
            vec![widened],
            None,
        )?[0];
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder; 2], vec![Placeholder])?;
        let module = program.to_rendered_mlir("main", &ProgramLoweringOptions::new())?;
        assert_eq!(
            module,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<2x3xf64>, %arg1: tensor<4x3xf64>, %arg2: tensor<i32>) -> \
                      (tensor<?x3xf64, #stablehlo.bounds<4, ?>>, tensor<i64>) {
                    %0 = stablehlo.set_dimension_size %arg1, %arg2, dim = 0 : (tensor<4x3xf64>, tensor<i32>) -> \
                        tensor<?x3xf64, #stablehlo.bounds<4, ?>>
                    %c = stablehlo.constant dense<2> : tensor<i64>
                    %1 = stablehlo.get_dimension_size %0, dim = 0 : (tensor<?x3xf64, #stablehlo.bounds<4, ?>>) -> \
                        tensor<i32>
                    %2 = stablehlo.convert %1 : (tensor<i32>) -> tensor<i64>
                    %3 = stablehlo.compare EQ, %2, %c, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
                    %4 = stablehlo.after_all  : !stablehlo.token
                    %5 = stablehlo.custom_call @ryft.assert(%3, %c, %2, %4) {api_version = 4 : i32, backend_config = \
                        {actor = \"cast\", kind = \"generic\", label_0 = \"expected\", label_1 = \"actual\", \
                        label_count = \"2\", message = \"input dimension `n` must have one extent in `cast`\"}, \
                        has_side_effect = true} : (tensor<i1>, tensor<i64>, tensor<i64>, !stablehlo.token) -> \
                        !stablehlo.token
                    %6:3 = stablehlo.optimization_barrier %arg0, %0, %5 : tensor<2x3xf64>, \
                        tensor<?x3xf64, #stablehlo.bounds<4, ?>>, !stablehlo.token
                    %c_0 = stablehlo.constant dense<2> : tensor<i32>
                    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f64>
                    %7 = stablehlo.pad %6#0, %cst, low = [0, 0], high = [2, 0], interior = [0, 0] : (tensor<2x3xf64>, \
                        tensor<f64>) -> tensor<4x3xf64>
                    %8 = stablehlo.set_dimension_size %7, %c_0, dim = 0 : (tensor<4x3xf64>, tensor<i32>) -> \
                        tensor<?x3xf64, #stablehlo.bounds<4, ?>>
                    %c_1 = stablehlo.constant dense<4> : tensor<i32>
                    %9 = stablehlo.set_dimension_size %8, %c_1, dim = 0 : (tensor<?x3xf64, #stablehlo.bounds<4, ?>>, \
                        tensor<i32>) -> tensor<4x3xf64>
                    %10 = stablehlo.custom_call @LayoutConstraint(%9) {operand_layouts = \
                        [dense<[0, 1]> : tensor<2xindex>], result_layouts = [dense<[0, 1]> : tensor<2xindex>]} : \
                        (tensor<4x3xf64>) -> tensor<4x3xf64>
                    %11 = stablehlo.get_dimension_size %8, dim = 0 : (tensor<?x3xf64, #stablehlo.bounds<4, ?>>) -> \
                        tensor<i32>
                    %12 = stablehlo.set_dimension_size %10, %11, dim = 0 : (tensor<4x3xf64>, tensor<i32>) -> \
                        tensor<?x3xf64, #stablehlo.bounds<4, ?>>
                    %13 = stablehlo.get_dimension_size %12, dim = 0 : (tensor<?x3xf64, #stablehlo.bounds<4, ?>>) -> \
                        tensor<i32>
                    %14 = stablehlo.convert %13 : (tensor<i32>) -> tensor<i64>
                    return %12, %14 : tensor<?x3xf64, #stablehlo.bounds<4, ?>>, tensor<i64>
                  }
                }
            "},
        );
        let client = execution_client();
        let inputs = [
            MixedValue::Array((1..=6).map(f64::from).collect(), vec![2, 3]),
            MixedValue::Array(vec![0.0; 12], vec![4, 3]),
        ];
        assert_eq!(
            execute_mixed_program(client, &program, &inputs, &[2])?,
            vec![MixedValue::Array((1..=6).map(f64::from).collect(), vec![2, 3]), MixedValue::Dimension(2)],
        );
        let error = execute_mixed_program(client, &program, &inputs, &[3]).unwrap_err().to_string();
        assert_eq!(error, "assertion failed: input dimension `n` must have one extent in `cast`; expected=2, actual=3");
        Ok(())
    }

    #[test]
    fn test_cast_operation_lower_layout_after_bound_change() -> Result<(), Error> {
        const TARGET: &str = "ryft.test.physical_f64_copy";
        static REGISTRATION: OnceLock<Result<(), ryft_pjrt::Error>> = OnceLock::new();

        /// Copies the physical storage of the single `f64` operand, in memory order, into the rank-1 `f64` result.
        unsafe extern "C" fn handler(raw: *mut XLA_FFI_CallFrame) -> *mut XLA_FFI_Error {
            // SAFETY: XLA provides a valid call frame, operand buffer, and result allocation for this invocation, and
            // the program below declares a result with as many elements as its operand.
            unsafe {
                let Ok(frame) = FfiCallFrame::from_c_api(raw) else { return std::ptr::null_mut() };
                if frame.register_metadata(FfiTypeId::default()) || frame.stage() != FfiExecutionStage::Execution {
                    return std::ptr::null_mut();
                }
                let Ok(api) = frame.api() else { return std::ptr::null_mut() };
                let (Ok(FfiInput::Buffer { buffer: input }), Ok(FfiOutput::Buffer { buffer: output })) =
                    (frame.input(0), frame.output(0))
                else {
                    return FfiError::invalid_argument("expected one operand and one result buffer").to_c_api(api);
                };
                let length = output.dimensions().iter().product::<i64>() as usize;
                std::ptr::copy_nonoverlapping(input.data() as *const f64, output.data() as *mut f64, length);
                std::ptr::null_mut()
            }
        }

        // The first cast constrains the physical buffer to its new column-major layout. The second cast keeps that
        // layout but narrows the bounded dynamic axis, which slices a new buffer that it does not constrain again.
        // Layouts are only observable where a value crosses a boundary (i.e., executable inputs and outputs, and custom
        // call inputs and outputs). The custom call explicitly requests the column-major layout to observe this
        // storage. XLA rejects bounded dynamic custom call operands and bounded dynamic executable outputs whose layout
        // is not row-major, so only a static output of such a cast can be observed, and its consumer still receives
        // the declared column-major storage.
        // The copying handler reads and writes its buffers through host pointers, so this test always runs on the CPU
        // client rather than on the configured execution platform, whose buffers may live in device memory.
        let client = cpu_client(1);
        REGISTRATION
            .get_or_init(|| {
                client.register_ffi_handler(
                    TARGET,
                    &client.platform_name()?,
                    FfiHandler::from(handler as XLA_FFI_Handler),
                    FfiHandlerTraits::NONE,
                )
            })
            .clone()?;
        let n = DimensionType::new("n", DimensionBounds::positive(Some(5))?);
        let layout = Layout::Tiled(TiledLayout::new(vec![0, 1], vec![]));
        let source = ArrayType::new(DataType::F64, Shape::new(vec![n.simplified_dimension(), Dimension::Static(3)]));
        let laid_out = source.clone().with_layout(layout.clone());
        let narrowed = ArrayType::new_static(DataType::F64, [2, 3]).with_layout(layout.clone());
        let copied = ArrayType::new_static(DataType::F64, [6]);
        let mut builder = ArrayIrProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(source.clone().into());
        let value = builder.add_instruction(
            CastOperation::<Type>::unchecked(laid_out.clone().into(), vec![source.clone().into()])?,
            Vec::new(),
            vec![input],
            None,
        )?[0];
        let value = builder.add_instruction(
            CastOperation::<Type>::unchecked(narrowed.into(), vec![laid_out.into()])?,
            Vec::new(),
            vec![value],
            None,
        )?[0];
        let output = builder.add_instruction(
            CustomCallOperation::new(TARGET, vec![copied.clone()]).with_input_layouts([Some(layout)]),
            Vec::new(),
            vec![value],
            None,
        )?[0];
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])?;
        let module = program.to_rendered_mlir("main", &ProgramLoweringOptions::new())?;
        assert_eq!(
            module,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<4x3xf64>, %arg1: tensor<i32>) -> tensor<6xf64> {
                    %0 = stablehlo.set_dimension_size %arg0, %arg1, dim = 0 : (tensor<4x3xf64>, tensor<i32>) -> \
                        tensor<?x3xf64, #stablehlo.bounds<4, ?>>
                    %c = stablehlo.constant dense<4> : tensor<i32>
                    %1 = stablehlo.set_dimension_size %0, %c, dim = 0 : (tensor<?x3xf64, #stablehlo.bounds<4, ?>>, \
                        tensor<i32>) -> tensor<4x3xf64>
                    %2 = stablehlo.custom_call @LayoutConstraint(%1) {operand_layouts = \
                        [dense<[0, 1]> : tensor<2xindex>], result_layouts = [dense<[0, 1]> : tensor<2xindex>]} : \
                        (tensor<4x3xf64>) -> tensor<4x3xf64>
                    %3 = stablehlo.get_dimension_size %0, dim = 0 : (tensor<?x3xf64, #stablehlo.bounds<4, ?>>) -> \
                        tensor<i32>
                    %4 = stablehlo.set_dimension_size %2, %3, dim = 0 : (tensor<4x3xf64>, tensor<i32>) -> \
                        tensor<?x3xf64, #stablehlo.bounds<4, ?>>
                    %c_0 = stablehlo.constant dense<4> : tensor<i32>
                    %5 = stablehlo.set_dimension_size %4, %c_0, dim = 0 : (tensor<?x3xf64, #stablehlo.bounds<4, ?>>, \
                        tensor<i32>) -> tensor<4x3xf64>
                    %6 = stablehlo.slice %5 [0:2, 0:3] : (tensor<4x3xf64>) -> tensor<2x3xf64>
                    %7 = stablehlo.custom_call @ryft.test.physical_f64_copy(%6) {api_version = 4 : i32, backend_config \
                        = {}, operand_layouts = [dense<[0, 1]> : tensor<2xindex>], result_layouts = \
                        [dense<0> : tensor<1xindex>]} : (tensor<2x3xf64>) -> tensor<6xf64>
                    return %7 : tensor<6xf64>
                  }
                }
            "},
        );
        assert_eq!(
            execute_mixed_program(
                client,
                &program,
                &[MixedValue::Array(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], vec![4, 3])],
                &[2],
            )?,
            vec![MixedValue::Array(vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0], vec![6])],
        );
        Ok(())
    }

    #[test]
    #[allow(deprecated)] // Inspect physical output storage independently of the lowered IR.
    fn test_cast_operation_lower_layouts_in_shard_map() -> Result<(), Error> {
        let mesh = test_manual_mesh("x", 1);
        let sharding = Sharding::replicated(mesh.clone(), 2);
        let layout = Layout::Tiled(TiledLayout::new(vec![0, 1], vec![]));
        let input_type = ArrayType::new_static(DataType::F32, [2, 3]).with_layout(layout.clone());
        let module = shard_map_module::<_, ArrayType, ArrayType>(
            |_, input| {
                let input = input.cast(input.r#type().into_owned().with_layout(None), &[])?;
                input.cast(input.r#type().into_owned().with_layout(layout.clone()), &[])
            },
            input_type,
            mesh,
            sharding.clone(),
            sharding,
            ShardMapOptions::new(),
        )?;
        assert_eq!(
            module,
            indoc! {"
                module {
                  sdy.mesh @mesh = <[\"x\"=1]>
                  func.func @main(%arg0: tensor<2x3xf32> {mhlo.layout_mode = \"{0,1}\", \
                      sdy.sharding = #sdy.sharding<@mesh, [{}, {}], replicated={\"x\"}>}) \
                      -> (tensor<2x3xf32> {mhlo.layout_mode = \"{0,1}\", \
                      sdy.sharding = #sdy.sharding<@mesh, [{}, {}], replicated={\"x\"}>}) {
                    %0 = sdy.manual_computation(%arg0) in_shardings=[<@mesh, [{}, {}], replicated={\"x\"}>] \
                        out_shardings=[<@mesh, [{}, {}], replicated={\"x\"}>] \
                        manual_axes={\"x\"} (%arg1: tensor<2x3xf32>) {
                      %1 = stablehlo.custom_call @LayoutConstraint(%arg1) {\
                          operand_layouts = [dense<[0, 1]> : tensor<2xindex>], \
                          result_layouts = [dense<[0, 1]> : tensor<2xindex>]} : (tensor<2x3xf32>) -> tensor<2x3xf32>
                      sdy.return %1 : tensor<2x3xf32>
                    } : (tensor<2x3xf32>) -> tensor<2x3xf32>
                    return %0 : tensor<2x3xf32>
                  }
                }
            "},
        );
        let client = execution_client();
        let executable = client.compile(
            &PjrtProgram::Mlir { bytecode: module.into_bytes() },
            &test_compilation_options(client, Some(1)),
        )?;
        let device = client.addressable_devices()?.remove(0);
        let values = vec![1f32, 2., 3., 4., 5., 6.];
        let buffer = client.buffer(
            values_to_bytes(&values).as_slice(),
            BufferType::F32,
            [2, 3],
            None,
            device,
            Some(layout.to_pjrt()?),
        )?;
        let inputs = vec![ExecutionInput { buffer: Arc::new(buffer), donatable: false }];
        let outputs = executable
            .execute(
                vec![ExecutionDeviceInputs { inputs: &inputs, ..Default::default() }],
                vec![],
                0,
                None,
                None,
                None,
                None,
                &[],
            )?
            .block_until_ready()?;
        let output = &outputs[0].outputs[0];
        assert_eq!(output.layout()?, layout.to_pjrt()?);
        let bytes = output.copy_to_host(Some(ryft_pjrt::Layout::dense_major_to_minor(2)))?.r#await()?;
        assert_eq!(values_from_bytes::<f32>(&bytes), values);
        Ok(())
    }

    #[test]
    #[allow(deprecated)] // Inspect the actual buffer, independently of the declared array type.
    fn test_cast_operation_lower_preserves_layouts() -> Result<(), Error> {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build()?.with_device_mesh(mesh.clone());
        let layout = Layout::Tiled(TiledLayout::new(vec![0, 1], vec![]));
        let actual_type = ArrayType::new_static(DataType::F64, [2, 3]);
        let values = vec![1f64, 2., 3., 4., 5., 6.];
        let input =
            Array::from_host_buffer(&session, actual_type.clone(), mesh.clone(), None, values_to_bytes(&values))?;
        let target = input.r#type().into_owned().with_layout(layout.clone());
        let consumer = crate::compile::<_, ArrayType, ArrayType>(
            |input| input.clone() + input,
            input.r#type().into_owned(),
            &session,
            Options::new(mesh.clone()),
        )?;
        for output in [input.cast(target.clone(), &[])?, input.cast_unchecked(target, &[])?] {
            // A single-device array has one addressable shard, whose buffer is local.
            assert_eq!(output.addressable_shards().next().unwrap().buffer().unwrap().layout(), Ok(layout.to_pjrt()?));
            // The next executable must consume the actual column-major buffer and return dense logical values.
            let consumed = output.cast(input.r#type().into_owned(), &[])?;
            assert_eq!(read_first_shard::<f64>(client, &consumed), values);
            assert_eq!(output.copy_to_host()?.elements::<f64>()?, values);
            let destination_mesh = domain_mesh(client, "destination", 1);
            let moved = output.to_placement(
                &session,
                Placement::new(
                    destination_mesh.clone(),
                    Sharding::replicated(destination_mesh.logical_mesh().clone(), 2),
                )?,
            )?;
            assert_eq!(moved.layout(), Some(&layout));
            assert_eq!(moved.copy_to_host()?.elements::<f64>()?, values);
            // A raw buffer may have a known physical layout even when its logical type leaves that field open.
            let opaque = Array::from_addressable_buffers(
                &session,
                output.r#type().into_owned().with_layout(None),
                mesh.clone(),
                None,
                vec![
                    // A single-device array has one addressable shard, whose buffer is local.
                    output
                        .addressable_shards()
                        .next()
                        .unwrap()
                        .buffer()
                        .unwrap()
                        .copy_to_device(client.addressable_devices()?.remove(0))?,
                ],
            )?;
            let doubled = consumer.executable().execute(&session, opaque)?;
            assert_eq!(read_first_shard::<f64>(client, &doubled), vec![2., 4., 6., 8., 10., 12.]);
            let doubled = consumer.executable().execute(&session, output)?;
            assert_eq!(read_first_shard::<f64>(client, &doubled), vec![2., 4., 6., 8., 10., 12.]);
        }

        // A tuple mixes an erased zero, a constrained output and an unconstrained output. The dynamic case also
        // appends hidden extent outputs. Check the actual buffers rather than trusting their reconstructed types.
        let extent = DimensionVariable::new("extent", DimensionBounds::new(0, Some(5))?);
        let zero_type = ArrayType::new_static(DataType::Zero, [2, 3]);
        let zero = Array::from_host_buffer(&session, zero_type.clone(), mesh.clone(), None, [])?;
        for source_type in [actual_type, ArrayType::new(DataType::F64, Shape::new(vec![extent.into(), 3.into()]))] {
            for constructor in [CastOperation::<Type>::checked, CastOperation::<Type>::unchecked] {
                let mut builder = ArrayIrProgramBuilder::<Constant, Operation>::new();
                let source = builder.add_input(source_type.clone().into());
                let zero_input = builder.add_input(zero_type.clone().into());
                let output = builder.add_instruction(
                    constructor(
                        input.r#type().into_owned().with_layout(layout.clone()).into(),
                        vec![source_type.clone().into()],
                    )?,
                    vec![],
                    vec![source],
                    None,
                )?[0];
                let program = builder.build::<Vec<Constant>, Vec<Constant>>(
                    vec![zero_input, output, source],
                    vec![Placeholder; 2],
                    vec![Placeholder; 3],
                )?;
                let lowered = session.lower_program(&program, 0, &Options::new(mesh.clone()))?;
                assert_eq!(lowered.invocation().boundary_mapping().input_mapping(), &[Some(0), None]);
                assert_eq!(lowered.invocation().boundary_mapping().output_mapping(), &[None, Some(0), Some(1)]);
                let compiled = session.compile_program(&lowered)?;
                let outputs = session.execute_program(&compiled, vec![input.clone(), zero.clone()])?;
                assert_eq!(outputs[1].shape().as_slice(), &[2, 3]);
                assert_eq!(outputs[1].layout(), Some(&layout));
                // A single-device array has one addressable shard, whose buffer is local.
                assert_eq!(
                    outputs[1].addressable_shards().next().unwrap().buffer().unwrap().layout(),
                    Ok(layout.to_pjrt()?),
                );
                assert_eq!(outputs[1].copy_to_host()?.elements::<f64>()?, values);
                assert_eq!(read_first_shard::<f64>(client, &outputs[2]), values);
                assert!(outputs[0].addressable_shards().all(|shard| shard.buffer().is_none()));
            }
        }
        Ok(())
    }

    #[test]
    #[allow(deprecated)] // Verify actual output storage alongside the hidden extent and effect-token ABI.
    fn test_cast_operation_lower_preserves_dynamic_row_major_layout_with_ordered_io() -> Result<(), Error> {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build()?.with_device_mesh(mesh.clone());
        let extent = DimensionVariable::new("extent", DimensionBounds::new(0, Some(5))?);
        let source_type = ArrayType::new(DataType::F64, Shape::new(vec![extent.into(), 3.into()]));
        let layout = Layout::Tiled(TiledLayout::new(vec![1, 0], vec![]));
        let mut builder = ArrayIrProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(source_type.clone().into());
        let output = builder.add_instruction(
            CastOperation::<Type>::checked(
                source_type.clone().with_layout(layout.clone()).into(),
                vec![source_type.into()],
            )?,
            vec![],
            vec![input],
            None,
        )?[0];
        let scalar = builder.add_input(ArrayType::scalar(DataType::F64).into());
        builder.add_instruction(PrintOperation::<ArrayType>::new("layout"), vec![], vec![scalar], None)?;
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder; 2], vec![Placeholder])?;
        let lowered = session.lower_program(&program, 0, &Options::new(mesh.clone()))?;
        assert_eq!(lowered.invocation().boundary_mapping().ordered_io_output_index(), Some(2));
        let compiled = session.compile_program(&lowered)?;
        for rows in [2, 0] {
            let values = (1..=rows * 3).map(|value| value as f64).collect::<Vec<_>>();
            let input = Array::from_host_buffer(
                &session,
                ArrayType::new_static(DataType::F64, [rows, 3]),
                mesh.clone(),
                None,
                values_to_bytes(&values),
            )?;
            let scalar = Array::from_host_buffer(
                &session,
                ArrayType::scalar(DataType::F64),
                mesh.clone(),
                None,
                values_to_bytes(&[1f64]),
            )?;
            let (outputs, prints) = with_captured_prints(|| session.execute_program(&compiled, vec![input, scalar]));
            let outputs = outputs?;
            assert_eq!(outputs[0].shape().as_slice(), &[rows, 3]);
            // A single-device array has one addressable shard, whose buffer is local.
            assert_eq!(
                outputs[0].addressable_shards().next().unwrap().buffer().unwrap().layout(),
                Ok(layout.to_pjrt()?),
            );
            assert_eq!(outputs[0].copy_to_host()?.elements::<f64>()?, values);
            assert_eq!(prints.len(), 1);
        }
        Ok(())
    }

    #[test]
    #[allow(deprecated)] // Inspect per-device storage in addition to the global type.
    fn test_cast_operation_lower_preserves_layouts_on_multiple_cpu_devices() -> Result<(), Error> {
        let client = cpu_client(2);
        // Types record placement over explicit mesh axes only, so the sharded cast type uses an explicit axis.
        let mesh = DeviceMesh::new(
            LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit)?])?,
            client.addressable_devices()?.into_iter().map(Device::from_pjrt).collect::<Result<Vec<_>, _>>()?,
        )?;
        let session = Session::builder().client(client).build()?.with_device_mesh(mesh.clone());
        let input_type = ArrayType::new_static(DataType::F64, [4, 3]).with_sharding(Sharding::new(
            mesh.logical_mesh().clone(),
            vec![ShardingDimension::sharded(["x"]), ShardingDimension::replicated()],
        )?)?;
        let values = (1..=12).map(|value| value as f64).collect::<Vec<_>>();
        let input =
            Array::from_host_buffer(&session, input_type.clone(), mesh.clone(), None, values_to_bytes(&values))?;
        let layout = Layout::Tiled(TiledLayout::new(vec![0, 1], vec![]));
        let target = input_type.with_layout(layout.clone());
        let output = input.cast(target, &[])?;
        for shard in output.addressable_shards() {
            assert_eq!(shard.shape().as_slice(), &[2, 3]);
            // Every shard of this array is addressable and local.
            assert_eq!(shard.buffer().unwrap().layout(), Ok(layout.to_pjrt()?));
        }
        assert_eq!(output.copy_to_host()?.elements::<f64>()?, values);
        Ok(())
    }

    #[test]
    fn test_cast_operation_lower_output_layout_unsupported() -> Result<(), Error> {
        let input_type = ArrayType::new_static(DataType::F64, [2]);
        for (layout, kind) in [
            (Layout::Strided(StridedLayout::new(vec![8])), "strided"),
            (Layout::Tiled(TiledLayout::new(vec![0], vec![Tile::new(vec![TileDimension::Sized(2)])])), "tiled"),
        ] {
            let output_type = input_type.clone().with_layout(layout.clone());
            let expected = format!("{kind} output layout `{layout}`");
            for constructor in [CastOperation::checked, CastOperation::unchecked] {
                let mut builder = ProgramBuilder::new();
                let input = builder.add_input(input_type.clone());
                let output = builder.add_instruction(
                    constructor(output_type.clone(), vec![input_type.clone()])?,
                    vec![],
                    vec![input],
                    None,
                )?[0];
                let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
                    vec![output],
                    vec![Placeholder],
                    vec![Placeholder],
                )?;
                let program = program.into_unprojected::<Constant, Operation>()?;
                assert!(matches!(
                    program.to_rendered_mlir("main", &ProgramLoweringOptions::new()),
                    Err(Error::Lowering(LoweringError::UnsupportedOperation { reason, .. })) if reason == expected,
                ));
            }
        }
        Ok(())
    }

    #[test]
    fn test_cast_operation_lower_checked_layout_and_sharding() -> Result<(), Error> {
        let plain = ArrayType::new_static(DataType::F32, [2]);
        let contiguous = plain.clone().with_layout(Layout::Strided(StridedLayout::new(vec![4])));
        let strided = plain.clone().with_layout(Layout::Strided(StridedLayout::new(vec![8])));
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit)?])?;
        let sharded =
            plain.clone().with_sharding(Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x"])])?)?;
        let replicated = plain.clone().with_sharding(Sharding::new(mesh, vec![ShardingDimension::replicated()])?)?;

        // Different specified representations are admitted before lowering materializes the requested output.
        for (input_type, output_type) in [(contiguous, strided), (sharded, replicated)] {
            let mut builder = ArrayIrProgramBuilder::<Constant, Operation>::new();
            let input = builder.add_input(input_type.clone().into());
            let output = builder.add_instruction(
                CastOperation::<Type>::checked(output_type.clone().into(), vec![input_type.into()])?,
                Vec::new(),
                vec![input],
                None,
            )?[0];
            assert_eq!(builder.atoms()[output.index()].r#type().as_ref(), &Type::from(output_type));
        }

        // Independent layout and sharding declarations can describe the same value, without a representation change.
        let plain = ArrayType::new_static(DataType::F64, [2]);
        let input_type = plain.clone().with_layout(Layout::Tiled(TiledLayout::new(vec![0], vec![])));
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 1, MeshAxisType::Explicit)?])?;
        let output_type = plain.clone().with_sharding(Sharding::new(mesh, vec![ShardingDimension::replicated()])?)?;
        let mut builder = ArrayIrProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(input_type.clone().into());
        let output = builder.add_instruction(
            CastOperation::<Type>::checked(output_type.into(), vec![input_type.into()])?,
            Vec::new(),
            vec![input],
            None,
        )?[0];
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])?;
        let client = execution_client();
        assert_eq!(
            execute_mixed_program(client, &program, &[MixedValue::Array(vec![1.0, 2.0], vec![2])], &[])?,
            vec![MixedValue::Array(vec![1.0, 2.0], vec![2])],
        );
        Ok(())
    }

    #[test]
    fn test_cast_operation_lower_output_placement() -> Result<(), Error> {
        let input_type = ArrayType::new_static(DataType::F64, [2, 3]);
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit)?])?;
        let output_type =
            input_type.clone().with_layout(Layout::Tiled(TiledLayout::new(vec![0, 1], vec![]))).with_sharding(
                Sharding::new(mesh, vec![ShardingDimension::sharded(["x"]), ShardingDimension::replicated()])?,
            )?;
        for constructor in [CastOperation::checked, CastOperation::unchecked] {
            let mut builder = ProgramBuilder::new();
            let input = builder.add_input(input_type.clone());
            let output = builder.add_instruction(
                constructor(output_type.clone(), vec![input_type.clone()])?,
                vec![],
                vec![input],
                None,
            )?[0];
            let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
                vec![output],
                vec![Placeholder],
                vec![Placeholder],
            )?;
            let program = program.into_unprojected::<Constant, Operation>()?;
            assert_eq!(
                program.to_rendered_mlir(
                    "main",
                    &ProgramLoweringOptions::new()
                        .with_input_types(&vec![input_type.clone()])
                        .with_output_types(&vec![output_type.clone()])
                        .without_boundary_shardings()
                )?,
                indoc! {"
                    module {
                      sdy.mesh @mesh = <[\"x\"=2]>
                      func.func @main(%arg0: tensor<2x3xf64>) \
                          -> (tensor<2x3xf64> {mhlo.layout_mode = \"{0,1}\"}) {
                        %0 = stablehlo.custom_call @LayoutConstraint(%arg0) {\
                            operand_layouts = [dense<[0, 1]> : tensor<2xindex>], \
                            result_layouts = [dense<[0, 1]> : tensor<2xindex>]} : (tensor<2x3xf64>) -> tensor<2x3xf64>
                        %1 = sdy.sharding_constraint %0 <@mesh, [{\"x\"}, {}]> : tensor<2x3xf64>
                        return %1 : tensor<2x3xf64>
                      }
                    }
                "},
            );
        }
        Ok(())
    }

    #[test]
    fn test_cast_operation_lower_preserved_placement() -> Result<(), Error> {
        // Carrying an existing sharding forward requests no redistribution. A cast that only changes the layout emits
        // no constraint, whereas a changed explicit placement emits the complete output sharding like `reshard`, with
        // its dimensions open over the auto axis `a`. Types record no placement over auto mesh axes, so neither type
        // places anything over `a`. A module declares its mesh only when something that lowering emits refers to it,
        // so the module of the cast that only changes the layout declares none.
        let mesh = LogicalMesh::new(vec![
            MeshAxis::new("x", 2, MeshAxisType::Explicit)?,
            MeshAxis::new("a", 2, MeshAxisType::Auto)?,
        ])?;
        // These shardings are valid by construction, and unwrapping keeps the many case constructors concise.
        let sharding = |dimensions: Vec<ShardingDimension>| Sharding::new(mesh.clone(), dimensions).unwrap();
        let placed = |dimensions: Vec<ShardingDimension>| {
            ArrayType::new_static(DataType::F64, [4, 4]).with_sharding(sharding(dimensions)).unwrap()
        };
        let input_type = placed(vec![ShardingDimension::replicated(), ShardingDimension::replicated()]);
        let cases = [
            (
                input_type.clone().with_layout(Layout::Tiled(TiledLayout::new(vec![0, 1], vec![]))),
                indoc! {"
                    module {
                      func.func @main(%arg0: tensor<4x4xf64>) -> (tensor<4x4xf64> {mhlo.layout_mode = \"{0,1}\"}) {
                        %0 = stablehlo.custom_call @LayoutConstraint(%arg0) {\
                            operand_layouts = [dense<[0, 1]> : tensor<2xindex>], \
                            result_layouts = [dense<[0, 1]> : tensor<2xindex>]} : (tensor<4x4xf64>) -> tensor<4x4xf64>
                        return %0 : tensor<4x4xf64>
                      }
                    }
                "},
            ),
            (
                placed(vec![ShardingDimension::sharded(["x"]), ShardingDimension::replicated()]),
                indoc! {"
                    module {
                      sdy.mesh @mesh = <[\"x\"=2, \"a\"=2]>
                      func.func @main(%arg0: tensor<4x4xf64>) -> tensor<4x4xf64> {
                        %0 = sdy.sharding_constraint %arg0 <@mesh, [{\"x\", ?}, {?}]> : tensor<4x4xf64>
                        return %0 : tensor<4x4xf64>
                      }
                    }
                "},
            ),
        ];
        assert!(!cast_changes_explicit_placement(&input_type, &input_type));
        for (output_type, expected) in cases {
            assert_eq!(
                cast_changes_explicit_placement(&input_type, &output_type),
                output_type.sharding() != input_type.sharding(),
            );
            for constructor in [CastOperation::checked, CastOperation::unchecked] {
                let mut builder = ProgramBuilder::new();
                let input = builder.add_input(input_type.clone());
                let output = builder.add_instruction(
                    constructor(output_type.clone(), vec![input_type.clone()])?,
                    vec![],
                    vec![input],
                    None,
                )?[0];
                let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
                    vec![output],
                    vec![Placeholder],
                    vec![Placeholder],
                )?;
                // The executable entry point declares meshes only for casts that emit a constraint, and the input's
                // own placement is declared through the executable signature instead.
                let program = program.into_unprojected::<Constant, Operation>()?;
                assert_eq!(
                    program.to_rendered_mlir(
                        "main",
                        &ProgramLoweringOptions::new()
                            .with_input_types(&vec![input_type.clone()])
                            .with_output_types(&vec![output_type.clone()])
                            .without_boundary_shardings()
                    )?,
                    expected,
                );
            }
        }

        // No cast type can place anything over `a`.
        assert!(matches!(
            ArrayType::new_static(DataType::F64, [4, 4])
                .with_sharding(sharding(vec![ShardingDimension::sharded(["x", "a"]), ShardingDimension::replicated()])),
            Err(ShardingError::AutoAxisInArrayType { .. }),
        ));
        Ok(())
    }

    #[test]
    fn test_cast_operation_lower_preserved_placement_executes() -> Result<(), Error> {
        // Carrying the auto and explicit placement forward emits no constraint, so every device keeps its own shard
        // and only the physical layout of the output changes. Types record no placement over the auto axis `a`, so the
        // placement over it is only an argument and result sharding of the lowered module.
        let mesh = LogicalMesh::new(vec![
            MeshAxis::new("x", 2, MeshAxisType::Explicit)?,
            MeshAxis::new("a", 2, MeshAxisType::Auto)?,
        ])?;
        let sharding = Sharding::new(mesh, vec![ShardingDimension::sharded(["a"]), ShardingDimension::replicated()])?;
        let input_type = ArrayType::new_static(DataType::F64, [4, 4]).with_sharding(sharding.without_auto_axes())?;
        let layout = Layout::Tiled(TiledLayout::new(vec![0, 1], vec![]));
        let output_type = input_type.clone().with_layout(layout.clone());
        let mut builder = ProgramBuilder::new();
        let input = builder.add_input(input_type.clone());
        let output = builder.add_instruction(
            CastOperation::checked(output_type.clone(), vec![input_type.clone()])?,
            Vec::new(),
            vec![input],
            None,
        )?[0];
        let program = builder
            .build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(vec![output], vec![Placeholder], vec![Placeholder])?
            .into_unprojected::<Constant, Operation>()?;
        let module = program.to_rendered_mlir(
            "main",
            &ProgramLoweringOptions::new()
                .without_pruning()
                .with_input_types(&[input_type])
                .with_output_types(&[output_type])
                .without_boundary_shardings()
                .with_exact_input_shardings(vec![Some(sharding.clone())])
                .with_exact_output_shardings(vec![Some(sharding.clone())]),
        )?;
        assert_eq!(
            module,
            indoc! {"
                module {
                  sdy.mesh @mesh = <[\"x\"=2, \"a\"=2]>
                  func.func @main(%arg0: tensor<4x4xf64> \
                      {sdy.sharding = #sdy.sharding<@mesh, [{\"a\"}, {}], replicated={\"x\"}>}) \
                      -> (tensor<4x4xf64> {mhlo.layout_mode = \"{0,1}\", \
                      sdy.sharding = #sdy.sharding<@mesh, [{\"a\"}, {}], replicated={\"x\"}>}) {
                    %0 = stablehlo.custom_call @LayoutConstraint(%arg0) {\
                        operand_layouts = [dense<[0, 1]> : tensor<2xindex>], \
                        result_layouts = [dense<[0, 1]> : tensor<2xindex>]} : (tensor<4x4xf64>) -> tensor<4x4xf64>
                    return %0 : tensor<4x4xf64>
                  }
                }
            "},
        );
        // Devices are ordered along the mesh axes, so the device at `(x, a)` holds rows `2a..2a + 2` whatever `x` is.
        let shards = [0, 1, 0, 1].map(|a| (8 * a + 1..=8 * a + 8).map(f64::from).collect::<Vec<_>>());
        let outputs = execute_sharded_module(&module, &shards, &[2, 4])?;
        let layout = layout.to_pjrt()?;
        let expected = shards.iter().map(|shard| (shard.clone(), layout.clone())).collect::<Vec<_>>();
        assert_eq!(outputs, expected);
        Ok(())
    }

    #[test]
    fn test_cast_operation_lower_explicit_sharding_multiple_devices() -> Result<(), Error> {
        // A cast whose output moves the placement over an explicit axis emits its complete output sharding as a
        // constraint, which the partitioner realizes by gathering the shards, so every device returns the whole array.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit)?])?;
        let sharded =
            Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x"]), ShardingDimension::replicated()])?;
        let replicated = Sharding::replicated(mesh, 2);
        let input_type = ArrayType::new_static(DataType::F64, [4, 2]).with_sharding(sharded.clone())?;
        let output_type = ArrayType::new_static(DataType::F64, [4, 2]).with_sharding(replicated.clone())?;
        let mut builder = ProgramBuilder::new();
        let input = builder.add_input(input_type.clone());
        let output = builder.add_instruction(
            CastOperation::unchecked(output_type.clone(), vec![input_type.clone()])?,
            Vec::new(),
            vec![input],
            None,
        )?[0];
        let program = builder
            .build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(vec![output], vec![Placeholder], vec![Placeholder])?
            .into_unprojected::<Constant, Operation>()?;
        let module = program.to_rendered_mlir(
            "main",
            &ProgramLoweringOptions::new()
                .without_pruning()
                .with_input_types(&[input_type])
                .with_output_types(&[output_type])
                .without_boundary_shardings()
                .with_exact_input_shardings(vec![Some(sharded.clone())])
                .with_exact_output_shardings(vec![Some(replicated.clone())]),
        )?;
        assert_eq!(
            module,
            indoc! {"
                module {
                  sdy.mesh @mesh = <[\"x\"=2]>
                  func.func @main(%arg0: tensor<4x2xf64> {sdy.sharding = #sdy.sharding<@mesh, [{\"x\"}, {}]>}) \
                      -> (tensor<4x2xf64> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}], replicated={\"x\"}>}) {
                    %0 = sdy.sharding_constraint %arg0 <@mesh, [{}, {}], replicated={\"x\"}> : tensor<4x2xf64>
                    return %0 : tensor<4x2xf64>
                  }
                }
            "},
        );
        let shards = [vec![1.0, 2.0, 3.0, 4.0], vec![5.0, 6.0, 7.0, 8.0]];
        let values = (1..=8).map(f64::from).collect::<Vec<_>>();
        let outputs = execute_sharded_module(&module, &shards, &[2, 2])?;
        assert_eq!(outputs.iter().map(|(values, _)| values.clone()).collect::<Vec<_>>(), vec![values.clone(), values]);

        // Inside a manual region, the constraint names only the axes that the region does not bind. The bound manual
        // axis `x` is projected out of the emitted constraint, which still refers to the module's full mesh symbol.
        // Replicating the body value over the explicit axis `z` gathers it on every device of the manual shard.
        let mesh = LogicalMesh::new(vec![
            MeshAxis::new("x", 2, MeshAxisType::Manual)?,
            MeshAxis::new("z", 2, MeshAxisType::Explicit)?,
        ])?;
        let in_sharding = Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x", "z"])])?;
        let out_sharding = Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x"])])?;
        let module = shard_map_module::<_, ArrayType, ArrayType>(
            |_, input| {
                let local_type = input.r#type().into_owned();
                // The input type of the body carries the local sharding of the mapped input.
                let sharding = local_type.sharding().unwrap();
                let replicated =
                    sharding.with_dimensions(vec![ShardingDimension::replicated()]).map_err(Error::from)?;
                input.cast(local_type.with_sharding(replicated).map_err(Error::from)?, &[])
            },
            ArrayType::new_static(DataType::F64, [8]),
            mesh,
            in_sharding,
            out_sharding,
            ShardMapOptions::new(),
        )?;
        assert_eq!(
            module,
            indoc! {"
                module {
                  sdy.mesh @mesh = <[\"x\"=2, \"z\"=2]>
                  func.func @main(%arg0: tensor<8xf64> {sdy.sharding = #sdy.sharding<@mesh, [{\"x\", \"z\"}]>}) \
                      -> (tensor<8xf64> {sdy.sharding = #sdy.sharding<@mesh, [{\"x\"}], replicated={\"z\"}>}) {
                    %0 = sdy.manual_computation(%arg0) in_shardings=[<@mesh, [{\"x\", \"z\", ?}]>] \
                        out_shardings=[<@mesh, [{\"x\", ?}], replicated={\"z\"}>] manual_axes={\"x\"} \
                        (%arg1: tensor<4xf64>) {
                      %1 = sdy.sharding_constraint %arg1 <@mesh, [{}], replicated={\"z\"}> : tensor<4xf64>
                      sdy.return %1 : tensor<4xf64>
                    } : (tensor<8xf64>) -> tensor<8xf64>
                    return %0 : tensor<8xf64>
                  }
                }
            "},
        );
        let shards =
            (0..4).map(|device| vec![f64::from(2 * device + 1), f64::from(2 * device + 2)]).collect::<Vec<_>>();
        let outputs = execute_sharded_module(&module, &shards, &[2])?;
        assert_eq!(
            outputs.iter().map(|(values, _)| values.clone()).collect::<Vec<_>>(),
            vec![
                vec![1.0, 2.0, 3.0, 4.0],
                vec![1.0, 2.0, 3.0, 4.0],
                vec![5.0, 6.0, 7.0, 8.0],
                vec![5.0, 6.0, 7.0, 8.0],
            ],
        );
        Ok(())
    }

    #[test]
    fn test_cast_operation_lower_dynamic_output_explicit_sharding() -> Result<(), Error> {
        let n = DimensionType::new("n", DimensionBounds::positive(Some(5))?);
        let symbolic = ArrayType::new(DataType::F64, Shape::new(vec![n.simplified_dimension()]));
        let program_and_types = |mesh: LogicalMesh| -> Result<_, Error> {
            let replicated = Sharding::replicated(mesh.clone(), 1);
            let sharded = Sharding::new(mesh, vec![ShardingDimension::sharded(["x"])])?;
            let input_type = symbolic.clone().with_sharding(replicated.clone())?;
            let output_type = symbolic.clone().with_sharding(sharded.clone())?;
            let mut builder = ArrayIrProgramBuilder::<Constant, Operation>::new();
            let input = builder.add_input(input_type.clone().into());
            let output = builder.add_instruction(
                CastOperation::<Type>::unchecked(output_type.clone().into(), vec![input_type.clone().into()])?,
                Vec::new(),
                vec![input],
                None,
            )?[0];
            let program =
                builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])?;
            Ok((program, input_type, output_type, replicated, sharded))
        };

        // The constraint lowers on the bounded dynamic tensor, because the executable boundary carries the physical
        // buffer and its runtime extent separately. However, Shardy propagation rejects the dynamic tensor that the
        // constraint places, so the module cannot be compiled for a mesh with multiple devices.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit)?])?;
        let (program, input_type, output_type, replicated, sharded) = program_and_types(mesh)?;
        let module = program.to_rendered_mlir(
            "main",
            &ProgramLoweringOptions::new()
                .without_pruning()
                .with_input_types(&[input_type])
                .with_output_types(&[output_type])
                .without_boundary_shardings()
                .with_exact_input_shardings(vec![Some(replicated.clone())])
                .with_exact_output_shardings(vec![Some(sharded.clone())]),
        )?;
        assert_eq!(
            module,
            indoc! {"
                module {
                  sdy.mesh @mesh = <[\"x\"=2]>
                  func.func @main(%arg0: tensor<4xf64> \
                      {sdy.sharding = #sdy.sharding<@mesh, [{}], replicated={\"x\"}>}, \
                      %arg1: tensor<i32> {sdy.sharding = #sdy.sharding<@mesh, [], replicated={\"x\"}>}) \
                      -> (tensor<?xf64, #stablehlo.bounds<4>> {sdy.sharding = #sdy.sharding<@mesh, [{\"x\"}]>}, \
                      tensor<i64> {sdy.sharding = #sdy.sharding<@mesh, [], replicated={\"x\"}>}) {
                    %0 = stablehlo.set_dimension_size %arg0, %arg1, dim = 0 : \
                        (tensor<4xf64>, tensor<i32>) -> tensor<?xf64, #stablehlo.bounds<4>>
                    %1 = sdy.sharding_constraint %0 <@mesh, [{\"x\"}]> : tensor<?xf64, #stablehlo.bounds<4>>
                    %2 = stablehlo.get_dimension_size %1, dim = 0 : (tensor<?xf64, #stablehlo.bounds<4>>) -> tensor<i32>
                    %3 = stablehlo.convert %2 : (tensor<i32>) -> tensor<i64>
                    return %1, %3 : tensor<?xf64, #stablehlo.bounds<4>>, tensor<i64>
                  }
                }
            "},
        );
        let client = cpu_client(2);
        let Err(error) = client
            .compile(&PjrtProgram::Mlir { bytecode: module.into_bytes() }, &test_compilation_options(client, Some(2)))
        else {
            panic!("bounded-dynamic sharded module unexpectedly compiled for two devices");
        };
        let error = error.to_string();
        assert!(error.contains("Shardy propagation only supports ranked tensors with a static shape"), "{error}");

        // A single-device explicit mesh needs no partitioning, so the constrained dynamic value executes.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 1, MeshAxisType::Explicit)?])?;
        let (program, _, _, _, _) = program_and_types(mesh)?;
        assert_eq!(
            execute_mixed_program(
                execution_client(),
                &program,
                &[MixedValue::Array(vec![1.0, 2.0, 0.0, 0.0], vec![4])],
                &[2],
            )?,
            vec![MixedValue::Array(vec![1.0, 2.0], vec![2]), MixedValue::Dimension(2)],
        );
        Ok(())
    }

    #[test]
    fn test_cast_operation_lower_rejects_bound_manual_output_placement() -> Result<(), Error> {
        // A body value that does not vary along the bound manual axis `x` preserves no definition of it, so a cast may
        // name a mesh that redefines `x` as explicit. Sharding a local dimension over `x` would request a placement
        // that only the region boundary owns, and lowering rejects it instead of stripping `x` from the constraint.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Manual)?])?;
        let explicit_mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit)?])?;
        let replicated = Sharding::replicated(mesh.clone(), 1);
        let module = shard_map_module::<_, ArrayType, ArrayType>(
            |_, input| {
                let local_type = input.r#type().into_owned();
                let explicit_type = local_type
                    .clone()
                    .with_sharding(
                        Sharding::new(explicit_mesh.clone(), vec![ShardingDimension::sharded(["x"])])
                            .map_err(Error::from)?,
                    )
                    .map_err(Error::from)?;
                input.cast(explicit_type, &[])?.cast(local_type, &[])
            },
            ArrayType::new_static(DataType::F64, [4]),
            mesh,
            replicated.clone(),
            replicated,
            ShardMapOptions::new(),
        );
        assert!(matches!(
            module,
            Err(Error::Core(core_error)) if matches!(
                core_error.as_ref(),
                CoreError::Program(ProgramError::UnsupportedOperation { message })
                    if *message == "`cast` cannot assign bound manual mesh axes to local output dimensions",
            ),
        ));
        Ok(())
    }

    #[test]
    fn test_cast_operation_lower_different_bounds() -> Result<(), Error> {
        let n = DimensionType::new("n", DimensionBounds::positive(Some(5))?);
        let m = DimensionType::new("m", DimensionBounds::positive(Some(8))?);
        let source = ArrayType::new(DataType::F64, Shape::new(vec![n.simplified_dimension()]));
        let target = ArrayType::new(DataType::F64, Shape::new(vec![m.simplified_dimension()]));
        let client = execution_client();
        for constructor in [CastOperation::<Type>::checked, CastOperation::<Type>::unchecked] {
            let mut builder = ArrayIrProgramBuilder::<Constant, Operation>::new();
            let input = builder.add_input(source.clone().into());
            let witness = builder.add_input(target.clone().into());
            let output = builder.add_instruction(
                constructor(target.clone().into(), vec![source.clone().into(), target.clone().into()])?,
                vec![],
                vec![input, witness],
                None,
            )?[0];
            let program =
                builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder; 2], vec![Placeholder])?;
            assert_eq!(
                execute_mixed_program(
                    client,
                    &program,
                    &[MixedValue::Array(vec![1.0, 2.0, 0.0, 0.0], vec![4]), MixedValue::Array(vec![0.0; 7], vec![7]),],
                    &[2, 2]
                )?,
                vec![MixedValue::Array(vec![1.0, 2.0], vec![2]), MixedValue::Dimension(2)],
            );
            if program.instructions()[0].operation().effects().classes().contains(EffectClass::OrderedAssertion) {
                let error = execute_mixed_program(
                    client,
                    &program,
                    &[MixedValue::Array(vec![1.0; 4], vec![4]), MixedValue::Array(vec![0.0; 7], vec![7])],
                    &[2, 3],
                )
                .unwrap_err()
                .to_string();
                assert_eq!(
                    error,
                    "assertion failed: input dimension `m` must have one extent in `cast`; expected=2, actual=3",
                );
            }
        }
        Ok(())
    }

    #[test]
    fn test_cast_operation_lower_different_bounds_narrowing_bound() -> Result<(), Error> {
        // Moving a dynamic axis to an identity with a smaller physical bound slices the physical buffer from the
        // source bound to the target bound and restores the runtime extent, which the witness shares. Only the checked
        // cast verifies that the extents agree.
        let n = DimensionType::new("n", DimensionBounds::positive(Some(8))?);
        let m = DimensionType::new("m", DimensionBounds::positive(Some(5))?);
        let source = ArrayType::new(DataType::F64, Shape::new(vec![n.simplified_dimension()]));
        let target = ArrayType::new(DataType::F64, Shape::new(vec![m.simplified_dimension()]));
        let client = execution_client();
        for constructor in [CastOperation::<Type>::checked, CastOperation::<Type>::unchecked] {
            let mut builder = ArrayIrProgramBuilder::<Constant, Operation>::new();
            let input = builder.add_input(source.clone().into());
            let witness = builder.add_input(target.clone().into());
            let output = builder.add_instruction(
                constructor(target.clone().into(), vec![source.clone().into(), target.clone().into()])?,
                vec![],
                vec![input, witness],
                None,
            )?[0];
            let program =
                builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder; 2], vec![Placeholder])?;
            let checked =
                program.instructions()[0].operation().effects().classes().contains(EffectClass::OrderedAssertion);
            if !checked {
                assert_eq!(
                    program.to_rendered_mlir("main", &ProgramLoweringOptions::new())?,
                    // The witness is a dependency of the unchecked cast, so both inputs pass through one barrier. The
                    // negative high padding slices the physical buffer from the source bound to the target bound.
                    indoc! {"
                        module {
                          func.func @main(%arg0: tensor<7xf64>, %arg1: tensor<4xf64>, %arg2: tensor<i32>, \
                              %arg3: tensor<i32>) -> (tensor<?xf64, #stablehlo.bounds<4>>, tensor<i64>) {
                            %0 = stablehlo.set_dimension_size %arg0, %arg2, dim = 0 : \
                                (tensor<7xf64>, tensor<i32>) -> tensor<?xf64, #stablehlo.bounds<7>>
                            %1 = stablehlo.set_dimension_size %arg1, %arg3, dim = 0 : \
                                (tensor<4xf64>, tensor<i32>) -> tensor<?xf64, #stablehlo.bounds<4>>
                            %2:2 = stablehlo.optimization_barrier %0, %1 : \
                                tensor<?xf64, #stablehlo.bounds<7>>, tensor<?xf64, #stablehlo.bounds<4>>
                            %3 = stablehlo.get_dimension_size %2#0, dim = 0 : \
                                (tensor<?xf64, #stablehlo.bounds<7>>) -> tensor<i32>
                            %c = stablehlo.constant dense<7> : tensor<i32>
                            %4 = stablehlo.set_dimension_size %2#0, %c, dim = 0 : \
                                (tensor<?xf64, #stablehlo.bounds<7>>, tensor<i32>) -> tensor<7xf64>
                            %cst = stablehlo.constant dense<0.000000e+00> : tensor<f64>
                            %5 = stablehlo.pad %4, %cst, low = [0], high = [-3], interior = [0] : \
                                (tensor<7xf64>, tensor<f64>) -> tensor<4xf64>
                            %6 = stablehlo.set_dimension_size %5, %3, dim = 0 : \
                                (tensor<4xf64>, tensor<i32>) -> tensor<?xf64, #stablehlo.bounds<4>>
                            %7 = stablehlo.get_dimension_size %6, dim = 0 : \
                                (tensor<?xf64, #stablehlo.bounds<4>>) -> tensor<i32>
                            %8 = stablehlo.convert %7 : (tensor<i32>) -> tensor<i64>
                            return %6, %8 : tensor<?xf64, #stablehlo.bounds<4>>, tensor<i64>
                          }
                        }
                    "},
                );
            }
            let inputs = [
                MixedValue::Array(vec![1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 0.0], vec![7]),
                MixedValue::Array(vec![0.0; 4], vec![4]),
            ];
            assert_eq!(
                execute_mixed_program(client, &program, &inputs, &[3, 3])?,
                vec![MixedValue::Array(vec![1.0, 2.0, 3.0], vec![3]), MixedValue::Dimension(3)],
            );
            let result = execute_mixed_program(client, &program, &inputs, &[3, 2]);
            if checked {
                let error = result.unwrap_err().to_string();
                assert_eq!(
                    error,
                    "assertion failed: input dimension `m` must have one extent in `cast`; expected=3, actual=2",
                );
            } else {
                assert_eq!(result?, vec![MixedValue::Array(vec![1.0, 2.0, 3.0], vec![3]), MixedValue::Dimension(3)]);
            }
        }
        Ok(())
    }

    #[test]
    fn test_cast_operation_lower_unbounded_shape() -> Result<(), Error> {
        // Converting any axis materializes the static physical buffer of the whole value, so it is rejected when the
        // converted axis or another axis that the conversion leaves unchanged has an unbounded dimension. A cast that
        // converts no axis returns its input unchanged, even when the input has unbounded dimensions.
        let n = DimensionType::new("n", DimensionBounds::positive(None)?);
        let m = DimensionType::new("m", DimensionBounds::positive(Some(5))?);
        let unbounded = ArrayType::new(DataType::F32, Shape::new(vec![n.simplified_dimension()]));
        let mixed = ArrayType::new(DataType::F32, Shape::new(vec![n.simplified_dimension(), m.simplified_dimension()]));
        let partially_exact =
            ArrayType::new(DataType::F32, Shape::new(vec![n.simplified_dimension(), Dimension::Static(2)]));
        let cases = [
            (
                unbounded.clone(),
                ArrayType::new_static(DataType::F32, [2]),
                Some(
                    "shape conversion along axis 0 requires a finite physical bound, but that axis has unbounded \
                      dimension `n`",
                ),
            ),
            (
                mixed.clone(),
                partially_exact,
                Some(
                    "shape conversion along axis 1 requires finite physical bounds for every axis, but axis 0 \
                      has unbounded dimension `n`",
                ),
            ),
            (mixed.clone(), mixed, None),
        ];
        for (input_type, output_type, expected) in cases {
            let context = MlirContext::new();
            let location = context.unknown_location();
            let block = context.block(&[(input_type.lower(&context, location)?, location)]);
            let source = block.argument(0)?.as_ref();
            let mut lowering_context: LoweringContext<'_, '_, '_, Operation> =
                LoweringContext::new(ProgramLoweringContext::new(), block.as_ref(), location.as_ref());
            let result = CastOperation::unchecked(output_type.clone(), vec![input_type.clone()])?.lower(
                &mut lowering_context,
                &[source],
                &[input_type],
                &[output_type],
            );
            match expected {
                Some(expected) => assert!(matches!(
                    result,
                    Err(Error::Lowering(LoweringError::UnsupportedOperation { reason, .. })) if reason == expected,
                )),
                None => assert_eq!(result?, vec![source]),
            }
        }
        Ok(())
    }

    #[test]
    fn test_type_lower_cast_shape() -> Result<(), Error> {
        // Widening a static axis to a bounded dynamic one pads the physical buffer to the bound and restores the
        // runtime extent, whereas narrowing that axis back slices the physical buffer to the static extent. The
        // operations are rendered outside any function, so their detached inputs print as unknown SSA values.
        let n = DimensionType::new("n", DimensionBounds::positive(Some(5))?);
        let exact = ArrayType::new_static(DataType::F32, [2]);
        let symbolic = ArrayType::new(DataType::F32, Shape::new(vec![n.simplified_dimension()]));
        let context = MlirContext::new();
        let location = context.unknown_location();
        let block = context.block(&[(exact.lower(&context, location)?, location)]);
        let input = block.argument(0)?.as_ref();
        let (exact, symbolic) = (Type::from(exact), Type::from(symbolic));
        let widened = exact.lower_cast_shape(input, &symbolic, &mut block.as_ref(), &context, location.as_ref())?;
        let narrowed = symbolic.lower_cast_shape(widened, &exact, &mut block.as_ref(), &context, location.as_ref())?;
        let operations = block.operations()?.collect::<Result<Vec<_>, _>>()?;
        assert_eq!(widened, operations[3].result(0)?.as_ref());
        assert_eq!(narrowed, operations[6].result(0)?.as_ref());
        assert_eq!(
            operations.iter().map(ToString::to_string).collect::<Vec<_>>(),
            vec![
                "%c = stablehlo.constant dense<2> : tensor<i32>",
                "%cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>",
                "%0 = stablehlo.pad <<UNKNOWN SSA VALUE>>, <<UNKNOWN SSA VALUE>>, low = [0], high = [2], \
                 interior = [0] : (tensor<2xf32>, tensor<f32>) -> tensor<4xf32>",
                "%0 = stablehlo.set_dimension_size <<UNKNOWN SSA VALUE>>, <<UNKNOWN SSA VALUE>>, dim = 0 : \
                 (tensor<4xf32>, tensor<i32>) -> tensor<?xf32, #stablehlo.bounds<4>>",
                "%c = stablehlo.constant dense<4> : tensor<i32>",
                "%0 = stablehlo.set_dimension_size <<UNKNOWN SSA VALUE>>, <<UNKNOWN SSA VALUE>>, dim = 0 : \
                 (tensor<?xf32, #stablehlo.bounds<4>>, tensor<i32>) -> tensor<4xf32>",
                "%0 = stablehlo.slice <<UNKNOWN SSA VALUE>> [0:2] : (tensor<4xf32>) -> tensor<2xf32>",
            ],
        );
        Ok(())
    }

    #[test]
    fn test_array_type_lower_layout_conversion() -> Result<(), Error> {
        // The layout constraint takes the static physical buffer, so the runtime extent of the bounded dynamic axis is
        // read from the input and restored on the constrained buffer. The operations are rendered outside any
        // function, so their detached inputs print as unknown SSA values.
        let input_type = ArrayType::new(DataType::F64, Shape::new(vec![dynamic_dimension("n", Some(5)), 3.into()]));
        let output_type = input_type.clone().with_layout(Layout::Tiled(TiledLayout::new(vec![0, 1], vec![])));
        let context = MlirContext::new();
        let location = context.unknown_location();
        let block = context.block(&[(input_type.lower(&context, location)?, location)]);
        let input = block.argument(0)?.as_ref();
        let mut lowering_context: LoweringContext<'_, '_, '_, Operation> =
            LoweringContext::new(ProgramLoweringContext::new(), block.as_ref(), location.as_ref());
        let output = output_type.lower_layout_conversion(&mut lowering_context, input)?;
        let operations = block.operations()?.collect::<Result<Vec<_>, _>>()?;
        // The conversion appends at least its layout constraint to the block.
        assert_eq!(output, operations.last().unwrap().result(0)?.as_ref());
        assert_eq!(
            operations.iter().map(ToString::to_string).collect::<Vec<_>>(),
            vec![
                "%c = stablehlo.constant dense<4> : tensor<i32>",
                "%0 = stablehlo.set_dimension_size <<UNKNOWN SSA VALUE>>, <<UNKNOWN SSA VALUE>>, dim = 0 : \
                 (tensor<?x3xf64, #stablehlo.bounds<4, ?>>, tensor<i32>) -> tensor<4x3xf64>",
                "%0 = stablehlo.custom_call @LayoutConstraint(<<UNKNOWN SSA VALUE>>) {operand_layouts = \
                 [dense<[0, 1]> : tensor<2xindex>], result_layouts = [dense<[0, 1]> : tensor<2xindex>]} : \
                 (tensor<4x3xf64>) -> tensor<4x3xf64>",
                "%0 = stablehlo.get_dimension_size <<UNKNOWN SSA VALUE>>, dim = 0 : \
                 (tensor<?x3xf64, #stablehlo.bounds<4, ?>>) -> tensor<i32>",
                "%0 = stablehlo.set_dimension_size <<UNKNOWN SSA VALUE>>, <<UNKNOWN SSA VALUE>>, dim = 0 : \
                 (tensor<4x3xf64>, tensor<i32>) -> tensor<?x3xf64, #stablehlo.bounds<4, ?>>",
            ],
        );
        Ok(())
    }

    #[test]
    fn test_cast_changes_explicit_placement() -> Result<(), Error> {
        let explicit_mesh = LogicalMesh::new(vec![
            MeshAxis::new("x", 2, MeshAxisType::Explicit)?,
            MeshAxis::new("y", 2, MeshAxisType::Explicit)?,
            MeshAxis::new("a", 2, MeshAxisType::Auto)?,
        ])?;
        let resized_mesh = LogicalMesh::new(vec![
            MeshAxis::new("x", 4, MeshAxisType::Explicit)?,
            MeshAxis::new("y", 2, MeshAxisType::Explicit)?,
            MeshAxis::new("a", 2, MeshAxisType::Auto)?,
        ])?;
        let auto_mesh = LogicalMesh::new(vec![MeshAxis::new("a", 2, MeshAxisType::Auto)?])?;
        let extended_auto_mesh = LogicalMesh::new(vec![
            MeshAxis::new("a", 2, MeshAxisType::Auto)?,
            MeshAxis::new("b", 2, MeshAxisType::Auto)?,
        ])?;
        let unsharded = ArrayType::new_static(DataType::F64, [4, 4]);
        // These shardings are valid by construction, and unwrapping keeps the many assertions concise.
        let placed = |mesh: &LogicalMesh, first: ShardingDimension| {
            unsharded
                .clone()
                .with_sharding(Sharding::new(mesh.clone(), vec![first, ShardingDimension::replicated()]).unwrap())
                .unwrap()
        };
        let sharded = |axes: &[&str]| ShardingDimension::sharded(axes.iter().copied());
        let replicated = ShardingDimension::replicated;

        // An output without a sharding stays untracked, whatever the input placement.
        assert!(!cast_changes_explicit_placement(&unsharded, &unsharded));
        assert!(!cast_changes_explicit_placement(&placed(&explicit_mesh, sharded(&["x"])), &unsharded));

        // An unsharded input acquires a tracked placement only when the output mesh has explicit axes. Types record no
        // placement over auto mesh axes, so the placements below are replicated over them.
        assert!(cast_changes_explicit_placement(&unsharded, &placed(&explicit_mesh, replicated())));
        assert!(!cast_changes_explicit_placement(&unsharded, &placed(&auto_mesh, replicated())));

        // Carrying a mesh forward requests a redistribution only when the placement over explicit axes conflicts.
        assert!(!cast_changes_explicit_placement(
            &placed(&explicit_mesh, sharded(&["x"])),
            &placed(&explicit_mesh, sharded(&["x"])),
        ));
        assert!(cast_changes_explicit_placement(
            &placed(&explicit_mesh, sharded(&["x"])),
            &placed(&explicit_mesh, sharded(&["y"])),
        ));
        assert!(cast_changes_explicit_placement(
            &placed(&explicit_mesh, replicated()),
            &placed(&explicit_mesh, sharded(&["x"])),
        ));

        // A mesh change requests one whenever either mesh has explicit axes, but never between auto-only meshes.
        assert!(cast_changes_explicit_placement(
            &placed(&explicit_mesh, replicated()),
            &placed(&resized_mesh, replicated()),
        ));
        assert!(cast_changes_explicit_placement(
            &placed(&explicit_mesh, replicated()),
            &placed(&auto_mesh, replicated()),
        ));
        assert!(!cast_changes_explicit_placement(
            &placed(&auto_mesh, replicated()),
            &placed(&extended_auto_mesh, replicated()),
        ));
        Ok(())
    }

    #[test]
    fn test_lower_bf16_to_f64() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let unit = 2f64.powi(-133);
        let inputs = [0u16, 0x0001, 0x007f, 0x0080, 0x8000, 0x8001, 0x807f, 0x8080, 0x7f80, 0xff80];
        let expected = [
            0.0,
            unit,
            127.0 * unit,
            128.0 * unit,
            -0.0,
            -unit,
            -127.0 * unit,
            -128.0 * unit,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ];
        let input = replicated_array(&session, &mesh, DataType::BF16, &[inputs.len()], &values_to_bytes(&inputs));
        assert_eq!(input.convert_element_type(DataType::F64)?.copy_to_host_bytes()?, values_to_bytes(&expected));
        assert_eq!(
            input.convert_element_type(DataType::C128)?.copy_to_host_bytes()?,
            values_to_bytes(&expected.map(|real| [real, 0.0])),
        );
        Ok(())
    }

    #[test]
    fn test_lower_conversion_round_to_odd() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        // Converting `f64` to a narrower float rounds once, so values just below, at, and just above a rounding
        // midpoint land on the correct neighbor for both signs, at normal and subnormal midpoints alike.
        for (data_type, midpoint, expected) in [
            (DataType::BF16, 1.00390625f64, [0x3f80u16, 0x3f80, 0x3f81]),
            (DataType::F16, 1.00048828125f64, [0x3c00u16, 0x3c00, 0x3c01]),
            (DataType::BF16, 2f64.powi(-134), [0, 0, 1]),
            (DataType::F16, 2f64.powi(-25), [0, 0, 1]),
        ] {
            let values = [
                midpoint.next_down(),
                midpoint,
                midpoint.next_up(),
                -midpoint.next_down(),
                -midpoint,
                -midpoint.next_up(),
                0.0,
                -0.0,
                f64::from_bits(1),
                -f64::from_bits(1),
            ];
            let expected = [
                expected[0],
                expected[1],
                expected[2],
                expected[0] | 0x8000,
                expected[1] | 0x8000,
                expected[2] | 0x8000,
                0,
                0x8000,
                0,
                0x8000,
            ];
            let input = replicated_array(&session, &mesh, DataType::F64, &[values.len()], &values_to_bytes(&values));
            let output = input.convert_element_type(data_type)?;
            assert_eq!(output.copy_to_host_bytes()?, values_to_bytes(&expected), "{data_type}");
        }
        Ok(())
    }

    #[test]
    fn test_lower_conversion_round_to_odd_integers() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);

        // Integer precision above a BF16 rounding midpoint must survive the conversion.
        let midpoint = (1u64 << 60) + (1u64 << 52);
        let values = [midpoint - 1, midpoint, midpoint + 1, u64::MAX];
        let input = replicated_array(&session, &mesh, DataType::U64, &[values.len()], &values_to_bytes(&values));
        let output = input.convert_element_type(DataType::BF16)?;
        assert_eq!(output.copy_to_host_bytes()?, values_to_bytes(&[0x5d80u16, 0x5d80, 0x5d81, 0x5f80]));

        // Rounding direction is measured by magnitude for negative integers, including the signed extrema.
        let midpoint = midpoint as i64;
        let values = [-midpoint - 1, -midpoint, -midpoint + 1, i64::MIN, i64::MAX];
        let input = replicated_array(&session, &mesh, DataType::I64, &[values.len()], &values_to_bytes(&values));
        let output = input.convert_element_type(DataType::BF16)?;
        assert_eq!(output.copy_to_host_bytes()?, values_to_bytes(&[0xdd81u16, 0xdd80, 0xdd80, 0xdf00, 0x5f00]));

        // Exponent-only targets round wide integers once as well.
        let midpoint = 3u64 << 60;
        let values = [midpoint - 1, midpoint, midpoint + 1];
        let input = replicated_array(&session, &mesh, DataType::U64, &[values.len()], &values_to_bytes(&values));
        let output = input.convert_element_type(DataType::F8E8M0FNU)?;
        assert_eq!(output.copy_to_host_bytes()?, vec![0xbc, 0xbd, 0xbd]);
        Ok(())
    }
}
