use ryft_core::{
    ArrayType, CeilOperation, ComparisonDirection, DataType, FloorOperation, RoundOperation, RoundingMethod,
};
use ryft_mlir::dialects::stable_hlo;
use ryft_mlir::{
    Block, DetachedOp, Error as MlirError, LocationRef, Operation as MlirOperation, Value as MlirValue, ValueRef,
};

use crate::operations::arithmetic::{
    arithmetic_carrier_data_type, lower_integer_splat_like, lower_unary_arithmetic, validate_unary_arithmetic_input,
};
use crate::operations::comparisons::ComparisonDirectionLoweringExtension;
use crate::{ArrayTypeLoweringExtension, Error, LowerableOperation, LoweringContext, ProgramLoweringOperation};

impl LowerableOperation for CeilOperation<ArrayType> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let input = validate_unary_arithmetic_input(input_values, input_types, output_types)?;
        lower_directed_rounding(context, input, &output_types[0], 1, stable_hlo::ceil)
    }
}

impl LowerableOperation for FloorOperation<ArrayType> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let input = validate_unary_arithmetic_input(input_values, input_types, output_types)?;
        lower_directed_rounding(context, input, &output_types[0], -1, stable_hlo::floor)
    }
}

impl LowerableOperation for RoundOperation<ArrayType> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let input = validate_unary_arithmetic_input(input_values, input_types, output_types)?;
        let output_type = &output_types[0];
        match self.rounding_method() {
            RoundingMethod::ToNearestEven => lower_unary_arithmetic(
                context,
                input,
                output_type,
                arithmetic_carrier_data_type,
                stable_hlo::round_with_nearest_even_tie_break,
            ),
            RoundingMethod::AwayFromZero => lower_unary_arithmetic(
                context,
                input,
                output_type,
                arithmetic_carrier_data_type,
                stable_hlo::round_with_away_from_zero_tie_break,
            ),
        }
    }
}

/// Lowers floor or ceil and restores outward rounding of subnormal inputs on backends that flush them to signed zero.
///
/// # Parameters
///
///   - `subnormal_result`: Result for the subnormal inputs that round away from zero, which is `1` for ceil and `-1`
///     for floor. Its sign also selects the interval of subnormal encodings that the correction applies to.
///   - `operation`: Constructor of the StableHLO rounding operation for all other inputs.
fn lower_directed_rounding<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation, M: DetachedOp<'b, 'c, 't>>(
    context: &mut LoweringContext<'b, 'c, 't, O>,
    input: ValueRef<'b, 'c, 't>,
    output_type: &ArrayType,
    subnormal_result: i64,
    operation: impl FnOnce(ValueRef<'b, 'c, 't>, LocationRef<'c, 't>) -> Result<M, MlirError>,
) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
    let ordinary = lower_unary_arithmetic(context, input, output_type, arithmetic_carrier_data_type, operation)?;
    let (bits_data_type, sign_mask, fraction_bits) = match output_type.data_type() {
        DataType::BF16 => (DataType::U16, 1i64 << 15, 7),
        DataType::F32 => (DataType::U32, 1i64 << 31, 23),
        DataType::F64 => (DataType::U64, i64::MIN, 52),
        _ => return Ok(ordinary),
    };

    let bits_type = output_type.clone().with_data_type(bits_data_type);
    let location = context.location();
    let bits_tensor = bits_type.lower(context.mlir_context(), location)?;
    let block = &mut context.block();
    let bits = block
        .append_operation(stable_hlo::bitcast_convert(input, bits_tensor, location)?)?
        .result(0)?
        .as_ref();

    // Ceil corrects the interval of positive subnormal encodings and floor corrects the negative interval.
    // Subtracting its first encoding wraps all preceding encodings past the interval, including signed zero.
    let first = if subnormal_result > 0 { 1 } else { sign_mask + 1 };
    let first = lower_integer_splat_like(first, bits, &bits_type, block, location)?;
    let count = lower_integer_splat_like((1 << fraction_bits) - 1, bits, &bits_type, block, location)?;
    let offset = block.append_operation(stable_hlo::subtract(bits, first, location)?)?.result(0)?.as_ref();
    let outward = ComparisonDirection::LessThan.lower_comparison(offset, count, block, location)?;
    let corrected = lower_integer_splat_like(subnormal_result, input, output_type, block, location)?;
    let result = block.append_operation(stable_hlo::select(outward, corrected, ordinary[0], location)?)?;
    Ok(vec![result.result(0)?.as_ref()])
}

#[cfg(test)]
mod tests {
    use half::bf16;
    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use ryft_core::{
        Array as CoreArray, ArrayOperation, Ceil, ConvertElementType, Floor, Placeholder, Round, Shape, Typed,
    };

    use crate::lowering::tests::{
        MixedValue, PlainProgram, ProgramBuilder, dynamic_dimension, execute_mixed_program, lowered_unary_module,
        unproject_plain_program,
    };
    use crate::sessions::tests::domain_mesh;
    use crate::tests::{execution_client, replicated_array, values_to_bytes};
    use crate::{CompilationOptions, CompiledFunction, Session};

    use super::*;

    #[test]
    fn test_ceil_operation_lower() -> Result<(), Error> {
        assert_eq!(
            lowered_unary_module(ArrayOperation::Ceil(CeilOperation::new()), DataType::F16, vec![4])?,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<4xf16>) -> tensor<4xf16> {
                    %0 = stablehlo.ceil %arg0 : tensor<4xf16>
                    return %0 : tensor<4xf16>
                  }
                }
            "},
        );
        Ok(())
    }

    #[test]
    fn test_floor_operation_lower() -> Result<(), Error> {
        assert_eq!(
            lowered_unary_module(ArrayOperation::Floor(FloorOperation::new()), DataType::F16, vec![4])?,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<4xf16>) -> tensor<4xf16> {
                    %0 = stablehlo.floor %arg0 : tensor<4xf16>
                    return %0 : tensor<4xf16>
                  }
                }
            "},
        );
        Ok(())
    }

    #[test]
    fn test_round_operation_lower() -> Result<(), Error> {
        assert_eq!(
            lowered_unary_module(ArrayOperation::Round(RoundOperation::new()), DataType::F32, vec![4])?,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
                    %0 = stablehlo.round_nearest_even %arg0 : tensor<4xf32>
                    return %0 : tensor<4xf32>
                  }
                }
            "},
        );
        let away = RoundOperation::new().with_rounding_method(RoundingMethod::AwayFromZero);
        assert_eq!(
            lowered_unary_module(ArrayOperation::Round(away), DataType::F32, vec![4])?,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
                    %0 = stablehlo.round_nearest_afz %arg0 : tensor<4xf32>
                    return %0 : tensor<4xf32>
                  }
                }
            "},
        );
        Ok(())
    }

    #[test]
    fn test_round_operation_lower_ties() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);

        // Compare bytes so that the half-integers and their neighbors also pin the sign of a zero result.
        let below = 0.5f32.next_down();
        let above = 0.5f32.next_up();
        let values = [-2.5f32, -1.5, -above, -0.5, -below, -0.0, 0.0, below, 0.5, above, 1.5, 2.5];
        let input = replicated_array(&session, &mesh, DataType::F32, &[values.len()], &values_to_bytes(&values));
        assert_eq!(
            input.round()?.copy_to_host_bytes()?,
            values_to_bytes(&[-2.0f32, -2.0, -1.0, -0.0, -0.0, -0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 2.0]),
        );
        assert_eq!(
            input.round_with_method(RoundingMethod::AwayFromZero)?.copy_to_host_bytes()?,
            values_to_bytes(&[-3.0f32, -2.0, -1.0, -1.0, -0.0, -0.0, 0.0, 0.0, 1.0, 1.0, 2.0, 3.0]),
        );
        Ok(())
    }

    #[test]
    fn test_round_operation_lower_fp6() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        for data_type in [DataType::F6E2M3FN, DataType::F6E3M2FN] {
            // Include every encoding. Rounding ±7.5 away from zero in `E2M3` must saturate on conversion back to `FP6`.
            let bytes = (0u8..64).collect::<Vec<_>>();
            let input = replicated_array(&session, &mesh, data_type, &[64], &bytes);
            let reference = CoreArray::new(ArrayType::new_static(data_type, [64]), bytes)?;
            assert_eq!(input.round()?.copy_to_host_bytes()?, reference.round()?.logical_bytes(), "{data_type}");
            let away = RoundingMethod::AwayFromZero;
            assert_eq!(
                input.round_with_method(away)?.copy_to_host_bytes()?,
                reference.round_with_method(away)?.logical_bytes(),
                "{data_type}",
            );
        }
        Ok(())
    }

    #[test]
    fn test_round_operation_lower_exponent_only_fused_conversion() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);

        // Minimum, 0.25, 0.5, 1, 2 and NaN. A result of zero has to become `E8M0` NaN before widening to `F32`.
        let input = replicated_array(&session, &mesh, DataType::F8E8M0FNU, &[6], &[0, 125, 126, 127, 128, 255]);
        let compiled = CompiledFunction::<ArrayType, Vec<ArrayType>>::compile(
            |_, _, input| {
                Ok(vec![
                    input.round()?.convert_element_type(DataType::F32)?,
                    input.round_with_method(RoundingMethod::AwayFromZero)?.convert_element_type(DataType::F32)?,
                ])
            },
            Vec::new(),
            input.r#type().into_owned(),
            &session,
            CompilationOptions::new(mesh),
        )?;
        let outputs = compiled.executable().execute(&session, input)?;
        let expected =
            [[None, None, None, Some(1.0), Some(2.0), None], [None, None, Some(1.0), Some(1.0), Some(2.0), None]];
        assert_eq!(outputs.len(), expected.len());

        for (output, expected) in outputs.into_iter().zip(expected) {
            let values = output.copy_to_host()?.elements::<f32>()?;
            assert_eq!(values.into_iter().map(|x| (!x.is_nan()).then_some(x)).collect::<Vec<_>>(), expected);
        }

        Ok(())
    }

    #[test]
    fn test_lower_directed_rounding() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);

        // The smallest and largest subnormals of either sign have the same floor and ceiling as ±0.25.
        // Signed zeros, the first normal values and infinities also exercise the boundaries of the correction.
        let tiny = f32::from_bits(1);
        let normal = f32::MIN_POSITIVE;
        let values = [
            -0.0,
            0.0,
            -tiny,
            tiny,
            -normal.next_down(),
            normal.next_down(),
            -normal,
            normal,
            -0.25,
            0.25,
            f32::NEG_INFINITY,
            f32::INFINITY,
            f32::NAN,
        ];
        let input = replicated_array(&session, &mesh, DataType::F32, &[values.len()], &values_to_bytes(&values));
        let ceil = input.ceil()?.copy_to_host()?.elements::<f32>()?;
        let floor = input.floor()?.copy_to_host()?.elements::<f32>()?;
        assert_eq!(ceil.len(), values.len());
        assert_eq!(floor.len(), values.len());
        for ((ceil, floor), x) in ceil.into_iter().zip(floor).zip(values) {
            if x.is_nan() {
                assert!(ceil.is_nan() && floor.is_nan());
            } else {
                assert_eq!((ceil.to_bits(), floor.to_bits()), (x.ceil().to_bits(), x.floor().to_bits()), "{x:e}");
            }
        }

        // The `F64` intervals end at the largest subnormal of either sign and exclude the first normal values.
        let encodings = [
            0x8000_0000_0000_0000u64,
            0,
            0x8000_0000_0000_0001,
            1,
            0x800f_ffff_ffff_ffff,
            0x000f_ffff_ffff_ffff,
            0x8010_0000_0000_0000,
            0x0010_0000_0000_0000,
        ];
        let input = replicated_array(&session, &mesh, DataType::F64, &[encodings.len()], &values_to_bytes(&encodings));
        let ceil = [-0.0f64, 0.0, -0.0, 1.0, -0.0, 1.0, -0.0, 1.0];
        let floor = [-0.0f64, 0.0, -1.0, 0.0, -1.0, 0.0, -1.0, 0.0];
        assert_eq!(input.ceil()?.copy_to_host_bytes()?, values_to_bytes(&ceil));
        assert_eq!(input.floor()?.copy_to_host_bytes()?, values_to_bytes(&floor));

        let encodings = [0x8000u16, 0x0000, 0x8001, 0x0001, 0x807f, 0x007f, 0x8080, 0x0080];
        let input = replicated_array(&session, &mesh, DataType::BF16, &[encodings.len()], &values_to_bytes(&encodings));
        let ceil = [-0.0f32, 0.0, -0.0, 1.0, -0.0, 1.0, -0.0, 1.0].map(bf16::from_f32);
        let floor = [-0.0f32, 0.0, -1.0, 0.0, -1.0, 0.0, -1.0, 0.0].map(bf16::from_f32);
        assert_eq!(input.ceil()?.copy_to_host_bytes()?, values_to_bytes(&ceil));
        assert_eq!(input.floor()?.copy_to_host_bytes()?, values_to_bytes(&floor));
        Ok(())
    }

    #[test]
    fn test_lower_directed_rounding_dynamic_derivative() -> Result<(), Error> {
        let mut builder = ProgramBuilder::new();
        let input = builder.add_input(ArrayType::new(DataType::F64, Shape::new(vec![dynamic_dimension("n", Some(5))])));
        let ceil = builder.add_instruction(CeilOperation::new(), Vec::new(), vec![input], None)?[0];
        let floor = builder.add_instruction(FloorOperation::new(), Vec::new(), vec![input], None)?[0];
        let program: PlainProgram = builder.build(vec![ceil, floor], vec![Placeholder], vec![Placeholder; 2])?;
        let derivative = unproject_plain_program(program.jvp()?);

        // The subnormal masks and zero tangents must use the three live elements of the four-element allocation.
        let tiny = f64::from_bits(1);
        let inputs = [
            MixedValue::Array(vec![tiny, -tiny, 2.5, 42.0], vec![4]),
            MixedValue::Array(vec![f64::NAN, f64::INFINITY, 1.0, 42.0], vec![4]),
        ];
        assert_eq!(
            execute_mixed_program(execution_client(), &derivative, &inputs, &[3, 3], None)?,
            [
                MixedValue::Array(vec![1.0, -0.0, 3.0], vec![3]),
                MixedValue::Array(vec![0.0, -1.0, 2.0], vec![3]),
                MixedValue::Array(vec![0.0; 3], vec![3]),
                MixedValue::Array(vec![0.0; 3], vec![3]),
                MixedValue::Dimension(3),
                MixedValue::Dimension(3),
                MixedValue::Dimension(3),
                MixedValue::Dimension(3),
            ],
        );
        Ok(())
    }

    #[test]
    fn test_lower_directed_rounding_fp6() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        for data_type in [DataType::F6E2M3FN, DataType::F6E3M2FN] {
            // Include every encoding. Each rounds in `F32` and converts back to its `FP6` format.
            let bytes = (0u8..64).collect::<Vec<_>>();
            let input = replicated_array(&session, &mesh, data_type, &[64], &bytes);
            let reference = CoreArray::new(ArrayType::new_static(data_type, [64]), bytes)?;
            assert_eq!(input.ceil()?.copy_to_host_bytes()?, reference.ceil()?.logical_bytes(), "{data_type}");
            assert_eq!(input.floor()?.copy_to_host_bytes()?, reference.floor()?.logical_bytes(), "{data_type}");
        }
        Ok(())
    }

    #[test]
    fn test_lower_directed_rounding_exponent_only_fused_conversion() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);

        // Minimum, 0.25, 0.5, 1, 2 and NaN. A floor of zero has to become `E8M0` NaN before widening to `F32`.
        let input = replicated_array(&session, &mesh, DataType::F8E8M0FNU, &[6], &[0, 125, 126, 127, 128, 255]);
        let compiled = CompiledFunction::<ArrayType, Vec<ArrayType>>::compile(
            |_, _, input| {
                Ok(vec![
                    input.ceil()?.convert_element_type(DataType::F32)?,
                    input.floor()?.convert_element_type(DataType::F32)?,
                ])
            },
            Vec::new(),
            input.r#type().into_owned(),
            &session,
            CompilationOptions::new(mesh),
        )?;
        let outputs = compiled.executable().execute(&session, input)?;
        let expected = [
            [Some(1.0), Some(1.0), Some(1.0), Some(1.0), Some(2.0), None],
            [None, None, None, Some(1.0), Some(2.0), None],
        ];
        assert_eq!(outputs.len(), expected.len());

        for (output, expected) in outputs.into_iter().zip(expected) {
            let values = output.copy_to_host()?.elements::<f32>()?;
            assert_eq!(values.into_iter().map(|x| (!x.is_nan()).then_some(x)).collect::<Vec<_>>(), expected);
        }

        Ok(())
    }
}
