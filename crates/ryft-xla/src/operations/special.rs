use ryft_core::{ArrayType, ComparisonDirection, DataType, ErfOperation};
use ryft_mlir::dialects::{chlo, stable_hlo};
use ryft_mlir::{Block, Operation as MlirOperation, Value as MlirValue, ValueRef};

use crate::lowering::types::ArrayTypeLoweringExtension;
use crate::operations::arithmetic::{
    arithmetic_carrier_data_type, lower_integer_splat_like, lower_unary_arithmetic, validate_unary_arithmetic_input,
};
use crate::operations::comparisons::ComparisonDirectionLoweringExtension;
use crate::{Error, LowerableOperation, LoweringContext, ProgramLoweringOperation};

impl LowerableOperation for ErfOperation<ArrayType> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let input = validate_unary_arithmetic_input(input_values, input_types, output_types)?;
        let output_type = &output_types[0];

        // Native `F32` `erf` can decrease or exceed one in the positive tail. `F64` evaluation also avoids `F16`
        // rounding errors and preserves `BF16` subnormal inputs through the canonical conversions.
        let result = lower_unary_arithmetic(
            context,
            input,
            output_type,
            |data_type| match data_type {
                DataType::F16 | DataType::BF16 | DataType::F32 => DataType::F64,
                _ => arithmetic_carrier_data_type(data_type),
            },
            chlo::erf,
        )?;

        if matches!(output_type.data_type(), DataType::F32 | DataType::F64) {
            Ok(vec![lower_erf_subnormal_result(context, input, result[0], output_type)?])
        } else {
            Ok(result)
        }
    }
}

/// Restores the linear term of `erf` for `binary32` and `binary64` inputs that the backend can flush to zero.
fn lower_erf_subnormal_result<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
    context: &mut LoweringContext<'b, 'c, 't, O>,
    input: ValueRef<'b, 'c, 't>,
    ordinary: ValueRef<'b, 'c, 't>,
    output_type: &ArrayType,
) -> Result<ValueRef<'b, 'c, 't>, Error> {
    // The two coefficient words encode the fractional binary digits of `2/√π - 1`. For a subnormal with magnitude bits
    // `k`, the result encoding is `k + round(k · (2/√π - 1))`. Even at the largest subnormal, the cubic term is smaller
    // than 2⁻²²⁹ ULP in `F32` and 2⁻¹⁹⁹² ULP in `F64`. The spacing stays constant through the first normal exponent,
    // so the same formula covers a result that rounds into that range.
    let (bits_data_type, fraction_bits, sign_mask, coefficient_high, coefficient_low) =
        if output_type.data_type() == DataType::F32 {
            (DataType::U32, 23, 1u64 << 31, 0x20dd_7504u64, 0x29b6_d11au64)
        } else {
            (DataType::U64, 52, 1u64 << 63, 0x20dd_7504_29b6_d11a, 0xe3a9_14fe_d7fd_8688)
        };

    let location = context.location();
    let bits_type = output_type.clone().with_data_type(bits_data_type);
    let bits_tensor = bits_type.lower(context.mlir_context(), location)?;
    let output_tensor = output_type.lower(context.mlir_context(), location)?;
    let block = &mut context.block();
    let input_bits = block
        .append_operation(stable_hlo::bitcast_convert(input, bits_tensor, location)?)?
        .result(0)?
        .as_ref();
    let half = lower_integer_splat_like(sign_mask as i64, input_bits, &bits_type, block, location)?;
    let minimum_normal = lower_integer_splat_like(1 << fraction_bits, input_bits, &bits_type, block, location)?;
    let high = lower_integer_splat_like(coefficient_high as i64, input_bits, &bits_type, block, location)?;
    let low = lower_integer_splat_like(coefficient_low as i64, input_bits, &bits_type, block, location)?;
    let mask = block.append_operation(stable_hlo::not(half, location)?)?.result(0)?.as_ref();
    let magnitude = block.append_operation(stable_hlo::and(input_bits, mask, location)?)?.result(0)?.as_ref();
    let sign = block.append_operation(stable_hlo::and(input_bits, half, location)?)?.result(0)?.as_ref();

    // The high word's product supplies the integer increment and its remainder. The low word moves the rounding
    // midpoint by at most k units of the remainder, accounting for inputs close to a half-integer.
    let increment = block.append_operation(chlo::mulhi(magnitude, high, location)?)?.result(0)?.as_ref();
    let remainder = block.append_operation(stable_hlo::multiply(magnitude, high, location)?)?.result(0)?.as_ref();
    let tail = block.append_operation(chlo::mulhi(magnitude, low, location)?)?.result(0)?.as_ref();
    let midpoint = block.append_operation(stable_hlo::subtract(half, tail, location)?)?.result(0)?.as_ref();
    let round_up = ComparisonDirection::GreaterThanOrEqual.lower_comparison(remainder, midpoint, block, location)?;
    let round_up = block.append_operation(stable_hlo::convert(round_up, bits_tensor, location)?)?.result(0)?.as_ref();
    let rounded = block.append_operation(stable_hlo::add(increment, round_up, location)?)?.result(0)?.as_ref();
    let encoded = block.append_operation(stable_hlo::add(magnitude, rounded, location)?)?.result(0)?.as_ref();
    let encoded = block.append_operation(stable_hlo::or(sign, encoded, location)?)?.result(0)?.as_ref();
    let small = block
        .append_operation(stable_hlo::bitcast_convert(encoded, output_tensor, location)?)?
        .result(0)?
        .as_ref();
    let subnormal = ComparisonDirection::LessThan.lower_comparison(magnitude, minimum_normal, block, location)?;
    Ok(block
        .append_operation(stable_hlo::select(subnormal, small, ordinary, location)?)?
        .result(0)?
        .as_ref())
}

#[cfg(test)]
mod tests {
    use std::f64::consts::FRAC_2_SQRT_PI;

    use half::f16;
    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use ryft_core::{Array, ArrayOperation, ConvertElementType, Erf, Placeholder, Shape, Typed};

    use crate::lowering::tests::{
        MixedValue, PlainProgram, ProgramBuilder, dynamic_dimension, execute_mixed_program, lowered_unary_module,
        unproject_plain_program,
    };
    use crate::sessions::tests::domain_mesh;
    use crate::tests::{execution_client, replicated_array, values_to_bytes};
    use crate::{CompiledFunction, Options, Session};

    use super::*;

    #[test]
    fn test_erf_operation_lower() -> Result<(), Error> {
        assert_eq!(
            lowered_unary_module(ArrayOperation::Erf(ErfOperation::new()), DataType::F8E5M2, vec![4])?,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<4xf8E5M2>) -> tensor<4xf8E5M2> {
                    %0 = chlo.erf %arg0 : tensor<4xf8E5M2> -> tensor<4xf8E5M2>
                    return %0 : tensor<4xf8E5M2>
                  }
                }
            "},
        );
        Ok(())
    }

    #[test]
    fn test_erf_operation_lower_matches_reference_backend() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);

        // Compare the native approximation with the eager implementation across its central and tail intervals.
        let inputs = [-6.5f64, -2.9, -2.0, -1.25, -0.84375, -0.5, -1e-10, 1e-10, 0.1, 0.9, 1.0, 1.5, 3.0, 6.5];
        let input = replicated_array(&session, &mesh, DataType::F64, &[inputs.len()], &values_to_bytes(&inputs));
        let actual = input.erf()?.copy_to_host()?.elements::<f64>()?;
        let expected = Array::vector(inputs.to_vec())?.erf()?.elements::<f64>()?;
        assert_eq!(actual.len(), inputs.len());
        for ((actual, expected), x) in actual.iter().zip(expected).zip(inputs) {
            assert!(actual.to_bits().abs_diff(expected.to_bits()) <= 3, "erf({x}) = {actual}, expected {expected}");
        }

        let inputs = inputs.map(|x| x as f32);
        let input = replicated_array(&session, &mesh, DataType::F32, &[inputs.len()], &values_to_bytes(&inputs));
        let actual = input.erf()?.copy_to_host()?.elements::<f32>()?;
        let expected = Array::vector(inputs.to_vec())?.erf()?.elements::<f32>()?;
        assert_eq!(actual, expected);

        // The native F32 approximation decreases between the first two inputs and exceeds one at the third.
        let inputs = [2.982421875f32, 2.9833984375, 3.828125];
        let input = replicated_array(&session, &mesh, DataType::F32, &[3], &values_to_bytes(&inputs));
        let actual = input.erf()?.copy_to_host()?.elements::<f32>()?;
        assert_eq!(actual.into_iter().map(f32::to_bits).collect::<Vec<_>>(), [0x3f7f_fe62, 0x3f7f_fe65, 0x3f7f_ffff]);
        Ok(())
    }

    #[test]
    fn test_erf_operation_lower_subnormal_and_special_values() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);

        // At subnormal inputs the correctly rounded magnitude is the input encoding scaled by 2/√π.
        // Both largest subnormals give normal outputs. Signed zeros and the values at infinity are exact.
        let inputs = [
            -0.0f32,
            0.0,
            f32::from_bits(0x0004_d633),
            f32::from_bits(0x8000_0004),
            f32::from_bits(0x007f_ffff),
            f32::from_bits(0x807f_ffff),
            f32::NEG_INFINITY,
            f32::INFINITY,
            f32::NAN,
        ];
        let input = replicated_array(&session, &mesh, DataType::F32, &[inputs.len()], &values_to_bytes(&inputs));
        let actual = input.erf()?.copy_to_host()?.elements::<f32>()?;
        assert_eq!(actual.len(), inputs.len());
        assert_eq!(
            actual[..8].iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            [
                (-0.0f32).to_bits(),
                0,
                0x0005_7529,
                0x8000_0005,
                0x0090_6eb9,
                0x8090_6eb9,
                (-1.0f32).to_bits(),
                1.0f32.to_bits()
            ],
        );
        assert!(actual[8].is_nan());

        let inputs = [
            -0.0f64,
            0.0,
            f64::from_bits(0x0004_83c0_2b11_ee56),
            f64::from_bits(0x8000_0000_0000_0004),
            f64::from_bits(0x000f_ffff_ffff_ffff),
            f64::from_bits(0x800f_ffff_ffff_ffff),
            f64::NEG_INFINITY,
            f64::INFINITY,
            f64::NAN,
        ];
        let input = replicated_array(&session, &mesh, DataType::F64, &[inputs.len()], &values_to_bytes(&inputs));
        let actual = input.erf()?.copy_to_host()?.elements::<f64>()?;
        assert_eq!(actual.len(), inputs.len());
        assert_eq!(
            actual[..8].iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            [
                (-0.0f64).to_bits(),
                0,
                0x0005_181f_fda2_f99f,
                0x8000_0000_0000_0005,
                0x0012_0dd7_5042_9b6c,
                0x8012_0dd7_5042_9b6c,
                (-1.0f64).to_bits(),
                1.0f64.to_bits(),
            ],
        );
        assert!(actual[8].is_nan());
        Ok(())
    }

    #[test]
    fn test_erf_operation_lower_fp6_and_exponent_only() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);

        // These formats require a wider carrier. Check every encoding, including E8M0's minimum and NaN.
        for (data_type, maximum_encoding) in
            [(DataType::F6E2M3FN, 63), (DataType::F6E3M2FN, 63), (DataType::F8E8M0FNU, 255)]
        {
            let bytes = (0..=maximum_encoding).collect::<Vec<u8>>();
            let shape = [bytes.len()];
            let input = replicated_array(&session, &mesh, data_type, &shape, &bytes);
            let expected = Array::new(ArrayType::new_static(data_type, shape), bytes)?.erf()?;
            assert_eq!(input.erf()?.copy_to_host_bytes()?, expected.logical_bytes(), "{data_type}");
        }
        Ok(())
    }

    #[test]
    fn test_erf_operation_lower_f16_rounding() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);

        // Rounding the F32 approximation at this magnitude selects the wrong F16 neighbor on both signs.
        let bytes = values_to_bytes(&[0x2a6cu16, 0xaa6c]);
        let input = replicated_array(&session, &mesh, DataType::F16, &[2], &bytes);
        let result = input.erf()?.copy_to_host()?.elements::<f16>()?;
        assert_eq!(result.into_iter().map(f16::to_bits).collect::<Vec<_>>(), [0x2b3e, 0xab3e]);
        Ok(())
    }

    #[test]
    fn test_erf_operation_lower_bf16_rounding() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let bytes = values_to_bytes(&[0x8000u16, 0x0004, 0x807f, 0x3f80]);
        let input = replicated_array(&session, &mesh, DataType::BF16, &[4], &bytes);
        let compiled = CompiledFunction::<ArrayType, ArrayType>::compile(
            |_, _, input| Ok(input.erf()?.convert_element_type(DataType::F32)?),
            Vec::new(),
            input.r#type().into_owned(),
            &session,
            Options::new(mesh),
        )?;

        // A fused F32 consumer observes the rounded BF16 values, including the subnormal result and negative zero.
        let result = compiled.executable().execute(&session, input)?.copy_to_host()?.elements::<f32>()?;
        assert_eq!(
            result.into_iter().map(f32::to_bits).collect::<Vec<_>>(),
            [0x8000_0000, 0x0005_0000, 0x808f_0000, 0x3f58_0000]
        );
        Ok(())
    }

    #[test]
    fn test_erf_operation_lower_dynamic_derivative() -> Result<(), Error> {
        let mut builder = ProgramBuilder::new();
        let shape = Shape::new(vec![dynamic_dimension("n", Some(6))]);
        let input = builder.add_input(ArrayType::new(DataType::F64, shape));
        let output = builder.add_instruction(ErfOperation::new(), Vec::new(), vec![input], None)?[0];
        let program: PlainProgram = builder.build(vec![output], vec![Placeholder], vec![Placeholder])?;
        let derivative = unproject_plain_program(program.jvp()?);

        // Both results carry the runtime extent. The final physical element is padding.
        let inputs = [
            MixedValue::Array(vec![0.0, f64::NEG_INFINITY, f64::from_bits(4), 30.0, f64::NAN], vec![5]),
            MixedValue::Array(vec![2.0, 1.0, -1.0, -1e300, f64::NAN], vec![5]),
        ];
        let results = execute_mixed_program(execution_client(), &derivative, &inputs, &[4, 4])?;
        let [primal, MixedValue::Array(tangent, tangent_shape), primal_extent, tangent_extent] = results.as_slice()
        else {
            panic!("unexpected erf JVP outputs {results:?}");
        };
        assert_eq!(primal, &MixedValue::Array(vec![0.0, -1.0, f64::from_bits(5), 1.0], vec![4]));
        assert_eq!(tangent_shape, &[4]);
        assert_eq!(primal_extent, &MixedValue::Dimension(4));
        assert_eq!(tangent_extent, &MixedValue::Dimension(4));
        assert_eq!(tangent.len(), 4);
        assert_eq!(tangent[..3], [2.0 * FRAC_2_SQRT_PI, 0.0, -FRAC_2_SQRT_PI]);

        // The last Gaussian underflows in F64.
        assert_eq!(tangent[3], 0.0);
        Ok(())
    }
}
