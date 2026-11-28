use ryft_core::{ArrayType, DataType, ErfOperation};
use ryft_mlir::dialects::{chlo, stable_hlo};
use ryft_mlir::{Block, Operation as MlirOperation, Value as MlirValue, ValueRef};

use crate::lowering::types::ArrayTypeLoweringExtension;
use crate::{Error, LowerableOperation, LoweringContext, ProgramLoweringOperation};

// TODO(eaplatanios): Review this module.

// [`ErfOperation`] lowers to `chlo.erf`, which the XLA compiler legalizes to a rational polynomial approximation
// over StableHLO operations during compilation.
impl LowerableOperation for ErfOperation<ArrayType> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        lowering_context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let _ = input_types;
        let input = input_values[0];
        let result = lowering_context.block().append_operation(chlo::erf(input, lowering_context.location())?)?;
        let result = result.result(0).unwrap().as_ref();
        let output_type = &output_types[0];
        if output_type.data_type() != DataType::F8E8M0FNU {
            return Ok(vec![result]);
        }

        // Encoding 0x00 represents 2^-127, the only E8M0 value that is subnormal in f32. CHLO's expansion can
        // flush it to zero, which converts back to NaN. Its true erf lies below the first rounding midpoint and
        // rounds to 0x00. XLA's CPU FloatNormalization pass widens a direct F8E8M0FNU select to f32 and converts
        // its result back to F8E8M0FNU. Selecting the integer encodings keeps the correction independent of f32
        // subnormal handling.
        let byte_type = output_type
            .clone()
            .with_data_type(DataType::U8)
            .lower(lowering_context.mlir_context(), lowering_context.location())?;
        let input_bits = lowering_context.block().append_operation(stable_hlo::bitcast_convert(
            input,
            byte_type,
            lowering_context.location(),
        )?)?;
        let input_bits = input_bits.result(0).unwrap().as_ref();
        let predicate_type = output_type
            .clone()
            .with_data_type(DataType::Boolean)
            .lower(lowering_context.mlir_context(), lowering_context.location())?;
        let is_nonzero_encoding = lowering_context.block().append_operation(stable_hlo::convert(
            input_bits,
            predicate_type,
            lowering_context.location(),
        )?)?;
        let result_bits = lowering_context.block().append_operation(stable_hlo::bitcast_convert(
            result,
            byte_type,
            lowering_context.location(),
        )?)?;
        let selected_bits = lowering_context.block().append_operation(stable_hlo::select(
            is_nonzero_encoding.result(0).unwrap().as_ref(),
            result_bits.result(0).unwrap().as_ref(),
            input_bits,
            lowering_context.location(),
        )?)?;
        let result = lowering_context.block().append_operation(stable_hlo::bitcast_convert(
            selected_bits.result(0).unwrap().as_ref(),
            output_type.lower(lowering_context.mlir_context(), lowering_context.location())?,
            lowering_context.location(),
        )?)?;
        Ok(vec![result.result(0).unwrap().as_ref()])
    }
}

#[cfg(test)]
mod tests {
    use indoc::indoc;
    use pretty_assertions::assert_eq;
    use ryft_core::{Array, ArrayOperation, Erf};

    use crate::Session;
    use crate::lowering::tests::lowered_unary_module;
    use crate::sessions::tests::domain_mesh;
    use crate::tests::{execution_client, replicated_array, values_to_bytes};

    use super::*;

    #[test]
    fn test_erf_operation_lower() {
        let module = lowered_unary_module(ArrayOperation::Erf(ErfOperation::new()), DataType::F32, vec![4]).unwrap();
        assert_eq!(
            module,
            indoc! {r#"
            module {
              func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
                %0 = chlo.erf %arg0 : tensor<4xf32> -> tensor<4xf32>
                return %0 : tensor<4xf32>
              }
            }
            "#},
        );
    }

    #[test]
    fn test_erf_operation_lower_matches_reference_backend() {
        let client = execution_client();
        let session = Session::builder().client(client).build().unwrap();
        let mesh = domain_mesh(client, "x", 1);

        // The grid covers every approximation regime of the reference implementation on both signs (i.e., the series
        // near zero, the primary interval, the interval around one, and both tails of the complementary function),
        // plus zero and the saturated regime at |x| ≥ 6.
        let values = [
            -6.5f32, -4.0, -3.0, -2.0, -1.5, -1.0, -0.9, -0.5, -0.1, -1e-3, -1e-10, 0.0, 1e-10, 1e-3, 0.1, 0.5, 0.9,
            1.0, 1.2, 1.25, 2.0, 2.9, 3.0, 4.0, 6.5,
        ];
        let input = replicated_array(&session, &mesh, DataType::F32, &[values.len()], &values_to_bytes(&values));
        let device_values = input.erf().unwrap().copy_to_host().unwrap().elements::<f32>().unwrap();
        let reference_values = Array::vector(values.to_vec()).unwrap().erf().unwrap().to_f64s();
        assert_eq!(device_values.len(), reference_values.len());
        for ((input, device_value), reference_value) in
            values.iter().zip(device_values.iter()).zip(reference_values.iter())
        {
            // XLA legalizes `chlo.erf` to a polynomial approximation in `f32`, while the reference rounds an `f64`
            // evaluation. Agreement is therefore checked within an `f32` relative tolerance, with an absolute floor
            // for the inputs near zero.
            let tolerance = 1e-6f64.max(1e-6 * reference_value.abs());
            assert!(
                (f64::from(*device_value) - reference_value).abs() < tolerance,
                "erf({input}) disagrees: XLA computed {device_value} but the reference backend computed \
                 {reference_value}",
            );
        }

        // The approximation saturates exactly at both extremes.
        assert_eq!(device_values[0], -1.0);
        assert_eq!(device_values[values.len() - 1], 1.0);
    }

    #[test]
    fn test_erf_operation_lower_f8e8m0fnu_matches_reference_backend() {
        let client = execution_client();
        let session = Session::builder().client(client).build().unwrap();
        let mesh = domain_mesh(client, "x", 1);

        // Cover every encoding, including the smallest input whose erf rounds back to itself and NaN.
        let bytes = (0..=255u8).collect::<Vec<_>>();
        let input = replicated_array(&session, &mesh, DataType::F8E8M0FNU, &[256], &bytes);
        let output = input.erf().unwrap().copy_to_host_bytes().unwrap();
        assert_eq!(&output[..3], &[0, 1, 2]);
        let reference = Array::new(ArrayType::new_static(DataType::F8E8M0FNU, [256]), bytes).unwrap().erf().unwrap();
        assert_eq!(output, reference.logical_bytes());
    }
}
