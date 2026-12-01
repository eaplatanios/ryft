use ryft_core::macros::check_count;
use ryft_core::{ArrayType, DataType, SELECT_OPERATION_NAME, SelectOperation};
use ryft_mlir::dialects::stable_hlo;
use ryft_mlir::{Block, Operation as MlirOperation, Value as MlirValue, ValueRef};

use crate::operations::{lower_promoted_inputs, normalize_elementwise_inputs};
use crate::{Error, LowerableOperation, LoweringContext, ProgramLoweringOperation};

impl LowerableOperation for SelectOperation<ArrayType> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        check_count!("input", input_values, 3, ProgramError);
        check_count!("input", input_types, 3, ProgramError);
        check_count!("output", output_types, 1, ProgramError);

        let output_type = &output_types[0];

        // A plain `stablehlo.convert` would round an integer branch of a narrow floating-point output twice
        // (e.g., through `f32` on the way to `bf16`) and would read the set bit of a signed `I1` branch as `+1`.
        let [on_true, on_false] = lower_promoted_inputs(
            context,
            [input_values[1], input_values[2]],
            &input_types[1..],
            output_type.data_type(),
        )?;

        let (mlir_context, location) = (context.mlir_context(), context.location());
        let [condition, on_true, on_false] = normalize_elementwise_inputs(
            SELECT_OPERATION_NAME,
            [input_values[0], on_true, on_false],
            input_types,
            [&output_type.clone().with_data_type(DataType::Boolean), output_type, output_type],
            &mut context.block(),
            mlir_context,
            location,
        )?;
        let result = context.block().append_operation(stable_hlo::select(condition, on_true, on_false, location)?)?;
        Ok(vec![result.result(0)?.as_ref()])
    }
}

#[cfg(test)]
mod tests {
    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use ryft_core::{Array as CoreArray, CompareOperation, ComparisonDirection, Placeholder, Select, Shape};

    use crate::lowering::tests::{
        MixedValue, ProgramBuilder, dynamic_dimension, execute_mixed_program, unproject_plain_program,
    };
    use crate::sessions::tests::domain_mesh;
    use crate::tests::{execution_client, replicated_array, values_to_bytes};
    use crate::{ArrayConstant, ProgramLoweringExtension, ProgramLoweringOptions, Session};

    use super::*;

    #[test]
    fn test_select_operation_lower() -> Result<(), Error> {
        // A scalar condition broadcasts to the output shape before `stablehlo.select`, while branches of the output
        // type pass through unchanged.
        let condition_type = ArrayType::scalar(DataType::Boolean);
        let branch_type = ArrayType::new_static(DataType::F32, [3]);
        let mut builder = ProgramBuilder::new();
        let condition = builder.add_input(condition_type.clone());
        let on_true = builder.add_input(branch_type.clone());
        let on_false = builder.add_input(branch_type.clone());
        let selected =
            builder.add_instruction(SelectOperation::new(), Vec::new(), vec![condition, on_true, on_false], None)?[0];
        let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            vec![selected],
            vec![Placeholder; 3],
            vec![Placeholder],
        )?;
        let program = unproject_plain_program(program);
        assert_eq!(
            program.to_rendered_mlir("main", &ProgramLoweringOptions::new())?,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<i1>, %arg1: tensor<3xf32>, %arg2: tensor<3xf32>) -> tensor<3xf32> {
                    %0 = stablehlo.broadcast_in_dim %arg0, dims = [] : (tensor<i1>) -> tensor<3xi1>
                    %1 = stablehlo.select %0, %arg1, %arg2 : tensor<3xi1>, tensor<3xf32>
                    return %1 : tensor<3xf32>
                  }
                }
            "},
        );
        Ok(())
    }

    #[test]
    fn test_select_operation_lower_broadcasts_scalars_over_multiple_dynamic_axes() -> Result<(), Error> {
        let input_type = ArrayType::new(
            DataType::F64,
            Shape::new(vec![dynamic_dimension("rows", Some(5)), dynamic_dimension("columns", Some(5))]),
        );
        let mut builder = ProgramBuilder::new();
        let input = builder.add_input(input_type);
        let on_true = builder.add_input(ArrayType::scalar(DataType::F64));
        let on_false = builder.add_input(ArrayType::scalar(DataType::F64));
        let condition = builder.add_instruction(
            CompareOperation::new(ComparisonDirection::GreaterThan),
            Vec::new(),
            vec![input, on_false],
            None,
        )?[0];
        let selected =
            builder.add_instruction(SelectOperation::new(), Vec::new(), vec![condition, on_true, on_false], None)?[0];
        let scalar_condition = builder.add_constant(ArrayConstant::Boolean(true));
        let identity = builder.add_instruction(
            SelectOperation::new(),
            Vec::new(),
            vec![scalar_condition, input, on_false],
            None,
        )?[0];
        let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            vec![selected, identity],
            vec![Placeholder; 3],
            vec![Placeholder; 2],
        )?;
        let program = unproject_plain_program(program);
        let client = execution_client();
        let storage = vec![1., -8., 99., 99., -9., 4., 99., 99., 99., 99., 99., 99., 99., 99., 99., 99.];
        let inputs = [
            MixedValue::Array(storage, vec![4, 4]),
            MixedValue::Array(vec![5.], Vec::new()),
            MixedValue::Array(vec![-7.], Vec::new()),
        ];

        // Scalar branches inherit both logical extents from a matrix condition, and a scalar condition inherits
        // them from a matrix branch. Capacity padding must not appear in either selected output.
        assert_eq!(
            execute_mixed_program(client, &program, &inputs, &[2, 2], None)?,
            vec![
                MixedValue::Array(vec![5., -7., -7., 5.], vec![2, 2]),
                MixedValue::Array(vec![1., -8., -9., 4.], vec![2, 2]),
                MixedValue::Dimension(2),
                MixedValue::Dimension(2),
                MixedValue::Dimension(2),
                MixedValue::Dimension(2),
            ],
        );
        assert_eq!(
            execute_mixed_program(client, &program, &inputs, &[0, 2], None)?,
            vec![
                MixedValue::Array(Vec::new(), vec![0, 2]),
                MixedValue::Array(Vec::new(), vec![0, 2]),
                MixedValue::Dimension(0),
                MixedValue::Dimension(2),
                MixedValue::Dimension(0),
                MixedValue::Dimension(2),
            ],
        );
        Ok(())
    }

    #[test]
    fn test_select_operation_lower_cross_broadcasts_multiple_dynamic_axes() -> Result<(), Error> {
        let rows = dynamic_dimension("rows", Some(5));
        let columns = dynamic_dimension("columns", Some(5));
        let mut builder = ProgramBuilder::new();
        let row_values = builder.add_input(ArrayType::new(DataType::F64, Shape::new(vec![rows, 1.into()])));
        let on_true = builder.add_input(ArrayType::new(DataType::F64, Shape::new(vec![1.into(), columns])));
        let on_false = builder.add_input(ArrayType::scalar(DataType::F64));
        let condition = builder.add_instruction(
            CompareOperation::new(ComparisonDirection::GreaterThan),
            Vec::new(),
            vec![row_values, on_false],
            None,
        )?[0];
        let selected =
            builder.add_instruction(SelectOperation::new(), Vec::new(), vec![condition, on_true, on_false], None)?[0];
        let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            vec![selected],
            vec![Placeholder; 3],
            vec![Placeholder],
        )?;
        let program = unproject_plain_program(program);
        let client = execution_client();
        let inputs = [
            MixedValue::Array(vec![1., -8., 99., 99.], vec![4, 1]),
            MixedValue::Array(vec![10., 20., 30., 99.], vec![1, 4]),
            MixedValue::Array(vec![-7.], Vec::new()),
        ];

        // No input has the output shape. The row extent comes from the condition and the column extent from
        // the true branch. Both stretched inputs must broadcast their bounded storage before restoring sizes.
        assert_eq!(
            execute_mixed_program(client, &program, &inputs, &[2, 3], None)?,
            vec![
                MixedValue::Array(vec![10., 20., 30., -7., -7., -7.], vec![2, 3]),
                MixedValue::Dimension(2),
                MixedValue::Dimension(3),
            ],
        );
        assert_eq!(
            execute_mixed_program(client, &program, &inputs, &[2, 0], None)?,
            vec![MixedValue::Array(Vec::new(), vec![2, 0]), MixedValue::Dimension(2), MixedValue::Dimension(0)],
        );
        Ok(())
    }

    #[test]
    fn test_select_operation_lower_promotes_signed_one_bit_branches() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let condition = replicated_array(&session, &mesh, DataType::Boolean, &[4], &[1, 0, 1, 0]);
        let signed = replicated_array(&session, &mesh, DataType::I1, &[4], &[1, 1, 0, 0]);
        let wide = replicated_array(&session, &mesh, DataType::I32, &[4], &values_to_bytes(&[2i32, 3, 4, 5]));

        // A set `I1` bit represents -1, even when selection promotes it to a wider branch type. Both branch positions
        // are exercised so that recovering the sign cannot depend on the selected side.
        assert_eq!(condition.select(&signed, &wide)?.copy_to_host()?.elements::<i32>()?, [-1, 3, 0, 5]);
        assert_eq!(condition.select(&wide, &signed)?.copy_to_host()?.elements::<i32>()?, [2, -1, 4, 0]);
        Ok(())
    }

    #[test]
    fn test_select_operation_lower_rounds_promoted_integer_branches_once() -> Result<(), Error> {
        // `2^25 + 2^17 + 1` lies just above the midpoint between two neighboring `bf16` values. Rounding it to `f32`
        // first would turn it into a tie that rounds down to the even neighbor, so selection must round a promoted
        // integer branch once, as an explicit conversion and the reference do. Both branch positions are exercised.
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let condition_bytes = [1u8, 0];
        let float_bytes = values_to_bytes(&[0x3f00u16, 0xbf00]);
        let condition = replicated_array(&session, &mesh, DataType::Boolean, &[2], &condition_bytes);
        let float = replicated_array(&session, &mesh, DataType::BF16, &[2], &float_bytes);
        let reference_condition =
            CoreArray::from_logical_bytes(ArrayType::new_static(DataType::Boolean, [2]), &condition_bytes)?;
        let reference_float = CoreArray::from_logical_bytes(ArrayType::new_static(DataType::BF16, [2]), &float_bytes)?;
        for (data_type, integer_bytes) in [
            (DataType::I32, values_to_bytes(&[33_685_505i32, -33_685_505])),
            (DataType::I64, values_to_bytes(&[33_685_505i64, -33_685_505])),
        ] {
            let integer = replicated_array(&session, &mesh, data_type, &[2], &integer_bytes);
            let reference_integer =
                CoreArray::from_logical_bytes(ArrayType::new_static(data_type, [2]), &integer_bytes)?;
            let selected = condition.select(&integer, &float)?.copy_to_host_bytes()?;
            assert_eq!(selected, reference_condition.select(&reference_integer, &reference_float)?.logical_bytes());
            assert_eq!(selected, values_to_bytes(&[0x4c01u16, 0xbf00]), "{data_type}");
            let selected = condition.select(&float, &integer)?.copy_to_host_bytes()?;
            assert_eq!(selected, reference_condition.select(&reference_float, &reference_integer)?.logical_bytes());
            assert_eq!(selected, values_to_bytes(&[0x3f00u16, 0xcc01]), "{data_type}");
        }
        Ok(())
    }
}
