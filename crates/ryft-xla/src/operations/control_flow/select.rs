//! Lowering of [`SelectOperation`] to [StableHLO `select`](https://openxla.org/stablehlo/spec#select).
//!
//! StableHLO requires the condition and both branches of a `stablehlo.select` to match the output shape exactly, so
//! [`normalize_select_inputs`] first broadcasts and converts them. The condition becomes a Boolean array of the
//! output shape and each branch takes the output type, and an `I1` branch of a wider output type first recovers its
//! sign. For several bounded dynamic axes, broadcasting uses physical storage and restores the logical extents. When
//! any axis is unbounded, the broadcast takes a shape vector. Each dynamic extent comes from the input carrying it.

use ryft_core::macros::check_count;
use ryft_core::{ArrayType, DataType, SELECT_OPERATION_NAME, SelectOperation};
use ryft_mlir::dialects::stable_hlo;
use ryft_mlir::{Block, Context as MlirContext, Location, Operation as MlirOperation, Value as MlirValue, ValueRef};

use crate::operations::normalize_elementwise_inputs;
use crate::{Error, LowerableOperation, LoweringContext, ProgramLoweringOperation, ValueRefExtension};

// TODO(eaplatanios): Review this module.

impl LowerableOperation for SelectOperation<ArrayType> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let [condition, on_true, on_false] = normalize_select_inputs(
            input_values,
            input_types,
            output_types,
            &mut context.block(),
            context.mlir_context(),
            context.location(),
        )?;
        let result =
            context
                .block()
                .append_operation(stable_hlo::select(condition, on_true, on_false, context.location())?)?;
        Ok(vec![result.result(0)?.as_ref()])
    }
}

/// Normalizes the condition and both branches of a [`SelectOperation`] to the exact tensor descriptors that
/// `stablehlo.select` requires, and returns them as `[condition, on_true, on_false]`. The condition is converted to a
/// Boolean array of the output shape and each branch to the output type.
fn normalize_select_inputs<'b, 'c: 'b, 't: 'c, B, L>(
    input_values: &[ValueRef<'b, 'c, 't>],
    input_types: &[ArrayType],
    output_types: &[ArrayType],
    block: &mut B,
    mlir_context: &'c MlirContext<'t>,
    location: L,
) -> Result<[ValueRef<'b, 'c, 't>; 3], Error>
where
    B: Block<'b, 'c, 't>,
    L: Copy + Location<'c, 't>,
{
    check_count!("input", input_values, 3, ProgramError);
    check_count!("input", input_types, 3, ProgramError);
    check_count!("output", output_types, 1, ProgramError);
    let output_type = &output_types[0];
    let mut inputs = [input_values[0], input_values[1], input_values[2]];
    // StableHLO stores I1 in a predicate carrier. Recover its signed value before promoting either branch.
    for (branch, input_type) in inputs[1..].iter_mut().zip(&input_types[1..]) {
        if input_type.data_type() == DataType::I1 && output_type.data_type() != DataType::I1 {
            *branch = branch.widen_i1_to_i8(block, location)?;
        }
    }
    normalize_elementwise_inputs(
        SELECT_OPERATION_NAME,
        inputs,
        input_types,
        [&output_type.clone().with_data_type(DataType::Boolean), output_type, output_type],
        block,
        mlir_context,
        location,
    )
}

#[cfg(test)]
mod tests {
    use indoc::indoc;
    use pretty_assertions::assert_eq;
    use ryft_core::{CompareOperation, ComparisonDirection, Placeholder, Select, Shape};

    use crate::lowering::tests::{
        MixedValue, ProgramBuilder, dynamic_dimension, execute_mixed_program, unproject_plain_program,
    };
    use crate::sessions::tests::domain_mesh;
    use crate::tests::{execution_client, replicated_array, values_to_bytes};
    use crate::{ArrayConstant, ProgramLoweringExtension, ProgramLoweringOptions, Session};

    use super::*;

    #[test]
    fn test_select_operation_lower() {
        // A scalar condition broadcasts to the output shape before `stablehlo.select`, while branches of the output
        // type pass through unchanged.
        let condition_type = ArrayType::scalar(DataType::Boolean);
        let branch_type = ArrayType::new_static(DataType::F32, [3]);
        let mut builder = ProgramBuilder::new();
        let condition = builder.add_input(condition_type.clone());
        let on_true = builder.add_input(branch_type.clone());
        let on_false = builder.add_input(branch_type.clone());
        let selected = builder
            .add_instruction(SelectOperation::new(), Vec::new(), vec![condition, on_true, on_false], None)
            .unwrap()[0];
        let program = builder
            .build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(vec![selected], vec![Placeholder; 3], vec![Placeholder])
            .unwrap();
        let program = unproject_plain_program(program);
        assert_eq!(
            program.to_rendered_mlir("main", &ProgramLoweringOptions::new()).unwrap(),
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
    }

    #[test]
    fn test_select_operation_lower_broadcasts_scalars_over_multiple_dynamic_axes() {
        let input_type = ArrayType::new(
            DataType::F64,
            Shape::new(vec![dynamic_dimension("rows", Some(5)), dynamic_dimension("columns", Some(5))]),
        );
        let mut builder = ProgramBuilder::new();
        let input = builder.add_input(input_type);
        let on_true = builder.add_input(ArrayType::scalar(DataType::F64));
        let on_false = builder.add_input(ArrayType::scalar(DataType::F64));
        let condition = builder
            .add_instruction(
                CompareOperation::new(ComparisonDirection::GreaterThan),
                Vec::new(),
                vec![input, on_false],
                None,
            )
            .unwrap()[0];
        let selected = builder
            .add_instruction(SelectOperation::new(), Vec::new(), vec![condition, on_true, on_false], None)
            .unwrap()[0];
        let scalar_condition = builder.add_constant(ArrayConstant::Boolean(true));
        let identity = builder
            .add_instruction(SelectOperation::new(), Vec::new(), vec![scalar_condition, input, on_false], None)
            .unwrap()[0];
        let program = builder
            .build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
                vec![selected, identity],
                vec![Placeholder; 3],
                vec![Placeholder; 2],
            )
            .unwrap();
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
            execute_mixed_program(client, &program, &inputs, &[2, 2]).unwrap(),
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
            execute_mixed_program(client, &program, &inputs, &[0, 2]).unwrap(),
            vec![
                MixedValue::Array(Vec::new(), vec![0, 2]),
                MixedValue::Array(Vec::new(), vec![0, 2]),
                MixedValue::Dimension(0),
                MixedValue::Dimension(2),
                MixedValue::Dimension(0),
                MixedValue::Dimension(2),
            ],
        );
    }

    #[test]
    fn test_select_operation_lower_cross_broadcasts_multiple_dynamic_axes() {
        let rows = dynamic_dimension("rows", Some(5));
        let columns = dynamic_dimension("columns", Some(5));
        let mut builder = ProgramBuilder::new();
        let row_values = builder.add_input(ArrayType::new(DataType::F64, Shape::new(vec![rows, 1.into()])));
        let on_true = builder.add_input(ArrayType::new(DataType::F64, Shape::new(vec![1.into(), columns])));
        let on_false = builder.add_input(ArrayType::scalar(DataType::F64));
        let condition = builder
            .add_instruction(
                CompareOperation::new(ComparisonDirection::GreaterThan),
                Vec::new(),
                vec![row_values, on_false],
                None,
            )
            .unwrap()[0];
        let selected = builder
            .add_instruction(SelectOperation::new(), Vec::new(), vec![condition, on_true, on_false], None)
            .unwrap()[0];
        let program = builder
            .build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(vec![selected], vec![Placeholder; 3], vec![Placeholder])
            .unwrap();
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
            execute_mixed_program(client, &program, &inputs, &[2, 3]).unwrap(),
            vec![
                MixedValue::Array(vec![10., 20., 30., -7., -7., -7.], vec![2, 3]),
                MixedValue::Dimension(2),
                MixedValue::Dimension(3),
            ],
        );
        assert_eq!(
            execute_mixed_program(client, &program, &inputs, &[2, 0]).unwrap(),
            vec![MixedValue::Array(Vec::new(), vec![2, 0]), MixedValue::Dimension(2), MixedValue::Dimension(0),],
        );
    }

    #[test]
    fn test_select_operation_lower_promotes_signed_one_bit_branches() {
        let client = execution_client();
        let session = Session::builder().client(client).build().unwrap();
        let mesh = domain_mesh(client, "x", 1);
        let condition = replicated_array(&session, &mesh, DataType::Boolean, &[4], &[1, 0, 1, 0]);
        let signed = replicated_array(&session, &mesh, DataType::I1, &[4], &[1, 1, 0, 0]);
        let wide = replicated_array(&session, &mesh, DataType::I32, &[4], &values_to_bytes(&[2i32, 3, 4, 5]));

        // A set I1 bit represents -1, even when selection promotes it to a wider branch type. Both branch positions
        // are exercised so that recovering the sign cannot depend on the selected side.
        assert_eq!(
            condition.select(&signed, &wide).unwrap().copy_to_host().unwrap().elements::<i32>().unwrap(),
            [-1, 3, 0, 5],
        );
        assert_eq!(
            condition.select(&wide, &signed).unwrap().copy_to_host().unwrap().elements::<i32>().unwrap(),
            [2, -1, 4, 0],
        );
    }
}
