use ryft_core::{ArrayType, ProgramError, ReverseOperation, TypeError};
use ryft_mlir::dialects::stable_hlo;
use ryft_mlir::{Block, Operation as MlirOperation, Value as MlirValue, ValueRef};

use crate::{Error, LowerableOperation, LoweringContext, ProgramLoweringOperation};

// TODO(eaplatanios): Review this module.

impl LowerableOperation for ReverseOperation {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        lowering_context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let _ = input_types;
        let result = lowering_context.block().append_operation(stable_hlo::reverse(
            input_values[0],
            self.axes()
                .normalize(output_types[0].rank())
                .map_err(|error| ProgramError::from(TypeError::invalid(error.to_string())))?
                .as_slice(),
            lowering_context.location(),
        )?)?;
        Ok(vec![result.result(0).unwrap().as_ref()])
    }
}

#[cfg(test)]
mod tests {
    use indoc::indoc;
    use pretty_assertions::assert_eq;
    use ryft_core::{DataType, Placeholder, Shape};

    use crate::lowering::tests::{
        MixedValue, ProgramBuilder, dynamic_dimension, execute_mixed_program, unproject_plain_program,
    };
    use crate::tests::execution_client;
    use crate::{ArrayConstant, ProgramLoweringExtension, ProgramLoweringOptions};

    use super::*;

    #[test]
    fn test_reverse_operation_lower() {
        let mut builder = ProgramBuilder::new();
        let input = builder.add_input(ArrayType::new_static(DataType::F64, [3]));
        let output = builder.add_instruction(ReverseOperation::new([-1]), Vec::new(), vec![input], None).unwrap()[0];
        let program = builder
            .build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(vec![output], vec![Placeholder], vec![Placeholder])
            .unwrap();
        let program = unproject_plain_program(program);
        assert_eq!(
            program.to_rendered_mlir("main", &ProgramLoweringOptions::new().without_pruning()).unwrap(),
            indoc! {r#"
            module {
              func.func @main(%arg0: tensor<3xf64>) -> tensor<3xf64> {
                %0 = stablehlo.reverse %arg0, dims = [0] : tensor<3xf64>
                return %0 : tensor<3xf64>
              }
            }
        "#},
        );
        assert_eq!(
            execute_mixed_program(
                execution_client(),
                &program,
                &[MixedValue::Array(vec![1.0, 2.0, 3.0], vec![3])],
                &[],
            )
            .unwrap(),
            vec![MixedValue::Array(vec![3.0, 2.0, 1.0], vec![3])],
        );
    }

    #[test]
    fn test_reverse_operation_lower_dynamic_extent() {
        let mut builder = ProgramBuilder::new();
        let input =
            builder.add_input(ArrayType::new(DataType::F64, Shape::new(vec![dynamic_dimension("length", Some(5))])));
        let output = builder.add_instruction(ReverseOperation::new([0]), Vec::new(), vec![input], None).unwrap()[0];
        let program = unproject_plain_program(
            builder
                .build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(vec![output], vec![Placeholder], vec![Placeholder])
                .unwrap(),
        );
        let client = execution_client();
        assert_eq!(
            execute_mixed_program(client, &program, &[MixedValue::Array(vec![1.0, 2.0, 3.0, 4.0], vec![4])], &[2])
                .unwrap(),
            vec![MixedValue::Array(vec![2.0, 1.0], vec![2]), MixedValue::Dimension(2)],
        );
        assert_eq!(
            execute_mixed_program(client, &program, &[MixedValue::Array(vec![1.0, 2.0, 3.0, 4.0], vec![4])], &[0])
                .unwrap(),
            vec![MixedValue::Array(Vec::new(), vec![0]), MixedValue::Dimension(0)],
        );
    }
}
