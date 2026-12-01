use ryft_core::macros::check_count;
use ryft_core::{ArrayType, ProgramError, ReverseOperation, TypeError};
use ryft_mlir::dialects::stable_hlo;
use ryft_mlir::{Block, Operation as MlirOperation, Value as MlirValue, ValueRef};

use crate::{Error, LowerableOperation, LoweringContext, ProgramLoweringOperation};

impl LowerableOperation for ReverseOperation {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        check_count!("input", input_values, 1, ProgramError);
        check_count!("input", input_types, 1, ProgramError);
        check_count!("output", output_types, 1, ProgramError);
        let axes = self
            .axes()
            .normalize(input_types[0].rank())
            .map_err(|error| ProgramError::from(TypeError::invalid(error.to_string())))?;
        let result =
            context.block().append_operation(stable_hlo::reverse(input_values[0], &axes, context.location())?)?;
        Ok(vec![result.result(0)?.as_ref()])
    }
}

#[cfg(test)]
mod tests {
    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use ryft_core::{Array as CoreArray, DataType, Error as CoreError, Placeholder, Reverse, Shape};
    use ryft_mlir::{Context as MlirContext, Location};

    use crate::lowering::contexts::ProgramLoweringContext;
    use crate::lowering::tests::{
        MixedValue, ProgramBuilder, dynamic_dimension, execute_mixed_program, unproject_plain_program,
    };
    use crate::operations::Operation;
    use crate::sessions::tests::domain_mesh;
    use crate::tests::{execution_client, replicated_array, values_to_bytes};
    use crate::{ArrayConstant, ArrayTypeLoweringExtension, ProgramLoweringExtension, ProgramLoweringOptions, Session};

    use super::*;

    #[test]
    fn test_reverse_operation_lower() -> Result<(), Error> {
        let mut builder = ProgramBuilder::new();
        let input = builder.add_input(ArrayType::new_static(DataType::F64, [3]));
        let output = builder.add_instruction(ReverseOperation::new([-1]), Vec::new(), vec![input], None)?[0];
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
                None,
            )?,
            vec![MixedValue::Array(vec![3.0, 2.0, 1.0], vec![3])],
        );
        Ok(())
    }

    #[test]
    fn test_reverse_operation_lower_axes() -> Result<(), Error> {
        // Several axes, negative axes, and an empty axis list agree with the reference implementation.
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let bytes = values_to_bytes(&[0i32, 1, 2, 3, 4, 5]);
        let input = replicated_array(&session, &mesh, DataType::I32, &[2, 3], &bytes);
        let reference = CoreArray::from_logical_bytes(ArrayType::new_static(DataType::I32, [2, 3]), &bytes)?;
        for axes in [vec![], vec![0], vec![-1], vec![0, -1]] {
            assert_eq!(
                input.reverse(axes.clone())?.copy_to_host()?.elements::<i32>()?,
                reference.reverse(axes.clone())?.elements::<i32>()?,
                "{axes:?}",
            );
        }
        Ok(())
    }

    #[test]
    fn test_reverse_operation_lower_dynamic_extent() -> Result<(), Error> {
        let mut builder = ProgramBuilder::new();
        let input =
            builder.add_input(ArrayType::new(DataType::F64, Shape::new(vec![dynamic_dimension("length", Some(5))])));
        let output = builder.add_instruction(ReverseOperation::new([0]), Vec::new(), vec![input], None)?[0];
        let program = unproject_plain_program(builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            vec![output],
            vec![Placeholder],
            vec![Placeholder],
        )?);
        let client = execution_client();
        assert_eq!(
            execute_mixed_program(
                client,
                &program,
                &[MixedValue::Array(vec![1.0, 2.0, 3.0, 4.0], vec![4])],
                &[2],
                None,
            )?,
            vec![MixedValue::Array(vec![2.0, 1.0], vec![2]), MixedValue::Dimension(2)],
        );
        assert_eq!(
            execute_mixed_program(
                client,
                &program,
                &[MixedValue::Array(vec![1.0, 2.0, 3.0, 4.0], vec![4])],
                &[0],
                None,
            )?,
            vec![MixedValue::Array(Vec::new(), vec![0]), MixedValue::Dimension(0)],
        );
        Ok(())
    }

    #[test]
    fn test_reverse_operation_lower_invalid_axes() -> Result<(), Error> {
        // Lowering reports out-of-range and repeated axes as type errors rather than handing them to StableHLO.
        let mlir_context = MlirContext::new();
        let location = mlir_context.unknown_location();
        let input_type = ArrayType::new_static(DataType::F32, [2, 3]);
        let block = mlir_context.block(&[(input_type.lower(&mlir_context, location)?, location)]);
        let inputs = vec![block.argument(0)?.as_ref()];
        let mut lowering_context: LoweringContext<'_, '_, '_, Operation> =
            LoweringContext::new(ProgramLoweringContext::new(), block.as_ref(), location.as_ref());
        let types = [input_type];
        for (axes, expected) in
            [(vec![2], "axis 2 is out of bounds for rank 2"), (vec![0, -2], "axes contain duplicate axis 0")]
        {
            assert!(matches!(
                ReverseOperation::new(axes).lower(&mut lowering_context, &inputs, &types, &types),
                Err(Error::Core(error)) if matches!(
                    error.as_ref(),
                    CoreError::Program(ProgramError::Type(TypeError::Invalid { message })) if message == expected,
                ),
            ));
        }
        Ok(())
    }
}
