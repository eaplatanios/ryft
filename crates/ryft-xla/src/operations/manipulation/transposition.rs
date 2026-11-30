use ryft_core::macros::check_count;
use ryft_core::{ArrayType, ProgramError, TransposeOperation};
use ryft_mlir::dialects::stable_hlo;
use ryft_mlir::{Block, Operation as MlirOperation, Value as MlirValue, ValueRef};

use crate::{Error, LowerableOperation, LoweringContext, ProgramLoweringOperation};

impl LowerableOperation for TransposeOperation {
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
        let permutation = self.permutation().normalize(input_types[0].rank()).map_err(ProgramError::from)?;
        let result = context.block().append_operation(stable_hlo::transpose(
            input_values[0],
            &permutation,
            context.location(),
        )?)?;
        Ok(vec![result.result(0)?.as_ref()])
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use ryft_core::{
        Array as CoreArray, DataType, Dimension, Error as CoreError, Placeholder, Shape, Transpose, TypeError,
    };
    use ryft_mlir::{Context as MlirContext, Location};
    use ryft_pjrt::{BufferType, ExecutionDeviceInputs, ExecutionInput, Layout, Program as PjrtProgram};

    use crate::lowering::contexts::ProgramLoweringContext;
    use crate::lowering::tests::{ProgramBuilder, dynamic_dimension, unproject_plain_program};
    use crate::operations::Operation;
    use crate::sessions::tests::domain_mesh;
    use crate::tests::{
        execution_client, replicated_array, test_compilation_options, values_from_bytes, values_to_bytes,
    };
    use crate::{ArrayConstant, ArrayTypeLoweringExtension, ProgramLoweringExtension, ProgramLoweringOptions, Session};

    use super::*;

    #[test]
    fn test_transpose_operation_lower() -> Result<(), Error> {
        // Negative axes normalize against the input rank before they reach `stablehlo.transpose`.
        let mut builder = ProgramBuilder::new();
        let input = builder.add_input(ArrayType::new_static(DataType::F32, [2, 3, 4]));
        let output = builder.add_instruction(TransposeOperation::new([-1, 0, 1]), Vec::new(), vec![input], None)?[0];
        let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            vec![output],
            vec![Placeholder],
            vec![Placeholder],
        )?;
        assert_eq!(
            unproject_plain_program(program)
                .to_rendered_mlir("main", &ProgramLoweringOptions::new().without_pruning())?,
            indoc! {r#"
            module {
              func.func @main(%arg0: tensor<2x3x4xf32>) -> tensor<4x2x3xf32> {
                %0 = stablehlo.transpose %arg0, dims = [2, 0, 1] : (tensor<2x3x4xf32>) -> tensor<4x2x3xf32>
                return %0 : tensor<4x2x3xf32>
              }
            }
        "#},
        );

        // Execution agrees with the reference implementation, including the identity permutation of a scalar.
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let values = (0..24).collect::<Vec<i32>>();
        let input = replicated_array(&session, &mesh, DataType::I32, &[2, 3, 4], &values_to_bytes(&values));
        let reference =
            CoreArray::from_logical_bytes(ArrayType::new_static(DataType::I32, [2, 3, 4]), &values_to_bytes(&values))?;
        for permutation in [vec![-1, 0, 1], vec![1, 2, 0], vec![0, 1, 2]] {
            assert_eq!(
                input.transpose(permutation.clone())?.copy_to_host()?.elements::<i32>()?,
                reference.transpose(permutation.clone())?.elements::<i32>()?,
                "{permutation:?}",
            );
        }
        let scalar = replicated_array(&session, &mesh, DataType::I32, &[], &values_to_bytes(&[7i32]));
        assert_eq!(scalar.transpose(Vec::<i64>::new())?.copy_to_host()?.elements::<i32>()?, vec![7]);
        Ok(())
    }

    #[test]
    fn test_transpose_operation_lower_dynamic_shape() -> Result<(), Error> {
        let shape = Shape::new(vec![dynamic_dimension("size", Some(5)), Dimension::Static(2)]);
        let mut builder = ProgramBuilder::new();
        let integer_input = builder.add_input(ArrayType::new(DataType::I64, shape.clone()));
        let complex_input = builder.add_input(ArrayType::new(DataType::C64, shape));
        let integer_output =
            builder.add_instruction(TransposeOperation::new([-1, -2]), Vec::new(), vec![integer_input], None)?[0];
        let complex_output =
            builder.add_instruction(TransposeOperation::new([1, 0]), Vec::new(), vec![complex_input], None)?[0];
        let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            vec![integer_output, complex_output],
            vec![Placeholder; 2],
            vec![Placeholder; 2],
        )?;
        let module = unproject_plain_program(program)
            .to_rendered_mlir("main", &ProgramLoweringOptions::new().without_pruning())?;
        let client = execution_client();
        let executable = client
            .compile(&PjrtProgram::Mlir { bytecode: module.into_bytes() }, &test_compilation_options(client, None))?;
        let device = executable.addressable_devices()?.remove(0);

        // Integers beyond exact f64 precision detect accidental numeric conversion. Negative imaginary parts and
        // signed zeros detect unintended conjugation or loss of exact complex storage.
        let integers = [i64::MAX, i64::MIN, 9_007_199_254_740_993, -9_007_199_254_740_993, 5, 6, 7, 8];
        let complex_components =
            [1f32, -2.0, -0.0, 0.0, 3.0, -4.0, 5.0, -6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0];
        for extent in [2i32, 0] {
            let extent_buffer = Arc::new(client.buffer(
                values_to_bytes(&[extent]).as_slice(),
                BufferType::I32,
                [],
                None,
                device.clone(),
                None,
            )?);
            let inputs = vec![
                ExecutionInput {
                    buffer: Arc::new(client.buffer(
                        values_to_bytes(&integers).as_slice(),
                        BufferType::I64,
                        [4, 2],
                        None,
                        device.clone(),
                        None,
                    )?),
                    donatable: false,
                },
                ExecutionInput {
                    buffer: Arc::new(client.buffer(
                        values_to_bytes(&complex_components).as_slice(),
                        BufferType::C64,
                        [4, 2],
                        None,
                        device.clone(),
                        None,
                    )?),
                    donatable: false,
                },
                ExecutionInput { buffer: extent_buffer.clone(), donatable: false },
                ExecutionInput { buffer: extent_buffer, donatable: false },
            ];
            let execution = executable
                .execute(
                    vec![ExecutionDeviceInputs { inputs: &inputs, ..Default::default() }],
                    Vec::new(),
                    0,
                    None,
                    Some(file!()),
                    None,
                    None,
                    &[],
                )?
                .block_until_ready()?
                .remove(0);
            assert_eq!(execution.outputs.len(), 4);
            for output in &execution.outputs[..2] {
                assert_eq!(output.unpadded_dimensions()?, &[2, extent as u64]);
            }
            let outputs = execution
                .outputs
                .iter()
                .map(|output| {
                    let layout = Layout::dense_major_to_minor(output.dimensions()?.len());
                    Ok(output.copy_to_host(Some(layout))?.r#await()?)
                })
                .collect::<Result<Vec<_>, Error>>()?;
            assert_eq!(values_from_bytes::<i64>(&outputs[2]), vec![i64::from(extent)]);
            assert_eq!(values_from_bytes::<i64>(&outputs[3]), vec![i64::from(extent)]);
            if extent == 2 {
                assert_eq!(
                    values_from_bytes::<i64>(&outputs[0][..4 * size_of::<i64>()]),
                    vec![integers[0], integers[2], integers[1], integers[3]],
                );
                assert_eq!(
                    values_from_bytes::<u32>(&outputs[1][..u32::BITS as usize]),
                    [1f32, -2.0, 3.0, -4.0, -0.0, 0.0, 5.0, -6.0].map(f32::to_bits),
                );
            }
        }
        Ok(())
    }

    #[test]
    fn test_transpose_operation_lower_invalid_permutation() -> Result<(), Error> {
        // Lowering resolves the permutation against the input rank and reports malformed permutations as type errors.
        let mlir_context = MlirContext::new();
        let location = mlir_context.unknown_location();
        let input_type = ArrayType::new_static(DataType::F32, [2, 3]);
        let block = mlir_context.block(&[(input_type.lower(&mlir_context, location)?, location)]);
        let inputs = vec![block.argument(0)?.as_ref()];
        let mut lowering_context: LoweringContext<'_, '_, '_, Operation> =
            LoweringContext::new(ProgramLoweringContext::new(), block.as_ref(), location.as_ref());
        let types = [input_type];
        for (permutation, expected) in [
            (vec![0], "permutation has length 1 but input has rank 2"),
            (vec![0, 2], "permutation axis 2 is out of bounds"),
            (vec![1, -1], "permutation contains duplicate axis 1"),
        ] {
            assert!(matches!(
                TransposeOperation::new(permutation).lower(&mut lowering_context, &inputs, &types, &types),
                Err(Error::Core(error)) if matches!(
                    error.as_ref(),
                    CoreError::Program(ProgramError::Type(TypeError::Invalid { message })) if message == expected,
                ),
            ));
        }
        Ok(())
    }
}
