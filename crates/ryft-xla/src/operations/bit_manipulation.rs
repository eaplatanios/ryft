use ryft_core::macros::check_count;
use ryft_core::{ArrayType, CountLeadingZerosOperation, DataType, ShiftKind, ShiftOperation};
use ryft_mlir::dialects::stable_hlo;
use ryft_mlir::{Block, Operation as MlirOperation, Value as MlirValue, ValueRef};

use crate::operations::normalize_binary_elementwise_inputs;
use crate::{Error, LowerableOperation, LoweringContext, ProgramLoweringOperation};

impl LowerableOperation for ShiftOperation<ArrayType> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let [value, amount] = normalize_binary_elementwise_inputs(
            input_values,
            input_types,
            output_types,
            &mut context.block(),
            context.mlir_context(),
            context.location(),
        )?;

        let location = context.location();

        // One-bit integers lower to predicates, which the shifts of StableHLO reject. Any amount except zero shifts
        // their only bit out, and an arithmetic right shift then replaces that bit with a copy of itself.
        if matches!(output_types[0].data_type(), DataType::I1 | DataType::U1) {
            if self.kind() == ShiftKind::RightArithmetic {
                return Ok(vec![value]);
            }

            let is_zero = context.block().append_operation(stable_hlo::not(amount, location)?)?;
            let result =
                context.block().append_operation(stable_hlo::and(value, is_zero.result(0)?.as_ref(), location)?)?;
            return Ok(vec![result.result(0)?.as_ref()]);
        }

        // StableHLO does not specify the result for an amount that is negative or at least the bit width. XLA compares
        // the amount with the bit width as an unsigned integer in its emitters and in its constant evaluator, and it
        // then shifts every bit out, which is the behavior that `ShiftOperation` specifies.
        let result = match self.kind() {
            ShiftKind::Left => context
                .block()
                .append_operation(stable_hlo::shift_left(value, amount, location)?)?
                .result(0)?
                .as_ref(),
            ShiftKind::RightLogical => context
                .block()
                .append_operation(stable_hlo::shift_right_logical(value, amount, location)?)?
                .result(0)?
                .as_ref(),
            ShiftKind::RightArithmetic => context
                .block()
                .append_operation(stable_hlo::shift_right_arithmetic(value, amount, location)?)?
                .result(0)?
                .as_ref(),
        };

        Ok(vec![result])
    }
}

impl LowerableOperation for CountLeadingZerosOperation<ArrayType> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let _ = input_types;
        check_count!("input", input_values, 1, ProgramError);
        check_count!("output", output_types, 1, ProgramError);

        // One-bit integers lower to predicates, which `count_leading_zeros` rejects. The count is one for a cleared bit
        // and zero for a set bit.
        if matches!(output_types[0].data_type(), DataType::I1 | DataType::U1) {
            let result = context.block().append_operation(stable_hlo::not(input_values[0], context.location())?)?;
            return Ok(vec![result.result(0)?.as_ref()]);
        }

        let operation = stable_hlo::count_leading_zeros(input_values[0], context.location())?;
        let result = context.block().append_operation(operation)?;
        Ok(vec![result.result(0)?.as_ref()])
    }
}

#[cfg(test)]
mod tests {
    use indoc::{formatdoc, indoc};
    use pretty_assertions::assert_eq;

    use ryft_core::{
        Array as CoreArray, ArrayOperation, Broadcast, ConstantOperation, CountLeadingZeros, Placeholder,
        ProgramBuilder as CoreProgramBuilder, Shift, Typed, i1, i2, i4, u1, u2, u4,
    };
    use ryft_pjrt::{ExecutionDeviceInputs, Program as PjrtProgram};

    use crate::lowering::tests::{lowered_binary_module, lowered_unary_module};
    use crate::operations::Operation;
    use crate::sessions::tests::domain_mesh;
    use crate::tests::{execution_client, replicated_array, test_compilation_options};
    use crate::{Array, Constant, LoweringOptions, ProgramLoweringExtension, Session};

    use super::*;

    /// Uploads `value` to the single device of `session`.
    fn upload(session: &Session, value: &CoreArray) -> Array {
        let mesh = domain_mesh(execution_client(), "x", 1);
        let r#type = value.r#type();
        let dimensions = r#type.static_shape().unwrap();
        replicated_array(session, &mesh, r#type.data_type(), dimensions.dimensions(), value.storage_bytes())
    }

    /// Applies every operation to its constant inputs in one program, which lets XLA evaluate the operations while it
    /// compiles the program, and returns the bytes of the results.
    fn execute_with_constants(cases: &[(Operation<Constant>, Vec<CoreArray>)]) -> Result<Vec<Vec<u8>>, Error> {
        let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
        let mut outputs = Vec::with_capacity(cases.len());
        for (operation, inputs) in cases {
            let inputs = inputs
                .iter()
                .map(|input| {
                    let constant = ConstantOperation::new(input.clone());
                    Ok(builder.add_instruction(constant, Vec::new(), Vec::new(), None)?[0])
                })
                .collect::<Result<Vec<_>, Error>>()?;
            outputs.push(builder.add_instruction(operation.clone(), Vec::new(), inputs, None)?[0]);
        }
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(outputs, Vec::new(), vec![Placeholder; cases.len()])?;

        let module = program.to_rendered_mlir("main", &LoweringOptions::new().without_pruning())?;
        let client = execution_client();
        let executable = client
            .compile(&PjrtProgram::Mlir { bytecode: module.into_bytes() }, &test_compilation_options(client, None))?;
        let mut executions = executable
            .execute(vec![ExecutionDeviceInputs::default()], Vec::new(), 0, None, Some(file!()), None, None, &[])?
            .block_until_ready()?;
        let outputs = executions.remove(0).outputs;
        outputs.into_iter().map(|output| Ok(output.copy_to_host(None)?.r#await()?)).collect()
    }

    #[test]
    fn test_shift_operation_lower() -> Result<(), Error> {
        for (kind, name) in [
            (ShiftKind::Left, "shift_left"),
            (ShiftKind::RightLogical, "shift_right_logical"),
            (ShiftKind::RightArithmetic, "shift_right_arithmetic"),
        ] {
            assert_eq!(
                lowered_binary_module(ShiftOperation::new(kind), [(DataType::I32, &[2, 4]), (DataType::I32, &[4])])?,
                formatdoc! {"
                    module {{
                      func.func @main(%arg0: tensor<2x4xi32>, %arg1: tensor<4xi32>) -> tensor<2x4xi32> {{
                        %0 = stablehlo.broadcast_in_dim %arg1, dims = [1] : (tensor<4xi32>) -> tensor<2x4xi32>
                        %1 = stablehlo.{name} %arg0, %0 : tensor<2x4xi32>
                        return %1 : tensor<2x4xi32>
                      }}
                    }}
                "},
            );
        }
        Ok(())
    }

    #[test]
    fn test_shift_operation_lower_amounts() -> Result<(), Error> {
        let session = Session::builder().client(execution_client()).build()?;

        // Every value is shifted by 0, 1, one less than the bit width, the bit width, more than the bit width, and an
        // amount with every bit set, which is -1 for signed data types.
        let cases = [
            (CoreArray::matrix(3, 1, vec![-109i8, 83, i8::MIN])?, CoreArray::vector(vec![0i8, 1, 7, 8, 9, -1])?),
            (CoreArray::matrix(2, 1, vec![147u8, 83])?, CoreArray::vector(vec![0u8, 1, 7, 8, 9, u8::MAX])?),
            (CoreArray::matrix(2, 1, vec![-12345i16, 12345])?, CoreArray::vector(vec![0i16, 1, 15, 16, 17, -1])?),
            (CoreArray::matrix(2, 1, vec![-5i32, i32::MAX])?, CoreArray::vector(vec![0i32, 1, 31, 32, 33, -1])?),
            (CoreArray::matrix(2, 1, vec![u32::MAX, 5])?, CoreArray::vector(vec![0u32, 1, 31, 32, 33, u32::MAX])?),
            (CoreArray::matrix(2, 1, vec![i64::MIN, 5])?, CoreArray::vector(vec![0i64, 1, 63, 64, 65, -1])?),
            (CoreArray::matrix(2, 1, vec![u64::MAX, 5])?, CoreArray::vector(vec![0u64, 1, 63, 64, 65, u64::MAX])?),
            (
                CoreArray::matrix(2, 1, vec![i4::new(-7)?, i4::new(5)?])?,
                CoreArray::vector([0, 1, 3, 4, 5, -1].map(|amount| i4::new(amount).unwrap()).to_vec())?,
            ),
            (
                CoreArray::matrix(2, 1, vec![u4::new(9)?, u4::new(5)?])?,
                CoreArray::vector([0, 1, 3, 4, 5, 15].map(|amount| u4::new(amount).unwrap()).to_vec())?,
            ),
            (
                CoreArray::matrix(2, 1, vec![i2::new(-2)?, i2::new(1)?])?,
                CoreArray::vector([0, 1, -2, -1].map(|amount| i2::new(amount).unwrap()).to_vec())?,
            ),
            (
                CoreArray::matrix(2, 1, vec![u2::new(2)?, u2::new(1)?])?,
                CoreArray::vector([0, 1, 2, 3].map(|amount| u2::new(amount).unwrap()).to_vec())?,
            ),
            (
                CoreArray::matrix(2, 1, vec![i1::new(-1)?, i1::new(0)?])?,
                CoreArray::vector(vec![i1::new(0)?, i1::new(-1)?])?,
            ),
            (
                CoreArray::matrix(2, 1, vec![u1::new(1)?, u1::new(0)?])?,
                CoreArray::vector(vec![u1::new(0)?, u1::new(1)?])?,
            ),
        ];
        let mut constant_cases = Vec::new();
        let mut expected_outputs = Vec::new();
        for (value, amount) in &cases {
            for kind in [ShiftKind::Left, ShiftKind::RightLogical, ShiftKind::RightArithmetic] {
                let expected = value.shift(amount, kind)?;
                let output = upload(&session, value).shift(&upload(&session, amount), kind)?.copy_to_host()?;
                assert_eq!(output, expected, "{kind} shift of {}", value.r#type());

                // XLA does not evaluate a broadcast constant, so the constants have the output shape.
                let shape = expected.r#type().shape().clone();
                let inputs = vec![value.broadcast_to(shape.clone())?, amount.broadcast_to(shape)?];
                constant_cases.push((ShiftOperation::new(kind).into(), inputs));
                expected_outputs.push(expected.storage_bytes().to_vec());
            }
        }
        assert_eq!(execute_with_constants(&constant_cases)?, expected_outputs);
        Ok(())
    }

    #[test]
    fn test_count_leading_zeros_operation_lower() -> Result<(), Error> {
        assert_eq!(
            lowered_unary_module(
                ArrayOperation::CountLeadingZeros(CountLeadingZerosOperation::new()),
                DataType::U32,
                vec![4],
            )?,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<4xui32>) -> tensor<4xui32> {
                    %0 = stablehlo.count_leading_zeros %arg0 : tensor<4xui32>
                    return %0 : tensor<4xui32>
                  }
                }
            "},
        );
        Ok(())
    }

    #[test]
    fn test_count_leading_zeros_operation_lower_values() -> Result<(), Error> {
        let session = Session::builder().client(execution_client()).build()?;

        // The elements are 0, 1, the value with every bit set, and the value with only the leading bit set. One-bit
        // integers represent only two distinct values.
        let cases = [
            CoreArray::vector(vec![0i8, 1, -1, i8::MIN])?,
            CoreArray::vector(vec![0u8, 1, u8::MAX, 1 << 7])?,
            CoreArray::vector(vec![0i16, 1, -1, i16::MIN])?,
            CoreArray::vector(vec![0u16, 1, u16::MAX, 1 << 15])?,
            CoreArray::vector(vec![0i32, 1, -1, i32::MIN])?,
            CoreArray::vector(vec![0u32, 1, u32::MAX, 1 << 31])?,
            CoreArray::vector(vec![0i64, 1, -1, i64::MIN])?,
            CoreArray::vector(vec![0u64, 1, u64::MAX, 1 << 63])?,
            CoreArray::vector([0, 1, -1, -8].map(|value| i4::new(value).unwrap()).to_vec())?,
            CoreArray::vector([0, 1, 15, 8].map(|value| u4::new(value).unwrap()).to_vec())?,
            CoreArray::vector([0, 1, -1, -2].map(|value| i2::new(value).unwrap()).to_vec())?,
            CoreArray::vector([0, 1, 3, 2].map(|value| u2::new(value).unwrap()).to_vec())?,
            CoreArray::vector(vec![i1::new(0)?, i1::new(-1)?])?,
            CoreArray::vector(vec![u1::new(0)?, u1::new(1)?])?,
        ];
        let mut constant_cases = Vec::new();
        let mut expected_outputs = Vec::new();
        for value in &cases {
            let expected = value.count_leading_zeros()?;
            let output = upload(&session, value).count_leading_zeros()?.copy_to_host()?;
            assert_eq!(output, expected, "{}", value.r#type());
            constant_cases.push((CountLeadingZerosOperation::new().into(), vec![value.clone()]));
            expected_outputs.push(expected.storage_bytes().to_vec());
        }
        assert_eq!(execute_with_constants(&constant_cases)?, expected_outputs);
        Ok(())
    }
}
