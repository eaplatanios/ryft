use ryft_core::macros::check_count;
use ryft_core::{AndOperation, ArrayType, NotOperation, OrOperation, XorOperation};
use ryft_mlir::dialects::stable_hlo;
use ryft_mlir::{Block, Operation as MlirOperation, Value as MlirValue, ValueRef};

use crate::operations::normalize_binary_elementwise_inputs;
use crate::{Error, LowerableOperation, LoweringContext, ProgramLoweringOperation};

impl LowerableOperation for NotOperation<ArrayType> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let _ = (input_types, output_types);
        check_count!("input", input_values, 1, ProgramError);
        let result = context.block().append_operation(stable_hlo::not(input_values[0], context.location())?)?;
        Ok(vec![result.result(0)?.as_ref()])
    }
}

impl LowerableOperation for AndOperation<ArrayType> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let [left, right] = normalize_binary_elementwise_inputs(
            input_values,
            input_types,
            output_types,
            &mut context.block(),
            context.mlir_context(),
            context.location(),
        )?;
        let result = context.block().append_operation(stable_hlo::and(left, right, context.location())?)?;
        Ok(vec![result.result(0)?.as_ref()])
    }
}

impl LowerableOperation for OrOperation<ArrayType> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let [left, right] = normalize_binary_elementwise_inputs(
            input_values,
            input_types,
            output_types,
            &mut context.block(),
            context.mlir_context(),
            context.location(),
        )?;
        let result = context.block().append_operation(stable_hlo::or(left, right, context.location())?)?;
        Ok(vec![result.result(0)?.as_ref()])
    }
}

impl LowerableOperation for XorOperation<ArrayType> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let [left, right] = normalize_binary_elementwise_inputs(
            input_values,
            input_types,
            output_types,
            &mut context.block(),
            context.mlir_context(),
            context.location(),
        )?;
        let result = context.block().append_operation(stable_hlo::xor(left, right, context.location())?)?;
        Ok(vec![result.result(0)?.as_ref()])
    }
}

#[cfg(test)]
mod tests {
    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use ryft_core::{And, ArrayOperation, DataType, Not};

    use crate::Session;
    use crate::lowering::tests::{lowered_binary_module, lowered_unary_module};
    use crate::sessions::tests::domain_mesh;
    use crate::tests::{execution_client, replicated_array, values_to_bytes};

    use super::*;

    #[test]
    fn test_not_operation_lower() -> Result<(), Error> {
        assert_eq!(
            lowered_unary_module(ArrayOperation::Not(NotOperation::new()), DataType::Boolean, vec![4])?,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<4xi1>) -> tensor<4xi1> {
                    %0 = stablehlo.not %arg0 : tensor<4xi1>
                    return %0 : tensor<4xi1>
                  }
                }
            "},
        );
        Ok(())
    }

    #[test]
    fn test_not_operation_lower_integers() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);

        // Integer negation is bitwise within the logical width of the data type.
        let input = replicated_array(&session, &mesh, DataType::U4, &[3], &[0, 1, 15]);
        assert_eq!(input.not()?.copy_to_host_bytes()?, [15, 14, 0]);
        let input = replicated_array(&session, &mesh, DataType::I8, &[3], &values_to_bytes(&[0i8, -1, 5]));
        assert_eq!(input.not()?.copy_to_host()?.elements::<i8>()?, [-1, 0, -6]);
        for data_type in [DataType::I1, DataType::U1] {
            let input = replicated_array(&session, &mesh, data_type, &[2], &[0, 1]);
            assert_eq!(input.not()?.copy_to_host_bytes()?, [1, 0], "{data_type}");
        }
        Ok(())
    }

    #[test]
    fn test_and_operation_lower() -> Result<(), Error> {
        assert_eq!(
            lowered_binary_module(AndOperation::new(), [(DataType::Boolean, &[4]); 2])?,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<4xi1>, %arg1: tensor<4xi1>) -> tensor<4xi1> {
                    %0 = stablehlo.and %arg0, %arg1 : tensor<4xi1>
                    return %0 : tensor<4xi1>
                  }
                }
            "},
        );
        Ok(())
    }

    #[test]
    fn test_and_operation_lower_integers() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);

        // Integer conjunction is bitwise, and a rank-0 input broadcasts.
        let left = replicated_array(&session, &mesh, DataType::U8, &[2], &[0b1100, 0b1010]);
        let right = replicated_array(&session, &mesh, DataType::U8, &[], &[0b0110]);
        assert_eq!(left.and(&right)?.copy_to_host_bytes()?, [0b0100, 0b0010]);
        Ok(())
    }

    #[test]
    fn test_or_operation_lower() -> Result<(), Error> {
        assert_eq!(
            lowered_binary_module(OrOperation::new(), [(DataType::Boolean, &[4]); 2])?,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<4xi1>, %arg1: tensor<4xi1>) -> tensor<4xi1> {
                    %0 = stablehlo.or %arg0, %arg1 : tensor<4xi1>
                    return %0 : tensor<4xi1>
                  }
                }
            "},
        );
        Ok(())
    }

    #[test]
    fn test_xor_operation_lower() -> Result<(), Error> {
        assert_eq!(
            lowered_binary_module(XorOperation::new(), [(DataType::Boolean, &[4]); 2])?,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<4xi1>, %arg1: tensor<4xi1>) -> tensor<4xi1> {
                    %0 = stablehlo.xor %arg0, %arg1 : tensor<4xi1>
                    return %0 : tensor<4xi1>
                  }
                }
            "},
        );
        Ok(())
    }
}
