use ryft_core::macros::check_count;
use ryft_core::{
    AbsOperation, AddOperation, ArrayType, DataType, DivOperation, MulOperation, NegOperation, Operation, PowOperation,
    RemOperation, RsqrtOperation, SaturatingSubOperation, SignOperation, SqrtOperation, SubOperation,
};
use ryft_mlir::dialects::stable_hlo;
use ryft_mlir::{Block, Operation as MlirOperation, TensorTypeRef, Type as MlirType, Value as MlirValue, ValueRef};

use crate::lowering::types::{ArrayTypeLoweringExtension, DataTypeLoweringExtension};
use crate::operations::{AccuracyLoweringExtension, normalize_binary_elementwise_inputs};
use crate::{Error, LowerableOperation, LoweringContext, LoweringError, ProgramLoweringOperation, ValueRefExtension};

// TODO(eaplatanios): Review this module.

impl LowerableOperation for AddOperation<ArrayType> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let [left, right] = normalize_arithmetic_inputs(context, input_values, input_types, output_types)?;
        let result = context.block().append_operation(stable_hlo::add(left, right, context.location())?)?;
        Ok(vec![lower_arithmetic_output(context, result.result(0)?.as_ref(), &output_types[0])?])
    }
}

impl LowerableOperation for SubOperation<ArrayType> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let [left, right] = normalize_arithmetic_inputs(context, input_values, input_types, output_types)?;
        let result = context.block().append_operation(stable_hlo::subtract(left, right, context.location())?)?;
        Ok(vec![lower_arithmetic_output(context, result.result(0)?.as_ref(), &output_types[0])?])
    }
}

impl LowerableOperation for SaturatingSubOperation<ArrayType> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let [left, right] = normalize_arithmetic_inputs(context, input_values, input_types, output_types)?;
        let data_type = output_types[0].data_type();
        if data_type.is_unsigned() {
            // Clamping the subtrahend first avoids unsigned wraparound, including for U64.
            let right = context.block().append_operation(stable_hlo::minimum(left, right, context.location())?)?;
            let difference = context.block().append_operation(stable_hlo::subtract(
                left,
                right.result(0)?.as_ref(),
                context.location(),
            )?)?;
            return Ok(vec![lower_arithmetic_output(context, difference.result(0)?.as_ref(), &output_types[0])?]);
        }

        if !data_type.is_signed() {
            return Err(Error::Lowering(LoweringError::UnsupportedDataType {
                data_type,
                context: format!("`{}` operation", self.name()),
            }));
        }

        let carrier_data_type = if data_type == DataType::I1 { DataType::I8 } else { data_type };
        let carrier_type = output_types[0].clone().with_data_type(carrier_data_type);
        let width = data_type.bit_width();
        let minimum = i64::MIN >> (64 - width);
        let maximum = i64::MAX >> (64 - width);
        let scalar_type = ArrayType::scalar(carrier_data_type).lower(context.mlir_context(), context.location())?;
        let constants = [minimum, maximum, 0]
            .into_iter()
            .map(|value| {
                let elements =
                    carrier_data_type.lower_i64_splat_attribute(scalar_type, value, context.mlir_context())?;
                let constant = context.block().append_operation(stable_hlo::constant(elements, context.location())?)?;

                // Broadcasting against a normalized input retains its runtime extents for bounded dynamic arrays.
                Ok(normalize_binary_elementwise_inputs(
                    &[constant.result(0)?.as_ref(), left],
                    std::slice::from_ref(&carrier_type),
                    &mut context.block(),
                    context.mlir_context(),
                    context.location(),
                )?[0])
            })
            .collect::<Result<Vec<_>, Error>>()?;
        let [minimum, maximum, zero] = constants.as_slice() else { unreachable!() };

        // Clamp the minuend to `[MIN + max(right, 0), MAX + min(right, 0)]` before subtracting. Each bound addition
        // stays in range, and the final difference cannot overflow. This also avoids assumptions about intermediate
        // wrapping in native sub-byte arithmetic, while I64 needs no wider representation.
        let positive = context.block().append_operation(stable_hlo::maximum(right, *zero, context.location())?)?;
        let negative = context.block().append_operation(stable_hlo::minimum(right, *zero, context.location())?)?;
        let lower = context.block().append_operation(stable_hlo::add(
            *minimum,
            positive.result(0)?.as_ref(),
            context.location(),
        )?)?;
        let upper = context.block().append_operation(stable_hlo::add(
            *maximum,
            negative.result(0)?.as_ref(),
            context.location(),
        )?)?;
        let clamped = context.block().append_operation(stable_hlo::clamp(
            lower.result(0)?.as_ref(),
            left,
            upper.result(0)?.as_ref(),
            context.location(),
        )?)?;
        let difference = context.block().append_operation(stable_hlo::subtract(
            clamped.result(0)?.as_ref(),
            right,
            context.location(),
        )?)?;

        Ok(vec![lower_arithmetic_output(context, difference.result(0)?.as_ref(), &output_types[0])?])
    }
}

impl LowerableOperation for MulOperation<ArrayType> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let [left, right] = normalize_arithmetic_inputs(context, input_values, input_types, output_types)?;
        let result = context.block().append_operation(stable_hlo::multiply(left, right, context.location())?)?;
        Ok(vec![lower_arithmetic_output(context, result.result(0)?.as_ref(), &output_types[0])?])
    }
}

impl LowerableOperation for DivOperation<ArrayType> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let [left, right] = normalize_arithmetic_inputs(context, input_values, input_types, output_types)?;
        let result = context.block().append_operation(stable_hlo::divide(left, right, context.location())?)?;
        Ok(vec![lower_arithmetic_output(context, result.result(0)?.as_ref(), &output_types[0])?])
    }
}

impl LowerableOperation for NegOperation<ArrayType> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let _ = input_types;
        if matches!(output_types[0].data_type(), DataType::I1 | DataType::U1) {
            return Ok(vec![input_values[0]]);
        }
        let result = context.block().append_operation(stable_hlo::negate(input_values[0], context.location())?)?;
        Ok(vec![result.result(0)?.as_ref()])
    }
}

impl LowerableOperation for SqrtOperation<ArrayType> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let _ = (input_types, output_types);
        let result = context.block().append_operation(stable_hlo::sqrt(
            input_values[0],
            self.accuracy().lower(),
            context.location(),
        )?)?;
        Ok(vec![result.result(0)?.as_ref()])
    }
}

impl LowerableOperation for RsqrtOperation<ArrayType> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let _ = (input_types, output_types);
        let result = context.block().append_operation(stable_hlo::rsqrt(
            input_values[0],
            self.accuracy().lower(),
            context.location(),
        )?)?;
        Ok(vec![result.result(0)?.as_ref()])
    }
}

impl LowerableOperation for PowOperation<ArrayType> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let _ = input_types;
        let [left, right] = normalize_binary_elementwise_inputs(
            input_values,
            output_types,
            &mut context.block(),
            context.mlir_context(),
            context.location(),
        )?;
        let result = context.block().append_operation(stable_hlo::power(left, right, context.location())?)?;
        Ok(vec![result.result(0)?.as_ref()])
    }
}

impl LowerableOperation for SignOperation<ArrayType> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let _ = input_types;
        if matches!(output_types[0].data_type(), DataType::I1 | DataType::U1) {
            return Ok(vec![input_values[0]]);
        }
        let result = context.block().append_operation(stable_hlo::sign(input_values[0], context.location())?)?;
        Ok(vec![result.result(0)?.as_ref()])
    }
}

impl LowerableOperation for RemOperation<ArrayType> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let [left, right] = normalize_arithmetic_inputs(context, input_values, input_types, output_types)?;
        let result = context.block().append_operation(stable_hlo::remainder(left, right, context.location())?)?;
        Ok(vec![lower_arithmetic_output(context, result.result(0)?.as_ref(), &output_types[0])?])
    }
}

impl LowerableOperation for AbsOperation<ArrayType> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let _ = (input_types, output_types);
        let result = context.block().append_operation(stable_hlo::abs(input_values[0], context.location())?)?;
        Ok(vec![result.result(0)?.as_ref()])
    }
}

/// Recovers signed one-bit values before promotion and computes one-bit arithmetic in a byte carrier.
fn normalize_arithmetic_inputs<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
    context: &mut LoweringContext<'b, 'c, 't, O>,
    input_values: &[ValueRef<'b, 'c, 't>],
    input_types: &[ArrayType],
    output_types: &[ArrayType],
) -> Result<[ValueRef<'b, 'c, 't>; 2], Error> {
    check_count!("input", input_values, 2, ProgramError);
    check_count!("output", output_types, 1, ProgramError);

    let mut inputs = [input_values[0], input_values[1]];
    for (input, input_type) in inputs.iter_mut().zip(input_types) {
        if input_type.data_type() == DataType::I1 {
            *input = input.widen_i1_to_i8(&mut context.block(), context.location())?;
        }
    }

    let output_type = match output_types[0].data_type() {
        DataType::I1 => output_types[0].clone().with_data_type(DataType::I8),
        DataType::U1 => output_types[0].clone().with_data_type(DataType::U8),
        _ => output_types[0].clone(),
    };

    normalize_binary_elementwise_inputs(
        &inputs,
        &[output_type],
        &mut context.block(),
        context.mlir_context(),
        context.location(),
    )
}

/// Restores wrapping one-bit arithmetic by retaining the low bit before converting to the predicate carrier.
fn lower_arithmetic_output<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
    context: &mut LoweringContext<'b, 'c, 't, O>,
    output: ValueRef<'b, 'c, 't>,
    output_type: &ArrayType,
) -> Result<ValueRef<'b, 'c, 't>, Error> {
    if !matches!(output_type.data_type(), DataType::I1 | DataType::U1) {
        return Ok(output);
    }

    // A direct conversion from an integer to a predicate tests nonzero, which would incorrectly turn an even sum
    // into one.
    let tensor_type = output.r#type()?.cast::<TensorTypeRef>().unwrap();
    let scalar_type = context.mlir_context().tensor_type(tensor_type.element_type()?, &[], None, context.location())?;
    let data_type = if output_type.data_type() == DataType::I1 { DataType::I8 } else { DataType::U8 };

    let one = data_type.lower_i64_splat_attribute(scalar_type, 1, context.mlir_context())?;
    let one = context.block().append_operation(stable_hlo::constant(one, context.location())?)?;
    let one = normalize_binary_elementwise_inputs(
        &[one.result(0)?.as_ref(), output],
        &[output_type.clone().with_data_type(data_type)],
        &mut context.block(),
        context.mlir_context(),
        context.location(),
    )?[0];

    let masked = context.block().append_operation(stable_hlo::and(output, one, context.location())?)?;

    let narrowed = context.block().append_operation(stable_hlo::convert(
        masked.result(0)?.as_ref(),
        output_type.lower(context.mlir_context(), context.location())?,
        context.location(),
    )?)?;

    Ok(narrowed.result(0)?.as_ref())
}

#[cfg(test)]
mod tests {
    use indoc::indoc;
    use num_complex::Complex;
    use pretty_assertions::assert_eq;
    use ryft_core::{
        Abs, Accuracy, Add, ArrayOperation, ConvertElementType, Div, Instruction, Mul, Placeholder, Rem,
        SATURATING_SUB_OPERATION_NAME, SaturatingSub, Sub, Tolerance, Typed, differentiate_at,
    };

    use crate::lowering::programs::{ProgramLoweringExtension, ProgramLoweringOptions};
    use crate::lowering::tests::{ProgramBuilder, lowered_unary_module, unproject_plain_program};
    use crate::sessions::tests::domain_mesh;
    use crate::tests::{execution_client, replicated_array, values_to_bytes};
    use crate::{ArrayConstant, CompiledFunction, Options, Session};

    use super::*;

    /// Lowers a binary operation over the given input data types and shapes to a rendered StableHLO module.
    fn lowered_binary_module(
        operation: impl Into<ArrayOperation<ArrayConstant>>,
        inputs: [(DataType, &[usize]); 2],
    ) -> Result<String, Error> {
        let mut builder = ProgramBuilder::new();
        let inputs = inputs.map(|(data_type, shape)| builder.add_input(ArrayType::new_static(data_type, shape)));
        let output = builder.add_instruction(operation, Vec::new(), inputs.to_vec(), None)?[0];
        let program = builder.build(vec![output], vec![Placeholder; 2], vec![Placeholder])?;
        unproject_plain_program(program).to_rendered_mlir("main", &ProgramLoweringOptions::new().without_pruning())
    }

    /// Executes saturating subtraction in the requested data types, broadcasting a single right-hand side value as a
    /// scalar. The executable accepts and returns I64 values so sub-byte arrays stay on device. For U64, negative I64
    /// values encode the unsigned value with the same bits.
    fn execute_saturating_sub(
        session: &Session,
        data_types: [DataType; 2],
        left: &[i64],
        right: &[i64],
    ) -> Result<Vec<i64>, Error> {
        let mesh = domain_mesh(session.client(), "x", 1);
        let left = replicated_array(session, &mesh, DataType::I64, &[left.len()], &values_to_bytes(left));
        let right_shape = if right.len() == 1 { vec![] } else { vec![right.len()] };
        let right = replicated_array(session, &mesh, DataType::I64, &right_shape, &values_to_bytes(right));
        let compiled = CompiledFunction::<(ArrayType, ArrayType), ArrayType>::compile(
            |_, _, (left, right)| {
                let left = left.convert_element_type(data_types[0])?;
                let right = right.convert_element_type(data_types[1])?;
                Ok(left.saturating_sub(&right)?.convert_element_type(DataType::I64)?)
            },
            Vec::new(),
            (left.r#type().into_owned(), right.r#type().into_owned()),
            session,
            Options::new(mesh),
        )?;
        Ok(compiled.executable().execute(session, (left, right))?.copy_to_host()?.elements::<i64>()?)
    }

    #[test]
    fn test_sign_operation_lower() -> Result<(), Error> {
        assert_eq!(
            lowered_unary_module(ArrayOperation::Sign(SignOperation::new()), DataType::F32, vec![4])?,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
                    %0 = stablehlo.sign %arg0 : tensor<4xf32>
                    return %0 : tensor<4xf32>
                  }
                }
            "},
        );
        Ok(())
    }

    #[test]
    fn test_sign_operation_lower_one_bit() -> Result<(), Error> {
        assert_eq!(
            lowered_unary_module(ArrayOperation::Sign(SignOperation::new()), DataType::I1, vec![4])?,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<4xi1>) -> tensor<4xi1> {
                    return %arg0 : tensor<4xi1>
                  }
                }
            "},
        );
        Ok(())
    }

    #[test]
    fn test_neg_operation_lower() -> Result<(), Error> {
        assert_eq!(
            lowered_unary_module(ArrayOperation::Neg(NegOperation::new()), DataType::F32, vec![4])?,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
                    %0 = stablehlo.negate %arg0 : tensor<4xf32>
                    return %0 : tensor<4xf32>
                  }
                }
            "},
        );
        Ok(())
    }

    #[test]
    fn test_neg_operation_lower_one_bit() -> Result<(), Error> {
        for data_type in [DataType::I1, DataType::U1] {
            assert_eq!(
                lowered_unary_module(ArrayOperation::Neg(NegOperation::new()), data_type, vec![4])?,
                indoc! {"
                    module {
                      func.func @main(%arg0: tensor<4xi1>) -> tensor<4xi1> {
                        return %arg0 : tensor<4xi1>
                      }
                    }
                "},
            );
        }
        Ok(())
    }

    #[test]
    fn test_abs_operation_lower() -> Result<(), Error> {
        assert_eq!(
            lowered_unary_module(ArrayOperation::Abs(AbsOperation::new()), DataType::F32, vec![4])?,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
                    %0 = stablehlo.abs %arg0 : tensor<4xf32>
                    return %0 : tensor<4xf32>
                  }
                }
            "},
        );
        Ok(())
    }

    #[test]
    fn test_abs_operation_lower_differentiation_at_zero() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);

        // The compiled real JVP takes the right derivative at the origin.
        let primal = replicated_array(&session, &mesh, DataType::F32, &[], &values_to_bytes(&[0f32]));
        let tangent = replicated_array(&session, &mesh, DataType::F32, &[], &values_to_bytes(&[3f32]));
        let (value, tangent) = differentiate_at(primal).jvp(tangent, |input| input.abs())?;
        assert_eq!(value.copy_to_host()?.elements::<f32>()?, [0f32]);
        assert_eq!(tangent.copy_to_host()?.elements::<f32>()?, [3f32]);

        // The complex rule yields a zero tangent at the origin.
        let primal =
            replicated_array(&session, &mesh, DataType::C64, &[], &values_to_bytes(&[Complex::new(0f32, 0.0)]));
        let tangent =
            replicated_array(&session, &mesh, DataType::C64, &[], &values_to_bytes(&[Complex::new(1f32, 2.0)]));
        let (value, tangent) = differentiate_at(primal).jvp(tangent, |input| input.abs())?;
        assert_eq!(value.copy_to_host()?.elements::<f32>()?, [0f32]);
        assert_eq!(tangent.copy_to_host()?.elements::<f32>()?, [0f32]);
        Ok(())
    }

    #[test]
    fn test_add_operation_lower() -> Result<(), Error> {
        assert_eq!(
            lowered_binary_module(AddOperation::new(), [(DataType::F32, &[4]); 2])?,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>) -> tensor<4xf32> {
                    %0 = stablehlo.add %arg0, %arg1 : tensor<4xf32>
                    return %0 : tensor<4xf32>
                  }
                }
            "},
        );
        Ok(())
    }

    #[test]
    fn test_sub_operation_lower() -> Result<(), Error> {
        assert_eq!(
            lowered_binary_module(SubOperation::new(), [(DataType::F32, &[4]); 2])?,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>) -> tensor<4xf32> {
                    %0 = stablehlo.subtract %arg0, %arg1 : tensor<4xf32>
                    return %0 : tensor<4xf32>
                  }
                }
            "},
        );
        Ok(())
    }

    #[test]
    fn test_saturating_sub_operation_lower() -> Result<(), Error> {
        assert_eq!(
            lowered_binary_module(SaturatingSubOperation::new(), [(DataType::U8, &[2]), (DataType::U8, &[])])?,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<2xui8>, %arg1: tensor<ui8>) -> tensor<2xui8> {
                    %0 = stablehlo.broadcast_in_dim %arg1, dims = [] : (tensor<ui8>) -> tensor<2xui8>
                    %1 = stablehlo.minimum %arg0, %0 : tensor<2xui8>
                    %2 = stablehlo.subtract %arg0, %1 : tensor<2xui8>
                    return %2 : tensor<2xui8>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_saturating_sub_operation_lower_signed_limits() -> Result<(), Error> {
        let session = Session::builder().client(execution_client()).build()?;
        for data_type in
            [DataType::I1, DataType::I2, DataType::I4, DataType::I8, DataType::I16, DataType::I32, DataType::I64]
        {
            let width = data_type.bit_width();
            let minimum = i64::MIN >> (64 - width);
            let maximum = i64::MAX >> (64 - width);
            let left = [minimum, maximum, minimum, maximum, 0, minimum, 0];
            let right = [maximum, minimum, minimum, maximum, minimum, 0, maximum];
            let expected = [minimum, maximum, 0, 0, maximum, minimum, -maximum];
            assert_eq!(execute_saturating_sub(&session, [data_type; 2], &left, &right)?, expected, "{data_type}");
        }
        Ok(())
    }

    #[test]
    fn test_saturating_sub_operation_lower_unsigned_limits() -> Result<(), Error> {
        let session = Session::builder().client(execution_client()).build()?;
        for data_type in
            [DataType::U1, DataType::U2, DataType::U4, DataType::U8, DataType::U16, DataType::U32, DataType::U64]
        {
            let maximum = (u64::MAX >> (64 - data_type.bit_width())) as i64;
            let left = [0, maximum, maximum, 0, maximum];
            let right = [maximum, 0, maximum, 0, 1];
            assert_eq!(
                execute_saturating_sub(&session, [data_type; 2], &left, &right)?,
                [0, maximum, 0, 0, maximum - 1],
                "{data_type}",
            );
        }
        Ok(())
    }

    #[test]
    fn test_saturating_sub_operation_lower_promoted_data_type() -> Result<(), Error> {
        let session = Session::builder().client(execution_client()).build()?;
        assert_eq!(execute_saturating_sub(&session, [DataType::I8, DataType::U8], &[-128, 127], &[255])?, [-383, -128],);
        assert_eq!(execute_saturating_sub(&session, [DataType::I1, DataType::I8], &[-1, 0], &[1])?, [-2, -1]);
        assert_eq!(execute_saturating_sub(&session, [DataType::I1, DataType::I2], &[-1, 0], &[-1])?, [0, 1]);
        assert_eq!(execute_saturating_sub(&session, [DataType::I2, DataType::I4], &[-2, 1], &[-8])?, [6, 7]);
        Ok(())
    }

    #[test]
    fn test_saturating_sub_operation_lower_floating_point() -> Result<(), Error> {
        // Saturation is only defined for integers, so unchecked programs over other data types fail to lower.
        let mut builder = ProgramBuilder::new();
        let left = builder.add_input(ArrayType::new_static(DataType::F32, [2]));
        let right = builder.add_input(ArrayType::new_static(DataType::F32, [2]));
        let output = builder.add_variable(ArrayType::new_static(DataType::F32, [2]));
        builder.add_instruction_unchecked(Instruction::new(
            ArrayOperation::SaturatingSub(SaturatingSubOperation::new()),
            vec![left, right],
            vec![output],
            Vec::new(),
        ));
        let program = builder.build(vec![output], vec![Placeholder; 2], vec![Placeholder])?;
        assert!(matches!(
            unproject_plain_program(program).to_rendered_mlir("main", &ProgramLoweringOptions::new().without_pruning()),
            Err(Error::Lowering(LoweringError::UnsupportedDataType { data_type: DataType::F32, context }))
                if context == format!("`{SATURATING_SUB_OPERATION_NAME}` operation"),
        ));
        Ok(())
    }

    #[test]
    fn test_mul_operation_lower() -> Result<(), Error> {
        assert_eq!(
            lowered_binary_module(MulOperation::new(), [(DataType::F32, &[4]); 2])?,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>) -> tensor<4xf32> {
                    %0 = stablehlo.multiply %arg0, %arg1 : tensor<4xf32>
                    return %0 : tensor<4xf32>
                  }
                }
            "},
        );
        Ok(())
    }

    #[test]
    fn test_div_operation_lower() -> Result<(), Error> {
        assert_eq!(
            lowered_binary_module(DivOperation::new(), [(DataType::F32, &[4]); 2])?,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>) -> tensor<4xf32> {
                    %0 = stablehlo.divide %arg0, %arg1 : tensor<4xf32>
                    return %0 : tensor<4xf32>
                  }
                }
            "},
        );
        Ok(())
    }

    #[test]
    fn test_rem_operation_lower() -> Result<(), Error> {
        assert_eq!(
            lowered_binary_module(RemOperation::new(), [(DataType::F32, &[4]); 2])?,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>) -> tensor<4xf32> {
                    %0 = stablehlo.remainder %arg0, %arg1 : tensor<4xf32>
                    return %0 : tensor<4xf32>
                  }
                }
            "},
        );
        Ok(())
    }

    #[test]
    fn test_pow_operation_lower() -> Result<(), Error> {
        assert_eq!(
            lowered_binary_module(PowOperation::new(), [(DataType::F32, &[4]); 2])?,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>) -> tensor<4xf32> {
                    %0 = stablehlo.power %arg0, %arg1 : tensor<4xf32>
                    return %0 : tensor<4xf32>
                  }
                }
            "},
        );
        Ok(())
    }

    #[test]
    fn test_sqrt_operation_lower() -> Result<(), Error> {
        assert_eq!(
            lowered_unary_module(
                ArrayOperation::Sqrt(SqrtOperation::new().with_accuracy(Accuracy::Highest)),
                DataType::F32,
                vec![4]
            )?,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
                    %0 = stablehlo.sqrt %arg0 {result_accuracy = \
                        #stablehlo.result_accuracy<mode = #stablehlo.result_accuracy_mode<HIGHEST>>} : tensor<4xf32>
                    return %0 : tensor<4xf32>
                  }
                }
            "},
        );
        Ok(())
    }

    #[test]
    fn test_rsqrt_operation_lower() -> Result<(), Error> {
        let accuracy = Accuracy::Tolerance(Tolerance::new(0.0, 0.0, 2)?);
        assert_eq!(
            lowered_unary_module(
                ArrayOperation::Rsqrt(RsqrtOperation::new().with_accuracy(accuracy)),
                DataType::F32,
                vec![4]
            )?,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
                    %0 = stablehlo.rsqrt %arg0 {result_accuracy = \
                        #stablehlo.result_accuracy<ulps = 2, mode = #stablehlo.result_accuracy_mode<TOLERANCE>>} : tensor<4xf32>
                    return %0 : tensor<4xf32>
                  }
                }
            "},
        );
        Ok(())
    }

    #[test]
    fn test_normalize_arithmetic_inputs() -> Result<(), Error> {
        assert_eq!(
            lowered_binary_module(AddOperation::new(), [(DataType::I1, &[]), (DataType::I8, &[])])?,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<i1>, %arg1: tensor<i8>) -> tensor<i8> {
                    %0 = stablehlo.convert %arg0 : (tensor<i1>) -> tensor<i8>
                    %1 = stablehlo.negate %0 : tensor<i8>
                    %2 = stablehlo.add %1, %arg1 : tensor<i8>
                    return %2 : tensor<i8>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_normalize_arithmetic_inputs_signed_one_bit_promotion() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let signed = replicated_array(&session, &mesh, DataType::I1, &[2], &[1, 0]);
        let two = replicated_array(&session, &mesh, DataType::I8, &[], &[2]);

        // Implicit promotion interprets a signed set bit as -1 before doing wider arithmetic.
        assert_eq!(signed.add(&two)?.copy_to_host()?.elements::<i8>()?, [1, 2]);
        assert_eq!(signed.sub(&two)?.copy_to_host()?.elements::<i8>()?, [-3, -2]);
        assert_eq!(signed.mul(&two)?.copy_to_host()?.elements::<i8>()?, [-2, 0]);
        assert_eq!(signed.div(&two)?.copy_to_host()?.elements::<i8>()?, [0, 0]);
        assert_eq!(signed.rem(&two)?.copy_to_host()?.elements::<i8>()?, [-1, 0]);
        Ok(())
    }

    #[test]
    fn test_lower_arithmetic_output() -> Result<(), Error> {
        assert_eq!(
            lowered_binary_module(AddOperation::new(), [(DataType::I1, &[]); 2])?,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<i1>, %arg1: tensor<i1>) -> tensor<i1> {
                    %0 = stablehlo.convert %arg0 : (tensor<i1>) -> tensor<i8>
                    %1 = stablehlo.negate %0 : tensor<i8>
                    %2 = stablehlo.convert %arg1 : (tensor<i1>) -> tensor<i8>
                    %3 = stablehlo.negate %2 : tensor<i8>
                    %4 = stablehlo.add %1, %3 : tensor<i8>
                    %c = stablehlo.constant dense<1> : tensor<i8>
                    %5 = stablehlo.and %4, %c : tensor<i8>
                    %6 = stablehlo.convert %5 : (tensor<i8>) -> tensor<i1>
                    return %6 : tensor<i1>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_lower_arithmetic_output_one_bit() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);

        // The low bit wraps modulo two for both signed and unsigned results.
        for data_type in [DataType::I1, DataType::U1] {
            let left = replicated_array(&session, &mesh, data_type, &[4], &[0, 0, 1, 1]);
            let right = replicated_array(&session, &mesh, data_type, &[4], &[0, 1, 0, 1]);
            let one = replicated_array(&session, &mesh, data_type, &[], &[1]);
            let zero = replicated_array(&session, &mesh, data_type, &[], &[0]);
            assert_eq!(left.add(&right)?.copy_to_host_bytes()?, [0, 1, 1, 0], "{data_type}");
            assert_eq!(left.sub(&right)?.copy_to_host_bytes()?, [0, 1, 1, 0], "{data_type}");
            assert_eq!(left.mul(&right)?.copy_to_host_bytes()?, [0, 0, 0, 1], "{data_type}");
            assert_eq!(left.div(&one)?.copy_to_host_bytes()?, [0, 0, 1, 1], "{data_type}");
            assert_eq!(left.rem(&one)?.copy_to_host_bytes()?, [0, 0, 0, 0], "{data_type}");
            assert_eq!(left.div(&zero)?.copy_to_host_bytes()?, [1, 1, 1, 1], "{data_type}");
            assert_eq!(left.rem(&zero)?.copy_to_host_bytes()?, [0, 0, 1, 1], "{data_type}");
        }
        Ok(())
    }
}
