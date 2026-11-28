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
        lowering_context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let [left, right] = normalize_arithmetic_inputs(lowering_context, input_values, input_types, output_types)?;
        let result =
            lowering_context
                .block()
                .append_operation(stable_hlo::add(left, right, lowering_context.location())?)?;
        Ok(vec![lower_arithmetic_output(lowering_context, result.result(0).unwrap().as_ref(), &output_types[0])?])
    }
}

impl LowerableOperation for SubOperation<ArrayType> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        lowering_context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let [left, right] = normalize_arithmetic_inputs(lowering_context, input_values, input_types, output_types)?;
        let result = lowering_context.block().append_operation(stable_hlo::subtract(
            left,
            right,
            lowering_context.location(),
        )?)?;
        Ok(vec![lower_arithmetic_output(lowering_context, result.result(0).unwrap().as_ref(), &output_types[0])?])
    }
}

impl LowerableOperation for SaturatingSubOperation<ArrayType> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        lowering_context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let [left, right] = normalize_arithmetic_inputs(lowering_context, input_values, input_types, output_types)?;
        let data_type = output_types[0].data_type();
        if data_type.is_unsigned() {
            // Clamping the subtrahend first avoids unsigned wraparound, including for U64.
            let right = lowering_context.block().append_operation(stable_hlo::minimum(
                left,
                right,
                lowering_context.location(),
            )?)?;
            let difference = lowering_context.block().append_operation(stable_hlo::subtract(
                left,
                right.result(0).unwrap().as_ref(),
                lowering_context.location(),
            )?)?;
            return Ok(vec![lower_arithmetic_output(
                lowering_context,
                difference.result(0).unwrap().as_ref(),
                &output_types[0],
            )?]);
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
        let scalar_type =
            ArrayType::scalar(carrier_data_type).lower(lowering_context.mlir_context(), lowering_context.location())?;
        let constants = [minimum, maximum, 0]
            .into_iter()
            .map(|value| {
                let elements =
                    carrier_data_type.lower_i64_splat_attribute(scalar_type, value, lowering_context.mlir_context())?;
                let constant = lowering_context
                    .block()
                    .append_operation(stable_hlo::constant(elements, lowering_context.location())?)?;
                // Broadcasting against a normalized input retains its runtime extents for bounded dynamic arrays.
                Ok(normalize_binary_elementwise_inputs(
                    &[constant.result(0).unwrap().as_ref(), left],
                    std::slice::from_ref(&carrier_type),
                    &mut lowering_context.block(),
                    lowering_context.mlir_context(),
                    lowering_context.location(),
                )?[0])
            })
            .collect::<Result<Vec<_>, Error>>()?;
        let [minimum, maximum, zero] = constants.as_slice() else { unreachable!() };

        // Clamp the minuend to [MIN + max(right, 0), MAX + min(right, 0)] before subtracting. Each bound addition
        // stays in range, and the final difference cannot overflow. This also avoids assumptions about intermediate
        // wrapping in native sub-byte arithmetic, while I64 needs no wider representation.
        let positive = lowering_context.block().append_operation(stable_hlo::maximum(
            right,
            *zero,
            lowering_context.location(),
        )?)?;
        let negative = lowering_context.block().append_operation(stable_hlo::minimum(
            right,
            *zero,
            lowering_context.location(),
        )?)?;
        let lower = lowering_context.block().append_operation(stable_hlo::add(
            *minimum,
            positive.result(0).unwrap().as_ref(),
            lowering_context.location(),
        )?)?;
        let upper = lowering_context.block().append_operation(stable_hlo::add(
            *maximum,
            negative.result(0).unwrap().as_ref(),
            lowering_context.location(),
        )?)?;
        let clamped = lowering_context.block().append_operation(stable_hlo::clamp(
            lower.result(0).unwrap().as_ref(),
            left,
            upper.result(0).unwrap().as_ref(),
            lowering_context.location(),
        )?)?;
        let difference = lowering_context.block().append_operation(stable_hlo::subtract(
            clamped.result(0).unwrap().as_ref(),
            right,
            lowering_context.location(),
        )?)?;
        Ok(vec![lower_arithmetic_output(lowering_context, difference.result(0).unwrap().as_ref(), &output_types[0])?])
    }
}

impl LowerableOperation for MulOperation<ArrayType> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        lowering_context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let [left, right] = normalize_arithmetic_inputs(lowering_context, input_values, input_types, output_types)?;
        let result = lowering_context.block().append_operation(stable_hlo::multiply(
            left,
            right,
            lowering_context.location(),
        )?)?;
        Ok(vec![lower_arithmetic_output(lowering_context, result.result(0).unwrap().as_ref(), &output_types[0])?])
    }
}

impl LowerableOperation for DivOperation<ArrayType> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        lowering_context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let [left, right] = normalize_arithmetic_inputs(lowering_context, input_values, input_types, output_types)?;
        let result =
            lowering_context
                .block()
                .append_operation(stable_hlo::divide(left, right, lowering_context.location())?)?;
        Ok(vec![lower_arithmetic_output(lowering_context, result.result(0).unwrap().as_ref(), &output_types[0])?])
    }
}

impl LowerableOperation for NegOperation<ArrayType> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        lowering_context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let _ = input_types;
        if matches!(output_types[0].data_type(), DataType::I1 | DataType::U1) {
            return Ok(vec![input_values[0]]);
        }
        let result = lowering_context
            .block()
            .append_operation(stable_hlo::negate(input_values[0], lowering_context.location())?)?;
        Ok(vec![result.result(0).unwrap().as_ref()])
    }
}

impl LowerableOperation for SqrtOperation<ArrayType> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        lowering_context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let _ = (input_types, output_types);
        let result = lowering_context.block().append_operation(stable_hlo::sqrt(
            input_values[0],
            self.accuracy().lower(),
            lowering_context.location(),
        )?)?;
        Ok(vec![result.result(0).unwrap().as_ref()])
    }
}

impl LowerableOperation for RsqrtOperation<ArrayType> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        lowering_context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let _ = (input_types, output_types);
        let result = lowering_context.block().append_operation(stable_hlo::rsqrt(
            input_values[0],
            self.accuracy().lower(),
            lowering_context.location(),
        )?)?;
        Ok(vec![result.result(0).unwrap().as_ref()])
    }
}

impl LowerableOperation for PowOperation<ArrayType> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        lowering_context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let _ = input_types;
        let [left, right] = normalize_binary_elementwise_inputs(
            input_values,
            output_types,
            &mut lowering_context.block(),
            lowering_context.mlir_context(),
            lowering_context.location(),
        )?;
        let result =
            lowering_context
                .block()
                .append_operation(stable_hlo::power(left, right, lowering_context.location())?)?;
        Ok(vec![result.result(0).unwrap().as_ref()])
    }
}

impl LowerableOperation for SignOperation<ArrayType> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        lowering_context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let _ = input_types;
        if matches!(output_types[0].data_type(), DataType::I1 | DataType::U1) {
            return Ok(vec![input_values[0]]);
        }
        let result = lowering_context
            .block()
            .append_operation(stable_hlo::sign(input_values[0], lowering_context.location())?)?;
        Ok(vec![result.result(0).unwrap().as_ref()])
    }
}

impl LowerableOperation for RemOperation<ArrayType> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        lowering_context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let [left, right] = normalize_arithmetic_inputs(lowering_context, input_values, input_types, output_types)?;
        let result = lowering_context.block().append_operation(stable_hlo::remainder(
            left,
            right,
            lowering_context.location(),
        )?)?;
        Ok(vec![lower_arithmetic_output(lowering_context, result.result(0).unwrap().as_ref(), &output_types[0])?])
    }
}

impl LowerableOperation for AbsOperation<ArrayType> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        lowering_context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let _ = (input_types, output_types);
        let result = lowering_context
            .block()
            .append_operation(stable_hlo::abs(input_values[0], lowering_context.location())?)?;
        Ok(vec![result.result(0).unwrap().as_ref()])
    }
}

/// Recovers signed one-bit values before promotion and computes one-bit arithmetic in a byte carrier.
fn normalize_arithmetic_inputs<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
    lowering_context: &mut LoweringContext<'b, 'c, 't, O>,
    input_values: &[ValueRef<'b, 'c, 't>],
    input_types: &[ArrayType],
    output_types: &[ArrayType],
) -> Result<[ValueRef<'b, 'c, 't>; 2], Error> {
    check_count!("input", input_values, 2, ProgramError);
    check_count!("output", output_types, 1, ProgramError);
    let mut inputs = [input_values[0], input_values[1]];
    for (input, input_type) in inputs.iter_mut().zip(input_types) {
        if input_type.data_type() == DataType::I1 {
            *input = input.widen_i1_to_i8(&mut lowering_context.block(), lowering_context.location())?;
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
        &mut lowering_context.block(),
        lowering_context.mlir_context(),
        lowering_context.location(),
    )
}

/// Restores wrapping one-bit arithmetic by retaining the low bit before converting to the predicate carrier.
fn lower_arithmetic_output<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
    lowering_context: &mut LoweringContext<'b, 'c, 't, O>,
    output: ValueRef<'b, 'c, 't>,
    output_type: &ArrayType,
) -> Result<ValueRef<'b, 'c, 't>, Error> {
    if !matches!(output_type.data_type(), DataType::I1 | DataType::U1) {
        return Ok(output);
    }
    // A direct conversion from an integer to a predicate tests nonzero, which would incorrectly turn an even sum into
    // one.
    let tensor_type = output.r#type()?.cast::<TensorTypeRef>().unwrap();
    let scalar_type = lowering_context.mlir_context().tensor_type(
        tensor_type.element_type()?,
        &[],
        None,
        lowering_context.location(),
    )?;
    let data_type = if output_type.data_type() == DataType::I1 { DataType::I8 } else { DataType::U8 };
    let one = data_type.lower_i64_splat_attribute(scalar_type, 1, lowering_context.mlir_context())?;
    let one = lowering_context.block().append_operation(stable_hlo::constant(one, lowering_context.location())?)?;
    let one = normalize_binary_elementwise_inputs(
        &[one.result(0).unwrap().as_ref(), output],
        &[output_type.clone().with_data_type(data_type)],
        &mut lowering_context.block(),
        lowering_context.mlir_context(),
        lowering_context.location(),
    )?[0];
    let masked =
        lowering_context
            .block()
            .append_operation(stable_hlo::and(output, one, lowering_context.location())?)?;
    let narrowed = lowering_context.block().append_operation(stable_hlo::convert(
        masked.result(0).unwrap().as_ref(),
        output_type.lower(lowering_context.mlir_context(), lowering_context.location())?,
        lowering_context.location(),
    )?)?;
    Ok(narrowed.result(0).unwrap().as_ref())
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use indoc::indoc;
    use num_complex::Complex;
    use pretty_assertions::assert_eq;
    use ryft_core::{
        Abs, Add, ArrayOperation, ConvertElementTypeOperation, Div, Instruction, Mul, Neg, Placeholder, Rem, Sign, Sub,
        differentiate_at,
    };
    use ryft_pjrt::{BufferType, Client, ExecutionDeviceInputs, ExecutionInput, Program as PjrtProgram};

    use crate::lowering::programs::{ProgramLoweringExtension, ProgramLoweringOptions};
    use crate::lowering::tests::{ProgramBuilder, lowered_unary_module, unproject_plain_program};
    use crate::sessions::tests::domain_mesh;
    use crate::tests::{
        execution_client, replicated_array, test_compilation_options, values_from_bytes, values_to_bytes,
    };
    use crate::{ArrayConstant, Session};

    use super::*;

    /// Lowers one binary operation over two inputs of `data_type` and shape `[4]` to a rendered StableHLO module.
    fn lowered_binary_module(operation: ArrayOperation<ArrayConstant>, data_type: DataType) -> String {
        let mut builder = ProgramBuilder::new();
        let left = builder.add_input(ArrayType::new_static(data_type, [4]));
        let right = builder.add_input(ArrayType::new_static(data_type, [4]));
        let output = builder.add_instruction(operation, Vec::new(), vec![left, right], None).unwrap()[0];
        let program = builder
            .build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(vec![output], vec![Placeholder; 2], vec![Placeholder])
            .unwrap();
        unproject_plain_program(program)
            .to_rendered_mlir("main", &ProgramLoweringOptions::new().without_pruning())
            .unwrap()
    }

    /// Executes subtraction after converting to `data_types`, using I64 boundary values to keep sub-byte integer
    /// transport out of the oracle. Unsigned U64 values above I64::MAX use the I64 encoding with the same bits.
    fn execute_saturating_sub(
        client: &'static Client<'static>,
        data_types: [DataType; 2],
        left: &[i64],
        right: &[i64],
        scalar_right: bool,
    ) -> Vec<i64> {
        let mut builder = ProgramBuilder::new();
        let left_input = builder.add_input(ArrayType::new_static(DataType::I64, [left.len()]));
        let right_input = builder.add_input(if scalar_right {
            ArrayType::scalar(DataType::I64)
        } else {
            ArrayType::new_static(DataType::I64, [right.len()])
        });
        let left_value = builder
            .add_instruction(ConvertElementTypeOperation::new(data_types[0], false), Vec::new(), vec![left_input], None)
            .unwrap()[0];
        let right_value = builder
            .add_instruction(
                ConvertElementTypeOperation::new(data_types[1], false),
                Vec::new(),
                vec![right_input],
                None,
            )
            .unwrap()[0];
        let difference = builder
            .add_instruction(SaturatingSubOperation::new(), Vec::new(), vec![left_value, right_value], None)
            .unwrap()[0];
        let output = builder
            .add_instruction(ConvertElementTypeOperation::new(DataType::I64, false), Vec::new(), vec![difference], None)
            .unwrap()[0];
        let program = builder
            .build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(vec![output], vec![Placeholder; 2], vec![Placeholder])
            .unwrap();
        let module = unproject_plain_program(program)
            .to_rendered_mlir("main", &ProgramLoweringOptions::new().without_pruning())
            .unwrap();
        let executable = client
            .compile(&PjrtProgram::Mlir { bytecode: module.into_bytes() }, &test_compilation_options(client, Some(1)))
            .unwrap();
        let device = executable.addressable_devices().unwrap().remove(0);
        let left = client
            .buffer(values_to_bytes(left).as_slice(), BufferType::I64, [left.len() as u64], None, device.clone(), None)
            .unwrap();
        let right_dimensions = if scalar_right { vec![] } else { vec![right.len() as u64] };
        let right = client
            .buffer(values_to_bytes(right).as_slice(), BufferType::I64, &right_dimensions, None, device, None)
            .unwrap();
        let inputs = [
            ExecutionInput { buffer: Arc::new(left), donatable: false },
            ExecutionInput { buffer: Arc::new(right), donatable: false },
        ];
        let mut outputs = executable
            .execute(
                vec![ExecutionDeviceInputs { inputs: &inputs, ..Default::default() }],
                Vec::new(),
                0,
                None,
                Some(file!()),
                None,
                None,
                &[],
            )
            .unwrap()
            .block_until_ready()
            .unwrap()
            .remove(0);
        let bytes = outputs.outputs.remove(0).copy_to_host(None).unwrap().r#await().unwrap();
        values_from_bytes(bytes.as_slice())
    }

    #[test]
    fn test_add_operation_lower() {
        assert_eq!(
            lowered_binary_module(ArrayOperation::Add(AddOperation::new()), DataType::F32),
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>) -> tensor<4xf32> {
                    %0 = stablehlo.add %arg0, %arg1 : tensor<4xf32>
                    return %0 : tensor<4xf32>
                  }
                }
            "},
        );
    }

    #[test]
    fn test_sub_operation_lower() {
        assert_eq!(
            lowered_binary_module(ArrayOperation::Sub(SubOperation::new()), DataType::F32),
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>) -> tensor<4xf32> {
                    %0 = stablehlo.subtract %arg0, %arg1 : tensor<4xf32>
                    return %0 : tensor<4xf32>
                  }
                }
            "},
        );
    }

    #[test]
    fn test_saturating_sub_operation_lower() {
        let mut builder = ProgramBuilder::new();
        let left = builder.add_input(ArrayType::new_static(DataType::U8, [2]));
        let right = builder.add_input(ArrayType::scalar(DataType::U8));
        let output =
            builder.add_instruction(SaturatingSubOperation::new(), Vec::new(), vec![left, right], None).unwrap()[0];
        let program = builder
            .build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(vec![output], vec![Placeholder; 2], vec![Placeholder])
            .unwrap();
        assert_eq!(
            unproject_plain_program(program)
                .to_rendered_mlir("main", &ProgramLoweringOptions::new().without_pruning())
                .unwrap(),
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
    }

    #[test]
    fn test_saturating_sub_operation_lower_signed_limits() {
        let client = execution_client();
        for data_type in
            [DataType::I1, DataType::I2, DataType::I4, DataType::I8, DataType::I16, DataType::I32, DataType::I64]
        {
            let width = data_type.bit_width();
            let minimum = i64::MIN >> (64 - width);
            let maximum = i64::MAX >> (64 - width);
            let left = [minimum, maximum, minimum, maximum, 0, minimum, 0];
            let right = [maximum, minimum, minimum, maximum, minimum, 0, maximum];
            let expected = [minimum, maximum, 0, 0, maximum, minimum, -maximum];
            assert_eq!(execute_saturating_sub(client, [data_type; 2], &left, &right, false), expected, "{data_type}");
        }
    }

    #[test]
    fn test_saturating_sub_operation_lower_unsigned_limits() {
        let client = execution_client();
        for data_type in
            [DataType::U1, DataType::U2, DataType::U4, DataType::U8, DataType::U16, DataType::U32, DataType::U64]
        {
            let maximum = (u64::MAX >> (64 - data_type.bit_width())) as i64;
            let left = [0, maximum, maximum, 0];
            let right = [maximum, 0, maximum, 0];
            assert_eq!(
                execute_saturating_sub(client, [data_type; 2], &left, &right, false),
                [0, maximum, 0, 0],
                "{data_type}",
            );
            assert_eq!(
                execute_saturating_sub(client, [data_type; 2], &[0, maximum], &[1], true),
                [0, (maximum as u64).wrapping_sub(1) as i64],
                "{data_type}",
            );
        }
    }

    #[test]
    fn test_saturating_sub_operation_lower_promoted_data_type() {
        let client = execution_client();
        assert_eq!(
            execute_saturating_sub(client, [DataType::I8, DataType::U8], &[-128, 127], &[255], true),
            [-383, -128],
        );
        assert_eq!(execute_saturating_sub(client, [DataType::I1, DataType::I8], &[-1, 0], &[-128], true), [127, 127],);
        assert_eq!(execute_saturating_sub(client, [DataType::I1, DataType::I2], &[-1, 0], &[-2], true), [1, 1]);
        assert_eq!(execute_saturating_sub(client, [DataType::I2, DataType::I4], &[-2, 1], &[-8], true), [6, 7]);
    }

    #[test]
    fn test_saturating_sub_operation_lower_floating_point() {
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
        let program = builder
            .build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(vec![output], vec![Placeholder; 2], vec![Placeholder])
            .unwrap();
        assert!(matches!(
            unproject_plain_program(program).to_rendered_mlir("main", &ProgramLoweringOptions::new().without_pruning()),
            Err(Error::Lowering(LoweringError::UnsupportedDataType { data_type: DataType::F32, context }))
                if context == "`saturating_sub` operation",
        ));
    }

    #[test]
    fn test_mul_operation_lower() {
        assert_eq!(
            lowered_binary_module(ArrayOperation::Mul(MulOperation::new()), DataType::F32),
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>) -> tensor<4xf32> {
                    %0 = stablehlo.multiply %arg0, %arg1 : tensor<4xf32>
                    return %0 : tensor<4xf32>
                  }
                }
            "},
        );
    }

    #[test]
    fn test_div_operation_lower() {
        assert_eq!(
            lowered_binary_module(ArrayOperation::Div(DivOperation::new()), DataType::F32),
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>) -> tensor<4xf32> {
                    %0 = stablehlo.divide %arg0, %arg1 : tensor<4xf32>
                    return %0 : tensor<4xf32>
                  }
                }
            "},
        );
    }

    #[test]
    fn test_neg_operation_lower() {
        assert_eq!(
            lowered_unary_module(ArrayOperation::Neg(NegOperation::new()), DataType::F32, vec![4]).unwrap(),
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
                    %0 = stablehlo.negate %arg0 : tensor<4xf32>
                    return %0 : tensor<4xf32>
                  }
                }
            "},
        );
    }

    #[test]
    fn test_sqrt_operation_lower() {
        assert_eq!(
            lowered_unary_module(ArrayOperation::Sqrt(SqrtOperation::new()), DataType::F32, vec![4]).unwrap(),
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
                    %0 = stablehlo.sqrt %arg0 : tensor<4xf32>
                    return %0 : tensor<4xf32>
                  }
                }
            "},
        );
    }

    #[test]
    fn test_rsqrt_operation_lower() {
        assert_eq!(
            lowered_unary_module(ArrayOperation::Rsqrt(RsqrtOperation::new()), DataType::F32, vec![4]).unwrap(),
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
                    %0 = stablehlo.rsqrt %arg0 : tensor<4xf32>
                    return %0 : tensor<4xf32>
                  }
                }
            "},
        );
    }

    #[test]
    fn test_pow_operation_lower() {
        assert_eq!(
            lowered_binary_module(ArrayOperation::Pow(PowOperation::new()), DataType::F32),
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>) -> tensor<4xf32> {
                    %0 = stablehlo.power %arg0, %arg1 : tensor<4xf32>
                    return %0 : tensor<4xf32>
                  }
                }
            "},
        );
    }

    #[test]
    fn test_sign_operation_lower() {
        assert_eq!(
            lowered_unary_module(ArrayOperation::Sign(SignOperation::new()), DataType::F32, vec![4]).unwrap(),
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
                    %0 = stablehlo.sign %arg0 : tensor<4xf32>
                    return %0 : tensor<4xf32>
                  }
                }
            "},
        );
    }

    #[test]
    fn test_rem_operation_lower() {
        assert_eq!(
            lowered_binary_module(ArrayOperation::Rem(RemOperation::new()), DataType::I32),
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<4xi32>, %arg1: tensor<4xi32>) -> tensor<4xi32> {
                    %0 = stablehlo.remainder %arg0, %arg1 : tensor<4xi32>
                    return %0 : tensor<4xi32>
                  }
                }
            "},
        );
    }

    #[test]
    fn test_abs_operation_lower() {
        assert_eq!(
            lowered_unary_module(ArrayOperation::Abs(AbsOperation::new()), DataType::F32, vec![4]).unwrap(),
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
                    %0 = stablehlo.abs %arg0 : tensor<4xf32>
                    return %0 : tensor<4xf32>
                  }
                }
            "},
        );
    }

    #[test]
    fn test_abs_operation_lower_differentiation_at_zero() {
        let client = execution_client();
        let session = Session::builder().client(client).build().unwrap();
        let mesh = domain_mesh(client, "x", 1);

        // The JVP of `abs` uses its explicit origin convention after XLA compiles the comparison and selection that
        // define it, rather than exposing the NaN of the undefined `0 / 0` formula. The real rule picks the right
        // derivative.
        let primal = replicated_array(&session, &mesh, DataType::F32, &[], &values_to_bytes(&[0f32]));
        let tangent = replicated_array(&session, &mesh, DataType::F32, &[], &values_to_bytes(&[3f32]));
        let (value, tangent) = differentiate_at(primal).jvp(tangent, |input| input.abs()).unwrap();
        assert_eq!(value.copy_to_host().unwrap().elements::<f32>().unwrap(), [0f32]);
        assert_eq!(tangent.copy_to_host().unwrap().elements::<f32>().unwrap(), [3f32]);

        // The complex rule yields a zero tangent at the origin.
        let primal =
            replicated_array(&session, &mesh, DataType::C64, &[], &values_to_bytes(&[Complex::new(0f32, 0.0)]));
        let tangent =
            replicated_array(&session, &mesh, DataType::C64, &[], &values_to_bytes(&[Complex::new(1f32, 2.0)]));
        let (value, tangent) = differentiate_at(primal).jvp(tangent, |input| input.abs()).unwrap();
        assert_eq!(value.copy_to_host().unwrap().elements::<f32>().unwrap(), [0f32]);
        assert_eq!(tangent.copy_to_host().unwrap().elements::<f32>().unwrap(), [0f32]);
    }

    #[test]
    fn test_normalize_arithmetic_inputs() {
        let mut builder = ProgramBuilder::new();
        let left = builder.add_input(ArrayType::scalar(DataType::I1));
        let right = builder.add_input(ArrayType::scalar(DataType::I8));
        let output = builder.add_instruction(AddOperation::new(), Vec::new(), vec![left, right], None).unwrap()[0];
        let program = builder
            .build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(vec![output], vec![Placeholder; 2], vec![Placeholder])
            .unwrap();
        assert_eq!(
            unproject_plain_program(program)
                .to_rendered_mlir("main", &ProgramLoweringOptions::new().without_pruning())
                .unwrap(),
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
    }

    #[test]
    fn test_normalize_arithmetic_inputs_signed_one_bit_promotion() {
        let client = execution_client();
        let session = Session::builder().client(client).build().unwrap();
        let mesh = domain_mesh(client, "x", 1);
        let signed = replicated_array(&session, &mesh, DataType::I1, &[2], &[1, 0]);
        let two = replicated_array(&session, &mesh, DataType::I8, &[], &[2]);

        // Implicit promotion interprets a signed set bit as -1 before doing wider arithmetic.
        assert_eq!(signed.add(&two).unwrap().copy_to_host().unwrap().elements::<i8>().unwrap(), [1, 2]);
        assert_eq!(signed.sub(&two).unwrap().copy_to_host().unwrap().elements::<i8>().unwrap(), [-3, -2]);
        assert_eq!(signed.mul(&two).unwrap().copy_to_host().unwrap().elements::<i8>().unwrap(), [-2, 0]);
        assert_eq!(signed.div(&two).unwrap().copy_to_host().unwrap().elements::<i8>().unwrap(), [0, 0]);
        assert_eq!(signed.rem(&two).unwrap().copy_to_host().unwrap().elements::<i8>().unwrap(), [-1, 0]);
    }

    #[test]
    fn test_lower_arithmetic_output() {
        let mut builder = ProgramBuilder::new();
        let input = builder.add_input(ArrayType::scalar(DataType::I1));
        let output = builder.add_instruction(AddOperation::new(), Vec::new(), vec![input, input], None).unwrap()[0];
        let program = builder
            .build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(vec![output], vec![Placeholder], vec![Placeholder])
            .unwrap();
        assert_eq!(
            unproject_plain_program(program)
                .to_rendered_mlir("main", &ProgramLoweringOptions::new().without_pruning())
                .unwrap(),
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<i1>) -> tensor<i1> {
                    %0 = stablehlo.convert %arg0 : (tensor<i1>) -> tensor<i8>
                    %1 = stablehlo.negate %0 : tensor<i8>
                    %2 = stablehlo.convert %arg0 : (tensor<i1>) -> tensor<i8>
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
    }

    #[test]
    fn test_lower_arithmetic_output_one_bit() {
        let client = execution_client();
        let session = Session::builder().client(client).build().unwrap();
        let mesh = domain_mesh(client, "x", 1);
        let cpu = client.platform_name().unwrap().eq_ignore_ascii_case("cpu");

        // One-bit arithmetic wraps modulo two, whereas StableHLO predicate addition would perform Boolean OR. Negation
        // and the signed sign are the identity on a single bit.
        for data_type in [DataType::I1, DataType::U1] {
            let left = replicated_array(&session, &mesh, data_type, &[4], &[0, 0, 1, 1]);
            let right = replicated_array(&session, &mesh, data_type, &[4], &[0, 1, 0, 1]);
            let one = replicated_array(&session, &mesh, data_type, &[], &[1]);
            let zero = replicated_array(&session, &mesh, data_type, &[], &[0]);
            assert_eq!(left.add(&right).unwrap().copy_to_host_bytes().unwrap(), [0, 1, 1, 0], "{data_type}");
            assert_eq!(left.sub(&right).unwrap().copy_to_host_bytes().unwrap(), [0, 1, 1, 0], "{data_type}");
            assert_eq!(left.mul(&right).unwrap().copy_to_host_bytes().unwrap(), [0, 0, 0, 1], "{data_type}");
            assert_eq!(left.neg().unwrap().copy_to_host_bytes().unwrap(), [0, 0, 1, 1], "{data_type}");
            if data_type == DataType::I1 {
                assert_eq!(left.sign().unwrap().copy_to_host_bytes().unwrap(), [0, 0, 1, 1]);
            }
            assert_eq!(left.div(&one).unwrap().copy_to_host_bytes().unwrap(), [0, 0, 1, 1], "{data_type}");
            assert_eq!(left.rem(&one).unwrap().copy_to_host_bytes().unwrap(), [0, 0, 0, 0], "{data_type}");
            // Division by zero produces a backend-defined value. The CPU sentinel narrows to the single set bit.
            if cpu {
                assert_eq!(left.div(&zero).unwrap().copy_to_host_bytes().unwrap(), [1, 1, 1, 1], "{data_type}");
                assert_eq!(left.rem(&zero).unwrap().copy_to_host_bytes().unwrap(), [0, 0, 1, 1], "{data_type}");
            }
        }
    }
}
