use ryft_core::macros::check_count;
use ryft_core::{ArrayType, CompareOperation, ComparisonDirection, DataType, ProgramError};
use ryft_mlir::dialects::stable_hlo;
use ryft_mlir::{Block, BlockRef, LocationRef, Operation as MlirOperation, Value as MlirValue, ValueRef};

use crate::operations::{lower_promoted_inputs, normalize_binary_elementwise_inputs};
use crate::{Error, LowerableOperation, LoweringContext, ProgramLoweringOperation, Type};

/// Provides lowering support for [`ComparisonDirection`]s to StableHLO.
pub trait ComparisonDirectionLoweringExtension {
    /// Lowers this direction to the StableHLO comparison direction with the same meaning.
    fn lower(self) -> stable_hlo::ComparisonDirection;

    /// Lowers one comparison of two values in this direction to a single `stablehlo.compare`. This serves
    /// [`CompareOperation`] lowerings, scalar dimension comparisons, and the comparisons inside of combiner and
    /// comparator bodies. Both inputs must already share one tensor type, because this function neither promotes nor
    /// broadcasts them, and the output has their shape with a Boolean element type. The comparison type (i.e., `FLOAT`,
    /// `SIGNED`, or `UNSIGNED`) follows the element type of the left-hand side input, as
    /// [`stable_hlo::ComparisonType::for_type`] describes.
    fn lower_comparison<'b, 'c: 'b, 't: 'c>(
        self,
        left: ValueRef<'b, 'c, 't>,
        right: ValueRef<'b, 'c, 't>,
        block: &mut BlockRef<'b, 'c, 't>,
        location: LocationRef<'c, 't>,
    ) -> Result<ValueRef<'b, 'c, 't>, Error>;
}

impl ComparisonDirectionLoweringExtension for ComparisonDirection {
    fn lower(self) -> stable_hlo::ComparisonDirection {
        match self {
            ComparisonDirection::Equal => stable_hlo::ComparisonDirection::Equal,
            ComparisonDirection::NotEqual => stable_hlo::ComparisonDirection::NotEqual,
            ComparisonDirection::LessThan => stable_hlo::ComparisonDirection::LessThan,
            ComparisonDirection::LessThanOrEqual => stable_hlo::ComparisonDirection::LessThanOrEqual,
            ComparisonDirection::GreaterThan => stable_hlo::ComparisonDirection::GreaterThan,
            ComparisonDirection::GreaterThanOrEqual => stable_hlo::ComparisonDirection::GreaterThanOrEqual,
        }
    }

    fn lower_comparison<'b, 'c: 'b, 't: 'c>(
        self,
        left: ValueRef<'b, 'c, 't>,
        right: ValueRef<'b, 'c, 't>,
        block: &mut BlockRef<'b, 'c, 't>,
        location: LocationRef<'c, 't>,
    ) -> Result<ValueRef<'b, 'c, 't>, Error> {
        let direction = self.lower();
        let left_type = left.r#type()?;
        let comparison_type = stable_hlo::ComparisonType::for_type(left_type)?;
        let result = block.append_operation(stable_hlo::compare(left, right, direction, comparison_type, location)?)?;
        Ok(result.result(0)?.as_ref())
    }
}

impl LowerableOperation for CompareOperation<ArrayType> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        check_count!("input", input_values, 2, ProgramError);
        let mut operand_type = comparison_operand_type(input_types, output_types)?;

        // StableHLO treats `i1` as a predicate, even when its logical data type is signed, so two `I1` inputs compare
        // in a signed byte carrier. Promotion recovers each signed set bit and rounds an integer once to a promoted
        // floating-point type.
        if operand_type.data_type() == DataType::I1 {
            operand_type = operand_type.with_data_type(DataType::I8);
        }

        let inputs = [input_values[0], input_values[1]];
        let inputs = lower_promoted_inputs(context, inputs, input_types, operand_type.data_type())?;
        let [left, right] = normalize_binary_elementwise_inputs(
            &inputs,
            input_types,
            &[operand_type],
            &mut context.block(),
            context.mlir_context(),
            context.location(),
        )?;
        let value = self.direction().lower_comparison(left, right, &mut context.block(), context.location())?;

        Ok(vec![value])
    }
}

impl LowerableOperation for CompareOperation<Type> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[Type],
        output_types: &[Type],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let _ = (input_types, output_types);
        let location = context.location();
        let block = &mut context.block();
        let [left, right] = input_values else {
            return Err(ProgramError::InvalidInputCount { expected: 2, actual: input_values.len() }.into());
        };

        // Dimension atoms already lower to scalar `i64` SSA values, so the ordinary comparison lowering can
        // consume them directly without a data gateway or host-side shape reconstruction.
        Ok(vec![self.direction().lower_comparison(*left, *right, block, location)?])
    }
}

/// Returns the promoted numeric operand descriptor for one comparison output descriptor.
fn comparison_operand_type(input_types: &[ArrayType], output_types: &[ArrayType]) -> Result<ArrayType, Error> {
    check_count!("input", input_types, 2, ProgramError);
    check_count!("output", output_types, 1, ProgramError);
    let data_type = DataType::promoted(&[input_types[0].data_type(), input_types[1].data_type()])?;
    Ok(output_types[0].clone().with_data_type(data_type))
}

#[cfg(test)]
mod tests {
    use indoc::indoc;
    use num_complex::Complex;
    use pretty_assertions::assert_eq;

    use ryft_core::{
        Compare, DataTypeError, DimensionBounds, DimensionFromScalarOperation, DimensionVariable, Error as CoreError,
        Placeholder, ProgramBuilder,
    };
    use ryft_mlir::{Context as MlirContext, Location};

    use crate::lowering::tests::test_vector_type;
    use crate::sessions::tests::domain_mesh;
    use crate::tests::{execution_client, replicated_array, values_to_bytes};
    use crate::{
        ArrayTypeLoweringExtension, Constant, Operation, ProgramLoweringExtension, ProgramLoweringOptions, Session,
    };

    use super::*;

    #[test]
    fn test_comparison_direction_lower() {
        for (direction, expected) in [
            (ComparisonDirection::Equal, stable_hlo::ComparisonDirection::Equal),
            (ComparisonDirection::NotEqual, stable_hlo::ComparisonDirection::NotEqual),
            (ComparisonDirection::LessThan, stable_hlo::ComparisonDirection::LessThan),
            (ComparisonDirection::LessThanOrEqual, stable_hlo::ComparisonDirection::LessThanOrEqual),
            (ComparisonDirection::GreaterThan, stable_hlo::ComparisonDirection::GreaterThan),
            (ComparisonDirection::GreaterThanOrEqual, stable_hlo::ComparisonDirection::GreaterThanOrEqual),
        ] {
            assert_eq!(direction.lower(), expected);
        }
    }

    #[test]
    fn test_comparison_direction_lower_comparison() -> Result<(), Error> {
        // The comparison type follows the element type of the inputs.
        let context = MlirContext::new();
        let location = context.unknown_location();
        let block = context.block(&[
            (test_vector_type(2).lower(&context, location)?, location),
            (ArrayType::new_static(DataType::I32, [2]).lower(&context, location)?, location),
            (ArrayType::new_static(DataType::U32, [2]).lower(&context, location)?, location),
        ]);
        let inputs = (0..3).map(|index| Ok(block.argument(index)?.as_ref())).collect::<Result<Vec<_>, Error>>()?;
        let mut block_ref = block.as_ref();
        let location = location.as_ref();
        let outputs = [ComparisonDirection::LessThan, ComparisonDirection::Equal, ComparisonDirection::GreaterThan]
            .into_iter()
            .zip(inputs)
            .map(|(direction, input)| direction.lower_comparison(input, input, &mut block_ref, location))
            .collect::<Result<Vec<_>, Error>>()?;
        let operations = block.operations()?.collect::<Result<Vec<_>, _>>()?;
        let results = operations
            .iter()
            .map(|operation| Ok(operation.result(0)?.as_ref()))
            .collect::<Result<Vec<_>, Error>>()?;
        assert_eq!(outputs, results);
        assert_eq!(
            operations.iter().map(ToString::to_string).collect::<Vec<_>>(),
            vec![
                "%0 = stablehlo.compare LT, <<UNKNOWN SSA VALUE>>, <<UNKNOWN SSA VALUE>>, FLOAT : (tensor<2xf32>, \
                 tensor<2xf32>) -> tensor<2xi1>",
                "%0 = stablehlo.compare EQ, <<UNKNOWN SSA VALUE>>, <<UNKNOWN SSA VALUE>>, SIGNED : (tensor<2xi32>, \
                 tensor<2xi32>) -> tensor<2xi1>",
                "%0 = stablehlo.compare GT, <<UNKNOWN SSA VALUE>>, <<UNKNOWN SSA VALUE>>, UNSIGNED : (tensor<2xui32>, \
                 tensor<2xui32>) -> tensor<2xi1>",
            ],
        );
        Ok(())
    }

    #[test]
    fn test_compare_operation_lower() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let left = replicated_array(&session, &mesh, DataType::F32, &[4], &values_to_bytes(&[1f32, 5.0, 3.0, 8.0]));
        let right = replicated_array(&session, &mesh, DataType::F32, &[4], &values_to_bytes(&[4f32, 2.0, 3.0, 9.0]));
        assert_eq!(
            left.compare(&right, ComparisonDirection::LessThan)?.copy_to_host()?.elements::<bool>()?,
            [true, false, false, true],
        );
        Ok(())
    }

    #[test]
    fn test_compare_operation_lower_one_bit() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);

        // Every pair of bits is compared in every direction. I1 interprets the set bit as -1, while U1 and Boolean
        // interpret it as +1.
        for data_type in [DataType::Boolean, DataType::I1, DataType::U1] {
            let left = replicated_array(&session, &mesh, data_type, &[4], &[0, 0, 1, 1]);
            let right = replicated_array(&session, &mesh, data_type, &[4], &[0, 1, 0, 1]);
            let signed = data_type == DataType::I1;
            for (direction, expected) in [
                (ComparisonDirection::Equal, [true, false, false, true]),
                (ComparisonDirection::NotEqual, [false, true, true, false]),
                (ComparisonDirection::LessThan, [false, !signed, signed, false]),
                (ComparisonDirection::LessThanOrEqual, [true, !signed, signed, true]),
                (ComparisonDirection::GreaterThan, [false, signed, !signed, false]),
                (ComparisonDirection::GreaterThanOrEqual, [true, signed, !signed, true]),
            ] {
                assert_eq!(
                    left.compare(&right, direction)?.copy_to_host()?.elements::<bool>()?,
                    expected,
                    "{data_type} {direction:?}",
                );
            }
        }

        // Implicit promotion must preserve the signed set bit before comparing against wider numeric inputs.
        let signed = replicated_array(&session, &mesh, DataType::I1, &[2], &[1, 0]);
        for (data_type, bytes) in [
            (DataType::Boolean, vec![0, 0]),
            (DataType::U1, vec![0, 0]),
            (DataType::I8, vec![0, 0]),
            (DataType::I32, values_to_bytes(&[0i32, 0])),
            (DataType::F32, values_to_bytes(&[0f32, 0.0])),
        ] {
            let zero = replicated_array(&session, &mesh, data_type, &[2], &bytes);
            for (direction, expected) in [
                (ComparisonDirection::Equal, [false, true]),
                (ComparisonDirection::NotEqual, [true, false]),
                (ComparisonDirection::LessThan, [true, false]),
                (ComparisonDirection::LessThanOrEqual, [true, true]),
                (ComparisonDirection::GreaterThan, [false, false]),
                (ComparisonDirection::GreaterThanOrEqual, [false, true]),
            ] {
                assert_eq!(
                    signed.compare(&zero, direction)?.copy_to_host()?.elements::<bool>()?,
                    expected,
                    "{data_type} {direction:?}",
                );
            }
        }
        Ok(())
    }

    #[test]
    fn test_compare_operation_lower_floating_point() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);

        // A NaN is unordered and unequal to everything, including itself, and the signed zeros are equal.
        let left = [f32::NAN, -0.0, 1.0];
        let right = [f32::NAN, 0.0, f32::NAN];
        let left = replicated_array(&session, &mesh, DataType::F32, &[3], &values_to_bytes(&left));
        let right = replicated_array(&session, &mesh, DataType::F32, &[3], &values_to_bytes(&right));
        for (direction, expected) in [
            (ComparisonDirection::Equal, [false, true, false]),
            (ComparisonDirection::NotEqual, [true, false, true]),
            (ComparisonDirection::LessThan, [false, false, false]),
            (ComparisonDirection::LessThanOrEqual, [false, true, false]),
            (ComparisonDirection::GreaterThan, [false, false, false]),
            (ComparisonDirection::GreaterThanOrEqual, [false, true, false]),
        ] {
            assert_eq!(left.compare(&right, direction)?.copy_to_host()?.elements::<bool>()?, expected, "{direction:?}");
        }
        Ok(())
    }

    #[test]
    fn test_compare_operation_lower_complex() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);

        // Complex values are equal when both components are, so a NaN component makes a value unequal to itself.
        let left = [Complex::new(1f32, 2.0), Complex::new(f32::NAN, 0.0), Complex::new(1.0, 2.0)];
        let right = [Complex::new(1f32, 2.0), Complex::new(f32::NAN, 0.0), Complex::new(1.0, -2.0)];
        let left = replicated_array(&session, &mesh, DataType::C64, &[3], &values_to_bytes(&left));
        let right = replicated_array(&session, &mesh, DataType::C64, &[3], &values_to_bytes(&right));
        assert_eq!(
            left.compare(&right, ComparisonDirection::Equal)?.copy_to_host()?.elements::<bool>()?,
            [true, false, false],
        );
        assert_eq!(
            left.compare(&right, ComparisonDirection::NotEqual)?.copy_to_host()?.elements::<bool>()?,
            [false, true, true],
        );
        Ok(())
    }

    #[test]
    fn test_compare_operation_lower_unsigned() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);

        // The largest unsigned value has the encoding of a negative signed one.
        let left = replicated_array(&session, &mesh, DataType::U32, &[2], &values_to_bytes(&[u32::MAX, 0]));
        let right = replicated_array(&session, &mesh, DataType::U32, &[], &values_to_bytes(&[1u32]));
        assert_eq!(
            left.compare(&right, ComparisonDirection::LessThan)?.copy_to_host()?.elements::<bool>()?,
            [false, true],
        );
        Ok(())
    }

    #[test]
    fn test_compare_operation_lower_promotion() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);

        // An integer rounds once to the promoted BF16 type. Rounding through a nearest-even F32 midpoint would make
        // the third integer equal to the smaller BF16 neighbor instead.
        let midpoint = (1u64 << 60) + (1u64 << 52);
        let integers = [midpoint - 1, midpoint, midpoint + 1];
        let integers = replicated_array(&session, &mesh, DataType::U64, &[3], &values_to_bytes(&integers));
        let rounded = [0x5d80u16, 0x5d80, 0x5d81];
        let rounded = replicated_array(&session, &mesh, DataType::BF16, &[3], &values_to_bytes(&rounded));
        assert_eq!(
            integers.compare(&rounded, ComparisonDirection::Equal)?.copy_to_host()?.elements::<bool>()?,
            [true, true, true],
        );
        Ok(())
    }

    #[test]
    fn test_compare_operation_lower_dimensions() -> Result<(), Error> {
        // Dimension values are scalar `i64` values, so they compare directly with a signed comparison after the
        // bounds assertions of their construction.
        let scalar_type = ArrayType::scalar(DataType::I64);
        let left_variable = DimensionVariable::new("left", DimensionBounds::new(1, Some(9))?);
        let right_variable = DimensionVariable::new("right", DimensionBounds::new(1, Some(9))?);
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let left = builder.add_input(scalar_type.clone().into());
        let right = builder.add_input(scalar_type.into());
        let left = builder.add_instruction(
            DimensionFromScalarOperation::new(left_variable.into()),
            Vec::new(),
            vec![left],
            None,
        )?[0];
        let right = builder.add_instruction(
            DimensionFromScalarOperation::new(right_variable.into()),
            Vec::new(),
            vec![right],
            None,
        )?[0];
        let predicate = builder.add_instruction(
            CompareOperation::<Type>::new(ComparisonDirection::LessThan),
            Vec::new(),
            vec![left, right],
            None,
        )?[0];
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![predicate], vec![Placeholder; 2], vec![Placeholder])?;
        assert_eq!(
            program.to_rendered_mlir("main", &ProgramLoweringOptions::new().without_pruning())?,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<i64>, %arg1: tensor<i64>) -> tensor<i1> {
                    %0 = stablehlo.convert %arg0 : tensor<i64>
                    %c = stablehlo.constant dense<1> : tensor<i64>
                    %1 = stablehlo.compare GE, %0, %c, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
                    %c_0 = stablehlo.constant dense<9> : tensor<i64>
                    %2 = stablehlo.compare LT, %0, %c_0, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
                    %3 = stablehlo.and %1, %2 : tensor<i1>
                    %4 = stablehlo.after_all  : !stablehlo.token
                    %5 = stablehlo.custom_call @ryft.assert(%3, %0, %4) {api_version = 4 : i32, backend_config = {actor = "dimension_from_scalar", detail = "[1, 9)", kind = "bounds", left = "left"}, has_side_effect = true} : (tensor<i1>, tensor<i64>, !stablehlo.token) -> !stablehlo.token
                    %6 = stablehlo.convert %arg1 : tensor<i64>
                    %c_1 = stablehlo.constant dense<1> : tensor<i64>
                    %7 = stablehlo.compare GE, %6, %c_1, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
                    %c_2 = stablehlo.constant dense<9> : tensor<i64>
                    %8 = stablehlo.compare LT, %6, %c_2, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
                    %9 = stablehlo.and %7, %8 : tensor<i1>
                    %10 = stablehlo.custom_call @ryft.assert(%9, %6, %5) {api_version = 4 : i32, backend_config = {actor = "dimension_from_scalar", detail = "[1, 9)", kind = "bounds", left = "right"}, has_side_effect = true} : (tensor<i1>, tensor<i64>, !stablehlo.token) -> !stablehlo.token
                    %11 = stablehlo.compare LT, %0, %6, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
                    return %11 : tensor<i1>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_comparison_operand_type() -> Result<(), Error> {
        // The inputs compare at their promoted data type, with the shape of the output.
        assert_eq!(
            comparison_operand_type(
                &[ArrayType::new_static(DataType::I8, [2]), ArrayType::new_static(DataType::I32, [2])],
                &[ArrayType::new_static(DataType::Boolean, [2])],
            )?,
            ArrayType::new_static(DataType::I32, [2]),
        );
        Ok(())
    }

    #[test]
    fn test_comparison_operand_type_preserves_promotion_error() {
        assert!(matches!(
            comparison_operand_type(
                &[ArrayType::scalar(DataType::F6E2M3FN), ArrayType::scalar(DataType::F32)],
                &[ArrayType::scalar(DataType::Boolean)],
            ),
            Err(Error::Core(core_error)) if matches!(
                core_error.as_ref(),
                CoreError::DataType(DataTypeError::InvalidPromotion { message, .. })
                    if *message == "cannot promote types `f6e2m3fn` and `f32` to a common type",
            ),
        ));
    }
}
