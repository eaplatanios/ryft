use ryft_core::macros::check_count;
use ryft_core::{ArrayType, DataType, ProgramError, SORT_OPERATION_NAME, SortDirection, SortOperation, SortOrdering};
use ryft_mlir::dialects::stable_hlo;
use ryft_mlir::{Block, BlockRef, LocationRef, Operation as MlirOperation, Region, Value as MlirValue, ValueRef};

use crate::{ArrayTypeLoweringExtension, Error, LowerableOperation, LoweringContext, ProgramLoweringOperation};

impl LowerableOperation for SortOperation {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let _ = input_types;
        let mlir_context = context.mlir_context();
        let location = context.location();
        if output_types.is_empty() {
            return Err(ProgramError::UnsupportedOperation {
                message: format!("`{SORT_OPERATION_NAME}` needs at least one input"),
            }
            .into());
        }

        check_count!("input", input_values, output_types.len(), ProgramError);

        // The comparator receives two scalars per input. Only the key prefix contributes to its result.
        let mut comparator_arguments = Vec::with_capacity(2 * output_types.len());
        for output_type in output_types {
            let scalar_type = ArrayType::scalar(output_type.data_type()).lower(mlir_context, location)?;
            comparator_arguments.push((scalar_type, location));
            comparator_arguments.push((scalar_type, location));
        }
        let comparator_block = mlir_context.block(comparator_arguments.as_slice());
        let mut comparator = mlir_context.region();
        let mut comparator_block = comparator.append_block(comparator_block)?;
        let comparison_direction = match self.direction() {
            SortDirection::Ascending => stable_hlo::ComparisonDirection::LessThan,
            SortDirection::Descending => stable_hlo::ComparisonDirection::GreaterThan,
        };

        // Each key contributes its comparison components in lexicographic order as left and right scalar values
        // together with their comparison type.
        let mut components = Vec::with_capacity(self.key_count().get());
        for (key_index, key_type) in output_types.iter().enumerate().take(self.key_count().get()) {
            let left_key = comparator_block.argument(2 * key_index)?.as_ref();
            let right_key = comparator_block.argument(2 * key_index + 1)?.as_ref();
            let data_type = key_type.data_type();
            let comparison_type = match data_type {
                DataType::Boolean
                | DataType::U1
                | DataType::U2
                | DataType::U4
                | DataType::U8
                | DataType::U16
                | DataType::U32
                | DataType::U64 => stable_hlo::ComparisonType::Unsigned,
                DataType::I2 | DataType::I4 | DataType::I8 | DataType::I16 | DataType::I32 | DataType::I64 => {
                    stable_hlo::ComparisonType::Signed
                }
                _ => stable_hlo::ComparisonType::TotalOrder,
            };

            if data_type == DataType::I1 {
                // StableHLO compares `i1` values as predicates even when the comparison type is signed, while the set
                // bit of a signed one-bit key means -1. Comparing the swapped bits as unsigned values reverses the
                // predicate order to the signed one, and equality is unaffected by the swap.
                components.push((right_key, left_key, stable_hlo::ComparisonType::Unsigned));
                continue;
            }

            if !data_type.is_complex() {
                if data_type.is_floating_point() && self.ordering() == SortOrdering::Canonical {
                    components.push((
                        lower_canonical_sort_key(left_key, data_type, &mut comparator_block, location)?,
                        lower_canonical_sort_key(right_key, data_type, &mut comparator_block, location)?,
                        comparison_type,
                    ));
                } else {
                    components.push((left_key, right_key, comparison_type));
                }
                continue;
            }

            // Type inference rejects complex keys under the total ordering, so complex keys are canonical here.
            let part_data_type = if data_type == DataType::C64 { DataType::F32 } else { DataType::F64 };
            let left_real = comparator_block.append_operation(stable_hlo::real(left_key, location)?)?;
            let right_real = comparator_block.append_operation(stable_hlo::real(right_key, location)?)?;
            let left_imaginary = comparator_block.append_operation(stable_hlo::imag(left_key, location)?)?;
            let right_imaginary = comparator_block.append_operation(stable_hlo::imag(right_key, location)?)?;
            for (left_part, right_part) in [
                (left_real.result(0)?.as_ref(), right_real.result(0)?.as_ref()),
                (left_imaginary.result(0)?.as_ref(), right_imaginary.result(0)?.as_ref()),
            ] {
                components.push((
                    lower_canonical_sort_key(left_part, part_data_type, &mut comparator_block, location)?,
                    lower_canonical_sort_key(right_part, part_data_type, &mut comparator_block, location)?,
                    comparison_type,
                ));
            }
        }

        // The lexicographic chain builds right to left. The innermost term is the last component's direction
        // comparison, and every earlier component wraps the accumulated tail as `cmp_i OR (eq_i AND tail)`.
        let mut compared = None;
        for (left, right, comparison_type) in components.into_iter().rev() {
            let directed = comparator_block.append_operation(stable_hlo::compare(
                left,
                right,
                comparison_direction,
                comparison_type,
                location,
            )?)?;
            let directed = directed.result(0)?.as_ref();
            compared = Some(match compared {
                None => directed,
                Some(tail) => {
                    let equal = comparator_block.append_operation(stable_hlo::compare(
                        left,
                        right,
                        stable_hlo::ComparisonDirection::Equal,
                        comparison_type,
                        location,
                    )?)?;
                    let equal = equal.result(0)?.as_ref();
                    let tied = comparator_block.append_operation(stable_hlo::and(equal, tail, location)?)?;
                    let tied = tied.result(0)?.as_ref();
                    let chained = comparator_block.append_operation(stable_hlo::or(directed, tied, location)?)?;
                    chained.result(0)?.as_ref()
                }
            });
        }

        // A `SortOperation` always carries at least one key and there is at least one input, so every key contributes
        // at least one component and the chain is never empty.
        let compared = compared.unwrap();
        comparator_block.append_operation(stable_hlo::r#return(&[compared], location)?)?;

        // A stable sort keeps tied inputs in their original order.
        let sorted = context.block().append_operation(stable_hlo::sort(
            input_values,
            self.axis(),
            true,
            comparator,
            location,
        )?)?;

        (0..output_types.len()).map(|index| Ok(sorted.result(index)?.as_ref())).collect()
    }
}

/// Canonicalizes one scalar floating-point sort key `value` of `data_type` inside a sort comparator for
/// [`SortOrdering::Canonical`]. Negative zero becomes positive zero and every NaN becomes the same positive quiet NaN,
/// so that the subsequent `TOTALORDER` comparisons treat signed zeros as equal and all NaNs as equal and greater than
/// `+∞`. A step is omitted when `data_type` cannot need it. The `fnuz` formats and `f8e8m0fnu` have no negative zero,
/// while the `f4`/`f6` formats have no NaN and the `fnuz` formats and `f8e8m0fnu` have a single NaN encoding.
fn lower_canonical_sort_key<'b, 'c: 'b, 't: 'c>(
    value: ValueRef<'b, 'c, 't>,
    data_type: DataType,
    block: &mut BlockRef<'b, 'c, 't>,
    location: LocationRef<'c, 't>,
) -> Result<ValueRef<'b, 'c, 't>, Error> {
    let (has_negative_zero, has_multiple_nan_encodings) = match data_type {
        DataType::F4E2M1FN | DataType::F6E2M3FN | DataType::F6E3M2FN => (true, false),
        DataType::F8E4M3FNUZ | DataType::F8E4M3B11FNUZ | DataType::F8E5M2FNUZ | DataType::F8E8M0FNU => (false, false),
        _ => (true, true),
    };

    let scalar_type = ArrayType::scalar(data_type);
    let mut canonical = value;

    if has_negative_zero {
        let zero = scalar_type.lower_f64_splat(0.0, block, location)?;
        let is_zero = block.append_operation(stable_hlo::compare(
            value,
            zero,
            stable_hlo::ComparisonDirection::Equal,
            stable_hlo::ComparisonType::Float,
            location,
        )?)?;
        let selected =
            block.append_operation(stable_hlo::select(is_zero.result(0)?.as_ref(), zero, canonical, location)?)?;
        canonical = selected.result(0)?.as_ref();
    }

    if has_multiple_nan_encodings {
        let nan = scalar_type.lower_f64_splat(f64::NAN, block, location)?;
        let is_nan = block.append_operation(stable_hlo::compare(
            value,
            value,
            stable_hlo::ComparisonDirection::NotEqual,
            stable_hlo::ComparisonType::Float,
            location,
        )?)?;
        let selected =
            block.append_operation(stable_hlo::select(is_nan.result(0)?.as_ref(), nan, canonical, location)?)?;
        canonical = selected.result(0)?.as_ref();
    }

    Ok(canonical)
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use indoc::indoc;
    use num_complex::Complex;
    use pretty_assertions::assert_eq;

    use ryft_core::{Array as CoreArray, Dimension, Placeholder, Shape, Sort, TopK};
    use ryft_mlir::{Context as MlirContext, Location};

    use crate::lowering::contexts::ProgramLoweringContext;
    use crate::lowering::tests::{
        MixedValue, ProgramBuilder, dynamic_dimension, execute_mixed_program, unproject_plain_program,
    };
    use crate::sessions::tests::domain_mesh;
    use crate::tests::{execution_client, replicated_array, values_to_bytes};
    use crate::{ArrayConstant, ProgramLoweringExtension, ProgramLoweringOptions, Session};

    use super::*;

    #[test]
    fn test_sort_operation_lower() -> Result<(), Error> {
        // A descending sort of two inputs in the total order (i.e., the top-k idiom) lowers to a stable
        // `stablehlo.sort` whose synthesized comparator compares the key pair with `GT` and `TOTALORDER` semantics,
        // and whose index passenger rides along unexamined.
        let key_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(4)]));
        let index_type = ArrayType::new(DataType::I32, Shape::new(vec![Dimension::Static(4)]));
        let mut builder = ProgramBuilder::new();
        let keys = builder.add_input(key_type.clone());
        let indices = builder.add_input(index_type.clone());
        let outputs = builder
            .add_instruction(
                SortOperation::new(0, SortDirection::Descending).with_ordering(SortOrdering::Total),
                Vec::new(),
                vec![keys, indices],
                None,
            )?
            .to_vec();
        let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            outputs,
            vec![Placeholder; 2],
            vec![Placeholder; 2],
        )?;
        let program = unproject_plain_program(program);
        let module = program.to_rendered_mlir("main", &ProgramLoweringOptions::new())?;

        assert_eq!(
            module,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<4xf32>, %arg1: tensor<4xi32>) -> (tensor<4xf32>, tensor<4xi32>) {
                    %0:2 = "stablehlo.sort"(%arg0, %arg1) <{dimension = 0 : i64, is_stable = true}> ({
                    ^bb0(%arg2: tensor<f32>, %arg3: tensor<f32>, %arg4: tensor<i32>, %arg5: tensor<i32>):
                      %1 = stablehlo.compare GT, %arg2, %arg3, TOTALORDER : (tensor<f32>, tensor<f32>) -> tensor<i1>
                      stablehlo.return %1 : tensor<i1>
                    }) : (tensor<4xf32>, tensor<4xi32>) -> (tensor<4xf32>, tensor<4xi32>)
                    return %0#0, %0#1 : tensor<4xf32>, tensor<4xi32>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_sort_operation_lower_without_inputs() {
        let context = MlirContext::new();
        let location = context.unknown_location().as_ref();
        let block = context.block_with_no_arguments();
        let mut lowering_context: LoweringContext =
            LoweringContext::new(ProgramLoweringContext::new(), block.as_ref(), location);
        assert_eq!(
            SortOperation::new(0, SortDirection::Ascending).lower(&mut lowering_context, &[], &[], &[]),
            Err(Error::from(ProgramError::UnsupportedOperation {
                message: "`sort` needs at least one input".to_string(),
            })),
        );
    }

    #[test]
    fn test_sort_operation_lower_multiple_keys() -> Result<(), Error> {
        // An ascending canonical sort with two keys lowers to a stable `stablehlo.sort` whose synthesized comparator
        // chains the key comparisons lexicographically as `cmp_0 OR (eq_0 AND cmp_1)`, while the passenger rides along
        // unexamined. Each key's comparison type derives from that key's data type, which is `TOTALORDER` for the
        // `f32` primary key, including its equality comparison so that NaN ties fall through deterministically, and
        // `SIGNED` for the `i32` secondary key. The `f32` key is first canonicalized like JAX's `lax.sort` comparator
        // does it, so that signed zeros and all NaNs compare equal.
        let primary_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(4)]));
        let secondary_type = ArrayType::new(DataType::I32, Shape::new(vec![Dimension::Static(4)]));
        let passenger_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(4)]));
        let mut builder = ProgramBuilder::new();
        let primary = builder.add_input(primary_type.clone());
        let secondary = builder.add_input(secondary_type.clone());
        let passenger = builder.add_input(passenger_type.clone());
        let operation = SortOperation::new(0, SortDirection::Ascending).with_key_count(NonZeroUsize::new(2).unwrap());
        let outputs =
            builder.add_instruction(operation, Vec::new(), vec![primary, secondary, passenger], None)?.to_vec();
        let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            outputs,
            vec![Placeholder; 3],
            vec![Placeholder; 3],
        )?;
        let program = unproject_plain_program(program);
        let module = program.to_rendered_mlir("main", &ProgramLoweringOptions::new())?;
        assert_eq!(
            module,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<4xf32>, %arg1: tensor<4xi32>, %arg2: tensor<4xf32>) -> (tensor<4xf32>, tensor<4xi32>, tensor<4xf32>) {
                    %0:3 = "stablehlo.sort"(%arg0, %arg1, %arg2) <{dimension = 0 : i64, is_stable = true}> ({
                    ^bb0(%arg3: tensor<f32>, %arg4: tensor<f32>, %arg5: tensor<i32>, %arg6: tensor<i32>, %arg7: tensor<f32>, %arg8: tensor<f32>):
                      %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
                      %1 = stablehlo.compare EQ, %arg3, %cst, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
                      %2 = stablehlo.select %1, %cst, %arg3 : tensor<i1>, tensor<f32>
                      %cst_0 = stablehlo.constant dense<0x7FC00000> : tensor<f32>
                      %3 = stablehlo.compare NE, %arg3, %arg3, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
                      %4 = stablehlo.select %3, %cst_0, %2 : tensor<i1>, tensor<f32>
                      %cst_1 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
                      %5 = stablehlo.compare EQ, %arg4, %cst_1, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
                      %6 = stablehlo.select %5, %cst_1, %arg4 : tensor<i1>, tensor<f32>
                      %cst_2 = stablehlo.constant dense<0x7FC00000> : tensor<f32>
                      %7 = stablehlo.compare NE, %arg4, %arg4, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
                      %8 = stablehlo.select %7, %cst_2, %6 : tensor<i1>, tensor<f32>
                      %9 = stablehlo.compare LT, %arg5, %arg6, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
                      %10 = stablehlo.compare LT, %4, %8, TOTALORDER : (tensor<f32>, tensor<f32>) -> tensor<i1>
                      %11 = stablehlo.compare EQ, %4, %8, TOTALORDER : (tensor<f32>, tensor<f32>) -> tensor<i1>
                      %12 = stablehlo.and %11, %9 : tensor<i1>
                      %13 = stablehlo.or %10, %12 : tensor<i1>
                      stablehlo.return %13 : tensor<i1>
                    }) : (tensor<4xf32>, tensor<4xi32>, tensor<4xf32>) -> (tensor<4xf32>, tensor<4xi32>, tensor<4xf32>)
                    return %0#0, %0#1, %0#2 : tensor<4xf32>, tensor<4xi32>, tensor<4xf32>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_sort_operation_lower_multiple_keys_execution() -> Result<(), Error> {
        // Duplicates in the `i32` primary key fall through to the `f32` secondary key, full ties keep their original
        // order because the sort is stable, and the passenger co-permutes.
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let primary = replicated_array(&session, &mesh, DataType::I32, &[6], &values_to_bytes(&[2i32, 1, 2, 1, 2, 1]));
        let secondary = replicated_array(
            &session,
            &mesh,
            DataType::F32,
            &[6],
            &values_to_bytes(&[0.5f32, 3.0, -1.0, 1.0, 0.5, 2.0]),
        );
        let passenger = replicated_array(
            &session,
            &mesh,
            DataType::F32,
            &[6],
            &values_to_bytes(&[10f32, 20.0, 30.0, 40.0, 50.0, 60.0]),
        );
        let cases = [
            // In ascending order, primary 1s precede 2s, ties resolve by the secondary key, and the full `(2, 0.5)`
            // tie keeps element 0 before element 4, as the passenger shows.
            (
                SortDirection::Ascending,
                vec![1, 1, 1, 2, 2, 2],
                vec![1f32, 2.0, 3.0, -1.0, 0.5, 0.5],
                vec![40f32, 60.0, 20.0, 30.0, 10.0, 50.0],
            ),
            // Descending reverses both key comparisons while keeping the full tie in its original order.
            (
                SortDirection::Descending,
                vec![2, 2, 2, 1, 1, 1],
                vec![0.5f32, 0.5, -1.0, 3.0, 2.0, 1.0],
                vec![10f32, 50.0, 30.0, 20.0, 60.0, 40.0],
            ),
        ];
        for (direction, expected_primary, expected_secondary, expected_passenger) in cases {
            let sorted =
                Sort::sort_with_key_count(&[primary.clone(), secondary.clone(), passenger.clone()], 0, 2, direction)?;
            assert_eq!(sorted.len(), 3);
            assert_eq!(sorted[0].copy_to_host()?.elements::<i32>()?, expected_primary);
            assert_eq!(sorted[1].copy_to_host()?.elements::<f32>()?, expected_secondary);
            assert_eq!(sorted[2].copy_to_host()?.elements::<f32>()?, expected_passenger);
        }
        Ok(())
    }

    #[test]
    fn test_sort_operation_lower_one_bit_keys() -> Result<(), Error> {
        // StableHLO carries every one-bit type as a predicate, while a set bit means -1 for `i1` and +1 for `u1` and
        // Boolean keys, so the set bits sort first in an ascending `i1` sort and last in the other two.
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let bits = [0u8, 1, 1, 0, 1];
        let positions = [0i32, 1, 2, 3, 4];
        for data_type in [DataType::Boolean, DataType::I1, DataType::U1] {
            let keys = replicated_array(&session, &mesh, data_type, &[5], &bits);
            let payloads = replicated_array(&session, &mesh, DataType::I32, &[5], &values_to_bytes(&positions));
            let reference_keys = CoreArray::from_logical_bytes(ArrayType::new_static(data_type, [5]), &bits)?;
            let reference_payloads = CoreArray::vector(positions.to_vec())?;
            for direction in [SortDirection::Ascending, SortDirection::Descending] {
                let sorted = Sort::sort(&[keys.clone(), payloads.clone()], 0, direction)?;
                let reference_sorted = Sort::sort(&[reference_keys.clone(), reference_payloads.clone()], 0, direction)?;
                assert_eq!(
                    sorted.iter().map(|output| output.copy_to_host_bytes()).collect::<Result<Vec<_>, _>>()?,
                    reference_sorted.iter().map(CoreArray::logical_bytes).collect::<Vec<_>>(),
                    "{data_type} {direction}",
                );
            }
        }
        Ok(())
    }

    #[test]
    fn test_sort_operation_lower_complex_keys() -> Result<(), Error> {
        // A complex key contributes its real part and then its imaginary part as two lexicographic comparison
        // components, each canonicalized like a real floating-point key.
        let key_type = ArrayType::new(DataType::C64, Shape::new(vec![Dimension::Static(4)]));
        let mut builder = ProgramBuilder::new();
        let keys = builder.add_input(key_type.clone());
        let outputs = builder
            .add_instruction(SortOperation::new(0, SortDirection::Ascending), Vec::new(), vec![keys], None)?
            .to_vec();
        let program =
            builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(outputs, vec![Placeholder], vec![Placeholder])?;
        let program = unproject_plain_program(program);
        let module = program.to_rendered_mlir("main", &ProgramLoweringOptions::new())?;
        assert_eq!(
            module,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<4xcomplex<f32>>) -> tensor<4xcomplex<f32>> {
                    %0 = "stablehlo.sort"(%arg0) <{dimension = 0 : i64, is_stable = true}> ({
                    ^bb0(%arg1: tensor<complex<f32>>, %arg2: tensor<complex<f32>>):
                      %1 = stablehlo.real %arg1 : (tensor<complex<f32>>) -> tensor<f32>
                      %2 = stablehlo.real %arg2 : (tensor<complex<f32>>) -> tensor<f32>
                      %3 = stablehlo.imag %arg1 : (tensor<complex<f32>>) -> tensor<f32>
                      %4 = stablehlo.imag %arg2 : (tensor<complex<f32>>) -> tensor<f32>
                      %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
                      %5 = stablehlo.compare EQ, %1, %cst, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
                      %6 = stablehlo.select %5, %cst, %1 : tensor<i1>, tensor<f32>
                      %cst_0 = stablehlo.constant dense<0x7FC00000> : tensor<f32>
                      %7 = stablehlo.compare NE, %1, %1, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
                      %8 = stablehlo.select %7, %cst_0, %6 : tensor<i1>, tensor<f32>
                      %cst_1 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
                      %9 = stablehlo.compare EQ, %2, %cst_1, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
                      %10 = stablehlo.select %9, %cst_1, %2 : tensor<i1>, tensor<f32>
                      %cst_2 = stablehlo.constant dense<0x7FC00000> : tensor<f32>
                      %11 = stablehlo.compare NE, %2, %2, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
                      %12 = stablehlo.select %11, %cst_2, %10 : tensor<i1>, tensor<f32>
                      %cst_3 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
                      %13 = stablehlo.compare EQ, %3, %cst_3, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
                      %14 = stablehlo.select %13, %cst_3, %3 : tensor<i1>, tensor<f32>
                      %cst_4 = stablehlo.constant dense<0x7FC00000> : tensor<f32>
                      %15 = stablehlo.compare NE, %3, %3, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
                      %16 = stablehlo.select %15, %cst_4, %14 : tensor<i1>, tensor<f32>
                      %cst_5 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
                      %17 = stablehlo.compare EQ, %4, %cst_5, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
                      %18 = stablehlo.select %17, %cst_5, %4 : tensor<i1>, tensor<f32>
                      %cst_6 = stablehlo.constant dense<0x7FC00000> : tensor<f32>
                      %19 = stablehlo.compare NE, %4, %4, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
                      %20 = stablehlo.select %19, %cst_6, %18 : tensor<i1>, tensor<f32>
                      %21 = stablehlo.compare LT, %16, %20, TOTALORDER : (tensor<f32>, tensor<f32>) -> tensor<i1>
                      %22 = stablehlo.compare LT, %8, %12, TOTALORDER : (tensor<f32>, tensor<f32>) -> tensor<i1>
                      %23 = stablehlo.compare EQ, %8, %12, TOTALORDER : (tensor<f32>, tensor<f32>) -> tensor<i1>
                      %24 = stablehlo.and %23, %21 : tensor<i1>
                      %25 = stablehlo.or %22, %24 : tensor<i1>
                      stablehlo.return %25 : tensor<i1>
                    }) : (tensor<4xcomplex<f32>>) -> tensor<4xcomplex<f32>>
                    return %0 : tensor<4xcomplex<f32>>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_sort_operation_lower_complex_keys_execution() -> Result<(), Error> {
        // Canonical complex keys order lexicographically by their canonicalized real and imaginary parts, so that
        // real parts that are signed zeros tie and NaN parts order last, as in JAX's `lax.sort`.
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let keys = replicated_array(
            &session,
            &mesh,
            DataType::C64,
            &[6],
            &values_to_bytes(&[
                Complex::new(1f32, f32::NAN),
                Complex::new(f32::NAN, 0.0),
                Complex::new(1.0, 2.0),
                Complex::new(1.0, 1.0),
                Complex::new(-0.0, 1.0),
                Complex::new(0.0, 1.0),
            ]),
        );
        let positions =
            replicated_array(&session, &mesh, DataType::F32, &[6], &values_to_bytes(&[0f32, 1.0, 2.0, 3.0, 4.0, 5.0]));
        let sorted = Sort::sort(&[keys, positions], 0, SortDirection::Ascending)?;
        assert_eq!(sorted.len(), 2);
        assert_eq!(sorted[1].copy_to_host()?.elements::<f32>()?, vec![4.0, 5.0, 3.0, 2.0, 0.0, 1.0]);
        Ok(())
    }

    #[test]
    fn test_sort_operation_lower_matches_reference_backend() -> Result<(), Error> {
        // The canonical ordering ties signed zeros and all NaNs, while the total ordering separates them, so both the
        // sorted keys (compared bit for bit) and the payloads expose any disagreement in tie handling.
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let key_values = [3f32, f32::NAN, 1.0, 3.0, -f32::NAN, -0.0, 0.0, 2.0];
        let payload_values = [10f32, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0];
        let keys = replicated_array(&session, &mesh, DataType::F32, &[8], &values_to_bytes(&key_values));
        let payloads = replicated_array(&session, &mesh, DataType::F32, &[8], &values_to_bytes(&payload_values));
        let reference_keys = CoreArray::vector(key_values.to_vec())?;
        let reference_payloads = CoreArray::vector(payload_values.to_vec())?;
        for ordering in [SortOrdering::Canonical, SortOrdering::Total] {
            for direction in [SortDirection::Ascending, SortDirection::Descending] {
                let sorted = Sort::sort_with_ordering(&[keys.clone(), payloads.clone()], 0, 1, direction, ordering)?;
                let reference_sorted = Sort::sort_with_ordering(
                    &[reference_keys.clone(), reference_payloads.clone()],
                    0,
                    1,
                    direction,
                    ordering,
                )?;
                assert_eq!(
                    sorted.iter().map(|output| output.copy_to_host_bytes()).collect::<Result<Vec<_>, _>>()?,
                    reference_sorted.iter().map(CoreArray::logical_bytes).collect::<Vec<_>>(),
                    "{ordering} {direction}",
                );
            }
        }
        Ok(())
    }

    #[test]
    fn test_sort_operation_lower_dynamic_axis() -> Result<(), Error> {
        // Only the live prefix of a dynamically sized sorted axis is sorted, so the smaller value in the padding of
        // its allocation never moves into the result.
        let key_type = ArrayType::new(DataType::F64, Shape::new(vec![dynamic_dimension("n", Some(5))]));
        let mut builder = ProgramBuilder::new();
        let keys = builder.add_input(key_type);
        let outputs = builder
            .add_instruction(SortOperation::new(0, SortDirection::Ascending), Vec::new(), vec![keys], None)?
            .to_vec();
        let program =
            builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(outputs, vec![Placeholder], vec![Placeholder])?;
        assert_eq!(
            execute_mixed_program(
                execution_client(),
                &unproject_plain_program(program),
                &[MixedValue::Array(vec![3.0, 1.0, 2.0, -100.0], vec![4])],
                &[3],
                None,
            )?,
            [MixedValue::Array(vec![1.0, 2.0, 3.0], vec![3]), MixedValue::Dimension(3)],
        );
        Ok(())
    }

    #[test]
    fn test_sort_operation_lower_top_k() -> Result<(), Error> {
        // Ties select the lowest index, so both threes appear before the two and index 0 precedes index 2.
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let input =
            replicated_array(&session, &mesh, DataType::F32, &[6], &values_to_bytes(&[3f32, 1.0, 3.0, -0.0, 0.0, 2.0]));
        let (values, indices) = input.top_k(3, 0)?;
        assert_eq!(values.copy_to_host()?.elements::<f32>()?, vec![3.0, 3.0, 2.0]);
        assert_eq!(indices.copy_to_host()?.elements::<i32>()?, vec![0, 2, 5]);
        Ok(())
    }

    #[test]
    fn test_lower_canonical_sort_key() -> Result<(), Error> {
        // `f32` keys replace both signed zeros and every NaN, `f4e2m1fn` keys have no NaN to replace, and
        // `f8e4m3fnuz` keys have neither a negative zero nor several NaN encodings, so they pass through unchanged.
        let context = MlirContext::new();
        let location = context.unknown_location();
        let data_types = [DataType::F32, DataType::F4E2M1FN, DataType::F8E4M3FNUZ];
        let block = context.block(
            &data_types
                .iter()
                .map(|data_type| Ok((ArrayType::scalar(*data_type).lower(&context, location)?, location)))
                .collect::<Result<Vec<_>, Error>>()?,
        );
        let inputs = (0..3).map(|index| Ok(block.argument(index)?.as_ref())).collect::<Result<Vec<_>, Error>>()?;
        let mut block_ref = block.as_ref();
        let location = location.as_ref();
        let outputs = data_types
            .into_iter()
            .zip(inputs.iter().copied())
            .map(|(data_type, input)| lower_canonical_sort_key(input, data_type, &mut block_ref, location))
            .collect::<Result<Vec<_>, Error>>()?;
        let operations = block.operations()?.collect::<Result<Vec<_>, _>>()?;
        assert_eq!(outputs, vec![operations[5].result(0)?.as_ref(), operations[8].result(0)?.as_ref(), inputs[2]]);
        assert_eq!(
            operations.iter().map(ToString::to_string).collect::<Vec<_>>(),
            vec![
                "%cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>",
                "%0 = stablehlo.compare EQ, <<UNKNOWN SSA VALUE>>, <<UNKNOWN SSA VALUE>>, FLOAT : (tensor<f32>, \
                 tensor<f32>) -> tensor<i1>",
                "%0 = stablehlo.select <<UNKNOWN SSA VALUE>>, <<UNKNOWN SSA VALUE>>, <<UNKNOWN SSA VALUE>> : \
                 tensor<i1>, tensor<f32>",
                "%cst = stablehlo.constant dense<0x7FC00000> : tensor<f32>",
                "%0 = stablehlo.compare NE, <<UNKNOWN SSA VALUE>>, <<UNKNOWN SSA VALUE>>, FLOAT : (tensor<f32>, \
                 tensor<f32>) -> tensor<i1>",
                "%0 = stablehlo.select <<UNKNOWN SSA VALUE>>, <<UNKNOWN SSA VALUE>>, <<UNKNOWN SSA VALUE>> : \
                 tensor<i1>, tensor<f32>",
                "%cst = stablehlo.constant dense<0.000000e+00> : tensor<f4E2M1FN>",
                "%0 = stablehlo.compare EQ, <<UNKNOWN SSA VALUE>>, <<UNKNOWN SSA VALUE>>, FLOAT : (tensor<f4E2M1FN>, \
                 tensor<f4E2M1FN>) -> tensor<i1>",
                "%0 = stablehlo.select <<UNKNOWN SSA VALUE>>, <<UNKNOWN SSA VALUE>>, <<UNKNOWN SSA VALUE>> : \
                 tensor<i1>, tensor<f4E2M1FN>",
            ],
        );
        Ok(())
    }
}
