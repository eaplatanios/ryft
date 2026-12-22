use ryft_core::macros::check_count;
use ryft_core::{ArrayType, CholeskyOperation, DataType};
use ryft_mlir::dialects::stable_hlo;
use ryft_mlir::{Block, Operation as MlirOperation, Value as MlirValue, ValueRef};

use crate::{ArrayTypeLoweringExtension, Error, LowerableOperation, LoweringContext, ProgramLoweringOperation};

impl LowerableOperation for CholeskyOperation {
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
        let mlir_context = context.mlir_context();
        let mut block = context.block();
        let location = context.location();
        let output_type = &output_types[0];

        // Type inference rejects dynamic extents. A factor without elements is equal to its input.
        let dimensions = output_type.static_dimensions().unwrap();
        if dimensions.contains(&0) {
            return Ok(vec![input_values[0]]);
        }

        let factor = block.append_operation(stable_hlo::cholesky(input_values[0], true, location)?)?;
        let factor = factor.result(0)?.as_ref();
        let zero = output_type.lower_f64_splat(0.0, &mut block, location)?;

        // XLA fills the factor of a matrix that is not positive definite with `NaN`, but it only detects a pivot of
        // zero through the pivots after it. The last pivot is therefore checked here.
        let column_axis = output_type.rank() - 1;
        let row_axis = column_axis - 1;
        let mut start_indices = vec![0; output_type.rank()];
        start_indices[row_axis] = dimensions[row_axis] - 1;
        start_indices[column_axis] = dimensions[column_axis] - 1;
        let strides = vec![1; output_type.rank()];
        let last_pivot =
            block.append_operation(stable_hlo::slice(factor, &start_indices, &dimensions, &strides, location)?)?;
        let last_pivot = block.append_operation(stable_hlo::broadcast(
            last_pivot.result(0)?.as_ref(),
            output_type.lower(mlir_context, location)?,
            &(0..output_type.rank()).collect::<Vec<_>>(),
            location,
        )?)?;
        let succeeded = block.append_operation(stable_hlo::compare(
            last_pivot.result(0)?.as_ref(),
            zero,
            stable_hlo::ComparisonDirection::GreaterThan,
            stable_hlo::ComparisonType::Float,
            location,
        )?)?;
        let nan = output_type.lower_f64_splat(f64::NAN, &mut block, location)?;
        let factor =
            block.append_operation(stable_hlo::select(succeeded.result(0)?.as_ref(), factor, nan, location)?)?;

        // StableHLO leaves the elements above the diagonal unspecified, and they are `NaN` when the decomposition
        // fails, so they are set to zero.
        let index_type = ArrayType::new(DataType::I32, output_type.shape().clone()).lower(mlir_context, location)?;
        let rows = block.append_operation(stable_hlo::iota(index_type, row_axis, location)?)?;
        let columns = block.append_operation(stable_hlo::iota(index_type, column_axis, location)?)?;
        let mask = block.append_operation(stable_hlo::compare(
            columns.result(0)?.as_ref(),
            rows.result(0)?.as_ref(),
            stable_hlo::ComparisonDirection::LessThanOrEqual,
            stable_hlo::ComparisonType::Signed,
            location,
        )?)?;
        let factor = block.append_operation(stable_hlo::select(
            mask.result(0)?.as_ref(),
            factor.result(0)?.as_ref(),
            zero,
            location,
        )?)?;

        Ok(vec![factor.result(0)?.as_ref()])
    }
}

#[cfg(test)]
mod tests {
    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use ryft_core::{Array as CoreArray, Cholesky, ConvertElementType, Placeholder};

    use crate::lowering::tests::{ProgramBuilder, unproject_plain_program};
    use crate::sessions::tests::domain_mesh;
    use crate::tests::{execution_client, replicated_array, values_to_bytes};
    use crate::{ArrayConstant, LoweringOptions, ProgramLoweringExtension, Session};

    use super::*;

    #[test]
    fn test_cholesky_operation_lower() -> Result<(), Error> {
        let mut builder = ProgramBuilder::new();
        let input = builder.add_input(ArrayType::new_static(DataType::F32, [4, 3, 3]));
        let factor = builder.add_instruction(CholeskyOperation, Vec::new(), vec![input], None)?[0];
        let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            vec![factor],
            vec![Placeholder],
            vec![Placeholder],
        )?;
        assert_eq!(
            unproject_plain_program(program).to_rendered_mlir("main", &LoweringOptions::new())?,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<4x3x3xf32>) -> tensor<4x3x3xf32> {
                    %0 = stablehlo.cholesky %arg0, lower = true : tensor<4x3x3xf32>
                    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
                    %1 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<4x3x3xf32>
                    %2 = stablehlo.slice %0 [0:4, 2:3, 2:3] : (tensor<4x3x3xf32>) -> tensor<4x1x1xf32>
                    %3 = stablehlo.broadcast_in_dim %2, dims = [0, 1, 2] : (tensor<4x1x1xf32>) -> tensor<4x3x3xf32>
                    %4 = stablehlo.compare GT, %3, %1, FLOAT : (tensor<4x3x3xf32>, tensor<4x3x3xf32>) -> tensor<4x3x3xi1>
                    %cst_0 = stablehlo.constant dense<0x7FC00000> : tensor<f32>
                    %5 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<4x3x3xf32>
                    %6 = stablehlo.select %4, %0, %5 : tensor<4x3x3xi1>, tensor<4x3x3xf32>
                    %7 = stablehlo.iota dim = 1 : tensor<4x3x3xi32>
                    %8 = stablehlo.iota dim = 2 : tensor<4x3x3xi32>
                    %9 = stablehlo.compare LE, %8, %7, SIGNED : (tensor<4x3x3xi32>, tensor<4x3x3xi32>) -> tensor<4x3x3xi1>
                    %10 = stablehlo.select %9, %6, %1 : tensor<4x3x3xi1>, tensor<4x3x3xf32>
                    return %10 : tensor<4x3x3xf32>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_cholesky_operation_lower_matches_reference_backend() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);

        // The second matrix is indefinite and the last one is singular with a last pivot of zero. Neither must affect
        // the factors of the others. The elements above the diagonal are `NaN`, so reading any of them would spoil the
        // factors as well.
        const N: f64 = f64::NAN;
        let elements = [
            [4.0, N, N, 2.0, 10.0, N, -2.0, 5.0, 9.0],
            [1.0, N, N, 2.0, 1.0, N, 0.0, 0.0, 1.0],
            [2.0, N, N, 1.0, 3.0, N, 0.5, -1.0, 4.0],
            [1.0, N, N, 1.0, 2.0, N, 1.0, 2.0, 2.0],
        ]
        .concat();
        let matrices_type = ArrayType::new_static(DataType::F64, [4, 3, 3]);
        let matrices = CoreArray::from_elements(matrices_type, &elements)?;
        let expected = matrices.cholesky_from_lower_triangle()?.elements::<f64>()?;
        for (data_type, tolerance) in [(DataType::F32, 1e-6), (DataType::F64, 1e-14)] {
            let matrices = matrices.convert_element_type(data_type)?;
            let matrices = replicated_array(&session, &mesh, data_type, &[4, 3, 3], &matrices.logical_bytes());
            let factors = matrices.cholesky_from_lower_triangle()?;
            assert_eq!(factors.data_type(), data_type);
            let factors = factors.copy_to_host()?.convert_element_type(DataType::F64)?.elements::<f64>()?;
            assert_eq!(factors.len(), expected.len());
            assert!(
                factors.iter().zip(&expected).all(|(factor, expected)| {
                    (factor - expected).abs() <= tolerance || (factor.is_nan() && expected.is_nan())
                }),
                "{data_type}: expected {expected:?} but got {factors:?}",
            );
        }
        Ok(())
    }

    #[test]
    fn test_cholesky_operation_lower_large() -> Result<(), Error> {
        // The matrix with elements `min(i, j) + 1` is the product of the lower triangular matrix of ones and its
        // transpose. XLA factors matrices with more than 128 rows in blocks.
        let size = 200;
        let elements = |element: fn(usize, usize) -> f64| {
            (0..(size * size)).map(|index| element(index / size, index % size)).collect::<Vec<_>>()
        };
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let matrix = replicated_array(
            &session,
            &domain_mesh(client, "x", 1),
            DataType::F64,
            &[size, size],
            &values_to_bytes(&elements(|row, column| (row.min(column) + 1) as f64)),
        );
        let expected = CoreArray::matrix(size, size, elements(|row, column| f64::from(row >= column)))?;
        assert_eq!(matrix.cholesky()?.copy_to_host()?, expected);
        Ok(())
    }

    #[test]
    fn test_cholesky_operation_lower_empty() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let matrix = replicated_array(&session, &domain_mesh(client, "x", 1), DataType::F64, &[0, 0], &[]);
        assert_eq!(matrix.cholesky()?.copy_to_host()?, CoreArray::matrix(0, 0, Vec::<f64>::new())?);
        Ok(())
    }
}
