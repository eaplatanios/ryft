use ryft_core::macros::check_count;
use ryft_core::{ArrayType, DataType, HermitianEigendecompositionOperation};
use ryft_mlir::dialects::stable_hlo;
use ryft_mlir::{
    Attribute, Block, BlockRef, Context as MlirContext, LocationRef, Operation as MlirOperation, Value as MlirValue,
    ValueRef,
};

use crate::{ArrayTypeLoweringExtension, Error, LowerableOperation, LoweringContext, ProgramLoweringOperation};

use super::{lower_batch, lower_index_mask, lower_largest_magnitude, lower_scaling};

impl LowerableOperation for HermitianEigendecompositionOperation {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        check_count!("input", input_values, 1, ProgramError);
        check_count!("output", output_types, 1 + usize::from(self.computes_eigenvectors()), ProgramError);
        let mlir_context = context.mlir_context();
        let location = context.location();

        // Type inference rejects dynamic extents. The outputs have no elements when the input has none.
        if input_types[0].static_dimensions().unwrap().contains(&0) {
            let mut block = context.block();
            return output_types.iter().map(|r#type| r#type.lower_f64_splat(0.0, &mut block, location)).collect();
        }

        lower_batch(
            context,
            input_values[0],
            &input_types[0],
            output_types,
            |block, input, input_type, output_types| {
                lower_eigendecomposition(input, input_type, output_types, block, mlir_context, location)
            },
        )
    }
}

/// Lowers the eigendecomposition of `input`, a batch of non-empty matrices of type `input_type`, and returns outputs
/// of types `output_types`. These are the type of the eigenvalues and, optionally, the type of the eigenvectors.
fn lower_eigendecomposition<'b, 'c: 'b, 't: 'c>(
    input: ValueRef<'b, 'c, 't>,
    input_type: &ArrayType,
    output_types: &[ArrayType],
    block: &mut BlockRef<'b, 'c, 't>,
    mlir_context: &'c MlirContext<'t>,
    location: LocationRef<'c, 't>,
) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
    let data_type = input_type.data_type();
    let matrix_type = input_type.lower(mlir_context, location)?;
    let batch_axes = (0..(input_type.rank() - 2)).collect::<Vec<_>>();
    let row_axis = batch_axes.len();
    let column_axis = row_axis + 1;

    // The elements above the diagonal can have any value, so they are replaced before they affect the scale. XLA scales
    // its input as well, but the check for convergence below needs a scaled matrix.
    let permutation = batch_axes.iter().copied().chain([column_axis, row_axis]).collect::<Vec<_>>();
    let transpose = block.append_operation(stable_hlo::transpose(input, &permutation, location)?)?;
    let lower = lower_index_mask(input_type, stable_hlo::ComparisonDirection::LessThanOrEqual, block, location)?;
    let matrix = block.append_operation(stable_hlo::select(lower, input, transpose.result(0)?.as_ref(), location)?)?;
    let (matrix, scale) =
        lower_scaling(matrix.result(0)?.as_ref(), input_type, &[row_axis, column_axis], block, location)?;

    // XLA always computes the eigenvectors, so requesting only the eigenvalues does not save any work. The options are
    // whether to read the lower triangle, whether to sort the eigenvalues, the maximum number of sweeps over the matrix
    // and the relative norm of the elements outside the diagonal at which the sweeps stop.
    let tolerance = if data_type == DataType::F32 { f64::from(f32::EPSILON) } else { f64::EPSILON };
    let options = format!("1,1,100,{tolerance:e}");
    let decomposition = block.append_operation(stable_hlo::custom_call(
        &[matrix],
        "Eigh",
        false,
        Some(mlir_context.string_attribute(options.as_str()).as_ref()),
        stable_hlo::CustomCallApiVersion::Original,
        &[],
        None,
        &[],
        None,
        &[matrix_type, output_types[0].lower(mlir_context, location)?],
        location,
    )?)?;
    let eigenvectors = decomposition.result(0)?.as_ref();
    let eigenvalues = decomposition.result(1)?.as_ref();

    // XLA does not report whether the sweeps converged, and they do not continue for a matrix that is not finite. A
    // decomposition therefore succeeds only when `A V - V diag(w)` is small. The bounds leave a margin for rounding
    // errors, which grow with the number of rows, and for elements outside the diagonal that XLA replaces with zero
    // because they are small. Comparisons with `NaN` are false.
    let product = block.append_operation(stable_hlo::dot_general(
        matrix,
        eigenvectors,
        mlir_context.stable_hlo_dot_dimensions(&batch_axes, &batch_axes, &[column_axis], &[row_axis])?,
        None,
        None,
        matrix_type,
        location,
    )?)?;
    let columns = block.append_operation(stable_hlo::broadcast(
        eigenvalues,
        matrix_type,
        &batch_axes.iter().copied().chain([column_axis]).collect::<Vec<_>>(),
        location,
    )?)?;
    let scaled_eigenvectors =
        block.append_operation(stable_hlo::multiply(eigenvectors, columns.result(0)?.as_ref(), location)?)?;
    let residual = block.append_operation(stable_hlo::subtract(
        product.result(0)?.as_ref(),
        scaled_eigenvectors.result(0)?.as_ref(),
        location,
    )?)?;
    let residual =
        lower_largest_magnitude(residual.result(0)?.as_ref(), data_type, &[row_axis, column_axis], block, location)?;
    let dimensions = input_type.static_dimensions().unwrap();
    let error = if data_type == DataType::F32 { 1e-4 } else { 1e-6 };
    let bound = ArrayType::new_static(data_type, &dimensions[..row_axis]).lower_f64_splat(
        error * dimensions[row_axis] as f64,
        block,
        location,
    )?;
    let succeeded = block.append_operation(stable_hlo::compare(
        residual,
        bound,
        stable_hlo::ComparisonDirection::LessThanOrEqual,
        stable_hlo::ComparisonType::Float,
        location,
    )?)?;

    let scale = block.append_operation(stable_hlo::broadcast(
        scale,
        output_types[0].lower(mlir_context, location)?,
        &batch_axes,
        location,
    )?)?;
    let eigenvalues =
        block.append_operation(stable_hlo::multiply(eigenvalues, scale.result(0)?.as_ref(), location)?)?;
    output_types
        .iter()
        .zip([eigenvalues.result(0)?.as_ref(), eigenvectors])
        .map(|(output_type, output)| {
            let mask_type = output_type.clone().with_data_type(DataType::Boolean).lower(mlir_context, location)?;
            let mask = block.append_operation(stable_hlo::broadcast(
                succeeded.result(0)?.as_ref(),
                mask_type,
                &batch_axes,
                location,
            )?)?;
            let failure = output_type.lower_f64_splat(f64::NAN, block, location)?;
            let output =
                block.append_operation(stable_hlo::select(mask.result(0)?.as_ref(), output, failure, location)?)?;
            Ok(output.result(0)?.as_ref())
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use ryft_core::{
        Add, Array as CoreArray, Broadcast, ConvertElementType, Dot, DotDimensionNumbers, HermitianEigendecomposition,
        MeshAxisType, Mul, Placeholder, Sharding, ShardingDimension, Slice, Transpose, Typed,
    };

    use crate::lowering::tests::{ProgramBuilder, unproject_plain_program};
    use crate::operations::linear_algebra::tests::{assert_close, assert_no_collectives, test_array};
    use crate::sessions::tests::{domain_mesh, two_device_mesh};
    use crate::tests::{cpu_client, execution_client, replicated_array};
    use crate::{
        Array, ArrayCompilationTracer, ArrayConstant, CompilationOptions, CompiledFunction, LoweringOptions,
        ProgramLoweringExtension, Session, compile,
    };

    use super::*;

    /// Returns a batch of symmetric `f64` matrices with `order` rows, whose elements have no other structure.
    fn test_matrices(batch_size: usize, order: usize) -> CoreArray {
        let matrices = test_array(&[batch_size, order, order]);
        matrices.add(&matrices.matrix_transpose().unwrap()).unwrap()
    }

    /// Returns the eigenvalues and eigenvectors of `matrices` that XLA computes in the data type of `matrices` from
    /// their lower triangles, converted to `f64`.
    fn compiled_decomposition(matrices: &CoreArray) -> Result<(CoreArray, CoreArray), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let matrices = replicated_array(
            &session,
            &domain_mesh(client, "x", 1),
            matrices.r#type().data_type(),
            &matrices.r#type().static_dimensions().unwrap(),
            &matrices.logical_bytes(),
        );
        let to_host = |output: Array| Ok::<_, Error>(output.copy_to_host()?.convert_element_type(DataType::F64)?);
        let (eigenvalues, eigenvectors) = matrices.hermitian_eigendecomposition_from_lower_triangle()?;
        let (eigenvalues, eigenvectors) = (to_host(eigenvalues)?, to_host(eigenvectors)?);

        // `NaN` differs from itself, so the serialized elements are compared.
        let only_eigenvalues = to_host(matrices.hermitian_eigenvalues_from_lower_triangle()?)?;
        assert_eq!(only_eigenvalues.logical_bytes(), eigenvalues.logical_bytes());
        Ok((eigenvalues, eigenvectors))
    }

    /// Asserts that `eigenvalues` and `eigenvectors` decompose the batch of symmetric `matrices`. The eigenvalues must
    /// match those of the reference backend, the eigenvectors must be orthonormal, and the matrices must scale them by
    /// the eigenvalues, all up to `tolerance`. Comparing the eigenvectors themselves is not possible because their
    /// signs are arbitrary.
    fn check_decomposition(
        matrices: &CoreArray,
        eigenvalues: &CoreArray,
        eigenvectors: &CoreArray,
        tolerance: f64,
    ) -> Result<(), Error> {
        assert_close(eigenvalues, &matrices.hermitian_eigenvalues()?, tolerance);

        let matmul = DotDimensionNumbers::new(vec![2], vec![1], vec![0], vec![0]);
        let columns = eigenvalues.broadcast(matrices.r#type().into_owned(), &[0, 2])?;
        assert_close(&matrices.dot(eigenvectors, &matmul)?, &eigenvectors.mul(&columns)?, tolerance);

        let matrices_type = matrices.r#type().into_owned();
        let dimensions = matrices_type.static_dimensions().unwrap();
        let order = dimensions[2];
        let elements = (0..dimensions.iter().product())
            .map(|index| if (index / order) % order == index % order { 1.0 } else { 0.0 })
            .collect::<Vec<_>>();
        let identity = CoreArray::from_elements(matrices_type, &elements)?;
        assert_close(&eigenvectors.matrix_transpose()?.dot(eigenvectors, &matmul)?, &identity, tolerance);
        Ok(())
    }

    #[test]
    fn test_hermitian_eigendecomposition_operation_lower() -> Result<(), Error> {
        let mut builder = ProgramBuilder::new();
        let input = builder.add_input(ArrayType::new_static(DataType::F64, [4, 3, 3]));
        let outputs = builder
            .add_instruction(HermitianEigendecompositionOperation::new(true), Vec::new(), vec![input], None)?
            .to_vec();
        let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            outputs,
            vec![Placeholder],
            vec![Placeholder, Placeholder],
        )?;
        assert_eq!(
            unproject_plain_program(program).to_rendered_mlir("main", &LoweringOptions::new())?,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<4x3x3xf64>) -> (tensor<4x3xf64>, tensor<4x3x3xf64>) {
                    %0 = stablehlo.transpose %arg0, dims = [0, 2, 1] : (tensor<4x3x3xf64>) -> tensor<4x3x3xf64>
                    %1 = stablehlo.iota dim = 1 : tensor<4x3x3xi32>
                    %2 = stablehlo.iota dim = 2 : tensor<4x3x3xi32>
                    %3 = stablehlo.compare LE, %2, %1, SIGNED : (tensor<4x3x3xi32>, tensor<4x3x3xi32>) -> tensor<4x3x3xi1>
                    %4 = stablehlo.select %3, %arg0, %0 : tensor<4x3x3xi1>, tensor<4x3x3xf64>
                    %5 = stablehlo.abs %4 : tensor<4x3x3xf64>
                    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f64>
                    %6 = stablehlo.reduce(%5 init: %cst) across dimensions = [1, 2] : (tensor<4x3x3xf64>, tensor<f64>) -> tensor<4xf64>
                     reducer(%arg1: tensor<f64>, %arg2: tensor<f64>)  {
                      %32 = stablehlo.maximum %arg1, %arg2 : tensor<f64>
                      %33 = stablehlo.compare NE, %arg1, %arg1, FLOAT : (tensor<f64>, tensor<f64>) -> tensor<i1>
                      %34 = stablehlo.compare NE, %arg2, %arg2, FLOAT : (tensor<f64>, tensor<f64>) -> tensor<i1>
                      %35 = stablehlo.select %34, %arg2, %32 : tensor<i1>, tensor<f64>
                      %36 = stablehlo.select %33, %arg1, %35 : tensor<i1>, tensor<f64>
                      stablehlo.return %36 : tensor<f64>
                    }
                    %7 = stablehlo.reduce_precision %6, format = e11m0 : tensor<4xf64>
                    %cst_0 = stablehlo.constant dense<2.2250738585072014E-308> : tensor<f64>
                    %8 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f64>) -> tensor<4xf64>
                    %cst_1 = stablehlo.constant dense<4.4942328371557898E+307> : tensor<f64>
                    %9 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f64>) -> tensor<4xf64>
                    %10 = stablehlo.clamp %8, %7, %9 : tensor<4xf64>
                    %cst_2 = stablehlo.constant dense<1.000000e+00> : tensor<f64>
                    %11 = stablehlo.broadcast_in_dim %cst_2, dims = [] : (tensor<f64>) -> tensor<4xf64>
                    %12 = stablehlo.divide %11, %10 : tensor<4xf64>
                    %13 = stablehlo.broadcast_in_dim %12, dims = [0] : (tensor<4xf64>) -> tensor<4x3x3xf64>
                    %14 = stablehlo.multiply %4, %13 : tensor<4x3x3xf64>
                    %15:2 = stablehlo.custom_call @Eigh(%14) {backend_config = "1,1,100,2.220446049250313e-16"} : (tensor<4x3x3xf64>) -> (tensor<4x3x3xf64>, tensor<4x3xf64>)
                    %16 = stablehlo.dot_general %14, %15#0, batching_dims = [0] x [0], contracting_dims = [2] x [1] : (tensor<4x3x3xf64>, tensor<4x3x3xf64>) -> tensor<4x3x3xf64>
                    %17 = stablehlo.broadcast_in_dim %15#1, dims = [0, 2] : (tensor<4x3xf64>) -> tensor<4x3x3xf64>
                    %18 = stablehlo.multiply %15#0, %17 : tensor<4x3x3xf64>
                    %19 = stablehlo.subtract %16, %18 : tensor<4x3x3xf64>
                    %20 = stablehlo.abs %19 : tensor<4x3x3xf64>
                    %cst_3 = stablehlo.constant dense<0.000000e+00> : tensor<f64>
                    %21 = stablehlo.reduce(%20 init: %cst_3) across dimensions = [1, 2] : (tensor<4x3x3xf64>, tensor<f64>) -> tensor<4xf64>
                     reducer(%arg1: tensor<f64>, %arg2: tensor<f64>)  {
                      %32 = stablehlo.maximum %arg1, %arg2 : tensor<f64>
                      %33 = stablehlo.compare NE, %arg1, %arg1, FLOAT : (tensor<f64>, tensor<f64>) -> tensor<i1>
                      %34 = stablehlo.compare NE, %arg2, %arg2, FLOAT : (tensor<f64>, tensor<f64>) -> tensor<i1>
                      %35 = stablehlo.select %34, %arg2, %32 : tensor<i1>, tensor<f64>
                      %36 = stablehlo.select %33, %arg1, %35 : tensor<i1>, tensor<f64>
                      stablehlo.return %36 : tensor<f64>
                    }
                    %cst_4 = stablehlo.constant dense<3.000000e-06> : tensor<f64>
                    %22 = stablehlo.broadcast_in_dim %cst_4, dims = [] : (tensor<f64>) -> tensor<4xf64>
                    %23 = stablehlo.compare LE, %21, %22, FLOAT : (tensor<4xf64>, tensor<4xf64>) -> tensor<4xi1>
                    %24 = stablehlo.broadcast_in_dim %10, dims = [0] : (tensor<4xf64>) -> tensor<4x3xf64>
                    %25 = stablehlo.multiply %15#1, %24 : tensor<4x3xf64>
                    %26 = stablehlo.broadcast_in_dim %23, dims = [0] : (tensor<4xi1>) -> tensor<4x3xi1>
                    %cst_5 = stablehlo.constant dense<0x7FF8000000000000> : tensor<f64>
                    %27 = stablehlo.broadcast_in_dim %cst_5, dims = [] : (tensor<f64>) -> tensor<4x3xf64>
                    %28 = stablehlo.select %26, %25, %27 : tensor<4x3xi1>, tensor<4x3xf64>
                    %29 = stablehlo.broadcast_in_dim %23, dims = [0] : (tensor<4xi1>) -> tensor<4x3x3xi1>
                    %cst_6 = stablehlo.constant dense<0x7FF8000000000000> : tensor<f64>
                    %30 = stablehlo.broadcast_in_dim %cst_6, dims = [] : (tensor<f64>) -> tensor<4x3x3xf64>
                    %31 = stablehlo.select %29, %15#0, %30 : tensor<4x3x3xi1>, tensor<4x3x3xf64>
                    return %28, %31 : tensor<4x3xf64>, tensor<4x3x3xf64>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_hermitian_eigendecomposition_operation_lower_matches_reference_backend() -> Result<(), Error> {
        // TODO(eaplatanios): Tighten the tolerance for `f64` once the native artifacts contain
        //  `xla-eigh-rotation-threshold.patch`.
        for order in [1, 2, 5, 16] {
            let matrices = test_matrices(2, order);
            for (data_type, tolerance) in [(DataType::F32, 1e-5), (DataType::F64, 1e-7)] {
                let (eigenvalues, eigenvectors) = compiled_decomposition(&matrices.convert_element_type(data_type)?)?;
                check_decomposition(&matrices, &eigenvalues, &eigenvectors, tolerance)?;
            }
        }

        // The elements above the diagonal are not read.
        let matrix = CoreArray::matrix(2, 2, vec![2.0, f64::NAN, 1.0, 2.0])?;
        let (eigenvalues, _) = compiled_decomposition(&matrix)?;
        assert_close(&eigenvalues, &CoreArray::vector(vec![1.0, 3.0])?, 1e-14);
        Ok(())
    }

    #[test]
    fn test_hermitian_eigendecomposition_operation_lower_repeated_eigenvalues() -> Result<(), Error> {
        // The eigenvalues of these matrices are 0, 0 and 0, 1, 1 and 1, and 1, 1 and 4.
        let elements =
            [[0.0; 9], [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], [2.0, 1.0, 1.0, 1.0, 2.0, 1.0, 1.0, 1.0, 2.0]];
        let matrices = CoreArray::from_elements(ArrayType::new_static(DataType::F64, [3, 3, 3]), &elements.concat())?;
        let (eigenvalues, eigenvectors) = compiled_decomposition(&matrices)?;
        check_decomposition(&matrices, &eigenvalues, &eigenvectors, 1e-7)?;

        // The basis of the eigenvectors of equal eigenvalues is arbitrary, but the projector onto the space that they
        // span is unique.
        let basis = eigenvectors.slice_axis(0, 2, 3, 1)?.slice_axis(2, 0, 2, 1)?;
        let projector = [2.0, -1.0, -1.0, -1.0, 2.0, -1.0, -1.0, -1.0, 2.0].map(|element| element / 3.0);
        let matmul = DotDimensionNumbers::new(vec![2], vec![1], vec![0], vec![0]);
        assert_close(
            &basis.dot(&basis.matrix_transpose()?, &matmul)?,
            &CoreArray::from_elements(ArrayType::new_static(DataType::F64, [1, 3, 3]), &projector)?,
            1e-7,
        );
        Ok(())
    }

    #[test]
    fn test_hermitian_eigendecomposition_operation_lower_extreme_magnitudes() -> Result<(), Error> {
        // The squares of the scaled elements overflow or underflow. The range of the exponents of `f64` is eight times
        // that of `f32`.
        let matrices = test_matrices(2, 4);
        for (data_type, factor, tolerance) in [(DataType::F32, 1, 1e-5), (DataType::F64, 8, 1e-7)] {
            let scales = |shape: &[usize], sign: i32| {
                let count = shape.iter().product::<usize>() / 2;
                let elements = [-100, 100].iter().flat_map(|exponent| vec![2f64.powi(sign * factor * exponent); count]);
                CoreArray::from_elements(
                    ArrayType::new_static(DataType::F64, shape.to_vec()),
                    &elements.collect::<Vec<_>>(),
                )
            };
            let scaled = matrices.mul(&scales(&[2, 4, 4], 1)?)?.convert_element_type(data_type)?;
            let (eigenvalues, eigenvectors) = compiled_decomposition(&scaled)?;
            check_decomposition(&matrices, &eigenvalues.mul(&scales(&[2, 4], -1)?)?, &eigenvectors, tolerance)?;
        }
        Ok(())
    }

    #[test]
    fn test_hermitian_eigendecomposition_operation_lower_not_finite() -> Result<(), Error> {
        // Every output for the first two matrices is `NaN`, while the last matrix is not affected.
        let matrices = test_matrices(3, 3);
        let mut elements = matrices.elements::<f64>()?;
        elements[3] = f64::NAN;
        elements[9] = f64::INFINITY;
        for data_type in [DataType::F32, DataType::F64] {
            let input = CoreArray::from_elements(ArrayType::new_static(DataType::F64, [3, 3, 3]), &elements)?;
            let (eigenvalues, eigenvectors) = compiled_decomposition(&input.convert_element_type(data_type)?)?;
            for output in [&eigenvalues, &eigenvectors] {
                let failed = output.slice_axis(0, 0, 2, 1)?;
                assert!(failed.elements::<f64>()?.iter().all(|element| element.is_nan()));
            }
            check_decomposition(
                &matrices.slice_axis(0, 2, 3, 1)?,
                &eigenvalues.slice_axis(0, 2, 3, 1)?,
                &eigenvectors.slice_axis(0, 2, 3, 1)?,
                1e-5,
            )?;
        }
        Ok(())
    }

    #[test]
    fn test_hermitian_eigendecomposition_operation_lower_large() -> Result<(), Error> {
        // The check for convergence must not reject the rounding errors of large matrices.
        let matrices = test_matrices(1, 150);
        for (data_type, tolerance) in [(DataType::F32, 1e-3), (DataType::F64, 1e-5)] {
            let (eigenvalues, eigenvectors) = compiled_decomposition(&matrices.convert_element_type(data_type)?)?;
            check_decomposition(&matrices, &eigenvalues, &eigenvectors, tolerance)?;
        }
        Ok(())
    }

    #[test]
    fn test_hermitian_eigendecomposition_operation_lower_empty() -> Result<(), Error> {
        for (batch_size, order) in [(0, 2), (1, 0)] {
            let matrices = test_matrices(batch_size, order);
            assert_eq!(compiled_decomposition(&matrices)?, matrices.hermitian_eigendecomposition()?);
        }
        Ok(())
    }

    #[test]
    fn test_hermitian_eigendecomposition_operation_lower_sharded_batch() -> Result<(), Error> {
        // Each device decomposes only the matrices that it holds, although the outputs have different ranks.
        let client = cpu_client(2);
        let session = Session::builder().client(client).build()?;
        let mesh = two_device_mesh(client, MeshAxisType::Explicit);
        let sharding = Sharding::new(
            mesh.logical_mesh().clone(),
            vec![ShardingDimension::sharded(["x"]), ShardingDimension::Replicated, ShardingDimension::Replicated],
        )?;
        let matrices = test_matrices(4, 3);
        let input_type = matrices.r#type().into_owned().with_sharding(sharding)?;
        let input =
            Array::from_host_buffer(&session, input_type.clone(), mesh.clone(), None, matrices.logical_bytes())?;
        let function: CompiledFunction<ArrayType, (ArrayType, ArrayType)> = compile(
            // The traced closure of `compile` is infallible, so it unwraps.
            |input: ArrayCompilationTracer| input.hermitian_eigendecomposition().unwrap(),
            input_type,
            &session,
            CompilationOptions::new(mesh),
        )?;
        assert_no_collectives(&function.executable().compiled_program().optimized()?);

        let (eigenvalues, eigenvectors) = function.executable().execute(&session, input)?;
        check_decomposition(&matrices, &eigenvalues.copy_to_host()?, &eigenvectors.copy_to_host()?, 1e-7)
    }
}
