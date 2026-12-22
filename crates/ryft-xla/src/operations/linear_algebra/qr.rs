use ryft_core::macros::check_count;
use ryft_core::{ArrayType, QrOperation};
use ryft_mlir::dialects::stable_hlo;
use ryft_mlir::{
    Block, BlockRef, Context as MlirContext, LocationRef, Operation as MlirOperation, Value as MlirValue, ValueRef,
};

use crate::{ArrayTypeLoweringExtension, Error, LowerableOperation, LoweringContext, ProgramLoweringOperation};

use super::{lower_batch, lower_index_mask, lower_scaling};

impl LowerableOperation for QrOperation {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        check_count!("input", input_values, 1, ProgramError);
        check_count!("output", output_types, 2, ProgramError);
        let mlir_context = context.mlir_context();
        let location = context.location();

        lower_batch(
            context,
            input_values[0],
            &input_types[0],
            output_types,
            |block, input, input_type, output_types| {
                lower_factors(input, input_type, output_types, block, mlir_context, location)
            },
        )
    }
}

/// Lowers the QR decomposition of `input`, a batch of matrices of type `input_type`, and returns factors of types
/// `output_types`.
fn lower_factors<'b, 'c: 'b, 't: 'c>(
    input: ValueRef<'b, 'c, 't>,
    input_type: &ArrayType,
    output_types: &[ArrayType],
    block: &mut BlockRef<'b, 'c, 't>,
    mlir_context: &'c MlirContext<'t>,
    location: LocationRef<'c, 't>,
) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
    let (q_type, r_type) = (&output_types[0], &output_types[1]);
    let r_dimensions = r_type.static_dimensions().unwrap();
    let dimensions = input_type.static_dimensions().unwrap();
    let [batch_dimensions @ .., rows, columns] = dimensions.as_slice() else { unreachable!() };
    let (rows, columns) = (*rows, *columns);
    let data_type = input_type.data_type();
    let rank = dimensions.len();
    let row_axis = batch_dimensions.len();
    let column_axis = row_axis + 1;
    let start_indices = vec![0; rank];
    let strides = vec![1; rank];

    // XLA squares the elements of each column without scaling them, which overflows or underflows for elements with
    // extreme magnitudes. Scaling a column of the input only scales the same column of `R`, so every column has its
    // own scale.
    let (input, scale) = lower_scaling(input, input_type, &[row_axis], block, location)?;

    // The first result holds `R` in its upper triangle and the vectors of the Householder reflections below it.
    // The second one holds the coefficients of the reflections.
    let custom_call = |target: &str, inputs: &[ValueRef<'b, 'c, 't>], output_types: &[ArrayType]| {
        let output_types = output_types
            .iter()
            .map(|output_type| output_type.lower(mlir_context, location))
            .collect::<Result<Vec<_>, _>>()?;
        Ok::<_, Error>(stable_hlo::custom_call(
            inputs,
            target,
            false,
            None,
            stable_hlo::CustomCallApiVersion::Original,
            &[],
            None,
            &[],
            None,
            &output_types,
            location,
        )?)
    };

    let mut coefficient_dimensions = batch_dimensions.to_vec();
    coefficient_dimensions.push(rows.min(columns));
    let decomposition = block.append_operation(custom_call(
        "Qr",
        &[input],
        &[input_type.clone(), ArrayType::new_static(data_type, coefficient_dimensions)],
    )?)?;
    let factors = decomposition.result(0)?.as_ref();
    let coefficients = decomposition.result(1)?.as_ref();

    // The product of the reflections has the shape of the matrix that holds their vectors, which must therefore have
    // the shape of `Q`. The columns that a full `Q` adds have no reflections, so their contents do not matter.
    let order = r_dimensions[row_axis];
    let vectors = if columns > order {
        let limits = q_type.static_dimensions().unwrap();
        block
            .append_operation(stable_hlo::slice(factors, &start_indices, &limits, &strides, location)?)?
            .result(0)?
            .as_ref()
    } else if columns < order {
        let mut padding = vec![0; rank];
        padding[column_axis] = (order - columns) as i64;
        let zero = ArrayType::scalar(data_type).lower_f64_splat(0.0, block, location)?;
        block
            .append_operation(stable_hlo::pad(factors, zero, &vec![0; rank], &padding, &vec![0; rank], location)?)?
            .result(0)?
            .as_ref()
    } else {
        factors
    };

    let q = block.append_operation(custom_call(
        "ProductOfElementaryHouseholderReflectors",
        &[vectors, coefficients],
        std::slice::from_ref(q_type),
    )?)?;

    let r = if rows > order {
        block
            .append_operation(stable_hlo::slice(factors, &start_indices, &r_dimensions, &strides, location)?)?
            .result(0)?
            .as_ref()
    } else {
        factors
    };

    let r_scale = block.append_operation(stable_hlo::broadcast(
        scale,
        r_type.lower(mlir_context, location)?,
        &(0..row_axis).chain([column_axis]).collect::<Vec<_>>(),
        location,
    )?)?;

    let r = block.append_operation(stable_hlo::multiply(r, r_scale.result(0)?.as_ref(), location)?)?;
    let mask = lower_index_mask(r_type, stable_hlo::ComparisonDirection::GreaterThanOrEqual, block, location)?;
    let zeros = r_type.lower_f64_splat(0.0, block, location)?;
    let r = block.append_operation(stable_hlo::select(mask, r.result(0)?.as_ref(), zeros, location)?)?;

    Ok(vec![q.result(0)?.as_ref(), r.result(0)?.as_ref()])
}

#[cfg(test)]
mod tests {
    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use ryft_core::{
        Abs, Array as CoreArray, ConvertElementType, DataType, Device, DeviceMesh, Div, Dot, DotDimensionNumbers,
        FactorKind, LogicalMesh, MeshAxis, MeshAxisType, Mul, Placeholder, Qr, Reshard, ShardMapOptions, Sharding,
        ShardingDimension, Slice, Transpose, Typed, shard_map,
    };

    use crate::lowering::tests::{ProgramBuilder, unproject_plain_program};
    use crate::operations::linear_algebra::tests::{assert_close, assert_no_collectives, test_array};
    use crate::sessions::tests::{domain_mesh, two_device_mesh};
    use crate::tests::{cpu_client, execution_client, replicated_array};
    use crate::{
        Array, ArrayCompilationTracer, ArrayConstant, CompilationOptions, CompiledFunction, FromPjrt, LoweringOptions,
        ProgramLoweringExtension, Session, compile, stage,
    };

    use super::*;

    /// Returns the factors of `matrices` that XLA computes in the data type of `matrices`, converted to `f64`.
    fn compiled_factors(matrices: &CoreArray, factors: FactorKind) -> Result<(CoreArray, CoreArray), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let matrices = replicated_array(
            &session,
            &domain_mesh(client, "x", 1),
            matrices.r#type().data_type(),
            &matrices.r#type().static_dimensions().unwrap(),
            &matrices.logical_bytes(),
        );
        let (q, r) = matrices.qr(factors)?;
        let to_host = |factor: Array| Ok::<_, Error>(factor.copy_to_host()?.convert_element_type(DataType::F64)?);
        Ok((to_host(q)?, to_host(r)?))
    }

    #[test]
    fn test_qr_operation_lower() -> Result<(), Error> {
        let mut builder = ProgramBuilder::new();
        let input = builder.add_input(ArrayType::new_static(DataType::F64, [4, 3, 2]));
        let factors = builder
            .add_instruction(QrOperation::new(FactorKind::Reduced), Vec::new(), vec![input], None)?
            .to_vec();
        let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            factors,
            vec![Placeholder],
            vec![Placeholder, Placeholder],
        )?;
        assert_eq!(
            unproject_plain_program(program).to_rendered_mlir("main", &LoweringOptions::new())?,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<4x3x2xf64>) -> (tensor<4x3x2xf64>, tensor<4x2x2xf64>) {
                    %0 = stablehlo.abs %arg0 : tensor<4x3x2xf64>
                    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f64>
                    %1 = stablehlo.reduce(%0 init: %cst) across dimensions = [1] : (tensor<4x3x2xf64>, tensor<f64>) -> tensor<4x2xf64>
                     reducer(%arg1: tensor<f64>, %arg2: tensor<f64>)  {
                      %20 = stablehlo.maximum %arg1, %arg2 : tensor<f64>
                      %21 = stablehlo.compare NE, %arg1, %arg1, FLOAT : (tensor<f64>, tensor<f64>) -> tensor<i1>
                      %22 = stablehlo.compare NE, %arg2, %arg2, FLOAT : (tensor<f64>, tensor<f64>) -> tensor<i1>
                      %23 = stablehlo.select %22, %arg2, %20 : tensor<i1>, tensor<f64>
                      %24 = stablehlo.select %21, %arg1, %23 : tensor<i1>, tensor<f64>
                      stablehlo.return %24 : tensor<f64>
                    }
                    %2 = stablehlo.reduce_precision %1, format = e11m0 : tensor<4x2xf64>
                    %cst_0 = stablehlo.constant dense<2.2250738585072014E-308> : tensor<f64>
                    %3 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f64>) -> tensor<4x2xf64>
                    %cst_1 = stablehlo.constant dense<4.4942328371557898E+307> : tensor<f64>
                    %4 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f64>) -> tensor<4x2xf64>
                    %5 = stablehlo.clamp %3, %2, %4 : tensor<4x2xf64>
                    %cst_2 = stablehlo.constant dense<1.000000e+00> : tensor<f64>
                    %6 = stablehlo.broadcast_in_dim %cst_2, dims = [] : (tensor<f64>) -> tensor<4x2xf64>
                    %7 = stablehlo.divide %6, %5 : tensor<4x2xf64>
                    %8 = stablehlo.broadcast_in_dim %7, dims = [0, 2] : (tensor<4x2xf64>) -> tensor<4x3x2xf64>
                    %9 = stablehlo.multiply %arg0, %8 : tensor<4x3x2xf64>
                    %10:2 = stablehlo.custom_call @Qr(%9) : (tensor<4x3x2xf64>) -> (tensor<4x3x2xf64>, tensor<4x2xf64>)
                    %11 = stablehlo.custom_call @ProductOfElementaryHouseholderReflectors(%10#0, %10#1) : (tensor<4x3x2xf64>, tensor<4x2xf64>) -> tensor<4x3x2xf64>
                    %12 = stablehlo.slice %10#0 [0:4, 0:2, 0:2] : (tensor<4x3x2xf64>) -> tensor<4x2x2xf64>
                    %13 = stablehlo.broadcast_in_dim %5, dims = [0, 2] : (tensor<4x2xf64>) -> tensor<4x2x2xf64>
                    %14 = stablehlo.multiply %12, %13 : tensor<4x2x2xf64>
                    %15 = stablehlo.iota dim = 1 : tensor<4x2x2xi32>
                    %16 = stablehlo.iota dim = 2 : tensor<4x2x2xi32>
                    %17 = stablehlo.compare GE, %16, %15, SIGNED : (tensor<4x2x2xi32>, tensor<4x2x2xi32>) -> tensor<4x2x2xi1>
                    %cst_3 = stablehlo.constant dense<0.000000e+00> : tensor<f64>
                    %18 = stablehlo.broadcast_in_dim %cst_3, dims = [] : (tensor<f64>) -> tensor<4x2x2xf64>
                    %19 = stablehlo.select %17, %14, %18 : tensor<4x2x2xi1>, tensor<4x2x2xf64>
                    return %11, %19 : tensor<4x3x2xf64>, tensor<4x2x2xf64>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_qr_operation_lower_matches_reference_backend() -> Result<(), Error> {
        for shape in [[2, 5, 3], [2, 3, 5], [2, 4, 4]] {
            let matrices = test_array(&shape);
            for factors in [FactorKind::Reduced, FactorKind::Full] {
                let (expected_q, expected_r) = matrices.qr(factors)?;
                for (data_type, tolerance) in [(DataType::F32, 1e-5), (DataType::F64, 1e-13)] {
                    let (q, r) = compiled_factors(&matrices.convert_element_type(data_type)?, factors)?;
                    assert_close(&q, &expected_q, tolerance);
                    assert_close(&r, &expected_r, tolerance);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn test_qr_operation_lower_rank_deficient() -> Result<(), Error> {
        // The matrices have ranks 0 and 1. Their factors are not unique, so only their properties are checked.
        let elements = [vec![0.0; 6], vec![1.0, 2.0, 2.0, 4.0, 3.0, 6.0]].concat();
        let matrices = CoreArray::from_elements(ArrayType::new_static(DataType::F64, [2, 3, 2]), &elements)?;
        let (q, r) = compiled_factors(&matrices, FactorKind::Full)?;
        let matmul = DotDimensionNumbers::new(vec![2], vec![1], vec![0], vec![0]);
        assert_close(&q.dot(&r, &matmul)?, &matrices, 1e-14);
        let identity = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0].repeat(2);
        let identity = CoreArray::from_elements(ArrayType::new_static(DataType::F64, [2, 3, 3]), &identity)?;
        assert_close(&q.matrix_transpose()?.dot(&q, &matmul)?, &identity, 1e-14);
        Ok(())
    }

    #[test]
    fn test_qr_operation_lower_divided_input() -> Result<(), Error> {
        // XLA combines consecutive divisions, so dividing the columns by their scales would divide the original input
        // by products that underflow or overflow. The columns of `R` have the norms of those of the quotient.
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let input_type = ArrayType::new_static(DataType::F32, [2, 2]);
        let function: CompiledFunction<(ArrayType, ArrayType), ArrayType> = compile(
            // The traced closure of `compile` is infallible, so it unwraps.
            |(dividend, divisor): (ArrayCompilationTracer, ArrayCompilationTracer)| {
                dividend.div(&divisor).unwrap().qr(FactorKind::Reduced).unwrap().1.abs().unwrap()
            },
            (input_type.clone(), input_type),
            &session,
            CompilationOptions::new(mesh.clone()),
        )?;
        for (dividend, divisor, expected) in [
            ([3.0, 0.0, 4.0, 0.0], [0.5, 0.5, 0.5, 0.5], [10.0, 0.0, 0.0, 0.0]),
            ([0.0, 0.0, 1e-20, 0.0], [1e-30, 1.0, 1.0, 1.0], [1e-20, 0.0, 0.0, 0.0]),
            ([3e38, 0.0, 4e4, 0.0], [1e34, 1.0, 1.0, 1.0], [5e4, 0.0, 0.0, 0.0]),
        ] {
            let input = |elements: [f64; 4]| -> Result<Array, Error> {
                let elements = CoreArray::matrix(2, 2, elements.to_vec())?.convert_element_type(DataType::F32)?;
                Ok(replicated_array(&session, &mesh, DataType::F32, &[2, 2], &elements.logical_bytes()))
            };
            let r = function.executable().execute(&session, (input(dividend)?, input(divisor)?))?;
            let r = r.copy_to_host()?.convert_element_type(DataType::F64)?;
            assert_close(&r, &CoreArray::matrix(2, 2, expected.to_vec())?, 1e-6 * expected[0]);
        }
        Ok(())
    }

    #[test]
    fn test_qr_operation_lower_extreme_magnitudes() -> Result<(), Error> {
        // The squares of the scaled elements overflow or underflow, partly only in some columns. Scaling a column of a
        // matrix only scales the same column of `R`. The range of the exponents of `f64` is eight times that of `f32`.
        let matrices = test_array(&[3, 3, 2]);
        let (expected_q, expected_r) = matrices.qr(FactorKind::Reduced)?;
        for (data_type, factor, tolerance) in [(DataType::F32, 1, 1e-5), (DataType::F64, 8, 1e-13)] {
            let scales = |rows: usize, sign: i32| {
                let exponents = [[-100, -100], [100, 100], [-63, 0]];
                let elements = exponents.iter().flat_map(|exponents| exponents.repeat(rows));
                let elements = elements.map(|exponent| 2f64.powi(sign * factor * exponent)).collect::<Vec<_>>();
                CoreArray::from_elements(ArrayType::new_static(DataType::F64, [3, rows, 2]), &elements)
            };
            let scaled = matrices.mul(&scales(3, 1)?)?.convert_element_type(data_type)?;
            let (q, r) = compiled_factors(&scaled, FactorKind::Reduced)?;
            assert_close(&q, &expected_q, tolerance);
            assert_close(&r.mul(&scales(2, -1)?)?, &expected_r, tolerance);
        }
        Ok(())
    }

    #[test]
    fn test_qr_operation_lower_not_finite() -> Result<(), Error> {
        // Only the factors of the first matrix are affected.
        let matrices = test_array(&[2, 3, 2]);
        let mut elements = matrices.elements::<f64>()?;
        elements[2] = f64::NAN;
        let (expected_q, expected_r) = matrices.qr(FactorKind::Reduced)?;
        let matrices = CoreArray::from_elements(ArrayType::new_static(DataType::F64, [2, 3, 2]), &elements)?;
        let (q, r) = compiled_factors(&matrices, FactorKind::Reduced)?;
        for (factor, expected) in [(q, expected_q), (r, expected_r)] {
            assert!(factor.slice_axis(0, 0, 1, 1)?.elements::<f64>()?.iter().any(|element| element.is_nan()));
            assert_close(&factor.slice_axis(0, 1, 2, 1)?, &expected.slice_axis(0, 1, 2, 1)?, 1e-13);
        }
        Ok(())
    }

    #[test]
    fn test_qr_operation_lower_large() -> Result<(), Error> {
        // XLA decomposes matrices with more than 128 columns in blocks.
        let matrix = test_array(&[200, 150]);
        let (expected_q, expected_r) = matrix.qr(FactorKind::Reduced)?;
        let (q, r) = compiled_factors(&matrix, FactorKind::Reduced)?;
        assert_close(&q, &expected_q, 1e-11);
        assert_close(&r, &expected_r, 1e-11);
        Ok(())
    }

    #[test]
    fn test_qr_operation_lower_empty() -> Result<(), Error> {
        for shape in [[0, 2, 2], [1, 0, 2], [1, 2, 0]] {
            for factors in [FactorKind::Reduced, FactorKind::Full] {
                let matrices = test_array(&shape);
                assert_eq!(compiled_factors(&matrices, factors)?, matrices.qr(factors)?);
            }
        }
        Ok(())
    }

    #[test]
    fn test_qr_operation_lower_sharded_batch() -> Result<(), Error> {
        let client = cpu_client(2);
        let session = Session::builder().client(client).build()?;
        let mesh = two_device_mesh(client, MeshAxisType::Explicit);
        let sharding = Sharding::new(
            mesh.logical_mesh().clone(),
            vec![ShardingDimension::sharded(["x"]), ShardingDimension::Replicated, ShardingDimension::Replicated],
        )
        .unwrap();
        let matrices = test_array(&[4, 2, 3]);
        let input_type = matrices.r#type().into_owned().with_sharding(sharding).unwrap();
        let lowered = stage::<ArrayType, (ArrayType, ArrayType), _>(
            |input: ArrayCompilationTracer| input.qr(FactorKind::Reduced).unwrap(),
            input_type.clone(),
            CompilationOptions::new(mesh.clone()),
        )?
        .into_inner()
        .lower(&session)?;
        assert_eq!(
            lowered.lowered_program().stable_hlo(),
            indoc! {r#"
                module {
                  sdy.mesh @mesh = <["x"=2]>
                  func.func @main(%arg0: tensor<4x2x3xf64> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}, {}]>}) -> (tensor<4x2x2xf64> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}, {}]>}, tensor<4x2x3xf64> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}, {}]>}) {
                    %0:2 = sdy.manual_computation(%arg0) in_shardings=[<@mesh, [{"x"}, {}, {}]>] out_shardings=[<@mesh, [{"x"}, {}, {}]>, <@mesh, [{"x"}, {}, {}]>] manual_axes={"x"} (%arg1: tensor<2x2x3xf64>) {
                      %1 = stablehlo.abs %arg1 : tensor<2x2x3xf64>
                      %cst = stablehlo.constant dense<0.000000e+00> : tensor<f64>
                      %2 = stablehlo.reduce(%1 init: %cst) across dimensions = [1] : (tensor<2x2x3xf64>, tensor<f64>) -> tensor<2x3xf64>
                       reducer(%arg2: tensor<f64>, %arg3: tensor<f64>)  {
                        %21 = stablehlo.maximum %arg2, %arg3 : tensor<f64>
                        %22 = stablehlo.compare NE, %arg2, %arg2, FLOAT : (tensor<f64>, tensor<f64>) -> tensor<i1>
                        %23 = stablehlo.compare NE, %arg3, %arg3, FLOAT : (tensor<f64>, tensor<f64>) -> tensor<i1>
                        %24 = stablehlo.select %23, %arg3, %21 : tensor<i1>, tensor<f64>
                        %25 = stablehlo.select %22, %arg2, %24 : tensor<i1>, tensor<f64>
                        stablehlo.return %25 : tensor<f64>
                      }
                      %3 = stablehlo.reduce_precision %2, format = e11m0 : tensor<2x3xf64>
                      %cst_0 = stablehlo.constant dense<2.2250738585072014E-308> : tensor<f64>
                      %4 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f64>) -> tensor<2x3xf64>
                      %cst_1 = stablehlo.constant dense<4.4942328371557898E+307> : tensor<f64>
                      %5 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f64>) -> tensor<2x3xf64>
                      %6 = stablehlo.clamp %4, %3, %5 : tensor<2x3xf64>
                      %cst_2 = stablehlo.constant dense<1.000000e+00> : tensor<f64>
                      %7 = stablehlo.broadcast_in_dim %cst_2, dims = [] : (tensor<f64>) -> tensor<2x3xf64>
                      %8 = stablehlo.divide %7, %6 : tensor<2x3xf64>
                      %9 = stablehlo.broadcast_in_dim %8, dims = [0, 2] : (tensor<2x3xf64>) -> tensor<2x2x3xf64>
                      %10 = stablehlo.multiply %arg1, %9 : tensor<2x2x3xf64>
                      %11:2 = stablehlo.custom_call @Qr(%10) : (tensor<2x2x3xf64>) -> (tensor<2x2x3xf64>, tensor<2x2xf64>)
                      %12 = stablehlo.slice %11#0 [0:2, 0:2, 0:2] : (tensor<2x2x3xf64>) -> tensor<2x2x2xf64>
                      %13 = stablehlo.custom_call @ProductOfElementaryHouseholderReflectors(%12, %11#1) : (tensor<2x2x2xf64>, tensor<2x2xf64>) -> tensor<2x2x2xf64>
                      %14 = stablehlo.broadcast_in_dim %6, dims = [0, 2] : (tensor<2x3xf64>) -> tensor<2x2x3xf64>
                      %15 = stablehlo.multiply %11#0, %14 : tensor<2x2x3xf64>
                      %16 = stablehlo.iota dim = 1 : tensor<2x2x3xi32>
                      %17 = stablehlo.iota dim = 2 : tensor<2x2x3xi32>
                      %18 = stablehlo.compare GE, %17, %16, SIGNED : (tensor<2x2x3xi32>, tensor<2x2x3xi32>) -> tensor<2x2x3xi1>
                      %cst_3 = stablehlo.constant dense<0.000000e+00> : tensor<f64>
                      %19 = stablehlo.broadcast_in_dim %cst_3, dims = [] : (tensor<f64>) -> tensor<2x2x3xf64>
                      %20 = stablehlo.select %18, %15, %19 : tensor<2x2x3xi1>, tensor<2x2x3xf64>
                      sdy.return %13, %20 : tensor<2x2x2xf64>, tensor<2x2x3xf64>
                    } : (tensor<4x2x3xf64>) -> (tensor<4x2x2xf64>, tensor<4x2x3xf64>)
                    return %0#0, %0#1 : tensor<4x2x2xf64>, tensor<4x2x3xf64>
                  }
                }
            "#},
        );

        assert_no_collectives(&lowered.compile(&session)?.program().optimized()?);

        let input = Array::from_host_buffer(&session, input_type, mesh, None, matrices.logical_bytes())?;
        let (q, r) = input.qr(FactorKind::Reduced)?;
        let (expected_q, expected_r) = matrices.qr(FactorKind::Reduced)?;
        assert_close(&q.copy_to_host()?, &expected_q, 1e-13);
        assert_close(&r.copy_to_host()?, &expected_r, 1e-13);
        Ok(())
    }

    #[test]
    fn test_qr_operation_lower_sharded_batch_over_manual_axes() -> Result<(), Error> {
        // The batch is sharded over a manual and an explicit axis. A region around the decomposition binds the first.
        let client = cpu_client(4);
        let session = Session::builder().client(client).build()?;
        let logical_mesh = LogicalMesh::new(vec![
            MeshAxis::new("m", 2, MeshAxisType::Manual)?,
            MeshAxis::new("x", 2, MeshAxisType::Explicit)?,
        ])?;
        let devices =
            client.addressable_devices()?.into_iter().map(Device::from_pjrt).collect::<Result<Vec<_>, _>>()?;
        let mesh = DeviceMesh::new(logical_mesh.clone(), devices)?;
        let sharding = Sharding::new(
            logical_mesh.clone(),
            vec![ShardingDimension::sharded(["m", "x"]), ShardingDimension::Replicated, ShardingDimension::Replicated],
        )?;
        let matrices = test_array(&[4, 3, 2]);
        let (expected_q, expected_r) = matrices.qr(FactorKind::Reduced)?;
        let input_type = matrices.r#type().into_owned().with_sharding(sharding.clone())?;
        let input =
            Array::from_host_buffer(&session, input_type.clone(), mesh.clone(), None, matrices.logical_bytes())?;
        for in_region in [false, true] {
            let (logical_mesh, sharding) = (logical_mesh.clone(), sharding.clone());
            let function: CompiledFunction<ArrayType, (ArrayType, ArrayType)> = compile(
                // The traced closure of `compile` is infallible, so it unwraps.
                move |input: ArrayCompilationTracer| {
                    if !in_region {
                        return input.qr(FactorKind::Reduced).unwrap();
                    }
                    shard_map(
                        |input| input.qr(FactorKind::Reduced),
                        input,
                        logical_mesh,
                        sharding.clone(),
                        (sharding.clone(), sharding),
                        ShardMapOptions::new().with_manual_axes(["m"]),
                    )
                    .unwrap()
                },
                input_type.clone(),
                &session,
                CompilationOptions::new(mesh.clone()),
            )?;
            assert_no_collectives(&function.executable().compiled_program().optimized()?);

            let (q, r) = function.executable().execute(&session, input.clone())?;
            assert_close(&q.copy_to_host()?, &expected_q, 1e-13);
            assert_close(&r.copy_to_host()?, &expected_r, 1e-13);
        }
        Ok(())
    }

    #[test]
    fn test_qr_operation_lower_unevenly_sharded_batch() -> Result<(), Error> {
        // Two devices cannot hold equal parts of three matrices.
        let client = cpu_client(2);
        let session = Session::builder().client(client).build()?;
        let mesh = two_device_mesh(client, MeshAxisType::Explicit);
        let replicated = Sharding::replicated(mesh.logical_mesh().clone(), 3);
        let sharded = replicated.with_dimensions(vec![
            ShardingDimension::sharded(["x"]),
            ShardingDimension::Replicated,
            ShardingDimension::Replicated,
        ])?;
        let matrices = test_array(&[3, 3, 2]);
        let (expected_q, expected_r) = matrices.qr(FactorKind::Reduced)?;
        let input_type = matrices.r#type().into_owned().with_sharding(replicated.clone())?;
        let input =
            Array::from_host_buffer(&session, input_type.clone(), mesh.clone(), None, matrices.logical_bytes())?;
        let function: CompiledFunction<ArrayType, (ArrayType, ArrayType)> = compile(
            // The traced closure of `compile` is infallible, so it unwraps.
            move |input: ArrayCompilationTracer| {
                let (q, r) = input.reshard(&sharded).unwrap().qr(FactorKind::Reduced).unwrap();
                (q.reshard(&replicated).unwrap(), r.reshard(&replicated).unwrap())
            },
            input_type,
            &session,
            CompilationOptions::new(mesh),
        )?;
        let (q, r) = function.executable().execute(&session, input)?;
        assert_close(&q.copy_to_host()?, &expected_q, 1e-13);
        assert_close(&r.copy_to_host()?, &expected_r, 1e-13);
        Ok(())
    }
}
