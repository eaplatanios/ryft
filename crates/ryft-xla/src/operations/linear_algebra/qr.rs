use ryft_core::macros::check_count;
use ryft_core::{ArrayType, DataType, QrOperation, ReductionKind};
use ryft_mlir::dialects::stable_hlo;
use ryft_mlir::{
    Block, BlockRef, Context as MlirContext, LocationRef, Operation as MlirOperation, Value as MlirValue, ValueRef,
};

use crate::operations::extrema::FloatExtremumForm;
use crate::operations::reductions::build_reduce_body_region;
use crate::{ArrayTypeLoweringExtension, Error, LowerableOperation, LoweringContext, ProgramLoweringOperation};

use super::{lower_batch, lower_index_mask};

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
        let mut block = context.block();
        let location = context.location();

        // XLA does not support matrices without elements. Any orthonormal columns are a valid `Q` for them.
        if input_types[0].static_dimensions().unwrap().contains(&0) && std::env::var("QR_PROBE").is_err() {
            let (q_type, r_type) = (&output_types[0], &output_types[1]);
            let mask = lower_index_mask(q_type, stable_hlo::ComparisonDirection::Equal, &mut block, location)?;
            let q =
                block.append_operation(stable_hlo::convert(mask, q_type.lower(mlir_context, location)?, location)?)?;
            return Ok(vec![q.result(0)?.as_ref(), r_type.lower_f64_splat(0.0, &mut block, location)?]);
        }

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

/// Lowers the QR decomposition of `input`, a batch of matrices of type `input_type` that has at least one element,
/// and returns factors of types `output_types`.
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
    let batch_rank = batch_dimensions.len();
    let row_axis = batch_rank;
    let column_axis = row_axis + 1;
    let start_indices = vec![0; rank];
    let strides = vec![1; rank];

    // XLA squares the elements of each column without scaling them, which overflows or underflows for elements with
    // extreme magnitudes. Each column is therefore divided by its largest magnitude, which only scales the same column
    // of `R`. Rounding the scales to powers of two keeps this from introducing rounding errors. Their bounds are such
    // powers as well, and the lower one replaces zeros. No magnitude is negative, so the order of signed zeros does not
    // matter for the maximum.
    let (exponent_bits, smallest) = match data_type {
        DataType::F32 => (8, f64::from(f32::MIN_POSITIVE)),
        _ => (11, f64::MIN_POSITIVE),
    };
    let scale_type = ArrayType::new_static(data_type, [batch_dimensions, &[columns]].concat());
    let magnitudes = block.append_operation(stable_hlo::abs(input, location)?)?;
    let zero = ArrayType::scalar(data_type).lower_f64_splat(0.0, block, location)?;
    let maximum =
        build_reduce_body_region(ReductionKind::Max, data_type, FloatExtremumForm::Native, mlir_context, location)?;
    let scale = block.append_operation(stable_hlo::reduce(
        &[magnitudes.result(0)?.as_ref()],
        &[zero],
        &[row_axis],
        maximum,
        location,
    )?)?;
    let scale =
        block.append_operation(stable_hlo::reduce_precision(scale.result(0)?.as_ref(), exponent_bits, 0, location)?)?;
    let smallest_scale = scale_type.lower_f64_splat(smallest, block, location)?;
    let largest_scale = scale_type.lower_f64_splat(1.0 / smallest, block, location)?;
    let scale = block.append_operation(stable_hlo::clamp(
        smallest_scale,
        scale.result(0)?.as_ref(),
        largest_scale,
        location,
    )?)?;
    let scale = scale.result(0)?.as_ref();
    let scale_axes = (0..batch_rank).chain([column_axis]).collect::<Vec<_>>();
    let input_scale = block.append_operation(stable_hlo::broadcast(
        scale,
        input_type.lower(mlir_context, location)?,
        &scale_axes,
        location,
    )?)?;
    let input = block.append_operation(stable_hlo::divide(input, input_scale.result(0)?.as_ref(), location)?)?;

    // The first result holds `R` in its upper triangle and the vectors of the Householder reflections below it. The
    // second one holds the coefficients of the reflections.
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
        &[input.result(0)?.as_ref()],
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
        &scale_axes,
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
        Array as CoreArray, ConvertElementType, Device, DeviceMesh, Dot, DotDimensionNumbers, FactorKind, LogicalMesh,
        MeshAxis, MeshAxisType, Mul, Placeholder, Qr, Reshard, ShardMapOptions, Sharding, ShardingDimension, Slice,
        Transpose, Typed, shard_map,
    };

    use crate::lowering::tests::{ProgramBuilder, unproject_plain_program};
    use crate::sessions::tests::{domain_mesh, two_device_mesh};
    use crate::tests::{cpu_client, execution_client, replicated_array};
    use crate::{
        Array, ArrayCompilationTracer, ArrayConstant, CompilationOptions, CompiledFunction, FromPjrt, LoweringOptions,
        OptimizedProgram, ProgramLoweringExtension, Session, compile, stage,
    };

    use super::*;

    /// Returns an `f64` array with the provided shape, whose elements have no structure.
    fn test_array(shape: &[usize]) -> CoreArray {
        let elements = (1..=shape.iter().product()).map(|index| ((index * index) as f64).sin()).collect::<Vec<_>>();
        CoreArray::from_elements(ArrayType::new_static(DataType::F64, shape.to_vec()), &elements).unwrap()
    }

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

    /// Asserts that the elements of `actual` and `expected` differ by at most `tolerance`.
    fn assert_close(actual: &CoreArray, expected: &CoreArray, tolerance: f64) {
        assert_eq!(actual.r#type(), expected.r#type());
        let (actual, expected) = (actual.elements::<f64>().unwrap(), expected.elements::<f64>().unwrap());
        assert!(
            actual.iter().zip(&expected).all(|(actual, expected)| (actual - expected).abs() <= tolerance),
            "expected {expected:?} but got {actual:?}",
        );
    }

    /// Asserts that `program` contains no collective. A serialized program names the opcode of every instruction.
    fn assert_no_collectives(program: &OptimizedProgram) {
        let names_opcode =
            |opcode: &str| program.bytes().windows(opcode.len()).any(|window| window == opcode.as_bytes());
        assert!(names_opcode("parameter"));
        for opcode in ["all-gather", "all-reduce", "all-to-all", "collective-permute", "reduce-scatter"] {
            assert!(!names_opcode(opcode), "the optimized program contains a `{opcode}`");
        }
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
                      %18 = stablehlo.maximum %arg1, %arg2 : tensor<f64>
                      %19 = stablehlo.compare NE, %arg1, %arg1, FLOAT : (tensor<f64>, tensor<f64>) -> tensor<i1>
                      %20 = stablehlo.compare NE, %arg2, %arg2, FLOAT : (tensor<f64>, tensor<f64>) -> tensor<i1>
                      %21 = stablehlo.select %20, %arg2, %18 : tensor<i1>, tensor<f64>
                      %22 = stablehlo.select %19, %arg1, %21 : tensor<i1>, tensor<f64>
                      stablehlo.return %22 : tensor<f64>
                    }
                    %2 = stablehlo.reduce_precision %1, format = e11m0 : tensor<4x2xf64>
                    %cst_0 = stablehlo.constant dense<2.2250738585072014E-308> : tensor<f64>
                    %3 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f64>) -> tensor<4x2xf64>
                    %cst_1 = stablehlo.constant dense<4.4942328371557898E+307> : tensor<f64>
                    %4 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f64>) -> tensor<4x2xf64>
                    %5 = stablehlo.clamp %3, %2, %4 : tensor<4x2xf64>
                    %6 = stablehlo.broadcast_in_dim %5, dims = [0, 2] : (tensor<4x2xf64>) -> tensor<4x3x2xf64>
                    %7 = stablehlo.divide %arg0, %6 : tensor<4x3x2xf64>
                    %8:2 = stablehlo.custom_call @Qr(%7) : (tensor<4x3x2xf64>) -> (tensor<4x3x2xf64>, tensor<4x2xf64>)
                    %9 = stablehlo.custom_call @ProductOfElementaryHouseholderReflectors(%8#0, %8#1) : (tensor<4x3x2xf64>, tensor<4x2xf64>) -> tensor<4x3x2xf64>
                    %10 = stablehlo.slice %8#0 [0:4, 0:2, 0:2] : (tensor<4x3x2xf64>) -> tensor<4x2x2xf64>
                    %11 = stablehlo.broadcast_in_dim %5, dims = [0, 2] : (tensor<4x2xf64>) -> tensor<4x2x2xf64>
                    %12 = stablehlo.multiply %10, %11 : tensor<4x2x2xf64>
                    %13 = stablehlo.iota dim = 1 : tensor<4x2x2xi32>
                    %14 = stablehlo.iota dim = 2 : tensor<4x2x2xi32>
                    %15 = stablehlo.compare GE, %14, %13, SIGNED : (tensor<4x2x2xi32>, tensor<4x2x2xi32>) -> tensor<4x2x2xi1>
                    %cst_2 = stablehlo.constant dense<0.000000e+00> : tensor<f64>
                    %16 = stablehlo.broadcast_in_dim %cst_2, dims = [] : (tensor<f64>) -> tensor<4x2x2xf64>
                    %17 = stablehlo.select %15, %12, %16 : tensor<4x2x2xi1>, tensor<4x2x2xf64>
                    return %9, %17 : tensor<4x3x2xf64>, tensor<4x2x2xf64>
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
                        %19 = stablehlo.maximum %arg2, %arg3 : tensor<f64>
                        %20 = stablehlo.compare NE, %arg2, %arg2, FLOAT : (tensor<f64>, tensor<f64>) -> tensor<i1>
                        %21 = stablehlo.compare NE, %arg3, %arg3, FLOAT : (tensor<f64>, tensor<f64>) -> tensor<i1>
                        %22 = stablehlo.select %21, %arg3, %19 : tensor<i1>, tensor<f64>
                        %23 = stablehlo.select %20, %arg2, %22 : tensor<i1>, tensor<f64>
                        stablehlo.return %23 : tensor<f64>
                      }
                      %3 = stablehlo.reduce_precision %2, format = e11m0 : tensor<2x3xf64>
                      %cst_0 = stablehlo.constant dense<2.2250738585072014E-308> : tensor<f64>
                      %4 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f64>) -> tensor<2x3xf64>
                      %cst_1 = stablehlo.constant dense<4.4942328371557898E+307> : tensor<f64>
                      %5 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f64>) -> tensor<2x3xf64>
                      %6 = stablehlo.clamp %4, %3, %5 : tensor<2x3xf64>
                      %7 = stablehlo.broadcast_in_dim %6, dims = [0, 2] : (tensor<2x3xf64>) -> tensor<2x2x3xf64>
                      %8 = stablehlo.divide %arg1, %7 : tensor<2x2x3xf64>
                      %9:2 = stablehlo.custom_call @Qr(%8) : (tensor<2x2x3xf64>) -> (tensor<2x2x3xf64>, tensor<2x2xf64>)
                      %10 = stablehlo.slice %9#0 [0:2, 0:2, 0:2] : (tensor<2x2x3xf64>) -> tensor<2x2x2xf64>
                      %11 = stablehlo.custom_call @ProductOfElementaryHouseholderReflectors(%10, %9#1) : (tensor<2x2x2xf64>, tensor<2x2xf64>) -> tensor<2x2x2xf64>
                      %12 = stablehlo.broadcast_in_dim %6, dims = [0, 2] : (tensor<2x3xf64>) -> tensor<2x2x3xf64>
                      %13 = stablehlo.multiply %9#0, %12 : tensor<2x2x3xf64>
                      %14 = stablehlo.iota dim = 1 : tensor<2x2x3xi32>
                      %15 = stablehlo.iota dim = 2 : tensor<2x2x3xi32>
                      %16 = stablehlo.compare GE, %15, %14, SIGNED : (tensor<2x2x3xi32>, tensor<2x2x3xi32>) -> tensor<2x2x3xi1>
                      %cst_2 = stablehlo.constant dense<0.000000e+00> : tensor<f64>
                      %17 = stablehlo.broadcast_in_dim %cst_2, dims = [] : (tensor<f64>) -> tensor<2x2x3xf64>
                      %18 = stablehlo.select %16, %13, %17 : tensor<2x2x3xi1>, tensor<2x2x3xf64>
                      sdy.return %11, %18 : tensor<2x2x2xf64>, tensor<2x2x3xf64>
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
