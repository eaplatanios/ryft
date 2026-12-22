use ryft_core::macros::check_count;
use ryft_core::{
    Abs, Add, And, ArrayType, Broadcast, Compare, Concatenate, DataType, Div, DomainTracingContext, Dot,
    DotDimensionNumbers, FactorKind, Fill, FillLike, FlatProgram, IotaLike, Mul, Neg, OneLike, Or, Pad, ProgramError,
    Qr, Reduce, Rem, Reshape, Select, SingularValueDecompositionOperation, Slice, Sort, SortDirection, Sqrt, Sub,
    Transpose, Typed, Value, ValueProjection, WhileOptions, ZeroLike, r#while,
};
use ryft_mlir::dialects::stable_hlo;
use ryft_mlir::{Block, Operation as MlirOperation, Value as MlirValue, ValueRef};

use crate::lowering::programs::ProgramInlineLoweringExtension;
use crate::{
    ArrayTracer, ArrayTypeLoweringExtension, Error, LowerableOperation, LoweringContext, ProgramLoweringOperation,
    Session, Tracer, Type,
};

use super::{lower_batch, lower_index_mask, lower_scaling};

impl LowerableOperation for SingularValueDecompositionOperation {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        check_count!("input", input_values, 1, ProgramError);
        check_count!("output", output_types, if self.factors().is_some() { 3 } else { 1 }, ProgramError);
        let location = context.location();
        let rank = input_types[0].rank();

        // Type inference rejects dynamic extents. When the input has no elements, neither do the singular values,
        // and the factors are identities.
        if input_types[0].static_dimensions().unwrap().contains(&0) {
            let mut block = context.block();
            return output_types
                .iter()
                .map(|output_type| {
                    let zeros = output_type.lower_f64_splat(0.0, &mut block, location)?;
                    if output_type.rank() < rank {
                        return Ok(zeros);
                    }
                    let ones = output_type.lower_f64_splat(1.0, &mut block, location)?;
                    let diagonal =
                        lower_index_mask(output_type, stable_hlo::ComparisonDirection::Equal, &mut block, location)?;
                    let identity = block.append_operation(stable_hlo::select(diagonal, ones, zeros, location)?)?;
                    Ok(identity.result(0)?.as_ref())
                })
                .collect();
        }

        // XLA has no singular value decomposition, so the traced program computes it with other operations. The program
        // has no captures and no effects.
        lower_batch(context, input_values[0], &input_types[0], output_types, |block, input, input_type, _| {
            let (matrix, scale) = lower_scaling(input, input_type, &[rank - 2, rank - 1], block, location)?;
            let mut program_context =
                context.with_block(block.clone()).without_shared_functions().with_captured_values(&[]);
            trace_decomposition(input_type, self.factors())?.lower_inline(&mut program_context, &[matrix, scale])
        })
    }
}

/// Maximum number of times that every pair of columns is rotated. Matrices with hundreds of columns usually need 10 to
/// 20, and up to about 55 when their singular values spread evenly over many orders of magnitude.
const MAXIMUM_SWEEP_COUNT: usize = 200;

/// Traces the singular value decomposition of matrices of type `input_type`, whose extents must not be zero. The inputs
/// of the returned program are the matrices, scaled so that their largest magnitudes are close to one or zero, and
/// their scales. Its outputs are those of a [`SingularValueDecompositionOperation`] with the provided kind of
/// `factors`.
fn trace_decomposition(input_type: &ArrayType, factors: Option<FactorKind>) -> Result<FlatProgram<Session>, Error> {
    // The caller decides where the program runs, so its types do not record any placement.
    let data_type = input_type.data_type();
    let dimensions = input_type.static_dimensions().unwrap();
    let scale_type = ArrayType::new_static(data_type, &dimensions[..(dimensions.len() - 2)]);
    let matrix_type = ArrayType::new_static(data_type, dimensions);
    let (_, program) = DomainTracingContext::<Session>::trace(
        |inputs: Vec<Tracer>| {
            let inputs = inputs
                .into_iter()
                .map(ValueProjection::<ArrayType>::into_projected)
                .collect::<Result<Vec<_>, _>>()?;
            check_count!("input", inputs, 2, ProgramError);
            let outputs = decompose(&inputs[0], &inputs[1], factors)?;
            Ok(outputs.into_iter().map(ArrayTracer::into_value).collect::<Vec<_>>())
        },
        vec![Type::from(matrix_type), Type::from(scale_type)],
    )?;
    Ok(program.into_simplified()?)
}

/// Returns the outputs of the program that [`trace_decomposition`] traces for the scaled `matrix` and its `scale`.
fn decompose(
    matrix: &ArrayTracer,
    scale: &ArrayTracer,
    factors: Option<FactorKind>,
) -> Result<Vec<ArrayTracer>, ProgramError> {
    let data_type = matrix.r#type().data_type();
    let epsilon = machine_epsilon(data_type);
    let dimensions = matrix.r#type().static_dimensions().unwrap();
    let [batch_dimensions @ .., rows, columns] = dimensions.as_slice() else { unreachable!() };
    let is_wide = columns > rows;
    let (length, order) = (*rows.max(columns), *rows.min(columns));
    let row_axis = batch_dimensions.len();
    let column_axis = row_axis + 1;
    let zero: ArrayTracer = matrix.domain().fill(&ArrayType::scalar(data_type), 0.0)?;

    // The rotations act on the columns of the tall matrix `B`, which is `A` itself or, when `A` is wide, its transpose.
    // They only depend on the inner products of these columns, which the triangular factor of a QR decomposition of `B`
    // preserves although it is smaller.
    let matrix = if is_wide { matrix.matrix_transpose()? } else { matrix.clone() };
    let (basis, matrix) = if length > order {
        let (basis, triangle) = matrix.qr(FactorKind::Reduced)?;
        (Some(basis), triangle)
    } else {
        (None, matrix)
    };

    // Rotating the columns of an identity matrix as well turns it into the right factor of `B`.
    let vectors = if factors.is_some() {
        let row_indices = matrix.iota_like(row_axis, DataType::I32)?;
        let column_indices = matrix.iota_like(column_axis, DataType::I32)?;
        let identity = row_indices.equal(&column_indices)?.select(&zero.one_like()?, &zero)?;
        matrix.concatenate_with([&identity], row_axis)?
    } else {
        matrix
    };
    let (vectors, has_converged) = orthogonalize_columns(&vectors, order)?;

    // The norms of the columns are the singular values. The matrix is scaled, so finite norms are far below the bound.
    // Comparisons with `NaN` are false.
    let columns = vectors.slice_axis(row_axis, 0, order, 1)?;
    let norms = column_products(&columns, &columns)?.sqrt()?;
    let is_finite = norms.less_than(&zero.fill_like(f64::from(f32::MAX))?)?.reduce_all(&[column_axis])?;
    let succeeded = has_converged.and(&is_finite.expand_dimensions(column_axis)?)?;
    let not_a_number = zero.fill_like(f64::NAN)?;
    let singular_values = |norms: &ArrayTracer| {
        let singular_values = norms.squeeze(row_axis)?.mul(&scale.expand_dimensions(row_axis)?)?;
        succeeded.squeeze(row_axis)?.select(&singular_values, &not_a_number)
    };

    let Some(factors) = factors else {
        let sorted = Sort::sort(&[norms], column_axis, SortDirection::Descending)?;
        return Ok(vec![singular_values(&sorted[0])?]);
    };

    let keys = norms.broadcast(vectors.r#type().into_owned(), &(0..=column_axis).collect::<Vec<_>>())?;
    let sorted = Sort::sort(&[keys, vectors], column_axis, SortDirection::Descending)?;
    let norms = sorted[0].slice_axis(row_axis, 0, 1, 1)?;
    let columns = sorted[1].slice_axis(row_axis, 0, order, 1)?;
    let right = sorted[1].slice_axis(row_axis, order, 2 * order, 1)?;

    // Columns with a negligible norm were not rotated and need not be orthogonal to the others. They become zero here,
    // and the QR decomposition below replaces them with columns that are.
    let negligible_norm = norms.slice_axis(column_axis, 0, 1, 1)?.mul(&zero.fill_like(epsilon)?)?;
    let normalized = norms.greater_than(&negligible_norm)?.select(&columns.div(&norms)?, &zero)?;
    let normalized = match basis {
        Some(basis) => {
            let batch_axes = (0..row_axis).collect::<Vec<_>>();
            let dimensions =
                DotDimensionNumbers::new(vec![column_axis], vec![row_axis], batch_axes.clone(), batch_axes);
            basis.dot(&normalized, &dimensions)?
        }
        None => normalized,
    };

    // The QR decomposition also adds the columns that a full factor needs. It leaves the other columns unchanged up to
    // their signs.
    let (left, _) = normalized.qr(factors)?;
    let left_order = if factors == FactorKind::Full { length } else { order };
    let products = column_products(&left, &pad_columns(&normalized, left_order - order)?)?;
    let left = products.less_than(&zero)?.select(&left.neg()?, &left)?;

    let (left, right) = if is_wide { (right, left) } else { (left, right) };
    Ok(vec![
        succeeded.select(&left, &not_a_number)?,
        singular_values(&norms)?,
        succeeded.select(&right.matrix_transpose()?, &not_a_number)?,
    ])
}

/// Makes the columns of each matrix in `vectors` orthogonal to each other with one-sided Jacobi rotations. Only the
/// first `length` rows of `vectors` belong to these columns, but the rotations act on all rows.
///
/// Each round rotates disjoint pairs that include all columns. The pairs change between rounds, so that a sweep of
/// consecutive rounds rotates every pair once. The rounds end when a whole sweep did not rotate any pair.
///
/// Returns the rotated `vectors`, and for each matrix, as a matrix with one element, whether its rotations converged.
fn orthogonalize_columns(vectors: &ArrayTracer, length: usize) -> Result<(ArrayTracer, ArrayTracer), ProgramError> {
    let dimensions = vectors.r#type().static_dimensions().unwrap();
    let [batch_dimensions @ .., _, order] = dimensions.as_slice() else { unreachable!() };
    let row_axis = batch_dimensions.len();
    let column_axis = row_axis + 1;
    let epsilon = machine_epsilon(vectors.r#type().data_type());

    // Columns whose norm is below the rounding error of the largest one are negligible and are never rotated.
    let columns = vectors.slice_axis(row_axis, 0, length, 1)?;
    let squares = column_products(&columns, &columns)?;
    let largest_square = squares.reduce_max(&[column_axis])?.expand_dimensions(column_axis)?;
    let negligible_square = largest_square.mul(&largest_square.fill_like(epsilon * epsilon)?)?;

    // Each round rotates the columns of two halves that have the same index. An odd number of columns is made even with
    // a column of zeros, which is never rotated.
    let pair_count = order.div_ceil(2);
    let sweep_length = 2 * pair_count - 1;
    let vectors = pad_columns(vectors, 2 * pair_count - order)?;
    let left = vectors.slice_axis(column_axis, 0, pair_count, 1)?;
    let right = vectors.slice_axis(column_axis, pair_count, 2 * pair_count, 1)?;

    // The state includes the number of rounds since the last rotation of each matrix.
    let quiet_type = ArrayType::new_static(DataType::I32, [batch_dimensions, &[1, 1]].concat());
    let quiet_rounds: ArrayTracer = vectors.domain().fill(&quiet_type, 0i32)?;
    let round: ArrayTracer = vectors.domain().fill(&ArrayType::scalar(DataType::I32), 0i32)?;
    let (round, quiet_rounds, _, left, right) = r#while(
        |(round, quiet_rounds, _, _, _)| {
            // The columns are in their original order only after a whole sweep.
            let sweep_length = round.fill_like(sweep_length as i32)?;
            let is_incomplete = round.rem(&sweep_length)?.not_equal(&round.zero_like()?)?;
            let is_rotating = quiet_rounds.less_than(&sweep_length)?;
            let is_rotating = is_rotating.reduce_any(&(0..=column_axis).collect::<Vec<_>>())?;
            let is_allowed = round.less_than(&sweep_length.mul(&round.fill_like(MAXIMUM_SWEEP_COUNT as i32)?)?)?;
            is_incomplete.or(&is_rotating.and(&is_allowed)?)
        },
        |(round, quiet_rounds, negligible_square, left, right)| {
            let (left, right, is_rotated) = rotate_columns(&left, &right, &negligible_square, length)?;

            // The first column keeps its place and the others move by one place in a cycle through both halves.
            let (left, right) = if pair_count > 1 {
                let last = pair_count - 1;
                let next_left = [
                    left.slice_axis(column_axis, 0, 1, 1)?,
                    right.slice_axis(column_axis, 0, 1, 1)?,
                    left.slice_axis(column_axis, 1, last, 1)?,
                ];
                let next_right = [
                    right.slice_axis(column_axis, 1, pair_count, 1)?,
                    left.slice_axis(column_axis, last, pair_count, 1)?,
                ];
                (
                    Concatenate::concatenate(&next_left, column_axis)?,
                    Concatenate::concatenate(&next_right, column_axis)?,
                )
            } else {
                (left, right)
            };

            let one = round.one_like()?;
            let is_rotated = is_rotated.reduce_any(&[column_axis])?.expand_dimensions(column_axis)?;
            let quiet_rounds = is_rotated.select(&round.zero_like()?, &quiet_rounds.add(&one)?)?;
            Ok((round.add(&one)?, quiet_rounds, negligible_square, left, right))
        },
        (round, quiet_rounds, negligible_square, left, right),
        WhileOptions::new(),
    )?;

    let vectors = left.concatenate_with([&right], column_axis)?.slice_axis(column_axis, 0, *order, 1)?;
    let has_converged = quiet_rounds.greater_than_or_equal(&round.fill_like(sweep_length as i32)?)?;
    Ok((vectors, has_converged))
}

/// Rotates every column of `left` and the column of `right` with the same index so that their first `length` rows
/// become orthogonal. Returns the rotated columns, and for each pair, as matrices with one row, whether it was rotated.
/// Pairs that are already orthogonal up to rounding errors, and those with a squared norm of at most
/// `negligible_square`, stay as they are.
fn rotate_columns<
    V: Value<Type = ArrayType>
        + Abs
        + Add
        + And
        + Compare
        + Div
        + FillLike
        + Mul
        + OneLike
        + Reduce
        + Reshape
        + Select
        + Slice
        + Sqrt
        + Sub
        + ZeroLike,
>(
    left: &V,
    right: &V,
    negligible_square: &V,
    length: usize,
) -> Result<(V, V, V), ProgramError> {
    let left_columns = left.slice_axis(-2, 0, length, 1)?;
    let right_columns = right.slice_axis(-2, 0, length, 1)?;
    let left_square = column_products(&left_columns, &left_columns)?;
    let right_square = column_products(&right_columns, &right_columns)?;
    let product = column_products(&left_columns, &right_columns)?;
    let tolerance = machine_epsilon(product.r#type().data_type()) * (length as f64).sqrt();
    let bound = left_square.sqrt()?.mul(&right_square.sqrt()?)?.mul(&product.fill_like(tolerance)?)?;
    let is_rotated = product
        .abs()?
        .greater_than(&bound)?
        .and(&left_square.greater_than(negligible_square)?)?
        .and(&right_square.greater_than(negligible_square)?)?;

    // The rotation diagonalizes the matrix of the inner products of the two columns. The tangent `t` of its angle is
    // the root of `t² + 2 θ t - 1` with the smaller magnitude. It rounds to zero when `θ²` overflows, which leaves out
    // only a negligible rotation.
    let (zero, one) = (product.zero_like()?, product.one_like()?);
    let theta = right_square.sub(&left_square)?.div(&product.add(&product)?)?;
    let root = theta.mul(&theta)?.add(&one)?.sqrt()?;
    let divisor = theta.less_than(&zero)?.select(&theta.sub(&root)?, &theta.add(&root)?)?;
    let tangent = is_rotated.select(&one.div(&divisor)?, &zero)?;
    let cosine = one.div(&tangent.mul(&tangent)?.add(&one)?.sqrt()?)?;
    let sine = tangent.mul(&cosine)?;
    let rotated_left = left.mul(&cosine)?.sub(&right.mul(&sine)?)?;
    let rotated_right = left.mul(&sine)?.add(&right.mul(&cosine)?)?;
    Ok((rotated_left, rotated_right, is_rotated))
}

/// Returns the inner products of the corresponding columns of two batches of real matrices, as matrices with one row.
fn column_products<V: Value<Type = ArrayType> + Mul + Reduce + Reshape>(lhs: &V, rhs: &V) -> Result<V, ProgramError> {
    let row_axis = lhs.r#type().rank() - 2;
    lhs.mul(rhs)?.reduce_sum(&[row_axis], None)?.expand_dimensions(row_axis)
}

/// Appends `count` columns of zeros to each matrix in `matrices`.
fn pad_columns(matrices: &ArrayTracer, count: usize) -> Result<ArrayTracer, ProgramError> {
    let zero = matrices.domain().fill(&ArrayType::scalar(matrices.r#type().data_type()), 0.0)?;
    let rank = matrices.r#type().rank();
    let mut padding = vec![0; rank];
    padding[rank - 1] = count as i64;
    matrices.pad(&zero, &vec![0; rank], &padding, &vec![0; rank])
}

/// Returns the machine epsilon of `data_type`, which must be `f32` or `f64`.
fn machine_epsilon(data_type: DataType) -> f64 {
    if data_type == DataType::F32 { f64::from(f32::EPSILON) } else { f64::EPSILON }
}

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use ryft_core::{
        Array as CoreArray, ConvertElementType, MeshAxisType, Sharding, ShardingDimension, SingularValueDecomposition,
    };

    use crate::operations::linear_algebra::tests::{assert_close, assert_no_collectives, test_array};
    use crate::sessions::tests::{domain_mesh, two_device_mesh};
    use crate::tests::{cpu_client, execution_client, replicated_array};
    use crate::{Array, ArrayCompilationTracer, CompilationOptions, CompiledFunction, compile};

    use super::*;

    /// Returns an XLA array with the data type and elements of `matrices`.
    fn compiled_input(matrices: &CoreArray) -> Result<Array, Error> {
        let client = execution_client();
        Ok(replicated_array(
            &Session::builder().client(client).build()?,
            &domain_mesh(client, "x", 1),
            matrices.r#type().data_type(),
            &matrices.r#type().static_dimensions().unwrap(),
            &matrices.logical_bytes(),
        ))
    }

    /// Returns the outputs of the decomposition of `matrices` that XLA computes in the data type of `matrices`,
    /// converted to `f64`.
    fn compiled_decomposition(
        matrices: &CoreArray,
        factors: FactorKind,
    ) -> Result<(CoreArray, CoreArray, CoreArray), Error> {
        let to_host = |output: Array| Ok::<_, Error>(output.copy_to_host()?.convert_element_type(DataType::F64)?);
        let (left, singular_values, right) = compiled_input(matrices)?.singular_value_decomposition(factors)?;
        Ok((to_host(left)?, to_host(singular_values)?, to_host(right)?))
    }

    /// Returns the singular values of `matrices` that XLA computes without the factors in the data type of `matrices`,
    /// converted to `f64`.
    fn compiled_singular_values(matrices: &CoreArray) -> Result<CoreArray, Error> {
        Ok(compiled_input(matrices)?.singular_values()?.copy_to_host()?.convert_element_type(DataType::F64)?)
    }

    /// Asserts that `left`, `singular_values` and `right` decompose the batch of `matrices`. The singular values must
    /// match those of the reference backend, the factors must be orthonormal, and their product must be `matrices`, all
    /// up to `tolerance`. Comparing the factors themselves is not possible because their signs are arbitrary.
    fn check_decomposition(
        matrices: &CoreArray,
        (left, singular_values, right): &(CoreArray, CoreArray, CoreArray),
        tolerance: f64,
    ) -> Result<(), Error> {
        assert_close(singular_values, &matrices.singular_values()?, tolerance);

        let matmul = DotDimensionNumbers::new(vec![2], vec![1], vec![0], vec![0]);
        let order = singular_values.r#type().static_dimensions().unwrap()[1];
        let columns = left.slice_axis(2, 0, order, 1)?;
        let scales = singular_values.broadcast(columns.r#type().into_owned(), &[0, 2])?;
        let product = columns.mul(&scales)?.dot(&right.slice_axis(1, 0, order, 1)?, &matmul)?;
        assert_close(&product, matrices, tolerance);

        for columns in [left, &right.matrix_transpose()?] {
            let product = columns.matrix_transpose()?.dot(columns, &matmul)?;
            let product_type = product.r#type().into_owned();
            let dimensions = product_type.static_dimensions().unwrap();
            let order = dimensions[2];
            let elements = (0..dimensions.iter().product())
                .map(|index| if (index / order) % order == index % order { 1.0 } else { 0.0 })
                .collect::<Vec<_>>();
            assert_close(&product, &CoreArray::from_elements(product_type, &elements)?, tolerance);
        }
        Ok(())
    }

    #[test]
    fn test_singular_value_decomposition_operation_lower_matches_reference_backend() -> Result<(), Error> {
        // The shapes have one, an odd and an even number of singular values.
        for shape in [[2, 1, 1], [2, 1, 3], [2, 5, 3], [2, 3, 5], [2, 4, 4], [2, 7, 6]] {
            let matrices = test_array(&shape);
            for (data_type, tolerance) in [(DataType::F32, 1e-5), (DataType::F64, 1e-13)] {
                let input = matrices.convert_element_type(data_type)?;
                for factors in [FactorKind::Reduced, FactorKind::Full] {
                    let (left, singular_values, right) = matrices.singular_value_decomposition(factors)?;
                    let outputs = compiled_decomposition(&input, factors)?;
                    assert_eq!(outputs.0.r#type(), left.r#type());
                    assert_eq!(outputs.1.r#type(), singular_values.r#type());
                    assert_eq!(outputs.2.r#type(), right.r#type());
                    check_decomposition(&matrices, &outputs, tolerance)?;
                }
                assert_close(&compiled_singular_values(&input)?, &matrices.singular_values()?, tolerance);
            }
        }
        Ok(())
    }

    #[test]
    fn test_singular_value_decomposition_operation_lower_repeated_singular_values() -> Result<(), Error> {
        // The singular values of these matrices are 0, 0 and 0, 1, 1 and 1, and `sqrt(42)`, 0 and 0. The matrices in
        // the batch need different numbers of sweeps.
        let elements = [
            [0.0; 12],
            [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            [1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 0.0, 0.0, 0.0, 3.0, 3.0, 3.0],
        ];
        let matrices = CoreArray::from_elements(ArrayType::new_static(DataType::F64, [3, 4, 3]), &elements.concat())?;
        let expected = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 42f64.sqrt(), 0.0, 0.0];
        let expected = CoreArray::from_elements(ArrayType::new_static(DataType::F64, [3, 3]), &expected)?;
        for (data_type, tolerance) in [(DataType::F32, 1e-5), (DataType::F64, 1e-14)] {
            for matrices in [matrices.clone(), matrices.matrix_transpose()?] {
                let outputs = compiled_decomposition(&matrices.convert_element_type(data_type)?, FactorKind::Full)?;
                assert_close(&outputs.1, &expected, tolerance);
                check_decomposition(&matrices, &outputs, tolerance)?;
            }
        }
        Ok(())
    }

    #[test]
    fn test_singular_value_decomposition_operation_lower_extreme_magnitudes() -> Result<(), Error> {
        // The squares of the scaled elements overflow or underflow. The range of the exponents of `f64` is eight times
        // that of `f32`.
        let matrices = test_array(&[2, 4, 3]);
        for (data_type, factor, tolerance) in [(DataType::F32, 1, 1e-5), (DataType::F64, 8, 1e-13)] {
            let scales = |shape: &[usize], sign: i32| {
                let count = shape.iter().product::<usize>() / 2;
                let elements = [-100, 100].iter().flat_map(|exponent| vec![2f64.powi(sign * factor * exponent); count]);
                CoreArray::from_elements(
                    ArrayType::new_static(DataType::F64, shape.to_vec()),
                    &elements.collect::<Vec<_>>(),
                )
            };
            let scaled = matrices.mul(&scales(&[2, 4, 3], 1)?)?.convert_element_type(data_type)?;
            let (left, singular_values, right) = compiled_decomposition(&scaled, FactorKind::Reduced)?;
            let singular_values = singular_values.mul(&scales(&[2, 3], -1)?)?;
            check_decomposition(&matrices, &(left, singular_values, right), tolerance)?;
        }
        Ok(())
    }

    #[test]
    fn test_singular_value_decomposition_operation_lower_not_finite() -> Result<(), Error> {
        // Every output for the first two matrices is `NaN`, while the last matrix is not affected.
        let matrices = test_array(&[3, 3, 2]);
        let mut elements = matrices.elements::<f64>()?;
        elements[3] = f64::NAN;
        elements[6] = f64::INFINITY;
        let input = CoreArray::from_elements(ArrayType::new_static(DataType::F64, [3, 3, 2]), &elements)?;
        for (data_type, tolerance) in [(DataType::F32, 1e-5), (DataType::F64, 1e-13)] {
            let input = input.convert_element_type(data_type)?;
            let (left, singular_values, right) = compiled_decomposition(&input, FactorKind::Full)?;
            for output in [&left, &singular_values, &right, &compiled_singular_values(&input)?] {
                let failed = output.slice_axis(0, 0, 2, 1)?;
                assert!(failed.elements::<f64>()?.iter().all(|element| element.is_nan()));
            }
            let last = |output: CoreArray| output.slice_axis(0, 2, 3, 1);
            check_decomposition(
                &matrices.slice_axis(0, 2, 3, 1)?,
                &(last(left)?, last(singular_values)?, last(right)?),
                tolerance,
            )?;
        }
        Ok(())
    }

    #[test]
    fn test_singular_value_decomposition_operation_lower_large() -> Result<(), Error> {
        // The check for convergence must not reject the rounding errors of large matrices.
        let matrices = test_array(&[1, 130, 101]);
        for (data_type, tolerance) in [(DataType::F32, 1e-3), (DataType::F64, 1e-12)] {
            let outputs = compiled_decomposition(&matrices.convert_element_type(data_type)?, FactorKind::Reduced)?;
            check_decomposition(&matrices, &outputs, tolerance)?;
        }
        Ok(())
    }

    #[test]
    fn test_singular_value_decomposition_operation_lower_geometric_spectrum() -> Result<(), Error> {
        // The rotations converge slowly for singular values that spread evenly over all magnitudes down to the machine
        // epsilon. The matrix is the product of discrete sine and cosine transforms, scaled by its singular values.
        let order = 500;
        let singular_values = (0..order).map(|index| 10f64.powf(-16.0 * index as f64 / order as f64));
        let singular_values = CoreArray::vector(singular_values.collect::<Vec<_>>())?;
        let transform = |element: &dyn Fn(f64, f64) -> f64| {
            let indices = (0..order).flat_map(|row| (0..order).map(move |column| (row as f64, column as f64)));
            CoreArray::matrix(order, order, indices.map(|(row, column)| element(row, column)).collect::<Vec<_>>())
        };
        let step = PI / (order + 1) as f64;
        let left =
            transform(&|row, column| (2.0 / (order + 1) as f64).sqrt() * ((row + 1.0) * (column + 1.0) * step).sin())?;
        let step = PI / order as f64;
        let right = transform(&|row, column| {
            let scale: f64 = if row == 0.0 { 1.0 } else { 2.0 };
            (scale / order as f64).sqrt() * (row * (column + 0.5) * step).cos()
        })?;
        let left = left.mul(&singular_values.broadcast(left.r#type().into_owned(), &[1])?)?;
        let matmul = DotDimensionNumbers::new(vec![1], vec![0], Vec::new(), Vec::new());
        let matrix = compiled_input(&left)?.dot(&compiled_input(&right)?, &matmul)?;
        assert_close(&matrix.singular_values()?.copy_to_host()?, &singular_values, 1e-13);
        Ok(())
    }

    #[test]
    fn test_singular_value_decomposition_operation_lower_empty() -> Result<(), Error> {
        for shape in [[0, 2, 2], [1, 0, 2], [1, 2, 0]] {
            let matrices = test_array(&shape);
            for factors in [FactorKind::Reduced, FactorKind::Full] {
                assert_eq!(
                    compiled_decomposition(&matrices, factors)?,
                    matrices.singular_value_decomposition(factors)?
                );
            }
            assert_eq!(compiled_singular_values(&matrices)?, matrices.singular_values()?);
        }
        Ok(())
    }

    #[test]
    fn test_singular_value_decomposition_operation_lower_sharded_batch() -> Result<(), Error> {
        // Each device decomposes only the matrices that it holds. The loops of the devices are independent.
        let client = cpu_client(2);
        let session = Session::builder().client(client).build()?;
        let mesh = two_device_mesh(client, MeshAxisType::Explicit);
        let sharding = Sharding::new(
            mesh.logical_mesh().clone(),
            vec![ShardingDimension::sharded(["x"]), ShardingDimension::Replicated, ShardingDimension::Replicated],
        )?;
        let matrices = test_array(&[4, 3, 2]);
        let input_type = matrices.r#type().into_owned().with_sharding(sharding)?;
        let input =
            Array::from_host_buffer(&session, input_type.clone(), mesh.clone(), None, matrices.logical_bytes())?;
        let function: CompiledFunction<ArrayType, (ArrayType, ArrayType, ArrayType)> = compile(
            // The traced closure of `compile` is infallible, so it unwraps.
            |input: ArrayCompilationTracer| input.singular_value_decomposition(FactorKind::Reduced).unwrap(),
            input_type,
            &session,
            CompilationOptions::new(mesh),
        )?;
        assert_no_collectives(&function.executable().compiled_program().optimized()?);

        let (left, singular_values, right) = function.executable().execute(&session, input)?;
        let outputs = (left.copy_to_host()?, singular_values.copy_to_host()?, right.copy_to_host()?);
        check_decomposition(&matrices, &outputs, 1e-13)
    }

    #[test]
    fn test_trace_decomposition() -> Result<(), Error> {
        // The matrix is wide, so it is transposed and then reduced to a triangle. Its odd number of singular values
        // needs a column of zeros, and has enough pairs of columns for these to change between rounds.
        let program = trace_decomposition(&ArrayType::new_static(DataType::F64, [3, 4]), Some(FactorKind::Reduced))?;
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f64[3, 4], %1:f64[] .
                let %2:f64[] = constant [value=0.0]
                    %3:f64[4, 3] = transpose [permutation=[1, 0]] %0
                    %4:f64[4, 3], %5:f64[3, 3] = qr [factors=reduced] %3
                    %6:i32[3, 3] = iota [type=i32[3, 3], dimension=0]
                    %7:i32[3, 3] = iota [type=i32[3, 3], dimension=1]
                    %8:bool[3, 3] = compare [direction=Equal] %6 %7
                    %9:f64[] = one_like %2
                    %10:f64[3, 3] = select %8 %9 %2
                    %11:f64[6, 3] = concatenate [axis=0] %5 %10
                    %12:f64[3, 3] = slice [start_indices=[0, 0], limits=[3, 3]] %11
                    %13:f64[3, 3] = mul %12 %12
                    %14:f64[3] = reduce [kind=sum, axes=[0]] %13
                    %15:f64[1, 3] = reshape [shape=[1, 3]] %14
                    %16:f64[1] = reduce [kind=max, axes=[1]] %15
                    %17:f64[1, 1] = reshape [shape=[1, 1]] %16
                    %18:f64[] = constant [value=4.930380657631324e-32]
                    %19:f64[1, 1] = broadcast [output_type=f64[1, 1], output_axes=[]] %18
                    %20:f64[1, 1] = mul %17 %19
                    %21:f64[] = constant [value=0.0]
                    %22:f64[6, 4] = pad [edge_padding_low=[0, 0], edge_padding_high=[0, 1], interior_padding=[0, 0]] %11 %21
                    %23:f64[6, 2] = slice [start_indices=[0, 0], limits=[6, 2]] %22
                    %24:f64[6, 2] = slice [start_indices=[0, 2], limits=[6, 4]] %22
                    %25:i32[] = constant [value=0]
                    %26:i32[1, 1] = broadcast [output_type=i32[1, 1], output_axes=[]] %25
                    %27:i32[] = constant [value=0]
                    %28:i32[], %29:i32[1, 1], %30:f64[1, 1], %31:f64[6, 2], %32:f64[6, 2] = while %27 %26 %20 %23 %24 [
                        condition={
                            lambda %0:i32[], %1:i32[1, 1], %2:f64[1, 1], %3:f64[6, 2], %4:f64[6, 2] .
                            let %5:i32[] = constant [value=3]
                                %6:i32[] = rem %0 %5
                                %7:i32[] = zero [type=i32[]]
                                %8:bool[] = compare [direction=NotEqual] %6 %7
                                %9:bool[1, 1] = compare [direction=LessThan] %1 %5
                                %10:bool[] = reduce [kind=any, axes=[0, 1]] %9
                                %11:i32[] = constant [value=200]
                                %12:i32[] = mul %5 %11
                                %13:bool[] = compare [direction=LessThan] %0 %12
                                %14:bool[] = and %10 %13
                                %15:bool[] = or %8 %14
                            in (%15)
                        },
                        body={
                            lambda %0:i32[], %1:i32[1, 1], %2:f64[1, 1], %3:f64[6, 2], %4:f64[6, 2] .
                            let %5:f64[3, 2] = slice [start_indices=[0, 0], limits=[3, 2]] %3
                                %6:f64[3, 2] = slice [start_indices=[0, 0], limits=[3, 2]] %4
                                %7:f64[3, 2] = mul %5 %5
                                %8:f64[2] = reduce [kind=sum, axes=[0]] %7
                                %9:f64[1, 2] = reshape [shape=[1, 2]] %8
                                %10:f64[3, 2] = mul %6 %6
                                %11:f64[2] = reduce [kind=sum, axes=[0]] %10
                                %12:f64[1, 2] = reshape [shape=[1, 2]] %11
                                %13:f64[3, 2] = mul %5 %6
                                %14:f64[2] = reduce [kind=sum, axes=[0]] %13
                                %15:f64[1, 2] = reshape [shape=[1, 2]] %14
                                %16:f64[1, 2] = sqrt %9
                                %17:f64[1, 2] = sqrt %12
                                %18:f64[1, 2] = mul %16 %17
                                %19:f64[] = constant [value=3.8459253727671276e-16]
                                %20:f64[1, 2] = broadcast [output_type=f64[1, 2], output_axes=[]] %19
                                %21:f64[1, 2] = mul %18 %20
                                %22:f64[1, 2] = abs %15
                                %23:bool[1, 2] = compare [direction=GreaterThan] %22 %21
                                %24:bool[1, 2] = compare [direction=GreaterThan] %9 %2
                                %25:bool[1, 2] = and %23 %24
                                %26:bool[1, 2] = compare [direction=GreaterThan] %12 %2
                                %27:bool[1, 2] = and %25 %26
                                %28:f64[1, 2] = zero [type=f64[1, 2]]
                                %29:f64[1, 2] = one_like %15
                                %30:f64[1, 2] = sub %12 %9
                                %31:f64[1, 2] = add %15 %15
                                %32:f64[1, 2] = div %30 %31
                                %33:f64[1, 2] = mul %32 %32
                                %34:f64[1, 2] = add %33 %29
                                %35:f64[1, 2] = sqrt %34
                                %36:bool[1, 2] = compare [direction=LessThan] %32 %28
                                %37:f64[1, 2] = sub %32 %35
                                %38:f64[1, 2] = add %32 %35
                                %39:f64[1, 2] = select %36 %37 %38
                                %40:f64[1, 2] = div %29 %39
                                %41:f64[1, 2] = select %27 %40 %28
                                %42:f64[1, 2] = mul %41 %41
                                %43:f64[1, 2] = add %42 %29
                                %44:f64[1, 2] = sqrt %43
                                %45:f64[1, 2] = div %29 %44
                                %46:f64[1, 2] = mul %41 %45
                                %47:f64[6, 2] = mul %3 %45
                                %48:f64[6, 2] = mul %4 %46
                                %49:f64[6, 2] = sub %47 %48
                                %50:f64[6, 2] = mul %3 %46
                                %51:f64[6, 2] = mul %4 %45
                                %52:f64[6, 2] = add %50 %51
                                %53:f64[6, 1] = slice [start_indices=[0, 0], limits=[6, 1]] %49
                                %54:f64[6, 1] = slice [start_indices=[0, 0], limits=[6, 1]] %52
                                %55:f64[6, 0] = slice [start_indices=[0, 1], limits=[6, 1]] %49
                                %56:f64[6, 1] = slice [start_indices=[0, 1], limits=[6, 2]] %52
                                %57:f64[6, 1] = slice [start_indices=[0, 1], limits=[6, 2]] %49
                                %58:f64[6, 2] = concatenate [axis=1] %53 %54 %55
                                %59:f64[6, 2] = concatenate [axis=1] %56 %57
                                %60:i32[] = one_like %0
                                %61:bool[1] = reduce [kind=any, axes=[1]] %27
                                %62:bool[1, 1] = reshape [shape=[1, 1]] %61
                                %63:i32[] = zero [type=i32[]]
                                %64:i32[1, 1] = add %1 %60
                                %65:i32[1, 1] = select %62 %63 %64
                                %66:i32[] = add %0 %60
                            in (%66, %65, %2, %58, %59)
                        },
                    ]
                    %33:f64[6, 4] = concatenate [axis=1] %31 %32
                    %34:f64[6, 3] = slice [start_indices=[0, 0], limits=[6, 3]] %33
                    %35:i32[] = constant [value=3]
                    %36:bool[1, 1] = compare [direction=GreaterThanOrEqual] %29 %35
                    %37:f64[3, 3] = slice [start_indices=[0, 0], limits=[3, 3]] %34
                    %38:f64[3, 3] = mul %37 %37
                    %39:f64[3] = reduce [kind=sum, axes=[0]] %38
                    %40:f64[1, 3] = reshape [shape=[1, 3]] %39
                    %41:f64[1, 3] = sqrt %40
                    %42:f64[] = constant [value=3.4028234663852886e38]
                    %43:bool[1, 3] = compare [direction=LessThan] %41 %42
                    %44:bool[1] = reduce [kind=all, axes=[1]] %43
                    %45:bool[1, 1] = reshape [shape=[1, 1]] %44
                    %46:bool[1, 1] = and %36 %45
                    %47:f64[] = constant [value=NaN]
                    %48:f64[6, 3] = broadcast [output_type=f64[6, 3], output_axes=[0, 1]] %41
                    %49:f64[6, 3], %50:f64[6, 3] = sort [axis=1, direction=descending] %48 %34
                    %51:f64[1, 3] = slice [start_indices=[0, 0], limits=[1, 3]] %49
                    %52:f64[3, 3] = slice [start_indices=[0, 0], limits=[3, 3]] %50
                    %53:f64[3, 3] = slice [start_indices=[3, 0], limits=[6, 3]] %50
                    %54:f64[1, 1] = slice [start_indices=[0, 0], limits=[1, 1]] %51
                    %55:f64[] = constant [value=2.220446049250313e-16]
                    %56:f64[1, 1] = mul %54 %55
                    %57:bool[1, 3] = compare [direction=GreaterThan] %51 %56
                    %58:f64[3, 3] = div %52 %51
                    %59:f64[3, 3] = select %57 %58 %2
                    %60:f64[4, 3] = dot [
                        dimensions=(lhs_contracting=[1], rhs_contracting=[0], lhs_batching=[], rhs_batching=[]),
                    ] %4 %59
                    %61:f64[4, 3], %62:f64[3, 3] = qr [factors=reduced] %60
                    %63:f64[4, 3] = mul %61 %60
                    %64:f64[3] = reduce [kind=sum, axes=[0]] %63
                    %65:f64[1, 3] = reshape [shape=[1, 3]] %64
                    %66:bool[1, 3] = compare [direction=LessThan] %65 %2
                    %67:f64[4, 3] = neg %61
                    %68:f64[4, 3] = select %66 %67 %61
                    %69:f64[3, 3] = select %46 %53 %47
                    %70:f64[3] = reshape [shape=[3]] %51
                    %71:f64[1] = reshape [shape=[1]] %1
                    %72:f64[3] = mul %70 %71
                    %73:bool[1] = reshape [shape=[1]] %46
                    %74:f64[3] = select %73 %72 %47
                    %75:f64[3, 4] = transpose [permutation=[1, 0]] %68
                    %76:f64[3, 4] = select %46 %75 %47
                in (%69, %74, %76)"
            },
        );
        Ok(())
    }
}
