use ryft_core::{ArrayType, DataType, ReductionKind, ShardingDimension};
use ryft_mlir::dialects::{shardy, stable_hlo};
use ryft_mlir::{Block, BlockRef, LocationRef, Operation as MlirOperation, Region, Value as MlirValue, ValueRef};

use crate::operations::extrema::FloatExtremumForm;
use crate::operations::reductions::build_reduce_body_region;
use crate::{
    ArrayTypeLoweringExtension, Error, LoweringContext, OpenDimensions, ProgramLoweringOperation, ShardingExtension,
};

pub mod cholesky;
pub mod hermitian_eigendecomposition;
pub mod qr;
pub mod singular_value_decomposition;
pub mod triangular_solve;

/// Lowers a function of a batch of matrices so that each device evaluates it only for the matrices that it holds, and
/// returns the outputs of the function. XLA's partitioner does not know that the custom calls of some decompositions
/// are independent for each matrix, so it gathers a sharded batch and has every device decompose all of it. This
/// function avoids that by calling `lower` in the body of a manual computation over the mesh axes that shard the batch.
///
/// The batch is still gathered when the mesh axes do not split it evenly, and when they are not part of `input_type`,
/// which does not record any placement over auto mesh axes.
///
/// # Parameters
///
///   - `context`: Context of the operation being lowered.
///   - `input`: Batch of matrices of type `input_type`, whose matrix axes must be replicated.
///   - `output_types`: Types of the outputs, whose batch axes must have the extents and placement of the input's.
///   - `lower`: Function that lowers the computation into the provided block. It receives the input and the types of
///     the input and the outputs in that block, which have the extents of the matrices that one device holds.
fn lower_batch<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
    context: &LoweringContext<'b, 'c, 't, O>,
    input: ValueRef<'b, 'c, 't>,
    input_type: &ArrayType,
    output_types: &[ArrayType],
    lower: impl FnOnce(
        &mut BlockRef<'b, 'c, 't>,
        ValueRef<'b, 'c, 't>,
        &ArrayType,
        &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error>,
) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
    let mlir_context = context.mlir_context();
    let mut block = context.block();
    let location = context.location();
    let Some(sharding) = input_type.sharding() else {
        return lower(&mut block, input, input_type, output_types);
    };

    // The matrix axes are replicated, so these are the axes that shard the batch.
    let mesh = sharding.mesh();
    let bound_axes = context.bound_manual_axes();
    let sharding = sharding.without_mesh_axes(bound_axes)?;
    let mut axes = Vec::new();
    let mut shard_counts = vec![1; input_type.rank()];
    for (shard_count, dimension) in shard_counts.iter_mut().zip(sharding.dimensions()) {
        if let ShardingDimension::Sharded(names) = dimension {
            *shard_count = names.iter().filter_map(|name| mesh.axis_size(name)).product();
            axes.extend(names.iter().cloned());
        }
    }

    let extents = input_type.static_dimensions().unwrap();
    let is_even = extents.iter().zip(&shard_counts).all(|(extent, shard_count)| extent % shard_count == 0);
    if axes.is_empty() || !is_even {
        return lower(&mut block, input, input_type, output_types);
    }

    let local_type = |r#type: &ArrayType| {
        let extents = r#type.static_dimensions().unwrap();
        let extents = extents.iter().zip(&shard_counts).map(|(extent, shard_count)| extent / shard_count);
        ArrayType::new_static(r#type.data_type(), extents.collect::<Vec<_>>())
    };

    let lower_shardings = |types: &[ArrayType]| {
        let shardings = types
            .iter()
            .filter_map(ArrayType::sharding)
            .map(|sharding| Ok(sharding.without_mesh_axes(bound_axes)?.lower(OpenDimensions::None, location)?))
            .collect::<Result<Vec<_>, Error>>()?;
        Ok::<_, Error>(mlir_context.shardy_tensor_sharding_per_value(&shardings)?)
    };

    context.require_mesh(mesh)?;

    let local_input_type = local_type(input_type);
    let local_output_types = output_types.iter().map(local_type).collect::<Vec<_>>();
    let mut region = mlir_context.region();
    let body = mlir_context.block(&[(local_input_type.lower(mlir_context, location)?, location)]);
    let mut body = region.append_block(body)?;
    let local_input = body.argument(0)?.as_ref();
    let local_outputs = lower(&mut body, local_input, &local_input_type, &local_output_types)?;
    body.append_operation(shardy::r#return(&local_outputs, location)?)?;

    let computation = block.append_operation(shardy::manual_computation(
        &[input],
        &output_types
            .iter()
            .map(|r#type| r#type.lower(mlir_context, location))
            .collect::<Result<Vec<_>, _>>()?,
        lower_shardings(std::slice::from_ref(input_type))?,
        lower_shardings(output_types)?,
        mlir_context.shardy_manual_axes(&axes)?,
        region,
        location,
    )?)?;

    Ok(computation.results().map(|result| Ok(result?.as_ref())).collect::<Result<Vec<_>, Error>>()?)
}

/// Lowers a mask with the shape of `type` that is true for the elements of each matrix whose column index is related
/// to their row index by `direction` (e.g., [`stable_hlo::ComparisonDirection::GreaterThanOrEqual`] for the upper
/// triangle).
fn lower_index_mask<'b, 'c: 'b, 't: 'c>(
    r#type: &ArrayType,
    direction: stable_hlo::ComparisonDirection,
    block: &mut BlockRef<'b, 'c, 't>,
    location: LocationRef<'c, 't>,
) -> Result<ValueRef<'b, 'c, 't>, Error> {
    let column_axis = r#type.rank() - 1;
    let index_type = ArrayType::new(DataType::I32, r#type.shape().clone()).lower(block.context(), location)?;
    let rows = block.append_operation(stable_hlo::iota(index_type, column_axis - 1, location)?)?;
    let columns = block.append_operation(stable_hlo::iota(index_type, column_axis, location)?)?;
    let mask = block.append_operation(stable_hlo::compare(
        columns.result(0)?.as_ref(),
        rows.result(0)?.as_ref(),
        direction,
        stable_hlo::ComparisonType::Signed,
        location,
    )?)?;
    Ok(mask.result(0)?.as_ref())
}

/// Lowers the largest magnitude of `input` along `axes`, which the output does not have. It is `NaN` when any of the
/// elements along these axes is `NaN`. `data_type` must be the real floating-point data type of `input`.
fn lower_largest_magnitude<'b, 'c: 'b, 't: 'c>(
    input: ValueRef<'b, 'c, 't>,
    data_type: DataType,
    axes: &[usize],
    block: &mut BlockRef<'b, 'c, 't>,
    location: LocationRef<'c, 't>,
) -> Result<ValueRef<'b, 'c, 't>, Error> {
    // No magnitude is negative, so the order of signed zeros does not matter for the maximum.
    let magnitudes = block.append_operation(stable_hlo::abs(input, location)?)?;
    let zero = ArrayType::scalar(data_type).lower_f64_splat(0.0, block, location)?;
    let maximum =
        build_reduce_body_region(ReductionKind::Max, data_type, FloatExtremumForm::Native, block.context(), location)?;
    let largest = block.append_operation(stable_hlo::reduce(
        &[magnitudes.result(0)?.as_ref()],
        &[zero],
        axes,
        maximum,
        location,
    )?)?;
    Ok(largest.result(0)?.as_ref())
}

/// Lowers the division of a batch of matrices by scales that bring their largest magnitudes along `axes` close to one,
/// and returns the scaled matrices followed by the scales, which do not have these axes.
///
/// # Parameters
///
///   - `input`: Batch of matrices of type `input_type`, whose data type must be `f32` or `f64`.
///   - `axes`: Axes whose elements share a scale. They are the row axis for a scale per column and both matrix axes
///     for a scale per matrix.
fn lower_scaling<'b, 'c: 'b, 't: 'c>(
    input: ValueRef<'b, 'c, 't>,
    input_type: &ArrayType,
    axes: &[usize],
    block: &mut BlockRef<'b, 'c, 't>,
    location: LocationRef<'c, 't>,
) -> Result<(ValueRef<'b, 'c, 't>, ValueRef<'b, 'c, 't>), Error> {
    let data_type = input_type.data_type();
    let (exponent_bits, smallest) = match data_type {
        DataType::F32 => (8, f64::from(f32::MIN_POSITIVE)),
        _ => (11, f64::MIN_POSITIVE),
    };

    // Rounding the scales to powers of two keeps them from introducing rounding errors. Their bounds are such powers
    // as well, and the lower one replaces zeros.
    let scale = lower_largest_magnitude(input, data_type, axes, block, location)?;
    let scale = block.append_operation(stable_hlo::reduce_precision(scale, exponent_bits, 0, location)?)?;
    let dimensions = input_type.static_dimensions().unwrap();
    let scale_axes = (0..dimensions.len()).filter(|axis| !axes.contains(axis)).collect::<Vec<_>>();
    let scale_type =
        ArrayType::new_static(data_type, scale_axes.iter().map(|axis| dimensions[*axis]).collect::<Vec<_>>());
    let smallest_scale = scale_type.lower_f64_splat(smallest, block, location)?;
    let largest_scale = scale_type.lower_f64_splat(1.0 / smallest, block, location)?;
    let scale = block.append_operation(stable_hlo::clamp(
        smallest_scale,
        scale.result(0)?.as_ref(),
        largest_scale,
        location,
    )?)?;
    let scale = scale.result(0)?.as_ref();

    // XLA replaces `(a / b) / c` with `a / (b * c)`, whose divisor can underflow or overflow when the input is a
    // quotient itself. It does not combine a division with a multiplication, and the reciprocals of these scales
    // are exact.
    let one = scale_type.lower_f64_splat(1.0, block, location)?;
    let reciprocal = block.append_operation(stable_hlo::divide(one, scale, location)?)?;
    let reciprocal = block.append_operation(stable_hlo::broadcast(
        reciprocal.result(0)?.as_ref(),
        input_type.lower(block.context(), location)?,
        &scale_axes,
        location,
    )?)?;
    let scaled = block.append_operation(stable_hlo::multiply(input, reciprocal.result(0)?.as_ref(), location)?)?;
    Ok((scaled.result(0)?.as_ref(), scale))
}

#[cfg(test)]
pub(crate) mod tests {
    use pretty_assertions::assert_eq;

    use ryft_core::{Array as CoreArray, ConvertElementType, MatrixNorm, MatrixNormKind, Typed};

    use crate::sessions::tests::domain_mesh;
    use crate::tests::{execution_client, replicated_array};
    use crate::{Array, OptimizedProgram, Session};

    use super::*;

    /// Returns an `f64` array with the provided shape, whose elements have no structure.
    pub(crate) fn test_array(shape: &[usize]) -> CoreArray {
        let elements = (1..=shape.iter().product()).map(|index| ((index * index) as f64).sin()).collect::<Vec<_>>();
        CoreArray::from_elements(ArrayType::new_static(DataType::F64, shape.to_vec()), &elements).unwrap()
    }

    /// Returns an XLA array with the data type and elements of `matrices`.
    pub(crate) fn compiled_input(matrices: &CoreArray) -> Result<Array, Error> {
        let client = execution_client();
        Ok(replicated_array(
            &Session::builder().client(client).build()?,
            &domain_mesh(client, "x", 1),
            matrices.r#type().data_type(),
            &matrices.r#type().static_dimensions().unwrap(),
            &matrices.logical_bytes(),
        ))
    }

    /// Asserts that the elements of `actual` and `expected` differ by at most `tolerance`.
    pub(crate) fn assert_close(actual: &CoreArray, expected: &CoreArray, tolerance: f64) {
        assert_eq!(actual.r#type(), expected.r#type());
        let (actual, expected) = (actual.elements::<f64>().unwrap(), expected.elements::<f64>().unwrap());
        assert!(
            actual.iter().zip(&expected).all(|(actual, expected)| (actual - expected).abs() <= tolerance),
            "expected {expected:?} but got {actual:?}",
        );
    }

    /// Asserts that `program` contains no collective. A serialized program names the opcode of every instruction.
    pub(crate) fn assert_no_collectives(program: &OptimizedProgram) {
        let names_opcode =
            |opcode: &str| program.bytes().windows(opcode.len()).any(|window| window == opcode.as_bytes());
        assert!(names_opcode("parameter"));
        for opcode in ["all-gather", "all-reduce", "all-to-all", "collective-permute", "reduce-scatter"] {
            assert!(!names_opcode(opcode), "the optimized program contains a `{opcode}`");
        }
    }

    #[test]
    fn test_matrix_norm_matches_reference_backend() -> Result<(), Error> {
        for shape in [[2, 3, 5], [2, 5, 3]] {
            for (data_type, tolerance) in [(DataType::F32, 5e-6), (DataType::F64, 1e-14)] {
                let matrices = test_array(&shape).convert_element_type(data_type)?;
                for kind in [
                    MatrixNormKind::Frobenius,
                    MatrixNormKind::One,
                    MatrixNormKind::Infinity,
                    MatrixNormKind::Spectral,
                    MatrixNormKind::Nuclear,
                ] {
                    let norms = compiled_input(&matrices)?.matrix_norm(kind)?.copy_to_host()?;
                    assert_eq!(norms.r#type().data_type(), data_type);
                    assert_close(
                        &norms.convert_element_type(DataType::F64)?,
                        &matrices.matrix_norm(kind)?.convert_element_type(DataType::F64)?,
                        tolerance,
                    );
                }
            }
        }
        Ok(())
    }
}
