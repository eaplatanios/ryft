use ryft_core::{ArrayType, DataType, ShardingDimension};
use ryft_mlir::dialects::{shardy, stable_hlo};
use ryft_mlir::{Block, BlockRef, LocationRef, Operation as MlirOperation, Region, Value as MlirValue, ValueRef};

use crate::{
    ArrayTypeLoweringExtension, Error, LoweringContext, OpenDimensions, ProgramLoweringOperation, ShardingExtension,
};

pub mod cholesky;
pub mod qr;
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
