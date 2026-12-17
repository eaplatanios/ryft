use ryft_core::macros::check_count;
use ryft_core::{
    ArrayType, AxisIndexOperation, DataType, Dimension, MemberOperation, Operation, ParallelRaggedAllToAllOperation,
    ProgramError, ReductionKind, Shape,
};
use ryft_mlir::dialects::stable_hlo;
use ryft_mlir::dialects::stable_hlo::CustomCallApiVersion;
use ryft_mlir::{
    Attribute, Block, BlockRef, Context as MlirContext, LocationRef, Operation as MlirOperation, Size as MlirSize,
    Value as MlirValue, ValueRef,
};

use crate::operations::collectives::CollectiveLoweringExtension;
use crate::operations::collectives::axis_index::lower_axis_index;
use crate::operations::reductions::ReductionKindLoweringExtension;
use crate::{
    ArrayTypeExtension, ArrayTypeLoweringExtension, DataTypeLoweringExtension, Error, LowerableOperation,
    LoweringContext, MemberLowerableOperation, ProgramLoweringOperation, Type, lower_u64_scalar_constant,
};

impl LowerableOperation for ParallelRaggedAllToAllOperation {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        check_count!("output", output_types, 1, ProgramError);

        context.validate_manual_collective(
            self.name(),
            self.axis_name(),
            self.axis_size(),
            self.mesh(),
            output_types,
            |mesh| {
                let operation = match mesh {
                    Some(mesh) => self.clone().with_mesh(mesh.clone()),
                    None => self.clone(),
                };
                operation.infer_output_types(input_types, &[])
            },
        )?;

        lower_parallel_ragged_all_to_all(
            self,
            context,
            input_values,
            input_types,
            &mut context.block(),
            context.mlir_context(),
            context.location(),
        )
    }
}

impl MemberLowerableOperation<Type> for ParallelRaggedAllToAllOperation {
    fn lower_in_parent<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[Type],
        output_types: &[Type],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let mlir_context = context.mlir_context();
        let location = context.location();
        let block = &mut context.block();

        context.validate_manual_collective(
            self.name(),
            self.axis_name(),
            self.axis_size(),
            self.mesh(),
            output_types,
            |mesh| {
                let operation = match mesh {
                    Some(mesh) => self.clone().with_mesh(mesh.clone()),
                    None => self.clone(),
                };
                operation.infer_parent_output_types(input_types, &[])
            },
        )?;

        check_count!("input", input_values, 6, ProgramError);
        check_count!("input", input_types, 6, ProgramError);

        let array_input_types = input_types
            .iter()
            .map(|r#type| <&ArrayType>::try_from(r#type).cloned())
            .collect::<Result<Vec<_>, _>>()?;

        check_count!("output", output_types, 1, ProgramError);
        <&ArrayType>::try_from(&output_types[0])?;

        lower_parallel_ragged_all_to_all(
            self,
            context,
            input_values,
            array_input_types.as_slice(),
            block,
            mlir_context,
            location,
        )
    }
}

/// Lowers one named-axis ragged exchange to XLA's typed-FFI `ragged_all_to_all` custom call. The public overwrite
/// operation maps directly to one call. The transpose-only additive form rebases every transfer into a private slot of
/// an expanded output, then reduces the slots and adds the supplied output seed. The custom call therefore still writes
/// disjoint regions while duplicate sends accumulate in the reduction. The native call has no batch dimensions, so the
/// batch items of an operation with [`batch_dimension_count`](ParallelRaggedAllToAllOperation::batch_dimension_count)
/// are first flattened into one exchange before restoring the batched output shape.
///
/// With `B` batch items, `N` `operand` rows, `M` `output` rows, and `K` metadata entries per item, the data inputs are
/// reshaped to `B·N` and `B·M` rows, and the offsets of item `b` are rebased by `b·N` and `b·M` rows. The `(B, K)`
/// metadata are transposed to `(K, B)` before they are flattened, so that the entries that one participant sends to or
/// receives from another stay contiguous, and the flattened `output` is finally reshaped back into its batch items.
/// This matches how JAX batches `ragged_all_to_all`. The rebased metadata are `u64`.
fn lower_parallel_ragged_all_to_all<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
    operation: &ParallelRaggedAllToAllOperation,
    lowering_context: &LoweringContext<'_, '_, '_, O>,
    input_values: &[ValueRef<'b, 'c, 't>],
    input_types: &[ArrayType],
    block: &mut BlockRef<'b, 'c, 't>,
    mlir_context: &'c MlirContext<'t>,
    location: LocationRef<'c, 't>,
) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
    if operation.is_physical() {
        return Err(ProgramError::MalformedProgram(
            "`parallel_ragged_all_to_all` lowering does not support the batching-internal physical operand \
             representation"
                .to_string(),
        )
        .into());
    }

    if lowering_context.target_platform().is_some_and(|platform| platform.eq_ignore_ascii_case("cpu")) {
        return Err(ProgramError::UnsupportedOperation {
            message: "`parallel_ragged_all_to_all` is not supported by the XLA CPU backend".to_string(),
        }
        .into());
    }

    check_count!("input", input_values, 6, ProgramError);
    check_count!("input", input_types, 6, ProgramError);

    if operation.batch_dimension_count() > 0 {
        // Flatten the batch into a single exchange and reshape its result back to the batched output.
        let batch_dimension_count = operation.batch_dimension_count();
        let shapes = input_types
            .iter()
            .enumerate()
            .map(|(index, r#type)| {
                r#type.static_shape().ok_or_else(|| ProgramError::UnsupportedOperation {
                    message: format!(
                        "`parallel_ragged_all_to_all` lowering of batch dimensions requires static input shapes \
                         but input {index} has type `{type}`",
                    ),
                })
            })
            .collect::<Result<Vec<_>, _>>()?;

        let overflow = || ProgramError::UnsupportedOperation {
            message: "`parallel_ragged_all_to_all` lowering of batch dimensions overflowed its flattened extents"
                .to_string(),
        };

        let item_count = shapes[0].dimensions()[..batch_dimension_count]
            .iter()
            .try_fold(1usize, |count, &extent| count.checked_mul(extent))
            .ok_or_else(overflow)?;
        if item_count == 0 {
            return Ok(vec![input_values[1]]);
        }

        let reshape = |value: ValueRef<'b, 'c, 't>,
                       r#type: &ArrayType,
                       block: &mut BlockRef<'b, 'c, 't>|
         -> Result<ValueRef<'b, 'c, 't>, Error> {
            let tensor_type = r#type.lower(mlir_context, location)?;
            let reshaped =
                block.append_operation(stable_hlo::reshape_with_output_type(value, tensor_type, location)?)?;
            Ok(reshaped.result(0)?.as_ref())
        };

        // Each data input becomes `(B·R, A, ...)` for `R` rows per item.
        let mut flat_types = Vec::with_capacity(6);
        let mut flat_values = Vec::with_capacity(6);
        let mut row_extents = [0; 2];
        for index in 0..2 {
            let dimensions = shapes[index].dimensions();
            row_extents[index] = dimensions[batch_dimension_count];
            let flat_extent = item_count.checked_mul(row_extents[index]).ok_or_else(overflow)?;
            let flat_type = input_types[index].clone().with_shape(Shape::new(
                std::iter::once(flat_extent)
                    .chain(dimensions[batch_dimension_count + 1..].iter().copied())
                    .map(Dimension::Static)
                    .collect(),
            ));
            flat_values.push(reshape(input_values[index], &flat_type, block)?);
            flat_types.push(flat_type);
        }

        // Each metadata input becomes `(K·B)` with entry `k·B + b` holding entry `k` of item `b`.
        let metadata_length = shapes[2].dimensions()[batch_dimension_count];
        let flat_metadata_length = item_count.checked_mul(metadata_length).ok_or_else(overflow)?;
        let item_metadata_type = ArrayType::new_static(DataType::U64, [item_count, metadata_length]);
        let item_metadata_tensor_type = item_metadata_type.lower(mlir_context, location)?;
        let flat_metadata_type = ArrayType::new_static(DataType::U64, [flat_metadata_length]);
        for index in 2..6 {
            let mut value = input_values[index];
            if batch_dimension_count != 1 {
                let item_type = input_types[index]
                    .clone()
                    .with_shape(Shape::new(vec![Dimension::Static(item_count), Dimension::Static(metadata_length)]));
                value = reshape(value, &item_type, block)?;
            }

            if input_types[index].data_type() != DataType::U64 {
                let converted =
                    block.append_operation(stable_hlo::convert(value, item_metadata_tensor_type, location)?)?;
                value = converted.result(0)?.as_ref();
            }

            let row_extent = match index {
                2 => Some(row_extents[0]),
                4 => Some(row_extents[1]),
                _ => None,
            };

            if let Some(row_extent) = row_extent {
                let row_extent = u64::try_from(row_extent).map_err(|_| overflow())?;
                let items = block.append_operation(stable_hlo::iota(item_metadata_tensor_type, 0, location)?)?;
                let items = items.result(0)?.as_ref();
                let row_extent = lower_u64_scalar_constant(row_extent, block, location)?;
                let row_extent = block.append_operation(stable_hlo::broadcast(
                    row_extent,
                    item_metadata_tensor_type,
                    &[],
                    location,
                )?)?;
                let row_extent = row_extent.result(0)?.as_ref();
                let bases = block.append_operation(stable_hlo::multiply(items, row_extent, location)?)?;
                let bases = bases.result(0)?.as_ref();
                let rebased = block.append_operation(stable_hlo::add(value, bases, location)?)?;
                value = rebased.result(0)?.as_ref();
            }

            let transposed = block.append_operation(stable_hlo::transpose(value, &[1, 0], location)?)?;
            let transposed = transposed.result(0)?.as_ref();
            flat_values.push(reshape(transposed, &flat_metadata_type, block)?);
            flat_types.push(flat_metadata_type.clone());
        }

        let mut outputs = lower_unbatched_ragged_all_to_all(
            operation,
            lowering_context,
            flat_values.as_slice(),
            flat_types.as_slice(),
            block,
            mlir_context,
            location,
        )?;
        check_count!("output", outputs, 1, ProgramError);

        return Ok(vec![reshape(outputs.remove(0), &input_types[1], block)?]);
    }

    lower_unbatched_ragged_all_to_all(
        operation,
        lowering_context,
        input_values,
        input_types,
        block,
        mlir_context,
        location,
    )
}

/// Lowers an exchange without batch dimensions, ignoring the
/// [`batch_dimension_count`](ParallelRaggedAllToAllOperation::batch_dimension_count) of this operation.
fn lower_unbatched_ragged_all_to_all<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
    operation: &ParallelRaggedAllToAllOperation,
    lowering_context: &LoweringContext<'_, '_, '_, O>,
    input_values: &[ValueRef<'b, 'c, 't>],
    input_types: &[ArrayType],
    block: &mut BlockRef<'b, 'c, 't>,
    mlir_context: &'c MlirContext<'t>,
    location: LocationRef<'c, 't>,
) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
    let (replica_groups, effective_axis_size) = lowering_context.replica_groups(
        operation.axis_name(),
        Some(operation.axis_size()),
        operation.axis_index_groups(),
    )?;
    if !operation.accumulates_updates() {
        return Ok(vec![emit_parallel_ragged_all_to_all_custom_call(
            lowering_context,
            replica_groups.as_slice(),
            input_values,
            block,
            mlir_context,
            location,
        )?]);
    }

    let metadata_length = input_types[2].shape().dimensions()[0].value().ok_or_else(|| {
        ProgramError::MalformedProgram(
            "`parallel_ragged_all_to_all` additive lowering requires a static metadata length".to_string(),
        )
    })?;

    if metadata_length % effective_axis_size != 0 {
        return Err(ProgramError::MalformedProgram(format!(
            "`parallel_ragged_all_to_all` metadata length {metadata_length} is not divisible by group size \
             {effective_axis_size}",
        ))
        .into());
    }

    let transfers_per_participant = metadata_length / effective_axis_size;
    let output_extent = input_types[1].shape().dimensions()[0].value().ok_or_else(|| {
        ProgramError::MalformedProgram(
            "`parallel_ragged_all_to_all` additive lowering requires a static output leading dimension".to_string(),
        )
    })?;

    let expanded_extent = metadata_length.checked_mul(output_extent).ok_or_else(|| {
        ProgramError::MalformedProgram(
            "`parallel_ragged_all_to_all` additive lowering overflowed its expanded output extent".to_string(),
        )
    })?;

    let mut expanded_dimensions = input_types[1].shape().dimensions().to_vec();
    expanded_dimensions[0] = Dimension::Static(expanded_extent);
    let expanded_output_type = input_types[1].clone().with_shape(Shape::new(expanded_dimensions));
    let expanded_output = if expanded_output_type.static_shape().is_some() {
        expanded_output_type.lower_i64_splat_in_declared_memory(0, block, location)?
    } else {
        let physical_type = expanded_output_type.physical_bound_type()?;
        let zero = physical_type.lower_i64_splat_in_declared_memory(0, block, location)?;
        let dimension_sources =
            (0..expanded_output_type.rank()).map(|axis| (input_values[1], axis)).collect::<Vec<_>>();
        expanded_output_type.restore_dynamic_dimensions(
            zero,
            dimension_sources.as_slice(),
            block,
            mlir_context,
            location,
        )?
    };

    let metadata_type = input_types[2].clone().with_data_type(DataType::U64);
    let metadata_tensor_type = metadata_type.lower(mlir_context, location)?;
    let metadata = input_values[2..]
        .iter()
        .zip(&input_types[2..])
        .map(|(&value, r#type)| {
            if r#type.data_type() == DataType::U64 {
                return Ok(value);
            }
            let converted = block.append_operation(stable_hlo::convert(value, metadata_tensor_type, location)?)?;
            Ok(converted.result(0)?.as_ref())
        })
        .collect::<Result<Vec<_>, Error>>()?;
    let metadata_indices = block.append_operation(stable_hlo::iota(metadata_tensor_type, 0, location)?)?;
    let metadata_indices = metadata_indices.result(0)?.as_ref();
    let transfers_per_participant_value = lower_u64_scalar_constant(
        u64::try_from(transfers_per_participant).map_err(|_| {
            ProgramError::MalformedProgram(
                "`parallel_ragged_all_to_all` transfers per participant cannot be represented as `u64`".to_string(),
            )
        })?,
        block,
        location,
    )?;

    let transfer_count = block.append_operation(stable_hlo::broadcast(
        transfers_per_participant_value,
        metadata_tensor_type,
        &[],
        location,
    )?)?;
    let transfer_count = transfer_count.result(0)?.as_ref();
    let transfer_slots = block.append_operation(stable_hlo::remainder(metadata_indices, transfer_count, location)?)?;
    let transfer_slots = transfer_slots.result(0)?.as_ref();
    let source_axis_index = lower_axis_index(
        &AxisIndexOperation::new(operation.axis_name().to_string()),
        lowering_context,
        block,
        mlir_context,
        location,
    )?;

    let source_group_position = if let Some(groups) = operation.axis_index_groups() {
        let mut positions = vec![0i64; operation.axis_size()];
        for group in groups {
            for (position, &axis_index) in group.iter().enumerate() {
                positions[axis_index] = i64::try_from(position).map_err(|_| {
                    ProgramError::MalformedProgram(format!(
                        "`parallel_ragged_all_to_all` group position {position} cannot be represented as an `i64` \
                         backend attribute",
                    ))
                })?;
            }
        }
        let positions_type =
            (ArrayType::new_static(DataType::I64, [operation.axis_size()])).lower(mlir_context, location)?;
        let positions = mlir_context.dense_i64_elements_attribute(positions_type, positions.as_slice())?;
        let positions = block.append_operation(stable_hlo::constant(positions, location)?)?;
        let positions = positions.result(0)?.as_ref();
        let position =
            block.append_operation(stable_hlo::dynamic_slice(positions, &[source_axis_index], &[1], location)?)?;
        let position = position.result(0)?.as_ref();
        let position = block.append_operation(stable_hlo::convert(
            position,
            ArrayType::new_static(DataType::U64, [1]).lower(mlir_context, location)?,
            location,
        )?)?;
        let position = position.result(0)?.as_ref();
        let position = block.append_operation(stable_hlo::reshape_with_output_type(
            position,
            ArrayType::scalar(DataType::U64).lower(mlir_context, location)?,
            location,
        )?)?;
        position.result(0)?.as_ref()
    } else {
        source_axis_index
    };

    let source_copy_base = block.append_operation(stable_hlo::multiply(
        source_group_position,
        transfers_per_participant_value,
        location,
    )?)?;
    let source_copy_base = source_copy_base.result(0)?.as_ref();
    let source_copy_base =
        block.append_operation(stable_hlo::broadcast(source_copy_base, metadata_tensor_type, &[], location)?)?;
    let source_copy_base = source_copy_base.result(0)?.as_ref();
    let copy_indices = block.append_operation(stable_hlo::add(source_copy_base, transfer_slots, location)?)?;
    let copy_indices = copy_indices.result(0)?.as_ref();

    let copy_stride = DataType::U64.lower_i64_splat_attribute(
        metadata_tensor_type,
        i64::try_from(output_extent).map_err(|_| {
            ProgramError::MalformedProgram(format!(
                "`parallel_ragged_all_to_all` output extent {output_extent} cannot be represented by its metadata",
            ))
        })?,
        mlir_context,
    )?;
    let copy_stride = block.append_operation(stable_hlo::constant(copy_stride, location)?)?;
    let copy_stride = copy_stride.result(0)?.as_ref();
    let copy_offsets = block.append_operation(stable_hlo::multiply(copy_indices, copy_stride, location)?)?;
    let copy_offsets = copy_offsets.result(0)?.as_ref();
    let output_offsets = block.append_operation(stable_hlo::add(metadata[2], copy_offsets, location)?)?;
    let output_offsets = output_offsets.result(0)?.as_ref();
    let transfer_inputs = [input_values[0], expanded_output, metadata[0], metadata[1], output_offsets, metadata[3]];
    let expanded = emit_parallel_ragged_all_to_all_custom_call(
        lowering_context,
        replica_groups.as_slice(),
        transfer_inputs.as_slice(),
        block,
        mlir_context,
        location,
    )?;

    let mut copy_dimensions = input_types[1].shape().dimensions().to_vec();
    copy_dimensions[0] = Dimension::Static(output_extent);
    copy_dimensions.insert(0, Dimension::Static(metadata_length));
    let copy_type = (input_types[1].clone().with_shape(Shape::new(copy_dimensions))).lower(mlir_context, location)?;
    let copies = block.append_operation(stable_hlo::reshape_with_output_type(expanded, copy_type, location)?)?;
    let copies = copies.result(0)?.as_ref();
    let contribution = ReductionKind::Sum.lower(&[0], copies, &input_types[1], None, block, mlir_context, location)?;

    let sum = block.append_operation(stable_hlo::add(input_values[1], contribution, location)?)?;
    Ok(vec![sum.result(0)?.as_ref()])
}

/// Emits one overwrite-mode `parallel_ragged_all_to_all` typed-FFI custom call.
fn emit_parallel_ragged_all_to_all_custom_call<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
    lowering_context: &LoweringContext<'_, '_, '_, O>,
    replica_groups: &[Vec<usize>],
    inputs: &[ValueRef<'b, 'c, 't>],
    block: &mut BlockRef<'b, 'c, 't>,
    mlir_context: &'c MlirContext<'t>,
    location: LocationRef<'c, 't>,
) -> Result<ValueRef<'b, 'c, 't>, Error> {
    check_count!("input", inputs, 6, ProgramError);

    let group_size = replica_groups.first().map(Vec::len).unwrap_or(0);
    if replica_groups.iter().any(|group| group.len() != group_size) {
        return Err(ProgramError::MalformedProgram(
            "`parallel_ragged_all_to_all` replica groups must all have the same size".to_string(),
        )
        .into());
    }

    let replica_group_type = mlir_context.tensor_type(
        mlir_context.signless_integer_type(64),
        &[MlirSize::Static(replica_groups.len()), MlirSize::Static(group_size)],
        None,
        location,
    )?;

    let replica_group_values = replica_groups
        .iter()
        .flatten()
        .map(|&device| {
            i64::try_from(device).map_err(|_| {
                ProgramError::MalformedProgram(format!(
                    "`parallel_ragged_all_to_all` replica id {device} cannot be represented as an `i64` backend \
                     attribute",
                ))
            })
        })
        .collect::<Result<Vec<_>, _>>()?;

    let replica_groups =
        mlir_context.dense_i64_elements_attribute(replica_group_type, replica_group_values.as_slice())?;
    let channel_id = lowering_context.allocate_channel_id();
    let channel_id = i64::try_from(channel_id).map_err(|_| {
        ProgramError::MalformedProgram(format!(
            "`parallel_ragged_all_to_all` channel id {channel_id} cannot be represented as an `i64` backend \
             attribute",
        ))
    })?;

    let configuration = mlir_context.dictionary_attribute(&[
        mlir_context.named_attribute(mlir_context.identifier("replica_groups"), replica_groups.as_ref()),
        mlir_context.named_attribute(
            mlir_context.identifier("channel_id"),
            mlir_context.integer_attribute(mlir_context.signless_integer_type(64), channel_id),
        ),
    ]);

    let output_type = inputs[1].r#type()?;
    let custom_call = block.append_operation(stable_hlo::custom_call(
        inputs,
        "ragged_all_to_all",
        false,
        Some(configuration.as_ref()),
        CustomCallApiVersion::TypedFfi,
        &[],
        None,
        &[],
        None,
        &[output_type],
        location,
    )?)?;

    Ok(custom_call.result(0)?.as_ref())
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "cuda-13")]
    use std::collections::HashMap;
    #[cfg(feature = "cuda-13")]
    use std::sync::Arc;

    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use ryft_core::{
        Array as CoreArray, ArrayBatch, ArrayOperation, BatchAxis, BatchAxisSpecification, BatchableOperation,
        BatchingContext, Context, Differentiate, DimensionBounds, DimensionVariable, EmptyRegionDriver,
        Error as CoreError, LogicalMesh, MeshAxis, MeshAxisType, ParallelRaggedAllToAll, Reduce, ShardMap,
        ShardMapBoundary, ShardMapOptions, Sharding, ShardingDimension, StagingContext, TracingContext, Value, batch,
    };
    use ryft_mlir::Location;

    #[cfg(feature = "cuda-13")]
    use ryft_core::{Device, DeviceMesh, shard_map};
    #[cfg(feature = "cuda-13")]
    use ryft_pjrt::{
        BufferType, Client, ExecutionDeviceInputs, ExecutionInput, LoadedExecutable, Program as PjrtProgram,
    };

    use crate::lowering::contexts::ProgramLoweringContext;
    use crate::lowering::tests::{shard_map_module, test_manual_mesh, test_sharding};
    use crate::{ArrayTracer, LoweringOptions, ProgramLoweringExtension, TracedProgram, trace_with_context};

    #[cfg(feature = "cuda-13")]
    use crate::distributed::tests::{run_as_cuda_rank, run_cuda_rank_pair};
    #[cfg(feature = "cuda-13")]
    use crate::lowering::tests::static_sharded_array_type;
    #[cfg(feature = "cuda-13")]
    use crate::tests::{cuda_client, test_compilation_options, values_from_bytes, values_to_bytes};
    #[cfg(feature = "cuda-13")]
    use crate::{Array, ExecutionArguments, FromPjrt, Session, trace};

    use super::*;

    /// Batches an exchange over the axis `x` at a named batch level and returns the exchange that it binds.
    fn bind_batched_parallel_ragged_all_to_all(
        batch_axis_name: &str,
    ) -> Result<ParallelRaggedAllToAllOperation, Error> {
        let context = TracingContext::<CoreArray, ArrayOperation<CoreArray>>::new();
        let operand = context.input(ArrayType::new_static(DataType::F32, [2, 3]));
        let output = context.input(ArrayType::new_static(DataType::F32, [2, 4]));
        let metadata = context.lift(CoreArray::matrix(2, 2, vec![0i32; 4])?)?;
        let inputs = [operand, output, metadata.clone(), metadata.clone(), metadata.clone(), metadata]
            .into_iter()
            .map(|input| ArrayBatch::new(input, BatchAxis::new(0)))
            .collect::<Result<Vec<_>, _>>()?;
        let batching_context = BatchingContext::new(context.clone(), 2).with_axis_name(batch_axis_name.to_string());
        let outputs = ParallelRaggedAllToAllOperation::new("x".to_string(), 2).batch(
            &batching_context,
            &EmptyRegionDriver,
            inputs.as_slice(),
        )?;
        assert_eq!(outputs.len(), 1);
        let builder = context.builder();
        let builder = builder.borrow();
        let operation = builder.instructions().iter().find_map(|instruction| match instruction.operation() {
            ArrayOperation::ParallelRaggedAllToAll(operation) => Some(operation.clone()),
            _ => None,
        });
        // The batching rule binds exactly one exchange.
        Ok(operation.unwrap())
    }

    /// Executes the exchange on this process's one addressable partition and reads back all its `f32` outputs.
    #[cfg(feature = "cuda-13")]
    fn execute_on_cuda<'c>(
        client: &'c Client<'_>,
        executable: &LoadedExecutable<'c>,
        inputs: Vec<(Vec<u8>, BufferType, Vec<u64>)>,
    ) -> Vec<Vec<f32>> {
        let devices = executable.addressable_devices().unwrap();
        assert_eq!(devices.len(), 1);
        let inputs = inputs
            .into_iter()
            .map(|(bytes, buffer_type, shape)| ExecutionInput {
                buffer: Arc::new(
                    client.buffer(bytes.as_slice(), buffer_type, shape, None, devices[0].clone(), None).unwrap(),
                ),
                donatable: false,
            })
            .collect::<Vec<_>>();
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
            .unwrap();
        assert_eq!(outputs.len(), 1);
        outputs
            .remove(0)
            .outputs
            .into_iter()
            .map(|output| {
                assert_eq!(output.element_type().unwrap(), BufferType::F32);
                let bytes = output.copy_to_host(None).unwrap().r#await().unwrap();
                values_from_bytes::<f32>(bytes.as_slice())
            })
            .collect()
    }

    #[test]
    fn test_parallel_ragged_all_to_all_operation_lower() -> Result<(), Error> {
        let mesh = test_manual_mesh("x", 2);
        let varying = Sharding::replicated(mesh.clone(), 1).with_varying_manual_axes(["x"])?;
        let boundary = ShardMapBoundary::new(mesh, Vec::new(), Vec::new(), Vec::new()).map_err(ProgramError::from)?;
        let operation = ParallelRaggedAllToAllOperation::new("x".to_string(), 2);
        let input_types = [
            (DataType::F32, 3),
            (DataType::F32, 4),
            (DataType::I32, 2),
            (DataType::I32, 2),
            (DataType::I32, 2),
            (DataType::I32, 2),
        ]
        .map(|(data_type, extent)| ArrayType::new_static(data_type, [extent]).with_sharding(varying.clone()));
        let input_types = input_types.into_iter().collect::<Result<Vec<_>, _>>()?;
        let output_types = operation.infer_output_types(&input_types, &[]).map_err(ProgramError::from)?;
        let context = MlirContext::new();
        let location = context.unknown_location();
        let module = context.module(location)?;
        let mut body = module.body()?;
        let inputs = input_types
            .iter()
            .map(|r#type| {
                let iota = body.append_operation(stable_hlo::iota(r#type.lower(&context, location)?, 0, location)?)?;
                Ok(iota.result(0)?.as_ref())
            })
            .collect::<Result<Vec<_>, Error>>()?;
        let lowering_context: LoweringContext =
            LoweringContext::new(ProgramLoweringContext::new(), body, location.as_ref());
        let mut lowering_context: LoweringContext = lowering_context.enter_manual_region(boundary, body);

        // An overwrite exchange without batch dimensions maps onto one typed-FFI `ragged_all_to_all` custom call whose
        // result has the type of `output`.
        assert_eq!(operation.lower(&mut lowering_context, &inputs, &input_types, &output_types)?.len(), 1);
        assert_eq!(
            module.to_string(),
            indoc! {r#"
                module {
                  %0 = stablehlo.iota dim = 0 : tensor<3xf32>
                  %1 = stablehlo.iota dim = 0 : tensor<4xf32>
                  %2 = stablehlo.iota dim = 0 : tensor<2xi32>
                  %3 = stablehlo.iota dim = 0 : tensor<2xi32>
                  %4 = stablehlo.iota dim = 0 : tensor<2xi32>
                  %5 = stablehlo.iota dim = 0 : tensor<2xi32>
                  %6 = stablehlo.custom_call @ragged_all_to_all(%0, %1, %2, %3, %4, %5) {api_version = 4 : i32, backend_config = {channel_id = 1 : i64, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>}} : (tensor<3xf32>, tensor<4xf32>, tensor<2xi32>, tensor<2xi32>, tensor<2xi32>, tensor<2xi32>) -> tensor<4xf32>
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_parallel_ragged_all_to_all_operation_lower_in_parent() -> Result<(), Error> {
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Manual)?])?;
        let sharding = test_sharding(&mesh, vec![ShardingDimension::sharded(["x"])], vec![]);

        // Inside a `shard_map`, the exchange lowers in its parent family to the same custom call, with the same
        // operands and backend configuration as the lowering of JAX's `ragged_all_to_all`.
        let module = shard_map_module::<_, Vec<ArrayType>, ArrayType>(
            |_, inputs: Vec<ArrayTracer>| {
                inputs[0].parallel_ragged_all_to_all("x", &inputs[1], &inputs[2], &inputs[3], &inputs[4], &inputs[5])
            },
            vec![
                ArrayType::new_static(DataType::F32, [6]),
                ArrayType::new_static(DataType::F32, [8]),
                ArrayType::new_static(DataType::I32, [4]),
                ArrayType::new_static(DataType::I32, [4]),
                ArrayType::new_static(DataType::I32, [4]),
                ArrayType::new_static(DataType::I32, [4]),
            ],
            mesh.clone(),
            vec![sharding.clone(); 6],
            sharding,
            ShardMapOptions::new(),
        )?;
        assert_eq!(
            module,
            indoc! {"
                module {
                  sdy.mesh @mesh = <[\"x\"=2]>
                  func.func @main(%arg0: tensor<6xf32> \
                  {sdy.sharding = #sdy.sharding<@mesh, [{\"x\"}]>}, %arg1: tensor<8xf32> \
                  {sdy.sharding = #sdy.sharding<@mesh, [{\"x\"}]>}, %arg2: tensor<4xi32> \
                  {sdy.sharding = #sdy.sharding<@mesh, [{\"x\"}]>}, %arg3: tensor<4xi32> \
                  {sdy.sharding = #sdy.sharding<@mesh, [{\"x\"}]>}, %arg4: tensor<4xi32> \
                  {sdy.sharding = #sdy.sharding<@mesh, [{\"x\"}]>}, %arg5: tensor<4xi32> \
                  {sdy.sharding = #sdy.sharding<@mesh, [{\"x\"}]>}) -> \
                  (tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{\"x\"}]>}) {
                    %0 = sdy.manual_computation(%arg0, %arg1, %arg2, %arg3, %arg4, %arg5) \
                    in_shardings=[<@mesh, [{\"x\"}]>, <@mesh, [{\"x\"}]>, <@mesh, [{\"x\"}]>, \
                    <@mesh, [{\"x\"}]>, <@mesh, [{\"x\"}]>, <@mesh, [{\"x\"}]>] \
                    out_shardings=[<@mesh, [{\"x\"}]>] manual_axes={\"x\"} \
                    (%arg6: tensor<3xf32>, %arg7: tensor<4xf32>, %arg8: tensor<2xi32>, \
                    %arg9: tensor<2xi32>, %arg10: tensor<2xi32>, %arg11: tensor<2xi32>) {
                      %1 = stablehlo.custom_call @ragged_all_to_all\
                      (%arg6, %arg7, %arg8, %arg9, %arg10, %arg11) \
                      {api_version = 4 : i32, backend_config = {channel_id = 1 : i64, \
                      replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>}} : \
                      (tensor<3xf32>, tensor<4xf32>, tensor<2xi32>, tensor<2xi32>, \
                      tensor<2xi32>, tensor<2xi32>) -> tensor<4xf32>
                      sdy.return %1 : tensor<4xf32>
                    } : (tensor<6xf32>, tensor<8xf32>, tensor<4xi32>, tensor<4xi32>, \
                    tensor<4xi32>, tensor<4xi32>) -> tensor<8xf32>
                    return %0 : tensor<8xf32>
                  }
                }
            "},
        );

        Ok(())
    }

    #[cfg(feature = "cuda-13")]
    #[test]
    fn test_parallel_ragged_all_to_all_operation_lower_in_parent_executes_u64_metadata_on_cuda() {
        // XLA's GPU `ragged_all_to_all` receives `u64` metadata from three sources, namely inputs that are already
        // `u64`, the rebased metadata of an exchange with a batch dimension, and the rebased metadata of the additive
        // transpose. A single-participant axis exercises all three on one device.
        let client = cuda_client();
        let mesh = test_manual_mesh("x", 1);
        let execute = |program: String, inputs| {
            let executable = client
                .compile(
                    &PjrtProgram::Mlir { bytecode: program.into_bytes() },
                    &test_compilation_options(client, Some(1)),
                )
                .unwrap();
            execute_on_cuda(client, &executable, inputs).remove(0)
        };
        // Direct `u64` metadata copies `operand` rows `1..3` into `output` rows `0..2`.
        let sharding = test_sharding(&mesh, vec![ShardingDimension::sharded(["x"])], vec![]);
        let module = shard_map_module::<_, Vec<ArrayType>, ArrayType>(
            |_, inputs: Vec<ArrayTracer>| {
                inputs[0].parallel_ragged_all_to_all("x", &inputs[1], &inputs[2], &inputs[3], &inputs[4], &inputs[5])
            },
            vec![
                ArrayType::new_static(DataType::F32, [3]),
                ArrayType::new_static(DataType::F32, [4]),
                ArrayType::new_static(DataType::U64, [1]),
                ArrayType::new_static(DataType::U64, [1]),
                ArrayType::new_static(DataType::U64, [1]),
                ArrayType::new_static(DataType::U64, [1]),
            ],
            mesh.clone(),
            vec![sharding.clone(); 6],
            sharding.clone(),
            ShardMapOptions::new(),
        )
        .unwrap();
        let metadata = |value: u64| (values_to_bytes::<u64>(&[value]), BufferType::U64, vec![1]);
        assert_eq!(
            execute(
                module,
                vec![
                    (values_to_bytes::<f32>(&[10.0, 11.0, 12.0]), BufferType::F32, vec![3]),
                    (values_to_bytes::<f32>(&[100.0, 101.0, 102.0, 103.0]), BufferType::F32, vec![4]),
                    metadata(1),
                    metadata(2),
                    metadata(0),
                    metadata(2),
                ],
            ),
            vec![11.0, 12.0, 102.0, 103.0],
        );

        // Batching over `y` adds a batch dimension, whose lowering widens the `i32` metadata to `u64` and rebases the
        // offsets of the second item.
        let batched_sharding =
            test_sharding(&mesh, vec![ShardingDimension::sharded(["x"]), ShardingDimension::replicated()], vec![]);
        let program = shard_map_module::<_, Vec<ArrayType>, ArrayType>(
            |_, inputs: Vec<ArrayTracer>| {
                Ok(batch(
                    |inputs: Vec<_>| {
                        inputs[0]
                            .parallel_ragged_all_to_all("x", &inputs[1], &inputs[2], &inputs[3], &inputs[4], &inputs[5])
                    },
                    inputs,
                    vec![BatchAxis::new(0); 6],
                    BatchAxis::new(0),
                    BatchAxisSpecification::named("y"),
                )?)
            },
            vec![
                ArrayType::new_static(DataType::F32, [2, 3]),
                ArrayType::new_static(DataType::F32, [2, 4]),
                ArrayType::new_static(DataType::I32, [2, 1]),
                ArrayType::new_static(DataType::I32, [2, 1]),
                ArrayType::new_static(DataType::I32, [2, 1]),
                ArrayType::new_static(DataType::I32, [2, 1]),
            ],
            mesh.clone(),
            vec![batched_sharding.clone(); 6],
            batched_sharding,
            ShardMapOptions::new(),
        )
        .unwrap();
        assert!(program.contains("tensor<2xui64>"));
        let metadata = |values: [i32; 2]| (values_to_bytes::<i32>(&values), BufferType::I32, vec![2, 1]);
        assert_eq!(
            execute(
                program,
                vec![
                    (values_to_bytes::<f32>(&[10.0, 11.0, 12.0, 20.0, 21.0, 22.0]), BufferType::F32, vec![2, 3]),
                    (
                        values_to_bytes::<f32>(&[100.0, 101.0, 102.0, 103.0, 200.0, 201.0, 202.0, 203.0]),
                        BufferType::F32,
                        vec![2, 4],
                    ),
                    metadata([1, 0]),
                    metadata([2, 1]),
                    metadata([0, 3]),
                    metadata([2, 1]),
                ],
            ),
            vec![11.0, 12.0, 102.0, 103.0, 200.0, 201.0, 202.0, 20.0],
        );

        // The gradient of the summed exchange with respect to `operand` lowers through the additive transpose, whose
        // rebased metadata are `u64`. Only the sent rows `1..3` reach the sum.
        let program = shard_map_module::<_, Vec<ArrayType>, ArrayType>(
            |_, inputs: Vec<ArrayTracer>| {
                Ok(inputs[0]
                    .domain()
                    .differentiate_at(inputs[0].clone())
                    .with_captures((
                        inputs[1].clone(),
                        inputs[2].clone(),
                        inputs[3].clone(),
                        inputs[4].clone(),
                        inputs[5].clone(),
                    ))
                    .gradient(|operand, (output, input_offsets, send_sizes, output_offsets, receive_sizes)| {
                        operand
                            .parallel_ragged_all_to_all(
                                "x",
                                &output,
                                &input_offsets,
                                &send_sizes,
                                &output_offsets,
                                &receive_sizes,
                            )
                            .map(|result| result.reduce(&[0], ReductionKind::Sum).unwrap())
                    })?)
            },
            vec![
                ArrayType::new_static(DataType::F32, [3]),
                ArrayType::new_static(DataType::F32, [4]),
                ArrayType::new_static(DataType::I32, [1]),
                ArrayType::new_static(DataType::I32, [1]),
                ArrayType::new_static(DataType::I32, [1]),
                ArrayType::new_static(DataType::I32, [1]),
            ],
            mesh,
            vec![sharding.clone(); 6],
            sharding,
            ShardMapOptions::new(),
        )
        .unwrap();
        assert!(program.contains("tensor<1xui64>"));
        let metadata = |value: i32| (values_to_bytes::<i32>(&[value]), BufferType::I32, vec![1]);
        assert_eq!(
            execute(
                program,
                vec![
                    (values_to_bytes::<f32>(&[10.0, 11.0, 12.0]), BufferType::F32, vec![3]),
                    (values_to_bytes::<f32>(&[0.0; 4]), BufferType::F32, vec![4]),
                    metadata(1),
                    metadata(2),
                    metadata(0),
                    metadata(2),
                ],
            ),
            vec![0.0, 1.0, 1.0],
        );
    }

    #[cfg(feature = "cuda-13")]
    #[test]
    fn test_parallel_ragged_all_to_all_operation_lower_in_parent_executes_pullback_on_cuda() {
        let mesh = test_manual_mesh("x", 1);
        let sharding = test_sharding(&mesh, vec![ShardingDimension::sharded(["x"])], vec![]);
        let module = shard_map_module::<_, Vec<ArrayType>, Vec<ArrayType>>(
            |_, inputs: Vec<ArrayTracer>| {
                let (primal, pullback) = inputs[0]
                    .domain()
                    .differentiate_at((inputs[0].clone(), inputs[1].clone()))
                    .with_captures(inputs[2..6].to_vec())
                    .vjp(|(operand, seed), metadata| {
                        operand.parallel_ragged_all_to_all(
                            "x",
                            &seed,
                            &metadata[0],
                            &metadata[1],
                            &metadata[2],
                            &metadata[3],
                        )
                    })?;
                let (operand_cotangent, seed_cotangent) = pullback.apply_materialized(inputs[6].clone())?;
                Ok(vec![primal, operand_cotangent, seed_cotangent])
            },
            vec![
                ArrayType::new_static(DataType::F32, [4]),
                ArrayType::new_static(DataType::F32, [5]),
                ArrayType::new_static(DataType::I32, [3]),
                ArrayType::new_static(DataType::I32, [3]),
                ArrayType::new_static(DataType::I32, [3]),
                ArrayType::new_static(DataType::I32, [3]),
                ArrayType::new_static(DataType::F32, [5]),
            ],
            mesh,
            vec![sharding.clone(); 7],
            vec![sharding; 3],
            ShardMapOptions::new(),
        )
        .unwrap();
        let client = cuda_client();
        let executable = client
            .compile(&PjrtProgram::Mlir { bytecode: module.into_bytes() }, &test_compilation_options(client, Some(1)))
            .unwrap();
        // Distinct cotangents identify each copied row. Only the two untouched positions flow back to the seed.
        let outputs = execute_on_cuda(
            client,
            &executable,
            vec![
                (values_to_bytes::<f32>(&[1., 2., 3., 4.]), BufferType::F32, vec![4]),
                (values_to_bytes::<f32>(&[100., 101., 102., 103., 104.]), BufferType::F32, vec![5]),
                (values_to_bytes::<i32>(&[0, 2, 4]), BufferType::I32, vec![3]),
                (values_to_bytes::<i32>(&[2, 1, 0]), BufferType::I32, vec![3]),
                (values_to_bytes::<i32>(&[1, 4, 5]), BufferType::I32, vec![3]),
                (values_to_bytes::<i32>(&[2, 1, 0]), BufferType::I32, vec![3]),
                (values_to_bytes::<f32>(&[1., 2., 3., 4., 5.]), BufferType::F32, vec![5]),
            ],
        );
        assert_eq!(outputs, [vec![100., 1., 2., 103., 3.], vec![2., 3., 5., 0.], vec![1., 0., 0., 4., 0.]]);
    }

    #[cfg(feature = "cuda-13")]
    #[test]
    #[ignore = "entry point of a process of a multi-process test"]
    fn test_parallel_ragged_all_to_all_cuda_process_helper() {
        run_as_cuda_rank(|_, client| {
            let rank = client.process_index().unwrap();
            let mesh = test_manual_mesh("x", 2);
            let sharding = test_sharding(&mesh, vec![ShardingDimension::sharded(["x"])], vec![]);
            let module = shard_map_module::<_, Vec<ArrayType>, ArrayType>(
                |_, inputs: Vec<ArrayTracer>| {
                    inputs[0]
                        .parallel_ragged_all_to_all("x", &inputs[1], &inputs[2], &inputs[3], &inputs[4], &inputs[5])
                },
                vec![
                    ArrayType::new_static(DataType::F32, [8]),
                    ArrayType::new_static(DataType::F32, [10]),
                    ArrayType::new_static(DataType::I32, [4]),
                    ArrayType::new_static(DataType::I32, [4]),
                    ArrayType::new_static(DataType::I32, [4]),
                    ArrayType::new_static(DataType::I32, [4]),
                ],
                mesh,
                vec![sharding.clone(); 6],
                sharding,
                ShardMapOptions::new(),
            )
            .unwrap();
            let executable = client
                .compile(
                    &PjrtProgram::Mlir { bytecode: module.into_bytes() },
                    &test_compilation_options(client, Some(2)),
                )
                .unwrap();
            let operand = [[1., 2., 3., 4.], [5., 6., 7., 8.]][rank];
            let seed = [[100., 101., 102., 103., 104.], [105., 106., 107., 108., 109.]][rank];
            let exchange = |input_offsets: [[i32; 2]; 2], send_sizes, output_offsets, receive_sizes| {
                let mut inputs = vec![
                    (values_to_bytes::<f32>(&operand), BufferType::F32, vec![4]),
                    (values_to_bytes::<f32>(&seed), BufferType::F32, vec![5]),
                ];
                inputs.extend(
                    [input_offsets, send_sizes, output_offsets, receive_sizes]
                        .map(|metadata| (values_to_bytes(&metadata[rank]), BufferType::I32, vec![2])),
                );
                let mut outputs = execute_on_cuda(client, &executable, inputs);
                assert_eq!(outputs.len(), 1);
                outputs.remove(0)
            };

            // Each sender chooses offsets in the remote seed. Reuse the executable with empty self-transfers at
            // one-past-the-end offsets and unequal transfer sizes in the two directions.
            let mixed = exchange([[0, 1], [0, 2]], [[1, 2], [2, 1]], [[1, 0], [3, 3]], [[1, 2], [2, 1]]);
            let remote_only = exchange([[4, 1], [0, 4]], [[0, 2], [1, 0]], [[5, 1], [3, 5]], [[0, 1], [2, 0]]);
            assert_eq!(mixed, [[100., 1., 102., 5., 6.], [2., 3., 107., 7., 109.]][rank]);
            assert_eq!(remote_only, [[100., 101., 102., 5., 104.], [105., 2., 3., 108., 109.]][rank]);
        });
    }

    #[cfg(feature = "cuda-13")]
    #[test]
    #[ignore = "requires one CUDA GPU with NCCL multi-rank support and CUDA MPS"]
    fn test_parallel_ragged_all_to_all_on_two_cuda_processes() {
        run_cuda_rank_pair(
            "operations::collectives::parallel_ragged_all_to_all::tests::\
             test_parallel_ragged_all_to_all_cuda_process_helper",
        );
    }

    #[cfg(feature = "cuda-13")]
    #[test]
    fn test_parallel_ragged_all_to_all_operation_lower_in_parent_executes_overlapping_sends_on_cuda() {
        let client = cuda_client();
        let session = Session::builder().client(client).build().unwrap();
        let client_devices = client.addressable_devices().unwrap();
        if client_devices.len() < 2 {
            return;
        }
        let client_devices = &client_devices[..2];
        let devices = client_devices.iter().map(|device| Device::from_pjrt(device).unwrap()).collect::<Vec<_>>();
        let device_mesh = DeviceMesh::new(
            LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Manual).unwrap()]).unwrap(),
            devices,
        )
        .unwrap();
        let sharding =
            Sharding::new(device_mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let input_types = vec![
            ArrayType::new_static(DataType::I32, [6]),
            ArrayType::new_static(DataType::I32, [8]),
            ArrayType::new_static(DataType::I32, [4]),
            ArrayType::new_static(DataType::I32, [4]),
            ArrayType::new_static(DataType::I32, [4]),
            ArrayType::new_static(DataType::I32, [4]),
        ];
        let traced: TracedProgram<Vec<ArrayType>, ArrayType> = trace(
            {
                let mesh = device_mesh.logical_mesh().clone();
                let shardings = vec![sharding.clone(); 6];
                let output_sharding = sharding.clone();
                move |inputs: Vec<ArrayTracer>| {
                    shard_map(
                        |inputs: Vec<ArrayTracer>| {
                            inputs[0].parallel_ragged_all_to_all(
                                "x", &inputs[1], &inputs[2], &inputs[3], &inputs[4], &inputs[5],
                            )
                        },
                        inputs,
                        mesh.clone(),
                        shardings.clone(),
                        output_sharding.clone(),
                        ShardMapOptions::new(),
                    )
                    .unwrap()
                }
            },
            input_types,
        )
        .unwrap();
        let mlir_program = traced.to_rendered_mlir("main", &LoweringOptions::new()).unwrap();
        let local_inputs = [
            [[1i32, 2, 2].as_slice(), [3i32, 4, 0].as_slice()],
            [[0i32, 0, 0, 0].as_slice(), [0i32, 0, 0, 0].as_slice()],
            [[0i32, 1].as_slice(), [0i32, 1].as_slice()],
            [[1i32, 2].as_slice(), [1i32, 1].as_slice()],
            [[0i32, 0].as_slice(), [1i32, 2].as_slice()],
            [[1i32, 1].as_slice(), [2i32, 1].as_slice()],
        ];
        let input_arrays = local_inputs
            .iter()
            .zip([6, 8, 4, 4, 4, 4])
            .map(|(values, global_extent)| {
                let buffers = client_devices
                    .iter()
                    .zip(values)
                    .map(|(device, values)| {
                        client
                            .buffer(
                                values_to_bytes::<i32>(values).as_slice(),
                                BufferType::I32,
                                [values.len() as u64],
                                None,
                                device.clone(),
                                None,
                            )
                            .unwrap()
                    })
                    .collect::<Vec<_>>();
                Array::from_addressable_buffers(
                    &session,
                    static_sharded_array_type(DataType::I32, &[global_extent], sharding.clone()),
                    device_mesh.clone(),
                    None,
                    buffers,
                )
                .unwrap()
            })
            .collect::<Vec<_>>();
        let executable = client
            .compile(
                &PjrtProgram::Mlir { bytecode: mlir_program.into_bytes() },
                &test_compilation_options(client, Some(2)),
            )
            .unwrap();
        let execution_device_ids = executable
            .addressable_devices()
            .unwrap()
            .iter()
            .map(|device| device.id().unwrap())
            .collect::<Vec<_>>();
        let execute_arguments = ExecutionArguments::from_arrays(input_arrays, execution_device_ids.as_slice()).unwrap();
        let outputs = executable
            .execute(
                execute_arguments.as_execution_device_inputs(),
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
            .unwrap();

        let expected = client_devices
            .iter()
            .zip([[1i32, 3, 0, 0], [2i32, 2, 4, 0]])
            .map(|(device, values)| (device.id().unwrap(), values))
            .collect::<HashMap<_, _>>();
        for (output, device_id) in outputs.into_iter().zip(execution_device_ids.iter().copied()) {
            let bytes = output.outputs[0].copy_to_host(None).unwrap().r#await().unwrap();
            assert_eq!(values_from_bytes::<i32>(bytes.as_slice()), *expected.get(&device_id).unwrap());
        }

        let gradient_input_types = vec![
            ArrayType::new_static(DataType::F32, [6]),
            ArrayType::new_static(DataType::F32, [8]),
            ArrayType::new_static(DataType::I32, [4]),
            ArrayType::new_static(DataType::I32, [4]),
            ArrayType::new_static(DataType::I32, [4]),
            ArrayType::new_static(DataType::I32, [4]),
        ];
        let gradient: TracedProgram<Vec<ArrayType>, ArrayType> = trace(
            {
                let mesh = device_mesh.logical_mesh().clone();
                let shardings = vec![sharding.clone(); 6];
                let output_sharding = sharding.clone();
                move |inputs: Vec<ArrayTracer>| {
                    shard_map(
                        |inputs: Vec<ArrayTracer>| {
                            let context = inputs[0].domain();
                            Ok(context
                                .differentiate_at(inputs[0].clone())
                                .with_captures((
                                    inputs[1].clone(),
                                    inputs[2].clone(),
                                    inputs[3].clone(),
                                    inputs[4].clone(),
                                    inputs[5].clone(),
                                ))
                                .gradient(
                                    |operand, (output, input_offsets, send_sizes, output_offsets, receive_sizes)| {
                                        operand
                                            .parallel_ragged_all_to_all(
                                                "x",
                                                &output,
                                                &input_offsets,
                                                &send_sizes,
                                                &output_offsets,
                                                &receive_sizes,
                                            )
                                            .map(|result| result.reduce(&[0], ReductionKind::Sum).unwrap())
                                    },
                                )?)
                        },
                        inputs,
                        mesh.clone(),
                        shardings.clone(),
                        output_sharding.clone(),
                        ShardMapOptions::new(),
                    )
                    .unwrap()
                }
            },
            gradient_input_types,
        )
        .unwrap();
        let gradient_program = gradient.to_rendered_mlir("main", &LoweringOptions::new()).unwrap();
        let local_gradient_data =
            [[vec![10.0f32, 11.0, 12.0], vec![20.0f32, 21.0, 22.0]], [vec![0.0f32; 4], vec![0.0f32; 4]]];
        let mut gradient_inputs = local_gradient_data
            .iter()
            .zip([6, 8])
            .map(|(values, global_extent)| {
                let buffers = client_devices
                    .iter()
                    .zip(values)
                    .map(|(device, values)| {
                        client
                            .buffer(
                                values_to_bytes::<f32>(values).as_slice(),
                                BufferType::F32,
                                [values.len() as u64],
                                None,
                                device.clone(),
                                None,
                            )
                            .unwrap()
                    })
                    .collect::<Vec<_>>();
                Array::from_addressable_buffers(
                    &session,
                    static_sharded_array_type(DataType::F32, &[global_extent], sharding.clone()),
                    device_mesh.clone(),
                    None,
                    buffers,
                )
                .unwrap()
            })
            .collect::<Vec<_>>();
        let local_gradient_metadata = [
            [vec![0i32, 0], vec![0i32, 0]],
            [vec![1i32, 1], vec![1i32, 1]],
            [vec![0i32, 0], vec![1i32, 1]],
            [vec![1i32, 1], vec![1i32, 1]],
        ];
        gradient_inputs.extend(local_gradient_metadata.iter().map(|values| {
            let buffers = client_devices
                .iter()
                .zip(values)
                .map(|(device, values)| {
                    client
                        .buffer(
                            values_to_bytes::<i32>(values).as_slice(),
                            BufferType::I32,
                            [values.len() as u64],
                            None,
                            device.clone(),
                            None,
                        )
                        .unwrap()
                })
                .collect::<Vec<_>>();
            Array::from_addressable_buffers(
                &session,
                static_sharded_array_type(DataType::I32, &[4], sharding.clone()),
                device_mesh.clone(),
                None,
                buffers,
            )
            .unwrap()
        }));
        let gradient_executable = client
            .compile(
                &PjrtProgram::Mlir { bytecode: gradient_program.into_bytes() },
                &test_compilation_options(client, Some(2)),
            )
            .unwrap();
        let gradient_device_ids = gradient_executable
            .addressable_devices()
            .unwrap()
            .iter()
            .map(|device| device.id().unwrap())
            .collect::<Vec<_>>();
        let gradient_arguments =
            ExecutionArguments::from_arrays(gradient_inputs, gradient_device_ids.as_slice()).unwrap();
        let gradients = gradient_executable
            .execute(
                gradient_arguments.as_execution_device_inputs(),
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
            .unwrap();
        for gradient in gradients {
            let bytes = gradient.outputs[0].copy_to_host(None).unwrap().r#await().unwrap();
            assert_eq!(values_from_bytes::<f32>(bytes.as_slice()), vec![2.0, 0.0, 0.0]);
        }
    }

    #[test]
    fn test_lower_parallel_ragged_all_to_all() -> Result<(), Error> {
        // A named batch over `y` inside a manual region over `x` adds a batch dimension to the exchange, which the
        // lowering flattens into one native exchange. The offsets of the second batch item are rebased by its three
        // `operand` and four `output` rows, and the metadata are transposed before they are flattened, so that the
        // entries of each receiver stay contiguous.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Manual)?])?;
        let sharding =
            test_sharding(&mesh, vec![ShardingDimension::sharded(["x"]), ShardingDimension::replicated()], vec![]);
        let module = shard_map_module::<_, Vec<ArrayType>, ArrayType>(
            |_, inputs: Vec<ArrayTracer>| {
                Ok(batch(
                    |inputs: Vec<_>| {
                        inputs[0]
                            .parallel_ragged_all_to_all("x", &inputs[1], &inputs[2], &inputs[3], &inputs[4], &inputs[5])
                    },
                    inputs,
                    vec![BatchAxis::new(0); 6],
                    BatchAxis::new(0),
                    BatchAxisSpecification::named("y"),
                )?)
            },
            vec![
                ArrayType::new_static(DataType::F32, [4, 3]),
                ArrayType::new_static(DataType::F32, [4, 4]),
                ArrayType::new_static(DataType::I32, [4, 2]),
                ArrayType::new_static(DataType::I32, [4, 2]),
                ArrayType::new_static(DataType::I32, [4, 2]),
                ArrayType::new_static(DataType::I32, [4, 2]),
            ],
            mesh.clone(),
            vec![sharding.clone(); 6],
            sharding,
            ShardMapOptions::new(),
        )?;
        assert_eq!(
            module,
            indoc! {"
                module {
                  sdy.mesh @mesh = <[\"x\"=2]>
                  func.func @main(%arg0: tensor<4x3xf32> {sdy.sharding = #sdy.sharding<@mesh, [{\"x\"}, {}]>}, \
                  %arg1: tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{\"x\"}, {}]>}, \
                  %arg2: tensor<4x2xi32> {sdy.sharding = #sdy.sharding<@mesh, [{\"x\"}, {}]>}, \
                  %arg3: tensor<4x2xi32> {sdy.sharding = #sdy.sharding<@mesh, [{\"x\"}, {}]>}, \
                  %arg4: tensor<4x2xi32> {sdy.sharding = #sdy.sharding<@mesh, [{\"x\"}, {}]>}, \
                  %arg5: tensor<4x2xi32> {sdy.sharding = #sdy.sharding<@mesh, [{\"x\"}, {}]>}) -> \
                  (tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{\"x\"}, {}]>}) {
                    %0 = sdy.manual_computation(%arg0, %arg1, %arg2, %arg3, %arg4, %arg5) in_shardings=[<@mesh, \
                    [{\"x\"}, {}]>, <@mesh, [{\"x\"}, {}]>, <@mesh, [{\"x\"}, {}]>, <@mesh, [{\"x\"}, {}]>, <@mesh, \
                    [{\"x\"}, {}]>, <@mesh, [{\"x\"}, {}]>] out_shardings=[<@mesh, [{\"x\"}, {}]>] \
                    manual_axes={\"x\"} (%arg6: tensor<2x3xf32>, %arg7: tensor<2x4xf32>, %arg8: tensor<2x2xi32>, \
                    %arg9: tensor<2x2xi32>, %arg10: tensor<2x2xi32>, %arg11: tensor<2x2xi32>) {
                      %1 = stablehlo.reshape %arg6 : (tensor<2x3xf32>) -> tensor<6xf32>
                      %2 = stablehlo.reshape %arg7 : (tensor<2x4xf32>) -> tensor<8xf32>
                      %3 = stablehlo.convert %arg8 : (tensor<2x2xi32>) -> tensor<2x2xui64>
                      %4 = stablehlo.iota dim = 0 : tensor<2x2xui64>
                      %c = stablehlo.constant dense<3> : tensor<ui64>
                      %5 = stablehlo.broadcast_in_dim %c, dims = [] : (tensor<ui64>) -> tensor<2x2xui64>
                      %6 = stablehlo.multiply %4, %5 : tensor<2x2xui64>
                      %7 = stablehlo.add %3, %6 : tensor<2x2xui64>
                      %8 = stablehlo.transpose %7, dims = [1, 0] : (tensor<2x2xui64>) -> tensor<2x2xui64>
                      %9 = stablehlo.reshape %8 : (tensor<2x2xui64>) -> tensor<4xui64>
                      %10 = stablehlo.convert %arg9 : (tensor<2x2xi32>) -> tensor<2x2xui64>
                      %11 = stablehlo.transpose %10, dims = [1, 0] : (tensor<2x2xui64>) -> tensor<2x2xui64>
                      %12 = stablehlo.reshape %11 : (tensor<2x2xui64>) -> tensor<4xui64>
                      %13 = stablehlo.convert %arg10 : (tensor<2x2xi32>) -> tensor<2x2xui64>
                      %14 = stablehlo.iota dim = 0 : tensor<2x2xui64>
                      %c_0 = stablehlo.constant dense<4> : tensor<ui64>
                      %15 = stablehlo.broadcast_in_dim %c_0, dims = [] : (tensor<ui64>) -> tensor<2x2xui64>
                      %16 = stablehlo.multiply %14, %15 : tensor<2x2xui64>
                      %17 = stablehlo.add %13, %16 : tensor<2x2xui64>
                      %18 = stablehlo.transpose %17, dims = [1, 0] : (tensor<2x2xui64>) -> tensor<2x2xui64>
                      %19 = stablehlo.reshape %18 : (tensor<2x2xui64>) -> tensor<4xui64>
                      %20 = stablehlo.convert %arg11 : (tensor<2x2xi32>) -> tensor<2x2xui64>
                      %21 = stablehlo.transpose %20, dims = [1, 0] : (tensor<2x2xui64>) -> tensor<2x2xui64>
                      %22 = stablehlo.reshape %21 : (tensor<2x2xui64>) -> tensor<4xui64>
                      %23 = stablehlo.custom_call @ragged_all_to_all(%1, %2, %9, %12, %19, %22) {api_version = 4 : \
                      i32, backend_config = {channel_id = 1 : i64, replica_groups = dense<[[0, 1]]> : \
                      tensor<1x2xi64>}} : (tensor<6xf32>, tensor<8xf32>, tensor<4xui64>, tensor<4xui64>, \
                      tensor<4xui64>, tensor<4xui64>) -> tensor<8xf32>
                      %24 = stablehlo.reshape %23 : (tensor<8xf32>) -> tensor<2x4xf32>
                      sdy.return %24 : tensor<2x4xf32>
                    } : (tensor<4x3xf32>, tensor<4x4xf32>, tensor<4x2xi32>, tensor<4x2xi32>, tensor<4x2xi32>, \
                    tensor<4x2xi32>) -> tensor<4x4xf32>
                    return %0 : tensor<4x4xf32>
                  }
                }
            "},
        );

        Ok(())
    }

    #[test]
    fn test_lower_parallel_ragged_all_to_all_rejects_batching_internal_physical_representation() -> Result<(), Error> {
        let operation = bind_batched_parallel_ragged_all_to_all("x")?;
        assert!(operation.is_physical());

        let mlir_context = MlirContext::new();
        let location = mlir_context.unknown_location();
        let module = mlir_context.module(location)?;
        let mut block = module.body()?;
        let lowering_context: LoweringContext =
            LoweringContext::new(ProgramLoweringContext::new(), block, location.as_ref());
        assert!(matches!(
            lower_parallel_ragged_all_to_all(
                &operation,
                &lowering_context,
                &[],
                &[],
                &mut block,
                &mlir_context,
                location.as_ref(),
            ),
            Err(Error::Core(core_error)) if matches!(
                core_error.as_ref(),
                CoreError::Program(ProgramError::MalformedProgram(message))
                    if *message
                        == "`parallel_ragged_all_to_all` lowering does not support the batching-internal physical \
                            operand representation",
            ),
        ));
        Ok(())
    }

    #[test]
    fn test_lower_parallel_ragged_all_to_all_rejects_cpu() -> Result<(), Error> {
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Manual)?])?;
        let sharding = test_sharding(&mesh, vec![ShardingDimension::sharded(["x"])], vec![]);
        let input_types = vec![
            ArrayType::new_static(DataType::F32, [6]),
            ArrayType::new_static(DataType::F32, [8]),
            ArrayType::new_static(DataType::I32, [4]),
            ArrayType::new_static(DataType::I32, [4]),
            ArrayType::new_static(DataType::I32, [4]),
            ArrayType::new_static(DataType::I32, [4]),
        ];
        let traced: TracedProgram<Vec<ArrayType>, ArrayType> = trace_with_context(
            |context, inputs: Vec<ArrayTracer>| {
                Ok(context.shard_map(
                    |_, inputs: Vec<ArrayTracer>| {
                        inputs[0]
                            .parallel_ragged_all_to_all("x", &inputs[1], &inputs[2], &inputs[3], &inputs[4], &inputs[5])
                    },
                    inputs,
                    mesh,
                    vec![sharding.clone(); 6],
                    sharding,
                    ShardMapOptions::new(),
                )?)
            },
            input_types,
        )?;

        // The XLA CPU backend has no `ragged-all-to-all` thunk, so the lowering rejects a CPU target before emitting
        // the custom call.
        assert!(matches!(
            traced.to_mlir("main", &LoweringOptions::new().with_target_platform(Some("cpu"))),
            Err(Error::Core(core_error)) if matches!(
                core_error.as_ref(),
                CoreError::Program(ProgramError::UnsupportedOperation { message })
                    if *message == "`parallel_ragged_all_to_all` is not supported by the XLA CPU backend",
            ),
        ));
        Ok(())
    }

    #[test]
    fn test_lower_parallel_ragged_all_to_all_rejects_dynamic_batch_shapes() -> Result<(), Error> {
        // Flattening the batch items of an exchange into one native exchange requires static input shapes.
        let operation = bind_batched_parallel_ragged_all_to_all("y")?;
        assert_eq!(operation.batch_dimension_count(), 1);
        let rows = DimensionVariable::new("rows", DimensionBounds::new(0, Some(4))?);
        let operand_type =
            ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(2), Dimension::Dynamic(rows)]));
        let metadata_type = ArrayType::new_static(DataType::I32, [2, 2]);
        let input_types = [
            operand_type,
            ArrayType::new_static(DataType::F32, [2, 4]),
            metadata_type.clone(),
            metadata_type.clone(),
            metadata_type.clone(),
            metadata_type,
        ];
        let mlir_context = MlirContext::new();
        let location = mlir_context.unknown_location();
        let argument_types = input_types
            .iter()
            .map(|r#type| Ok((r#type.lower(&mlir_context, location)?, location)))
            .collect::<Result<Vec<_>, Error>>()?;
        let block = mlir_context.block(&argument_types);
        let inputs = (0..6).map(|index| Ok(block.argument(index)?.as_ref())).collect::<Result<Vec<_>, Error>>()?;
        let mut block = block.as_ref();
        let lowering_context: LoweringContext =
            LoweringContext::new(ProgramLoweringContext::new(), block, location.as_ref());
        assert!(matches!(
            lower_parallel_ragged_all_to_all(
                &operation,
                &lowering_context,
                &inputs,
                &input_types,
                &mut block,
                &mlir_context,
                location.as_ref(),
            ),
            Err(Error::Core(core_error)) if matches!(
                core_error.as_ref(),
                CoreError::Program(ProgramError::UnsupportedOperation { message })
                    if *message
                        == "`parallel_ragged_all_to_all` lowering of batch dimensions requires static input shapes but \
                            input 0 has type `f32[2, rows]`",
            ),
        ));
        Ok(())
    }

    #[test]
    fn test_lower_unbatched_ragged_all_to_all() -> Result<(), Error> {
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 4, MeshAxisType::Manual)?])?;
        let sharding = test_sharding(&mesh, vec![ShardingDimension::sharded(["x"])], vec![]);
        let module = shard_map_module::<_, Vec<ArrayType>, ArrayType>(
            |_, inputs: Vec<ArrayTracer>| {
                let input_offsets = inputs[2].clone();
                let send_sizes = inputs[3].clone();
                let output_offsets = inputs[4].clone();
                let receive_sizes = inputs[5].clone();
                let (_, gradients) = inputs[0]
                    .domain()
                    .differentiate_at((inputs[0].clone(), inputs[1].clone()))
                    .with_captures((input_offsets, send_sizes, output_offsets, receive_sizes))
                    .value_and_gradient(
                        |(operand, output), (input_offsets, send_sizes, output_offsets, receive_sizes)| {
                            operand
                                .parallel_ragged_all_to_all_with_axis_index_groups(
                                    "x",
                                    &output,
                                    &input_offsets,
                                    &send_sizes,
                                    &output_offsets,
                                    &receive_sizes,
                                    vec![vec![0, 2], vec![3, 1]],
                                )?
                                .reduce(&[0], ReductionKind::Sum)
                        },
                    )?;
                Ok(gradients.0)
            },
            vec![
                ArrayType::new_static(DataType::F32, [12]),
                ArrayType::new_static(DataType::F32, [16]),
                ArrayType::new_static(DataType::I32, [16]),
                ArrayType::new_static(DataType::I32, [16]),
                ArrayType::new_static(DataType::I32, [16]),
                ArrayType::new_static(DataType::I32, [16]),
            ],
            mesh.clone(),
            vec![sharding.clone(); 6],
            sharding,
            ShardMapOptions::new(),
        )?;
        assert_eq!(
            module,
            indoc! {"
                #loc = loc(unknown)
                module {
                  sdy.mesh @mesh = <[\"x\"=4]> loc(#loc)
                  func.func @main(%arg0: tensor<12xf32> \
                  {sdy.sharding = #sdy.sharding<@mesh, [{\"x\"}]>} loc(unknown), %arg1: tensor<16xf32> \
                  {sdy.sharding = #sdy.sharding<@mesh, [{\"x\"}]>} loc(unknown), %arg2: tensor<16xi32> \
                  {sdy.sharding = #sdy.sharding<@mesh, [{\"x\"}]>} loc(unknown), %arg3: tensor<16xi32> \
                  {sdy.sharding = #sdy.sharding<@mesh, [{\"x\"}]>} loc(unknown), %arg4: tensor<16xi32> \
                  {sdy.sharding = #sdy.sharding<@mesh, [{\"x\"}]>} loc(unknown), %arg5: tensor<16xi32> \
                  {sdy.sharding = #sdy.sharding<@mesh, [{\"x\"}]>} loc(unknown)) -> \
                  (tensor<12xf32> {sdy.sharding = #sdy.sharding<@mesh, [{\"x\"}]>}) {
                    %0 = sdy.manual_computation(%arg2, %arg3, %arg4, %arg5) \
                    in_shardings=[<@mesh, [{\"x\"}]>, <@mesh, [{\"x\"}]>, <@mesh, [{\"x\"}]>, <@mesh, [{\"x\"}]>] \
                    out_shardings=[<@mesh, [{\"x\"}]>] manual_axes={\"x\"} \
                    (%arg6: tensor<4xi32> loc(unknown), %arg7: tensor<4xi32> loc(unknown), \
                    %arg8: tensor<4xi32> loc(unknown), %arg9: tensor<4xi32> loc(unknown)) {
                      %cst = stablehlo.constant dense<1.000000e+00> : tensor<f32> loc(#loc)
                      %1 = sdy.sharding_constraint %cst <@mesh, []> : tensor<f32> loc(#loc)
                      %2 = stablehlo.broadcast_in_dim %1, dims = [] : (tensor<f32>) -> tensor<4xf32> loc(#loc)
                      %3 = \"stablehlo.all_to_all\"(%arg8) \
                      <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>, \
                      concat_dimension = 0 : i64, \
                      replica_groups = dense<[[0, 2], [3, 1]]> : tensor<2x2xi64>, split_count = 2 : i64, \
                      split_dimension = 0 : i64}> {use_global_device_ids} : \
                      (tensor<4xi32>) -> tensor<4xi32> loc(#loc3)
                      %4 = \"stablehlo.all_to_all\"(%arg6) \
                      <{channel_handle = #stablehlo.channel_handle<handle = 2, type = 1>, \
                      concat_dimension = 0 : i64, \
                      replica_groups = dense<[[0, 2], [3, 1]]> : tensor<2x2xi64>, split_count = 2 : i64, \
                      split_dimension = 0 : i64}> {use_global_device_ids} : \
                      (tensor<4xi32>) -> tensor<4xi32> loc(#loc3)
                      %cst_0 = stablehlo.constant dense<0.000000e+00> : tensor<f32> loc(#loc3)
                      %5 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<3xf32> loc(#loc3)
                      %6 = sdy.sharding_constraint %5 <@mesh, [{}]> : tensor<3xf32> loc(#loc3)
                      %cst_1 = stablehlo.constant dense<0.000000e+00> : tensor<f32> loc(#loc3)
                      %7 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<12xf32> loc(#loc3)
                      %8 = stablehlo.convert %3 : (tensor<4xi32>) -> tensor<4xui64> loc(#loc3)
                      %9 = stablehlo.convert %arg9 : (tensor<4xi32>) -> tensor<4xui64> loc(#loc3)
                      %10 = stablehlo.convert %4 : (tensor<4xi32>) -> tensor<4xui64> loc(#loc3)
                      %11 = stablehlo.convert %arg7 : (tensor<4xi32>) -> tensor<4xui64> loc(#loc3)
                      %12 = stablehlo.iota dim = 0 : tensor<4xui64> loc(#loc3)
                      %c = stablehlo.constant dense<2> : tensor<ui64> loc(#loc3)
                      %13 = stablehlo.broadcast_in_dim %c, dims = [] : (tensor<ui64>) -> tensor<4xui64> loc(#loc3)
                      %14 = stablehlo.remainder %12, %13 : tensor<4xui64> loc(#loc3)
                      %15 = stablehlo.partition_id : tensor<ui32> loc(#loc3)
                      %16 = stablehlo.convert %15 : (tensor<ui32>) -> tensor<ui64> loc(#loc3)
                      %c_2 = stablehlo.constant dense<[0, 1, 1, 0]> : tensor<4xi64> loc(#loc3)
                      %17 = stablehlo.dynamic_slice %c_2, %16, sizes = [1] : \
                      (tensor<4xi64>, tensor<ui64>) -> tensor<1xi64> loc(#loc3)
                      %18 = stablehlo.convert %17 : (tensor<1xi64>) -> tensor<1xui64> loc(#loc3)
                      %19 = stablehlo.reshape %18 : (tensor<1xui64>) -> tensor<ui64> loc(#loc3)
                      %20 = stablehlo.multiply %19, %c : tensor<ui64> loc(#loc3)
                      %21 = stablehlo.broadcast_in_dim %20, dims = [] : (tensor<ui64>) -> tensor<4xui64> loc(#loc3)
                      %22 = stablehlo.add %21, %14 : tensor<4xui64> loc(#loc3)
                      %c_3 = stablehlo.constant dense<3> : tensor<4xui64> loc(#loc3)
                      %23 = stablehlo.multiply %22, %c_3 : tensor<4xui64> loc(#loc3)
                      %24 = stablehlo.add %10, %23 : tensor<4xui64> loc(#loc3)
                      %25 = stablehlo.custom_call @ragged_all_to_all(%2, %7, %8, %9, %24, %11) \
                      {api_version = 4 : i32, backend_config = {channel_id = 3 : i64, \
                      replica_groups = dense<[[0, 2], [3, 1]]> : tensor<2x2xi64>}} : \
                      (tensor<4xf32>, tensor<12xf32>, tensor<4xui64>, tensor<4xui64>, \
                      tensor<4xui64>, tensor<4xui64>) -> tensor<12xf32> loc(#loc3)
                      %26 = stablehlo.reshape %25 : (tensor<12xf32>) -> tensor<4x3xf32> loc(#loc3)
                      %cst_4 = stablehlo.constant dense<0.000000e+00> : tensor<f32> loc(#loc3)
                      %27 = stablehlo.reduce(%26 init: %cst_4) applies stablehlo.add across dimensions = [0] : \
                      (tensor<4x3xf32>, tensor<f32>) -> tensor<3xf32> loc(#loc3)
                      %28 = stablehlo.add %6, %27 : tensor<3xf32> loc(#loc3)
                      sdy.return %28 : tensor<3xf32> loc(#loc)
                    } : (tensor<16xi32>, tensor<16xi32>, tensor<16xi32>, tensor<16xi32>) -> tensor<12xf32> loc(#loc)
                    return %0 : tensor<12xf32> loc(#loc)
                  } loc(#loc)
                } loc(#loc)
                #loc1 = loc(\"parallel_ragged_all_to_all_transpose\")
                #loc2 = loc(\"differentiation\"(#loc1))
                #loc3 = loc(\"ryft\"(#loc2))
            "},
        );

        Ok(())
    }

    #[test]
    fn test_emit_parallel_ragged_all_to_all_custom_call() -> Result<(), Error> {
        let context = MlirContext::new();
        let location = context.unknown_location();
        let module = context.module(location)?;
        let mut body = module.body()?;
        let inputs = [
            (DataType::F32, 3),
            (DataType::F32, 4),
            (DataType::I64, 2),
            (DataType::I64, 2),
            (DataType::I64, 2),
            (DataType::I64, 2),
        ]
        .into_iter()
        .map(|(data_type, extent)| {
            let r#type = ArrayType::new_static(data_type, [extent]).lower(&context, location)?;
            let iota = body.append_operation(stable_hlo::iota(r#type, 0, location)?)?;
            Ok(iota.result(0)?.as_ref())
        })
        .collect::<Result<Vec<_>, Error>>()?;
        let lowering_context: LoweringContext =
            LoweringContext::new(ProgramLoweringContext::new(), body, location.as_ref());

        // The replica groups and the next channel of the program become the backend configuration of the call.
        emit_parallel_ragged_all_to_all_custom_call(
            &lowering_context,
            &[vec![0, 2], vec![1, 3]],
            &inputs,
            &mut body,
            &context,
            location.as_ref(),
        )?;
        assert_eq!(
            module.to_string(),
            indoc! {r#"
                module {
                  %0 = stablehlo.iota dim = 0 : tensor<3xf32>
                  %1 = stablehlo.iota dim = 0 : tensor<4xf32>
                  %2 = stablehlo.iota dim = 0 : tensor<2xi64>
                  %3 = stablehlo.iota dim = 0 : tensor<2xi64>
                  %4 = stablehlo.iota dim = 0 : tensor<2xi64>
                  %5 = stablehlo.iota dim = 0 : tensor<2xi64>
                  %6 = stablehlo.custom_call @ragged_all_to_all(%0, %1, %2, %3, %4, %5) {api_version = 4 : i32, backend_config = {channel_id = 1 : i64, replica_groups = dense<[[0, 2], [1, 3]]> : tensor<2x2xi64>}} : (tensor<3xf32>, tensor<4xf32>, tensor<2xi64>, tensor<2xi64>, tensor<2xi64>, tensor<2xi64>) -> tensor<4xf32>
                }
            "#},
        );

        // The native call has one participant count, so the groups must have equal sizes.
        assert!(matches!(
            emit_parallel_ragged_all_to_all_custom_call(
                &lowering_context,
                &[vec![0, 1, 2], vec![3]],
                &inputs,
                &mut body,
                &context,
                location.as_ref(),
            ),
            Err(Error::Core(core_error)) if matches!(
                core_error.as_ref(),
                CoreError::Program(ProgramError::MalformedProgram(message))
                    if message == "`parallel_ragged_all_to_all` replica groups must all have the same size",
            ),
        ));
        Ok(())
    }
}
