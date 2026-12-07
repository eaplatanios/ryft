use ryft_core::macros::check_count;
use ryft_core::{
    ArrayType, BroadcastLikeOperation, BroadcastOperation, DataType, Dimension, DynamicBroadcastOperation,
    MeshAxisType, Operation, ProgramError, Sharding, ShardingDimension,
};
use ryft_mlir::dialects::{stable_hlo, tensor};
use ryft_mlir::{
    Block, BlockRef, Context as MlirContext, LocationRef, Operation as MlirOperation, Type as MlirType,
    Value as MlirValue, ValueRef,
};

use crate::lowering::sharding::OpenDimensions;
use crate::operations::constants::{dynamic_constructor_types, refine_dynamic_constructor_result};
use crate::{
    ArrayTypeExtension, ArrayTypeLoweringExtension, Error, LowerableOperation, LoweringContext, LoweringError,
    PhysicalStoragePadding, ProgramLoweringOperation, Type, ValueRefExtension, lower_i64_vector, lower_index_constant,
};

impl LowerableOperation for BroadcastOperation {
    /// Lowers a [`BroadcastOperation`] and explicitly constrains any placement transition over an explicit mesh axis.
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let block = &mut context.block();
        let (mlir_context, location) = (context.mlir_context(), context.location());

        check_count!("input", input_values, 1, ProgramError);
        check_count!("input", input_types, 1, ProgramError);
        check_count!("output", output_types, 1, ProgramError);

        let output_type = &output_types[0];
        let input = input_values[0];

        // A static output can refine exact symbolic input axes. Expose their proved physical sizes so that XLA does not
        // retain a dynamic unit axis that would prevent a subsequent singleton expansion.
        let input = if output_type.static_shape().is_some() {
            input_types[0].lower_physical_storage(input, block, mlir_context, location)?
        } else {
            input
        };

        let result = if output_type.static_shape().is_none() && output_type.physical_bound_type().is_err() {
            if output_type.layout().is_some() {
                return Err(Error::Lowering(LoweringError::UnsupportedOperation {
                    operation: self.name().to_string(),
                    reason: "dynamic broadcast with explicit output layout needs finite allocation bounds".to_owned(),
                }));
            }

            // Every dynamic output axis is a passthrough of a mapped input axis, so obtain its runtime extent there.
            let extents = output_type
                .shape()
                .dimensions()
                .iter()
                .enumerate()
                .map(|(axis, dimension)| {
                    if let Dimension::Static(extent) = dimension {
                        lower_index_constant(*extent, block, location)
                    } else {
                        let Some(input_axis) = self.output_axes().iter().position(|output_axis| *output_axis == axis)
                        else {
                            return Err(Error::Lowering(LoweringError::UnsupportedOperation {
                                operation: self.name().to_string(),
                                reason: format!("dynamic output axis {axis} is not mapped from an input axis"),
                            }));
                        };
                        input.widen_dimension_to_i64(input_axis, block, location)
                    }
                })
                .collect::<Result<Vec<_>, Error>>()?;

            let shape = lower_i64_vector(&extents, block, location)?;
            let broadcast = block.append_operation(stable_hlo::dynamic_broadcast(
                input,
                shape,
                self.output_axes(),
                None,
                None,
                location,
            )?)?;

            let result = broadcast.result(0)?.as_ref();
            let expected_type = output_type.lower(mlir_context, location)?;
            if result.r#type()? == expected_type.as_ref() {
                result
            } else {
                block.append_operation(tensor::cast(result, expected_type, location)?)?.result(0)?.as_ref()
            }
        } else if output_type.static_shape().is_none()
            && (output_type.layout().is_some()
                || output_type
                    .shape()
                    .dimensions()
                    .iter()
                    .filter(|dimension| matches!(dimension, Dimension::Dynamic(_)))
                    .count()
                    > 1)
        {
            // `stablehlo.broadcast_in_dim` results admit at most one bounded dynamic axis. Broadcast the physical
            // allocation for multiple dynamic axes or an explicit layout, then restore every logical size from its
            // mapped input axis.
            let physical_type = output_type.physical_bound_type()?;
            let physical_input = lower_broadcast_storage(&input_types[0], input, block, mlir_context, location)?;
            let broadcast = block.append_operation(stable_hlo::broadcast(
                physical_input,
                physical_type.lower(mlir_context, location)?,
                self.output_axes(),
                location,
            )?)?;
            let result = physical_type.lower_layout_constraint(broadcast.result(0)?.as_ref(), block, location)?;

            let mut sources = vec![(input, 0); output_type.rank()];
            for (input_axis, output_axis) in self.output_axes().iter().enumerate() {
                sources[*output_axis] = (input, input_axis);
            }

            output_type.restore_dynamic_dimensions(result, &sources, block, mlir_context, location)?
        } else {
            let broadcast = block.append_operation(stable_hlo::broadcast(
                input,
                output_type.lower(mlir_context, location)?,
                self.output_axes(),
                location,
            )?)?;

            output_type.lower_layout_constraint(broadcast.result(0)?.as_ref(), block, location)?
        };

        let result = match output_type.sharding() {
            Some(sharding)
                if broadcast_changes_explicit_sharding(&input_types[0], output_type, self.output_axes())? =>
            {
                context.lower_sharding_constraint(sharding, result, OpenDimensions::All, block, location)?
            }
            _ => result,
        };

        Ok(vec![result])
    }
}

impl LowerableOperation for BroadcastLikeOperation {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        check_count!("input", input_values, 2, ProgramError);
        check_count!("input", input_types, 2, ProgramError);
        check_count!("output", output_types, 1, ProgramError);

        let mlir_context = context.mlir_context();
        let location = context.location();
        let block = &mut context.block();
        let output_type = &output_types[0];

        // The exemplar only provides the logical sizes of the dynamic axes. The value is broadcast at the physical
        // allocation, where a stretched unit axis has a static extent even when its output axis is dynamic, and every
        // logical size is then restored from the exemplar.
        let physical_type = output_type.physical_bound_type()?;
        let value = lower_broadcast_storage(&input_types[0], input_values[0], block, mlir_context, location)?;
        let broadcast = block.append_operation(stable_hlo::broadcast(
            value,
            physical_type.lower(mlir_context, location)?,
            self.output_axes(),
            location,
        )?)?;

        let result = broadcast.result(0)?.as_ref();
        let result = physical_type.lower_layout_constraint(result, block, location)?;
        let sources = (0..output_type.rank()).map(|axis| (input_values[1], axis)).collect::<Vec<_>>();
        let result = output_type.restore_dynamic_dimensions(result, &sources, block, mlir_context, location)?;
        let result = match output_type.sharding() {
            Some(sharding)
                if broadcast_changes_explicit_sharding(&input_types[0], output_type, self.output_axes())? =>
            {
                context.lower_sharding_constraint(sharding, result, OpenDimensions::All, block, location)?
            }
            _ => result,
        };

        Ok(vec![result])
    }
}

impl LowerableOperation for DynamicBroadcastOperation {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[Type],
        output_types: &[Type],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let mlir_context = context.mlir_context();
        let location = context.location();
        let block = &mut context.block();

        let Some((input, output_extents)) = input_values.split_first() else {
            return Err(ProgramError::InvalidInputCount { expected: 1, actual: 0 }.into());
        };

        let Some(input_type) = input_types.first() else {
            return Err(ProgramError::InvalidInputCount { expected: 1, actual: 0 }.into());
        };

        let input_type = <&ArrayType>::try_from(input_type)?;
        let [output_type] = output_types else {
            return Err(ProgramError::InvalidOutputCount { expected: 1, actual: output_types.len() }.into());
        };

        let output_type = <&ArrayType>::try_from(output_type)?;
        let result = if output_type.static_shape().is_some() {
            // Exact symbolic axes have no inactive storage, and must lose their dynamic bit before a static output
            // is consumed as singleton broadcast storage by a later operation.
            let input = input_type.lower_physical_storage(*input, block, mlir_context, location)?;
            let output_tensor_type = output_type.lower(mlir_context, location)?;
            let broadcast = block.append_operation(stable_hlo::broadcast(
                input,
                output_tensor_type,
                self.output_axes(),
                location,
            )?)?;
            let result = broadcast.result(0)?.as_ref();
            output_type.lower_layout_constraint(result, block, location)?
        } else if input_type.physical_bound_type().is_ok() && output_type.physical_bound_type().is_ok() {
            // Finite bounded inputs can be materialized at their physical shape, broadcast statically, and then refined
            // from the explicit output extents. This avoids `dynamic_broadcast_in_dim`, which the XLA importer cannot
            // legalize when an intermediate shape includes a computed dynamic ratio.
            let dynamic_extents = output_type
                .shape()
                .dimensions()
                .iter()
                .zip(output_extents)
                .filter_map(|(dimension, extent)| matches!(dimension, Dimension::Dynamic(_)).then_some(*extent))
                .collect::<Vec<_>>();
            let (declared_type, physical_type) =
                dynamic_constructor_types(self.name(), dynamic_extents.len(), output_types)?;
            let input = lower_broadcast_storage(input_type, *input, block, mlir_context, location)?;
            let output_tensor_type = physical_type.lower(mlir_context, location)?;
            let broadcast = block.append_operation(stable_hlo::broadcast(
                input,
                output_tensor_type,
                self.output_axes(),
                location,
            )?)?;
            let result = broadcast.result(0)?.as_ref();
            refine_dynamic_constructor_result(
                result,
                dynamic_extents.as_slice(),
                &declared_type,
                physical_type,
                block,
                mlir_context,
                location,
            )?
            .remove(0)
        } else {
            if output_type.layout().is_some() {
                return Err(Error::Lowering(LoweringError::UnsupportedOperation {
                    operation: self.name().to_string(),
                    reason: "dynamic broadcast with explicit output layout needs finite allocation bounds".to_owned(),
                }));
            }

            let shape = lower_i64_vector(output_extents, block, location)?;
            let broadcast = block.append_operation(stable_hlo::dynamic_broadcast(
                *input,
                shape,
                self.output_axes(),
                None,
                None,
                location,
            )?)?;

            let result = broadcast.result(0)?.as_ref();
            let expected_type = output_type.lower(mlir_context, location)?;
            if result.r#type()? == expected_type.as_ref() {
                result
            } else {
                let cast = block.append_operation(tensor::cast(result, expected_type, location)?)?;
                cast.result(0)?.as_ref()
            }
        };

        let result = match output_type.sharding() {
            Some(sharding) if broadcast_changes_explicit_sharding(input_type, output_type, self.output_axes())? => {
                context.lower_sharding_constraint(sharding, result, OpenDimensions::All, block, location)?
            }
            _ => result,
        };

        Ok(vec![result])
    }
}

/// Exposes the physical allocation of a bounded dynamic broadcast input, filling the positions outside its runtime
/// shape with zeros. Every dynamic input axis maps to an output axis of the same runtime extent, so those positions
/// only ever reach the padding of the output and their values are never observable. `FP6` storage is exposed without
/// the fill because XLA aborts the process on any `FP6` constant.
fn lower_broadcast_storage<'b, 'c: 'b, 't: 'c>(
    input_type: &ArrayType,
    input: ValueRef<'b, 'c, 't>,
    block: &mut BlockRef<'b, 'c, 't>,
    mlir_context: &'c MlirContext<'t>,
    location: LocationRef<'c, 't>,
) -> Result<ValueRef<'b, 'c, 't>, Error> {
    if matches!(input_type.data_type(), DataType::F6E2M3FN | DataType::F6E3M2FN) {
        input_type.lower_physical_storage(input, block, mlir_context, location)
    } else {
        input_type.lower_padded_physical_storage(
            input,
            PhysicalStoragePadding::Constant(0.0),
            block,
            mlir_context,
            location,
        )
    }
}

/// Returns whether a broadcast from `input_type` to `output_type`, which maps each input axis to the corresponding
/// entry of `output_axes`, changes the placement over explicit mesh axes and therefore requires an explicit output
/// placement constraint.
fn broadcast_changes_explicit_sharding(
    input_type: &ArrayType,
    output_type: &ArrayType,
    output_axes: &[usize],
) -> Result<bool, Error> {
    let Some(output_sharding) = output_type.sharding() else {
        return Ok(false);
    };

    let input_sharding = input_type.sharding();

    let uses_explicit_axis = |dimension: &ShardingDimension, sharding: &Sharding| match dimension {
        ShardingDimension::Sharded(axis_names) => {
            axis_names.iter().any(|name| sharding.mesh().axis_type(name) == Some(MeshAxisType::Explicit))
        }
        ShardingDimension::Replicated | ShardingDimension::Unconstrained => false,
    };

    let Some(input_sharding) = input_sharding else {
        return Ok(output_sharding.mesh().axes().iter().any(|axis| axis.r#type() == MeshAxisType::Explicit));
    };

    if input_sharding.mesh() != output_sharding.mesh() {
        return Ok(input_sharding
            .mesh()
            .axes()
            .iter()
            .chain(output_sharding.mesh().axes())
            .any(|axis| axis.r#type() == MeshAxisType::Explicit));
    }

    let projected_input_sharding = input_sharding.with_broadcasted_dimensions(output_type.rank(), output_axes)?;

    // Even when the ranked placement labels are unchanged, expanding a unit dimension that is partitioned over an
    // explicit mesh axis changes which partitions own the replicated values and must remain visible to Shardy.
    let expands_explicit_dimension = output_axes.iter().copied().enumerate().any(|(input_axis, output_axis)| {
        input_type.dimension(input_axis as isize) == Dimension::Static(1)
            && output_type.dimension(output_axis as isize) != Dimension::Static(1)
            && (uses_explicit_axis(&projected_input_sharding.dimensions()[output_axis], &projected_input_sharding)
                || uses_explicit_axis(&output_sharding.dimensions()[output_axis], output_sharding))
    });

    Ok(expands_explicit_dimension || projected_input_sharding.conflicts_on_explicit_axes_with(output_sharding))
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::fmt::Display;
    use std::ops::Range;
    use std::sync::Arc;

    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use ryft_core::{
        ADD_OPERATION_NAME, Add, Array as CoreArray, AtomId, BatchAxis, Broadcast, ConvertElementType,
        ConvertElementTypeOperation, Device, DeviceMesh, DifferentiableType, DimensionBounds, DimensionSizeOperation,
        DimensionType, DimensionValue, DimensionVariable, Error as CoreError, Layout, LogicalMesh, Max, MeshAxis, Min,
        Placeholder, ProgramBuilder as CoreProgramBuilder, Shape, ShardMapOptions, ShardingError, StridedLayout, Tile,
        TileDimension, TiledLayout, Typed, TypedProgram, UnreducedKind, ValueProjection, batch, differentiate_at,
    };
    use ryft_pjrt::{BufferType, ExecutionDeviceInputs, ExecutionInput, Program as PjrtProgram};

    use crate::lowering::tests::{
        MixedValue, ProgramBuilder, dynamic_dimension, execute_mixed_program, shard_map_module, test_manual_mesh,
        test_vector_type, unproject_plain_program,
    };
    use crate::operations::Operation;
    use crate::sessions::tests::{domain_mesh, read_first_shard, replicated_vector_type};
    use crate::tests::{cpu_client, execution_client, test_compilation_options, values_from_bytes, values_to_bytes};
    use crate::{
        Array, ArrayCompilationTracer, ArrayConstant, ArrayTracer, CompilationOptions, CompiledFunction, Constant,
        ExecutionArguments, FromPjrt, ProgramLoweringExtension, ProgramLoweringOptions, Session, TracedProgram, Value,
        compile, trace_with_context,
    };

    use super::*;

    #[test]
    fn test_broadcast_operation_lower() -> Result<(), Error> {
        // Input axes may map to output axes in any order (unlike in `jax.lax.broadcast_in_dim`), and a unit axis may
        // expand to an empty axis. The elements agree with the reference backend in every case.
        let client = execution_client();
        for (input_dimensions, output_dimensions, output_axes, expected_module) in [
            (
                vec![2, 3],
                vec![3, 4, 2],
                vec![2, 0],
                Some(indoc! {r#"
                    module {
                      func.func @main(%arg0: tensor<2x3xf64>) -> tensor<3x4x2xf64> {
                        %0 = stablehlo.broadcast_in_dim %arg0, dims = [2, 0] : (tensor<2x3xf64>) -> tensor<3x4x2xf64>
                        return %0 : tensor<3x4x2xf64>
                      }
                    }
                "#}),
            ),
            (vec![1, 3], vec![0, 3], vec![0, 1], None),
            (vec![0], vec![2, 0], vec![1], None),
        ] {
            let output_type = ArrayType::new_static(DataType::F64, output_dimensions.clone());
            let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
            let input = builder.add_input(ArrayType::new_static(DataType::F64, input_dimensions.clone()).into());
            let output = builder.add_instruction(
                BroadcastOperation::new(output_type.clone(), output_axes.clone()),
                Vec::new(),
                vec![input],
                None,
            )?[0];
            let program =
                builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])?;
            if let Some(expected_module) = expected_module {
                assert_eq!(program.to_rendered_mlir("main", &ProgramLoweringOptions::new())?, expected_module);
            }
            let values = (1..=input_dimensions.iter().product::<usize>()).map(|value| value as f64).collect::<Vec<_>>();
            let expected =
                CoreArray::from_elements(ArrayType::new_static(DataType::F64, input_dimensions.clone()), &values)?
                    .broadcast(output_type, &output_axes)?;
            assert_eq!(
                execute_mixed_program(
                    client,
                    &program,
                    &[MixedValue::Array(values, input_dimensions.iter().map(|dimension| *dimension as u64).collect())],
                    &[],
                    None,
                )?,
                vec![MixedValue::Array(
                    expected.to_f64s(),
                    output_dimensions.iter().map(|dimension| *dimension as u64).collect(),
                )],
            );
        }
        Ok(())
    }

    #[test]
    fn test_broadcast_operation_lower_explicit_singleton_expansion() -> Result<(), Error> {
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit)?])?;
        let input_type =
            test_vector_type(1).with_sharding(Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x"])])?)?;
        let output_type =
            test_vector_type(4).with_sharding(Sharding::new(mesh, vec![ShardingDimension::sharded(["x"])])?)?;
        let mut builder = ProgramBuilder::new();
        let input = builder.add_input(input_type);
        let output =
            builder.add_instruction(BroadcastOperation::new(output_type, vec![0]), Vec::new(), vec![input], None)?[0];
        let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            vec![output],
            vec![Placeholder],
            vec![Placeholder],
        )?;

        let program = unproject_plain_program(program);
        let stablehlo = program
            .to_rendered_mlir("main", &ProgramLoweringOptions::new().without_pruning().without_boundary_shardings())?;

        assert_eq!(
            stablehlo,
            indoc! {r#"
                module {
                  sdy.mesh @mesh = <["x"=2]>
                  func.func @main(%arg0: tensor<1xf32>) -> tensor<4xf32> {
                    %0 = stablehlo.broadcast_in_dim %arg0, dims = [0] : (tensor<1xf32>) -> tensor<4xf32>
                    %1 = sdy.sharding_constraint %0 <@mesh, [{"x"}]> : tensor<4xf32>
                    return %1 : tensor<4xf32>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_broadcast_operation_lower_dynamic_output_type() -> Result<(), Error> {
        // Homogeneous broadcast admits a dynamic output extent that is identity-equal to the mapped input extent,
        // which is exactly the payload that program batching stages for a dynamic per-item dimension. Lowering keeps
        // that extent dynamic in the result tensor type and supplies no extent operand, so `stablehlo.broadcast_in_dim`
        // verifies only when the dynamic axis carries an upper bound that lowers to a `#stablehlo.bounds` encoding.
        let bounded = dynamic_dimension("n", Some(5));
        let input_type = ArrayType::new(DataType::F32, Shape::new(vec![bounded.clone()]));
        let output_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(2), bounded]));
        let mut builder = ProgramBuilder::new();
        let input = builder.add_input(input_type);
        let output =
            builder.add_instruction(BroadcastOperation::new(output_type, vec![1]), Vec::new(), vec![input], None)?[0];
        let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            vec![output],
            vec![Placeholder],
            vec![Placeholder],
        )?;

        let program = unproject_plain_program(program);
        let stablehlo = program.to_rendered_mlir("main", &ProgramLoweringOptions::new().without_pruning())?;

        assert_eq!(
            stablehlo,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<4xf32>, %arg1: tensor<i32>) -> (tensor<2x?xf32, #stablehlo.bounds<?, 4>>, tensor<i64>) {
                    %0 = stablehlo.set_dimension_size %arg0, %arg1, dim = 0 : (tensor<4xf32>, tensor<i32>) -> tensor<?xf32, #stablehlo.bounds<4>>
                    %1 = stablehlo.broadcast_in_dim %0, dims = [1] : (tensor<?xf32, #stablehlo.bounds<4>>) -> tensor<2x?xf32, #stablehlo.bounds<?, 4>>
                    %2 = stablehlo.get_dimension_size %1, dim = 1 : (tensor<2x?xf32, #stablehlo.bounds<?, 4>>) -> tensor<i32>
                    %3 = stablehlo.convert %2 : (tensor<i32>) -> tensor<i64>
                    return %1, %3 : tensor<2x?xf32, #stablehlo.bounds<?, 4>>, tensor<i64>
                  }
                }
            "#},
        );

        // Unbounded passthrough dimensions are supplied at runtime to the dynamic StableHLO operation.
        let unbounded = dynamic_dimension("n", None);
        let input_type = ArrayType::new(DataType::F32, Shape::new(vec![unbounded.clone()]));
        let output_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(2), unbounded]));
        let mut builder = ProgramBuilder::new();
        let input = builder.add_input(input_type);
        let output =
            builder.add_instruction(BroadcastOperation::new(output_type, vec![1]), Vec::new(), vec![input], None)?[0];
        let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            vec![output],
            vec![Placeholder],
            vec![Placeholder],
        )?;
        let program = unproject_plain_program(program);
        assert_eq!(
            program.to_rendered_mlir("main", &ProgramLoweringOptions::new().without_pruning())?,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<?xf32>) -> tensor<2x?xf32> {
                    %c = stablehlo.constant dense<2> : tensor<i64>
                    %0 = stablehlo.get_dimension_size %arg0, dim = 0 : (tensor<?xf32>) -> tensor<i32>
                    %1 = stablehlo.convert %0 : (tensor<i32>) -> tensor<i64>
                    %2 = stablehlo.reshape %c : (tensor<i64>) -> tensor<1xi64>
                    %3 = stablehlo.reshape %1 : (tensor<i64>) -> tensor<1xi64>
                    %4 = stablehlo.concatenate %2, %3, dim = 0 : (tensor<1xi64>, tensor<1xi64>) -> tensor<2xi64>
                    %5 = stablehlo.dynamic_broadcast_in_dim %arg0, %4, dims = [1] : (tensor<?xf32>, tensor<2xi64>) -> tensor<?x?xf32>
                    %cast = tensor.cast %5 : tensor<?x?xf32> to tensor<2x?xf32>
                    return %cast : tensor<2x?xf32>
                  }
                }
            "#}
        );
        Ok(())
    }

    #[test]
    fn test_broadcast_operation_lower_reordered_dynamic_axes() -> Result<(), Error> {
        // Dynamic axes keep their runtime extents and their padding when the axis mapping reorders them, both for one
        // dynamic axis, which `stablehlo.broadcast_in_dim` supports directly, and for two, which go through the
        // physical allocation.
        let client = execution_client();
        let rows = dynamic_dimension("rows", Some(5));
        let columns = dynamic_dimension("columns", Some(4));
        let storage = (1..=12).map(f64::from).collect::<Vec<_>>();
        for (input_shape, output_shape, output_axes, extents, expected) in [
            (
                Shape::new(vec![rows.clone(), 3.into()]),
                Shape::new(vec![3.into(), rows.clone()]),
                vec![1, 0],
                vec![2],
                vec![MixedValue::Array(vec![1., 4., 2., 5., 3., 6.], vec![3, 2]), MixedValue::Dimension(2)],
            ),
            (
                Shape::new(vec![rows.clone(), columns.clone()]),
                Shape::new(vec![columns.clone(), 2.into(), rows.clone()]),
                vec![2, 0],
                vec![2, 2],
                vec![
                    MixedValue::Array(vec![1., 4., 1., 4., 2., 5., 2., 5.], vec![2, 2, 2]),
                    MixedValue::Dimension(2),
                    MixedValue::Dimension(2),
                ],
            ),
        ] {
            let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
            let input = builder.add_input(ArrayType::new(DataType::F64, input_shape).into());
            let output = builder.add_instruction(
                BroadcastOperation::new(ArrayType::new(DataType::F64, output_shape), output_axes),
                Vec::new(),
                vec![input],
                None,
            )?[0];
            let program =
                builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])?;
            assert_eq!(
                execute_mixed_program(
                    client,
                    &program,
                    &[MixedValue::Array(storage.clone(), vec![4, 3])],
                    &extents,
                    None,
                )?,
                expected,
            );
        }
        Ok(())
    }

    #[test]
    fn test_broadcast_operation_lower_dynamic_pullbacks() -> Result<(), Error> {
        let client = execution_client();

        // The first axis keeps the identity in scope while the second changes between its exact dynamic and static
        // representations. The pullback must preserve both the values and the statically refined second axis.
        let size = DimensionVariable::new("size", DimensionBounds::new(2, Some(3))?);
        let input_type = ArrayType::new(DataType::F64, Shape::new(vec![size.clone().into(), 2.into()]));
        let output_type = ArrayType::new(DataType::F64, Shape::new(vec![size.clone().into(), size.into()]));
        let mut builder = ProgramBuilder::new();
        let input = builder.add_input(input_type);
        let output =
            builder.add_instruction(BroadcastOperation::new(output_type, vec![0, 1]), Vec::new(), vec![input], None)?
                [0];
        let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            vec![output],
            vec![Placeholder],
            vec![Placeholder],
        )?;
        let pullback = unproject_plain_program(program.transpose_with_respect_to(&[0], &[])?);
        let program = unproject_plain_program(program);
        assert_eq!(
            execute_mixed_program(
                client,
                &program,
                &[MixedValue::Array(vec![2., 5., 7., 9.], vec![2, 2])],
                &[2],
                None,
            )?,
            vec![
                MixedValue::Array(vec![2., 5., 7., 9.], vec![2, 2]),
                MixedValue::Dimension(2),
                MixedValue::Dimension(2),
            ],
        );
        assert_eq!(
            execute_mixed_program(
                client,
                &pullback,
                &[MixedValue::Array(vec![1., 2., 3., 4.], vec![2, 2])],
                &[2, 2],
                None,
            )?,
            vec![MixedValue::Array(vec![1., 2., 3., 4.], vec![2, 2]), MixedValue::Dimension(2)],
        );

        // Reduction removes the stretched singleton, and the pullback reinserts it beside a genuinely dynamic axis.
        // Execute below the allocation bound to ensure the restored axis does not specialize the runtime extent.
        let size = dynamic_dimension("size", Some(5));
        let input_type = ArrayType::new(DataType::F64, Shape::new(vec![size.clone(), 1.into()]));
        let output_type = ArrayType::new(DataType::F64, Shape::new(vec![size, 3.into()]));
        let mut builder = ProgramBuilder::new();
        let input = builder.add_input(input_type);
        let output =
            builder.add_instruction(BroadcastOperation::new(output_type, vec![0, 1]), Vec::new(), vec![input], None)?
                [0];
        let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            vec![output],
            vec![Placeholder],
            vec![Placeholder],
        )?;
        let pullback = unproject_plain_program(program.transpose_with_respect_to(&[0], &[])?);
        let program = unproject_plain_program(program);
        assert_eq!(
            execute_mixed_program(
                client,
                &program,
                &[MixedValue::Array(vec![2., 5., 0., 0.], vec![4, 1])],
                &[2],
                None,
            )?,
            vec![MixedValue::Array(vec![2., 2., 2., 5., 5., 5.], vec![2, 3]), MixedValue::Dimension(2)],
        );
        assert_eq!(
            execute_mixed_program(
                client,
                &pullback,
                &[MixedValue::Array(vec![1., 2., 3., 4., 5., 6., 0., 0., 0., 0., 0., 0.], vec![4, 3])],
                &[2],
                None,
            )?,
            vec![MixedValue::Array(vec![6., 15.], vec![2, 1]), MixedValue::Dimension(2)],
        );
        Ok(())
    }

    #[test]
    fn test_broadcast_operation_lower_exact_symbolic_extent_refinement() -> Result<(), Error> {
        // Both broadcast forms can normalize proved symbolic extents to static storage. The unit axis must then
        // expand as a static singleton, while the exact nonunit axis preserves its distinct element values.
        let client = execution_client();
        for explicit_extents in [false, true] {
            let unit = DimensionVariable::new("unit", DimensionBounds::new(1, Some(2))?);
            let fixed = DimensionVariable::new("fixed", DimensionBounds::new(2, Some(3))?);
            let input_type = ArrayType::new(DataType::F64, Shape::new(vec![unit.into(), fixed.into()]));
            let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
            let input = builder.add_input(input_type.into());
            let normalized = if explicit_extents {
                let one = builder.add_constant(Constant::Dimension(DimensionValue::constant(1)?));
                let two = builder.add_constant(Constant::Dimension(DimensionValue::constant(2)?));
                builder.add_instruction(
                    DynamicBroadcastOperation::new(vec![0, 1]),
                    Vec::new(),
                    vec![input, one, two],
                    None,
                )?[0]
            } else {
                builder.add_instruction(
                    BroadcastOperation::new(ArrayType::new_static(DataType::F64, [1, 2]), vec![0, 1]),
                    Vec::new(),
                    vec![input],
                    None,
                )?[0]
            };
            let expanded = builder.add_instruction(
                BroadcastOperation::new(ArrayType::new_static(DataType::F64, [3, 2]), vec![0, 1]),
                Vec::new(),
                vec![normalized],
                None,
            )?[0];
            let program =
                builder.build::<Vec<Constant>, Vec<Constant>>(vec![expanded], vec![Placeholder], vec![Placeholder])?;
            assert_eq!(
                program.to_string(),
                if explicit_extents {
                    indoc! {"
                        lambda %0:f64[unit, fixed] .
                        let %1:dimension<1> = const 1
                            %2:dimension<2> = const 2
                            %3:f64[1, 2] = broadcast [output_axes=[0, 1]] %0 %1 %2
                            %4:f64[3, 2] = broadcast [output_type=f64[3, 2], output_axes=[0, 1]] %3
                        in (%4)"
                    }
                } else {
                    indoc! {"
                        lambda %0:f64[unit, fixed] .
                        let %1:f64[1, 2] = broadcast [output_type=f64[1, 2], output_axes=[0, 1]] %0
                            %2:f64[3, 2] = broadcast [output_type=f64[3, 2], output_axes=[0, 1]] %1
                        in (%2)"
                    }
                },
            );
            assert_eq!(
                execute_mixed_program(client, &program, &[MixedValue::Array(vec![2., 3.], vec![1, 2])], &[1, 2], None)?,
                vec![MixedValue::Array(vec![2., 3., 2., 3., 2., 3.], vec![3, 2])],
            );
        }
        Ok(())
    }

    #[test]
    fn test_broadcast_operation_lower_output_layout() -> Result<(), Error> {
        // Both static and bounded dynamic outputs constrain the physical output allocation.
        for (dimension, expected) in [
            (
                Dimension::Static(4),
                indoc! {r#"
                    module {
                      func.func @main(%arg0: tensor<4xcomplex<f64>>) -> tensor<2x4xcomplex<f64>> {
                        %0 = stablehlo.broadcast_in_dim %arg0, dims = [1] : (tensor<4xcomplex<f64>>) -> tensor<2x4xcomplex<f64>>
                        %1 = stablehlo.custom_call @LayoutConstraint(%0) {operand_layouts = [dense<[0, 1]> : tensor<2xindex>], result_layouts = [dense<[0, 1]> : tensor<2xindex>]} : (tensor<2x4xcomplex<f64>>) -> tensor<2x4xcomplex<f64>>
                        return %1 : tensor<2x4xcomplex<f64>>
                      }
                    }
                "#},
            ),
            (
                dynamic_dimension("size", Some(5)),
                indoc! {r#"
                    module {
                      func.func @main(%arg0: tensor<4xcomplex<f64>>, %arg1: tensor<i32>) -> (tensor<2x?xcomplex<f64>, #stablehlo.bounds<?, 4>>, tensor<i64>) {
                        %0 = stablehlo.set_dimension_size %arg0, %arg1, dim = 0 : (tensor<4xcomplex<f64>>, tensor<i32>) -> tensor<?xcomplex<f64>, #stablehlo.bounds<4>>
                        %1 = stablehlo.get_dimension_size %0, dim = 0 : (tensor<?xcomplex<f64>, #stablehlo.bounds<4>>) -> tensor<i32>
                        %c = stablehlo.constant dense<4> : tensor<i32>
                        %2 = stablehlo.set_dimension_size %0, %c, dim = 0 : (tensor<?xcomplex<f64>, #stablehlo.bounds<4>>, tensor<i32>) -> tensor<4xcomplex<f64>>
                        %3 = stablehlo.iota dim = 0 : tensor<4xi32>
                        %4 = stablehlo.broadcast_in_dim %1, dims = [] : (tensor<i32>) -> tensor<4xi32>
                        %5 = stablehlo.compare LT, %3, %4, SIGNED : (tensor<4xi32>, tensor<4xi32>) -> tensor<4xi1>
                        %cst = stablehlo.constant dense<0.000000e+00> : tensor<f64>
                        %cst_0 = stablehlo.constant dense<0.000000e+00> : tensor<f64>
                        %6 = stablehlo.complex %cst, %cst_0 : tensor<complex<f64>>
                        %7 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<complex<f64>>) -> tensor<4xcomplex<f64>>
                        %8 = stablehlo.select %5, %2, %7 : tensor<4xi1>, tensor<4xcomplex<f64>>
                        %9 = stablehlo.broadcast_in_dim %8, dims = [1] : (tensor<4xcomplex<f64>>) -> tensor<2x4xcomplex<f64>>
                        %10 = stablehlo.custom_call @LayoutConstraint(%9) {operand_layouts = [dense<[0, 1]> : tensor<2xindex>], result_layouts = [dense<[0, 1]> : tensor<2xindex>]} : (tensor<2x4xcomplex<f64>>) -> tensor<2x4xcomplex<f64>>
                        %11 = stablehlo.get_dimension_size %0, dim = 0 : (tensor<?xcomplex<f64>, #stablehlo.bounds<4>>) -> tensor<i32>
                        %12 = stablehlo.set_dimension_size %10, %11, dim = 1 : (tensor<2x4xcomplex<f64>>, tensor<i32>) -> tensor<2x?xcomplex<f64>, #stablehlo.bounds<?, 4>>
                        %13 = stablehlo.get_dimension_size %12, dim = 1 : (tensor<2x?xcomplex<f64>, #stablehlo.bounds<?, 4>>) -> tensor<i32>
                        %14 = stablehlo.convert %13 : (tensor<i32>) -> tensor<i64>
                        return %12, %14 : tensor<2x?xcomplex<f64>, #stablehlo.bounds<?, 4>>, tensor<i64>
                      }
                    }
                "#},
            ),
        ] {
            let input_type = ArrayType::new(DataType::C128, Shape::new(vec![dimension.clone()]));
            let output_type = ArrayType::new(DataType::C128, Shape::new(vec![Dimension::Static(2), dimension]))
                .with_layout(Layout::Tiled(TiledLayout::new(vec![0, 1], Vec::new())));
            let mut builder = ProgramBuilder::new();
            let input = builder.add_input(input_type);
            let output = builder.add_instruction(
                BroadcastOperation::new(output_type.clone(), vec![1]),
                Vec::new(),
                vec![input],
                None,
            )?[0];
            let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
                vec![output],
                vec![Placeholder],
                vec![Placeholder],
            )?;
            let program = unproject_plain_program(program);
            assert_eq!(
                program.to_rendered_mlir(
                    "main",
                    &ProgramLoweringOptions::new().without_pruning().with_output_types(&output_type.with_layout(None))
                )?,
                expected
            );
        }
        Ok(())
    }

    #[test]
    fn test_broadcast_operation_lower_output_layout_unsupported() -> Result<(), Error> {
        for (layout, kind) in [
            (Layout::Strided(StridedLayout::new(vec![4])), "strided"),
            (Layout::Tiled(TiledLayout::new(vec![0], vec![Tile::new(vec![TileDimension::Sized(2)])])), "tiled"),
        ] {
            let output_type = ArrayType::new_static(DataType::F32, [4]).with_layout(layout.clone());
            let mut builder = ProgramBuilder::new();
            let input = builder.add_input(ArrayType::scalar(DataType::F32));
            let output = builder.add_instruction(
                BroadcastOperation::new(output_type.clone(), Vec::new()),
                Vec::new(),
                vec![input],
                None,
            )?[0];
            let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
                vec![output],
                vec![Placeholder],
                vec![Placeholder],
            )?;
            let program = unproject_plain_program(program);
            let options =
                ProgramLoweringOptions::new().without_pruning().with_output_types(&output_type.with_layout(None));
            assert!(matches!(
                program.to_rendered_mlir("main", &options),
                Err(Error::Lowering(LoweringError::UnsupportedOperation { reason, .. }))
                    if reason == format!("{kind} output layout `{layout}`"),
            ));
        }
        Ok(())
    }

    #[test]
    fn test_broadcast_operation_lower_dynamic_output_layout_requires_finite_bounds() -> Result<(), Error> {
        let size = dynamic_dimension("size", None);
        let input_type = ArrayType::new(DataType::F32, Shape::new(vec![size.clone()]));
        let output_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(2), size]))
            .with_layout(Layout::Tiled(TiledLayout::new(vec![0, 1], Vec::new())));
        let mut builder = ProgramBuilder::new();
        let input = builder.add_input(input_type);
        let output = builder.add_instruction(
            BroadcastOperation::new(output_type.clone(), vec![1]),
            Vec::new(),
            vec![input],
            None,
        )?[0];
        let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            vec![output],
            vec![Placeholder],
            vec![Placeholder],
        )?;
        let program = unproject_plain_program(program);
        let options = ProgramLoweringOptions::new().without_pruning().with_output_types(&output_type.with_layout(None));
        assert!(matches!(
            program.to_rendered_mlir("main", &options),
            Err(Error::Lowering(LoweringError::UnsupportedOperation { reason, .. }))
                if reason == "dynamic broadcast with explicit output layout needs finite allocation bounds",
        ));
        Ok(())
    }

    #[test]
    fn test_broadcast_operation_lower_explicit_sharding_transition() -> Result<(), Error> {
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit)?])?;
        let input_type = test_vector_type(4).with_sharding(Sharding::replicated(mesh.clone(), 1))?;
        let output_type =
            test_vector_type(4).with_sharding(Sharding::new(mesh, vec![ShardingDimension::sharded(["x"])])?)?;
        let mut builder = ProgramBuilder::new();
        let input = builder.add_input(input_type);
        let output =
            builder.add_instruction(BroadcastOperation::new(output_type, vec![0]), Vec::new(), vec![input], None)?[0];
        let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            vec![output],
            vec![Placeholder],
            vec![Placeholder],
        )?;

        let program = unproject_plain_program(program);
        let stablehlo = program
            .to_rendered_mlir("main", &ProgramLoweringOptions::new().without_pruning().without_boundary_shardings())?;

        assert_eq!(
            stablehlo,
            indoc! {r#"
                module {
                  sdy.mesh @mesh = <["x"=2]>
                  func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
                    %0 = stablehlo.broadcast_in_dim %arg0, dims = [0] : (tensor<4xf32>) -> tensor<4xf32>
                    %1 = sdy.sharding_constraint %0 <@mesh, [{"x"}]> : tensor<4xf32>
                    return %1 : tensor<4xf32>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_broadcast_operation_lower_explicit_sharding_transition_with_boundary_shardings() -> Result<(), Error> {
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit)?])?;
        let input_sharding = Sharding::replicated(mesh.clone(), 1);
        let output_sharding = Sharding::new(mesh, vec![ShardingDimension::sharded(["x"])])?;
        let input_type = test_vector_type(4).with_sharding(input_sharding.clone())?;
        let output_type = test_vector_type(4).with_sharding(output_sharding.clone())?;
        let mut builder = ProgramBuilder::new();
        let input = builder.add_input(input_type.clone());
        let output = builder.add_instruction(
            BroadcastOperation::new(output_type.clone(), vec![0]),
            Vec::new(),
            vec![input],
            None,
        )?[0];
        let program = builder
            .build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(vec![output], vec![Placeholder], vec![Placeholder])?
            .into_unprojected::<Constant, Operation>()?;

        let stablehlo = program.to_rendered_mlir(
            "main",
            &ProgramLoweringOptions::new()
                .without_pruning()
                .with_input_types(&vec![input_type])
                .with_output_types(&vec![output_type])
                .without_boundary_shardings()
                .with_exact_input_shardings(vec![Some(input_sharding)])
                .with_exact_output_shardings(vec![Some(output_sharding)]),
        )?;

        assert_eq!(
            stablehlo,
            indoc! {r#"
                module {
                  sdy.mesh @mesh = <["x"=2]>
                  func.func @main(%arg0: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}], replicated={"x"}>}) -> (tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) {
                    %0 = stablehlo.broadcast_in_dim %arg0, dims = [0] : (tensor<4xf32>) -> tensor<4xf32>
                    %1 = sdy.sharding_constraint %0 <@mesh, [{"x"}]> : tensor<4xf32>
                    return %1 : tensor<4xf32>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_broadcast_operation_lower_explicit_sharding_transition_executes_on_cpu() -> Result<(), Error> {
        let client = cpu_client(2);
        let client_devices = client.addressable_devices()?;
        let mesh = DeviceMesh::new(
            LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit)?])?,
            client_devices.iter().map(|device| Device::from_pjrt(device)).collect::<Result<Vec<_>, _>>()?,
        )?;
        let input_sharding = Sharding::replicated(mesh.logical_mesh().clone(), 1);
        let output_sharding = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])])?;
        let input_type = test_vector_type(4).with_sharding(input_sharding.clone())?;
        let output_type = test_vector_type(4).with_sharding(output_sharding.clone())?;
        let mut builder = ProgramBuilder::new();
        let input = builder.add_input(input_type.clone());
        let output = builder.add_instruction(
            BroadcastOperation::new(output_type.clone(), vec![0]),
            Vec::new(),
            vec![input],
            None,
        )?[0];
        let program = builder
            .build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(vec![output], vec![Placeholder], vec![Placeholder])?
            .into_unprojected::<Constant, Operation>()?;
        let module = program.to_rendered_mlir(
            "main",
            &ProgramLoweringOptions::new()
                .without_pruning()
                .with_input_types(&vec![input_type.clone()])
                .with_output_types(&vec![output_type])
                .without_boundary_shardings()
                .with_exact_input_shardings(vec![Some(input_sharding)])
                .with_exact_output_shardings(vec![Some(output_sharding)]),
        )?;
        let executable = client.compile(
            &PjrtProgram::Mlir { bytecode: module.into_bytes() },
            &test_compilation_options(client, Some(2)),
        )?;
        let input = Array::from_host_buffer(
            &Session::builder().client(client).build()?,
            input_type,
            mesh,
            None,
            values_to_bytes::<f32>(&[1.0, 2.0, 3.0, 4.0]).as_slice(),
        )?;
        let execution_devices = executable.addressable_devices()?;
        let execution_device_ids = execution_devices.iter().map(|device| device.id()).collect::<Result<Vec<_>, _>>()?;
        let arguments = ExecutionArguments::from_arrays(vec![input], execution_device_ids.as_slice())?;
        let outputs = executable
            .execute(arguments.as_execution_device_inputs(), Vec::new(), 0, None, Some(file!()), None, None, &[])?
            .block_until_ready()?;

        assert_eq!(outputs.len(), 2);
        for (output, expected) in outputs.into_iter().zip([[1.0f32, 2.0], [3.0, 4.0]]) {
            assert_eq!(output.outputs.len(), 1);
            let bytes = output.outputs[0].copy_to_host(None)?.r#await()?;
            assert_eq!(values_from_bytes::<f32>(bytes.as_slice()), expected);
        }
        Ok(())
    }

    #[test]
    fn test_broadcast_operation_lower_batches_values_with_pending_reductions() -> Result<(), Error> {
        // Every observable fact of an array, so that a batched output can be compared with the stacked outputs of the
        // unbatched function applied to every batch item.
        #[derive(Clone, Debug, PartialEq)]
        struct Observed {
            r#type: ArrayType,
            shards: Vec<Vec<f32>>,
            values: Vec<f32>,
        }

        // Applies the function under test to `x` and `u` in the reduction state `state`, through an operation that
        // commutes with the reduction that completes the values of that state.
        fn combine<V: Add + Max + Min>(state: &str, x: &V, u: &V) -> Result<V, ProgramError> {
            match state {
                "unreduced max" => Max::max(x, u),
                "unreduced min" => Min::min(x, u),
                _ => Add::add(x, u),
            }
        }

        // Returns the first line of the message of `error`. The rest of an MLIR verification diagnostic prints the
        // rejected operation, whose shapes differ between a batched function and the function of one batch item.
        fn diagnostic(error: impl Display) -> String {
            error.to_string().lines().next().unwrap_or_default().to_string()
        }

        // Batches `combine` over the leading axis of `x`, with `u` the same for every batch item.
        macro_rules! batched_combine {
            ($state:expr, $x:expr, $u:expr) => {
                batch(
                    |(x, u)| combine($state, &x, &u),
                    ($x, $u),
                    (BatchAxis::new(0), BatchAxis::replicated()),
                    BatchAxis::new(0),
                    None,
                )
                .map_err(ProgramError::from)
            };
        }

        let client = cpu_client(2);
        let session = Session::builder().client(client).build()?;
        let pjrt_devices = client.addressable_devices()?;
        let logical_mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit)?])?;
        let mesh = DeviceMesh::new(
            logical_mesh.clone(),
            pjrt_devices.iter().map(|device| Device::from_pjrt(device)).collect::<Result<Vec<_>, _>>()?,
        )?;
        let r#type = |state: &str, shape: &[usize]| -> Result<ArrayType, Error> {
            let sharding = Sharding::replicated(logical_mesh.clone(), shape.len());
            let sharding = match state {
                "replicated" => sharding,
                "reduced" => sharding.with_reduced_axes(["x"])?,
                "unreduced sum" => sharding.with_unreduced_axes(["x"])?,
                "unreduced max" => sharding.with_unreduced_axes(["x"])?.with_unreduced_kind(UnreducedKind::Max)?,
                "unreduced min" => sharding.with_unreduced_axes(["x"])?.with_unreduced_kind(UnreducedKind::Min)?,
                _ => unreachable!("unknown reduction state `{state}`"),
            };
            Ok(ArrayType::new_static(DataType::F32, shape.to_vec()).with_sharding(sharding)?)
        };
        // Uploads an array of type `type` whose devices hold the slice `range` of their own contribution when it is
        // unreduced, and of the first contribution otherwise.
        let upload = |r#type: ArrayType, contributions: &[Vec<f32>; 2], range: Range<usize>| -> Result<Array, Error> {
            let is_unreduced = !r#type.unreduced_axes().is_empty();
            let dimensions = r#type
                .shape()
                .dimensions()
                .iter()
                .filter_map(Dimension::value)
                .map(|extent| extent as u64)
                .collect::<Vec<_>>();
            let buffers = pjrt_devices
                .iter()
                .enumerate()
                .map(|(index, device)| {
                    let values = &contributions[if is_unreduced { index } else { 0 }][range.clone()];
                    let bytes = values_to_bytes(values);
                    client.buffer(bytes.as_slice(), BufferType::F32, &dimensions, None, device.clone(), None)
                })
                .collect::<Result<Vec<_>, _>>()?;
            Array::from_addressable_buffers(&session, r#type, mesh.clone(), None, buffers)
        };
        // Observes every fact of an array. This and `stack` below run inside `Result::map` pipelines whose errors are
        // the compared diagnostics, so they panic on readback and type failures instead of propagating them.
        let observe = |array: &Array| Observed {
            r#type: array.r#type().into_owned(),
            shards: array
                .shards()
                .iter()
                .map(|shard| values_from_bytes::<f32>(&shard.copy_to_host_bytes().unwrap()))
                .collect(),
            values: array.copy_to_host().unwrap().elements::<f32>().unwrap(),
        };
        // Stacks observed batch items along a new leading batch dimension.
        let stack = |items: &[Observed]| Observed {
            r#type: items[0].r#type.batched(0, Dimension::Static(items.len()), ShardingDimension::Replicated).unwrap(),
            shards: (0..items[0].shards.len())
                .map(|device| items.iter().flat_map(|item| item.shards[device].clone()).collect())
                .collect(),
            values: items.iter().flat_map(|item| item.values.clone()).collect(),
        };
        let x_contributions = [
            (1..=16).map(|value| value as f32).collect::<Vec<_>>(),
            (1..=16)
                .map(|value| if value % 2 == 0 { -10. * value as f32 } else { 10. * value as f32 })
                .collect(),
        ];
        let u_contributions = [vec![0.5, -1., 2., 8.], vec![4., 3., -2., -8.]];
        let seed_contributions =
            [vec![9., 10., 11., 12., 13., 14., 15., 16.], vec![-1., 2., -3., 4., -5., 6., -7., 8.]];

        let mut disagreements = Vec::new();
        let states = ["replicated", "reduced", "unreduced sum", "unreduced max", "unreduced min"];
        let pairs = states
            .iter()
            .map(|state| (*state, *state))
            .chain([("replicated", "unreduced sum"), ("unreduced sum", "replicated")]);
        for (x_state, u_state) in pairs {
            let cell = format!("mapped {x_state}, unmapped {u_state}");
            let state = if x_state == "replicated" { u_state } else { x_state };
            let x = upload(r#type(x_state, &[2, 4])?, &x_contributions, 0..8)?;
            let u = upload(r#type(u_state, &[4])?, &u_contributions, 0..4)?;
            let items = (0..4)
                .map(|item| upload(r#type(x_state, &[4])?, &x_contributions, 4 * item..4 * item + 4))
                .collect::<Result<Vec<_>, _>>()?;
            let outputs = items
                .iter()
                .map(|x| combine(state, x, &u).map(|output| observe(&output)).map_err(diagnostic))
                .collect::<Result<Vec<_>, _>>();
            let expected = outputs.as_ref().map(|outputs| stack(&outputs[..2])).map_err(Clone::clone);

            // The function of one batch item rejects a mix of reduction states.
            let expected_rejection = match (x_state, u_state) {
                ("replicated", "unreduced sum") | ("unreduced sum", "replicated") => {
                    Some(format!("`{ADD_OPERATION_NAME}` inputs must be unreduced over the same axes"))
                }
                _ => None,
            };
            if expected.as_ref().err() != expected_rejection.as_ref() {
                disagreements.push(format!("{cell}, expected: {expected:?} does not report {expected_rejection:?}"));
            }

            // Eager batching, and batching nested in batching.
            let eager: Result<Array, _> = batched_combine!(state, x.clone(), u.clone());
            let eager = eager.map(|output| observe(&output)).map_err(diagnostic);
            if eager != expected {
                disagreements.push(format!("{cell}, eager: {eager:?} != {expected:?}"));
            }
            let nested_x = upload(r#type(x_state, &[2, 2, 4])?, &x_contributions, 0..16)?;
            let nested: Result<Array, _> = batch(
                |(x, u)| batched_combine!(state, x, u),
                (nested_x, u.clone()),
                (BatchAxis::new(0), BatchAxis::replicated()),
                BatchAxis::new(0),
                None,
            );
            let nested = nested.map(|output| observe(&output)).map_err(diagnostic);
            let expected_nested = outputs
                .as_ref()
                .map(|outputs| stack(&[stack(&outputs[..2]), stack(&outputs[2..])]))
                .map_err(Clone::clone);
            if nested != expected_nested {
                disagreements.push(format!("{cell}, nested: {nested:?} != {expected_nested:?}"));
            }

            // The replay of the staged batched function.
            let input_types = (x.r#type().into_owned(), u.r#type().into_owned());
            let traced: Result<TracedProgram<(ArrayType, ArrayType), ArrayType>, _> =
                trace_with_context(|_, (x, u): (ArrayTracer, ArrayTracer)| batched_combine!(state, x, u), input_types);
            let staged = traced.map_err(diagnostic).and_then(|traced| {
                let inputs = (Value::Array(x.clone()), Value::Array(u.clone()));
                match traced.interpret_in_context(&session, inputs) {
                    Ok(Value::Array(output)) => Ok(observe(&output)),
                    Ok(_) => Err("a batched function of arrays must produce an array".to_string()),
                    Err(error) => Err(diagnostic(error)),
                }
            });
            if staged != expected {
                disagreements.push(format!("{cell}, staged: {staged:?} != {expected:?}"));
            }

            // A compiled batched function.
            let error = RefCell::new(None::<String>);
            let compiled: Result<CompiledFunction<(ArrayType, ArrayType), ArrayType>, _> = compile(
                |(x, u): (ArrayCompilationTracer, ArrayCompilationTracer)| {
                    batched_combine!(state, x.clone(), u).unwrap_or_else(|message| {
                        error.replace(Some(diagnostic(message)));
                        x
                    })
                },
                (x.r#type().into_owned(), u.r#type().into_owned()),
                &session,
                CompilationOptions::new(mesh.clone()),
            );
            let compiled = match error.take() {
                Some(message) => Err(message),
                None => compiled.map_err(diagnostic),
            };
            let compiled = compiled.and_then(|compiled| {
                let output = compiled.executable().execute(&session, (x.clone(), u.clone()));
                output.map(|output| observe(&output)).map_err(diagnostic)
            });
            if compiled != expected {
                disagreements.push(format!("{cell}, compiled: {compiled:?} != {expected:?}"));
            }

            // Forward mode differentiation of the batched function, with the inputs as their own tangents.
            let jvp = differentiate_at((x.clone(), u.clone()))
                .jvp((x.clone(), u.clone()), |(x, u)| batched_combine!(state, x, u))
                .map(|(primal, tangent): (Array, Array)| (observe(&primal), observe(&tangent)))
                .map_err(diagnostic);
            let expected_jvp = items[..2]
                .iter()
                .map(|x| {
                    differentiate_at((x.clone(), u.clone()))
                        .jvp((x.clone(), u.clone()), |(x, u)| combine(state, &x, &u))
                        .map(|(primal, tangent): (Array, Array)| (observe(&primal), observe(&tangent)))
                        .map_err(diagnostic)
                })
                .collect::<Result<Vec<_>, _>>()
                .map(|items| {
                    let (primals, tangents) = items.into_iter().unzip::<_, _, Vec<_>, Vec<_>>();
                    (stack(&primals), stack(&tangents))
                });
            if jvp != expected_jvp {
                disagreements.push(format!("{cell}, jvp: {jvp:?} != {expected_jvp:?}"));
            }

            // Reverse mode needs a seed of the cotangent type of an output, and a value that is unreduced with the
            // maximum or the minimum kind defines no cotangent.
            let Ok(outputs) = &outputs else { continue };
            if matches!(x_state, "unreduced max" | "unreduced min") {
                continue;
            }
            let seed_type = match outputs[0].r#type.cotangent() {
                Ok(seed_type) => seed_type,
                Err(error) => {
                    disagreements.push(format!("{cell}, seed: {error}"));
                    continue;
                }
            };
            let vjp = |x: Array, seed: Array| {
                let (output, pullback) =
                    differentiate_at((x, u.clone())).vjp(|(x, u)| combine(state, &x, &u)).map_err(diagnostic)?;
                let (x_cotangent, u_cotangent): (Array, Array) =
                    pullback.apply_materialized(seed).map_err(diagnostic)?;
                Ok::<_, String>((observe(&output), observe(&x_cotangent), observe(&u_cotangent)))
            };

            // Batched reverse mode differentiation, with a seed that is the same for every batch item.
            let seed = upload(seed_type.clone(), &seed_contributions, 0..4)?;
            let batched_vjp: Result<(Array, Array, Array), _> = batch(
                |(x, u, seed)| {
                    let (output, pullback) = differentiate_at((x, u)).vjp(|(x, u)| combine(state, &x, &u))?;
                    let (x_cotangent, u_cotangent) = pullback.apply_materialized(seed)?;
                    Ok((output, x_cotangent, u_cotangent))
                },
                (x.clone(), u.clone(), seed.clone()),
                (BatchAxis::new(0), BatchAxis::replicated(), BatchAxis::replicated()),
                (BatchAxis::new(0), BatchAxis::new(0), BatchAxis::new(0)),
                None,
            );
            let batched_vjp = batched_vjp
                .map(|(output, x_cotangent, u_cotangent)| {
                    (observe(&output), observe(&x_cotangent), observe(&u_cotangent))
                })
                .map_err(diagnostic);
            let expected_batched_vjp =
                items[..2].iter().map(|x| vjp(x.clone(), seed.clone())).collect::<Result<Vec<_>, _>>().map(|items| {
                    let outputs = items.iter().map(|item| item.0.clone()).collect::<Vec<_>>();
                    let x_cotangents = items.iter().map(|item| item.1.clone()).collect::<Vec<_>>();
                    let u_cotangents = items.iter().map(|item| item.2.clone()).collect::<Vec<_>>();
                    (stack(&outputs), stack(&x_cotangents), stack(&u_cotangents))
                });
            if batched_vjp != expected_batched_vjp {
                disagreements.push(format!("{cell}, batched vjp: {batched_vjp:?} != {expected_batched_vjp:?}"));
            }

            // Reverse mode differentiation of the batched function, with a seed that differs per batch item. The
            // cotangent of the unmapped input is the sum of the cotangents of every batch item.
            let packed_seed_type = seed_type.batched(0, Dimension::Static(2), ShardingDimension::Replicated)?;
            let packed_seed = upload(packed_seed_type, &seed_contributions, 0..8)?;
            let vjp_of_batched = differentiate_at((x.clone(), u.clone()))
                .vjp(|(x, u)| batched_combine!(state, x, u))
                .map_err(diagnostic)
                .and_then(|(output, pullback)| {
                    let (x_cotangent, u_cotangent): (Array, Array) =
                        pullback.apply_materialized(packed_seed.clone()).map_err(diagnostic)?;
                    let u_cotangent = observe(&u_cotangent);
                    Ok((observe(&output), observe(&x_cotangent), (u_cotangent.r#type, u_cotangent.values)))
                });
            let expected_vjp_of_batched = (0..2)
                .map(|item| {
                    let seed =
                        upload(seed_type.clone(), &seed_contributions, 4 * item..4 * item + 4).map_err(diagnostic)?;
                    vjp(items[item].clone(), seed)
                })
                .collect::<Result<Vec<_>, _>>()
                .map(|items| {
                    let outputs = items.iter().map(|item| item.0.clone()).collect::<Vec<_>>();
                    let x_cotangents = items.iter().map(|item| item.1.clone()).collect::<Vec<_>>();
                    let u_cotangent =
                        items.iter().map(|item| item.2.values.as_slice()).fold(vec![0.; 4], |sum, values| {
                            sum.iter().zip(values).map(|(sum, value)| sum + value).collect()
                        });
                    (stack(&outputs), stack(&x_cotangents), (items[0].2.r#type.clone(), u_cotangent))
                });
            if vjp_of_batched != expected_vjp_of_batched {
                disagreements
                    .push(format!("{cell}, vjp of batched: {vjp_of_batched:?} != {expected_vjp_of_batched:?}"));
            }
        }
        assert_eq!(disagreements, Vec::<String>::new());
        Ok(())
    }

    #[test]
    fn test_broadcast_operation_lower_rejects_bound_manual_output_placement() -> Result<(), Error> {
        let mesh = test_manual_mesh("x", 2);
        let boundary = Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x"])])?;
        let local_output = test_vector_type(2).with_sharding(boundary.clone().with_varying_manual_axes(["x"])?)?;
        let module = shard_map_module::<_, ArrayType, ArrayType>(
            |_, input| input.broadcast(local_output.clone(), &[0]),
            test_vector_type(4),
            mesh,
            boundary.clone(),
            boundary,
            ShardMapOptions::new(),
        );
        assert!(matches!(
            module,
            Err(Error::Core(core_error)) if matches!(
                core_error.as_ref(),
                CoreError::Program(ProgramError::UnsupportedOperation { message })
                    if *message == "`broadcast` cannot assign bound manual mesh axes to local output dimensions",
            ),
        ));
        Ok(())
    }

    #[test]
    fn test_broadcast_operation_lower_converted_input() -> Result<(), Error> {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let engine = Session::builder().client(client).build()?;
        let input_type = replicated_vector_type(&mesh, 3);
        let output_type = ArrayType::new_static(DataType::C64, [2, 3])
            .with_sharding(Sharding::replicated(mesh.logical_mesh().clone(), 2))?;
        let compiled: CompiledFunction<ArrayType, ArrayType> = compile(
            // `compile` traces an infallible closure, so tracing failures panic here.
            |value| value.convert_element_type(DataType::C64).unwrap().broadcast(output_type.clone(), &[1]).unwrap(),
            input_type.clone(),
            &engine,
            CompilationOptions::new(mesh.clone()),
        )?;
        assert_eq!(
            compiled.source_program().program().to_string(),
            indoc! {"
                lambda %0:f32[3][sharding={mesh<['x'=1:auto]>, [{}]}] .
                let %1:c64[3][sharding={mesh<['x'=1:auto]>, [{}]}] = convert_element_type [data_type=c64] %0
                    %2:c64[2, 3][sharding={mesh<['x'=1:auto]>, [{}, {}]}] = broadcast [output_type=c64[2, 3][sharding={mesh<['x'=1:auto]>, [{}, {}]}], output_axes=[1]] %1
                in (%2)"},
        );
        assert_eq!(compiled.source_program().captures().len(), 0);
        let input = Array::from_host_buffer(
            &engine,
            input_type,
            mesh.clone(),
            None,
            values_to_bytes(&[1f32, 2., 3.]).as_slice(),
        )?;
        let bytes = compiled.executable().execute(&engine, input)?.copy_to_host_bytes()?;
        // Complex storage interleaves real and imaginary components after scalar element conversion.
        assert_eq!(values_from_bytes::<f32>(&bytes), vec![1., 0., 2., 0., 3., 0., 1., 0., 2., 0., 3., 0.]);
        Ok(())
    }

    #[test]
    fn test_broadcast_like_operation_lower() -> Result<(), Error> {
        // The exemplar provides the logical size of the dynamic output axis, both for a value that the axis
        // replicates and for a value whose own dynamic axis maps to it next to a stretched unit axis.
        let size = dynamic_dimension("size", Some(5));
        let exemplar_type = ArrayType::new(DataType::F32, Shape::new(vec![size.clone(), Dimension::Static(3)]));
        let column_type = ArrayType::new(DataType::F32, Shape::new(vec![size, Dimension::Static(1)]));
        let mut builder = ProgramBuilder::new();
        let row = builder.add_input(test_vector_type(3));
        let column = builder.add_input(column_type);
        let exemplar = builder.add_input(exemplar_type);
        let rows =
            builder.add_instruction(BroadcastLikeOperation::new(vec![1]), Vec::new(), vec![row, exemplar], None)?[0];
        let columns = builder.add_instruction(
            BroadcastLikeOperation::new(vec![0, 1]),
            Vec::new(),
            vec![column, exemplar],
            None,
        )?[0];
        let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            vec![rows, columns],
            vec![Placeholder; 3],
            vec![Placeholder; 2],
        )?;
        let program = unproject_plain_program(program);
        let module = program.to_rendered_mlir("main", &ProgramLoweringOptions::new().without_pruning())?;
        assert_eq!(
            module,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<3xf32>, %arg1: tensor<4x1xf32>, %arg2: tensor<4x3xf32>, %arg3: tensor<i32>, %arg4: tensor<i32>) -> (tensor<?x3xf32, #stablehlo.bounds<4, ?>>, tensor<?x3xf32, #stablehlo.bounds<4, ?>>, tensor<i64>, tensor<i64>) {
                    %0 = stablehlo.set_dimension_size %arg1, %arg3, dim = 0 : (tensor<4x1xf32>, tensor<i32>) -> tensor<?x1xf32, #stablehlo.bounds<4, ?>>
                    %1 = stablehlo.set_dimension_size %arg2, %arg4, dim = 0 : (tensor<4x3xf32>, tensor<i32>) -> tensor<?x3xf32, #stablehlo.bounds<4, ?>>
                    %2 = stablehlo.broadcast_in_dim %arg0, dims = [1] : (tensor<3xf32>) -> tensor<4x3xf32>
                    %3 = stablehlo.get_dimension_size %1, dim = 0 : (tensor<?x3xf32, #stablehlo.bounds<4, ?>>) -> tensor<i32>
                    %4 = stablehlo.set_dimension_size %2, %3, dim = 0 : (tensor<4x3xf32>, tensor<i32>) -> tensor<?x3xf32, #stablehlo.bounds<4, ?>>
                    %5 = stablehlo.get_dimension_size %0, dim = 0 : (tensor<?x1xf32, #stablehlo.bounds<4, ?>>) -> tensor<i32>
                    %c = stablehlo.constant dense<4> : tensor<i32>
                    %6 = stablehlo.set_dimension_size %0, %c, dim = 0 : (tensor<?x1xf32, #stablehlo.bounds<4, ?>>, tensor<i32>) -> tensor<4x1xf32>
                    %7 = stablehlo.iota dim = 0 : tensor<4x1xi32>
                    %8 = stablehlo.broadcast_in_dim %5, dims = [] : (tensor<i32>) -> tensor<4x1xi32>
                    %9 = stablehlo.compare LT, %7, %8, SIGNED : (tensor<4x1xi32>, tensor<4x1xi32>) -> tensor<4x1xi1>
                    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
                    %10 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<4x1xf32>
                    %11 = stablehlo.select %9, %6, %10 : tensor<4x1xi1>, tensor<4x1xf32>
                    %12 = stablehlo.broadcast_in_dim %11, dims = [0, 1] : (tensor<4x1xf32>) -> tensor<4x3xf32>
                    %13 = stablehlo.get_dimension_size %1, dim = 0 : (tensor<?x3xf32, #stablehlo.bounds<4, ?>>) -> tensor<i32>
                    %14 = stablehlo.set_dimension_size %12, %13, dim = 0 : (tensor<4x3xf32>, tensor<i32>) -> tensor<?x3xf32, #stablehlo.bounds<4, ?>>
                    %15:2 = stablehlo.optimization_barrier %4, %14 : tensor<?x3xf32, #stablehlo.bounds<4, ?>>, tensor<?x3xf32, #stablehlo.bounds<4, ?>>
                    %16 = stablehlo.get_dimension_size %4, dim = 0 : (tensor<?x3xf32, #stablehlo.bounds<4, ?>>) -> tensor<i32>
                    %17 = stablehlo.convert %16 : (tensor<i32>) -> tensor<i64>
                    %18 = stablehlo.get_dimension_size %14, dim = 0 : (tensor<?x3xf32, #stablehlo.bounds<4, ?>>) -> tensor<i32>
                    %19 = stablehlo.convert %18 : (tensor<i32>) -> tensor<i64>
                    return %15#0, %15#1, %17, %19 : tensor<?x3xf32, #stablehlo.bounds<4, ?>>, tensor<?x3xf32, #stablehlo.bounds<4, ?>>, tensor<i64>, tensor<i64>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_broadcast_like_operation_lower_dynamic_shape_requires_finite_bound() -> Result<(), Error> {
        let exemplar_type = ArrayType::new(DataType::F32, Shape::new(vec![dynamic_dimension("size", None)]));
        let mut builder = ProgramBuilder::new();
        let value = builder.add_input(ArrayType::scalar(DataType::F32));
        let exemplar = builder.add_input(exemplar_type);
        let output = builder.add_instruction(
            BroadcastLikeOperation::new(Vec::new()),
            Vec::new(),
            vec![value, exemplar],
            None,
        )?[0];
        let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            vec![output],
            vec![Placeholder; 2],
            vec![Placeholder],
        )?;
        let program = unproject_plain_program(program);
        let error = program.to_rendered_mlir("main", &ProgramLoweringOptions::new().without_pruning()).unwrap_err();
        assert!(matches!(
            error,
            Error::Lowering(LoweringError::UnsupportedOperation { reason, .. })
                if reason == "dynamic dimension `size` needs a finite positive physical bound",
        ));
        Ok(())
    }

    #[test]
    fn test_broadcast_like_operation_lower_executes_dynamic_shape() -> Result<(), Error> {
        // One compiled program serves every runtime extent of the exemplar, including an empty one, and the
        // exemplar's elements never reach the outputs.
        let rows = DimensionVariable::new("rows", DimensionBounds::new(0, Some(5))?);
        let exemplar_type = ArrayType::new(DataType::F64, Shape::new(vec![rows.clone().into(), Dimension::Static(2)]));
        let column_type = ArrayType::new(DataType::F64, Shape::new(vec![rows.into(), Dimension::Static(1)]));
        let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
        let row = builder.add_input(ArrayType::new_static(DataType::F64, [2]).into());
        let column = builder.add_input(column_type.into());
        let exemplar = builder.add_input(exemplar_type.into());
        let rows =
            builder.add_instruction(BroadcastLikeOperation::new(vec![1]), Vec::new(), vec![row, exemplar], None)?[0];
        let columns = builder.add_instruction(
            BroadcastLikeOperation::new(vec![0, 1]),
            Vec::new(),
            vec![column, exemplar],
            None,
        )?[0];
        let program = builder.build::<Vec<Constant>, Vec<Constant>>(
            vec![rows, columns],
            vec![Placeholder; 3],
            vec![Placeholder; 2],
        )?;
        for extent in [3, 0] {
            let length = extent as usize;
            let outputs = execute_mixed_program(
                execution_client(),
                &program,
                &[
                    MixedValue::Array(vec![1.0, 2.0], vec![2]),
                    MixedValue::Array(vec![10.0, 20.0, 30.0, 40.0], vec![4, 1]),
                    MixedValue::Array(vec![7.0; 8], vec![4, 2]),
                ],
                &[extent, extent],
                None,
            )?;
            assert_eq!(
                outputs,
                vec![
                    MixedValue::Array([1.0, 2.0].repeat(length), vec![length as u64, 2]),
                    MixedValue::Array(
                        [10.0, 20.0, 30.0][..length].iter().flat_map(|value| [*value, *value]).collect(),
                        vec![length as u64, 2],
                    ),
                    MixedValue::Dimension(extent as i64),
                    MixedValue::Dimension(extent as i64),
                ],
            );
        }
        Ok(())
    }

    #[test]
    fn test_broadcast_like_operation_lower_explicit_sharding_transition() -> Result<(), Error> {
        // The output takes the exemplar's sharding, which differs from the value's over an explicit mesh axis.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit)?])?;
        let value_type = test_vector_type(4).with_sharding(Sharding::replicated(mesh.clone(), 1))?;
        let exemplar_type =
            test_vector_type(4).with_sharding(Sharding::new(mesh, vec![ShardingDimension::sharded(["x"])])?)?;
        let mut builder = ProgramBuilder::new();
        let value = builder.add_input(value_type);
        let exemplar = builder.add_input(exemplar_type);
        let output =
            builder.add_instruction(BroadcastLikeOperation::new(vec![0]), Vec::new(), vec![value, exemplar], None)?[0];
        let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            vec![output],
            vec![Placeholder; 2],
            vec![Placeholder],
        )?;
        let program = unproject_plain_program(program);
        let module = program
            .to_rendered_mlir("main", &ProgramLoweringOptions::new().without_pruning().without_boundary_shardings())?;
        assert_eq!(
            module,
            indoc! {r#"
                module {
                  sdy.mesh @mesh = <["x"=2]>
                  func.func @main(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>) -> tensor<4xf32> {
                    %0 = stablehlo.broadcast_in_dim %arg0, dims = [0] : (tensor<4xf32>) -> tensor<4xf32>
                    %1 = sdy.sharding_constraint %0 <@mesh, [{"x"}]> : tensor<4xf32>
                    return %1 : tensor<4xf32>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_dynamic_broadcast_operation_lower() -> Result<(), Error> {
        // Bounded extents broadcast the zero-padded physical allocation and then attach the explicit output extents.
        // The input axes may map to the output axes in any order.
        let rows = DimensionVariable::new("rows", DimensionBounds::non_negative(Some(5))?);
        let input_type = ArrayType::new(DataType::F64, Shape::new(vec![rows.clone().into(), 3.into()]));
        let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(input_type.clone().into());
        let extent = builder.add_input(DimensionType::from(rows).into());
        let three = builder.add_constant(Constant::Dimension(DimensionValue::constant(3)?));
        let output = builder.add_instruction(
            DynamicBroadcastOperation::new(vec![1, 0]),
            Vec::new(),
            vec![input, three, extent],
            None,
        )?[0];
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder; 2], vec![Placeholder])?;
        let options =
            ProgramLoweringOptions::new().with_input_types(&vec![input_type, ArrayType::scalar(DataType::I64)]);
        assert_eq!(
            program.to_rendered_mlir("main", &options)?,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<4x3xf64>, %arg1: tensor<i64>, %arg2: tensor<i32>) -> (tensor<3x?xf64, #stablehlo.bounds<?, 4>>, tensor<i64>) {
                    %0 = stablehlo.set_dimension_size %arg0, %arg2, dim = 0 : (tensor<4x3xf64>, tensor<i32>) -> tensor<?x3xf64, #stablehlo.bounds<4, ?>>
                    %1 = stablehlo.get_dimension_size %0, dim = 0 : (tensor<?x3xf64, #stablehlo.bounds<4, ?>>) -> tensor<i32>
                    %c = stablehlo.constant dense<4> : tensor<i32>
                    %2 = stablehlo.set_dimension_size %0, %c, dim = 0 : (tensor<?x3xf64, #stablehlo.bounds<4, ?>>, tensor<i32>) -> tensor<4x3xf64>
                    %3 = stablehlo.iota dim = 0 : tensor<4x3xi32>
                    %4 = stablehlo.broadcast_in_dim %1, dims = [] : (tensor<i32>) -> tensor<4x3xi32>
                    %5 = stablehlo.compare LT, %3, %4, SIGNED : (tensor<4x3xi32>, tensor<4x3xi32>) -> tensor<4x3xi1>
                    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f64>
                    %6 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f64>) -> tensor<4x3xf64>
                    %7 = stablehlo.select %5, %2, %6 : tensor<4x3xi1>, tensor<4x3xf64>
                    %8 = stablehlo.broadcast_in_dim %7, dims = [1, 0] : (tensor<4x3xf64>) -> tensor<3x4xf64>
                    %9 = stablehlo.convert %arg1 : (tensor<i64>) -> tensor<i32>
                    %10 = stablehlo.set_dimension_size %8, %9, dim = 1 : (tensor<3x4xf64>, tensor<i32>) -> tensor<3x?xf64, #stablehlo.bounds<?, 4>>
                    %11 = stablehlo.get_dimension_size %10, dim = 1 : (tensor<3x?xf64, #stablehlo.bounds<?, 4>>) -> tensor<i32>
                    %12 = stablehlo.convert %11 : (tensor<i32>) -> tensor<i64>
                    return %10, %12 : tensor<3x?xf64, #stablehlo.bounds<?, 4>>, tensor<i64>
                  }
                }
            "#},
        );
        assert_eq!(
            execute_mixed_program(
                execution_client(),
                &program,
                &[MixedValue::Array((1..=12).map(f64::from).collect(), vec![4, 3]), MixedValue::Dimension(2)],
                &[2],
                None,
            )?,
            vec![MixedValue::Array(vec![1., 4., 2., 5., 3., 6.], vec![3, 2]), MixedValue::Dimension(2)],
        );
        Ok(())
    }

    #[test]
    fn test_dynamic_broadcast_operation_lower_executes_dynamic_shape() -> Result<(), Error> {
        let shape = Shape::new(vec![dynamic_dimension("size", Some(5))]);
        let integer_type = ArrayType::new(DataType::I64, shape.clone());
        let complex_type = ArrayType::new(DataType::C64, shape.clone());
        let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
        let integer_input = builder.add_input(integer_type.clone().into());
        let complex_input = builder.add_input(complex_type.clone().into());
        let size = builder.add_instruction(
            DimensionSizeOperation::new(&integer_type, 0)?,
            Vec::new(),
            vec![integer_input],
            None,
        )?[0];
        let leading = builder.add_constant(Constant::Dimension(DimensionValue::constant(2)?));
        let integer_output = builder.add_instruction(
            DynamicBroadcastOperation::new(vec![1]),
            Vec::new(),
            vec![integer_input, leading, size],
            None,
        )?[0];
        let complex_output = builder.add_instruction(
            DynamicBroadcastOperation::new(vec![1]),
            Vec::new(),
            vec![complex_input, leading, size],
            None,
        )?[0];
        let program = builder.build::<Vec<Constant>, Vec<Constant>>(
            vec![integer_output, complex_output],
            vec![Placeholder; 2],
            vec![Placeholder; 2],
        )?;
        let module = program.to_rendered_mlir("main", &ProgramLoweringOptions::new())?;

        // The executable ABI exposes physical buffers followed by each input's runtime size, and returns
        // each dynamic output size separately. One executable must handle both populated and empty shapes.
        let client = execution_client();
        let executable = client
            .compile(&PjrtProgram::Mlir { bytecode: module.into_bytes() }, &test_compilation_options(client, None))?;
        let device = executable.addressable_devices()?.remove(0);
        // Integers beyond exact f64 precision detect accidental numeric conversion. Negative imaginary parts and
        // signed zeros detect unintended conjugation or loss of exact complex storage.
        let integers = [i64::MAX, -9_007_199_254_740_993, 5, 6];
        let complex_components = [1f32, -2.0, -0.0, 0.0, 3.0, -4.0, 5.0, -6.0];
        for extent in [2i32, 0] {
            let inputs = vec![
                ExecutionInput {
                    buffer: Arc::new(client.buffer(
                        values_to_bytes(&integers).as_slice(),
                        BufferType::I64,
                        [4],
                        None,
                        device.clone(),
                        None,
                    )?),
                    donatable: false,
                },
                ExecutionInput {
                    buffer: Arc::new(client.buffer(
                        values_to_bytes(&complex_components).as_slice(),
                        BufferType::C64,
                        [4],
                        None,
                        device.clone(),
                        None,
                    )?),
                    donatable: false,
                },
                ExecutionInput {
                    buffer: Arc::new(client.buffer(
                        values_to_bytes(&[extent]).as_slice(),
                        BufferType::I32,
                        [],
                        None,
                        device.clone(),
                        None,
                    )?),
                    donatable: false,
                },
                ExecutionInput {
                    buffer: Arc::new(client.buffer(
                        values_to_bytes(&[extent]).as_slice(),
                        BufferType::I32,
                        [],
                        None,
                        device.clone(),
                        None,
                    )?),
                    donatable: false,
                },
            ];
            let execution = executable
                .execute(
                    vec![ExecutionDeviceInputs { inputs: &inputs, ..Default::default() }],
                    Vec::new(),
                    0,
                    None,
                    Some(file!()),
                    None,
                    None,
                    &[],
                )?
                .block_until_ready()?
                .remove(0);
            let outputs = execution
                .outputs
                .iter()
                .map(|output| output.copy_to_host(None)?.r#await())
                .collect::<Result<Vec<_>, _>>()?;
            assert_eq!(values_from_bytes::<i64>(outputs[2].as_slice()), vec![i64::from(extent)]);
            assert_eq!(values_from_bytes::<i64>(outputs[3].as_slice()), vec![i64::from(extent)]);
            assert_eq!(execution.outputs[0].unpadded_dimensions()?, &[2, extent as u64]);
            assert_eq!(execution.outputs[1].unpadded_dimensions()?, &[2, extent as u64]);

            // Verify active payloads, because an empty logical output need not have an empty backing allocation.
            if extent == 2 {
                assert_eq!(
                    values_from_bytes::<i64>(outputs[0].as_slice()),
                    vec![integers[0], integers[1], integers[0], integers[1]],
                );
                assert_eq!(
                    values_from_bytes::<u32>(outputs[1].as_slice()),
                    vec![1f32, -2.0, -0.0, 0.0, 1.0, -2.0, -0.0, 0.0].into_iter().map(f32::to_bits).collect::<Vec<_>>(),
                );
            }
        }
        Ok(())
    }

    #[test]
    fn test_dynamic_broadcast_operation_lower_symbolic_extent_pullback() -> Result<(), Error> {
        // Broadcasting an input with a symbolic extent to output extents read from that input stages one dynamic
        // broadcast. The retained graph and its pullback are built once and replayed at two concrete extents, and the
        // pullback sums the cotangent over the new leading axis.
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build()?.with_device_mesh(mesh.clone());
        let extent = Dimension::Dynamic(DimensionVariable::new("n", DimensionBounds::new(4, Some(6))?));
        let input_type = ArrayType::new(DataType::F64, Shape::new(vec![extent, Dimension::Static(4)]));
        let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(input_type.clone().into());
        builder.add_input(ArrayType::new_static(DataType::I32, [3, 1]).into());
        builder.add_input(ArrayType::scalar(DataType::I32).into());
        builder.add_input(ArrayType::scalar(DataType::I32).into());
        builder.add_input(ArrayType::new_static(DataType::F64, [3, 4]).into());
        let extent =
            builder.add_instruction(DimensionSizeOperation::new(&input_type, 0)?, Vec::new(), vec![input], None)?[0];
        let two = builder.add_constant(Constant::Dimension(DimensionValue::constant(2)?));
        let four = builder.add_constant(Constant::Dimension(DimensionValue::constant(4)?));
        let output = builder.add_instruction(
            DynamicBroadcastOperation::new(vec![1, 2]),
            Vec::new(),
            vec![input, two, extent, four],
            None,
        )?[0];
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder; 5], vec![Placeholder])?;
        let linearization = program.linearize_with_respect_to(&[0])?;
        let pullback = linearization.pullback()?.into_program();
        for size in [4usize, 5] {
            let values = (0..size * 4).map(|value| value as f64).collect::<Vec<_>>();
            let output_type = ArrayType::new_static(DataType::F64, [2, size, 4]);
            let input_types = vec![
                ArrayType::new_static(DataType::F64, [size, 4]),
                ArrayType::new_static(DataType::I32, [3, 1]),
                ArrayType::scalar(DataType::I32),
                ArrayType::scalar(DataType::I32),
                ArrayType::new_static(DataType::F64, [3, 4]),
                output_type.clone(),
            ];
            let specialized =
                program.clone().specialize(&input_types[..5].iter().cloned().map(Type::from).collect::<Vec<_>>())?;
            assert_eq!(specialized.output_types(), vec![Type::from(output_type)], "n={size}");

            // The compiled closure cannot return errors, so it unwraps them.
            let compiled = crate::compile::<Vec<ArrayType>, Vec<ArrayType>, _>(
                |inputs| {
                    let mut inputs = inputs.into_iter().map(|input| input.into_value()).collect::<Vec<_>>();
                    let cotangent = inputs.pop().unwrap();
                    let context = inputs[0].context().clone();
                    let mut outputs = linearization
                        .primal()
                        .interpret_in_context(&context, inputs)
                        .unwrap_or_else(|error| panic!("n={size} primal: {error}\n{}", linearization.primal()));
                    let mut pullback_inputs = vec![cotangent];
                    pullback_inputs.extend(outputs.split_off(1));
                    outputs.extend(
                        pullback
                            .interpret_in_context(&context, pullback_inputs)
                            .unwrap_or_else(|error| panic!("n={size} pullback: {error}\n{pullback}")),
                    );
                    outputs
                        .into_iter()
                        .map(|output| ValueProjection::<ArrayType>::into_projected(output).unwrap())
                        .collect()
                },
                input_types.clone(),
                &session,
                CompilationOptions::new(mesh.clone()),
            )?;
            let bytes = [
                values_to_bytes(&values),
                values_to_bytes(&[1i32, 1, 3]),
                values_to_bytes(&[1i32]),
                values_to_bytes(&[0i32]),
                values_to_bytes(&[1f64; 12]),
                values_to_bytes(&vec![1f64; size * 8]),
            ];
            let inputs = input_types
                .into_iter()
                .zip(bytes)
                .map(|(r#type, bytes)| Array::from_host_buffer(&session, r#type, mesh.clone(), None, bytes))
                .collect::<Result<Vec<_>, _>>()?;
            let outputs = compiled.executable().execute(&session, inputs)?;
            assert_eq!(outputs.len(), 2, "n={size}");
            for output in &outputs {
                assert_eq!(output.data_type(), DataType::F64);
                assert_eq!(output.mesh(), &mesh);
            }
            assert_eq!(outputs[0].shape().as_slice(), &[2, size, 4], "n={size}");
            assert_eq!(read_first_shard::<f64>(client, &outputs[0]), [values.clone(), values].concat(), "n={size}");
            assert_eq!(outputs[1].shape().as_slice(), &[size, 4], "n={size}");
            assert_eq!(read_first_shard::<f64>(client, &outputs[1]), vec![2f64; size * 4], "pullback, n={size}");
        }
        Ok(())
    }

    #[test]
    fn test_dynamic_broadcast_operation_lower_output_layout() -> Result<(), Error> {
        let rows = DimensionVariable::new("rows", DimensionBounds::non_negative(Some(5))?);
        let columns = DimensionVariable::new("columns", DimensionBounds::non_negative(Some(4))?);
        let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
        let scalar = builder.add_input(ArrayType::scalar(DataType::F32).into());

        // Dimension constants have exact types, so the bounded dynamic extents are program inputs.
        let rows_input = builder.add_input(DimensionType::from(rows.clone()).into());
        let columns_input = builder.add_input(DimensionType::from(columns.clone()).into());
        let layout = Layout::Tiled(TiledLayout::new(vec![0, 1], Vec::new()));
        let output = builder.add_instruction(
            DynamicBroadcastOperation::new(Vec::new()).with_output_layout(layout.clone()),
            Vec::new(),
            vec![scalar, rows_input, columns_input],
            None,
        )?[0];
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder; 3], vec![Placeholder])?;
        let output_type =
            ArrayType::new(DataType::F32, Shape::new(vec![rows.into(), columns.into()])).with_layout(layout);
        assert_eq!(program.output_types(), vec![Type::Array(output_type.clone())]);
        assert!(matches!(
            program.to_rendered_mlir("main", &ProgramLoweringOptions::new().with_input_types(&vec![
                    ArrayType::scalar(DataType::F32),
                    ArrayType::scalar(DataType::I64),
                    ArrayType::scalar(DataType::I64)
                ]).with_output_types(&output_type)),
            Err(Error::Lowering(LoweringError::UnsupportedOperation { reason, .. }))
                if reason == "non-row-major bounded dynamic output layout `tiled{0,1}`",
        ));

        // An unspecified executable output layout still permits the internal constraint.
        let module = program.to_rendered_mlir(
            "main",
            &ProgramLoweringOptions::new()
                .with_input_types(&vec![
                    ArrayType::scalar(DataType::F32),
                    ArrayType::scalar(DataType::I64),
                    ArrayType::scalar(DataType::I64),
                ])
                .with_output_types(&output_type.with_layout(None)),
        )?;

        // Constrain the bounded physical allocation before attaching the two runtime extents.
        assert_eq!(
            module,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<f32>, %arg1: tensor<i64>, %arg2: tensor<i64>) -> (tensor<?x?xf32, #stablehlo.bounds<4, 3>>, tensor<i64>, tensor<i64>) {
                    %0 = stablehlo.broadcast_in_dim %arg0, dims = [] : (tensor<f32>) -> tensor<4x3xf32>
                    %1 = stablehlo.custom_call @LayoutConstraint(%0) {operand_layouts = [dense<[0, 1]> : tensor<2xindex>], result_layouts = [dense<[0, 1]> : tensor<2xindex>]} : (tensor<4x3xf32>) -> tensor<4x3xf32>
                    %2 = stablehlo.convert %arg1 : (tensor<i64>) -> tensor<i32>
                    %3 = stablehlo.set_dimension_size %1, %2, dim = 0 : (tensor<4x3xf32>, tensor<i32>) -> tensor<?x3xf32, #stablehlo.bounds<4, ?>>
                    %4 = stablehlo.convert %arg2 : (tensor<i64>) -> tensor<i32>
                    %5 = stablehlo.set_dimension_size %3, %4, dim = 1 : (tensor<?x3xf32, #stablehlo.bounds<4, ?>>, tensor<i32>) -> tensor<?x?xf32, #stablehlo.bounds<4, 3>>
                    %6 = stablehlo.get_dimension_size %5, dim = 0 : (tensor<?x?xf32, #stablehlo.bounds<4, 3>>) -> tensor<i32>
                    %7 = stablehlo.convert %6 : (tensor<i32>) -> tensor<i64>
                    %8 = stablehlo.get_dimension_size %5, dim = 1 : (tensor<?x?xf32, #stablehlo.bounds<4, 3>>) -> tensor<i32>
                    %9 = stablehlo.convert %8 : (tensor<i32>) -> tensor<i64>
                    return %5, %7, %9 : tensor<?x?xf32, #stablehlo.bounds<4, 3>>, tensor<i64>, tensor<i64>
                  }
                }
            "#}
        );
        Ok(())
    }

    #[test]
    fn test_dynamic_broadcast_operation_lower_output_layout_unsupported() -> Result<(), Error> {
        for (layout, kind) in [
            (Layout::Strided(StridedLayout::new(vec![4])), "strided"),
            (Layout::Tiled(TiledLayout::new(vec![0], vec![Tile::new(vec![TileDimension::Sized(2)])])), "tiled"),
        ] {
            let size = DimensionVariable::new("size", DimensionBounds::non_negative(Some(5))?);
            let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
            let scalar = builder.add_input(ArrayType::scalar(DataType::F32).into());
            let dimension =
                builder.add_constant(Constant::Dimension(DimensionValue::new(DimensionType::from(size.clone()), 2)?));
            let output = builder.add_instruction(
                DynamicBroadcastOperation::new(Vec::new()).with_output_layout(layout.clone()),
                Vec::new(),
                vec![scalar, dimension],
                None,
            )?[0];
            let program =
                builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])?;
            assert!(matches!(
                program.to_rendered_mlir("main", &ProgramLoweringOptions::new()),
                Err(Error::Lowering(LoweringError::UnsupportedOperation { reason, .. }))
                    if reason == format!("{kind} output layout `{layout}`"),
            ));
        }
        Ok(())
    }

    #[test]
    fn test_dynamic_broadcast_operation_lower_output_layout_requires_finite_bounds() -> Result<(), Error> {
        let size = DimensionVariable::new("size", DimensionBounds::non_negative(None)?);
        let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
        let scalar = builder.add_input(ArrayType::scalar(DataType::F32).into());
        let size_input = builder.add_input(DimensionType::from(size.clone()).into());
        let layout = Layout::Tiled(TiledLayout::new(vec![0], Vec::new()));
        let output = builder.add_instruction(
            DynamicBroadcastOperation::new(Vec::new()).with_output_layout(layout),
            Vec::new(),
            vec![scalar, size_input],
            None,
        )?[0];
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder; 2], vec![Placeholder])?;

        // An unspecified executable output layout defers the layout check to the operation lowering.
        assert!(matches!(
            program.to_rendered_mlir(
                "main",
                &ProgramLoweringOptions::new()
                    .with_input_types(&vec![ArrayType::scalar(DataType::F32), ArrayType::scalar(DataType::I64)])
                    .with_output_types(&ArrayType::new(DataType::F32, Shape::new(vec![size.into()]))),
            ),
            Err(Error::Lowering(LoweringError::UnsupportedOperation { reason, .. }))
                if reason == "dynamic broadcast with explicit output layout needs finite allocation bounds",
        ));
        Ok(())
    }

    #[test]
    fn test_lower_broadcast_storage() -> Result<(), Error> {
        // Every bounded broadcast form exposes the physical allocation of its input. FP6 storage is exposed without
        // a padding constant, which would abort XLA, and the live elements are still exact.
        let client = execution_client();
        let data_type = DataType::F6E2M3FN;
        let rows = DimensionVariable::new("rows", DimensionBounds::non_negative(Some(5))?);
        let columns = dynamic_dimension("columns", Some(4));
        let convert = |builder: &mut CoreProgramBuilder<Constant, Operation>, input: AtomId, data_type: DataType| {
            let operation = ConvertElementTypeOperation::new(data_type, false);
            Ok::<_, Error>(builder.add_instruction(operation, Vec::new(), vec![input], None)?[0])
        };
        let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
        let matrix_shape = Shape::new(vec![rows.clone().into(), columns.clone()]);
        let matrix = builder.add_input(ArrayType::new(DataType::F64, matrix_shape).into());
        let column =
            builder.add_input(ArrayType::new(DataType::F64, Shape::new(vec![rows.clone().into(), 1.into()])).into());
        let extent = builder.add_input(DimensionType::from(rows.clone()).into());
        let narrow_matrix = convert(&mut builder, matrix, data_type)?;
        let narrow_column = convert(&mut builder, column, data_type)?;
        let broadcast = builder.add_instruction(
            BroadcastOperation::new(
                ArrayType::new(data_type, Shape::new(vec![2.into(), rows.clone().into(), columns])),
                vec![1, 2],
            ),
            Vec::new(),
            vec![narrow_matrix],
            None,
        )?[0];
        let broadcast_like = builder.add_instruction(
            BroadcastLikeOperation::new(vec![0, 1]),
            Vec::new(),
            vec![narrow_column, matrix],
            None,
        )?[0];
        let two = builder.add_constant(Constant::Dimension(DimensionValue::constant(2)?));
        let dynamic_broadcast = builder.add_instruction(
            DynamicBroadcastOperation::new(vec![1, 0]),
            Vec::new(),
            vec![narrow_column, two, extent],
            None,
        )?[0];
        let outputs = vec![
            convert(&mut builder, broadcast, DataType::F64)?,
            convert(&mut builder, broadcast_like, DataType::F64)?,
            convert(&mut builder, dynamic_broadcast, DataType::F64)?,
        ];
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(outputs, vec![Placeholder; 3], vec![Placeholder; 3])?;
        assert_eq!(
            execute_mixed_program(
                client,
                &program,
                &[
                    MixedValue::Array(vec![1., -2., 9., 0.5, 7.5, 9., 9., 9., 9., 9., 9., 9.], vec![4, 3]),
                    MixedValue::Array(vec![-1.5, 3., 9., 9.], vec![4, 1]),
                    MixedValue::Dimension(2),
                ],
                &[2, 2, 2],
                None,
            )?,
            vec![
                MixedValue::Array(vec![1., -2., 0.5, 7.5, 1., -2., 0.5, 7.5], vec![2, 2, 2]),
                MixedValue::Array(vec![-1.5, -1.5, 3., 3.], vec![2, 2]),
                MixedValue::Array(vec![-1.5, 3., -1.5, 3.], vec![2, 2]),
                MixedValue::Dimension(2),
                MixedValue::Dimension(2),
                MixedValue::Dimension(2),
                MixedValue::Dimension(2),
                MixedValue::Dimension(2),
            ],
        );
        Ok(())
    }

    #[test]
    fn test_broadcast_changes_explicit_sharding() -> Result<(), Error> {
        let explicit_mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit)?])?;
        let replicated = test_vector_type(4).with_sharding(Sharding::replicated(explicit_mesh.clone(), 1))?;
        let explicitly_sharded = test_vector_type(4)
            .with_sharding(Sharding::new(explicit_mesh.clone(), vec![ShardingDimension::sharded(["x"])])?)?;
        assert!(broadcast_changes_explicit_sharding(&test_vector_type(4), &replicated, &[0])?);
        assert!(broadcast_changes_explicit_sharding(&replicated, &explicitly_sharded, &[0])?);
        assert!(!broadcast_changes_explicit_sharding(&explicitly_sharded, &explicitly_sharded, &[0])?);
        assert!(!broadcast_changes_explicit_sharding(&explicitly_sharded, &test_vector_type(4), &[0])?);

        // Any change of mesh over an explicit axis requires a constraint.
        let other_mesh = LogicalMesh::new(vec![MeshAxis::new("y", 2, MeshAxisType::Explicit)?])?;
        let other_mesh_replicated = test_vector_type(4).with_sharding(Sharding::replicated(other_mesh, 1))?;
        assert!(broadcast_changes_explicit_sharding(&replicated, &other_mesh_replicated, &[0])?);

        // Manual placements are not explicit placements.
        let manual_mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Manual)?])?;
        let manually_replicated = test_vector_type(4).with_sharding(Sharding::replicated(manual_mesh.clone(), 1))?;
        let manually_sharded = test_vector_type(4).with_sharding(
            Sharding::new(manual_mesh, vec![ShardingDimension::sharded(["x"])])?.with_varying_manual_axes(["x"])?,
        )?;
        assert!(!broadcast_changes_explicit_sharding(&manually_replicated, &manually_sharded, &[0])?);

        // Expanding a partitioned singleton and changing explicit reduction state both require constraints even when
        // the ranked sharding dimensions themselves remain unchanged.
        let singleton = test_vector_type(1)
            .with_sharding(Sharding::new(explicit_mesh.clone(), vec![ShardingDimension::sharded(["x"])])?)?;
        assert!(broadcast_changes_explicit_sharding(&singleton, &explicitly_sharded, &[0])?);
        let unreduced = test_vector_type(4)
            .with_sharding(Sharding::replicated(explicit_mesh.clone(), 1).with_unreduced_axes(["x"])?)?;
        let reduced =
            test_vector_type(4).with_sharding(Sharding::replicated(explicit_mesh, 1).with_reduced_axes(["x"])?)?;
        assert!(broadcast_changes_explicit_sharding(&unreduced, &reduced, &[0])?);

        // A mapping that does not match the input rank is a sharding error rather than a panic.
        assert!(matches!(
            broadcast_changes_explicit_sharding(&explicitly_sharded, &explicitly_sharded, &[]),
            Err(Error::Core(core_error)) if matches!(
                core_error.as_ref(),
                CoreError::Sharding(ShardingError::BroadcastAxisCountMismatch { expected: 1, actual: 0 }),
            ),
        ));
        Ok(())
    }
}
