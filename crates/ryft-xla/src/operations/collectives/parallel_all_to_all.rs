use ryft_core::macros::check_count;
use ryft_core::{
    ArrayType, CollectiveMode, Dimension, MemberOperation, Operation, ParallelAllToAllOperation, ProgramError,
};
use ryft_mlir::dialects::stable_hlo;
use ryft_mlir::{
    Block, BlockRef, Context as MlirContext, LocationRef, Operation as MlirOperation, Value as MlirValue, ValueRef,
};

use crate::operations::collectives::{
    CollectiveLoweringExtension, collapse_singleton_axis, refine_collective_result_dimensions,
};
use crate::{
    ArrayTypeLoweringExtension, Error, LowerableOperation, LoweringContext, MemberLowerableOperation,
    ProgramLoweringOperation, Type,
};

impl LowerableOperation for ParallelAllToAllOperation {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        check_count!("input", input_values, 1, ProgramError);
        check_count!("output", output_types, 1, ProgramError);

        context.validate_manual_collective(
            self.name(),
            self.axes(),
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

        lower_parallel_all_to_all(
            self,
            context,
            input_values[0],
            &input_types[0],
            &output_types[0],
            &mut context.block(),
            context.mlir_context(),
            context.location(),
        )
    }
}

impl MemberLowerableOperation<Type> for ParallelAllToAllOperation {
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
            self.axes(),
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

        check_count!("output", output_types, 1, ProgramError);
        let output_type = <&ArrayType>::try_from(&output_types[0])?;

        // The array input is followed by one explicit extent per output axis.
        check_count!("input", input_values, 1 + output_type.rank(), ProgramError);
        check_count!("input", input_types, 1 + output_type.rank(), ProgramError);

        let input_type = <&ArrayType>::try_from(&input_types[0])?;
        let input = input_values[0];
        let result =
            lower_parallel_all_to_all(self, context, input, input_type, output_type, block, mlir_context, location)?
                .remove(0);

        refine_collective_result_dimensions(result, &input_values[1..], output_type, block, mlir_context, location)
    }
}

/// Lowers one traced `parallel_all_to_all` to a channeled `stablehlo.all_to_all` over the replica groups of its named
/// mesh axes.
#[allow(clippy::too_many_arguments)]
fn lower_parallel_all_to_all<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
    operation: &ParallelAllToAllOperation,
    lowering_context: &LoweringContext<'_, '_, '_, O>,
    input_value: ValueRef<'b, 'c, 't>,
    input_array_type: &ArrayType,
    output_array_type: &ArrayType,
    block: &mut BlockRef<'b, 'c, 't>,
    mlir_context: &'c MlirContext<'t>,
    location: LocationRef<'c, 't>,
) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
    let (replica_groups, axis_size) = lowering_context.replica_groups(
        operation.axes(),
        Some(operation.axis_size()),
        operation.options().axis_index_groups(),
    )?;

    let replica_groups: Vec<&[usize]> = replica_groups.iter().map(Vec::as_slice).collect();
    let (input_value, split_axis, concatenation_axis) = match operation.options().mode() {
        CollectiveMode::Tiled => (input_value, operation.split_axis(), operation.concatenation_axis()),
        CollectiveMode::Untiled if operation.split_axis() == operation.concatenation_axis() => {
            (input_value, operation.split_axis(), operation.concatenation_axis())
        }
        CollectiveMode::Untiled => {
            let mut split_axis = operation.split_axis();
            let mut concatenation_axis = operation.concatenation_axis();
            if split_axis < concatenation_axis {
                concatenation_axis += 1;
            } else {
                split_axis += 1;
            }
            let expanded_type = input_array_type
                .with_inserted_dimension(concatenation_axis, Dimension::Static(1))
                .map_err(ProgramError::from)?;
            let expanded_type = expanded_type.lower(mlir_context, location)?;
            let broadcast_dimensions =
                (0..input_array_type.rank() + 1).filter(|&axis| axis != concatenation_axis).collect::<Vec<_>>();
            let expanded = block.append_operation(stable_hlo::broadcast(
                input_value,
                expanded_type,
                broadcast_dimensions.as_slice(),
                location,
            )?)?;
            (expanded.result(0)?.as_ref(), split_axis, concatenation_axis)
        }
    };

    let result = block.append_operation(stable_hlo::all_to_all(
        &[input_value],
        split_axis,
        axis_size,
        concatenation_axis,
        stable_hlo::ReplicaGroups::dense(replica_groups.as_slice()),
        Some(lowering_context.allocate_channel_id()),
        Some(stable_hlo::ChannelHandleType::DeviceToDevice),
        true,
        location,
    )?)?;

    let result = result.result(0)?.as_ref();
    if operation.options().mode() == CollectiveMode::Tiled || split_axis == concatenation_axis {
        return Ok(vec![result]);
    }

    Ok(vec![collapse_singleton_axis(result, output_array_type, block, mlir_context, location)?])
}

#[cfg(test)]
mod tests {
    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use ryft_core::{
        Array as CoreArray, BatchAxis, BatchAxisSpecification, CollectiveOptions, ConvertElementType, DataType,
        DimensionBounds, DimensionType, Error as CoreError, LogicalMesh, MeshAxis, MeshAxisType,
        Operation as CoreOperation, ParallelAllToAll, Reshape, Shape, ShardMapBoundary, ShardMapOptions, Sharding,
        ShardingDimension, TypeError, batch,
    };
    use ryft_mlir::Location;

    use crate::lowering::contexts::ProgramLoweringContext;
    use crate::lowering::tests::{shard_map_module, test_manual_mesh, test_vector_type};
    use crate::operations::Operation;
    use crate::operations::collectives::tests::{execute_shard_map_on_cpu, manual_lowering_context};
    use crate::operations::tests::execute_inputs_on_cpu_devices;
    use crate::tests::values_to_bytes;
    use crate::{ArrayTracer, TypeLoweringExtension};

    use super::*;

    #[test]
    fn test_parallel_all_to_all_operation_lower() -> Result<(), Error> {
        let mesh = test_manual_mesh("x", 2);
        let varying = Sharding::replicated(mesh.clone(), 2).with_varying_manual_axes(["x"])?;
        let boundary = ShardMapBoundary::new(mesh, Vec::new(), Vec::new(), Vec::new()).map_err(ProgramError::from)?;
        let operation = ParallelAllToAllOperation::new("x".to_string(), 2, 0, 1, CollectiveOptions::tiled());
        let input_type = ArrayType::new_static(DataType::F32, [4, 3]).with_sharding(varying)?;
        let output_types =
            operation.infer_output_types(std::slice::from_ref(&input_type), &[]).map_err(ProgramError::from)?;
        let context = MlirContext::new();
        let location = context.unknown_location();
        let module = context.module(location)?;
        let mut body = module.body()?;
        let input = body.append_operation(stable_hlo::iota(input_type.lower(&context, location)?, 0, location)?)?;
        let lowering_context: LoweringContext<'_, '_, '_, Operation> =
            LoweringContext::new(ProgramLoweringContext::new(), body, location.as_ref());
        let mut lowering_context: LoweringContext<'_, '_, '_, Operation> =
            lowering_context.enter_manual_region(boundary, body);

        // A tiled exchange maps onto one channeled `stablehlo.all_to_all` over the replica groups of the enclosing
        // manual axis, which divides the split extent and multiplies the concatenation extent.
        let outputs =
            operation.lower(&mut lowering_context, &[input.result(0)?.as_ref()], &[input_type], &output_types)?;
        assert_eq!(outputs.len(), 1);
        assert_eq!(
            module.to_string(),
            indoc! {r#"
                module {
                  %0 = stablehlo.iota dim = 0 : tensor<4x3xf32>
                  %1 = "stablehlo.all_to_all"(%0) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>, concat_dimension = 1 : i64, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, split_count = 2 : i64, split_dimension = 0 : i64}> {use_global_device_ids} : (tensor<4x3xf32>) -> tensor<2x6xf32>
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_parallel_all_to_all_operation_lower_revalidates_raw_bindings() -> Result<(), Error> {
        let mesh = test_manual_mesh("x", 2);
        let replicated = Sharding::replicated(mesh.clone(), 1);
        let varying = replicated.clone().with_varying_manual_axes(["x"])?;
        let unreduced = replicated.clone().with_unreduced_axes(["x"])?;
        let boundary = ShardMapBoundary::new(mesh, vec![replicated.clone()], vec![replicated.clone()], Vec::new())
            .map_err(ProgramError::from)?;
        let operation = ParallelAllToAllOperation::new("x".to_string(), 2, 0, 0, CollectiveOptions::tiled());
        for operation in [operation.clone(), operation.with_mesh(test_manual_mesh("x", 3))] {
            for sharding in [&replicated, &varying, &unreduced] {
                let input_type = test_vector_type(2).with_sharding(sharding.clone())?;
                // Record the output of the mesh-free payload, reproducing raw binding without the capability's
                // checked mesh metadata. Varying values remain a supported raw-bind path.
                let output_types = vec![input_type.clone()];
                let context = MlirContext::new();
                let location = context.unknown_location();
                let block = context.block(&[(input_type.lower(&context, location)?, location)]);
                let input = block.argument(0)?.as_ref();
                let mut lowering_context = manual_lowering_context(&context, block.as_ref(), [boundary.clone()]);
                let result = operation.lower(&mut lowering_context, &[input], &[input_type], &output_types);
                let expected = if operation.mesh().is_some() {
                    Some(ProgramError::MalformedProgram(
                        "`parallel_all_to_all` operation mesh does not match the enclosing manual axis `x` mesh"
                            .to_string(),
                    ))
                } else if sharding == &unreduced {
                    Some(ProgramError::Type(TypeError::invalid(
                        "`parallel_all_to_all` does not support unreduced inputs",
                    )))
                } else if sharding == &replicated {
                    Some(ProgramError::Type(TypeError::invalid(
                        "`parallel_all_to_all` input must vary over manual axis `x`; pass an invariant value through \
                         `parallel_vary` first so that the exchanged output is typed as varying",
                    )))
                } else {
                    None
                };
                match (result, expected) {
                    (Ok(outputs), None) => assert_eq!(outputs.len(), 1),
                    (Err(Error::Core(error)), Some(expected)) => {
                        assert_eq!(error.as_ref(), &CoreError::Program(expected));
                        // Reject the contract before allocating a channel or emitting a communication operation, so
                        // the next channel of the state is still its first one.
                        assert_eq!(lowering_context.allocate_channel_id(), 1);
                    }
                    (result, expected) => panic!("{operation}: expected {expected:?} but got {result:?}"),
                }
            }
        }
        Ok(())
    }

    #[test]
    fn test_parallel_all_to_all_operation_lower_in_parent() -> Result<(), Error> {
        let mesh = test_manual_mesh("x", 2);
        let sharding = Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x"])])?;

        // Coincident split and concatenation axes keep the local `f32[4]` shape. Each device keeps its own chunk and
        // receives the matching chunk of its peer through a channeled `stablehlo.all_to_all`.
        let module = shard_map_module::<_, ArrayType, ArrayType>(
            |_, input: ArrayTracer| input.parallel_all_to_all_tiled("x", 0, 0),
            ArrayType::new_static(DataType::F32, [8]),
            mesh,
            sharding.clone(),
            sharding,
            ShardMapOptions::new(),
        )?;
        assert_eq!(
            module,
            indoc! {r#"
                module {
                  sdy.mesh @mesh = <["x"=2]>
                  func.func @main(%arg0: tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> (tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) {
                    %0 = sdy.manual_computation(%arg0) in_shardings=[<@mesh, [{"x"}]>] out_shardings=[<@mesh, [{"x"}]>] manual_axes={"x"} (%arg1: tensor<4xf32>) {
                      %1 = "stablehlo.all_to_all"(%arg1) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>, concat_dimension = 0 : i64, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, split_count = 2 : i64, split_dimension = 0 : i64}> {use_global_device_ids} : (tensor<4xf32>) -> tensor<4xf32>
                      sdy.return %1 : tensor<4xf32>
                    } : (tensor<8xf32>) -> tensor<8xf32>
                    return %0 : tensor<8xf32>
                  }
                }
            "#},
        );

        // Shards are [1, 2, 3, 4] and [5, 6, 7, 8], and the exchange leaves device 0 with the two first halves and
        // device 1 with the two second halves, as the reference does for the items of a named batch axis.
        let expected = vec![vec![1.0f32, 2.0, 5.0, 6.0], vec![3.0, 4.0, 7.0, 8.0]];
        assert_eq!(
            batch(
                |item| item.parallel_all_to_all_tiled("x", 0, 0),
                CoreArray::matrix(2, 4, vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])?,
                BatchAxis::new(0),
                BatchAxis::new(0),
                BatchAxisSpecification::named("x"),
            ),
            Ok(CoreArray::matrix(2, 4, expected.concat())?),
        );
        let outputs =
            execute_inputs_on_cpu_devices::<2>(module, &[(&[4], [&[1.0, 2.0, 3.0, 4.0], &[5.0, 6.0, 7.0, 8.0]])]);
        assert_eq!(outputs, expected);
        Ok(())
    }

    #[test]
    fn test_parallel_all_to_all_operation_lower_in_parent_untiled_exchanges_rank() -> Result<(), Error> {
        let mesh = test_manual_mesh("x", 2);
        let columns =
            Sharding::new(mesh.clone(), vec![ShardingDimension::replicated(), ShardingDimension::sharded(["x"])])?;
        let rows =
            Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x"]), ShardingDimension::replicated()])?;
        let exchange = |input: ArrayTracer| input.parallel_all_to_all("x", 0, 1);

        // Removing split axis 0 puts the stacked participant axis at output axis 1, which the untiled lowering
        // expresses as a native exchange between an inserted and a removed singleton axis. The inverse exchanges axis 1
        // back into output axis 0.
        let exchanged = shard_map_module::<_, ArrayType, ArrayType>(
            |_, input: ArrayTracer| exchange(input),
            ArrayType::new_static(DataType::F32, [2, 6]),
            mesh.clone(),
            columns.clone(),
            rows,
            ShardMapOptions::new(),
        )?;
        let recovered = shard_map_module::<_, ArrayType, ArrayType>(
            |_, input: ArrayTracer| exchange(input)?.parallel_all_to_all("x", 1, 0),
            ArrayType::new_static(DataType::F32, [2, 6]),
            mesh,
            columns.clone(),
            columns,
            ShardMapOptions::new(),
        )?;
        assert_eq!(
            recovered,
            indoc! {r#"
                module {
                  sdy.mesh @mesh = <["x"=2]>
                  func.func @main(%arg0: tensor<2x6xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}]>}) -> (tensor<2x6xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}]>}) {
                    %0 = sdy.manual_computation(%arg0) in_shardings=[<@mesh, [{}, {"x"}]>] out_shardings=[<@mesh, [{}, {"x"}]>] manual_axes={"x"} (%arg1: tensor<2x3xf32>) {
                      %1 = stablehlo.broadcast_in_dim %arg1, dims = [0, 1] : (tensor<2x3xf32>) -> tensor<2x3x1xf32>
                      %2 = "stablehlo.all_to_all"(%1) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>, concat_dimension = 2 : i64, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, split_count = 2 : i64, split_dimension = 0 : i64}> {use_global_device_ids} : (tensor<2x3x1xf32>) -> tensor<1x3x2xf32>
                      %3 = stablehlo.reshape %2 : (tensor<1x3x2xf32>) -> tensor<3x2xf32>
                      %4 = stablehlo.broadcast_in_dim %3, dims = [1, 2] : (tensor<3x2xf32>) -> tensor<1x3x2xf32>
                      %5 = "stablehlo.all_to_all"(%4) <{channel_handle = #stablehlo.channel_handle<handle = 2, type = 1>, concat_dimension = 0 : i64, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, split_count = 2 : i64, split_dimension = 2 : i64}> {use_global_device_ids} : (tensor<1x3x2xf32>) -> tensor<2x3x1xf32>
                      %6 = stablehlo.reshape %5 : (tensor<2x3x1xf32>) -> tensor<2x3xf32>
                      sdy.return %6 : tensor<2x3xf32>
                    } : (tensor<2x6xf32>) -> tensor<2x6xf32>
                    return %0 : tensor<2x6xf32>
                  }
                }
            "#},
        );

        // The local `f32[2, 3]` shards hold 1 to 6 and 10 to 15 in row-major order.
        let inputs: [&[f32]; 2] = [&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[10.0, 11.0, 12.0, 13.0, 14.0, 15.0]];
        let expected = vec![vec![1.0f32, 10.0, 2.0, 11.0, 3.0, 12.0], vec![4.0, 13.0, 5.0, 14.0, 6.0, 15.0]];
        assert_eq!(
            batch(
                |item| item.parallel_all_to_all("x", 0, 1),
                CoreArray::new(ArrayType::new_static(DataType::F32, [2, 2, 3]), values_to_bytes(&inputs.concat()))?,
                BatchAxis::new(0),
                BatchAxis::new(0),
                BatchAxisSpecification::named("x"),
            ),
            Ok(CoreArray::new(ArrayType::new_static(DataType::F32, [2, 3, 2]), values_to_bytes(&expected.concat()))?),
        );
        assert_eq!(execute_inputs_on_cpu_devices::<2>(exchanged, &[(&[2, 3], inputs)]), expected);
        assert_eq!(execute_inputs_on_cpu_devices::<2>(recovered, &[(&[2, 3], inputs)]), inputs.map(<[f32]>::to_vec));
        Ok(())
    }

    #[test]
    fn test_parallel_all_to_all_operation_lower_in_parent_over_several_and_singleton_axes() -> Result<(), Error> {
        let mesh = LogicalMesh::new(vec![
            MeshAxis::new("x", 2, MeshAxisType::Manual)?,
            MeshAxis::new("y", 2, MeshAxisType::Manual)?,
        ])?;
        let sharding =
            Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x", "y"]), ShardingDimension::replicated()])?;

        // Device `d` sits at mesh coordinates `x = d / 2` and `y = d % 2`, and element `(r, c)` of its local input
        // holds `100·d + 10·r + c`. Several axes combine into one axis whose first axis is major, so a tiled exchange
        // over `["x", "y"]` gives device `d` row `d` of every device in device order, whereas one over `["y", "x"]`
        // pairs devices 1 and 2 in the opposite order. An untiled exchange over `y` alone stays within each pair of
        // devices that share their `x` coordinate.
        let cases = [
            (
                vec!["x", "y"],
                CollectiveOptions::tiled(),
                [4, 2],
                [
                    [0.0f32, 1.0, 100.0, 101.0, 200.0, 201.0, 300.0, 301.0],
                    [10.0, 11.0, 110.0, 111.0, 210.0, 211.0, 310.0, 311.0],
                    [20.0, 21.0, 120.0, 121.0, 220.0, 221.0, 320.0, 321.0],
                    [30.0, 31.0, 130.0, 131.0, 230.0, 231.0, 330.0, 331.0],
                ]
                .map(|values| values.to_vec()),
            ),
            (
                vec!["y", "x"],
                CollectiveOptions::tiled(),
                [4, 2],
                [
                    [0.0f32, 1.0, 200.0, 201.0, 100.0, 101.0, 300.0, 301.0],
                    [20.0, 21.0, 220.0, 221.0, 120.0, 121.0, 320.0, 321.0],
                    [10.0, 11.0, 210.0, 211.0, 110.0, 111.0, 310.0, 311.0],
                    [30.0, 31.0, 230.0, 231.0, 130.0, 131.0, 330.0, 331.0],
                ]
                .map(|values| values.to_vec()),
            ),
            (
                vec!["y"],
                CollectiveOptions::default(),
                [2, 2],
                [
                    [0.0f32, 100.0, 1.0, 101.0],
                    [10.0, 110.0, 11.0, 111.0],
                    [200.0, 300.0, 201.0, 301.0],
                    [210.0, 310.0, 211.0, 311.0],
                ]
                .map(|values| values.to_vec()),
            ),
        ];
        for (axes, options, local_shape, expected) in cases {
            let module = shard_map_module::<_, ArrayType, ArrayType>(
                move |_, input: ArrayTracer| {
                    let axes = axes.into_iter().map(String::from).collect::<Vec<_>>();
                    input.parallel_all_to_all_with_options(axes, 0, 1, options)
                },
                ArrayType::new_static(DataType::F32, [4 * local_shape[0], local_shape[1]]),
                mesh.clone(),
                sharding.clone(),
                sharding.clone(),
                ShardMapOptions::new(),
            )?;
            let inputs = (0..4)
                .map(|device| {
                    (0..local_shape[0] * local_shape[1])
                        .map(|element| (100 * device + 10 * (element / 2) + element % 2) as f32)
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>();
            let local_shape = local_shape.map(|extent| extent as u64);
            let inputs = [&inputs[0][..], &inputs[1][..], &inputs[2][..], &inputs[3][..]];
            assert_eq!(execute_inputs_on_cpu_devices::<4>(module, &[(&local_shape, inputs)]), expected);
        }

        // An axis of size one exchanges with itself, so an untiled exchange only moves the singleton split axis.
        let mesh = test_manual_mesh("x", 1);
        let sharding =
            Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x"]), ShardingDimension::replicated()])?;
        let module = shard_map_module::<_, ArrayType, ArrayType>(
            |_, input: ArrayTracer| input.parallel_all_to_all("x", 0, 1),
            ArrayType::new_static(DataType::F32, [1, 2]),
            mesh,
            sharding.clone(),
            Sharding::new(
                sharding.mesh().clone(),
                vec![ShardingDimension::replicated(), ShardingDimension::sharded(["x"])],
            )?,
            ShardMapOptions::new(),
        )?;
        assert_eq!(execute_inputs_on_cpu_devices::<1>(module, &[(&[1, 2], [&[1.0, 2.0]])]), vec![vec![1.0, 2.0]]);
        Ok(())
    }

    #[test]
    fn test_parallel_all_to_all_operation_lower_in_parent_two_bit_integers() -> Result<(), Error> {
        // The pinned JAX aborts the CPU compiler of XLA (`ir_array.cc`, `bit_offset != nullptr`) when it exchanges
        // `uint2` or `int2` program arguments, so the exchanges that Ryft stages are checked against the reference,
        // including negative `i2` values and an odd number of elements per device.
        let mesh = test_manual_mesh("x", 2);
        let vector = Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x"])])?;
        let rows = Sharding::new(mesh, vec![ShardingDimension::sharded(["x"]), ShardingDimension::replicated()])?;
        for (data_type, values) in [
            (DataType::U2, vec![0i8, 1, 2, 3, 3, 2, 1, 0, 2, 0, 3, 1]),
            (DataType::I2, vec![-2i8, -1, 0, 1, 1, 0, -1, -2, 0, -2, 1, -1]),
        ] {
            let input = CoreArray::vector(values)?.convert_element_type(data_type)?;
            for (shape, sharding, tiled) in
                [(vec![12], &vector, true), (vec![4, 3], &rows, true), (vec![4, 3], &rows, false)]
            {
                let global_input = input.reshape(Shape::new(shape.iter().copied().map(Dimension::Static).collect()))?;
                let items_shape = [2, shape[0] / 2].into_iter().chain(shape[1..].iter().copied());
                let items = input.reshape(Shape::new(items_shape.map(Dimension::Static).collect()))?;
                let reference = batch(
                    |item| {
                        if tiled {
                            item.parallel_all_to_all_tiled("x", 0, 0)
                        } else {
                            item.parallel_all_to_all("x", 0, 1)
                        }
                    },
                    items,
                    BatchAxis::new(0),
                    BatchAxis::new(0),
                    BatchAxisSpecification::named("x"),
                )?;
                let output = execute_shard_map_on_cpu(
                    |x| if tiled { x.parallel_all_to_all_tiled("x", 0, 0) } else { x.parallel_all_to_all("x", 0, 1) },
                    &global_input,
                    sharding,
                    sharding,
                )?;
                assert_eq!(output.logical_bytes(), reference.logical_bytes());
            }
        }
        Ok(())
    }

    #[test]
    fn test_parallel_all_to_all_operation_lower_in_parent_revalidates_dynamic_raw_bindings() -> Result<(), Error> {
        let mesh = test_manual_mesh("x", 2);
        let replicated = Sharding::replicated(mesh.clone(), 1);
        let varying = replicated.clone().with_varying_manual_axes(["x"])?;
        let unreduced = replicated.clone().with_unreduced_axes(["x"])?;
        let boundary = ShardMapBoundary::new(mesh, vec![replicated.clone()], vec![replicated.clone()], Vec::new())
            .map_err(ProgramError::from)?;
        let extent = DimensionType::new("items", DimensionBounds::new(0, Some(9))?);
        let operation = ParallelAllToAllOperation::new("x".to_string(), 2, 0, 0, CollectiveOptions::tiled());
        for sharding in [&replicated, &varying, &unreduced] {
            let input_type = ArrayType::new(DataType::F32, Shape::new(vec![extent.dimension().clone()]))
                .with_sharding(sharding.clone())?;
            let input_types = vec![input_type.into(), extent.clone().into()];
            let output_types = operation.infer_parent_output_types(&input_types, &[]).map_err(ProgramError::from)?;
            let context = MlirContext::new();
            let location = context.unknown_location();
            let mlir_types = input_types
                .iter()
                .map(|r#type| Ok((r#type.lower(&context, location)?, location)))
                .collect::<Result<Vec<_>, Error>>()?;
            let block = context.block(&mlir_types);
            let inputs = (0..input_types.len())
                .map(|index| Ok(block.argument(index)?.as_ref()))
                .collect::<Result<Vec<_>, Error>>()?;
            let lowering_context = ProgramLoweringContext::new();
            let lowering_context: LoweringContext<'_, '_, '_, Operation> =
                LoweringContext::new(lowering_context.clone(), block.as_ref(), location.as_ref());
            let mut lowering_context: LoweringContext<'_, '_, '_, Operation> =
                lowering_context.enter_manual_region(boundary.clone(), block.as_ref());
            let result = operation.lower_in_parent(&mut lowering_context, &inputs, &input_types, &output_types);
            let expected = if sharding == &unreduced {
                Some(ProgramError::Type(TypeError::invalid("`parallel_all_to_all` does not support unreduced inputs")))
            } else if sharding == &replicated {
                Some(ProgramError::Type(TypeError::invalid(
                    "`parallel_all_to_all` input must vary over manual axis `x`; pass an invariant value through \
                     `parallel_vary` first so that the exchanged output is typed as varying",
                )))
            } else {
                None
            };
            match (result, expected) {
                (Ok(outputs), None) => assert_eq!(outputs.len(), 1),
                (Err(Error::Core(error)), Some(expected)) => {
                    assert_eq!(error.as_ref(), &CoreError::Program(expected));
                    // Rejection happens before a channel is allocated, so the next channel is still the first one.
                    assert_eq!(lowering_context.allocate_channel_id(), 1);
                }
                (result, expected) => panic!("{sharding}: expected {expected:?} but got {result:?}"),
            }
        }
        Ok(())
    }

    #[test]
    fn test_lower_parallel_all_to_all() -> Result<(), Error> {
        let mesh = test_manual_mesh("x", 2);
        let varying = Sharding::replicated(mesh.clone(), 2).with_varying_manual_axes(["x"])?;
        let boundary = ShardMapBoundary::new(mesh, Vec::new(), Vec::new(), Vec::new()).map_err(ProgramError::from)?;
        let input_type = ArrayType::new_static(DataType::F32, [2, 3]).with_sharding(varying)?;

        // An untiled exchange whose axes coincide preserves the shape, so it maps directly onto the native exchange.
        // One whose axes differ moves the participant axis through singleton axes that the native exchange splits and
        // concatenates (refer to `test_parallel_all_to_all_operation_lower_in_parent_untiled_exchanges_rank`).
        let operation = ParallelAllToAllOperation::new("x".to_string(), 2, 0, 0, CollectiveOptions::default());
        let output_type = operation
            .infer_output_types(std::slice::from_ref(&input_type), &[])
            .map_err(ProgramError::from)?
            .remove(0);
        let context = MlirContext::new();
        let location = context.unknown_location();
        let module = context.module(location)?;
        let mut body = module.body()?;
        let input = body.append_operation(stable_hlo::iota(input_type.lower(&context, location)?, 0, location)?)?;
        let lowering_context: LoweringContext<'_, '_, '_, Operation> =
            LoweringContext::new(ProgramLoweringContext::new(), body, location.as_ref());
        let lowering_context: LoweringContext<'_, '_, '_, Operation> =
            lowering_context.enter_manual_region(boundary, body);
        let outputs = lower_parallel_all_to_all(
            &operation,
            &lowering_context,
            input.result(0)?.as_ref(),
            &input_type,
            &output_type,
            &mut body,
            &context,
            location.as_ref(),
        )?;
        assert_eq!(outputs.len(), 1);
        assert_eq!(
            module.to_string(),
            indoc! {r#"
                module {
                  %0 = stablehlo.iota dim = 0 : tensor<2x3xf32>
                  %1 = "stablehlo.all_to_all"(%0) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>, concat_dimension = 0 : i64, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, split_count = 2 : i64, split_dimension = 0 : i64}> {use_global_device_ids} : (tensor<2x3xf32>) -> tensor<2x3xf32>
                }
            "#},
        );
        Ok(())
    }
}
