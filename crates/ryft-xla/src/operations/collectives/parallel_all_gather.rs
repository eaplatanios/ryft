use ryft_core::macros::check_count;
use ryft_core::{
    ArrayType, CollectiveMode, DataType, Dimension, MemberOperation, Operation, ParallelAllGatherOperation, Shape,
};
use ryft_mlir::dialects::stable_hlo;
use ryft_mlir::{
    Block, BlockRef, Context as MlirContext, LocationRef, Operation as MlirOperation, Value as MlirValue, ValueRef,
};

use crate::operations::collectives::{CollectiveLoweringExtension, refine_collective_result_dimensions};
use crate::{
    ArrayTypeLoweringExtension, Error, LowerableOperation, LoweringContext, MemberLowerableOperation,
    ProgramLoweringOperation, Type,
};

impl LowerableOperation for ParallelAllGatherOperation {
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

        lower_parallel_all_gather(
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

impl MemberLowerableOperation<Type> for ParallelAllGatherOperation {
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
            lower_parallel_all_gather(self, context, input, input_type, output_type, block, mlir_context, location)?
                .remove(0);

        refine_collective_result_dimensions(result, &input_values[1..], output_type, block, mlir_context, location)
    }
}

/// Lowers one traced `parallel_all_gather` to a channeled `stablehlo.all_gather` over the replica groups of its named
/// mesh axes. An untiled gather first inserts the unit participant axis, so that StableHLO gathers along it in tiled
/// mode. A tiled gather along an axis of static extent zero moves no elements and returns its input, whose type is the
/// output type, because StableHLO rejects such a gather. Two-bit integers travel in an eight-bit carrier and narrow
/// back exactly, because the CPU all-gather of XLA drops the elements of every other participant for them (e.g., the
/// tiled gather of `[0, 1]` and `[2, 3]` over two devices gave `[0, 1, 0, 0]`).
fn lower_parallel_all_gather<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
    operation: &ParallelAllGatherOperation,
    lowering_context: &LoweringContext<'_, '_, '_, O>,
    input_value: ValueRef<'b, 'c, 't>,
    input_array_type: &ArrayType,
    output_array_type: &ArrayType,
    block: &mut BlockRef<'b, 'c, 't>,
    mlir_context: &'c MlirContext<'t>,
    location: LocationRef<'c, 't>,
) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
    let (replica_groups, _) = lowering_context.replica_groups(
        operation.axes(),
        Some(operation.axis_size()),
        operation.options().axis_index_groups(),
    )?;

    let concatenation_axis = operation.concatenation_axis();
    let mode = operation.options().mode();
    if mode == CollectiveMode::Tiled
        && input_array_type.shape().dimensions().get(concatenation_axis) == Some(&Dimension::Static(0))
    {
        return Ok(vec![input_value]);
    }

    let replica_groups: Vec<&[usize]> = replica_groups.iter().map(Vec::as_slice).collect();
    let data_type = output_array_type.data_type();
    let carrier_data_type = match data_type {
        DataType::I2 => DataType::I8,
        DataType::U2 => DataType::U8,
        data_type => data_type,
    };

    let input_value = if carrier_data_type == data_type {
        input_value
    } else {
        let carrier_type = input_array_type.clone().with_data_type(carrier_data_type).lower(mlir_context, location)?;
        block
            .append_operation(stable_hlo::convert(input_value, carrier_type, location)?)?
            .result(0)?
            .as_ref()
    };

    let carrier_output_type = output_array_type.clone().with_data_type(carrier_data_type);
    let input_value = match mode {
        CollectiveMode::Untiled => {
            let mut dimensions = carrier_output_type.shape().dimensions().to_vec();
            dimensions[concatenation_axis] = Dimension::Static(1);
            let input_type =
                carrier_output_type.clone().with_shape(Shape::new(dimensions)).lower(mlir_context, location)?;
            let broadcast_dimensions =
                (0..carrier_output_type.rank()).filter(|&axis| axis != concatenation_axis).collect::<Vec<_>>();
            let broadcast = block.append_operation(stable_hlo::broadcast(
                input_value,
                input_type,
                broadcast_dimensions.as_slice(),
                location,
            )?)?;
            broadcast.result(0)?.as_ref()
        }
        CollectiveMode::Tiled => input_value,
    };

    let result = block.append_operation(stable_hlo::all_gather(
        &[input_value],
        concatenation_axis,
        stable_hlo::ReplicaGroups::dense(replica_groups.as_slice()),
        Some(lowering_context.allocate_channel_id()),
        Some(stable_hlo::ChannelHandleType::DeviceToDevice),
        true,
        &[carrier_output_type.lower(mlir_context, location)?],
        location,
    )?)?;

    let result = result.result(0)?.as_ref();
    if carrier_data_type == data_type {
        return Ok(vec![result]);
    }

    let output_type = output_array_type.lower(mlir_context, location)?;
    Ok(vec![block.append_operation(stable_hlo::convert(result, output_type, location)?)?.result(0)?.as_ref()])
}

#[cfg(test)]
mod tests {
    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use ryft_core::{
        Array as CoreArray, CollectiveOptions, Device, DeviceMesh, Differentiate, DimensionBounds, DimensionType,
        LogicalMesh, MeshAxis, MeshAxisType, Mul, ParallelAllGather, ParallelAllGatherOutputVariance, ProgramError,
        Reduce, ReductionKind, ShardMapBoundary, ShardMapOptions, Sharding, ShardingDimension, Typed, Value,
        ValueProjection, auto_axes, shard_map,
    };
    use ryft_mlir::Location;
    use ryft_pjrt::{BufferType, Program};

    use crate::lowering::contexts::ProgramLoweringContext;
    use crate::lowering::tests::{shard_map_module, static_sharded_array_type, test_manual_mesh};
    use crate::operations::assertions::ensure_assertion_handler_is_registered;
    use crate::operations::collectives::tests::execute_shard_map_on_cpu;
    use crate::operations::tests::execute_inputs_on_cpu_devices;
    use crate::tests::{cpu_client, test_compilation_options, values_from_bytes, values_to_bytes};
    use crate::{
        Array, ArrayTracer, ExecutionArguments, FromPjrt, Operation, ProgramLoweringExtension, ProgramLoweringOptions,
        Session, TracedProgram, TypeLoweringExtension, trace,
    };

    use super::*;

    #[test]
    fn test_parallel_all_gather_operation_lower() -> Result<(), Error> {
        // A tiled gather over the manual mesh axis `x` extends the local shard from `f32[2]` to the full `f32[4]`
        // concatenation on every device. Its output still varies along `x` for manual variation tracking, which
        // mirrors the VMA tracking of JAX, so it stays sharded over `x`, which gives the global `f32[8]` concatenation
        // of the gathers of all devices.
        let mesh = test_manual_mesh("x", 2);
        let sharding = Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x"])])?;
        let module = shard_map_module::<_, ArrayType, ArrayType>(
            |_, x| {
                x.parallel_all_gather_with_options(
                    "x",
                    0,
                    CollectiveOptions::tiled(),
                    ParallelAllGatherOutputVariance::Varying,
                )
            },
            ArrayType::new_static(DataType::F32, [4]),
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
                  func.func @main(%arg0: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> (tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) {
                    %0 = sdy.manual_computation(%arg0) in_shardings=[<@mesh, [{"x"}]>] out_shardings=[<@mesh, [{"x"}]>] manual_axes={"x"} (%arg1: tensor<2xf32>) {
                      %c = stablehlo.constant dense<2> : tensor<i64>
                      %c_0 = stablehlo.constant dense<2> : tensor<i64>
                      %1 = stablehlo.multiply %c, %c_0 : tensor<i64>
                      %2 = "stablehlo.all_gather"(%arg1) <{all_gather_dim = 0 : i64, channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> : (tensor<2xf32>) -> tensor<4xf32>
                      sdy.return %2 : tensor<4xf32>
                    } : (tensor<4xf32>) -> tensor<8xf32>
                    return %0 : tensor<8xf32>
                  }
                }
                "#},
        );
        assert_eq!(
            execute_inputs_on_cpu_devices(module, &[(&[2], [&[1f32, 2.0], &[3.0, 4.0]])]),
            vec![vec![1f32, 2.0, 3.0, 4.0], vec![1.0, 2.0, 3.0, 4.0]],
        );
        Ok(())
    }

    #[test]
    fn test_parallel_all_gather_operation_lower_untiled() -> Result<(), Error> {
        // An untiled gather broadcasts the local shard to a unit participant axis first, so that StableHLO gathers
        // along that axis in tiled mode.
        let mesh = test_manual_mesh("x", 2);
        let input_sharding = Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x"])])?;
        let output_sharding =
            Sharding::new(mesh.clone(), vec![ShardingDimension::replicated(), ShardingDimension::sharded(["x"])])?;
        let module = shard_map_module::<_, ArrayType, ArrayType>(
            |_, x| {
                x.parallel_all_gather_with_options(
                    "x",
                    0,
                    CollectiveOptions::default(),
                    ParallelAllGatherOutputVariance::Varying,
                )
            },
            ArrayType::new_static(DataType::F32, [4]),
            mesh,
            input_sharding,
            output_sharding,
            ShardMapOptions::new(),
        )?;
        assert_eq!(
            module,
            indoc! {r#"
                module {
                  sdy.mesh @mesh = <["x"=2]>
                  func.func @main(%arg0: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> (tensor<2x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}]>}) {
                    %0 = sdy.manual_computation(%arg0) in_shardings=[<@mesh, [{"x"}]>] out_shardings=[<@mesh, [{}, {"x"}]>] manual_axes={"x"} (%arg1: tensor<2xf32>) {
                      %1 = stablehlo.broadcast_in_dim %arg1, dims = [1] : (tensor<2xf32>) -> tensor<1x2xf32>
                      %2 = "stablehlo.all_gather"(%1) <{all_gather_dim = 0 : i64, channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> : (tensor<1x2xf32>) -> tensor<2x2xf32>
                      sdy.return %2 : tensor<2x2xf32>
                    } : (tensor<4xf32>) -> tensor<2x4xf32>
                    return %0 : tensor<2x4xf32>
                  }
                }
                "#},
        );
        assert_eq!(
            execute_inputs_on_cpu_devices(module, &[(&[2], [&[1f32, 2.0], &[3.0, 4.0]])]),
            vec![vec![1f32, 2.0, 3.0, 4.0], vec![1.0, 2.0, 3.0, 4.0]],
        );
        Ok(())
    }

    #[test]
    fn test_parallel_all_gather_operation_lower_grouped_preserves_group_order_across_mesh_coordinates()
    -> Result<(), Error> {
        // The groups `[[0, 2], [3, 1]]` along `x` repeat for each coordinate along the auto axis `y`, and each keeps
        // its member order, which decides the order of the gathered chunks.
        let mesh = LogicalMesh::new(vec![
            MeshAxis::new("x", 4, MeshAxisType::Manual)?,
            MeshAxis::new("y", 2, MeshAxisType::Auto)?,
        ])?;
        let sharding = Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x"])])?;
        let module = shard_map_module::<_, ArrayType, ArrayType>(
            |_, x| {
                x.parallel_all_gather_with_options(
                    "x",
                    0,
                    CollectiveOptions::tiled().with_axis_index_groups(vec![vec![0, 2], vec![3, 1]]),
                    ParallelAllGatherOutputVariance::Varying,
                )
            },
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
                  sdy.mesh @mesh = <["x"=4, "y"=2]>
                  func.func @main(%arg0: tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> (tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x", ?}]>}) {
                    %0 = sdy.manual_computation(%arg0) in_shardings=[<@mesh, [{"x", ?}]>] out_shardings=[<@mesh, [{"x", ?}]>] manual_axes={"x"} (%arg1: tensor<2xf32>) {
                      %c = stablehlo.constant dense<2> : tensor<i64>
                      %c_0 = stablehlo.constant dense<2> : tensor<i64>
                      %1 = stablehlo.multiply %c, %c_0 : tensor<i64>
                      %2 = "stablehlo.all_gather"(%arg1) <{all_gather_dim = 0 : i64, channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>, replica_groups = dense<[[0, 4], [6, 2], [1, 5], [7, 3]]> : tensor<4x2xi64>, use_global_device_ids}> : (tensor<2xf32>) -> tensor<4xf32>
                      sdy.return %2 : tensor<4xf32>
                    } : (tensor<8xf32>) -> tensor<16xf32>
                    return %0 : tensor<16xf32>
                  }
                }
                "#},
        );
        Ok(())
    }

    #[test]
    fn test_parallel_all_gather_operation_lower_two_bit_integers() -> Result<(), Error> {
        // The CPU all-gather of XLA dropped the elements of the other device for two-bit integers (e.g., `[0, 1, 0, 0]`
        // for the shards `[0, 1]` and `[2, 3]`), so they travel in an eight-bit carrier.
        let mesh = test_manual_mesh("x", 2);
        let sharding = Sharding::new(mesh, vec![ShardingDimension::sharded(["x"])])?;
        let gather = |x: ArrayTracer| {
            x.parallel_all_gather_with_options(
                "x",
                0,
                CollectiveOptions::tiled(),
                ParallelAllGatherOutputVariance::Varying,
            )
        };
        for (data_type, bytes) in [(DataType::U2, [0u8, 1, 2, 3]), (DataType::I2, [2, 3, 0, 1])] {
            let input = CoreArray::from_logical_bytes(ArrayType::new_static(data_type, [4]), &bytes)?;
            let output = execute_shard_map_on_cpu(gather, &input, &sharding, &sharding)?;
            assert_eq!(output.r#type().into_owned(), static_sharded_array_type(data_type, &[8], sharding.clone()));
            assert_eq!(output.logical_bytes(), [bytes, bytes].concat());
        }
        Ok(())
    }

    #[test]
    fn test_parallel_all_gather_operation_lower_zero_extent() -> Result<(), Error> {
        // StableHLO rejects a gather along an axis of extent zero, which gathers no elements, so the empty input is the
        // output. An untiled gather inserts a participant axis, whose extent is not zero, and gathers natively.
        let mesh = test_manual_mesh("x", 2);
        let input_sharding =
            Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x"]), ShardingDimension::replicated()])?;
        let input = CoreArray::from_logical_bytes(ArrayType::new_static(DataType::F32, [2, 0]), &[])?;
        let output = execute_shard_map_on_cpu(
            |x| {
                x.parallel_all_gather_with_options(
                    "x",
                    1,
                    CollectiveOptions::tiled(),
                    ParallelAllGatherOutputVariance::Varying,
                )
            },
            &input,
            &input_sharding,
            &input_sharding,
        )?;
        assert_eq!(output.r#type().into_owned(), static_sharded_array_type(DataType::F32, &[2, 0], input_sharding));
        let output_sharding = Sharding::new(
            mesh.clone(),
            vec![ShardingDimension::sharded(["x"]), ShardingDimension::replicated(), ShardingDimension::replicated()],
        )?;
        let output = execute_shard_map_on_cpu(
            |x| {
                x.parallel_all_gather_with_options(
                    "x",
                    1,
                    CollectiveOptions::default(),
                    ParallelAllGatherOutputVariance::Varying,
                )
            },
            &input,
            &Sharding::new(mesh, vec![ShardingDimension::sharded(["x"]), ShardingDimension::replicated()])?,
            &output_sharding,
        )?;
        assert_eq!(output.r#type().into_owned(), static_sharded_array_type(DataType::F32, &[2, 2, 0], output_sharding));
        Ok(())
    }

    #[test]
    fn test_parallel_all_gather_operation_lower_executes_invariant_gradient_on_cpu() -> Result<(), Error> {
        let client = cpu_client(4);
        let session = Session::builder().client(client).build()?;
        let devices = client.addressable_devices()?;
        let mesh = test_manual_mesh("x", 4);
        let device_mesh =
            DeviceMesh::new(mesh.clone(), devices.iter().map(Device::from_pjrt).collect::<Result<_, _>>()?)?;
        let replicated = Sharding::replicated(mesh.clone(), 0);
        let sharded = Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x"])])?;

        // The gradient of `sum(g * g)`, where `g` is the invariant all-gather of `x`, is `2 * x`. Linearizing the
        // all-gather keeps its gathered extent as a first-class dimension residual, which crosses the boundary between
        // the primal and the tangent `shard_map`s. `trace` takes an infallible function, so failures inside it unwrap.
        let traced: TracedProgram<ArrayType, Vec<ArrayType>> = trace(
            {
                let replicated = replicated.clone();
                let sharded = sharded.clone();
                move |x: ArrayTracer| {
                    let (value, gradient) = x
                        .clone()
                        .into_value()
                        .domain()
                        .differentiate_at(x.into_value())
                        .value_and_gradient(|x| {
                            let x = ValueProjection::<ArrayType>::into_projected(x)?;
                            Ok(shard_map(
                                |local_x: ArrayTracer| {
                                    let gathered = local_x.parallel_all_gather_with_options(
                                        "x",
                                        0,
                                        CollectiveOptions::tiled(),
                                        ParallelAllGatherOutputVariance::Invariant,
                                    )?;
                                    gathered.mul(&gathered)?.reduce(&[0], ReductionKind::Sum)
                                },
                                x,
                                mesh.clone(),
                                sharded.clone(),
                                replicated.clone(),
                                ShardMapOptions::new(),
                            )?
                            .into_value())
                        })
                        .unwrap();
                    vec![
                        ValueProjection::<ArrayType>::into_projected(value).unwrap(),
                        ValueProjection::<ArrayType>::into_projected(gradient).unwrap(),
                    ]
                }
            },
            ArrayType::new_static(DataType::F32, [4]).with_sharding(sharded.clone())?,
        )?;
        let program = traced.to_rendered_mlir(
            "main",
            &ProgramLoweringOptions::new()
                .with_input_shardings(vec![sharded.clone()])
                .with_output_shardings(vec![replicated, sharded.clone()]),
        )?;
        // Recovering the dimension residual in the tangent body checks its bounds with a runtime assertion.
        ensure_assertion_handler_is_registered(client)?;
        let executable = client
            .compile(&Program::Mlir { bytecode: program.into_bytes() }, &test_compilation_options(client, Some(4)))?;
        let inputs = [1.0f32, 2.0, 3.0, 4.0];
        let buffers = devices
            .iter()
            .zip(inputs)
            .map(|(device, input)| {
                client.buffer(values_to_bytes(&[input]).as_slice(), BufferType::F32, [1], None, device.clone(), None)
            })
            .collect::<Result<_, _>>()?;
        let input = Array::from_addressable_buffers(
            &session,
            static_sharded_array_type(DataType::F32, &[4], sharded),
            device_mesh,
            None,
            buffers,
        )?;
        let device_ids =
            executable.addressable_devices()?.iter().map(|device| device.id()).collect::<Result<Vec<_>, _>>()?;
        let arguments = ExecutionArguments::from_arrays(vec![input], &device_ids)?;
        let outputs = executable
            .execute(arguments.as_execution_device_inputs(), Vec::new(), 0, None, Some(file!()), None, None, &[])?
            .block_until_ready()?;
        assert_eq!(outputs.len(), 4);
        for (output, input) in outputs.into_iter().zip(inputs) {
            let values = output
                .outputs
                .iter()
                .map(|buffer| Ok(values_from_bytes::<f32>(&buffer.copy_to_host(None)?.r#await()?)[0]))
                .collect::<Result<Vec<_>, Error>>()?;
            assert_eq!(values, vec![30.0, 2.0 * input]);
        }
        Ok(())
    }

    #[test]
    fn test_parallel_all_gather_operation_lower_accepts_free_axes_retyped_by_auto_axes() -> Result<(), Error> {
        // Inside a `shard_map` over `x`, `auto_axes` retypes only the free axis `y`, so the gather over `x` that it
        // stages records the retyped mesh while its binder records the mesh with `y` explicit. Both meshes make the
        // same axes manual, so the gather lowers with the replica groups of the binder.
        let mesh = LogicalMesh::new(vec![
            MeshAxis::new("x", 2, MeshAxisType::Manual)?,
            MeshAxis::new("y", 2, MeshAxisType::Explicit)?,
        ])?;
        let input_type = ArrayType::new_static(DataType::F32, [4, 2]);
        let input_sharding =
            Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x"]), ShardingDimension::sharded(["y"])])?;

        let gathered_local_sharding = Sharding::new(
            mesh.clone(),
            vec![ShardingDimension::replicated(), ShardingDimension::replicated(), ShardingDimension::sharded(["y"])],
        )?;
        let gathered_sharding = Sharding::new(
            mesh.clone(),
            vec![ShardingDimension::sharded(["x"]), ShardingDimension::replicated(), ShardingDimension::sharded(["y"])],
        )?;
        let module = shard_map_module::<_, ArrayType, ArrayType>(
            |_, input| {
                Ok(auto_axes(
                    |input: ArrayTracer| input.parallel_all_gather("x", 0),
                    input,
                    Some(&["y"]),
                    gathered_local_sharding,
                )?)
            },
            input_type,
            mesh,
            input_sharding,
            gathered_sharding,
            ShardMapOptions::new(),
        )?;
        assert_eq!(
            module,
            indoc! {r#"
                module {
                  sdy.mesh @mesh = <["x"=2, "y"=2]>
                  func.func @main(%arg0: tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>}) -> (tensor<4x2x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}, {"y"}]>}) {
                    %0 = sdy.manual_computation(%arg0) in_shardings=[<@mesh, [{"x"}, {"y", ?}]>] out_shardings=[<@mesh, [{"x"}, {}, {"y", ?}]>] manual_axes={"x"} (%arg1: tensor<2x2xf32>) {
                      %1 = sdy.sharding_constraint %arg1 <@mesh, [{?}, {?}]> : tensor<2x2xf32>
                      %2 = stablehlo.broadcast_in_dim %1, dims = [1, 2] : (tensor<2x2xf32>) -> tensor<1x2x2xf32>
                      %3 = "stablehlo.all_gather"(%2) <{all_gather_dim = 0 : i64, channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>, replica_groups = dense<[[0, 2], [1, 3]]> : tensor<2x2xi64>, use_global_device_ids}> : (tensor<1x2x2xf32>) -> tensor<2x2x2xf32>
                      %4 = sdy.sharding_constraint %3 <@mesh, [{}, {}, {"y"}]> : tensor<2x2x2xf32>
                      sdy.return %4 : tensor<2x2x2xf32>
                    } : (tensor<4x2xf32>) -> tensor<4x2x2xf32>
                    return %0 : tensor<4x2x2xf32>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_parallel_all_gather_operation_lower_in_parent() -> Result<(), Error> {
        // In the array IR family, the output extents arrive as dimension inputs, one per output axis, and the dynamic
        // gathered extent refines the native result.
        let mesh = test_manual_mesh("x", 2);
        let varying = Sharding::replicated(mesh.clone(), 1).with_varying_manual_axes(["x"])?;
        let boundary = ShardMapBoundary::new(mesh.clone(), vec![varying.clone()], vec![varying.clone()], Vec::new())
            .map_err(ProgramError::from)?;
        let items = DimensionType::new("items", DimensionBounds::new(0, Some(5))?);
        let gathered = DimensionType::new("gathered", DimensionBounds::new(0, Some(9))?);
        let operation = ParallelAllGatherOperation::new(
            "x".to_string(),
            2,
            0,
            CollectiveOptions::tiled(),
            ParallelAllGatherOutputVariance::Varying,
        );
        let input_type =
            ArrayType::new(DataType::F32, Shape::new(vec![items.dimension().clone()])).with_sharding(varying)?;
        let input_types = vec![Type::from(input_type), Type::from(gathered)];
        let output_types = operation.clone().with_mesh(mesh).infer_parent_output_types(&input_types, &[])?;
        let context = MlirContext::new();
        let location = context.unknown_location();
        let argument_types = input_types
            .iter()
            .map(|r#type| Ok((r#type.lower(&context, location)?, location)))
            .collect::<Result<Vec<_>, Error>>()?;
        let block = context.block(&argument_types);
        let inputs = (0..input_types.len())
            .map(|index| Ok(block.argument(index)?.as_ref()))
            .collect::<Result<Vec<_>, Error>>()?;
        let lowering_context: LoweringContext<'_, '_, '_, Operation> =
            LoweringContext::new(ProgramLoweringContext::new(), block.as_ref(), location.as_ref());
        let mut lowering_context: LoweringContext<'_, '_, '_, Operation> =
            lowering_context.enter_manual_region(boundary, block.as_ref());
        let outputs = operation.lower_in_parent(&mut lowering_context, &inputs, &input_types, &output_types)?;
        let operations = block.operations()?.collect::<Result<Vec<_>, _>>()?;
        assert_eq!(outputs, vec![operations[operations.len() - 1].result(0)?.as_ref()]);
        assert_eq!(
            operations.iter().map(ToString::to_string).collect::<Vec<_>>(),
            vec![
                "%0 = \"stablehlo.all_gather\"(<<UNKNOWN SSA VALUE>>) <{all_gather_dim = 0 : i64, channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> : (tensor<?xf32, #stablehlo.bounds<4>>) -> tensor<?xf32, #stablehlo.bounds<8>>",
                "%0 = stablehlo.convert <<UNKNOWN SSA VALUE>> : (tensor<i64>) -> tensor<i32>",
                "%0 = stablehlo.set_dimension_size <<UNKNOWN SSA VALUE>>, <<UNKNOWN SSA VALUE>>, dim = 0 : (tensor<?xf32, #stablehlo.bounds<8>>, tensor<i32>) -> tensor<?xf32, #stablehlo.bounds<8>>",
            ],
        );
        Ok(())
    }

    #[test]
    fn test_lower_parallel_all_gather() -> Result<(), Error> {
        // Two-bit integers convert to an eight-bit carrier for the gather and back. The operations are rendered outside
        // any function, so their detached inputs print as unknown SSA values.
        let mesh = test_manual_mesh("x", 2);
        let boundary = ShardMapBoundary::new(mesh, Vec::new(), Vec::new(), Vec::new()).map_err(ProgramError::from)?;
        let input_type = ArrayType::new_static(DataType::U2, [2]);
        let output_type = ArrayType::new_static(DataType::U2, [2, 2]);
        let context = MlirContext::new();
        let location = context.unknown_location();
        let block = context.block(&[(input_type.lower(&context, location)?, location)]);
        let input = block.argument(0)?.as_ref();
        let mut block_ref = block.as_ref();
        let lowering_context: LoweringContext =
            LoweringContext::new(ProgramLoweringContext::new(), block.as_ref(), location.as_ref());
        let lowering_context: LoweringContext = lowering_context.enter_manual_region(boundary, block.as_ref());
        let operation = ParallelAllGatherOperation::new(
            "x".to_string(),
            2,
            0,
            CollectiveOptions::default(),
            ParallelAllGatherOutputVariance::Varying,
        );
        let output = lower_parallel_all_gather(
            &operation,
            &lowering_context,
            input,
            &input_type,
            &output_type,
            &mut block_ref,
            &context,
            location.as_ref(),
        )?;
        let operations = block.operations()?.collect::<Result<Vec<_>, _>>()?;
        assert_eq!(output, vec![operations[3].result(0)?.as_ref()]);
        assert_eq!(
            operations.iter().map(ToString::to_string).collect::<Vec<_>>(),
            vec![
                "%0 = stablehlo.convert <<UNKNOWN SSA VALUE>> : (tensor<2xui2>) -> tensor<2xui8>",
                "%0 = stablehlo.broadcast_in_dim <<UNKNOWN SSA VALUE>>, dims = [1] : (tensor<2xui8>) -> tensor<1x2xui8>",
                "%0 = \"stablehlo.all_gather\"(<<UNKNOWN SSA VALUE>>) <{all_gather_dim = 0 : i64, channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> : (tensor<1x2xui8>) -> tensor<2x2xui8>",
                "%0 = stablehlo.convert <<UNKNOWN SSA VALUE>> : (tensor<2x2xui8>) -> tensor<2x2xui2>",
            ],
        );
        Ok(())
    }
}
