use ryft_core::macros::check_count;
use ryft_core::{
    ArrayType, CollectiveMode, Dimension, MemberOperation, Operation, ParallelSumScatterOperation, ProgramError,
    ReductionKind, UnreducedKind,
};
use ryft_mlir::dialects::stable_hlo;
use ryft_mlir::{
    Block, BlockRef, Context as MlirContext, LocationRef, Operation as MlirOperation, Value as MlirValue, ValueRef,
};

use crate::arrays::host::{ReductionChange, compiled_reduction_rejection};
use crate::operations::collectives::{
    CollectiveLoweringExtension, collapse_singleton_axis, refine_collective_result_dimensions,
};
use crate::operations::extrema::FloatExtremumForm;
use crate::operations::reductions::build_reduce_body_region;
use crate::{
    ArrayTypeLoweringExtension, Error, LowerableOperation, LoweringContext, MemberLowerableOperation,
    ProgramLoweringOperation, Type,
};

impl LowerableOperation for ParallelSumScatterOperation {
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

        lower_parallel_sum_scatter(
            self,
            context,
            input_values[0],
            &output_types[0],
            &mut context.block(),
            context.mlir_context(),
            context.location(),
        )
    }
}

impl MemberLowerableOperation<Type> for ParallelSumScatterOperation {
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

        let result =
            lower_parallel_sum_scatter(self, context, input_values[0], output_type, block, mlir_context, location)?
                .remove(0);

        refine_collective_result_dimensions(result, &input_values[1..], output_type, block, mlir_context, location)
    }
}

/// Lowers one traced `parallel_sum_scatter` to a channeled `stablehlo.reduce_scatter` with a sum reduction over the
/// replica groups of its named mesh axes. The reduce-scatter adds with the combiner of XLA that the all-reduce of a
/// `parallel_reduce` sum and the completion of a pending sum use, so a data type for which that sum is not what the
/// data type means (e.g., one-bit integers, which XLA adds as predicates) is rejected before anything is compiled,
/// by the rule that every collective that reduces shares (refer to [`compiled_reduction_rejection`]). The transpose
/// of a `parallel_all_gather` is such a sum scatter, so it reaches the same check. A tiled scatter along an axis of
/// static extent zero sums no elements and returns its input, whose type is the output type, because StableHLO rejects
/// such a scatter. An untiled scatter leaves the scattered axis with extent one, which is then removed.
fn lower_parallel_sum_scatter<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
    operation: &ParallelSumScatterOperation,
    lowering_context: &LoweringContext<'_, '_, '_, O>,
    input_value: ValueRef<'b, 'c, 't>,
    output_array_type: &ArrayType,
    block: &mut BlockRef<'b, 'c, 't>,
    mlir_context: &'c MlirContext<'t>,
    location: LocationRef<'c, 't>,
) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
    let data_type = output_array_type.data_type();
    if let Some(reason) = compiled_reduction_rejection(data_type, ReductionChange::Complete(UnreducedKind::Sum)) {
        return Err(ProgramError::UnsupportedOperation {
            message: format!(
                "`{}` cannot sum `{}` values over mesh axis `{}`, because {}",
                operation.name(),
                data_type,
                operation.axes(),
                reason,
            ),
        }
        .into());
    }

    let (replica_groups, _) = lowering_context.replica_groups(
        operation.axes(),
        Some(operation.axis_size()),
        operation.options().axis_index_groups(),
    )?;

    let mode = operation.options().mode();
    if mode == CollectiveMode::Tiled
        && output_array_type.shape().dimensions().get(operation.scatter_axis()) == Some(&Dimension::Static(0))
    {
        return Ok(vec![input_value]);
    }

    let replica_groups: Vec<&[usize]> = replica_groups.iter().map(Vec::as_slice).collect();
    let computation =
        build_reduce_body_region(ReductionKind::Sum, data_type, FloatExtremumForm::TotalOrder, mlir_context, location)?;
    let native_output_type = match mode {
        CollectiveMode::Tiled => output_array_type.clone(),
        CollectiveMode::Untiled => output_array_type
            .with_inserted_dimension(operation.scatter_axis(), Dimension::Static(1))
            .map_err(ProgramError::from)?,
    };

    let output_type = native_output_type.lower(mlir_context, location)?;
    let result = block.append_operation(stable_hlo::reduce_scatter(
        input_value,
        operation.scatter_axis(),
        stable_hlo::ReplicaGroups::dense(replica_groups.as_slice()),
        Some(lowering_context.allocate_channel_id()),
        Some(stable_hlo::ChannelHandleType::DeviceToDevice),
        true,
        computation,
        output_type,
        location,
    )?)?;
    let result = result.result(0)?.as_ref();

    match mode {
        CollectiveMode::Untiled => {
            Ok(vec![collapse_singleton_axis(result, output_array_type, block, mlir_context, location)?])
        }
        CollectiveMode::Tiled => Ok(vec![result]),
    }
}

#[cfg(test)]
mod tests {
    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use ryft_core::{
        CollectiveOptions, DataType, DimensionBounds, DimensionType, ParallelSumScatter, Shape, ShardMapBoundary,
        ShardMapOptions, Sharding, ShardingDimension,
    };
    use ryft_mlir::Location;

    use crate::lowering::contexts::ProgramLoweringContext;
    use crate::lowering::tests::{shard_map_module, test_manual_mesh};
    use crate::operations::tests::execute_inputs_on_cpu_devices;
    use crate::{Operation, TypeLoweringExtension};

    use super::*;

    #[test]
    fn test_parallel_sum_scatter_operation_lower() -> Result<(), Error> {
        // A tiled sum scatter over the manual mesh axis `x` sums the two local `f32[4]` shards elementwise and leaves
        // each device with its own `f32[2]` chunk of the sum, so the sharded global output is `f32[4]`.
        let mesh = test_manual_mesh("x", 2);
        let sharding = Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x"])])?;
        let module = shard_map_module::<_, ArrayType, ArrayType>(
            |_, x| x.parallel_sum_scatter_with_options("x", 0, CollectiveOptions::tiled()),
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
                  func.func @main(%arg0: tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> (tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) {
                    %0 = sdy.manual_computation(%arg0) in_shardings=[<@mesh, [{"x"}]>] out_shardings=[<@mesh, [{"x"}]>] manual_axes={"x"} (%arg1: tensor<4xf32>) {
                      %c = stablehlo.constant dense<4> : tensor<i64>
                      %c_0 = stablehlo.constant dense<2> : tensor<i64>
                      %1 = stablehlo.divide %c, %c_0 : tensor<i64>
                      %2 = "stablehlo.reduce_scatter"(%arg1) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, scatter_dimension = 0 : i64, use_global_device_ids}> ({
                      ^bb0(%arg2: tensor<f32>, %arg3: tensor<f32>):
                        %3 = stablehlo.add %arg2, %arg3 : tensor<f32>
                        stablehlo.return %3 : tensor<f32>
                      }) : (tensor<4xf32>) -> tensor<2xf32>
                      sdy.return %2 : tensor<2xf32>
                    } : (tensor<8xf32>) -> tensor<4xf32>
                    return %0 : tensor<4xf32>
                  }
                }
                "#},
        );

        // The shards `[1, 2, 3, 4]` and `[10, 20, 30, 40]` sum to `[11, 22, 33, 44]`, whose first chunk goes to the
        // first device and whose second chunk goes to the second one.
        assert_eq!(
            execute_inputs_on_cpu_devices(module, &[(&[4], [&[1f32, 2.0, 3.0, 4.0], &[10.0, 20.0, 30.0, 40.0]])]),
            vec![vec![11f32, 22.0], vec![33.0, 44.0]],
        );
        Ok(())
    }

    #[test]
    fn test_parallel_sum_scatter_operation_lower_untiled() -> Result<(), Error> {
        // The order of the group `[1, 0]` chooses the recipient of each column of the sum, so the second device
        // receives column 0 and the first device receives column 1. The native scatter leaves dimension 1 with extent
        // one, which an untiled scatter then removes.
        let mesh = test_manual_mesh("x", 2);
        let input_sharding =
            Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x"]), ShardingDimension::replicated()])?;
        let output_sharding = Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x"])])?;
        let module = shard_map_module::<_, ArrayType, ArrayType>(
            |_, x| {
                x.parallel_sum_scatter_with_options(
                    "x",
                    1,
                    CollectiveOptions::default().with_axis_index_groups(vec![vec![1, 0]]),
                )
            },
            ArrayType::new_static(DataType::F32, [6, 2]),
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
                  func.func @main(%arg0: tensor<6x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>}) -> (tensor<6xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) {
                    %0 = sdy.manual_computation(%arg0) in_shardings=[<@mesh, [{"x"}, {}]>] out_shardings=[<@mesh, [{"x"}]>] manual_axes={"x"} (%arg1: tensor<3x2xf32>) {
                      %1 = "stablehlo.reduce_scatter"(%arg1) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>, replica_groups = dense<[[1, 0]]> : tensor<1x2xi64>, scatter_dimension = 1 : i64, use_global_device_ids}> ({
                      ^bb0(%arg2: tensor<f32>, %arg3: tensor<f32>):
                        %3 = stablehlo.add %arg2, %arg3 : tensor<f32>
                        stablehlo.return %3 : tensor<f32>
                      }) : (tensor<3x2xf32>) -> tensor<3x1xf32>
                      %2 = stablehlo.reshape %1 : (tensor<3x1xf32>) -> tensor<3xf32>
                      sdy.return %2 : tensor<3xf32>
                    } : (tensor<6x2xf32>) -> tensor<6xf32>
                    return %0 : tensor<6xf32>
                  }
                }
                "#},
        );
        assert_eq!(
            execute_inputs_on_cpu_devices(
                module,
                &[(&[3, 2], [&[1f32, 2.0, 3.0, 4.0, 5.0, 6.0], &[10.0, 20.0, 30.0, 40.0, 50.0, 60.0]])],
            ),
            vec![vec![22f32, 44.0, 66.0], vec![11.0, 33.0, 55.0]],
        );
        Ok(())
    }

    #[test]
    fn test_parallel_sum_scatter_operation_lower_zero_extent() -> Result<(), Error> {
        // StableHLO rejects a scatter along an axis of extent zero, which sums no elements, so the empty input is the
        // output.
        let mesh = test_manual_mesh("x", 2);
        let sharding =
            Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x"]), ShardingDimension::replicated()])?;
        let module = shard_map_module::<_, ArrayType, ArrayType>(
            |_, x| x.parallel_sum_scatter_with_options("x", 1, CollectiveOptions::tiled()),
            ArrayType::new_static(DataType::F32, [2, 0]),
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
                  func.func @main(%arg0: tensor<2x0xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>}) -> (tensor<2x0xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>}) {
                    %0 = sdy.manual_computation(%arg0) in_shardings=[<@mesh, [{"x"}, {}]>] out_shardings=[<@mesh, [{"x"}, {}]>] manual_axes={"x"} (%arg1: tensor<1x0xf32>) {
                      sdy.return %arg1 : tensor<1x0xf32>
                    } : (tensor<2x0xf32>) -> tensor<2x0xf32>
                    return %0 : tensor<2x0xf32>
                  }
                }
                "#},
        );
        assert_eq!(
            execute_inputs_on_cpu_devices(module, &[(&[1, 0], [&[], &[]])]),
            vec![Vec::<f32>::new(), Vec::new()],
        );
        Ok(())
    }

    #[test]
    fn test_parallel_sum_scatter_operation_lower_rejects_data_types_that_the_reduce_scatter_does_not_sum()
    -> Result<(), Error> {
        // The reduce-scatter adds with the combiner of XLA, which adds one-bit integers as predicates, so on two
        // devices the tiled sum scatter of `[1, 1, 1, 0]` gave `[1, 1]` for `u1` and `i1` (a logical or, where the sum
        // wraps around to `[0, 1]`) and NaN for `f8e8m0fnu`, and XLA does not compile it for two-bit integers and
        // six-bit floating point values. Lowering alone is checked, because the rejected collectives give wrong numbers
        // or fail to compile.
        let mesh = test_manual_mesh("x", 2);
        let sharding = Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x"])])?;
        let lower = |data_type: DataType| {
            shard_map_module::<_, ArrayType, ArrayType>(
                |_, x| x.parallel_sum_scatter_with_options("x", 0, CollectiveOptions::tiled()),
                ArrayType::new_static(data_type, [4]),
                mesh.clone(),
                sharding.clone(),
                sharding.clone(),
                ShardMapOptions::new(),
            )
            .map(|_| ())
            .map_err(|error| error.to_string())
        };
        assert_eq!(
            lower(DataType::U1),
            Err("`parallel_sum_scatter` cannot sum `u1` values over mesh axis `x`, because XLA adds one-bit integers \
                 as predicates (i.e., with a logical or), while their sum wraps around"
                .to_string()),
        );
        assert_eq!(
            lower(DataType::I1),
            Err("`parallel_sum_scatter` cannot sum `i1` values over mesh axis `x`, because XLA adds one-bit integers \
                 as predicates (i.e., with a logical or), while their sum wraps around"
                .to_string()),
        );
        assert_eq!(
            lower(DataType::U2),
            Err("`parallel_sum_scatter` cannot sum `u2` values over mesh axis `x`, because XLA does not compile \
                 reductions of two-bit integers"
                .to_string()),
        );
        assert_eq!(
            lower(DataType::F6E2M3FN),
            Err("`parallel_sum_scatter` cannot sum `f6e2m3fn` values over mesh axis `x`, because XLA does not \
                 compile reductions of six-bit floating point values"
                .to_string()),
        );
        assert_eq!(
            lower(DataType::F8E8M0FNU),
            Err("`parallel_sum_scatter` cannot sum `f8e8m0fnu` values over mesh axis `x`, because native XLA \
                 summation of `f8e8m0fnu` values can give NaN for `2^-127 + 2^-127`, whose host sum is `2^-126`"
                .to_string()),
        );
        assert_eq!(lower(DataType::I4), Ok(()));
        assert_eq!(lower(DataType::F4E2M1FN), Ok(()));
        assert_eq!(lower(DataType::BF16), Ok(()));
        assert_eq!(lower(DataType::C64), Ok(()));
        Ok(())
    }

    #[test]
    fn test_parallel_sum_scatter_operation_lower_in_parent() -> Result<(), Error> {
        // In the array IR family, the output extents arrive as dimension inputs, one per output axis, and the dynamic
        // scattered extent refines the native result.
        let mesh = test_manual_mesh("x", 2);
        let varying = Sharding::replicated(mesh.clone(), 1).with_varying_manual_axes(["x"])?;
        let boundary = ShardMapBoundary::new(mesh.clone(), vec![varying.clone()], vec![varying.clone()], Vec::new())
            .map_err(ProgramError::from)?;
        let items = DimensionType::new("items", DimensionBounds::new(0, Some(9))?);
        let scattered = DimensionType::new("scattered", DimensionBounds::new(0, Some(5))?);
        let operation = ParallelSumScatterOperation::new("x".to_string(), 2, 0, CollectiveOptions::tiled());
        let input_type =
            ArrayType::new(DataType::F32, Shape::new(vec![items.dimension().clone()])).with_sharding(varying)?;
        let input_types = vec![Type::from(input_type), Type::from(scattered)];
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
                indoc! {r#"
                    %0 = "stablehlo.reduce_scatter"(<<UNKNOWN SSA VALUE>>) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, scatter_dimension = 0 : i64, use_global_device_ids}> ({
                    ^bb0(%arg0: tensor<f32>, %arg1: tensor<f32>):
                      %0 = stablehlo.add %arg0, %arg1 : tensor<f32>
                      stablehlo.return %0 : tensor<f32>
                    }) : (tensor<?xf32, #stablehlo.bounds<8>>) -> tensor<?xf32, #stablehlo.bounds<4>>"#},
                "%0 = stablehlo.convert <<UNKNOWN SSA VALUE>> : (tensor<i64>) -> tensor<i32>",
                "%0 = stablehlo.set_dimension_size <<UNKNOWN SSA VALUE>>, <<UNKNOWN SSA VALUE>>, dim = 0 : (tensor<?xf32, #stablehlo.bounds<4>>, tensor<i32>) -> tensor<?xf32, #stablehlo.bounds<4>>",
            ],
        );
        Ok(())
    }

    #[test]
    fn test_lower_parallel_sum_scatter() -> Result<(), Error> {
        // A tiled scatter sums with an `add` combiner and keeps the scattered axis. The operations are rendered outside
        // any function, so their detached inputs print as unknown SSA values.
        let mesh = test_manual_mesh("x", 2);
        let boundary = ShardMapBoundary::new(mesh, Vec::new(), Vec::new(), Vec::new()).map_err(ProgramError::from)?;
        let input_type = ArrayType::new_static(DataType::I8, [4]);
        let output_type = ArrayType::new_static(DataType::I8, [2]);
        let context = MlirContext::new();
        let location = context.unknown_location();
        let block = context.block(&[(input_type.lower(&context, location)?, location)]);
        let input = block.argument(0)?.as_ref();
        let mut block_ref = block.as_ref();
        let lowering_context: LoweringContext =
            LoweringContext::new(ProgramLoweringContext::new(), block.as_ref(), location.as_ref());
        let lowering_context: LoweringContext = lowering_context.enter_manual_region(boundary, block.as_ref());
        let operation = ParallelSumScatterOperation::new("x".to_string(), 2, 0, CollectiveOptions::tiled());
        let output = lower_parallel_sum_scatter(
            &operation,
            &lowering_context,
            input,
            &output_type,
            &mut block_ref,
            &context,
            location.as_ref(),
        )?;
        let operations = block.operations()?.collect::<Result<Vec<_>, _>>()?;
        assert_eq!(output, vec![operations[0].result(0)?.as_ref()]);
        assert_eq!(
            operations.iter().map(ToString::to_string).collect::<Vec<_>>(),
            vec![indoc! {r#"
                    %0 = "stablehlo.reduce_scatter"(<<UNKNOWN SSA VALUE>>) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, scatter_dimension = 0 : i64, use_global_device_ids}> ({
                    ^bb0(%arg0: tensor<i8>, %arg1: tensor<i8>):
                      %0 = stablehlo.add %arg0, %arg1 : tensor<i8>
                      stablehlo.return %0 : tensor<i8>
                    }) : (tensor<4xi8>) -> tensor<2xi8>"#}],
        );
        Ok(())
    }
}
