use ryft_core::macros::check_count;
use ryft_core::{ArrayType, Operation, ParallelPermuteOperation};
use ryft_mlir::dialects::stable_hlo;
use ryft_mlir::{Block, Operation as MlirOperation, Value as MlirValue, ValueRef};

use crate::operations::collectives::CollectiveLoweringExtension;
use crate::{Error, LowerableOperation, LoweringContext, ProgramLoweringOperation};

impl LowerableOperation for ParallelPermuteOperation {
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

        // Expand axis-local source and target pairs to global device IDs in each replica group. The validation above
        // bounds every pair by the axis size, which equals the size of every replica group.
        let (replica_groups, _) = context.replica_groups(self.axes(), Some(self.axis_size()), None)?;
        let mut source_target_pairs = Vec::with_capacity(replica_groups.len() * self.source_target_pairs().len());
        for group in &replica_groups {
            for (source, target) in self.source_target_pairs() {
                source_target_pairs.push((group[*source], group[*target]));
            }
        }

        let result = context.block().append_operation(stable_hlo::collective_permute(
            input_values[0],
            source_target_pairs.as_slice(),
            Some(context.allocate_channel_id()),
            Some(stable_hlo::ChannelHandleType::DeviceToDevice),
            context.location(),
        )?)?;

        Ok(vec![result.result(0)?.as_ref()])
    }
}

#[cfg(test)]
mod tests {
    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use ryft_core::{
        Array as CoreArray, BatchAxis, BatchAxisSpecification, Context, DataType, Error as CoreError, LogicalMesh,
        MeshAxis, MeshAxisType, ParallelPermute, ProgramError, ShardMapBoundary, ShardMapOptions, Sharding,
        ShardingDimension, TypeError, Value, batch,
    };
    use ryft_mlir::Context as MlirContext;

    use crate::lowering::tests::{shard_map_module, test_manual_mesh, test_vector_type};
    use crate::operations::collectives::tests::manual_lowering_context;
    use crate::operations::tests::execute_inputs_on_cpu_devices;
    use crate::{ArrayTracer, ArrayTypeLoweringExtension};

    use super::*;

    #[test]
    fn test_parallel_permute_operation_lower() -> Result<(), Error> {
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Manual)?])?;
        let sharding = Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x"])])?;
        let lower = |pairs: Vec<(usize, usize)>| {
            shard_map_module::<_, ArrayType, ArrayType>(
                move |_, input: ArrayTracer| input.parallel_permute("x", pairs),
                ArrayType::new_static(DataType::F32, [4]),
                mesh.clone(),
                sharding.clone(),
                sharding.clone(),
                ShardMapOptions::new(),
            )
        };

        // Swapping the two local shards lowers to a channeled `stablehlo.collective_permute`, whose axis-local pairs
        // are expanded to global device pairs.
        let module = lower(vec![(0, 1), (1, 0)])?;
        assert_eq!(
            module,
            indoc! {r#"
                module {
                  sdy.mesh @mesh = <["x"=2]>
                  func.func @main(%arg0: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> (tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) {
                    %0 = sdy.manual_computation(%arg0) in_shardings=[<@mesh, [{"x"}]>] out_shardings=[<@mesh, [{"x"}]>] manual_axes={"x"} (%arg1: tensor<2xf32>) {
                      %1 = "stablehlo.collective_permute"(%arg1) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>, source_target_pairs = dense<[[0, 1], [1, 0]]> : tensor<2x2xi64>}> : (tensor<2xf32>) -> tensor<2xf32>
                      sdy.return %1 : tensor<2xf32>
                    } : (tensor<4xf32>) -> tensor<4xf32>
                    return %0 : tensor<4xf32>
                  }
                }
            "#},
        );

        // Execution agrees with the reference, which runs the same permutation over the batch items of a named batch
        // axis. Partial and empty permutations give every untargeted position zeros.
        for (pairs, expected) in [
            (vec![(0, 1), (1, 0)], vec![vec![3.0f32, 4.0], vec![1.0, 2.0]]),
            (vec![(0, 1)], vec![vec![0.0f32, 0.0], vec![1.0, 2.0]]),
            (Vec::new(), vec![vec![0.0f32, 0.0], vec![0.0, 0.0]]),
        ] {
            assert_eq!(
                batch(
                    |item| item.parallel_permute("x", pairs.clone()),
                    CoreArray::matrix(2, 2, vec![1.0f32, 2.0, 3.0, 4.0])?,
                    BatchAxis::new(0),
                    BatchAxis::new(0),
                    BatchAxisSpecification::named("x"),
                ),
                Ok(CoreArray::matrix(2, 2, expected.concat())?),
            );
            let outputs = execute_inputs_on_cpu_devices::<2>(lower(pairs)?, &[(&[2], [&[1.0, 2.0], &[3.0, 4.0]])]);
            assert_eq!(outputs, expected);
        }
        Ok(())
    }

    #[test]
    fn test_parallel_permute_operation_lower_over_several_mesh_axes() -> Result<(), Error> {
        let mesh = LogicalMesh::new(vec![
            MeshAxis::new("x", 2, MeshAxisType::Manual)?,
            MeshAxis::new("y", 2, MeshAxisType::Manual)?,
        ])?;
        let sharding = Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x", "y"])])?;

        // Device `d` sits at mesh coordinates `x = d / 2` and `y = d % 2` and holds `d + 1`. One axis permutes within
        // each group of devices that share the other coordinate. Several axes combine into one axis whose first axis
        // is major, so the order of `["y", "x"]` routes differently from that of `["x", "y"]`.
        for (axes, pairs, expected) in [
            (vec!["y"], vec![(0, 1)], [0.0f32, 1.0, 0.0, 3.0]),
            (vec!["x"], vec![(1, 0)], [3.0f32, 4.0, 0.0, 0.0]),
            (vec!["x", "y"], vec![(0, 1), (1, 2), (2, 3), (3, 0)], [4.0f32, 1.0, 2.0, 3.0]),
            (vec!["y", "x"], vec![(0, 1), (1, 2), (2, 3), (3, 0)], [4.0f32, 3.0, 1.0, 2.0]),
        ] {
            let module = shard_map_module::<_, ArrayType, ArrayType>(
                move |_, input: ArrayTracer| {
                    input.parallel_permute(axes.into_iter().map(String::from).collect::<Vec<_>>(), pairs)
                },
                ArrayType::new_static(DataType::F32, [4]),
                mesh.clone(),
                sharding.clone(),
                sharding.clone(),
                ShardMapOptions::new(),
            )?;
            let outputs = execute_inputs_on_cpu_devices::<4>(module, &[(&[1], [&[1.0], &[2.0], &[3.0], &[4.0]])]);
            assert_eq!(outputs, expected.map(|value| vec![value]));
        }
        Ok(())
    }

    #[test]
    fn test_parallel_permute_operation_lower_rejects_axis_size_mismatch() -> Result<(), Error> {
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Manual)?])?;
        let sharding = Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x"])])?;

        // Both operations are valid in isolation, but neither records the size of the enclosing manual axis. The
        // larger size also exercises a pair that would index beyond its replica group.
        for (axis_size, pairs) in [(1, vec![(0, 0)]), (3, vec![(2, 0)])] {
            let module = shard_map_module::<_, ArrayType, ArrayType>(
                move |_, input: ArrayTracer| {
                    let operation = ParallelPermuteOperation::new("x".to_string(), axis_size, pairs);
                    Ok(input.domain().bind(operation, Vec::new(), &[input])?.remove(0))
                },
                ArrayType::new_static(DataType::F32, [4]),
                mesh.clone(),
                sharding.clone(),
                sharding.clone(),
                ShardMapOptions::new(),
            );
            assert!(matches!(
                module,
                Err(Error::Core(core_error)) if matches!(
                    core_error.as_ref(),
                    CoreError::Program(ProgramError::MalformedProgram(message))
                        if *message == format!(
                            "collective over axis `x` records size {axis_size}, but the enclosing mesh axis has size 2",
                        ),
                ),
            ));
        }
        Ok(())
    }

    #[test]
    fn test_parallel_permute_operation_lower_revalidates_raw_bindings() -> Result<(), Error> {
        let mesh = test_manual_mesh("x", 2);
        let replicated = Sharding::replicated(mesh.clone(), 1);
        let varying = replicated.clone().with_varying_manual_axes(["x"])?;
        let unreduced = replicated.clone().with_unreduced_axes(["x"])?;
        let boundary = ShardMapBoundary::new(mesh, vec![replicated.clone()], vec![replicated.clone()], Vec::new())
            .map_err(ProgramError::from)?;
        let operation = ParallelPermuteOperation::new("x".to_string(), 2, vec![(0, 1), (1, 0)]);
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
                        "`parallel_permute` operation mesh does not match the enclosing manual axis `x` mesh"
                            .to_string(),
                    ))
                } else if sharding == &unreduced {
                    Some(ProgramError::Type(TypeError::invalid("`parallel_permute` does not support unreduced inputs")))
                } else if sharding == &replicated {
                    Some(ProgramError::Type(TypeError::invalid(
                        "`parallel_permute` input must vary over manual axis `x`; pass an invariant value through \
                         `parallel_vary` first so that the permuted output is typed as varying",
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
}
