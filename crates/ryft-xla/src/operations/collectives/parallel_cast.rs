use ryft_core::macros::check_count;
use ryft_core::{ArrayType, Operation, PARALLEL_CAST_OPERATION_NAME, ParallelCastOperation, ProgramError, TypeError};
use ryft_mlir::ValueRef;

use crate::operations::collectives::CollectiveLoweringExtension;
use crate::{Error, LowerableOperation, LoweringContext, ProgramLoweringOperation};

impl LowerableOperation for ParallelCastOperation {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        check_count!("input", input_values, 1, ProgramError);
        check_count!("output", output_types, 1, ProgramError);

        // A cast emits no communication, but its state and adjoint belong to a checked physical binding. Inference
        // validates the source state and guarantees this mesh and axis exist before the owning binder is checked.
        let inferred = self.infer_output_types(input_types, &[]).map_err(ProgramError::from)?;
        let axis_name = self.axis_name();
        let Some((mesh, axis_size)) = input_types[0]
            .sharding()
            .and_then(|sharding| Some((sharding.mesh(), sharding.mesh().axis_size(axis_name)?)))
        else {
            return Err(ProgramError::from(TypeError::invalid(format!(
                "`{PARALLEL_CAST_OPERATION_NAME}` input must carry a mesh containing manual axis `{axis_name}`",
            )))
            .into());
        };

        context.validate_manual_collective(self.name(), axis_name, axis_size, Some(mesh), output_types, |_| {
            Ok(inferred)
        })?;

        Ok(vec![input_values[0]])
    }
}

#[cfg(test)]
mod tests {
    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use ryft_core::{
        Array as CoreArray, ArrayOperation, DataType, Error as CoreError, LogicalMesh, MeshAxis, MeshAxisType,
        ParallelCast, ParallelCastTarget, ParallelReduce, ReductionKind, ShardMapBoundary, ShardMapOptions, Sharding,
        ShardingDimension,
    };

    use crate::lowering::tests::{shard_map_module, test_manual_mesh, test_vector_type};
    use crate::operations::collectives::tests::lower_state_cast;

    use super::*;

    #[test]
    fn test_parallel_cast_operation_lower() -> Result<(), Error> {
        // Marking the shards of `x` as the summands of one unreduced value emits no instruction, so the sum that
        // completes it is the only collective.
        let mesh = test_manual_mesh("x", 2);
        let sharded = Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x"])])?;
        let replicated = Sharding::replicated(mesh.clone(), 1);
        let module = shard_map_module::<_, ArrayType, ArrayType>(
            |_, input| {
                input.parallel_cast("x", ParallelCastTarget::Unreduced)?.parallel_reduce(ReductionKind::Sum, "x")
            },
            ArrayType::new_static(DataType::F32, [4]),
            mesh,
            sharded,
            replicated,
            ShardMapOptions::new(),
        )?;
        assert_eq!(
            module,
            indoc! {r#"
                module {
                  sdy.mesh @mesh = <["x"=2]>
                  func.func @main(%arg0: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> (tensor<2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}], replicated={"x"}>}) {
                    %0 = sdy.manual_computation(%arg0) in_shardings=[<@mesh, [{"x"}]>] out_shardings=[<@mesh, [{}], replicated={"x"}>] manual_axes={"x"} (%arg1: tensor<2xf32>) {
                      %1 = "stablehlo.all_reduce"(%arg1) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
                      ^bb0(%arg2: tensor<f32>, %arg3: tensor<f32>):
                        %2 = stablehlo.add %arg2, %arg3 : tensor<f32>
                        stablehlo.return %2 : tensor<f32>
                      }) : (tensor<2xf32>) -> tensor<2xf32>
                      sdy.return %1 : tensor<2xf32>
                    } : (tensor<4xf32>) -> tensor<2xf32>
                    return %0 : tensor<2xf32>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_parallel_cast_operation_lower_revalidates_bindings() -> Result<(), Error> {
        let mesh = test_manual_mesh("x", 2);
        let replicated = Sharding::replicated(mesh.clone(), 1);
        let checked =
            ShardMapBoundary::new(mesh.clone(), Vec::new(), Vec::new(), Vec::new()).map_err(ProgramError::from)?;
        for (target, input_sharding) in [
            (ParallelCastTarget::Reduced, replicated.clone()),
            (ParallelCastTarget::Varying, replicated.clone().with_reduced_axes(["x"])?),
            (ParallelCastTarget::Unreduced, replicated.clone().with_varying_manual_axes(["x"])?),
        ] {
            let operation =
                ArrayOperation::<CoreArray>::ParallelCast(ParallelCastOperation::new("x".to_string(), target));
            let input_type = test_vector_type(2).with_sharding(input_sharding)?;
            let output_types =
                operation.infer_output_types(std::slice::from_ref(&input_type), &[]).map_err(ProgramError::from)?;
            lower_state_cast(&operation, [checked.clone()], input_type.clone(), &output_types)?;

            // A raw cast is tracked even though its payload carries no mesh. An unchecked frontend would omit it.
            assert!(matches!(
                lower_state_cast(
                    &operation,
                    [checked.clone().with_check_manual_variation(false)],
                    input_type.clone(),
                    &output_types,
                ),
                Err(Error::Core(core_error)) if matches!(
                    core_error.as_ref(),
                    CoreError::Program(ProgramError::MalformedProgram(message))
                        if message
                            == "`parallel_cast` cannot use tracked mesh metadata inside an unchecked manual binding",
                ),
            ));
            assert!(matches!(
                lower_state_cast(&operation, [checked.clone()], input_type.clone(), std::slice::from_ref(&input_type)),
                Err(Error::Core(core_error)) if matches!(
                    core_error.as_ref(),
                    CoreError::Program(ProgramError::MalformedProgram(message))
                        if message == "`parallel_cast` output types do not match the enclosing manual mesh contract",
                ),
            ));

            // The input's mesh participates in the binding contract even when the axis has the same size.
            let foreign_mesh = LogicalMesh::new(vec![
                MeshAxis::new("x", 2, MeshAxisType::Manual)?,
                MeshAxis::new("y", 2, MeshAxisType::Manual)?,
            ])?;
            let foreign = ShardMapBoundary::new(foreign_mesh, Vec::new(), Vec::new(), vec!["x".to_string()])
                .map_err(ProgramError::from)?;
            assert!(matches!(
                lower_state_cast(&operation, [foreign], input_type.clone(), &output_types),
                Err(Error::Core(core_error)) if matches!(
                    core_error.as_ref(),
                    CoreError::Program(ProgramError::MalformedProgram(message))
                        if message
                            == "`parallel_cast` operation mesh does not match the enclosing manual axis `x` mesh",
                ),
            ));

            let boundaries: [ShardMapBoundary; 0] = [];
            assert!(matches!(
                lower_state_cast(&operation, boundaries, input_type, &output_types),
                Err(Error::Core(core_error)) if matches!(
                    core_error.as_ref(),
                    CoreError::Program(ProgramError::UnsupportedOperation { message })
                        if message
                            == "collective over axis `x` can only be lowered inside a `shard_map` manual region",
                ),
            ));
        }
        Ok(())
    }

    #[test]
    fn test_parallel_cast_operation_lower_uses_owning_binding() -> Result<(), Error> {
        let mesh = LogicalMesh::new(vec![
            MeshAxis::new("x", 2, MeshAxisType::Manual)?,
            MeshAxis::new("y", 2, MeshAxisType::Manual)?,
        ])?;
        let outer = ShardMapBoundary::new(mesh.clone(), Vec::new(), Vec::new(), vec!["x".to_string()])
            .map_err(ProgramError::from)?;
        let inner = ShardMapBoundary::new(mesh.clone(), Vec::new(), Vec::new(), vec!["y".to_string()])
            .map_err(ProgramError::from)?;
        let input_type = test_vector_type(2).with_sharding(Sharding::replicated(mesh, 1))?;
        let operation = ArrayOperation::<CoreArray>::ParallelCast(ParallelCastOperation::new(
            "x".to_string(),
            ParallelCastTarget::Reduced,
        ));
        let output_types =
            operation.infer_output_types(std::slice::from_ref(&input_type), &[]).map_err(ProgramError::from)?;
        let boundaries = [outer.clone(), inner.clone().with_check_manual_variation(false)];
        lower_state_cast(&operation, boundaries, input_type.clone(), &output_types)?;

        let boundaries = [outer.with_check_manual_variation(false), inner.clone()];
        assert!(matches!(
            lower_state_cast(&operation, boundaries, input_type.clone(), &output_types),
            Err(Error::Core(core_error)) if matches!(
                core_error.as_ref(),
                CoreError::Program(ProgramError::MalformedProgram(message))
                    if message == "`parallel_cast` cannot use tracked mesh metadata inside an unchecked manual binding",
            ),
        ));
        assert!(matches!(
            lower_state_cast(&operation, [inner], input_type, &output_types),
            Err(Error::Core(core_error)) if matches!(
                core_error.as_ref(),
                CoreError::Program(ProgramError::UnsupportedOperation { message })
                    if message
                        == "collective over axis `x` cannot lower inside this `shard_map` manual region because the \
                            region does not bind that axis as a manual mesh axis",
            ),
        ));
        Ok(())
    }
}
