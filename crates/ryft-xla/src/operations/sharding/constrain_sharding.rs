use ryft_core::macros::check_count;
use ryft_core::{ArrayType, CONSTRAIN_SHARDING_OPERATION_NAME, ConstrainShardingOperation, ProgramError, Sharding};
use ryft_mlir::ValueRef;

use crate::lowering::sharding::validate_declared_pending_reduction;
use crate::{Error, LowerableOperation, LoweringContext, OpenDimensions, ProgramLoweringOperation};

impl LowerableOperation for ConstrainShardingOperation {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        check_count!("input", input_values, 1, ProgramError);
        check_count!("input", input_types, 1, ProgramError);
        check_count!("output", output_types, 1, ProgramError);

        // Add the constraint's auto-axis placement to the tracked placement that its input already carries.
        let input_type = &input_types[0];
        let declared = self.lowered_sharding(input_type).map_err(ProgramError::from)?;
        let value = lower_declared_sharding_constraint(
            context,
            input_values[0],
            input_type,
            &declared,
            CONSTRAIN_SHARDING_OPERATION_NAME,
        )?;
        Ok(vec![value])
    }
}

/// Constrains `value` to the whole placement that `declared` states, including its placement along auto axes, so that
/// only its unconstrained dimensions stay open. The pending reduction that `value` carries comes from `value_type`,
/// even when a call overrides the placement of `value`, and `operation` names the construct in errors.
///
/// # Errors
///
/// Returns an error if the declared transition cannot be lowered (checked by [`validate_declared_pending_reduction`])
/// or the sharding constraint cannot be emitted.
pub(crate) fn lower_declared_sharding_constraint<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
    lowering_context: &LoweringContext<'b, 'c, 't, O>,
    value: ValueRef<'b, 'c, 't>,
    value_type: &ArrayType,
    declared: &Sharding,
    operation: &str,
) -> Result<ValueRef<'b, 'c, 't>, Error> {
    validate_declared_pending_reduction(
        declared,
        value_type.sharding(),
        value_type.data_type(),
        lowering_context.bound_manual_axes(),
        operation,
    )?;
    lowering_context.lower_sharding_constraint(
        declared,
        value,
        OpenDimensions::None,
        &mut lowering_context.block(),
        lowering_context.location(),
    )
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use ryft_core::{
        ConstrainSharding, DataType, Device, DeviceMesh, LogicalMesh, MeshAxis, MeshAxisType,
        Operation as CoreOperation, ShardMapBoundary, Sharding, ShardingDimension, Typed, UnreducedKind,
    };
    use ryft_mlir::{Block, Context as MlirContext, Location, Operation as MlirOperation, Value as MlirValue};

    use crate::lowering::contexts::ProgramLoweringContext;
    use crate::sessions::tests::two_device_mesh;
    use crate::tests::{cpu_client, mixed_axis_matrix_type, mixed_axis_mesh, shard_values, values_to_bytes};
    use crate::{
        Array, ArrayTypeLoweringExtension, CompiledFunction, FromPjrt, LoweringError, Operation, Options, Session,
        compile,
    };

    use super::*;

    #[test]
    fn test_constrain_sharding_operation_lower() -> Result<(), Error> {
        // The constraint along the auto axis `y` is merged with the tracked placement along the explicit axis `x`.
        let input_type = mixed_axis_matrix_type();
        let constraint =
            Sharding::new(mixed_axis_mesh(), vec![ShardingDimension::replicated(), ShardingDimension::sharded(["y"])])?;
        let operation = ConstrainShardingOperation::new(constraint);
        let output_types = operation.infer_output_types(std::slice::from_ref(&input_type), &[])?;
        let context = MlirContext::new();
        let location = context.unknown_location();
        let tensor_type = input_type.lower(&context, location)?;
        let block = context.block(&[(tensor_type, location)]);
        let input = block.argument(0)?.as_ref();
        let mut lowering_context: LoweringContext<'_, '_, '_, Operation> =
            LoweringContext::new(ProgramLoweringContext::new(), block.as_ref(), location.as_ref());
        let outputs = operation.lower(&mut lowering_context, &[input], &[input_type], &output_types)?;
        let operations = block.operations()?.collect::<Result<Vec<_>, _>>()?;
        assert_eq!(outputs, vec![operations[0].result(0)?.as_ref()]);
        assert_eq!(
            operations.iter().map(ToString::to_string).collect::<Vec<_>>(),
            vec![
                r#"%0 = sdy.sharding_constraint <<UNKNOWN SSA VALUE>> <@mesh, [{"x"}, {"y"}], replicated={"m"}> : tensor<4x2xf32>"#,
            ],
        );
        Ok(())
    }

    #[test]
    fn test_constrain_sharding_operation_lower_omits_bound_manual_axes() -> Result<(), Error> {
        // Inside a manual region over `m`, the constraint names neither `m` nor its unreduced state. Dropping every
        // unreduced axis also drops the kind of the pending reduction, which falls back to the default sum kind.
        let mesh = mixed_axis_mesh();
        let input_type = ArrayType::new_static(DataType::F32, [4, 2]).with_sharding(
            Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x"]), ShardingDimension::replicated()])?
                .with_unreduced_axes(["m"])?
                .with_unreduced_kind(UnreducedKind::Max)?,
        )?;
        let operation = ConstrainShardingOperation::new(Sharding::new(
            mesh.clone(),
            vec![ShardingDimension::replicated(), ShardingDimension::replicated()],
        )?);
        let output_types = operation.infer_output_types(std::slice::from_ref(&input_type), &[])?;
        let context = MlirContext::new();
        let location = context.unknown_location();
        let tensor_type = input_type.lower(&context, location)?;
        let block = context.block(&[(tensor_type, location)]);
        let input = block.argument(0)?.as_ref();
        let lowering_context: LoweringContext =
            LoweringContext::new(ProgramLoweringContext::new(), block.as_ref(), location.as_ref());
        let mut lowering_context: LoweringContext<'_, '_, '_, Operation> = lowering_context.enter_manual_region(
            ShardMapBoundary::new(mesh, Vec::new(), Vec::new(), vec!["m".to_string()]).map_err(ProgramError::from)?,
            block.as_ref(),
        );
        operation.lower(&mut lowering_context, &[input], &[input_type], &output_types)?;
        let operations = block.operations()?.collect::<Result<Vec<_>, _>>()?;
        assert_eq!(
            operations.iter().map(ToString::to_string).collect::<Vec<_>>(),
            vec![r#"%0 = sdy.sharding_constraint <<UNKNOWN SSA VALUE>> <@mesh, [{"x"}, {}]> : tensor<4x2xf32>"#],
        );
        Ok(())
    }

    #[test]
    fn test_constrain_sharding_operation_lower_executes_on_cpu() -> Result<(), Error> {
        // A constraint decides the runtime placement of a value along auto axes, which its type does not record, as
        // JAX's `with_sharding_constraint` does. On two devices, it splits a replicated input along `x`.
        let client = cpu_client(2);
        let session = Session::builder().client(client).build()?;
        let mesh = two_device_mesh(client, MeshAxisType::Auto);
        let sharded = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])])?;
        let input_type = ArrayType::new_static(DataType::F32, [4]);
        let constraint = sharded.clone();
        let compiled: CompiledFunction<ArrayType, ArrayType> = compile(
            // The traced closure of `compile` is infallible, so it unwraps.
            move |x| {
                let constrained = x.constrain_sharding(&constraint).unwrap();
                constrained.clone() + constrained
            },
            input_type.clone(),
            &session,
            Options::new(mesh.clone()),
        )?;
        let input = Array::from_host_buffer(&session, input_type, mesh, None, values_to_bytes(&[0f32, 1.0, 2.0, 3.0]))?;
        let output = compiled.executable().execute(&session, input)?;
        assert_eq!(output.r#type().sharding(), Some(&Sharding::replicated(sharded.mesh().clone(), 1)));
        assert_eq!(output.sharding(), &sharded);
        assert_eq!(shard_values(&output), vec![vec![0f32, 2.0], vec![4.0, 6.0]]);

        // On four devices, the tracked split along the explicit axis `x` is kept, and the constraint adds a split of
        // the other dimension along the auto axis `y`.
        let client = cpu_client(4);
        let session = Session::builder().client(client).build()?;
        let logical_mesh = LogicalMesh::new(vec![
            MeshAxis::new("x", 2, MeshAxisType::Explicit)?,
            MeshAxis::new("y", 2, MeshAxisType::Auto)?,
        ])?;
        let devices = client.addressable_devices()?.iter().map(Device::from_pjrt).collect::<Result<Vec<_>, _>>()?;
        let mesh = DeviceMesh::new(logical_mesh.clone(), devices)?;
        let tracked = Sharding::new(
            logical_mesh.clone(),
            vec![ShardingDimension::sharded(["x"]), ShardingDimension::replicated()],
        )?;
        let input_type = ArrayType::new_static(DataType::F32, [4, 2]).with_sharding(tracked.clone())?;
        let constraint = Sharding::new(
            logical_mesh.clone(),
            vec![ShardingDimension::replicated(), ShardingDimension::sharded(["y"])],
        )?;
        let compiled: CompiledFunction<ArrayType, ArrayType> = compile(
            // The traced closure of `compile` is infallible, so it unwraps.
            move |x| {
                let constrained = x.constrain_sharding(&constraint).unwrap();
                constrained.clone() + constrained
            },
            input_type.clone(),
            &session,
            Options::new(mesh.clone()),
        )?;
        let input = Array::from_host_buffer(
            &session,
            input_type.clone(),
            mesh,
            None,
            values_to_bytes(&[0f32, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]),
        )?;
        let output = compiled.executable().execute(&session, input)?;
        assert_eq!(output.r#type().as_ref(), &input_type);
        assert_eq!(
            output.sharding(),
            &Sharding::new(logical_mesh, vec![ShardingDimension::sharded(["x"]), ShardingDimension::sharded(["y"])])?,
        );
        assert_eq!(shard_values(&output), vec![vec![0f32, 4.0], vec![2.0, 6.0], vec![8.0, 12.0], vec![10.0, 14.0]]);
        Ok(())
    }

    #[test]
    fn test_lower_declared_sharding_constraint() -> Result<(), Error> {
        // Every dimension that the declared sharding places is closed, including a replicated one on a mesh with an
        // auto axis, while an unconstrained dimension stays open. Introducing a pending sum is allowed.
        let input_type = mixed_axis_matrix_type();
        let declared = Sharding::new(
            mixed_axis_mesh(),
            vec![ShardingDimension::replicated(), ShardingDimension::unconstrained()],
        )?
        .with_unreduced_axes(["y"])?;
        let context = MlirContext::new();
        let location = context.unknown_location();
        let tensor_type = input_type.lower(&context, location)?;
        let block = context.block(&[(tensor_type, location)]);
        let input = block.argument(0)?.as_ref();
        let lowering_context: LoweringContext<'_, '_, '_, Operation> =
            LoweringContext::new(ProgramLoweringContext::new(), block.as_ref(), location.as_ref());
        let output = lower_declared_sharding_constraint(&lowering_context, input, &input_type, &declared, "test")?;
        let operations = block.operations()?.collect::<Result<Vec<_>, _>>()?;
        assert_eq!(output, operations[0].result(0)?.as_ref());
        assert_eq!(
            operations.iter().map(ToString::to_string).collect::<Vec<_>>(),
            vec![
                r#"%0 = sdy.sharding_constraint <<UNKNOWN SSA VALUE>> <@mesh, [{}, {?}], replicated={"m", "x"}, unreduced={"y"}> : tensor<4x2xf32>"#,
            ],
        );
        Ok(())
    }

    #[test]
    fn test_lower_declared_sharding_constraint_rejects_introduced_pending_extrema() -> Result<(), Error> {
        // XLA aborts the process on a sharding that introduces a pending maximum, so nothing is emitted for it.
        let input_type = mixed_axis_matrix_type();
        let declared =
            Sharding::new(mixed_axis_mesh(), vec![ShardingDimension::sharded(["x"]), ShardingDimension::replicated()])?
                .with_unreduced_axes(["y"])?
                .with_unreduced_kind(UnreducedKind::Max)?;
        let context = MlirContext::new();
        let location = context.unknown_location();
        let tensor_type = input_type.lower(&context, location)?;
        let block = context.block(&[(tensor_type, location)]);
        let input = block.argument(0)?.as_ref();
        let lowering_context: LoweringContext<'_, '_, '_, Operation> =
            LoweringContext::new(ProgramLoweringContext::new(), block.as_ref(), location.as_ref());
        assert!(matches!(
            lower_declared_sharding_constraint(&lowering_context, input, &input_type, &declared, "test"),
            Err(Error::Lowering(LoweringError::UnsupportedOperation { operation, reason }))
                if operation == "test"
                    && reason == format!(
                        "the sharding `{declared}` declares a pending `max` reduction over mesh axes (i.e., `y`) along \
                         which the value does not carry one, and XLA can only introduce a pending `sum` reduction \
                         (types never record reduction state over auto mesh axes, so a pending `max` reduction over \
                         them is never carried)",
                    ),
        ));
        assert_eq!(block.operations()?.count(), 0);
        Ok(())
    }
}
