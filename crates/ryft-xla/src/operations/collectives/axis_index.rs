use ryft_core::macros::check_count;
use ryft_core::{
    AXIS_INDEX_OPERATION_NAME, ArrayType, AxisIndexOperation, DataType, LogicalMesh, ProgramError,
    SHARD_MAP_OPERATION_NAME,
};
use ryft_mlir::dialects::{shardy, stable_hlo};
use ryft_mlir::{
    Block, BlockRef, Context as MlirContext, LocationRef, Operation as MlirOperation, Region, Value as MlirValue,
    ValueRef,
};

use crate::{
    ArrayTypeLoweringExtension, Error, LowerableOperation, LoweringContext, ProgramLoweringOperation,
    SHARDY_MESH_SYMBOL_NAME, lower_u64_scalar_constant,
};

impl LowerableOperation for AxisIndexOperation {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let _ = input_types;

        check_count!("input", input_values, 0, ProgramError);
        check_count!("output", output_types, 1, ProgramError);

        if let Some(boundary) = context.manual_axis_region(self.axis_name()) {
            if boundary.checks_manual_variation() && self.mesh().is_none() {
                return Err(ProgramError::MalformedProgram(format!(
                    "`{AXIS_INDEX_OPERATION_NAME}` requires mesh metadata inside a manual region",
                ))
                .into());
            }

            if !boundary.checks_manual_variation() && self.mesh().is_some() {
                return Err(ProgramError::MalformedProgram(format!(
                    "`{AXIS_INDEX_OPERATION_NAME}` cannot use tracked mesh metadata inside an unchecked manual binding",
                ))
                .into());
            }
        }

        let result = lower_axis_index(self, context, &mut context.block(), context.mlir_context(), context.location())?;
        Ok(vec![result])
    }
}

/// Lowers one [`AxisIndexOperation`] inside a `sdy.manual_computation` region to the executing device's coordinate
/// along the named device mesh axis, as a scalar `u64`. Devices are linearized row-major over the mesh axes, which is
/// the same linearization that [`LoweringContext::mesh_axis_replica_groups`] uses for the replica groups of collectives
/// such as [`ParallelReduceOperation`](ryft_core::ParallelReduceOperation). The coordinate along the named axis is
/// therefore `(partition_id / stride) % size` (refer to [`lower_device_coordinate`]). A declared mesh must have the
/// topology of the binding region's mesh and make the same axes manual (i.e., satisfy
/// [`LogicalMesh::has_same_manual_axes`]), so that `auto_axes` and `explicit_axes` may retype the region's free axes,
/// and the coordinate arithmetic uses the region's mesh.
///
/// Inside a partially manual region, whose mesh has axes that no enclosing region binds, the SPMD partitioner of XLA
/// rejects `partition_id`, because it cannot tell which devices of those free axes share its value. As JAX does, the
/// coordinate is then computed in a nested `sdy.manual_computation` without inputs that binds the free axes, whose
/// scalar result is replicated over them because the coordinate along a bound axis does not vary along them. The
/// coordinate along an axis of size one is a zero constant there.
pub(super) fn lower_axis_index<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
    operation: &AxisIndexOperation,
    lowering_context: &LoweringContext<'_, '_, '_, O>,
    block: &mut BlockRef<'b, 'c, 't>,
    mlir_context: &'c MlirContext<'t>,
    location: LocationRef<'c, 't>,
) -> Result<ValueRef<'b, 'c, 't>, Error> {
    let axis_name = operation.axis_name();
    if lowering_context.manual_shard_map_boundary().is_none() {
        return Err(ProgramError::UnsupportedOperation {
            message: format!(
                "`{AXIS_INDEX_OPERATION_NAME}` for axis `{axis_name}` can only be lowered inside a \
                 `{SHARD_MAP_OPERATION_NAME}` manual region",
            ),
        }
        .into());
    }

    let Some(axis_region) = lowering_context.manual_axis_region(axis_name) else {
        return Err(unbound_axis_error(axis_name));
    };

    let mesh = axis_region.mesh();
    if operation.mesh().is_some_and(|declared| !declared.has_same_manual_axes(mesh)) {
        return Err(ProgramError::MalformedProgram(format!(
            "`{AXIS_INDEX_OPERATION_NAME}` mesh does not match its active manual binding",
        ))
        .into());
    }

    let free_axes = mesh
        .axes()
        .iter()
        .map(|axis| axis.name())
        .filter(|axis| !lowering_context.bound_manual_axes().iter().any(|bound_axis| bound_axis == axis))
        .collect::<Vec<_>>();

    if free_axes.is_empty() {
        return lower_device_coordinate(mesh, axis_name, block, mlir_context, location);
    }

    if mesh.axis_size(axis_name).ok_or_else(|| unbound_axis_error(axis_name))? == 1 {
        return lower_u64_scalar_constant(0, block, location);
    }

    let mesh_reference = mlir_context.flat_symbol_ref_attribute(SHARDY_MESH_SYMBOL_NAME);
    let scalar_sharding =
        mlir_context.shardy_tensor_sharding(mesh_reference, &[], &[], &[], shardy::ReductionOperation::Sum)?;
    let mut body_region = mlir_context.region();
    let mut body = body_region.append_block(mlir_context.block_with_no_arguments())?;
    let coordinate = lower_device_coordinate(mesh, axis_name, &mut body, mlir_context, location)?;
    body.append_operation(shardy::r#return(&[coordinate], location)?)?;
    let no_inputs: [ValueRef<'b, 'c, 't>; 0] = [];
    let manual_computation = block.append_operation(shardy::manual_computation(
        &no_inputs,
        &[ArrayType::scalar(DataType::U64).lower(mlir_context, location)?],
        mlir_context.shardy_tensor_sharding_per_value(&[])?,
        mlir_context.shardy_tensor_sharding_per_value(&[scalar_sharding])?,
        mlir_context.shardy_manual_axes(free_axes.as_slice())?,
        body_region,
        location,
    )?)?;

    Ok(manual_computation.result(0)?.as_ref())
}

/// Lowers the coordinate of the executing device along the axis `axis_name` of `mesh` in a region that binds every axis
/// of `mesh`, as a scalar `u64`. The coordinate is `(partition_id / stride) % size`, where `stride` is the product of
/// the sizes of the mesh axes after the named axis and `size` is the size of the named axis. `partition_id` yields the
/// linear index of the executing device, which is converted to `u64`, and the coordinate arithmetic is emitted as
/// scalar StableHLO `divide` and `remainder` operations. The division is skipped for a unit stride, and the remainder
/// is skipped for an axis that spans every device.
fn lower_device_coordinate<'b, 'c: 'b, 't: 'c, B: Block<'b, 'c, 't>>(
    mesh: &LogicalMesh,
    axis_name: &str,
    block: &mut B,
    mlir_context: &'c MlirContext<'t>,
    location: LocationRef<'c, 't>,
) -> Result<ValueRef<'b, 'c, 't>, Error> {
    let (Some(axis_index), Some(axis_size)) = (mesh.axis_index(axis_name), mesh.axis_size(axis_name)) else {
        return Err(unbound_axis_error(axis_name));
    };

    let stride: usize = mesh.axes()[axis_index + 1..].iter().map(|axis| axis.size()).product();
    let scalar_u64_type = ArrayType::scalar(DataType::U64).lower(mlir_context, location)?;
    let partition_id = block.append_operation(stable_hlo::partition_id(location)?)?;
    let partition_id = partition_id.result(0)?.as_ref();
    let partition_id = block.append_operation(stable_hlo::convert(partition_id, scalar_u64_type, location)?)?;
    let partition_id = partition_id.result(0)?.as_ref();

    // `partition_id / stride` selects the coordinate's digit group, and `% size` isolates this axis's coordinate.
    // A unit stride and a full-size axis make the respective step an identity, so they are skipped.
    let strided = if stride == 1 {
        partition_id
    } else {
        let stride_constant = lower_u64_scalar_constant(stride as u64, block, location)?;
        let divided = block.append_operation(stable_hlo::divide(partition_id, stride_constant, location)?)?;
        divided.result(0)?.as_ref()
    };

    if axis_size == mesh.device_count() {
        return Ok(strided);
    }

    let size_constant = lower_u64_scalar_constant(axis_size as u64, block, location)?;
    let coordinate = block.append_operation(stable_hlo::remainder(strided, size_constant, location)?)?;
    Ok(coordinate.result(0)?.as_ref())
}

/// Returns the error of an [`AxisIndexOperation`] over the axis `axis_name`, which no enclosing manual region binds as
/// a manual mesh axis.
fn unbound_axis_error(axis_name: &str) -> Error {
    ProgramError::UnsupportedOperation {
        message: format!(
            "`{AXIS_INDEX_OPERATION_NAME}` for axis `{axis_name}` cannot lower inside this \
             `{SHARD_MAP_OPERATION_NAME}` manual region because the region does not bind that axis as a manual mesh \
             axis",
        ),
    }
    .into()
}

#[cfg(test)]
mod tests {
    use indoc::indoc;
    use pretty_assertions::assert_eq;
    use ryft_core::{
        Add, AxisIndex, Broadcast, Context, ConvertElementType, Device, DeviceMesh, DomainTracingContext,
        Error as CoreError, FillLike, LogicalMesh, MeshAxis, MeshAxisType, Mul, Operation as CoreOperation,
        ShardMapBoundary, ShardMapOptions, Sharding, ShardingDimension, TypeError, Typed, Value, ValueProjection,
        auto_axes, shard_map,
    };
    use ryft_mlir::Location;

    use crate::lowering::contexts::ProgramLoweringContext;
    use crate::lowering::tests::{shard_map_module, test_manual_mesh, test_vector_type};
    use crate::tests::{cpu_client, values_to_bytes};
    use crate::{
        Array, ArrayTracer, FromPjrt, Options, ProgramLoweringExtension, ProgramLoweringOptions, Session, Tracer, Type,
    };

    use super::*;

    /// Adds the coordinates of the executing device along `axis_names` to every element of `local`, weighting them as
    /// the digits of a decimal number with the first axis most significant (e.g., `10 * x + y` for `["x", "y"]`).
    fn add_coordinates(local: ArrayTracer, axis_names: &[&str]) -> Result<ArrayTracer, ProgramError> {
        let local_type = local.r#type().into_owned();
        let mut coordinates: Option<ArrayTracer> = None;
        for axis_name in axis_names {
            let coordinate = local.domain().axis_index(axis_name)?;
            // StableHLO has no implicit broadcasting, so the scalar coordinate is broadcast to the shape of the shard.
            let coordinate_type = match coordinate.r#type().sharding() {
                Some(sharding) => local_type
                    .clone()
                    .with_sharding(
                        sharding.with_broadcasted_dimensions(local_type.rank(), &[]).map_err(TypeError::from)?,
                    )
                    .map_err(TypeError::from)?,
                None => local_type.clone(),
            };
            let coordinate = coordinate.broadcast(coordinate_type, &[])?;
            coordinates = Some(match coordinates {
                Some(coordinates) => coordinates.mul(&coordinates.fill_like(10u64)?)? + coordinate,
                None => coordinate,
            });
        }
        Ok(match coordinates {
            Some(coordinates) => local + coordinates,
            None => local,
        })
    }

    /// Stages `function` on a global `u64` input placed by `sharding` that holds `1000 * i` at position `i`, with one
    /// element per device of its mesh, and executes it on CPU devices that the mesh lists in `device_order`. Returns
    /// the rendered module and the elements of the global output.
    fn execute_on_cpu(
        sharding: &Sharding,
        device_order: &[usize],
        function: impl FnOnce(ArrayTracer) -> Result<ArrayTracer, ProgramError>,
    ) -> Result<(String, Vec<u64>), Error> {
        let input_type = ArrayType::new_static(DataType::U64, [device_order.len()]).with_sharding(sharding.clone())?;
        let (_, program) = DomainTracingContext::<Session>::trace(
            |inputs: Vec<Tracer>| {
                let input = ValueProjection::<ArrayType>::into_projected(inputs[0].clone())?;
                Ok(vec![function(input)?.into_value()])
            },
            vec![Type::Array(input_type.clone())],
        )?;
        let module = program.to_rendered_mlir("main", &ProgramLoweringOptions::new())?;
        let client = cpu_client(device_order.len());
        let devices = client.addressable_devices()?;
        let devices = device_order.iter().map(|index| Device::from_pjrt(&devices[*index])).collect::<Result<_, _>>()?;
        let device_mesh = DeviceMesh::new(sharding.mesh().clone(), devices)?;
        let session = Session::builder().client(client).build()?;
        let values = (0..device_order.len() as u64).map(|index| 1000 * index).collect::<Vec<_>>();
        let input = Array::from_host_buffer(&session, input_type, device_mesh.clone(), None, values_to_bytes(&values))?;
        let program = session.compile_program(&session.lower_program(&program, 0, &Options::new(device_mesh))?)?;
        let output = session.execute_program(&program, vec![input])?.remove(0);
        Ok((module, output.copy_to_host()?.elements::<u64>()?))
    }

    #[test]
    fn test_axis_index_operation_lower() -> Result<(), Error> {
        // Each device adds its coordinate along the manual mesh axis `x` to its shard. A mesh with a single axis gives
        // that axis unit stride and the full size, so the coordinate is just `partition_id`.
        let mesh = test_manual_mesh("x", 4);
        let sharding = Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x"])])?;
        let (module, values) = execute_on_cpu(&sharding, &[0, 1, 2, 3], |x| {
            Ok(shard_map(
                |local: ArrayTracer| add_coordinates(local, &["x"]),
                x,
                mesh.clone(),
                sharding.clone(),
                sharding.clone(),
                ShardMapOptions::new(),
            )?)
        })?;
        assert_eq!(
            module,
            indoc! {r#"
                module {
                  sdy.mesh @mesh = <["x"=4]>
                  func.func @main(%arg0: tensor<4xui64> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> (tensor<4xui64> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) {
                    %0 = sdy.manual_computation(%arg0) in_shardings=[<@mesh, [{"x"}]>] out_shardings=[<@mesh, [{"x"}]>] manual_axes={"x"} (%arg1: tensor<1xui64>) {
                      %1 = stablehlo.partition_id : tensor<ui32>
                      %2 = stablehlo.convert %1 : (tensor<ui32>) -> tensor<ui64>
                      %3 = stablehlo.broadcast_in_dim %2, dims = [] : (tensor<ui64>) -> tensor<1xui64>
                      %4 = stablehlo.add %arg1, %3 : tensor<1xui64>
                      sdy.return %4 : tensor<1xui64>
                    } : (tensor<4xui64>) -> tensor<4xui64>
                    return %0 : tensor<4xui64>
                  }
                }
            "#},
        );
        assert_eq!(values, vec![0, 1001, 2002, 3003]);
        Ok(())
    }

    #[test]
    fn test_axis_index_operation_lower_major_mesh_axis_uses_divide_and_remainder() -> Result<(), Error> {
        // On a 2x2 mesh, `axis_index("x")` addresses the major axis, which has stride 2 and size 2 in row-major order,
        // so the device coordinate is `(partition_id / 2) % 2`. This exercises both the divide and the remainder, which
        // a mesh with a single axis skips. The body reads only the shape of its input, so pruning drops the input from
        // the manual computation.
        let mesh = LogicalMesh::new(vec![
            MeshAxis::new("x", 2, MeshAxisType::Manual)?,
            MeshAxis::new("y", 2, MeshAxisType::Manual)?,
        ])?;
        let sharding = Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x", "y"])])?;
        let (module, values) = execute_on_cpu(&sharding, &[0, 1, 2, 3], |x| {
            Ok(shard_map(
                |local: ArrayTracer| add_coordinates(local.fill_like(0u64)?, &["x"]),
                x,
                mesh.clone(),
                sharding.clone(),
                sharding.clone(),
                ShardMapOptions::new(),
            )?)
        })?;
        assert_eq!(
            module,
            indoc! {r#"
                module {
                  sdy.mesh @mesh = <["x"=2, "y"=2]>
                  func.func @main(%arg0: tensor<4xui64> {sdy.sharding = #sdy.sharding<@mesh, [{"x", "y"}]>}) -> (tensor<4xui64> {sdy.sharding = #sdy.sharding<@mesh, [{"x", "y"}]>}) {
                    %0 = sdy.manual_computation() in_shardings=[] out_shardings=[<@mesh, [{"x", "y"}]>] manual_axes={"x", "y"} () {
                      %c = stablehlo.constant dense<0> : tensor<ui64>
                      %1 = stablehlo.broadcast_in_dim %c, dims = [] : (tensor<ui64>) -> tensor<1xui64>
                      %2 = stablehlo.partition_id : tensor<ui32>
                      %3 = stablehlo.convert %2 : (tensor<ui32>) -> tensor<ui64>
                      %c_0 = stablehlo.constant dense<2> : tensor<ui64>
                      %4 = stablehlo.divide %3, %c_0 : tensor<ui64>
                      %c_1 = stablehlo.constant dense<2> : tensor<ui64>
                      %5 = stablehlo.remainder %4, %c_1 : tensor<ui64>
                      %6 = stablehlo.broadcast_in_dim %5, dims = [] : (tensor<ui64>) -> tensor<1xui64>
                      %7 = stablehlo.add %1, %6 : tensor<1xui64>
                      sdy.return %7 : tensor<1xui64>
                    } : () -> tensor<4xui64>
                    return %0 : tensor<4xui64>
                  }
                }
                "#},
        );
        assert_eq!(values, vec![0, 0, 1, 1]);
        Ok(())
    }

    #[test]
    fn test_axis_index_operation_lower_executes_device_coordinates_on_cpu() -> Result<(), Error> {
        // Device `(x, y)` holds element `4 * x + y` of a map over a 2x4 mesh and adds `10 * x + y` to it, for any order
        // in which the device mesh lists the devices, because `partition_id` is the position of the executing device in
        // that order, and whether or not the map checks manual variation.
        let mesh = LogicalMesh::new(vec![
            MeshAxis::new("x", 2, MeshAxisType::Manual)?,
            MeshAxis::new("y", 4, MeshAxisType::Manual)?,
        ])?;
        let sharding = Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x", "y"])])?;
        for (device_order, options) in [
            ([0, 1, 2, 3, 4, 5, 6, 7], ShardMapOptions::new()),
            ([7, 2, 5, 0, 3, 6, 1, 4], ShardMapOptions::new()),
            ([0, 1, 2, 3, 4, 5, 6, 7], ShardMapOptions::new().with_check_manual_variation(false)),
        ] {
            let (_, values) = execute_on_cpu(&sharding, &device_order, |x| {
                Ok(shard_map(
                    |local: ArrayTracer| add_coordinates(local, &["x", "y"]),
                    x,
                    mesh.clone(),
                    sharding.clone(),
                    sharding.clone(),
                    options,
                )?)
            })?;
            assert_eq!(values, vec![0, 1001, 2002, 3003, 4010, 5011, 6012, 7013]);
        }

        // An axis of size one has coordinate zero, whether it is the minor or the major axis of the mesh.
        for mesh in [
            LogicalMesh::new(vec![
                MeshAxis::new("x", 4, MeshAxisType::Manual)?,
                MeshAxis::new("y", 1, MeshAxisType::Manual)?,
            ])?,
            LogicalMesh::new(vec![
                MeshAxis::new("y", 1, MeshAxisType::Manual)?,
                MeshAxis::new("x", 4, MeshAxisType::Manual)?,
            ])?,
        ] {
            let sharding = Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x", "y"])])?;
            let (_, values) = execute_on_cpu(&sharding, &[0, 1, 2, 3], |x| {
                Ok(shard_map(
                    |local: ArrayTracer| add_coordinates(local, &["x", "y"]),
                    x,
                    mesh.clone(),
                    sharding.clone(),
                    sharding.clone(),
                    ShardMapOptions::new(),
                )?)
            })?;
            assert_eq!(values, vec![0, 1010, 2020, 3030]);
        }

        // A partially manual map over `x` alone strides over the free axis `y` too, because `partition_id` counts
        // every device of the mesh, whether `y` is an auto axis or a manual axis that the map leaves free, and whether
        // `y` is the minor or the major axis.
        for (mesh, options) in [
            (
                LogicalMesh::new(vec![
                    MeshAxis::new("x", 2, MeshAxisType::Manual)?,
                    MeshAxis::new("y", 2, MeshAxisType::Auto)?,
                ])?,
                ShardMapOptions::new(),
            ),
            (
                LogicalMesh::new(vec![
                    MeshAxis::new("y", 2, MeshAxisType::Auto)?,
                    MeshAxis::new("x", 2, MeshAxisType::Manual)?,
                ])?,
                ShardMapOptions::new(),
            ),
            (
                LogicalMesh::new(vec![
                    MeshAxis::new("x", 2, MeshAxisType::Manual)?,
                    MeshAxis::new("y", 2, MeshAxisType::Manual)?,
                ])?,
                ShardMapOptions::new().with_manual_axes(["x"]),
            ),
        ] {
            let sharding = Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x"])])?;
            let (_, values) = execute_on_cpu(&sharding, &[0, 1, 2, 3], |x| {
                Ok(shard_map(
                    |local: ArrayTracer| add_coordinates(local, &["x"]),
                    x,
                    mesh.clone(),
                    sharding.clone(),
                    sharding.clone(),
                    options,
                )?)
            })?;
            assert_eq!(values, vec![0, 1000, 2001, 3001]);
        }

        // A map over `y` nested in a map over `x` reads the coordinates along both axes. Device `(x, y)` holds element
        // `2 * x + y`.
        let mesh = LogicalMesh::new(vec![
            MeshAxis::new("x", 2, MeshAxisType::Manual)?,
            MeshAxis::new("y", 2, MeshAxisType::Manual)?,
        ])?;
        let along_x = Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x"])])?;
        let along_y = Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["y"])])?;
        let (_, values) = execute_on_cpu(&along_x, &[3, 2, 1, 0], |x| {
            Ok(shard_map(
                |outer: ArrayTracer| {
                    Ok(shard_map(
                        |local: ArrayTracer| add_coordinates(local, &["x", "y"]),
                        outer,
                        mesh.clone(),
                        along_y.clone(),
                        along_y.clone(),
                        ShardMapOptions::new(),
                    )?)
                },
                x,
                mesh.clone(),
                along_x.clone(),
                along_x.clone(),
                ShardMapOptions::new().with_manual_axes(["x"]),
            )?)
        })?;
        assert_eq!(values, vec![0, 1001, 2010, 3011]);
        Ok(())
    }

    #[test]
    fn test_axis_index_operation_lower_accepts_free_axes_retyped_by_auto_axes() -> Result<(), Error> {
        // Inside a `shard_map` over `x`, `auto_axes` retypes only the free axis `y`, so the `axis_index` along `x` that
        // it stages records the retyped mesh while its binder records the mesh with `y` explicit. Both meshes make the
        // same axes manual, so the coordinate is computed over the mesh of the binder.
        let mesh = LogicalMesh::new(vec![
            MeshAxis::new("x", 2, MeshAxisType::Manual)?,
            MeshAxis::new("y", 2, MeshAxisType::Explicit)?,
        ])?;
        let input_type = ArrayType::new_static(DataType::F32, [4, 2]);
        let input_sharding =
            Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x"]), ShardingDimension::sharded(["y"])])?;
        let local_sharding =
            Sharding::new(mesh.clone(), vec![ShardingDimension::replicated(), ShardingDimension::sharded(["y"])])?;

        let module = shard_map_module::<_, ArrayType, ArrayType>(
            |_, input| {
                Ok(auto_axes(
                    |input: ArrayTracer| {
                        let coordinate = input.domain().axis_index("x")?.convert_element_type(DataType::F32)?;
                        input.add(&coordinate)
                    },
                    input,
                    Some(&["y"]),
                    local_sharding.clone(),
                )?)
            },
            input_type.clone(),
            mesh.clone(),
            input_sharding.clone(),
            input_sharding.clone(),
            ShardMapOptions::new(),
        )?;
        assert_eq!(
            module,
            indoc! {r#"
                module {
                  sdy.mesh @mesh = <["x"=2, "y"=2]>
                  func.func @main(%arg0: tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>}) -> (tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>}) {
                    %0 = sdy.manual_computation(%arg0) in_shardings=[<@mesh, [{"x"}, {"y", ?}]>] out_shardings=[<@mesh, [{"x"}, {"y", ?}]>] manual_axes={"x"} (%arg1: tensor<2x2xf32>) {
                      %1 = sdy.sharding_constraint %arg1 <@mesh, [{?}, {?}]> : tensor<2x2xf32>
                      %2 = sdy.manual_computation() in_shardings=[] out_shardings=[<@mesh, []>] manual_axes={"y"} () {
                        %7 = stablehlo.partition_id : tensor<ui32>
                        %8 = stablehlo.convert %7 : (tensor<ui32>) -> tensor<ui64>
                        %c = stablehlo.constant dense<2> : tensor<ui64>
                        %9 = stablehlo.divide %8, %c : tensor<ui64>
                        %c_0 = stablehlo.constant dense<2> : tensor<ui64>
                        %10 = stablehlo.remainder %9, %c_0 : tensor<ui64>
                        sdy.return %10 : tensor<ui64>
                      } : () -> tensor<ui64>
                      %3 = stablehlo.convert %2 : (tensor<ui64>) -> tensor<f32>
                      %4 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<2x2xf32>
                      %5 = stablehlo.add %1, %4 : tensor<2x2xf32>
                      %6 = sdy.sharding_constraint %5 <@mesh, [{}, {"y"}]> : tensor<2x2xf32>
                      sdy.return %6 : tensor<2x2xf32>
                    } : (tensor<4x2xf32>) -> tensor<4x2xf32>
                    return %0 : tensor<4x2xf32>
                  }
                }
            "#},
        );

        Ok(())
    }

    #[test]
    fn test_axis_index_operation_lower_rejects_missing_checked_mesh_metadata() -> Result<(), Error> {
        let mesh = test_manual_mesh("x", 2);
        let module = shard_map_module::<_, ArrayType, ArrayType>(
            |_, input| Ok(input.domain().bind(AxisIndexOperation::new("x".to_string()), Vec::new(), &[])?.remove(0)),
            test_vector_type(4),
            mesh.clone(),
            Sharding::replicated(mesh.clone(), 1),
            Sharding::replicated(mesh, 0),
            ShardMapOptions::new(),
        );
        assert!(matches!(
            module,
            Err(Error::Core(core_error)) if matches!(
                core_error.as_ref(),
                CoreError::Program(ProgramError::MalformedProgram(message))
                    if *message == "`axis_index` requires mesh metadata inside a manual region",
            ),
        ));
        Ok(())
    }

    #[test]
    fn test_axis_index_operation_lower_rejects_tracked_mesh_metadata_in_unchecked_maps() -> Result<(), Error> {
        // The frontend rejects such a map before it is lowered, so the instruction is lowered directly.
        let mesh = test_manual_mesh("x", 2);
        let boundary = ShardMapBoundary::new(mesh.clone(), Vec::new(), Vec::new(), Vec::new())
            .map_err(ProgramError::from)?
            .with_check_manual_variation(false);
        let operation = AxisIndexOperation::new("x".to_string()).with_mesh(mesh);
        let output_types = operation.infer_output_types(&[], &[]).map_err(ProgramError::from)?;
        let context = MlirContext::new();
        let location = context.unknown_location();
        let module = context.module(location)?;
        let body = module.body()?;
        let lowering_context: LoweringContext =
            LoweringContext::new(ProgramLoweringContext::new(), body, location.as_ref());
        let mut lowering_context: LoweringContext = lowering_context.enter_manual_region(boundary, body);
        assert!(matches!(
            operation.lower(&mut lowering_context, &[], &[], &output_types),
            Err(Error::Core(core_error)) if matches!(
                core_error.as_ref(),
                CoreError::Program(ProgramError::MalformedProgram(message))
                    if *message == "`axis_index` cannot use tracked mesh metadata inside an unchecked manual binding",
            ),
        ));
        Ok(())
    }

    #[test]
    fn test_lower_axis_index() -> Result<(), Error> {
        let mesh = LogicalMesh::new(vec![
            MeshAxis::new("x", 2, MeshAxisType::Manual)?,
            MeshAxis::new("y", 2, MeshAxisType::Manual)?,
        ])?;
        let boundary = ShardMapBoundary::new(mesh, Vec::new(), Vec::new(), Vec::new()).map_err(ProgramError::from)?;
        let context = MlirContext::new();
        let location = context.unknown_location();
        let module = context.module(location)?;
        let body = module.body()?;
        let lowering_context: LoweringContext =
            LoweringContext::new(ProgramLoweringContext::new(), body, location.as_ref());
        let lowering_context: LoweringContext = lowering_context.enter_manual_region(boundary, body);
        let operation = AxisIndexOperation::new("y".to_string());
        lower_axis_index(&operation, &lowering_context, &mut module.body()?, &context, location.as_ref())?;
        // The minor axis `y` of the 2x2 mesh has unit stride, so the coordinate needs only the remainder.
        assert_eq!(
            module.to_string(),
            indoc! {"
                module {
                  %0 = stablehlo.partition_id : tensor<ui32>
                  %1 = stablehlo.convert %0 : (tensor<ui32>) -> tensor<ui64>
                  %c = stablehlo.constant dense<2> : tensor<ui64>
                  %2 = stablehlo.remainder %1, %c : tensor<ui64>
                }
            "},
        );
        Ok(())
    }

    #[test]
    fn test_lower_axis_index_rejects_unbound_axes() -> Result<(), Error> {
        let context = MlirContext::new();
        let location = context.unknown_location();
        let module = context.module(location)?;
        let body = module.body()?;
        let lowering_context: LoweringContext =
            LoweringContext::new(ProgramLoweringContext::new(), body, location.as_ref());
        let operation = AxisIndexOperation::new("y".to_string());
        let lower = |lowering_context: &LoweringContext| {
            lower_axis_index(&operation, lowering_context, &mut body.clone(), &context, location.as_ref())
        };

        // Outside every manual region there is no device coordinate to read.
        assert!(matches!(
            lower(&lowering_context),
            Err(Error::Core(core_error)) if matches!(
                core_error.as_ref(),
                CoreError::Program(ProgramError::UnsupportedOperation { message })
                    if *message == "`axis_index` for axis `y` can only be lowered inside a `shard_map` manual region",
            ),
        ));

        // A manual region that does not bind the axis cannot resolve it either.
        let boundary = ShardMapBoundary::new(test_manual_mesh("x", 2), Vec::new(), Vec::new(), Vec::new())
            .map_err(ProgramError::from)?;
        let lowering_context: LoweringContext = lowering_context.enter_manual_region(boundary, body);
        assert!(matches!(
            lower(&lowering_context),
            Err(Error::Core(core_error)) if matches!(
                core_error.as_ref(),
                CoreError::Program(ProgramError::UnsupportedOperation { message })
                    if *message
                        == "`axis_index` for axis `y` cannot lower inside this `shard_map` manual region because the \
                            region does not bind that axis as a manual mesh axis",
            ),
        ));
        assert_eq!(module.to_string(), "module {\n}\n");
        Ok(())
    }
}
