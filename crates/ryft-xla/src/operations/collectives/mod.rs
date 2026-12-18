use ryft_core::{
    ArrayType, CollectiveAxes, Dimension, LogicalMesh, Operation as CoreOperation, ProgramError,
    SHARD_MAP_OPERATION_NAME, TypeError,
};
use ryft_mlir::dialects::stable_hlo;
use ryft_mlir::{
    Block, BlockRef, Context as MlirContext, LocationRef, Operation as MlirOperation, Value as MlirValue, ValueRef,
};

use crate::{ArrayTypeLoweringExtension, Error, LoweringContext, Type};

pub mod axis_index;
pub mod parallel_all_gather;
pub mod parallel_all_to_all;
pub mod parallel_broadcast;
pub mod parallel_cast;
pub mod parallel_permute;
pub mod parallel_ragged_all_to_all;
pub mod parallel_reduce;
pub mod parallel_sum_scatter;
pub mod parallel_vary;

/// Resolves the manual regions that bind the axes of a collective from a [`LoweringContext`] and derives what the
/// lowering of the collective needs from them (i.e., its mesh, the validation of its recorded types against the policy
/// of its binders, and its replica groups). The context records the enclosing manual regions, and what they mean
/// for a collective is defined here, next to the lowerings of the collectives that use it.
pub(crate) trait CollectiveLoweringExtension {
    /// Resolves a collective's actual manual binder and checks any payload mesh against it before communication, and
    /// returns the mesh over which the collective's types are expressed. A payload mesh is accepted when it has the
    /// binder mesh's topology and makes the same axes manual (i.e., when [`LogicalMesh::has_same_manual_axes`] holds),
    /// because `auto_axes` and `explicit_axes` retype only the free axes of a manual region, and it is then the
    /// returned mesh. A payload without a mesh yields the binder mesh and is valid only when the owning operation's
    /// inference accepts that binder. Both meshes share their topology, so either one determines axis sizes and replica
    /// groups.
    fn checked_collective_mesh<'o, A: Into<CollectiveAxes>>(
        &'o self,
        operation_name: &str,
        axis_name: A,
        axis_size: usize,
        payload_mesh: Option<&'o LogicalMesh>,
    ) -> Result<&'o LogicalMesh, Error>;

    /// Revalidates a collective against the policy of its actual enclosing binder before it emits cross-device
    /// communication. A checked binder passes the mesh that [`Self::checked_collective_mesh`] returns to
    /// `infer_output_types`. That is the payload mesh when the payload records one, because it may retype the free axes
    /// of the binder mesh (e.g., inside `auto_axes`) and the recorded `output_types` are expressed over it. Otherwise,
    /// it is the binder mesh, so a mesh-free payload cannot bypass the binder's variation and pending sum contract.
    /// An unchecked binder requires an ordinary mesh-free payload and passes `None`, preserving ordinary collective
    /// inference and adjoints. In either mode, inference must reproduce the recorded `output_types`, and the physical
    /// mesh and participant count remain checked.
    ///
    /// # Errors
    ///
    /// Returns an [`Error`] if no enclosing manual region binds `axis_name`, if the recorded axis size disagrees with
    /// that region, if a payload mesh differs from that region's mesh in its topology or in the axes it makes manual,
    /// if a tracked payload is used in an unchecked binding, if re-inference fails, or if it produces different output
    /// types.
    fn validate_manual_collective<T: PartialEq, A: Into<CollectiveAxes>>(
        &self,
        operation_name: &str,
        axis_name: A,
        axis_size: usize,
        payload_mesh: Option<&LogicalMesh>,
        output_types: &[T],
        infer_output_types: impl FnOnce(Option<&LogicalMesh>) -> Result<Vec<T>, TypeError>,
    ) -> Result<(), Error>;

    /// Resolves the physical replica groups of the named axes inside enclosing `shard_map` manual regions and returns
    /// the groups together with the number of participants per group. Device IDs are row-major in mesh axis order.
    /// Each fixed coordinate of the other axes contributes one full group. The positions within that group linearize
    /// the named axes in the given order, with the first name major (refer to [`CollectiveAxes`]). When supplied,
    /// `axis_index_groups` selects ordered subgroups by their positions within each full group. If
    /// `recorded_axis_size` is `None`, the enclosing mesh supplies the full size.
    ///
    /// # Errors
    ///
    /// Returns an error for empty or unbound axis names, incompatible binding mesh topologies, a recorded axis size
    /// that differs from the full combined mesh axis size, or a subgroup member outside that size.
    fn replica_groups<A: Into<CollectiveAxes>>(
        &self,
        axis_name: A,
        recorded_axis_size: Option<usize>,
        axis_index_groups: Option<&[Vec<usize>]>,
    ) -> Result<(Vec<Vec<usize>>, usize), Error>;
}

impl<O: CoreOperation<Type = Type>> CollectiveLoweringExtension for LoweringContext<'_, '_, '_, O> {
    fn checked_collective_mesh<'o, A: Into<CollectiveAxes>>(
        &'o self,
        operation_name: &str,
        axis_name: A,
        axis_size: usize,
        payload_mesh: Option<&'o LogicalMesh>,
    ) -> Result<&'o LogicalMesh, Error> {
        // Resolve the binding and recorded size first, preserving the replica group diagnostics and the nearest
        // enclosing binder when another manual region shadows the axis name. That resolution also requires every
        // named axis to be bound on one mesh.
        let axis_name = axis_name.into();

        self.replica_groups(&axis_name, Some(axis_size), None)?;

        let first_axis_name = &axis_name.names()[0];
        let axis_region = self.manual_axis_region(first_axis_name).ok_or_else(|| ProgramError::UnsupportedOperation {
            message: format!(
                "collective over axis `{first_axis_name}` cannot lower inside this `{SHARD_MAP_OPERATION_NAME}` manual \
                 region because the region does not bind that axis as a manual mesh axis",
            ),
        })?;
        let mesh = axis_region.mesh();

        match payload_mesh {
            Some(payload_mesh) if payload_mesh.has_same_manual_axes(mesh) => Ok(payload_mesh),
            Some(_) => Err(ProgramError::MalformedProgram(format!(
                "`{operation_name}` operation mesh does not match the enclosing manual axis `{axis_name}` mesh",
            ))
            .into()),
            None => Ok(mesh),
        }
    }

    fn validate_manual_collective<T: PartialEq, A: Into<CollectiveAxes>>(
        &self,
        operation_name: &str,
        axis_name: A,
        axis_size: usize,
        payload_mesh: Option<&LogicalMesh>,
        output_types: &[T],
        infer_output_types: impl FnOnce(Option<&LogicalMesh>) -> Result<Vec<T>, TypeError>,
    ) -> Result<(), Error> {
        let axis_name = axis_name.into();
        let mesh = self.checked_collective_mesh(operation_name, &axis_name, axis_size, payload_mesh)?;
        let checks_manual_variation = |axis_name: &String| {
            self.manual_axis_region(axis_name).map(|region| region.checks_manual_variation()).ok_or_else(|| {
                ProgramError::UnsupportedOperation {
                    message: format!(
                        "collective over axis `{axis_name}` cannot lower inside this `{SHARD_MAP_OPERATION_NAME}` \
                         manual region because the region does not bind that axis as a manual mesh axis",
                    ),
                }
            })
        };
        let checked = checks_manual_variation(&axis_name.names()[0])?;

        if axis_name
            .names()
            .iter()
            .map(checks_manual_variation)
            .collect::<Result<Vec<_>, _>>()?
            .into_iter()
            .any(|axis_checked| axis_checked != checked)
        {
            return Err(ProgramError::MalformedProgram(format!(
                "`{operation_name}` axes `{axis_name}` must agree on whether their bindings check manual variation",
            ))
            .into());
        }

        if !checked && payload_mesh.is_some() {
            return Err(ProgramError::MalformedProgram(format!(
                "`{operation_name}` cannot use tracked mesh metadata inside an unchecked manual binding",
            ))
            .into());
        }

        if infer_output_types(checked.then_some(mesh)).map_err(ProgramError::from)? != output_types {
            return Err(ProgramError::MalformedProgram(format!(
                "`{operation_name}` output types do not match the enclosing manual mesh contract",
            ))
            .into());
        }

        Ok(())
    }

    fn replica_groups<A: Into<CollectiveAxes>>(
        &self,
        axis_name: A,
        recorded_axis_size: Option<usize>,
        axis_index_groups: Option<&[Vec<usize>]>,
    ) -> Result<(Vec<Vec<usize>>, usize), Error> {
        let axis_name = axis_name.into();
        let (mesh_groups, mesh_axis_size) = mesh_axis_replica_groups(self, &axis_name)?;
        if let Some(axis_size) = recorded_axis_size.filter(|&axis_size| axis_size != mesh_axis_size) {
            return Err(ProgramError::MalformedProgram(format!(
                "collective over axis `{axis_name}` records size {axis_size}, but the enclosing mesh axis has size \
                 {mesh_axis_size}",
            ))
            .into());
        }

        let Some(axis_index_groups) = axis_index_groups else {
            return Ok((mesh_groups, mesh_axis_size));
        };

        let group_size = axis_index_groups.first().map(Vec::len).unwrap_or(0);
        let mut replica_groups = Vec::with_capacity(mesh_groups.len() * axis_index_groups.len());
        for mesh_group in mesh_groups {
            for axis_index_group in axis_index_groups {
                replica_groups.push(
                    axis_index_group
                        .iter()
                        .map(|&index| {
                            mesh_group.get(index).copied().ok_or_else(|| {
                                ProgramError::MalformedProgram(format!(
                                    "collective over axis `{axis_name}` has group member {index} outside axis size \
                                     {mesh_axis_size}",
                                ))
                            })
                        })
                        .collect::<Result<Vec<_>, _>>()?,
                );
            }
        }

        Ok((replica_groups, group_size))
    }
}

/// Enumerates the full mesh-axis groups that grouped and ungrouped collectives use. Binding meshes may
/// differ in axis types and must agree on topology.
fn mesh_axis_replica_groups<O: CoreOperation<Type = Type>>(
    context: &LoweringContext<'_, '_, '_, O>,
    axis_names: &CollectiveAxes,
) -> Result<(Vec<Vec<usize>>, usize), Error> {
    if axis_names.names().is_empty() {
        return Err(ProgramError::MalformedProgram("collective requires at least one axis name".to_string()).into());
    }

    if context.manual_shard_map_boundary().is_none() {
        return Err(ProgramError::UnsupportedOperation {
            message: format!(
                "collective over axis `{axis_names}` can only be lowered inside a `{SHARD_MAP_OPERATION_NAME}` \
                 manual region",
            ),
        }
        .into());
    }

    let mut mesh = None;
    let mut named_axes = Vec::with_capacity(axis_names.names().len());
    for axis_name in axis_names.names() {
        let axis_binding = context.manual_axis_region(axis_name).and_then(|region| {
            let mesh = region.mesh();
            mesh.axis_index(axis_name).map(|axis_index| (mesh, axis_index))
        });
        let Some((axis_mesh, axis_index)) = axis_binding else {
            return Err(ProgramError::UnsupportedOperation {
                message: format!(
                    "collective over axis `{axis_name}` cannot lower inside this `{SHARD_MAP_OPERATION_NAME}` \
                     manual region because the region does not bind that axis as a manual mesh axis",
                ),
            }
            .into());
        };

        match mesh {
            None => mesh = Some(axis_mesh),
            Some(mesh) if mesh.has_same_topology(axis_mesh) => {}
            Some(_) => {
                return Err(ProgramError::MalformedProgram(format!(
                    "collective over axes `{axis_names}` spans manual regions whose meshes have different \
                     topologies",
                ))
                .into());
            }
        }
        named_axes.push(axis_index);
    }

    let Some(mesh) = mesh else {
        return Err(ProgramError::MalformedProgram("collective requires at least one axis name".to_string()).into());
    };

    let axis_sizes: Vec<usize> = mesh.axes().iter().map(|axis| axis.size()).collect();
    let strides = (0..axis_sizes.len()).map(|axis| axis_sizes[axis + 1..].iter().product()).collect::<Vec<usize>>();
    let axis_size: usize = named_axes.iter().map(|axis| axis_sizes[*axis]).product();
    let device_count: usize = axis_sizes.iter().product();
    let mut replica_groups: Vec<Vec<usize>> = Vec::with_capacity(device_count / axis_size);
    for device in 0..device_count {
        // A device is a group base exactly when its coordinates along the named axes are zero.
        if named_axes.iter().all(|axis| (device / strides[*axis]) % axis_sizes[*axis] == 0) {
            replica_groups.push(
                (0..axis_size)
                    .map(|mut position| {
                        let mut member = device;
                        for axis in named_axes.iter().rev() {
                            member += (position % axis_sizes[*axis]) * strides[*axis];
                            position /= axis_sizes[*axis];
                        }
                        member
                    })
                    .collect(),
            );
        }
    }

    Ok((replica_groups, axis_size))
}

/// Reshapes `value`, a native collective result with one more static axis of extent one than `output_array_type`, into
/// `output_array_type`, which removes that axis and keeps every remaining dimension, including the dynamic ones.
fn collapse_singleton_axis<'b, 'c: 'b, 't: 'c>(
    value: ValueRef<'b, 'c, 't>,
    output_array_type: &ArrayType,
    block: &mut BlockRef<'b, 'c, 't>,
    mlir_context: &'c MlirContext<'t>,
    location: LocationRef<'c, 't>,
) -> Result<ValueRef<'b, 'c, 't>, Error> {
    let output_type = output_array_type.lower(mlir_context, location)?;
    let reshape = block.append_operation(stable_hlo::reshape_with_output_type(value, output_type, location)?)?;
    Ok(reshape.result(0)?.as_ref())
}

/// Sets the runtime extent of every dynamic axis of `output_type` on `result`, a native collective result, from
/// `extents`, which holds one explicit dimension input per output axis in axis order. The extents of static axes are
/// ignored, because the native result already has them.
///
/// # Errors
///
/// Returns [`ProgramError::InvalidInputCount`] if `extents` does not hold one extent per axis of `output_type`.
fn refine_collective_result_dimensions<'b, 'c: 'b, 't: 'c>(
    mut result: ValueRef<'b, 'c, 't>,
    extents: &[ValueRef<'b, 'c, 't>],
    output_type: &ArrayType,
    block: &mut BlockRef<'b, 'c, 't>,
    mlir_context: &'c MlirContext<'t>,
    location: LocationRef<'c, 't>,
) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
    if output_type.rank() != extents.len() {
        return Err(ProgramError::InvalidInputCount { expected: output_type.rank(), actual: extents.len() }.into());
    }

    let i32_scalar_type = mlir_context.tensor_type(mlir_context.signless_integer_type(32), &[], None, location)?;
    let output_tensor_type = output_type.lower(mlir_context, location)?;
    for (axis, &extent) in extents.iter().enumerate() {
        if !matches!(output_type.shape().dimensions()[axis], Dimension::Dynamic(_)) {
            continue;
        }

        let extent = block.append_operation(stable_hlo::convert(extent, i32_scalar_type, location)?)?;
        let extent = extent.result(0)?.as_ref();
        let refined = block.append_operation(stable_hlo::set_dimension_size(
            result,
            extent,
            output_tensor_type,
            axis,
            location,
        )?)?;
        result = refined.result(0)?.as_ref();
    }

    Ok(vec![result])
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use ryft_core::{
        Array as CoreArray, ArrayOperation, CollectiveOptions, DataType, Device, DeviceMesh, DomainTracingContext,
        Error as CoreError, LinearizationTracer, MeshAxis, MeshAxisType, ParallelAllGather,
        ParallelAllGatherOutputVariance, ParallelAllToAll, ParallelPermute, ParallelSumScatter, ProjectedValue, Shape,
        ShardMapBoundary, ShardMapOptions, Sharding, ShardingDimension, Typed, ValueProjection,
        differentiate_in_parent_at, shard_map,
    };
    use ryft_mlir::Location;
    use ryft_pjrt::{BufferType, Program};

    use crate::lowering::contexts::ProgramLoweringContext;
    use crate::lowering::tests::{dynamic_dimension, static_sharded_array_type, test_manual_mesh};
    use crate::operations::Operation;
    use crate::operations::tests::execute_inputs_on_cpu_devices;
    use crate::sessions::tests::read_sharded_f32_array;
    use crate::tests::{cpu_client, test_compilation_options, values_from_bytes, values_to_bytes};
    use crate::{
        Array, ArrayTracer, CompilationOptions, ExecutionArguments, FromPjrt, LowerableOperation, LoweringOptions,
        ProgramLoweringExtension, Session, TracedProgram, Tracer, trace_with_context,
    };

    use super::*;

    /// Returns a lowering context of a new program that emits into `block` inside the manual regions of `boundaries`,
    /// ordered from outermost to innermost.
    pub(super) fn manual_lowering_context<'b, 'c, 't>(
        context: &'c MlirContext<'t>,
        block: BlockRef<'b, 'c, 't>,
        boundaries: impl IntoIterator<Item = ShardMapBoundary>,
    ) -> LoweringContext<'b, 'c, 't, Operation> {
        let lowering_context =
            LoweringContext::new(ProgramLoweringContext::new(), block, context.unknown_location().as_ref());
        boundaries
            .into_iter()
            .fold(lowering_context, |lowering_context, boundary| lowering_context.enter_manual_region(boundary, block))
    }

    /// Lowers a local state cast and verifies that it remains the identity on the input SSA value without allocating
    /// a collective channel or emitting a new instruction.
    pub(super) fn lower_state_cast(
        operation: &ArrayOperation<CoreArray>,
        boundaries: impl IntoIterator<Item = ShardMapBoundary>,
        input_type: ArrayType,
        output_types: &[ArrayType],
    ) -> Result<(), Error> {
        let context = MlirContext::new();
        let location = context.unknown_location();
        let tensor_type = input_type.lower(&context, location)?;
        let block = context.block(&[(tensor_type, location)]);
        let input = block.argument(0)?.as_ref();
        let mut lowering_context = manual_lowering_context(&context, block.as_ref(), boundaries);
        let program_context = lowering_context.program().clone();
        let result = operation.lower(&mut lowering_context, &[input], &[input_type], output_types);
        assert_eq!(program_context.allocate_channel_id(), 1);
        assert!(block.operations()?.collect::<Result<Vec<_>, _>>()?.is_empty());
        let outputs = result?;
        assert_eq!(outputs, vec![input]);
        Ok(())
    }

    /// Stages `body` inside a `shard_map` over the mesh of `input_sharding` on `input`, which `input_sharding` places
    /// on the way in, executes it on CPU devices listed in mesh order, and returns the logical output value, which
    /// `output_sharding` places on the way out.
    pub(super) fn execute_shard_map_on_cpu(
        body: impl Fn(ArrayTracer) -> Result<ArrayTracer, ProgramError>,
        input: &CoreArray,
        input_sharding: &Sharding,
        output_sharding: &Sharding,
    ) -> Result<CoreArray, Error> {
        let mesh = input_sharding.mesh().clone();
        let client = cpu_client(mesh.device_count());
        let devices = client.addressable_devices()?;
        let devices = devices.iter().map(Device::from_pjrt).collect::<Result<_, _>>()?;
        let device_mesh = DeviceMesh::new(mesh.clone(), devices)?;
        let input_type = input.r#type().into_owned().with_sharding(input_sharding.clone())?;
        let (_, program) = DomainTracingContext::<Session>::trace(
            |inputs: Vec<Tracer>| {
                let input = ValueProjection::<ArrayType>::into_projected(inputs[0].clone())?;
                let options = ShardMapOptions::new();
                let output =
                    shard_map(&body, input, mesh.clone(), input_sharding.clone(), output_sharding.clone(), options)?;
                Ok(vec![output.into_value()])
            },
            vec![Type::Array(input_type.clone())],
        )?;
        let session = Session::builder().client(client).build()?;
        let input = Array::from_host_buffer(&session, input_type, device_mesh.clone(), None, input.logical_bytes())?;
        let program =
            session.compile_program(&session.lower_program(&program, 0, &CompilationOptions::new(device_mesh))?)?;
        let output = session.execute_using_arrays(&program, vec![input])?.remove(0);
        Ok(CoreArray::from_logical_bytes(output.r#type().into_owned(), &output.copy_to_host_bytes()?)?)
    }

    /// Local array passed to a collective while linearizing its `shard_map` body.
    type LinearizedArray = ProjectedValue<ArrayType, LinearizationTracer<DomainTracingContext<Session>>>;

    /// Executes a tiled collective and its pullback over groups `[0, 2]` and `[3, 1]` on four CPU devices. Both global
    /// arrays are sharded on the leading dimension. The primal and input cotangent are returned in mesh order.
    fn execute_grouped_collective_vjp_on_cpu(
        input_shape: &[usize],
        output_shape: &[usize],
        collective: fn(LinearizedArray, CollectiveOptions) -> Result<LinearizedArray, ProgramError>,
    ) -> Result<(Vec<f32>, Vec<f32>), Error> {
        let client = cpu_client(4);
        let session = Session::builder().client(client).build()?;
        let mesh = test_manual_mesh("x", 4);
        let devices = client.addressable_devices()?.iter().map(Device::from_pjrt).collect::<Result<_, _>>()?;
        let device_mesh = DeviceMesh::new(mesh.clone(), devices)?;
        let mut dimensions = vec![ShardingDimension::replicated(); input_shape.len()];
        dimensions[0] = ShardingDimension::sharded(["x"]);
        let sharding = Sharding::new(mesh.clone(), dimensions)?;
        let input_type = static_sharded_array_type(DataType::F32, input_shape, sharding.clone());
        let output_type = static_sharded_array_type(DataType::F32, output_shape, sharding.clone());
        let (_, program) = DomainTracingContext::<Session>::trace(
            |inputs: Vec<Tracer>| {
                let input = ValueProjection::<ArrayType>::into_projected(inputs[0].clone())?;
                let seed = ValueProjection::<ArrayType>::into_projected(inputs[1].clone())?;
                let (primal, cotangent) = shard_map(
                    |(input, seed): (ArrayTracer, ArrayTracer)| {
                        let options = CollectiveOptions::tiled().with_axis_index_groups(vec![vec![0, 2], vec![3, 1]]);
                        let (primal, pullback) = differentiate_in_parent_at(input).vjp(|x| collective(x, options))?;
                        Ok((primal, pullback.apply_materialized(seed)?))
                    },
                    (input, seed),
                    mesh,
                    (sharding.clone(), sharding.clone()),
                    (sharding.clone(), sharding),
                    ShardMapOptions::new(),
                )?;
                Ok(vec![primal.into_value(), cotangent.into_value()])
            },
            vec![Type::Array(input_type.clone()), Type::Array(output_type.clone())],
        )?;

        // Give each rank distinct consecutive inputs and seeds so reversing the second group changes both results.
        let inputs = [&input_type, &output_type]
            .into_iter()
            .map(|r#type| {
                let values = (1..=r#type.element_count()?.unwrap()).map(|i| i as f32).collect::<Vec<_>>();
                Array::from_host_buffer(&session, r#type.clone(), device_mesh.clone(), None, values_to_bytes(&values))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let program =
            session.compile_program(&session.lower_program(&program, 0, &CompilationOptions::new(device_mesh))?)?;
        let outputs = session.execute_using_arrays(&program, inputs)?;
        assert_eq!(outputs.len(), 2);
        assert_eq!(outputs[0].r#type().as_ref(), &output_type);
        assert_eq!(outputs[1].r#type().as_ref(), &input_type);
        Ok((read_sharded_f32_array(&outputs[0]), read_sharded_f32_array(&outputs[1])))
    }

    #[test]
    fn test_lowering_context_checked_collective_mesh() -> Result<(), Error> {
        let outer_mesh = test_manual_mesh("x", 2);
        let inner_mesh = test_manual_mesh("x", 3);
        let outer = ShardMapBoundary::new(outer_mesh.clone(), Vec::new(), Vec::new(), Vec::new())
            .map_err(ProgramError::from)?;
        let inner = ShardMapBoundary::new(inner_mesh.clone(), Vec::new(), Vec::new(), Vec::new())
            .map_err(ProgramError::from)?;
        let context = MlirContext::new();
        let block = context.block_with_no_arguments();
        let lowering_context = manual_lowering_context(&context, block.as_ref(), [outer, inner]);
        assert_eq!(lowering_context.checked_collective_mesh("parallel_permute", "x", 3, None)?, &inner_mesh);
        assert!(matches!(
            lowering_context.checked_collective_mesh("parallel_permute", "x", 3, Some(&outer_mesh)),
            Err(Error::Core(core_error)) if matches!(
                core_error.as_ref(),
                CoreError::Program(ProgramError::MalformedProgram(message))
                    if *message
                        == "`parallel_permute` operation mesh does not match the enclosing manual axis `x` \
                            mesh",
            ),
        ));
        assert!(matches!(
            lowering_context.checked_collective_mesh("parallel_permute", "x", 2, Some(&outer_mesh)),
            Err(Error::Core(core_error)) if matches!(
                core_error.as_ref(),
                CoreError::Program(ProgramError::MalformedProgram(message))
                    if *message == "collective over axis `x` records size 2, but the enclosing mesh axis has size 3",
            ),
        ));

        // A payload mesh that retypes only a free axis of the binder mesh (e.g., inside `auto_axes`) is accepted and
        // returned, while a payload mesh that retypes a manual axis or has another topology is still rejected.
        let binder_mesh = LogicalMesh::new(vec![
            MeshAxis::new("x", 2, MeshAxisType::Manual)?,
            MeshAxis::new("y", 2, MeshAxisType::Explicit)?,
        ])?;
        let binder = ShardMapBoundary::new(binder_mesh.clone(), Vec::new(), Vec::new(), Vec::new())
            .map_err(ProgramError::from)?;
        let context = MlirContext::new();
        let block = context.block_with_no_arguments();
        let lowering_context = manual_lowering_context(&context, block.as_ref(), [binder]);
        let free_axis_retyped_mesh = binder_mesh.with_axis_types(["y"], MeshAxisType::Auto)?;
        let manual_axis_retyped_mesh = binder_mesh.with_axis_types(["x"], MeshAxisType::Explicit)?;
        let other_topology_mesh = LogicalMesh::new(vec![
            MeshAxis::new("x", 2, MeshAxisType::Manual)?,
            MeshAxis::new("y", 4, MeshAxisType::Auto)?,
        ])?;
        assert_eq!(lowering_context.checked_collective_mesh("parallel_permute", "x", 2, None)?, &binder_mesh);
        assert_eq!(
            lowering_context.checked_collective_mesh("parallel_permute", "x", 2, Some(&free_axis_retyped_mesh))?,
            &free_axis_retyped_mesh,
        );
        for payload_mesh in [&manual_axis_retyped_mesh, &other_topology_mesh] {
            assert!(matches!(
                lowering_context.checked_collective_mesh("parallel_permute", "x", 2, Some(payload_mesh)),
                Err(Error::Core(core_error)) if matches!(
                    core_error.as_ref(),
                    CoreError::Program(ProgramError::MalformedProgram(message))
                        if *message
                            == "`parallel_permute` operation mesh does not match the enclosing manual axis `x` \
                                mesh",
                ),
            ));
        }
        Ok(())
    }

    #[test]
    fn test_lowering_context_validate_manual_collective() -> Result<(), Error> {
        // A checked binder infers with its mesh, and an unchecked binder infers without one.
        let mesh = test_manual_mesh("x", 2);
        let boundary =
            ShardMapBoundary::new(mesh.clone(), Vec::new(), Vec::new(), Vec::new()).map_err(ProgramError::from)?;
        let context = MlirContext::new();
        let block = context.block_with_no_arguments();
        let checked = manual_lowering_context(&context, block.as_ref(), [boundary.clone()]);
        checked.validate_manual_collective("parallel_permute", "x", 2, None, &[1usize], |inference_mesh| {
            assert_eq!(inference_mesh, Some(&mesh));
            Ok(vec![1])
        })?;
        let unchecked =
            manual_lowering_context(&context, block.as_ref(), [boundary.with_check_manual_variation(false)]);
        unchecked.validate_manual_collective("parallel_permute", "x", 2, None, &[1usize], |inference_mesh| {
            assert_eq!(inference_mesh, None);
            Ok(vec![1])
        })?;
        Ok(())
    }

    #[test]
    fn test_lowering_context_validate_manual_collective_uses_each_axis_owner() -> Result<(), Error> {
        let mesh = LogicalMesh::new(vec![
            MeshAxis::new("x", 2, MeshAxisType::Manual)?,
            MeshAxis::new("y", 2, MeshAxisType::Manual)?,
        ])?;
        let outer = ShardMapBoundary::new(mesh.clone(), Vec::new(), Vec::new(), vec!["x".to_string()])
            .map_err(ProgramError::from)?;
        let inner = ShardMapBoundary::new(mesh.clone(), Vec::new(), Vec::new(), vec!["y".to_string()])
            .map_err(ProgramError::from)?;
        let context = MlirContext::new();
        let block = context.block_with_no_arguments();
        let lowering_context = manual_lowering_context(
            &context,
            block.as_ref(),
            [outer.clone(), inner.clone().with_check_manual_variation(false)],
        );
        lowering_context.validate_manual_collective("parallel_permute", "x", 2, None, &[1usize], |inference_mesh| {
            assert_eq!(inference_mesh, Some(&mesh));
            Ok(vec![1])
        })?;
        lowering_context.validate_manual_collective("parallel_permute", "y", 2, None, &[1usize], |inference_mesh| {
            assert_eq!(inference_mesh, None);
            Ok(vec![1])
        })?;

        let lowering_context =
            manual_lowering_context(&context, block.as_ref(), [outer.with_check_manual_variation(false), inner]);
        lowering_context.validate_manual_collective("parallel_permute", "x", 2, None, &[1usize], |inference_mesh| {
            assert_eq!(inference_mesh, None);
            Ok(vec![1])
        })?;
        lowering_context.validate_manual_collective("parallel_permute", "y", 2, None, &[1usize], |inference_mesh| {
            assert_eq!(inference_mesh, Some(&mesh));
            Ok(vec![1])
        })?;
        Ok(())
    }

    #[test]
    fn test_lowering_context_validate_manual_collective_rejects_tracked_unchecked_payload() -> Result<(), Error> {
        let mesh = test_manual_mesh("x", 2);
        let boundary = ShardMapBoundary::new(mesh.clone(), Vec::new(), Vec::new(), Vec::new())
            .map_err(ProgramError::from)?
            .with_check_manual_variation(false);
        let context = MlirContext::new();
        let block = context.block_with_no_arguments();
        let lowering_context = manual_lowering_context(&context, block.as_ref(), [boundary]);
        let result =
            lowering_context.validate_manual_collective("parallel_permute", "x", 2, Some(&mesh), &[1usize], |_| {
                panic!("tracked payload must be rejected before ordinary inference");
            });
        assert!(matches!(
            result,
            Err(Error::Core(core_error)) if matches!(
                core_error.as_ref(),
                CoreError::Program(ProgramError::MalformedProgram(message))
                    if *message
                        == "`parallel_permute` cannot use tracked mesh metadata inside an unchecked manual \
                            binding",
            ),
        ));
        Ok(())
    }

    #[test]
    fn test_lowering_context_validate_manual_collective_retains_unchecked_validation() -> Result<(), Error> {
        let mesh = test_manual_mesh("x", 2);
        let boundary = ShardMapBoundary::new(mesh.clone(), Vec::new(), Vec::new(), Vec::new())
            .map_err(ProgramError::from)?
            .with_check_manual_variation(false);
        let context = MlirContext::new();
        let block = context.block_with_no_arguments();
        let lowering_context = manual_lowering_context(&context, block.as_ref(), [boundary]);
        let wrong_size =
            lowering_context.validate_manual_collective("parallel_permute", "x", 3, None, &[1usize], |_| {
                panic!("axis size must be validated before ordinary inference");
            });
        assert!(matches!(
            wrong_size,
            Err(Error::Core(core_error)) if matches!(
                core_error.as_ref(),
                CoreError::Program(ProgramError::MalformedProgram(message))
                    if *message == "collective over axis `x` records size 3, but the enclosing mesh axis has size 2",
            ),
        ));

        let other_mesh = test_manual_mesh("x", 3);
        let wrong_mesh = lowering_context.validate_manual_collective(
            "parallel_permute",
            "x",
            2,
            Some(&other_mesh),
            &[1usize],
            |_| {
                panic!("payload mesh must be validated before ordinary inference");
            },
        );
        assert!(matches!(
            wrong_mesh,
            Err(Error::Core(core_error)) if matches!(
                core_error.as_ref(),
                CoreError::Program(ProgramError::MalformedProgram(message))
                    if *message
                        == "`parallel_permute` operation mesh does not match the enclosing manual axis `x` \
                            mesh",
            ),
        ));

        let wrong_outputs =
            lowering_context
                .validate_manual_collective("parallel_permute", "x", 2, None, &[1usize], |_| Ok(vec![2usize]));
        assert!(matches!(
            wrong_outputs,
            Err(Error::Core(core_error)) if matches!(
                core_error.as_ref(),
                CoreError::Program(ProgramError::MalformedProgram(message))
                    if *message == "`parallel_permute` output types do not match the enclosing manual mesh contract",
            ),
        ));
        Ok(())
    }

    #[test]
    fn test_lowering_context_replica_groups() -> Result<(), Error> {
        let mesh = LogicalMesh::new(vec![
            MeshAxis::new("x", 2, MeshAxisType::Manual)?,
            MeshAxis::new("y", 4, MeshAxisType::Manual)?,
        ])?;
        let boundary = ShardMapBoundary::new(mesh, Vec::new(), Vec::new(), Vec::new()).map_err(ProgramError::from)?;
        let context = MlirContext::new();
        let block = context.block_with_no_arguments();
        let lowering_context = manual_lowering_context(&context, block.as_ref(), [boundary]);
        assert_eq!(lowering_context.replica_groups("y", Some(4), None)?, (vec![vec![0, 1, 2, 3], vec![4, 5, 6, 7]], 4));

        // Logical participant groups expand within every fixed coordinate of the other axes, in order.
        assert_eq!(
            lowering_context.replica_groups("y", Some(4), Some(&[vec![0, 2], vec![3, 1]]))?,
            (vec![vec![0, 2], vec![3, 1], vec![4, 6], vec![7, 5]], 2),
        );
        assert!(matches!(
            lowering_context.replica_groups("y", Some(2), None),
            Err(Error::Core(core_error)) if matches!(
                core_error.as_ref(),
                CoreError::Program(ProgramError::MalformedProgram(message))
                    if message == "collective over axis `y` records size 2, but the enclosing mesh axis has size 4",
            ),
        ));
        assert!(matches!(
            lowering_context.replica_groups("y", Some(4), Some(&[vec![0, 4]])),
            Err(Error::Core(core_error)) if matches!(
                core_error.as_ref(),
                CoreError::Program(ProgramError::MalformedProgram(message))
                    if message == "collective over axis `y` has group member 4 outside axis size 4",
            ),
        ));
        Ok(())
    }

    #[test]
    fn test_lowering_context_replica_groups_without_recorded_size() -> Result<(), Error> {
        // Devices are linearized row-major, so device `3 * x + y` has coordinates `(x, y)`.
        let mesh = LogicalMesh::new(vec![
            MeshAxis::new("x", 2, MeshAxisType::Manual)?,
            MeshAxis::new("y", 3, MeshAxisType::Manual)?,
        ])?;
        let boundary = ShardMapBoundary::new(mesh, Vec::new(), Vec::new(), Vec::new()).map_err(ProgramError::from)?;
        let context = MlirContext::new();
        let block = context.block_with_no_arguments();
        let lowering_context = manual_lowering_context(&context, block.as_ref(), [boundary]);
        assert_eq!(lowering_context.replica_groups("x", None, None)?, (vec![vec![0, 3], vec![1, 4], vec![2, 5]], 2));
        assert_eq!(lowering_context.replica_groups("y", None, None)?, (vec![vec![0, 1, 2], vec![3, 4, 5]], 3));

        // The first name of a combined axis is major.
        assert_eq!(lowering_context.replica_groups(["x", "y"], None, None)?, (vec![vec![0, 1, 2, 3, 4, 5]], 6));
        assert_eq!(lowering_context.replica_groups(["y", "x"], None, None)?, (vec![vec![0, 3, 1, 4, 2, 5]], 6));
        Ok(())
    }

    #[test]
    fn test_lowering_context_replica_groups_rejects_unresolvable_axes() -> Result<(), Error> {
        let outer_mesh = LogicalMesh::new(vec![
            MeshAxis::new("x", 2, MeshAxisType::Manual)?,
            MeshAxis::new("y", 2, MeshAxisType::Auto)?,
        ])?;
        let inner_mesh = LogicalMesh::new(vec![
            MeshAxis::new("x", 2, MeshAxisType::Auto)?,
            MeshAxis::new("y", 3, MeshAxisType::Manual)?,
        ])?;
        let outer =
            ShardMapBoundary::new(outer_mesh, Vec::new(), Vec::new(), Vec::new()).map_err(ProgramError::from)?;
        let inner =
            ShardMapBoundary::new(inner_mesh, Vec::new(), Vec::new(), Vec::new()).map_err(ProgramError::from)?;
        let context = MlirContext::new();
        let block = context.block_with_no_arguments();
        let lowering_context = manual_lowering_context(&context, block.as_ref(), [outer, inner]);
        assert!(matches!(
            lowering_context.replica_groups(Vec::<String>::new(), None, None),
            Err(Error::Core(core_error)) if matches!(
                core_error.as_ref(),
                CoreError::Program(ProgramError::MalformedProgram(message))
                    if message == "collective requires at least one axis name",
            ),
        ));
        assert!(matches!(
            lowering_context.replica_groups(["x", "y"], None, None),
            Err(Error::Core(core_error)) if matches!(
                core_error.as_ref(),
                CoreError::Program(ProgramError::MalformedProgram(message))
                    if message
                        == "collective over axes `(x, y)` spans manual regions whose meshes have different topologies",
            ),
        ));
        assert!(matches!(
            lowering_context.replica_groups("z", None, None),
            Err(Error::Core(core_error)) if matches!(
                core_error.as_ref(),
                CoreError::Program(ProgramError::UnsupportedOperation { message })
                    if message
                        == "collective over axis `z` cannot lower inside this `shard_map` manual region because the \
                            region does not bind that axis as a manual mesh axis",
            ),
        ));
        assert!(matches!(
            manual_lowering_context(&context, block.as_ref(), []).replica_groups("x", None, None),
            Err(Error::Core(core_error)) if matches!(
                core_error.as_ref(),
                CoreError::Program(ProgramError::UnsupportedOperation { message })
                    if message == "collective over axis `x` can only be lowered inside a `shard_map` manual region",
            ),
        ));
        Ok(())
    }

    #[test]
    fn test_lowering_context_replica_groups_execute_over_multiple_axes() -> Result<(), Error> {
        // Over several manual axes, the participants are positioned along the combined axis, which linearizes the axes
        // in the given order with the first axis major. Every device holds its tile of `0..n`, sharded along
        // `("x", "y")` on a 2x2 mesh, so the expected values are those of JAX's collectives with tuple axis names
        // (`.tasks/shard_map_jax_parity_gaps/m3_oracles.py`).
        let mesh = LogicalMesh::new(vec![
            MeshAxis::new("x", 2, MeshAxisType::Manual)?,
            MeshAxis::new("y", 2, MeshAxisType::Manual)?,
        ])?;
        let sharded = Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x", "y"])])?;
        let run = |n: usize, body: &dyn Fn(ArrayTracer) -> Result<ArrayTracer, ProgramError>| -> Result<_, Error> {
            let traced: TracedProgram<ArrayType, ArrayType> = trace_with_context(
                |_, x: ArrayTracer| {
                    let options = ShardMapOptions::new();
                    Ok(shard_map(|x: ArrayTracer| body(x), x, mesh.clone(), sharded.clone(), sharded.clone(), options)?)
                },
                ArrayType::new_static(DataType::F32, [n]).with_sharding(sharded.clone())?,
            )?;
            let tile = n / 4;
            let values = (0..n).map(|value| value as f32).collect::<Vec<_>>();
            let tiles: [&[f32]; 4] = std::array::from_fn(|device| &values[device * tile..(device + 1) * tile]);
            let module = traced.to_rendered_mlir("main", &LoweringOptions::new())?;
            Ok(execute_inputs_on_cpu_devices(module, &[(&[tile as u64], tiles)]).concat())
        };
        for (axes, scatter, all_to_all, gather) in [
            (
                ["x", "y"],
                vec![24.0, 28.0, 32.0, 36.0],
                vec![0.0, 4.0, 8.0, 12.0, 1.0, 5.0, 9.0, 13.0, 2.0, 6.0, 10.0, 14.0, 3.0, 7.0, 11.0, 15.0],
                [0.0, 1.0, 2.0, 3.0],
            ),
            (
                ["y", "x"],
                vec![24.0, 32.0, 28.0, 36.0],
                vec![0.0, 8.0, 4.0, 12.0, 2.0, 10.0, 6.0, 14.0, 1.0, 9.0, 5.0, 13.0, 3.0, 11.0, 7.0, 15.0],
                [0.0, 2.0, 1.0, 3.0],
            ),
        ] {
            assert_eq!(run(16, &|x| x.parallel_sum_scatter_tiled(axes, 0))?, scatter);
            assert_eq!(run(16, &|x| x.parallel_all_to_all_tiled(axes, 0, 0))?, all_to_all);
            assert_eq!(run(4, &|x| x.parallel_all_gather_tiled(axes, 0))?, gather.repeat(4));
        }
        let pairs = vec![(0, 1), (1, 2), (2, 3), (3, 0)];
        assert_eq!(run(4, &|x| x.parallel_permute(["x", "y"], pairs.clone()))?, vec![3.0, 0.0, 1.0, 2.0]);
        assert_eq!(run(4, &|x| x.parallel_permute(["y", "x"], pairs.clone()))?, vec![3.0, 2.0, 0.0, 1.0]);
        Ok(())
    }

    #[test]
    fn test_lowering_context_replica_groups_execute_grouped_collectives() -> Result<(), Error> {
        // Every shape changing collective expands the same logical groups into the same replica groups, and its
        // participants are ordered as each group lists them.
        let client = cpu_client(4);
        let session = Session::builder().client(client).build()?;
        let client_devices = client.addressable_devices()?;
        let devices = client_devices.iter().map(Device::from_pjrt).collect::<Result<Vec<_>, _>>()?;
        let device_mesh =
            DeviceMesh::new(LogicalMesh::new(vec![MeshAxis::new("x", 4, MeshAxisType::Manual)?])?, devices)?;
        let mesh = device_mesh.logical_mesh().clone();
        let sharding = Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x"])])?;
        let traced: TracedProgram<ArrayType, (ArrayType, ArrayType, ArrayType)> = trace_with_context(
            |_, x: ArrayTracer| {
                Ok(shard_map(
                    |local_x: ArrayTracer| {
                        let options = CollectiveOptions::tiled().with_axis_index_groups(vec![vec![0, 2], vec![3, 1]]);
                        Ok((
                            local_x.parallel_all_gather_with_options(
                                "x",
                                0,
                                options.clone(),
                                ParallelAllGatherOutputVariance::Varying,
                            )?,
                            local_x.clone().parallel_sum_scatter_with_options("x", 0, options.clone())?,
                            local_x.parallel_all_to_all_with_options("x", 0, 0, options)?,
                        ))
                    },
                    x,
                    mesh.clone(),
                    sharding.clone(),
                    (sharding.clone(), sharding.clone(), sharding.clone()),
                    ShardMapOptions::new(),
                )?)
            },
            ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(16)])),
        )?;

        let module = traced.to_rendered_mlir("main", &LoweringOptions::new())?;
        assert_eq!(module.matches("replica_groups = dense<[[0, 2], [3, 1]]> : tensor<2x2xi64>").count(), 3, "{module}");

        let input_buffers = client_devices
            .iter()
            .enumerate()
            .map(|(device_index, device)| {
                let values = (0..4).map(|offset| (device_index * 4 + offset) as f32).collect::<Vec<_>>();
                let bytes = values_to_bytes(values.as_slice());
                client.buffer(bytes.as_slice(), BufferType::F32, [4u64], None, device.clone(), None)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let input_array = Array::from_addressable_buffers(
            &session,
            static_sharded_array_type(DataType::F32, &[16], sharding),
            device_mesh,
            None,
            input_buffers,
        )?;
        let executable = client
            .compile(&Program::Mlir { bytecode: module.into_bytes() }, &test_compilation_options(client, Some(4)))?;
        let execution_device_ids =
            executable.addressable_devices()?.iter().map(|device| device.id()).collect::<Result<Vec<_>, _>>()?;
        let execute_arguments = ExecutionArguments::from_arrays(vec![input_array], execution_device_ids.as_slice())?;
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
            )?
            .block_until_ready()?;

        let expected_gather = [
            vec![0.0, 1.0, 2.0, 3.0, 8.0, 9.0, 10.0, 11.0],
            vec![12.0, 13.0, 14.0, 15.0, 4.0, 5.0, 6.0, 7.0],
            vec![0.0, 1.0, 2.0, 3.0, 8.0, 9.0, 10.0, 11.0],
            vec![12.0, 13.0, 14.0, 15.0, 4.0, 5.0, 6.0, 7.0],
        ];
        let expected_scatter = [vec![8.0, 10.0], vec![20.0, 22.0], vec![12.0, 14.0], vec![16.0, 18.0]];
        let expected_parallel_all_to_all = [
            vec![0.0, 1.0, 8.0, 9.0],
            vec![14.0, 15.0, 6.0, 7.0],
            vec![2.0, 3.0, 10.0, 11.0],
            vec![12.0, 13.0, 4.0, 5.0],
        ];
        for (device_index, output) in outputs.into_iter().enumerate() {
            assert_eq!(output.outputs.len(), 3);
            let actual = output
                .outputs
                .into_iter()
                .map(|buffer| Ok(values_from_bytes::<f32>(buffer.copy_to_host(None)?.r#await()?.as_slice())))
                .collect::<Result<Vec<_>, Error>>()?;
            assert_eq!(
                actual,
                vec![
                    expected_gather[device_index].clone(),
                    expected_scatter[device_index].clone(),
                    expected_parallel_all_to_all[device_index].clone(),
                ],
            );
        }
        Ok(())
    }

    #[test]
    fn test_lowering_context_replica_groups_execute_all_gather_pullback() -> Result<(), Error> {
        let (primal, cotangent) = execute_grouped_collective_vjp_on_cpu(&[8], &[16], |x, options| {
            x.parallel_all_gather_with_options("x", 0, options, ParallelAllGatherOutputVariance::Varying)
        })?;
        assert_eq!(primal, [1.0, 2.0, 5.0, 6.0, 7.0, 8.0, 3.0, 4.0, 1.0, 2.0, 5.0, 6.0, 7.0, 8.0, 3.0, 4.0]);
        assert_eq!(cotangent, [10.0, 12.0, 22.0, 24.0, 14.0, 16.0, 18.0, 20.0]);
        Ok(())
    }

    #[test]
    fn test_lowering_context_replica_groups_execute_sum_scatter_pullback() -> Result<(), Error> {
        let (primal, cotangent) = execute_grouped_collective_vjp_on_cpu(&[16, 2], &[8, 2], |x, options| {
            x.parallel_sum_scatter_with_options("x", 0, options)
        })?;
        assert_eq!(
            primal,
            [18.0, 20.0, 22.0, 24.0, 42.0, 44.0, 46.0, 48.0, 26.0, 28.0, 30.0, 32.0, 34.0, 36.0, 38.0, 40.0]
        );
        assert_eq!(
            cotangent,
            [
                [1.0, 2.0, 3.0, 4.0, 9.0, 10.0, 11.0, 12.0],
                [13.0, 14.0, 15.0, 16.0, 5.0, 6.0, 7.0, 8.0],
                [1.0, 2.0, 3.0, 4.0, 9.0, 10.0, 11.0, 12.0],
                [13.0, 14.0, 15.0, 16.0, 5.0, 6.0, 7.0, 8.0],
            ]
            .as_flattened(),
        );
        Ok(())
    }

    #[test]
    fn test_lowering_context_replica_groups_execute_all_to_all_pullback() -> Result<(), Error> {
        let (primal, cotangent) = execute_grouped_collective_vjp_on_cpu(&[16, 2], &[8, 4], |x, options| {
            x.parallel_all_to_all_with_options("x", 0, 1, options)
        })?;
        assert_eq!(
            primal,
            [
                [1.0, 2.0, 17.0, 18.0, 3.0, 4.0, 19.0, 20.0],
                [29.0, 30.0, 13.0, 14.0, 31.0, 32.0, 15.0, 16.0],
                [5.0, 6.0, 21.0, 22.0, 7.0, 8.0, 23.0, 24.0],
                [25.0, 26.0, 9.0, 10.0, 27.0, 28.0, 11.0, 12.0],
            ]
            .as_flattened(),
        );
        assert_eq!(
            cotangent,
            [
                [1.0, 2.0, 5.0, 6.0, 17.0, 18.0, 21.0, 22.0],
                [27.0, 28.0, 31.0, 32.0, 11.0, 12.0, 15.0, 16.0],
                [3.0, 4.0, 7.0, 8.0, 19.0, 20.0, 23.0, 24.0],
                [25.0, 26.0, 29.0, 30.0, 9.0, 10.0, 13.0, 14.0],
            ]
            .as_flattened(),
        );
        Ok(())
    }

    #[test]
    fn test_collapse_singleton_axis() -> Result<(), Error> {
        let context = MlirContext::new();
        let location = context.unknown_location();
        let input_type = ArrayType::new(
            DataType::F32,
            Shape::new(vec![Dimension::Static(2), Dimension::Static(1), dynamic_dimension("n", Some(5))]),
        );
        let output_type =
            ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(2), dynamic_dimension("n", Some(5))]));
        let block = context.block(&[(input_type.lower(&context, location)?, location)]);
        let input = block.argument(0)?.as_ref();
        let mut block_ref = block.as_ref();
        let output = collapse_singleton_axis(input, &output_type, &mut block_ref, &context, location.as_ref())?;
        assert_eq!(output.r#type()?.to_string(), "tensor<2x?xf32, #stablehlo.bounds<?, 4>>");
        assert_eq!(
            block.operations()?.map(|operation| Ok(operation?.to_string())).collect::<Result<Vec<_>, Error>>()?,
            vec![
                "%0 = stablehlo.reshape <<UNKNOWN SSA VALUE>> : (tensor<2x1x?xf32, #stablehlo.bounds<?, ?, 4>>) -> \
                 tensor<2x?xf32, #stablehlo.bounds<?, 4>>"
                    .to_string(),
            ],
        );
        Ok(())
    }

    #[test]
    fn test_refine_collective_result_dimensions() -> Result<(), Error> {
        // Only the dynamic output axis receives its extent, while the extent of the static axis is ignored.
        let context = MlirContext::new();
        let location = context.unknown_location();
        let native_type = ArrayType::new_static(DataType::F32, [2, 4]);
        let output_type =
            ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(2), dynamic_dimension("n", Some(5))]));
        let extent_type = ArrayType::scalar(DataType::I64).lower(&context, location)?;
        let block = context.block(&[
            (native_type.lower(&context, location)?, location),
            (extent_type, location),
            (extent_type, location),
        ]);
        let result = block.argument(0)?.as_ref();
        let extents = [block.argument(1)?.as_ref(), block.argument(2)?.as_ref()];
        let mut block_ref = block.as_ref();
        let outputs = refine_collective_result_dimensions(
            result,
            &extents,
            &output_type,
            &mut block_ref,
            &context,
            location.as_ref(),
        )?;
        assert_eq!(outputs.len(), 1);
        assert_eq!(outputs[0].r#type()?.to_string(), "tensor<2x?xf32, #stablehlo.bounds<?, 4>>");
        assert_eq!(block.operations()?.count(), 2);

        // A static result passes through unchanged, and the extents must match the rank of the output.
        let static_type = ArrayType::new_static(DataType::F32, [2, 4]);
        assert_eq!(
            refine_collective_result_dimensions(
                result,
                &extents,
                &static_type,
                &mut block_ref,
                &context,
                location.as_ref(),
            )?,
            vec![result],
        );
        assert!(matches!(
            refine_collective_result_dimensions(
                result,
                &extents[..1],
                &output_type,
                &mut block_ref,
                &context,
                location.as_ref(),
            ),
            Err(Error::Core(core_error)) if matches!(
                core_error.as_ref(),
                CoreError::Program(ProgramError::InvalidInputCount { expected: 2, actual: 1 }),
            ),
        ));
        Ok(())
    }
}
