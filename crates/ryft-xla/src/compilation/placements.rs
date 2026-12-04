//! Placement rules of the boundary of an executable: where the inputs, the captures, the session constants, and the
//! outputs of a compiled program live, and which executions commit their outputs to their devices.
//!
//! Lowering resolves the boundary of an executable with these rules (refer to
//! [`domains`](crate::compilation::domains)). [`with_input_shardings`] applies input sharding overrides to input types
//! before staging, `placed_constant` places a captured array on the mesh of a function, `validate_placements` checks
//! the placement requests of a program against its mesh, and `commits_public_outputs` owns the rule by which
//! executions commit their outputs. Compilation then reads the placements that the compiler chose for the outputs that
//! lowering left open (refer to `resolve_logical_output_shardings`).

use std::sync::Arc;

use ryft_core::{
    ArrayType, CALL_OPERATION_NAME, CallOperation, CapturePlacement, DeviceMesh, Dimension, FlatProgram, LogicalMesh,
    OperationPayloadProjection, PLACE_OPERATION_NAME, Parameterized, PlaceOperation, PlacementRequest, ProgramError,
    Sharding, ShardingDimension, Type as CoreType, TypeError, Typed,
};
use ryft_pjrt::LoadedExecutable;
use ryft_pjrt::protos::OpShardingType;

use crate::arrays::host::validate_mesh_devices;
use crate::compilation::options::CompilationOptions;
use crate::compilation::programs::LoweredProgram;
use crate::compilation::{CompilationError, ProgramBoundaryPosition, ProgramBoundarySide};
use crate::execution::validate_capture_reduction;
use crate::lowering::programs::{CallTraversal, ProgramLoweringAnalysisExtension, RegionLoweringExtension};
use crate::lowering::rules::LoweringRules;
use crate::{
    ArrayTypeExtension, Constant, Error, LoweringError, OpShardingExtension, RetainedArray, Session, Type, Value,
};

// TODO(eaplatanios): Review this module.

/// Applies [`CompilationOptions::input_shardings`] to `input_types`, preserving their parameter structure. Returns the
/// input types unchanged when no overrides are configured.
///
/// Call this before [`ryft_core::StagedFunction::stage`] when using the generic core staging API with XLA sharding
/// overrides. Tracing must see the effective input shardings, and lowering rejects staged input types that disagree
/// with the overrides. The staging entry points in [`crate::compilation`] already apply this normalization.
///
/// # Errors
///
/// Returns an error if the number of overrides differs from the number of flat inputs, an override cannot be applied
/// to an input type, or overrides are requested for external reference inputs. The reference ABI determines the
/// effective sharding of external state, so it does not accept input sharding overrides.
///
/// # Examples
///
/// ```
/// use ryft_core::{
///     ArrayType, DataType, Device, DeviceMesh, LogicalMesh, MeshAxis, MeshAxisType, Sharding, ShardingDimension,
/// };
/// use ryft_xla::compilation::with_input_shardings;
/// use ryft_xla::{CompilationOptions, Type};
///
/// let logical_mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit)?])?;
/// let mesh = DeviceMesh::new(logical_mesh, vec![Device::new(0, 0), Device::new(1, 0)])?;
/// let sharding = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])])?;
/// let options = CompilationOptions::new(mesh).with_input_shardings(vec![sharding.clone()]);
/// let input_type = ArrayType::new_static(DataType::F32, [4]);
/// let input_types = (Type::Array(input_type.clone()),);
/// let input_types = with_input_shardings(input_types, &options)?;
/// assert_eq!(input_types, (Type::Array(input_type.with_sharding(sharding)?),));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn with_input_shardings<In: Parameterized<Type>>(
    input_types: In,
    options: &CompilationOptions,
) -> Result<In, Error> {
    if options.input_shardings().is_none() {
        return Ok(input_types);
    }
    let input_structure = input_types.parameter_structure();
    let mut input_types = input_types.into_parameters().collect::<Vec<_>>();
    apply_input_shardings(&mut input_types, options, |r#type| r#type)?;
    Ok(In::from_parameters(input_structure, input_types).map_err(ProgramError::from)?)
}

/// Applies the input sharding overrides of `options` (i.e., [`CompilationOptions::input_shardings`]) through the
/// `input_type` projection of each input. The overrides must be applied before tracing, because tracers carry their
/// input types and sharding-aware operations read them. Retained dispatch applies them through
/// [`CompilationDomain::dispatch_signature`](ryft_core::CompilationDomain::dispatch_signature), the staging entry
/// points of this crate apply them through [`with_input_shardings`], and lowering rejects staged functions whose input
/// types do not carry them. External reference inputs are rejected when overrides are present, because holder state
/// derives its effective sharding from the compiled reference ABI.
pub(super) fn apply_input_shardings<T>(
    inputs: &mut [T],
    options: &CompilationOptions,
    input_type: impl Fn(&mut T) -> &mut Type,
) -> Result<(), Error> {
    let Some(input_shardings) = options.input_shardings() else {
        return Ok(());
    };
    if inputs.iter_mut().any(|input| input_type(input).is_reference()) {
        return Err(Error::Compilation(CompilationError::UnsupportedReferenceAbi {
            reason: "external reference inputs do not support explicit input shardings".to_string(),
        }));
    }
    apply_signature_shardings(inputs.iter_mut().map(input_type), Some(input_shardings), ProgramBoundarySide::Input)
}

/// Returns the constant that a trace whose capture placement is `capture_placement` (refer to
/// [`CapturePlacementContext::capture_placement`](ryft_core::CapturePlacementContext::capture_placement)) stages for
/// `value`, a runtime value that it imports. An array becomes a [`Constant::Session`] declared with the type the function
/// receives it under [`CapturePlacement::FollowCall`] (refer to [`ArrayTypeExtension::captured_type`]), or with its own
/// type under [`CapturePlacement::Preserve`] (e.g., in a plain trace or an eager region) or when its type records more
/// than replication, in which case lowering checks it if the function uses it. Every other value becomes its ordinary
/// constant.
///
/// # Errors
///
/// Returns the error of turning `value` into a constant.
pub(crate) fn imported_constant(value: Value, capture_placement: CapturePlacement) -> Result<Constant, ProgramError> {
    let constant = value.into_constant()?;
    let (Constant::Session(retained), CapturePlacement::FollowCall) = (&constant, capture_placement) else {
        return Ok(constant);
    };
    match retained.r#type().captured_type() {
        Some(captured_type) => Ok(Constant::Session(retained.with_declared_type(captured_type))),
        None => Ok(constant),
    }
}

/// Returns `constant`, an array that a function captures (i.e., a session constant of its program), placed where the
/// executable of the function that is compiled for `mesh` receives it, or [`None`] when the executable cannot receive
/// it on `mesh` (e.g., a capture whose type records a split over a mesh of another topology, or one with a pending
/// reduction over auto mesh axes, which lowering and admission reject). Lowering and eager dispatch use this placement
/// rule. A capture with the same logical mesh topology as `mesh` keeps its runtime sharding on the
/// devices of `mesh`, so that it adds no gather, and any other capture is placed as [`capture_sharding`] receives it
/// (i.e., replicated over `mesh`). Each placement is computed once for each captured array and destination, which every
/// retention of the array and every program that captures it share, and lives until the array and every retention of it
/// are gone (refer to [`RetainedArray::placed`]), so no execution, eager call, or other program that captures the array
/// moves the capture again. A placement that cannot communicate (refer to [`RetainedArray::placement_communicates`])
/// starts from a copy on the same devices whose work has already completed when there is one (e.g., for meshes that
/// differ only in their axis names), so that such destinations share its buffers, but only from a copy with the memory
/// and the declared layout of the capture, so that the result is what a placement of the capture itself gives, whatever
/// placements were made before (refer to [`RetainedArray::completed_placement_on`]). The placement moves the capture
/// with device work, except that a capture whose devices this process chose on its own is read back whole and uploaded,
/// and a shard whose storage the PJRT plugin cannot change on its device is copied through host memory on its own
/// (refer to [`crate::Array::reshard_on_devices`]). It never takes the other host round trip to which [`Session::place`]
/// can fall back, which only a process that owns every destination device can take, so a placement that only that round
/// trip can make (e.g., of uneven column shards that a compiled reshard cannot produce) is an error for a capture. A
/// capture that already lives on the devices of `mesh` with that placement is not copied, but it is still handed out as
/// its placement onto the devices that the function names (refer to [`RetainedArray::on_named_devices`]), which shares
/// its buffers and keeps nothing alive beyond the capture itself. Every process therefore holds the same facts for the
/// capture of a function (i.e., committed to its devices and not locally assigned), whether a process placed it or
/// found it there (e.g., a capture without a target on a function on the first device of the first process, which the
/// first process finds on that device and every other process places there). The exception is such a capture that lacks
/// the buffer of a shard of this process that has no elements or that another local replica of the same contribution
/// holds (e.g., a partial import, refer to [`RetainedArray::can_fill_missing_local_buffers`]), which is placed onto its
/// own mesh and sharding once, as any other destination is, so that the copy of that replica is made once rather than
/// by every execution. Each process decides this from its own buffers, but that placement moves every shard to its own
/// device and copies only between devices of one process, so a process that places it submits no transfer that another
/// process pairs with, whichever replicas each process holds, and a contribution without any local replica is left as
/// it is.
///
/// Only session constants take this route, which are the captures whose types record nothing beyond replication. A
/// capture whose type records more (e.g., a split over explicit mesh axes) stays an ordinary capture of the
/// executable, which receives it as it is, so an execution on other devices than those of that capture moves it again
/// every time, and one on its devices moves nothing.
///
/// # Errors
///
/// Returns an error when `constant` retains an array of another client than that of `session`, when the session does
/// not recognize the devices or process assignments of the source or destination mesh, or when moving `constant` fails.
pub(crate) fn placed_constant(
    session: &Session,
    constant: &RetainedArray,
    mesh: &DeviceMesh,
) -> Result<Option<RetainedArray>, Error> {
    // A request of another client submits nothing, so it is rejected before it can consume the one placement attempt
    // of this array (refer to `RetainedArray::placed`) that its own client still needs.
    constant.validate_client(session.client())?;
    let follows_mesh = constant
        .r#type()
        .sharding()
        .is_none_or(|sharding| sharding.mesh().has_same_topology(mesh.logical_mesh()));
    // A capture that the function cannot admit (refer to `admit_capture`) is left as it is, so that its admission
    // rejects it rather than a placement that completes its pending reduction.
    let pending_auto_reduction = receivable_input_sharding(constant.sharding().clone())? != *constant.sharding();
    if !follows_mesh || pending_auto_reduction {
        return Ok(None);
    }
    // The requesting session must recognize the source before it can reuse or record a shared placement.
    validate_mesh_devices(session, constant.mesh())?;
    let (target, sharding) = if constant.sharding().mesh().has_same_topology(mesh.logical_mesh()) {
        // A capture on the devices of `mesh` is placed onto its own mesh and sharding only to fill its missing local
        // replicas.
        if constant.mesh().devices() == mesh.devices() && !constant.can_fill_missing_local_buffers()? {
            return Ok(Some(constant.on_named_devices()));
        }
        (DeviceMesh::new(constant.sharding().mesh().clone(), mesh.devices().to_vec())?, constant.sharding().clone())
    } else {
        let declared_type = constant.r#type();
        let Ok(sharding) = capture_sharding("a capture", &declared_type, constant.sharding(), mesh.logical_mesh())
        else {
            return Ok(None);
        };
        (mesh.clone(), sharding)
    };
    // A destination that assigns a device to another process than the one that owns it is rejected on every process
    // before it can consume a placement attempt, as a direct placement rejects it (refer to `place_within_client`).
    validate_mesh_devices(session, &target)?;
    // The placed copy lives on devices that the mesh of the function names for every process, so it is committed to
    // them and not locally assigned, as an array that a placement onto named devices gives is, whatever the commitment
    // and the local assignment of the captured array are. The source constant stays in the IR and keeps its own
    // commitment for eager dispatch and for the interpretation of a program that holds it.
    //
    // When the placement cannot communicate, a copy on the same devices (e.g., for a mesh that differs only in its axis
    // names) whose work has already completed without an error is placed instead of the capture, which shares its
    // buffers rather than copying the capture again. It is chosen only once the exact key missed (i.e., inside the
    // attempt), and never waited for, so a request that finds its own placement never waits for other work. A copy is a
    // source only when it keeps the memory and the declared layout of the capture (refer to
    // `RetainedArray::completed_placement_on`), so that the result has the type that a placement of the capture gives,
    // whichever placements the index already holds. If the copy spans processes, it is reused only when it and the
    // destination are both replicated. Every destination shard then comes from the shard of the copy on the same
    // device. A process whose copy is missing, pending, or failed places from the capture instead. The shared planner
    // must classify the placement from the capture as local before processes can choose their own sources, because a
    // copy can exist on one process and have failed on another.
    let first_process = target.devices()[0].process_index();
    let one_process = target.devices().iter().all(|device| device.process_index() == first_process);
    let placed = constant.placed(&target, &sharding, |source| {
        let replicated = |copy: &RetainedArray| copy.sharding().is_replicated() && sharding.is_replicated();
        let reusable = |copy: &RetainedArray| one_process || replicated(copy);
        let copy = if source.placement_communicates(&target, &sharding) {
            None
        } else {
            source.completed_placement_on(target.devices(), reusable)
        };
        let source = copy.as_ref().unwrap_or(&source);
        let placed = source.to_array(session)?.reshard_on_devices(session, &target, &sharding, false)?;
        Ok::<_, Error>(placed.with_committed(true).with_locally_assigned(false))
    })?;
    Ok(Some(placed))
}

/// Admits `sharding`, the placement of the runtime array of an array that a function captures (i.e., an explicit
/// capture or the array of a session constant), as the input at `index` of its executable, whose first `capture_count`
/// inputs are captures. This is the rule by which an execution admits an input (refer to
/// `validate_capture_reduction`), applied to every capture that a function uses before it is placed on the mesh of the
/// function, whatever the mesh of the function, so that a capture with a pending reduction over auto mesh axes is
/// rejected with the error with which an execution rejects such an input, rather than reduced by the placement that
/// moves it onto another topology.
///
/// # Errors
///
/// Returns [`ExecutionError::UnreducedAutoAxisCapture`](crate::ExecutionError::UnreducedAutoAxisCapture) for such a
/// capture.
pub(crate) fn admit_capture(sharding: &Sharding, index: usize, capture_count: usize) -> Result<(), Error> {
    let expected = receivable_input_sharding(sharding.clone())?;
    validate_capture_reduction(sharding, &expected, index, capture_count).map_err(Error::Execution)
}

/// Returns the sharding with which the executable of a function compiled for `mesh` receives an array that the function
/// captures, an explicit capture or an array that its program imports (i.e., a session constant) alike, whose type is
/// `array_type` and whose runtime array is placed as `sharding`. A capture never decides where the function runs, and
/// the executable receives it on `mesh` as it receives a public input. A capture over a logical mesh of the topology
/// of `mesh` is received as it is placed, including over the auto mesh axes that its type does not record, so that an
/// execution only moves it onto the devices of `mesh` and never copies a capture that is already placed there. A
/// capture over a logical mesh of another topology is received replicated over `mesh` when its runtime array stores
/// what its type records as replicated, which includes a capture that is split along auto mesh axes only, which types
/// never record, and the dimensions that its type leaves unconstrained, which a runtime array stores replicated (refer
/// to `with_unconstrained_dimensions_replicated`). This is how JAX runs a `jit` function on the devices of its
/// inputs whatever the devices of the arrays that it closes over. `description` names the capture in the error
/// (e.g., "capture #0").
///
/// Only the captures that survive the pruning of the staged program are resolved, so that a capture that the
/// function does not use places nothing and fails nothing. A capture over a logical mesh of another topology that the
/// function receives replicated is traced with the type that [`ArrayTypeExtension::captured_type`] gives it. For a
/// session constant, lowering binds its hidden input to the placed array before resolving that input's sharding.
///
/// # Errors
///
/// Returns [`ProgramError::InvalidArgument`] for a capture over a logical mesh of another topology whose type records a
/// placement other than replication (i.e., a split, a pending reduction, or manual variation over that mesh), which
/// the function computes with and which no placement over `mesh` can keep.
pub(crate) fn capture_sharding(
    description: &str,
    array_type: &ArrayType,
    sharding: &Sharding,
    mesh: &LogicalMesh,
) -> Result<Sharding, Error> {
    if sharding.mesh().has_same_topology(mesh) {
        return Ok(sharding.clone());
    }
    let stored = array_type.sharding().map(Sharding::with_unconstrained_dimensions_replicated);
    if !stored.as_ref().is_none_or(Sharding::is_replicated) {
        return Err(Error::from(ProgramError::InvalidArgument {
            message: format!(
                "{description} has the type `{array_type}` over a mesh of another topology than the mesh `{}` that \
                 the function is compiled for, whose placement it cannot keep",
                mesh,
            ),
        }));
    }
    Ok(Sharding::replicated(mesh.clone(), array_type.rank()))
}

/// Returns `sharding`, the placement supplied by a runtime array or capture, with its auto mesh axes removed from the
/// unreduced axes. An input sharding override supplies its own placement. Types do not record a pending
/// reduction over auto mesh axes (refer to [`ArrayType::with_sharding`]), so neither the input nor a value that the
/// program computes from it can carry one, and Shardy rejects a program that drops it without a reshard (e.g., an
/// eager `sin` of such an input, which eager dispatch places as its runtime array is). The executable therefore
/// receives such an input reduced, and input preparation rejects an input whose runtime sharding still has the
/// reduction pending (refer to `validate_input_reduction`), for compiled functions, `jit` dispatchers, and eager
/// operations alike. An input sharding override states the placement with which its input arrives, which the
/// boundary of the executable keeps, so that a program can complete the reduction (e.g., the reshard that
/// [`Array::to_placement`](crate::Array::to_placement) compiles from an override with a pending reduction to one
/// without it), and it is never passed here. A sharding without unreduced axes, which is the common case, is returned
/// as it is.
pub(super) fn receivable_input_sharding(sharding: Sharding) -> Result<Sharding, Error> {
    if sharding.unreduced_axes().is_empty() {
        return Ok(sharding);
    }
    Ok(sharding.without_auto_reduction_axes())
}

/// Validates that the staged `output_types` carry the output sharding overrides of `options` (i.e.,
/// [`CompilationOptions::output_shardings`]). The staging entry points of this crate stage the overrides after tracing
/// (i.e., a `reshard` over explicit mesh axes and a `constrain_sharding` over auto mesh axes), so that calls of a
/// staged function return the output types that its executions return. Types never record placement over auto mesh
/// axes, as [`ArrayType::with_sharding`] documents, so only the placement over the other mesh axes is compared, and
/// lowering then places the outputs over auto mesh axes as the overrides request. Outputs that are not arrays are left
/// for the later array-only conversions to reject.
pub(super) fn validate_output_shardings(output_types: &[Type], options: &CompilationOptions) -> Result<(), Error> {
    let Some(output_shardings) = options.output_shardings() else {
        return Ok(());
    };
    if output_shardings.len() != output_types.len() {
        return Err(Error::Compilation(CompilationError::ShardingCountMismatch {
            side: ProgramBoundarySide::Output,
            expected: output_types.len(),
            actual: output_shardings.len(),
        }));
    }
    for (index, (r#type, sharding)) in output_types.iter().zip(output_shardings).enumerate() {
        let Type::Array(array_type) = r#type else {
            continue;
        };
        if !array_type
            .clone()
            .with_sharding(sharding.without_auto_axes())
            .is_ok_and(|overridden| overridden == *array_type)
        {
            return Err(Error::Compilation(CompilationError::InvalidOptions {
                reason: format!(
                    "staged output {index} has type `{array_type}`, which does not carry the sharding `{sharding}` \
                     requested by `output_shardings`; reshard the outputs to their overrides before staging them",
                ),
            }));
        }
    }
    Ok(())
}

/// Applies an optional per-leaf sharding override to a public array IR signature, giving each overridden type the
/// override without its auto mesh axes, which types never record, as [`ArrayType::with_sharding`] documents. The
/// runtime placement that an override requests over auto mesh axes is applied by lowering instead. When overrides are
/// provided, every overridden leaf must be an array, because first-class dimensions are internal SSA values and
/// references must be discharged into explicit array state before either kind can cross the PJRT ABI. Note that without
/// overrides the signature passes through unchecked here. Boundary leaves that are not arrays are then rejected by the
/// later array-only conversions on the compile path.
pub(super) fn apply_signature_shardings<'t>(
    types: impl ExactSizeIterator<Item = &'t mut Type>,
    shardings: Option<&[Sharding]>,
    side: ProgramBoundarySide,
) -> Result<(), Error> {
    let Some(shardings) = shardings else {
        return Ok(());
    };
    if shardings.len() != types.len() {
        return Err(Error::Compilation(CompilationError::ShardingCountMismatch {
            side,
            expected: types.len(),
            actual: shardings.len(),
        }));
    }
    for (r#type, sharding) in types.zip(shardings) {
        *r#type = match r#type {
            Type::Array(array_type) => array_type.clone().with_sharding(sharding.without_auto_axes())?.into(),
            Type::Dimension(_) | Type::Reference(_) => {
                return Err(ProgramError::from(TypeError::invalid(format!(
                    "cannot apply an array sharding to type `{type}`",
                )))
                .into());
            }
        };
    }
    Ok(())
}

/// Returns the runtime placement of an output by restoring unconstrained dimensions of its declared or requested
/// sharding. The executable annotation closes those dimensions when it must fix their placement. The runtime sharding
/// keeps the original metadata and represents an unconstrained dimension with replicated buffers.
pub(super) fn runtime_output_sharding(
    annotation: &Sharding,
    declaration: Option<&Sharding>,
) -> Result<Sharding, Error> {
    let Some(declaration) = declaration else {
        return Ok(annotation.clone());
    };
    if !declaration.dimensions().contains(&ShardingDimension::Unconstrained) {
        return Ok(annotation.clone());
    }
    let dimensions = annotation
        .dimensions()
        .iter()
        .zip(declaration.dimensions())
        .map(|(dimension, declared)| match declared {
            ShardingDimension::Unconstrained => ShardingDimension::Unconstrained,
            _ => dimension.clone(),
        })
        .collect();
    Ok(annotation.with_dimensions(dimensions)?)
}

/// Validates that `sharding` at the executable boundary `position` splits every static extent of `array_type` evenly.
/// The SPMD partitioner splits a dimension into shards of one size and pads the last ones. An uneven split (e.g.,
/// five elements over two devices) therefore makes the executable expect or return buffers other than the exact shards
/// (i.e., `[3]` and `[2]`) that the runtime placement describes, which launching the executable or reconstructing its
/// outputs would reject. The shard count is the product of the sizes of the mesh axes that shard the dimension.
/// Statically shaped [`DataType::Zero`](ryft_core::DataType::Zero) values need no buffer, so their extents can split
/// unevenly (e.g., a `Zero[5]` split into shards of lengths 3 and 2).
///
/// # Errors
///
/// Returns [`CompilationError::UnevenBoundarySharding`] for the first dimension whose static extent is not divisible
/// by its shard count.
pub(super) fn validate_even_sharding(
    position: ProgramBoundaryPosition,
    array_type: &ArrayType,
    sharding: &Sharding,
) -> Result<(), Error> {
    if array_type.data_type().is_zero() && array_type.static_shape().is_some() {
        return Ok(());
    }
    for (dimension, (extent, sharding_dimension)) in
        array_type.shape().dimensions().iter().zip(sharding.dimensions()).enumerate()
    {
        let (Dimension::Static(extent), ShardingDimension::Sharded(axes)) = (extent, sharding_dimension) else {
            continue;
        };
        let shard_count = axes.iter().filter_map(|axis| sharding.mesh().axis_size(axis)).product::<usize>();
        if extent % shard_count != 0 {
            return Err(Error::Compilation(CompilationError::UnevenBoundarySharding {
                position,
                dimension,
                extent: *extent,
                shard_count,
            }));
        }
    }
    Ok(())
}

/// Returns whether every execution of a program on `mesh` commits its public outputs whatever the commitment of its
/// inputs, where `requests_placement` says whether the program requests a placement explicitly anywhere, including
/// one that only moves a value to another memory (refer to `requests_placement`), and `function_mesh` says whether
/// `mesh` is the mesh that the function of the program was compiled for and runs on, rather than the devices of the
/// inputs of an eager application or of an eager operation. This is the case when the program requests a placement,
/// as JAX commits every result of a `jit` function with any explicit sharding, when it runs on more than one device, as
/// JAX commits every result of a computation on more than one device, and when it runs on the named mesh of its
/// function (refer to [`LogicalMesh::is_named`]), as JAX commits every result of a `jit` function under
/// `set_mesh`, on one device too. An output of a function on a named mesh of one device is therefore committed to that
/// mesh, so combining it with a value committed to other devices is an error, as under `set_mesh`. On an anonymous
/// mesh, outputs are committed only by the other rules or by a committed public input.
///
/// This is the one owner of the rule. Compiled functions record it in
/// [`logical_committed_outputs`](crate::compilation::programs::ProgramInvocationMetadata::logical_committed_outputs) so
/// that `.executable().execute` commits by it. Eager call preparation reads it for the mesh on which the call runs.
/// This gives `.call`, interpretation, and calls derived by eager JVP, eager VJP, and `vmap` the same output commitment
/// as direct execution. A call nested in a compiled caller does not read it, because the executable of its caller
/// decides.
pub(crate) fn commits_public_outputs(mesh: &DeviceMesh, function_mesh: bool, requests_placement: bool) -> bool {
    requests_placement || mesh.devices().len() > 1 || function_mesh && mesh.logical_mesh().is_named()
}

/// Returns whether a function whose program is `program` and whose options are `options` requests the placement of a
/// value explicitly, through an input or output sharding override or anywhere in its program (refer to
/// [`ProgramLoweringAnalysisExtension::has_placement_requests`]), with or without the requests that only move a value
/// to another memory, as `includes_memory_requests` selects. Every request commits every public output of the function,
/// so commitment counts them all. A request that names devices (i.e., every request except one that only moves a value
/// to another memory) also makes the function name the devices of the mesh of `options`, which every execution and
/// every call of it runs on whatever its inputs. Any other function has a program that is agnostic of devices, and the
/// inputs of a call decide where the call runs, as JAX runs a `jit` function whose body only moves a value to another
/// memory where its arguments are. The arrays that the function captures are not among them, whether they are committed
/// or not, as JAX ignores where the arrays that a `jit` function closes over live (refer to `CallOperation`).
pub(super) fn requests_placement(
    program: &FlatProgram<Session>,
    options: &CompilationOptions,
    target_platform: Option<&str>,
    rules: &LoweringRules,
    includes_memory_requests: bool,
) -> bool {
    let mut overrides = options
        .input_shardings()
        .into_iter()
        .flatten()
        .chain(options.output_shardings().into_iter().flatten());
    overrides.next().is_some() || program.has_placement_requests(target_platform, rules, includes_memory_requests)
}

/// Validates that every `place` and every `call` that is lowered as part of `program`, including inside executed
/// nested regions, can be compiled for `mesh`, which is the device mesh that `program` is compiled for, with or
/// without the Shardy partitioner, depending on `use_shardy_partitioner`.
///
/// A `call` whose callee boundary has sharding overrides places values on the devices of the mesh that its callee
/// was compiled for (refer to [`CallOperation`]), so it is accepted exactly when that mesh has the devices of `mesh`
/// in the same order and its topology, as JAX rejects a nested `jit` whose shardings name devices other than those of
/// the computation that calls it. Without the Shardy partitioner and on more than one device, every override must also
/// be fully replicated once its unconstrained dimensions are (refer to
/// [`Sharding::with_unconstrained_dimensions_replicated`]), which is the constraint that lowering
/// emits for it, because replicas cannot enforce a split.
///
/// A compiled program runs on the devices of one mesh, so a `place` inside it can only redistribute a value over those
/// devices and change its storage. Lowering only knows the logical mesh of the module, so the devices are checked
/// before lowering, which also reports a target over another mesh topology as such rather than as a less specific
/// mismatch of the module mesh. JAX treats the devices of a `device_put` target inside `jit` according to the kind of
/// target. A bare device leaves an uncommitted input on the devices that it already occupies, whereas a concrete
/// `NamedSharding` selects its devices for the computation and commits the output, and JAX raises an incompatible
/// devices error when an input is committed to other devices. The devices of a Ryft program are fixed by its mesh
/// before lowering, so a target on other devices is rejected instead. A device target (i.e., a
/// [`PlacementRequest::Device`]) keeps the sharding of its input, so it is accepted exactly when `mesh` consists of
/// that device alone, in which case it lowers to its layout and memory only. Unlike JAX, which leaves a value that a
/// bare device places inside `jit` uncommitted and on the devices that it occupies, a function with such a target
/// commits its outputs, as an explicit device commits an array eagerly. An in-place target (i.e., a
/// [`PlacementRequest::InPlace`]) leaves its input on the devices where it lives, which are those of `mesh`, so it has
/// nothing to validate and lowers to its layout and memory only. Without the Shardy partitioner (i.e., for bounded
/// dynamic programs), the compiler runs one fully replicated replica of the program on each device and ignores sharding
/// constraints, so it would silently ignore a `place` whose target is not replicated.
///
/// A source is not validated here, because the program moves nothing to it. It states where the caller expects the
/// input to live, which the type rule of `place` checks against the input type, and JAX likewise elides the devices of
/// a `device_put` source inside `jit`. So a `place` without a target, which leaves its input where it is and lowers to
/// nothing, compiles whatever devices its source names. Transposition turns the return placement of a `place` into
/// the target of the transposed placement, which is validated as a target when the transposed program is compiled,
/// and the lowering of `place` still rejects a source that names devices inside a manual region where transposition
/// would move the cotangent to it, as an eager `shard_map` does.
///
/// Regions that lowering never reaches (e.g., the rule regions of composites, the transpose region of a `linear_call`,
/// a body that a backend implementation replaces, or the body of a scan whose length admits no iteration) are not
/// checked, because they are not part of the compiled program. Entry points that lower a program without compiling it
/// for a device mesh (e.g.,
/// [`ProgramLoweringExtension::to_rendered_mlir`](crate::ProgramLoweringExtension::to_rendered_mlir)) know no devices
/// and do not run it.
///
/// # Errors
///
/// Returns [`CompilationError::PlacementMeshMismatch`] for the first `place` whose target mesh has other devices,
/// the same devices in another order, or another topology than `mesh`, [`CompilationError::PlacementDeviceMismatch`] for
/// the first `place` whose device target is not the only device of `mesh`, [`CompilationError::CalleeMeshMismatch`]
/// for the first `call` whose callee mesh differs from `mesh` in the same ways, and
/// [`LoweringError::UnsupportedOperation`] for the first `place` whose target sharding or `call` whose effective
/// boundary sharding (i.e., an override or where the executable of the callee places an input, refer to
/// [`CallOperation::boundary_input_sharding`]) is not fully replicated (refer to [`Sharding::is_replicated`]), once
/// its unconstrained dimensions are read as replicated (refer to
/// [`Sharding::with_unconstrained_dimensions_replicated`]), when `use_shardy_partitioner` is not set
/// and `mesh` has more than one device.
pub(super) fn validate_placements(
    program: &FlatProgram<Session>,
    mesh: &DeviceMesh,
    use_shardy_partitioner: bool,
    target_platform: Option<&str>,
    rules: &LoweringRules,
) -> Result<(), Error> {
    for region in program.entry_region_ref().emitted_regions(target_platform, rules, CallTraversal::Enter) {
        for instruction in region.instructions() {
            // A call places values on the devices that its callee was compiled for, so it is valid exactly when those
            // are the devices of `mesh`, and the replicas of a bounded dynamic program cannot enforce an override that
            // splits a value, whose lowered constraint is the annotation of the corresponding callee boundary.
            if let Some(call) = instruction.operation().projected_payload::<CallOperation<Type>>() {
                if let Some(call_mesh) = call.mesh()
                    && (call_mesh.devices() != mesh.devices()
                        || !call_mesh.logical_mesh().has_same_topology(mesh.logical_mesh()))
                {
                    return Err(Error::Compilation(CompilationError::CalleeMeshMismatch {
                        callee: call_mesh.clone(),
                        program_mesh: mesh.clone(),
                    }));
                }
                if !use_shardy_partitioner && mesh.devices().len() > 1 {
                    // The effective boundary of an input is its override or otherwise where the executable of the
                    // callee places it (refer to `CallOperation::boundary_input_sharding`), and the lowering of the
                    // call constrains the operand to it as the callee holds it once it has entered, without reduction
                    // state over auto mesh axes (refer to `Sharding::without_auto_reduction_axes`), which is what the
                    // replicas must enforce.
                    let callee = region.with_id(instruction.regions()[0])?;
                    let mut shardings = Vec::new();
                    for (index, (input, declared)) in
                        instruction.inputs().iter().zip(callee.input_types().iter()).enumerate()
                    {
                        if let Type::Array(actual) = region.atoms()[input.index()].r#type().as_ref()
                            && let Some(sharding) = call.boundary_input_sharding(index, actual, declared)
                        {
                            shardings.push(sharding.without_auto_reduction_axes());
                        }
                    }
                    shardings.extend(
                        (0..instruction.outputs().len()).filter_map(|index| call.output_sharding(index).cloned()),
                    );
                    for sharding in &shardings {
                        if !sharding.with_unconstrained_dimensions_replicated().is_replicated() {
                            return Err(Error::Lowering(LoweringError::UnsupportedOperation {
                                operation: CALL_OPERATION_NAME.to_string(),
                                reason: "bounded-dynamic multi-device programs currently require fully replicated \
                                         boundary shardings of called functions because Shardy rejects dynamic \
                                         tensors"
                                    .to_string(),
                            }));
                        }
                    }
                }
                continue;
            }
            let Some(place) = instruction.operation().projected_payload::<PlaceOperation>() else {
                continue;
            };
            // Only the target is validated, because it is the only request that the program executes. A source states
            // where the caller expects the input to live, which the type rule checks against the input type, and the
            // forward program moves nothing to it, so its devices and its sharding are not checked here, as JAX elides
            // the source of a `device_put` inside `jit`. Transposition turns the return placement into the target of
            // the transposed placement, which is validated as a target when the transposed program is compiled.
            match place.target() {
                // A device keeps the sharding of the value, which is over the program mesh, so it is valid exactly when
                // that mesh consists of the device alone.
                Some(PlacementRequest::Device { device, .. }) if mesh.devices() != [*device] => {
                    return Err(Error::Compilation(CompilationError::PlacementDeviceMismatch {
                        device: *device,
                        program_mesh: mesh.clone(),
                    }));
                }
                Some(PlacementRequest::Resolved(placement)) => {
                    let placement_mesh = placement.mesh();
                    if placement_mesh.devices() != mesh.devices()
                        || !placement_mesh.logical_mesh().has_same_topology(mesh.logical_mesh())
                    {
                        return Err(Error::Compilation(CompilationError::PlacementMeshMismatch {
                            target: placement_mesh.clone(),
                            program_mesh: mesh.clone(),
                        }));
                    }
                    // An unconstrained dimension is stored replicated, as at the boundary of a call.
                    if !use_shardy_partitioner
                        && mesh.devices().len() > 1
                        && !placement.sharding().with_unconstrained_dimensions_replicated().is_replicated()
                    {
                        return Err(Error::Lowering(LoweringError::UnsupportedOperation {
                            operation: PLACE_OPERATION_NAME.to_string(),
                            reason: "bounded-dynamic multi-device programs currently require fully replicated \
                                     placement targets because Shardy rejects dynamic tensors"
                                .to_string(),
                        }));
                    }
                }
                // An in-place request leaves the value on the devices where it lives, which are those of the program
                // mesh, and an absent one states nothing, so neither has anything to validate.
                Some(PlacementRequest::Device { .. } | PlacementRequest::InPlace { .. }) | None => {}
            }
        }
    }
    Ok(())
}

/// Returns the runtime placement of every logical output of `program` compiled as `executable`. For outputs that
/// [`LoweredProgram::invocation`] marks open over auto mesh axes, the compiler chooses the placement. It must
/// agree with the placement that the output type records over the other mesh axes. Mesh axes of size one leave
/// storage unchanged and are omitted from the compiler's `OpSharding` metadata. Output placement recovery keeps
/// those declared axes ahead of any auto axes the compiler added to a dimension (refer to
/// `with_declared_singleton_axes`).
pub(super) fn resolve_logical_output_shardings(
    executable: &LoadedExecutable<'_>,
    program: &LoweredProgram,
) -> Result<Arc<[Sharding]>, Error> {
    let invocation = program.invocation();
    let logical_open_outputs = invocation.logical_open_outputs().unwrap();
    if !logical_open_outputs.contains(&true) {
        return Ok(invocation.logical_output_shardings().into());
    }
    let incompatible = |reason: String| Error::Compilation(CompilationError::IncompatibleExecutable { reason });
    let op_shardings = executable.executable()?.output_shardings()?.ok_or_else(|| {
        incompatible("the PJRT plugin does not report the output shardings that the compiler chose".to_string())
    })?;
    let op_shardings = match op_shardings.as_slice() {
        [sharding] if sharding.r#type == OpShardingType::Tuple as i32 => sharding.tuple_shardings.clone(),
        _ => op_shardings,
    };
    invocation
        .logical_output_shardings()
        .iter()
        .zip(logical_open_outputs)
        .enumerate()
        .map(|(index, (declared, &open))| {
            let Some(executable_index) = invocation.boundary_mapping().output_mapping()[index].filter(|_| open) else {
                return Ok(declared.clone());
            };
            let op_sharding = op_shardings.get(executable_index).ok_or_else(|| {
                incompatible(format!("the executable reports no sharding for output {executable_index}"))
            })?;
            op_sharding
                .to_sharding(declared.mesh(), declared.rank())
                .and_then(|sharding| with_declared_singleton_axes(&sharding, declared))
                .filter(|sharding| sharding.without_auto_axes() == declared.without_auto_axes())
                .ok_or_else(|| {
                    incompatible(format!(
                        "the compiler placed output {index} as {op_sharding:?}, which is not a placement over the mesh \
                         axes that agrees with its declared sharding `{declared}`",
                    ))
                })
        })
        .collect()
}

/// Restores the size-one mesh axes from `declared` to the output sharding `reported` by the compiler. It puts the
/// declared axes first in each dimension and returns [`None`] if `reported` does not extend `declared` in that order.
/// A dimension of `declared` that is sharded only along axes of size one is stored like a
/// replicated dimension, so the compiler reports it as replicated or as sharded along auto axes alone, and the result
/// keeps the axes that `declared` (i.e., the output type) records for it (e.g., `[{"e", "a"}]` for a declared `[{"e"}]`
/// with `e` of size one that the compiler reports as `[{"a"}]`).
fn with_declared_singleton_axes(reported: &Sharding, declared: &Sharding) -> Option<Sharding> {
    let mesh = declared.mesh();
    let axes = |dimension: &ShardingDimension| match dimension {
        ShardingDimension::Sharded(axes) => axes.clone(),
        ShardingDimension::Replicated | ShardingDimension::Unconstrained => Vec::new(),
    };
    let dimensions = reported
        .dimensions()
        .iter()
        .zip(declared.dimensions())
        .map(|(reported, declared)| {
            let (reported, mut declared) = (axes(reported), axes(declared));
            let stored = declared
                .iter()
                .filter(|axis| mesh.axis_index(axis).is_some_and(|index| mesh.axes()[index].size() > 1))
                .collect::<Vec<_>>();
            if reported.len() < stored.len()
                || !reported.iter().zip(&stored).all(|(reported, stored)| reported == *stored)
            {
                return None;
            }
            declared.extend(reported[stored.len()..].iter().cloned());
            Some(if declared.is_empty() { ShardingDimension::Replicated } else { ShardingDimension::Sharded(declared) })
        })
        .collect::<Option<Vec<_>>>()?;
    reported.with_dimensions(dimensions).ok()
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::sync::{Arc, mpsc};
    use std::time::Duration;

    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use ryft_core::{
        AddOperation, ArrayType, CompilationDomain, CompositeKey, CompositeOperation, Context, CustomRuleDefinition,
        CustomRuleRegistration, DataType, Device, DeviceMesh, Differentiate, Error as CoreError, Layout, LogicalMesh,
        Memory, MeshAxis, MeshAxisType, NamedComposite, Place, Placeholder, Placement, ProgramBuilder, ProgramError,
        ScanOperation, Sharding, ShardingDimension, StridedLayout, ValueProjection, differentiate_at,
    };
    use ryft_pjrt::{BufferSpecification, BufferType, Error as PjrtError, ExecutionFence};

    #[cfg(feature = "mps")]
    use ryft_core::ConstrainShardingOperation;

    use crate::lowering::rules::tests::test_lowering_rules;
    use crate::sessions::tests::{domain_mesh, two_device_mesh};
    use crate::tests::{cpu_client, other_cpu_client, session_with_remote_devices, values_to_bytes};
    use crate::{
        Array, ArrayError, CompilationOptions, CompileTracer, Constant, Error, FromPjrt, Operation, PlacementOptions,
        RetainedArray, Session, StatefulCompiledFunction, Type, Value, compile,
    };

    #[cfg(feature = "mps")]
    use crate::tests::mps_client;

    use super::*;

    #[test]
    fn test_validate_placements_follows_the_regions_that_are_lowered() {
        // A named composite call whose body places its input on a device outside the mesh of the program is rejected
        // where lowering emits that body, and accepted on a target whose backend implementation replaces the whole
        // call (`ryft.tests.xla_named_square` version 1 on CUDA), which never lowers the body.
        let vector_type = ArrayType::new_static(DataType::F32, [4]);
        let mesh = DeviceMesh::new(LogicalMesh::single_device(), vec![Device::new(0, 0)]).unwrap();
        let elsewhere = Device::new(1, 0);
        let body = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let input = builder.add_input(vector_type.clone().into());
            let target = PlacementRequest::from(elsewhere);
            let output =
                builder.add_instruction(PlaceOperation::new(target, None), Vec::new(), vec![input], None).unwrap()[0];
            Arc::new(builder.build(vec![output], vec![Placeholder], vec![Placeholder]).unwrap())
        };
        let key = CompositeKey::new("ryft.tests.xla_named_square".to_string(), 1);
        let named = NamedComposite::new(key, |types: &[Type]| Ok(types.to_vec()), |inputs| Ok(vec![inputs[0].clone()]));
        let rules = CustomRuleRegistration::new(CustomRuleDefinition::new("placing").with_named_composite(named));
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(vector_type.into());
        let operation = Operation::Composite(CompositeOperation::new(rules.reference()));
        let regions = vec![builder.intern_callee(&body, None).unwrap()];
        let output = builder.add_instruction(operation, regions, vec![input], None).unwrap()[0];
        let program = builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder]);
        let program = program.unwrap();
        let lowering_rules = test_lowering_rules();
        let validate = |target_platform| {
            validate_placements(&program, &mesh, true, target_platform, &lowering_rules)
                .map_err(|error| error.to_string())
        };
        assert_eq!(validate(Some("cuda")), Ok(()));
        assert_eq!(
            validate(Some("cpu")),
            Err(Error::Compilation(CompilationError::PlacementDeviceMismatch {
                device: elsewhere,
                program_mesh: mesh.clone()
            })
            .to_string()),
        );
        assert_eq!(validate(None), validate(Some("cpu")));
    }

    #[test]
    fn test_validate_placements_rejects_device_targets_outside_the_program_mesh() {
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let devices = session.addressable_devices().unwrap();
        let input_type = ArrayType::new_static(DataType::F32, [2]);
        let place_error = |device: Device, mesh: &DeviceMesh| {
            compile::<_, ArrayType, ArrayType>(
                |input: CompileTracer| session.place(input, PlacementOptions::to(device)).unwrap(),
                input_type.clone(),
                &session,
                CompilationOptions::new(mesh.clone()),
            )
            .err()
            .unwrap()
        };

        // A device that is not the device of the mesh of the function is rejected.
        let mesh = DeviceMesh::new(
            LogicalMesh::new(vec![MeshAxis::new("x", 1, MeshAxisType::Explicit).unwrap()]).unwrap(),
            vec![devices[0]],
        )
        .unwrap();
        let error = place_error(devices[1], &mesh);
        assert!(matches!(
            &error,
            Error::Compilation(CompilationError::PlacementDeviceMismatch { device, program_mesh })
                if device == &devices[1] && program_mesh == &mesh,
        ));
        assert_eq!(
            error.to_string(),
            format!(
                "cannot `place` a value on the device {} inside a program compiled for the devices [{}] of mesh \
                 `{}`",
                devices[1].id(),
                devices[0].id(),
                mesh.logical_mesh(),
            ),
        );

        // So is a device of a mesh with more than one device, because the value is not placed on that device alone.
        let mesh = two_device_mesh(client, MeshAxisType::Explicit);
        let error = place_error(devices[0], &mesh);
        assert!(matches!(
            &error,
            Error::Compilation(CompilationError::PlacementDeviceMismatch { device, program_mesh })
                if device == &devices[0] && program_mesh == &mesh,
        ));
        assert_eq!(
            error.to_string(),
            format!(
                "cannot `place` a value on the device {} inside a program compiled for the devices [{}, {}] of \
                 mesh `{}`",
                devices[0].id(),
                devices[0].id(),
                devices[1].id(),
                mesh.logical_mesh(),
            ),
        );

        // Only targets are validated, so the same device as the source of a value without a tracked sharding compiles
        // on a mesh of two devices, with or without a target, and the function returns its input on that mesh.
        let mesh = two_device_mesh(client, MeshAxisType::Auto);
        let input =
            Array::from_host_buffer(&session, input_type.clone(), mesh.clone(), None, values_to_bytes(&[1f32, 2.]))
                .unwrap();
        let cases = [
            (
                Some(PlacementRequest::from(Memory::Device)),
                indoc! {"
                    lambda %0:f32[2] .
                    let %1:f32[2] = place [source=device(0), target=in_place(memory=Device)] %0
                    in (%1)"
                },
            ),
            (
                None,
                indoc! {"
                    lambda %0:f32[2] .
                    let %1:f32[2] = place [source=device(0)] %0
                    in (%1)"
                },
            ),
        ];
        for (target, rendering) in cases {
            let source = Some(PlacementRequest::from(devices[0]));
            let options = PlacementOptions::<PlacementRequest>::new(target, source, None, None);
            let compiled = compile::<_, ArrayType, ArrayType>(
                |input: CompileTracer| session.place(input, options.clone()).unwrap(),
                input_type.clone(),
                &session,
                CompilationOptions::new(mesh.clone()),
            )
            .unwrap();
            assert_eq!(compiled.source_program().program().to_string(), rendering);
            let output = compiled.executable().execute(&session, input.clone()).unwrap();
            assert_eq!(output.mesh(), &mesh);
            assert!(output.is_committed());
            assert_eq!(output.copy_to_host().unwrap().elements::<f32>().unwrap(), vec![1., 2.]);
        }
    }

    #[test]
    fn test_validate_placements_skips_the_bodies_of_scans_without_iterations() {
        // A scan whose body places each slice on a device outside the mesh of the program is rejected when its length
        // admits an iteration, and accepted on every target when its length is zero, because lowering then emits
        // nothing of its body (refer to `omits_regions`).
        let mesh = DeviceMesh::new(LogicalMesh::single_device(), vec![Device::new(0, 0)]).unwrap();
        let elsewhere = Device::new(1, 0);
        let program = |length: usize| {
            let mut body = ProgramBuilder::<Constant, Operation>::new();
            body.add_input(ArrayType::scalar(DataType::I64).into());
            let slice = body.add_input(ArrayType::new_static(DataType::F32, [4]).into());
            let target = PlacementRequest::from(elsewhere);
            let placed =
                body.add_instruction(PlaceOperation::new(target, None), Vec::new(), vec![slice], None).unwrap()[0];
            let body: FlatProgram<Session> = body.build(vec![placed], vec![Placeholder; 2], vec![Placeholder]).unwrap();
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let body = builder.import_program(body);
            let stack = builder.add_input(ArrayType::new_static(DataType::F32, [length, 4]).into());
            let scan = ScanOperation::<Type>::new(0, length);
            let output = builder.add_instruction(scan, vec![body], vec![stack], None).unwrap()[0];
            builder
                .build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])
                .unwrap()
        };
        let validate = |length, target_platform| {
            validate_placements(&program(length), &mesh, true, target_platform, LoweringRules::builtin())
                .map_err(|error| error.to_string())
        };
        let rejected = Err(Error::Compilation(CompilationError::PlacementDeviceMismatch {
            device: elsewhere,
            program_mesh: mesh.clone(),
        })
        .to_string());
        assert_eq!(validate(0, Some("cpu")), Ok(()));
        assert_eq!(validate(0, None), Ok(()));
        assert_eq!(validate(1, Some("cpu")), rejected);
        assert_eq!(validate(1, None), rejected);
    }

    #[test]
    fn test_validate_placements_admits_sources_off_the_program_mesh() {
        // A source states where the caller expects the input to live, and the forward program moves nothing to it, so
        // a source on devices outside the mesh of the program, of an ordinary value or of one that varies along a
        // manual axis, and a split source of a bounded dynamic program are admitted. Before, all three were rejected
        // because transposition would return the cotangent to them.
        let manual = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let explicit = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let program = |sharding: Sharding, source_devices: Vec<Device>| {
            let input_type = ArrayType::new_static(DataType::F32, [4]).with_sharding(sharding.clone()).unwrap();
            let source_mesh = DeviceMesh::new(sharding.mesh().clone(), source_devices).unwrap();
            let source = Placement::new(source_mesh, sharding).unwrap();
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let input = builder.add_input(input_type.into());
            let operation = PlaceOperation::new(None, source);
            let output = builder.add_instruction(operation, Vec::new(), vec![input], None).unwrap()[0];
            builder
                .build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])
                .unwrap()
        };
        let (first, second) = (vec![Device::new(0, 0), Device::new(1, 0)], vec![Device::new(2, 0), Device::new(3, 0)]);
        let replicated = Sharding::replicated(manual.clone(), 1);
        let varying = replicated.clone().with_varying_manual_axes(["x"]).unwrap();
        let split = Sharding::new(explicit.clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        for (sharding, source_devices, logical_mesh, use_shardy_partitioner) in [
            (replicated, second.clone(), manual.clone(), true),
            (varying, second, manual, true),
            (split, first.clone(), explicit.clone(), false),
        ] {
            let mesh = DeviceMesh::new(logical_mesh, first.clone()).unwrap();
            let program = program(sharding, source_devices);
            assert_eq!(
                validate_placements(&program, &mesh, use_shardy_partitioner, None, LoweringRules::builtin())
                    .map_err(|error| error.to_string()),
                Ok(()),
            );
        }
    }

    #[test]
    fn test_validate_placements_ignores_inferred_sources() {
        // Linearizing a placement of an array on the first device infers that device as the source to which
        // transposition returns the cotangent, which constrains nothing forward, so the pushforward compiles and runs
        // on the second device, where its tangent lives, with and without a target there. Before, both were rejected
        // there. A source that the caller gives constrains the forward program no more (refer to
        // `test_validate_placements_admits_sources_off_the_program_mesh`).
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let devices = client.addressable_devices().unwrap();
        let devices = devices.iter().map(|device| Device::from_pjrt(device).unwrap()).collect::<Vec<_>>();
        let second = DeviceMesh::new(LogicalMesh::single_device(), vec![devices[1]]).unwrap();
        let r#type = ArrayType::new_static(DataType::F32, [2]);
        let upload = |values: &[f32]| {
            Array::from_host_buffer(&session, r#type.clone(), None, None, values_to_bytes(values)).unwrap()
        };
        let primal = upload(&[1.0, 2.0]);
        let tangent = upload(&[3.0, 4.0]).place(&devices[1], None).unwrap();
        for target in [None, Some(PlacementRequest::from(devices[1]))] {
            let (_, pushforward) = session
                .differentiate_at(Value::Array(primal.clone()))
                .linearize(|input| {
                    let input = ValueProjection::<ArrayType>::into_projected(input)?;
                    Ok(input.place(&target, None)?.into_value())
                })
                .unwrap();
            let program = pushforward.program();
            assert_eq!(
                validate_placements(program, &second, true, None, LoweringRules::builtin())
                    .map_err(|error| error.to_string()),
                Ok(())
            );
            let lowered = session.lower_program(program, 0, &CompilationOptions::new(second.clone())).unwrap();
            let compiled = session.compile_program(&lowered).unwrap();
            let outputs = CompilationDomain::execute(&session, &compiled, vec![Value::Array(tangent.clone())]).unwrap();
            let [Value::Array(output)] = outputs.as_slice() else {
                panic!("expected one array output");
            };
            let values = output.copy_to_host().unwrap().elements::<f32>().unwrap();
            assert_eq!((output.mesh().devices().to_vec(), values), (vec![devices[1]], vec![3.0, 4.0]));
        }
    }

    #[test]
    fn test_session_compile_place_with_sources_on_the_program_mesh() {
        // A device source on the sole device of the program mesh, and a resolved source over the program mesh, are
        // accepted in the forward function and in its reverse mode derivative inside the same compiled function, whose
        // transposed placement moves the cotangent onto those devices.
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let devices = session.addressable_devices().unwrap();
        let logical_mesh = LogicalMesh::new(vec![MeshAxis::new("a", 1, MeshAxisType::Auto).unwrap()]).unwrap();
        let mesh = DeviceMesh::new(logical_mesh.clone(), vec![devices[1]]).unwrap();
        let r#type = ArrayType::new_static(DataType::F32, [4]);
        let upload = |values: &[f32]| {
            Array::from_host_buffer(&session, r#type.clone(), mesh.clone(), None, values_to_bytes(values)).unwrap()
        };
        let cases = [
            (
                PlacementRequest::from(devices[1]),
                indoc! {"
                    lambda %0:f32[4] .
                    let %1:f32[4] = place [source=device(1), target=in_place(memory=Device)] %0
                    in (%1)"
                },
                indoc! {"
                    lambda %0:f32[4], %1:f32[4] .
                    let %2:f32[4] = place [target=device(1, memory=Device), may_alias=false] %1
                    in (%2)"
                },
            ),
            (
                PlacementRequest::from(Placement::new(mesh.clone(), Sharding::replicated(logical_mesh, 1)).unwrap()),
                indoc! {"
                    lambda %0:f32[4] .
                    let %1:f32[4] = place [
                        source={mesh<['a'=1:auto]>, devices=[1], sharding={mesh<['a'=1:auto]>, [{}]}},
                        target=in_place(memory=Device),
                    ] %0
                    in (%1)"
                },
                indoc! {"
                    lambda %0:f32[4], %1:f32[4] .
                    let %2:f32[4][sharding={mesh<['a'=1:auto]>, [{}]}] = place [
                        target={mesh<['a'=1:auto]>, devices=[1], sharding={mesh<['a'=1:auto]>, [{}]}, memory=Device},
                        may_alias=false,
                    ] %1
                        %3:f32[4] = broadcast [output_type=f32[4], output_axes=[0]] %2
                    in (%3)"
                },
            ),
        ];
        for (source, forward_rendering, reverse_rendering) in cases {
            let options = || PlacementOptions::to(PlacementRequest::from(Memory::Device)).with_source(source.clone());
            let forward = compile::<_, ArrayType, ArrayType>(
                |x: CompileTracer| session.place(x, options()).unwrap(),
                r#type.clone(),
                &session,
                CompilationOptions::new(mesh.clone()),
            )
            .unwrap();
            assert_eq!(forward.source_program().program().to_string(), forward_rendering);
            let output = forward.executable().execute(&session, upload(&[1., 2., 3., 4.])).unwrap();
            assert_eq!(output.mesh(), &mesh);
            assert_eq!(output.copy_to_host().unwrap().elements::<f32>().unwrap(), vec![1., 2., 3., 4.]);

            let reverse = compile::<_, (ArrayType, ArrayType), ArrayType>(
                |(x, seed): (CompileTracer, CompileTracer)| {
                    let (_, pullback) = differentiate_at(x).vjp(|x| Ok(session.place(x, options()).unwrap())).unwrap();
                    pullback.apply_materialized(seed).unwrap()
                },
                (r#type.clone(), r#type.clone()),
                &session,
                CompilationOptions::new(mesh.clone()),
            )
            .unwrap();
            assert_eq!(reverse.source_program().program().to_string(), reverse_rendering);
            let cotangent = reverse
                .executable()
                .execute(&session, (upload(&[1., 2., 3., 4.]), upload(&[5., 6., 7., 8.])))
                .unwrap();
            assert_eq!(cotangent.mesh(), &mesh);
            assert_eq!(cotangent.copy_to_host().unwrap().elements::<f32>().unwrap(), vec![5., 6., 7., 8.]);
        }
    }

    #[test]
    fn test_session_compile_place_with_sources_off_the_program_mesh() {
        // A targetless `place` whose source names devices outside the mesh that a function is compiled for leaves the
        // input where it is, so the compiled function returns what the eager placement returns (devices, commitment,
        // and values), as JAX compiles `device_put(x, src=...)` inside `jit` for sources on any devices. Before, it
        // was rejected because transposition would return the cotangent to the source. Its reverse mode program holds
        // the transposed placement, whose target is that source, so it is still rejected as a target outside the
        // program mesh, and a source that does not match the input type is rejected by the type rule on both paths.
        let client = cpu_client(4);
        let session = Session::builder().client(client).build().unwrap();
        let devices = client.addressable_devices().unwrap();
        let devices = devices.iter().map(|device| Device::from_pjrt(device).unwrap()).collect::<Vec<_>>();
        let mesh = two_device_mesh(client, MeshAxisType::Explicit);
        let elsewhere = DeviceMesh::new(mesh.logical_mesh().clone(), devices[2..4].to_vec()).unwrap();
        let replicated = Sharding::replicated(mesh.logical_mesh().clone(), 1);
        let split = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let bytes = values_to_bytes(&[1f32, 2., 3., 4.]);
        let committed_type = ArrayType::new_static(DataType::F32, [4]).with_sharding(replicated.clone()).unwrap();
        let committed = Array::from_host_buffer(&session, committed_type, mesh.clone(), None, &bytes).unwrap();
        let uncommitted =
            Array::from_host_buffer(&session, ArrayType::new_static(DataType::F32, [4]), None, None, &bytes).unwrap();
        let observe = |array: &Array| {
            let values = array.copy_to_host().unwrap().elements::<f32>().unwrap();
            (array.mesh().devices().to_vec(), array.is_committed(), values)
        };

        // Returns the eager output and the compiled output of a placement of `input` without a target and with
        // `source`, compiled for the mesh of `input`.
        let options = |source: &PlacementRequest| PlacementOptions::default().with_source(source.clone());
        let place = |input: &Array, source: &PlacementRequest| {
            let options = || options(source);
            let eager = session.place(input.clone(), options()).map(|output| observe(&output));
            let error = RefCell::new(None);
            let compiled = compile::<_, ArrayType, ArrayType>(
                |x: CompileTracer| {
                    session.place(x.clone(), options()).unwrap_or_else(|failure| {
                        error.replace(Some(failure));
                        x
                    })
                },
                input.r#type().into_owned(),
                &session,
                CompilationOptions::new(input.mesh().clone()),
            );
            let compiled = match (error.take(), compiled) {
                (Some(error), _) | (None, Err(error)) => Err(error.to_string()),
                (None, Ok(function)) => function
                    .executable()
                    .execute(&session, input.clone())
                    .map(|output| observe(&output))
                    .map_err(|error| error.to_string()),
            };
            (eager.map_err(|error| error.to_string()), compiled)
        };

        // Returns the error of compiling the reverse mode program of the same placement for the mesh of `input`.
        let reverse = |input: &Array, source: &PlacementRequest| {
            compile::<_, (ArrayType, ArrayType), ArrayType>(
                |(x, seed): (CompileTracer, CompileTracer)| {
                    let (_, pullback) =
                        differentiate_at(x).vjp(|x| Ok(session.place(x, options(source)).unwrap())).unwrap();
                    pullback.apply_materialized(seed).unwrap()
                },
                (input.r#type().into_owned(), input.r#type().into_owned()),
                &session,
                CompilationOptions::new(input.mesh().clone()),
            )
            .err()
            .map(|error| error.to_string())
        };

        let source = PlacementRequest::from(Placement::new(elsewhere.clone(), replicated).unwrap());
        let (eager, compiled) = place(&committed, &source);
        assert_eq!(eager, Ok((devices[..2].to_vec(), true, vec![1., 2., 3., 4.])));
        assert_eq!(compiled, eager);
        let rejection = CompilationError::PlacementMeshMismatch { target: elsewhere.clone(), program_mesh: mesh };
        assert_eq!(reverse(&committed, &source), Some(Error::Compilation(rejection).to_string()));

        let source = PlacementRequest::from(devices[3]);
        let (eager, compiled) = place(&uncommitted, &source);
        assert_eq!(eager, Ok((vec![devices[0]], false, vec![1., 2., 3., 4.])));
        assert_eq!(compiled, eager);
        // The untracked input leaves the transposed placement's source as a bare device request.
        let rejection =
            CompilationError::PlacementDeviceMismatch { device: devices[3], program_mesh: uncommitted.mesh().clone() };
        assert_eq!(reverse(&uncommitted, &source), Some(Error::Compilation(rejection).to_string()));

        let (eager, compiled) =
            place(&committed, &PlacementRequest::from(Placement::new(elsewhere, split.clone()).unwrap()));
        let mismatch = format!(
            "`place` source sharding `{split}` does not match the input type `{}`",
            committed.r#type().into_owned(),
        );
        assert_eq!((eager, compiled), (Err(mismatch.clone()), Err(mismatch)));
    }

    #[test]
    fn test_placed_constant_places_captures_on_the_devices_that_the_function_names() {
        // An uncommitted capture that this process uploaded on its first device is placed on both devices of a
        // function compiled for them, and that placement, which the executable passes and exposes among its captures,
        // has the facts of an array that is placed on those devices directly: it is committed to them, so that an
        // executable on one of them rejects it, and every process knows its devices, so that a move to a device of
        // another process plans a transfer (which the CPU plugin cannot make) instead of returning no shards.
        let client = cpu_client(2);
        let session = session_with_remote_devices(client, [Device::new(99, 1)]);
        let mesh = two_device_mesh(client, MeshAxisType::Auto);
        let r#type = ArrayType::scalar(DataType::F32);
        let upload = |mesh: Option<DeviceMesh>| {
            Array::from_host_buffer(&session, r#type.clone(), mesh, None, 3f32.to_ne_bytes()).unwrap()
        };
        let capture = upload(None);
        assert!(!capture.is_committed());
        assert!(capture.is_locally_assigned());
        let function = crate::StatefulCompiledFunction::<Type, Type>::compile(
            |_, captures, _| Ok(captures[0].clone()),
            vec![Value::Array(capture)],
            Type::Array(r#type.clone()),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let [Value::Array(placed)] = function.executable().captures() else {
            panic!("expected one captured array");
        };
        let direct = upload(Some(mesh.clone()));
        let first = DeviceMesh::new(LogicalMesh::single_device(), vec![mesh.devices()[0]]).unwrap();
        let identity = crate::compile::<_, ArrayType, ArrayType>(
            |input| input,
            r#type.clone(),
            &session,
            CompilationOptions::new(first.clone()),
        )
        .unwrap();
        let facts = |array: &Array| {
            let values = array.copy_to_host().unwrap().elements::<f32>().unwrap();
            let executed = identity.executable().execute(&session, array.clone()).map_err(|error| error.to_string());
            let moved =
                array.to_placement(&session, Device::new(99, 1)).map(|array| array.addressable_shards().count());
            (
                array.mesh().devices().to_vec(),
                array.is_committed(),
                array.is_locally_assigned(),
                values,
                executed.map(|_| ()),
                moved.map_err(|error| error.to_string()),
            )
        };
        assert_eq!(facts(placed), facts(&direct));
        assert_eq!(
            facts(placed),
            (
                mesh.devices().to_vec(),
                true,
                false,
                vec![3.0],
                Err("public input #0 is committed to devices [0, 1], but the executable requires [0]".to_string()),
                Err("the cross-host transfers extension is not provided by the PJRT plugin".to_string()),
            ),
        );

        // A capture that already lives on the devices of the function is not copied, but it is handed out with the same
        // facts as a placement onto those devices, so that every process holds the same facts whether the capture
        // started on the devices of the function or elsewhere (e.g., the same capture without a target, on the first
        // device of the process that holds the function and on the device of another process).
        let capture = upload(None);
        let function = crate::StatefulCompiledFunction::<Type, Type>::compile(
            |_, captures, _| Ok(captures[0].clone()),
            vec![Value::Array(capture.clone())],
            Type::Array(r#type.clone()),
            &session,
            CompilationOptions::new(first.clone()),
        )
        .unwrap();
        let [Value::Array(found)] = function.executable().captures() else {
            panic!("expected one captured array");
        };
        assert!(Arc::ptr_eq(found.shards()[0].buffer().unwrap(), capture.shards()[0].buffer().unwrap()));
        assert_eq!(facts(found), facts(&upload(Some(first.clone()))));
        assert_eq!(
            facts(found),
            (
                vec![mesh.devices()[0]],
                true,
                false,
                vec![3.0],
                Ok(()),
                Err("the cross-host transfers extension is not provided by the PJRT plugin".to_string()),
            ),
        );
    }

    #[test]
    fn test_placed_constant_rejects_another_client_before_the_placement_attempt() {
        // A device names portable coordinates, so a session of another client with the same devices requests the
        // placement of a retention with the same mesh and sharding as its own client. That request submits nothing,
        // so it is rejected before it can consume the one placement attempt (refer to `RetainedArray::placed`) of
        // the client that owns the retention. Before, the owning client then failed to place its own capture.
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let foreign_session = Session::builder().client(other_cpu_client(2)).build().unwrap();
        let r#type = ArrayType::scalar(DataType::F32);
        let upload = Array::from_host_buffer(&session, r#type.clone(), None, None, 3f32.to_ne_bytes()).unwrap();
        let retained = RetainedArray::new(&upload).with_declared_type(r#type);
        let device = Device::from_pjrt(&client.addressable_devices().unwrap()[1]).unwrap();
        let logical_mesh = LogicalMesh::new(vec![MeshAxis::new("q", 1, MeshAxisType::Explicit).unwrap()]).unwrap();
        let mesh = DeviceMesh::new(logical_mesh, vec![device]).unwrap();
        let expected = CoreError::Program(TypeError::invalid(format!(
            "session constant `{retained}` retains an array of a different PJRT client than the client of this session",
        ))
        .into());
        assert!(matches!(
            placed_constant(&foreign_session, &retained, &mesh),
            Err(Error::Core(error)) if *error == expected,
        ));
        let placed = placed_constant(&session, &retained, &mesh).unwrap().unwrap().to_array(&session).unwrap();
        let values = placed.copy_to_host().unwrap().elements::<f32>().unwrap();
        assert_eq!((placed.mesh().devices().to_vec(), placed.is_committed(), values), (vec![device], true, vec![3.0]));
    }

    #[test]
    fn test_placed_constant_validates_source_devices_independently_of_cached_placement() {
        let client = cpu_client(1);
        let narrow = Session::builder().client(client).build().unwrap();
        let local = Device::from_pjrt(&client.addressable_devices().unwrap()[0]).unwrap();
        let remote = Device::new(local.id() + 1, local.process_index() + 1);
        let broad = session_with_remote_devices(client, [remote]);
        let source = DeviceMesh::new(LogicalMesh::single_device(), vec![remote]).unwrap();
        let target = DeviceMesh::new(LogicalMesh::single_device(), vec![local]).unwrap();
        let r#type = ArrayType::scalar(DataType::Zero);

        // A zero-space capture exercises the shared placement without requiring a remote transfer.
        let retain = || {
            let array = Array::from_host_buffer(&broad, r#type.clone(), source.clone(), None, []).unwrap();
            RetainedArray::new(&array)
        };
        let reject = |capture: &RetainedArray| {
            assert!(matches!(
                placed_constant(&narrow, capture, &target),
                Err(Error::Array(error)) if matches!(
                    *error,
                    ArrayError::UnknownDevice { device_id, process_index }
                        if device_id == remote.id() && process_index == remote.process_index(),
                ),
            ));
            let message =
                ArrayError::UnknownDevice { device_id: remote.id(), process_index: remote.process_index() }.to_string();
            let lift = narrow.with_device_mesh(target.clone()).lift(Constant::Session(capture.clone()));
            for error in [capture.to_array(&narrow).unwrap_err(), lift.unwrap_err()] {
                assert!(matches!(error, ProgramError::Custom(_)));
                assert_eq!(error.to_string(), message);
            }
        };
        let place = |capture: &RetainedArray| {
            let placed = placed_constant(&broad, capture, &target).unwrap().unwrap();
            assert_eq!(placed.mesh(), &target);
        };

        let narrow_first = retain();
        reject(&narrow_first);
        place(&narrow_first);
        let broad_first = retain();
        place(&broad_first);
        reject(&broad_first);
    }

    #[test]
    fn test_placed_constant_fills_missing_local_replicas_once() {
        // A replicated capture on the devices of a function that holds the buffer of only one of its two local replicas
        // (e.g., a partial import) is placed onto its own mesh and sharding once, which copies that replica, so that the
        // executable holds a fully populated capture and every execution creates only its output. Before, it was passed
        // as it was, and every execution copied the same replica again. A capture without elements is placed once as
        // well, as execution would otherwise create its missing empty buffer on every call.
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let mesh = two_device_mesh(client, MeshAxisType::Explicit);
        let input_placement = Placement::new(mesh.clone(), Sharding::replicated(mesh.logical_mesh().clone(), 0));
        let input = session.place(0f32, PlacementOptions::to(input_placement.unwrap())).unwrap();
        for values in [(0..8).map(|value| value as f32).collect::<Vec<_>>(), Vec::new()] {
            let device = client.addressable_devices().unwrap()[0].clone();
            let bytes = values_to_bytes(&values);
            let dimensions = [values.len() as u64];
            let buffer = client.buffer(bytes.as_slice(), BufferType::F32, dimensions, None, device, None).unwrap();
            let r#type = ArrayType::new_static(DataType::F32, [values.len()]);
            let sharding = Sharding::replicated(mesh.logical_mesh().clone(), 1);
            let capture =
                Array::from_addressable_buffers(&session, r#type, mesh.clone(), Some(sharding), vec![buffer]).unwrap();
            let function = StatefulCompiledFunction::<Type, Type>::compile(
                |_, captures, _| Ok(captures[0].clone()),
                vec![Value::Array(capture.clone())],
                Type::Array(ArrayType::scalar(DataType::F32)),
                &session,
                CompilationOptions::new(mesh.clone()),
            )
            .unwrap();
            let [Value::Array(placed)] = function.executable().captures() else {
                panic!("expected one captured array");
            };
            let held = placed.shards().iter().map(|shard| shard.buffer().is_some()).collect::<Vec<_>>();
            assert_eq!(held, [true, true]);
            // A held buffer with elements is kept, whereas a placement may give an empty one a new empty buffer.
            let held_buffer = capture.shards()[0].buffer().unwrap();
            let keeps_held_buffer = Arc::ptr_eq(placed.shards()[0].buffer().unwrap(), held_buffer);
            assert_eq!(keeps_held_buffer, !values.is_empty());
            let executions = (0..3)
                .map(|_| {
                    let statistics = session.array_statistics();
                    let output = function.execute_statefully_and_wait(&session, Value::Array(input.clone())).unwrap();
                    let created = session.array_statistics().created_arrays - statistics.created_arrays;
                    let Value::Array(output) = output else { panic!("expected an array output") };
                    (created, output.copy_to_host().unwrap().elements::<f32>().unwrap())
                })
                .collect::<Vec<_>>();
            assert_eq!(executions, vec![(1, values); 3]);
        }
    }

    #[test]
    fn test_placed_constant_never_waits_for_pending_work() {
        // A request consults its own placement before it looks for another source, and never waits for the work of
        // another copy, so two identical requests for a capture of a pending upload and a request under another axis
        // name all return before the upload is filled. Before, the second request waited for the copy of the first.
        let client = cpu_client(1);
        let session = Session::builder().client(client).build().unwrap();
        let device = client.addressable_devices().unwrap()[0].clone();
        let specification = BufferSpecification::new(BufferType::F32, [1u64]);
        let manager = client.host_to_device_transfer_manager(vec![specification], device.default_memory().unwrap());
        let manager = manager.unwrap();
        let origin_device = Device::from_pjrt(&client.addressable_devices().unwrap()[0]).unwrap();
        let origin = DeviceMesh::new(LogicalMesh::single_device(), vec![origin_device]).unwrap();
        let r#type = ArrayType::new_static(DataType::F32, [1]);
        let buffers = vec![manager.retrieve_buffer(0).unwrap()];
        let upload = Array::from_addressable_buffers(&session, r#type.clone(), origin, None, buffers).unwrap();
        let retained = RetainedArray::new(&upload).with_declared_type(r#type);
        let (returned_sender, returned) = mpsc::channel();
        let requests = std::thread::spawn({
            let session = session.clone();
            move || {
                for name in ["q", "q", "r"] {
                    let placed = placed_constant(&session, &retained, &domain_mesh(client, name, 1)).unwrap();
                    returned_sender.send(placed.unwrap()).unwrap();
                }
            }
        });
        let placed = (0..3).map(|_| returned.recv_timeout(Duration::from_secs(10)).ok()).collect::<Vec<_>>();
        manager.transfer_data(0, Arc::new(3f32.to_ne_bytes().to_vec()), 0, true).unwrap().r#await().unwrap();
        requests.join().unwrap();
        let placed = placed
            .into_iter()
            .map(|placed| placed.expect("a request waited for the pending upload"))
            .collect::<Vec<_>>();
        assert_eq!(placed[0], placed[1]);
        let values = placed
            .iter()
            .map(|placed| placed.to_array(&session).unwrap().copy_to_host().unwrap().elements::<f32>().unwrap());
        assert_eq!(values.collect::<Vec<_>>(), vec![vec![3.0]; 3]);
    }

    #[test]
    fn test_placed_constant_shares_one_copy_of_a_locally_assigned_capture_between_names() {
        // A capture with locally assigned devices is placed by every process with local work only, so its placements
        // cannot communicate, even onto devices of two processes, and placements onto meshes that differ only in their
        // axis names share one copy once it has completed. Before, each of eight names held a copy of its own. The
        // capture lives on the first device and the destination on the second, so that the copy is a buffer of its own.
        let client = cpu_client(2);
        let local = Device::from_pjrt(&client.addressable_devices().unwrap()[1]).unwrap();
        let remote = Device::new(local.id() + 1, local.process_index() + 1);
        let session = session_with_remote_devices(client, [remote]);
        let r#type = ArrayType::scalar(DataType::F32);
        let upload = Array::from_host_buffer(&session, r#type.clone(), None, None, 3f32.to_ne_bytes()).unwrap();
        assert!(upload.is_locally_assigned());
        let retained = RetainedArray::new(&upload).with_declared_type(r#type);
        let mesh = |name: String| {
            let logical_mesh = LogicalMesh::new(vec![MeshAxis::new(name, 2, MeshAxisType::Explicit).unwrap()]).unwrap();
            DeviceMesh::new(logical_mesh, vec![local, remote]).unwrap()
        };
        let place = |index: usize| {
            let placed = placed_constant(&session, &retained, &mesh(format!("n{index}"))).unwrap().unwrap();
            placed.to_array(&session).unwrap()
        };
        let buffer = |array: &Array| Arc::clone(array.addressable_shards().next().unwrap().buffer().unwrap());
        let target = mesh("n0".to_string());
        assert!(!retained.placement_communicates(&target, &Sharding::replicated(target.logical_mesh().clone(), 0)));
        let first = place(0);
        first.block_until_ready().unwrap();
        let buffers = (0..8).map(|index| buffer(&place(index))).collect::<Vec<_>>();
        assert!(buffers.iter().all(|placed| Arc::ptr_eq(placed, &buffer(&first))));
        assert!(!Arc::ptr_eq(&buffer(&first), &buffer(&upload)));
    }

    #[test]
    fn test_placed_constant_preserves_capture_completion_with_shared_buffers() {
        // Two captures share the buffer of one array but complete with different fences (e.g., an output that aliases
        // an existing array, refer to `Array::with_execution_fence`). Placing either one reuses the placed buffer of
        // the other while each placement observes the fence of its own capture.
        let client = cpu_client(3);
        let session = Session::builder().client(client).build().unwrap();
        let devices = client.addressable_devices().unwrap();
        let device = |index: usize| Device::from_pjrt(&devices[index]).unwrap();
        let mesh = |index| DeviceMesh::new(LogicalMesh::single_device(), vec![device(index)]).unwrap();
        let scalar_type = ArrayType::scalar(DataType::F32);
        let healthy =
            Array::from_host_buffer(&session, scalar_type.clone(), mesh(0), None, 4f32.to_ne_bytes()).unwrap();
        let (event, promise) = client.event(()).unwrap();
        promise.set(Some(PjrtError::aborted("capture producer failed"))).unwrap();
        let dependent = healthy.clone().with_execution_fence(ExecutionFence::new(vec![event]));
        let buffer = |array: &Array| Arc::clone(array.shards()[0].buffer().unwrap());
        assert!(Arc::ptr_eq(&buffer(&dependent), &buffer(&healthy)));

        let healthy = RetainedArray::new(&healthy).with_declared_type(scalar_type.clone());
        let dependent = RetainedArray::new(&dependent).with_declared_type(scalar_type);
        assert_ne!(healthy, dependent);
        let is_failed = |result: Result<(), Error>| {
            assert!(matches!(result, Err(Error::Pjrt(PjrtError::Aborted { message, .. }))
                if message == "capture producer failed"));
        };

        // Lifts share the physical placement in either request order while each lift observes its own fence.
        let lift = |capture: &RetainedArray, target: &DeviceMesh| {
            let Value::Array(array) =
                session.with_device_mesh(target.clone()).lift(Constant::Session(capture.clone())).unwrap()
            else {
                panic!("expected a lifted capture")
            };
            array
        };
        let warm_healthy = lift(&healthy, &mesh(1));
        warm_healthy.block_until_ready().unwrap();
        let warm_failed = lift(&dependent, &mesh(1));
        assert!(Arc::ptr_eq(&buffer(&warm_healthy), &buffer(&warm_failed)));
        is_failed(warm_failed.block_until_ready());

        let cold_failed = lift(&dependent, &mesh(2));
        is_failed(cold_failed.block_until_ready());
        let cold_healthy = lift(&healthy, &mesh(2));
        assert!(Arc::ptr_eq(&buffer(&cold_failed), &buffer(&cold_healthy)));
        assert_eq!(cold_healthy.copy_to_host().unwrap().elements::<f32>().unwrap(), vec![4.0]);

        // A different mesh name misses the exact key but can reuse the completed copy's buffers.
        let renamed_mesh = LogicalMesh::new(vec![MeshAxis::new("x", 1, MeshAxisType::Auto).unwrap()]).unwrap();
        let renamed = DeviceMesh::new(renamed_mesh, vec![device(2)]).unwrap();
        let reused = lift(&dependent, &renamed);
        assert!(Arc::ptr_eq(&buffer(&cold_healthy), &buffer(&reused)));
        is_failed(reused.block_until_ready());

        // Compiled constants have separate hidden slots even when both captures share the same placed buffer.
        let execute = |target: DeviceMesh, captures: &[RetainedArray]| {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let outputs = captures
                .iter()
                .map(|capture| builder.add_constant(Constant::Session(capture.clone())))
                .collect::<Vec<_>>();
            let program: FlatProgram<Session> =
                builder.build(outputs, Vec::new(), vec![Placeholder; captures.len()]).unwrap();
            let lowered = session.lower_program(&program, 0, &CompilationOptions::new(target)).unwrap();
            assert_eq!(lowered.session_constants().len(), captures.len());
            let (program, captures) = CompilationDomain::compile(&session, &lowered).unwrap();
            let inputs = captures
                .into_iter()
                .map(|value| {
                    let Value::Array(array) = value else { panic!("expected an executable capture") };
                    array
                })
                .collect();
            session.execute_program(&program, inputs).and_then(|arrays| {
                arrays
                    .into_iter()
                    .map(|array| array.copy_to_host()?.elements::<f32>().map_err(Error::from))
                    .collect::<Result<Vec<_>, Error>>()
            })
        };
        assert_eq!(execute(mesh(1), std::slice::from_ref(&healthy)).unwrap(), vec![vec![4.0]]);
        is_failed(execute(mesh(1), &[healthy, dependent]).map(|_| ()));
    }

    #[test]
    fn test_placed_constant_rejects_misattributed_devices_before_the_placement_attempt() {
        // Like direct placement (refer to `test_array_to_placement_rejects_misattributed_target_devices`), this
        // rejects a target that assigns this process's device to another process or assigns an unaddressable device
        // to this process. Every process rejects the target before attempting placement. Previously, the process
        // that owns the device accepted it.
        let client = cpu_client(1);
        let session = Session::builder().client(client).build().unwrap();
        let local = Device::from_pjrt(&client.addressable_devices().unwrap()[0]).unwrap();
        let (device_id, process_index) = (local.id(), local.process_index());
        let r#type = ArrayType::scalar(DataType::F32);
        let upload = Array::from_host_buffer(&session, r#type.clone(), None, None, 3f32.to_ne_bytes()).unwrap();
        let retained = RetainedArray::new(&upload).with_declared_type(r#type);
        let mesh = |device: Device| {
            let logical_mesh = LogicalMesh::new(vec![MeshAxis::new("q", 1, MeshAxisType::Explicit).unwrap()]).unwrap();
            DeviceMesh::new(logical_mesh, vec![device]).unwrap()
        };
        let error = |mesh: &DeviceMesh| placed_constant(&session, &retained, mesh).unwrap_err().to_string();
        let misattributed = mesh(Device::new(device_id, process_index + 1));
        let message =
            format!("device {device_id} reports process index {process_index}, but expected {}", process_index + 1);
        assert_eq!([error(&misattributed), error(&misattributed)], [message.clone(), message]);
        let missing = mesh(Device::new(device_id + 999, process_index));
        let message =
            format!("device {} is not addressable by the PJRT client in process {process_index}", device_id + 999);
        assert_eq!(error(&missing), message);
    }

    #[test]
    fn test_placed_constant_takes_the_layout_of_the_capture_whatever_the_index_holds() {
        // A capture of two column shards with byte strides `[8, 4]` lives on two devices of another process, which a
        // metadata-only import describes, because the CPU plugin cannot allocate strided buffers. A replicated copy on
        // another device pair drops the layout, which no longer describes its shards. A later placement as the
        // original split on that pair keeps the layout as a placement of the capture itself does, rather than dropping
        // it because it started from that copy. Before, it dropped it.
        let client = cpu_client(1);
        let session = session_with_remote_devices(client, (0..4).map(|device| Device::new(2048 + device, 1)));
        let mesh = |name: &str, devices: [usize; 2]| {
            let logical_mesh = LogicalMesh::new(vec![MeshAxis::new(name, 2, MeshAxisType::Auto).unwrap()]).unwrap();
            DeviceMesh::new(logical_mesh, devices.map(|device| Device::new(2048 + device, 1)).to_vec()).unwrap()
        };
        let source_mesh = mesh("a", [0, 1]);
        let dimensions = vec![ShardingDimension::replicated(), ShardingDimension::sharded(["a"])];
        let sharding = Sharding::new(source_mesh.logical_mesh().clone(), dimensions).unwrap();
        let layout = Layout::Strided(StridedLayout::new(vec![8, 4]));
        let r#type = ArrayType::new_static(DataType::F32, [4, 4]).with_layout(layout.clone());
        let placed_layout = |after_replicated_copy: bool| {
            let (r#type, source_mesh, sharding) = (r#type.clone(), source_mesh.clone(), Some(sharding.clone()));
            let capture = Array::from_addressable_buffers(&session, r#type, source_mesh, sharding, Vec::new()).unwrap();
            let retained = RetainedArray::new(&capture);
            let retained = match capture.r#type().captured_type() {
                Some(captured_type) => retained.with_declared_type(captured_type),
                None => retained,
            };
            if after_replicated_copy {
                let copy = placed_constant(&session, &retained, &mesh("b", [2, 3])).unwrap().unwrap();
                assert_eq!(copy.r#type().layout(), None);
            }
            let placed = placed_constant(&session, &retained, &mesh("a", [2, 3])).unwrap().unwrap();
            placed.r#type().layout().cloned()
        };
        assert_eq!([placed_layout(false), placed_layout(true)], [Some(layout.clone()), Some(layout)]);
    }

    #[test]
    fn test_session_compile_program_keeps_singleton_axes_of_open_outputs() {
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let logical_mesh = LogicalMesh::new(vec![
            MeshAxis::new("e", 1, MeshAxisType::Explicit).unwrap(),
            MeshAxis::new("a", 2, MeshAxisType::Auto).unwrap(),
        ])
        .unwrap();
        let devices = client.addressable_devices().unwrap();
        let devices = devices.iter().map(|device| Device::from_pjrt(device).unwrap()).collect();
        let mesh = DeviceMesh::new(logical_mesh.clone(), devices).unwrap();
        let replicated = Sharding::replicated(logical_mesh.clone(), 1);
        let target_sharding = Sharding::new(logical_mesh, vec![ShardingDimension::sharded(["e"])]).unwrap();
        let input_type = ArrayType::new_static(DataType::I32, [4]).with_sharding(replicated.clone()).unwrap();
        let target = Placement::new(mesh.clone(), target_sharding).unwrap();
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(input_type.clone().into());
        let placed =
            builder.add_instruction(PlaceOperation::new(target, None), Vec::new(), vec![input], None).unwrap()[0];
        let output = builder.add_instruction(AddOperation::new(), Vec::new(), vec![placed, placed], None).unwrap()[0];
        let program: FlatProgram<Session> = builder.build(vec![output], vec![Placeholder], vec![Placeholder]).unwrap();

        // The output is left open over the auto axis `a`, and the compiler reports its placement without the explicit
        // axis `e` of size one that the output type records, because that axis does not change how the output is
        // stored. The two placements are physically the same along `e`, so the output keeps `e` from its type.
        let lowered = session.lower_program(&program, 0, &CompilationOptions::new(mesh.clone())).unwrap();
        assert_eq!(lowered.invocation().logical_open_outputs(), Some([true].as_slice()));
        let compiled = session.compile_program(&lowered).unwrap();
        assert_eq!(
            compiled.invocation().logical_output_shardings()[0].to_string(),
            "{mesh<['e'=1:explicit, 'a'=2:auto]>, [{'e'}]}",
        );
        let input =
            Array::from_host_buffer(&session, input_type, mesh, Some(replicated), values_to_bytes(&[1i32, 2, 3, 4]))
                .unwrap();
        let outputs = session.execute_program(&compiled, vec![input]).unwrap();
        assert_eq!(outputs[0].sharding(), &compiled.invocation().logical_output_shardings()[0]);
        assert_eq!(
            outputs[0].shards().iter().map(|shard| shard.shape().to_string()).collect::<Vec<_>>(),
            vec!["[4]", "[4]"],
        );
        assert_eq!(outputs[0].copy_to_host().unwrap().elements::<i32>().unwrap(), vec![2, 4, 6, 8]);
    }
}
