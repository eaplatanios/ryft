use ryft_core::{
    ArrayType, DeviceMesh, LogicalMesh, MeshAxisType, Parameterized, ProgramError, Sharding, Type as CoreType,
    TypeError, Typed,
};

use crate::arrays::host::validate_mesh_devices;
use crate::compilation::{CompilationError, ProgramBoundarySide};
use crate::{Error, RetainedArray, Session, Type};

// TODO(eaplatanios): Review from here onwards.

/// Applies optional input sharding overrides to `input_type`, preserving its parameter structure. Returns `input_type`
/// unchanged when `input_shardings` is [`None`].
///
/// Call this before [`ryft_core::StagedFunction::stage`] when using the generic core staging API with XLA sharding
/// overrides (passing [`CompilationOptions::input_shardings`](crate::CompilationOptions::input_shardings)). Tracing
/// must see the effective input shardings, and lowering rejects staged input types that disagree with the overrides.
/// The staging entry points in [`crate::compilation`] already apply this normalization.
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
/// let input_types = with_input_shardings(input_types, options.input_shardings())?;
/// assert_eq!(input_types, (Type::Array(input_type.with_sharding(sharding)?),));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn with_input_shardings<InputType: Parameterized<Type>>(
    input_type: InputType,
    input_shardings: Option<&[Sharding]>,
) -> Result<InputType, Error> {
    if input_shardings.is_none() {
        return Ok(input_type);
    }

    let input_structure = input_type.parameter_structure();
    let mut input_types = input_type.into_parameters().collect::<Vec<_>>();
    apply_signature_shardings(input_types.iter_mut(), input_shardings, ProgramBoundarySide::Input)?;
    Ok(InputType::from_parameters(input_structure, input_types).map_err(ProgramError::from)?)
}

/// Applies optional per-leaf sharding overrides to a public array IR signature, giving each overridden type its
/// override without auto mesh axes, which types never record (refer to [`ArrayType::with_sharding`]). The runtime
/// placement that an override requests over auto mesh axes is applied by lowering instead.
///
/// Input overrides must be applied before tracing, because tracers carry their input types and sharding-aware
/// operations read them. Retained dispatch applies them through
/// [`CompilationDomain::dispatch_signature`](ryft_core::CompilationDomain::dispatch_signature), the staging entry
/// points of this crate apply them through [`with_input_shardings`], and lowering rejects staged functions whose input
/// types do not carry them. Without overrides, the signature passes through unchecked here, and non-array boundary
/// leaves are rejected by later array-only conversions on the compile path.
///
/// # Errors
///
/// Returns [`CompilationError::UnsupportedReferenceAbi`] when input overrides are provided for a signature containing
/// an external reference input, because holder state derives its effective sharding from the compiled reference ABI.
/// Returns [`CompilationError::ShardingCountMismatch`] if the override count differs from the number of leaves, and a
/// [`TypeError`] or [`ShardingError`](ryft_core::ShardingError) if an override cannot be applied to a leaf type.
pub(super) fn apply_signature_shardings<'t>(
    types: impl ExactSizeIterator<Item = &'t mut Type>,
    shardings: Option<&[Sharding]>,
    side: ProgramBoundarySide,
) -> Result<(), Error> {
    let Some(shardings) = shardings else {
        return Ok(());
    };

    let mut types = types.collect::<Vec<_>>();
    if side == ProgramBoundarySide::Input && types.iter().any(|r#type| r#type.is_reference()) {
        return Err(Error::Compilation(CompilationError::UnsupportedReferenceAbi {
            reason: "external reference inputs do not support explicit input shardings".to_string(),
        }));
    }

    if shardings.len() != types.len() {
        return Err(Error::Compilation(CompilationError::ShardingCountMismatch {
            side,
            expected: types.len(),
            actual: shardings.len(),
        }));
    }

    for (r#type, sharding) in types.iter_mut().zip(shardings) {
        **r#type = match &**r#type {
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

/// Returns `constant`, an array that a function captures (i.e., a session constant of its program), placed where the
/// executable of the function that is compiled for `mesh` receives it, or [`None`] when the executable cannot receive
/// it on `mesh` (e.g., a capture whose type records a split over a mesh of another topology, or one with a pending
/// reduction over auto mesh axes, which lowering and admission reject). Lowering and eager dispatch use this placement
/// rule. A capture with the same logical mesh topology as `mesh` keeps its runtime sharding on the devices of `mesh`,
/// so that it adds no gather, and any other capture is placed as [`capture_sharding`] receives it (i.e., replicated
/// over `mesh`). Each placement is computed once for each captured array and destination, which every retention of the
/// array and every program that captures it share, and lives until the array and every retention of it are gone (refer
/// to [`RetainedArray::placed`]), so no execution, eager call, or other program that captures the array moves the
/// capture again. A placement that cannot communicate (refer to [`RetainedArray::placement_communicates`]) starts from
/// a copy on the same devices whose work has already completed when there is one (e.g., for meshes that differ only in
/// their axis names), so that such destinations share its buffers, but only from a copy with the memory and the
/// declared layout of the capture, so that the result is what a placement of the capture itself gives, whatever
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

    // A capture that the function cannot admit (refer to `validate_capture_reduction`) is left as it is, so that its
    // admission rejects it rather than a placement that completes its pending reduction.
    let pending_auto_reduction = constant
        .sharding()
        .unreduced_axes()
        .iter()
        .any(|axis| constant.sharding().mesh().axis_type(axis) == Some(MeshAxisType::Auto));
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
        let reusable =
            |copy: &RetainedArray| one_process || (copy.sharding().is_replicated() && sharding.is_replicated());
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

/// Returns the sharding with which the executable of a function compiled for `mesh` receives an array that the function
/// captures, an explicit capture or an array that its program imports (i.e., a session constant) alike, whose type is
/// `array_type` and whose runtime array is placed as `sharding`. A capture never decides where the function runs, and
/// the executable receives it on `mesh` as it receives a public input. A capture over a logical mesh of the topology
/// of `mesh` is received as it is placed, including over the auto mesh axes that its type does not record, so that an
/// execution only moves it onto the devices of `mesh` and never copies a capture that is already placed there. A
/// capture over a logical mesh of another topology is received replicated over `mesh` when its runtime array stores
/// what its type records as replicated, which includes a capture that is split along auto mesh axes only, which types
/// never record, and the dimensions that its type leaves unconstrained, which a runtime array stores replicated (refer
/// to [`Sharding::with_unconstrained_dimensions_replicated`]). This is how JAX runs a `jit` function on the devices of
/// its inputs whatever the devices of the arrays that it closes over. `description` names the capture in the error
/// (e.g., `"capture #0"`).
///
/// Only the captures that survive the pruning of the staged program are resolved, so that a capture that the
/// function does not use places nothing and fails nothing. A capture over a logical mesh of another topology that the
/// function receives replicated is traced with the type that
/// [`ArrayTypeExtension::captured_type`](crate::ArrayTypeExtension::captured_type) gives it. For a session constant,
/// lowering binds its hidden input to the placed array before resolving that input's sharding.
///
/// # Errors
///
/// Returns [`ProgramError::InvalidArgument`] for a capture over a logical mesh of another topology whose type records a
/// placement other than replication (i.e., a split, a pending reduction, or manual variation over that mesh), which
/// the function computes with and which no placement over `mesh` can keep.
pub(super) fn capture_sharding(
    description: &str,
    array_type: &ArrayType,
    sharding: &Sharding,
    mesh: &LogicalMesh,
) -> Result<Sharding, Error> {
    if sharding.mesh().has_same_topology(mesh) {
        return Ok(sharding.clone());
    }

    if !array_type
        .sharding()
        .is_none_or(|sharding| sharding.with_unconstrained_dimensions_replicated().is_replicated())
    {
        return Err(Error::from(ProgramError::InvalidArgument {
            message: format!(
                "{description} has the type `{array_type}` over a mesh of another topology than the mesh `{mesh}` that \
                 the function is compiled for, whose placement it cannot keep",
            ),
        }));
    }

    Ok(Sharding::replicated(mesh.clone(), array_type.rank()))
}

/// Returns whether every execution of a program on `mesh` commits its public outputs whatever the commitment of its
/// inputs, where `requests_placement` says whether the program requests a placement explicitly anywhere, including
/// one that only moves a value to another memory, and `function_mesh` says whether `mesh` is the mesh that the
/// function of the program was compiled for and runs on, rather than the devices of the inputs of an eager application
/// or of an eager operation. This is the case when the program requests a placement, as JAX commits every result of a
/// `jit` function with any explicit sharding, when it runs on more than one device, as JAX commits every result of a
/// computation on more than one device, and when it runs on the named mesh of its function (refer to
/// [`LogicalMesh::is_named`]), as JAX commits every result of a `jit` function under `set_mesh`, on one device too. An
/// output of a function on a named mesh of one device is therefore committed to that mesh, so combining it with a value
/// committed to other devices is an error, as under `set_mesh`. On an anonymous mesh, outputs are committed only by
/// the other rules or by a committed public input.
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

#[cfg(test)]
mod tests {
    use std::sync::{Arc, mpsc};
    use std::time::Duration;

    use pretty_assertions::assert_eq;
    use ryft_core::{
        CompilationDomain, Context, DataType, Device, DimensionBounds, DimensionType, Error as CoreError, FlatProgram,
        Layout, MeshAxis, Placeholder, Placement, ProgramBuilder, ReferenceType, ShardingDimension, StridedLayout,
    };
    use ryft_pjrt::{BufferSpecification, BufferType, Error as PjrtError, ExecutionFence};

    use crate::compilation::functions::{StatefulCompiledFunction, compile};
    use crate::compilation::options::CompilationOptions;
    use crate::sessions::tests::{domain_mesh, two_device_mesh};
    use crate::tests::{cpu_client, other_cpu_client, session_with_remote_devices, values_to_bytes};
    use crate::{
        Array, ArrayError, ArrayTypeExtension, Constant, ExecutionError, FromPjrt, Operation, PlacementOptions, Value,
    };

    use super::*;

    #[test]
    fn test_with_input_shardings() {
        let logical_mesh = LogicalMesh::new(vec![
            MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap(),
            MeshAxis::new("a", 2, MeshAxisType::Auto).unwrap(),
        ])
        .unwrap();
        let sharded = Sharding::new(logical_mesh.clone(), vec![ShardingDimension::sharded(["x", "a"])]).unwrap();
        let replicated = Sharding::replicated(logical_mesh, 1);
        let vector_type = ArrayType::new_static(DataType::F32, [4]);
        let pair = (Type::Array(vector_type.clone()), Type::Array(vector_type.clone()));

        // Passing `None` leaves the input structure untouched, including reference inputs.
        assert_eq!(with_input_shardings(pair.clone(), None), Ok(pair.clone()));
        let reference = Type::Reference(ReferenceType::new(vector_type.clone()));
        assert_eq!(with_input_shardings(reference.clone(), None), Ok(reference.clone()));

        // Applying overrides strips auto mesh axes from the declared types while preserving parameter structure.
        let shardings = [sharded.clone(), replicated.clone()];
        assert_eq!(
            with_input_shardings(pair.clone(), Some(&shardings)),
            Ok((
                Type::Array(vector_type.clone().with_sharding(sharded.without_auto_axes()).unwrap()),
                Type::Array(vector_type.clone().with_sharding(replicated.without_auto_axes()).unwrap()),
            )),
        );

        // Reference inputs are rejected before count mismatches are checked.
        assert_eq!(
            with_input_shardings(reference, Some(&[])),
            Err(Error::Compilation(CompilationError::UnsupportedReferenceAbi {
                reason: "external reference inputs do not support explicit input shardings".to_string(),
            })),
        );

        // Mismatched override counts and non-array leaves are rejected.
        assert_eq!(
            with_input_shardings(pair, Some(std::slice::from_ref(&replicated))),
            Err(Error::Compilation(CompilationError::ShardingCountMismatch {
                side: ProgramBoundarySide::Input,
                expected: 2,
                actual: 1,
            })),
        );
        let dimension = Type::Dimension(DimensionType::new("extent", DimensionBounds::new(1, Some(4)).unwrap()));
        assert_eq!(
            with_input_shardings(dimension.clone(), Some(std::slice::from_ref(&replicated))),
            Err(Error::from(ProgramError::from(TypeError::invalid(format!(
                "cannot apply an array sharding to type `{dimension}`",
            ))))),
        );
    }

    #[test]
    fn test_apply_signature_shardings() {
        let logical_mesh = LogicalMesh::new(vec![
            MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap(),
            MeshAxis::new("a", 2, MeshAxisType::Auto).unwrap(),
        ])
        .unwrap();
        let sharded = Sharding::new(logical_mesh, vec![ShardingDimension::sharded(["x", "a"])]).unwrap();
        let vector_type = ArrayType::new_static(DataType::F32, [4]);

        // Output overrides leave the signature untouched when `None` and strip auto axes when present.
        let mut types = vec![Type::Array(vector_type.clone())];
        assert_eq!(apply_signature_shardings(types.iter_mut(), None, ProgramBoundarySide::Output), Ok(()));
        assert_eq!(types, vec![Type::Array(vector_type.clone())]);

        assert_eq!(
            apply_signature_shardings(
                types.iter_mut(),
                Some(std::slice::from_ref(&sharded)),
                ProgramBoundarySide::Output,
            ),
            Ok(()),
        );
        assert_eq!(types, vec![Type::Array(vector_type.clone().with_sharding(sharded.without_auto_axes()).unwrap())]);

        // Output count mismatches report `ProgramBoundarySide::Output`, and non-array leaves fail with `TypeError`.
        assert_eq!(
            apply_signature_shardings(types.iter_mut(), Some(&[]), ProgramBoundarySide::Output),
            Err(Error::Compilation(CompilationError::ShardingCountMismatch {
                side: ProgramBoundarySide::Output,
                expected: 1,
                actual: 0,
            })),
        );
        for non_array in [
            Type::Dimension(DimensionType::new("extent", DimensionBounds::new(1, Some(4)).unwrap())),
            Type::Reference(ReferenceType::new(vector_type)),
        ] {
            let expected = Error::from(ProgramError::from(TypeError::invalid(format!(
                "cannot apply an array sharding to type `{non_array}`",
            ))));
            let mut leaves = [non_array];
            assert_eq!(
                apply_signature_shardings(
                    leaves.iter_mut(),
                    Some(std::slice::from_ref(&sharded)),
                    ProgramBoundarySide::Output,
                ),
                Err(expected),
            );
        }
    }

    #[test]
    fn test_placed_constant_places_captures_on_the_devices_that_the_function_names() {
        // An uncommitted capture that this process uploaded on its first device is placed on both devices of a
        // function compiled for them, and that placement, which the executable passes and exposes among its captures,
        // has the facts of an array that is placed on those devices directly. It is committed to them, so an
        // executable on one of them rejects it, and every process knows its devices, so a move to a device of another
        // process plans a transfer (which the CPU plugin cannot make) instead of returning no shards.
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
        let function = StatefulCompiledFunction::<Type, Type>::compile(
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
        let identity = compile::<_, ArrayType, ArrayType>(
            |input| input,
            r#type.clone(),
            &session,
            CompilationOptions::new(first.clone()),
        )
        .unwrap();
        let facts = |array: &Array| {
            let values = array.copy_to_host().unwrap().elements::<f32>().unwrap();
            let executed = identity.executable().execute(&session, array.clone()).map(|_| ());
            let moved =
                array.to_placement(&session, Device::new(99, 1)).map(|array| array.addressable_shards().count());
            assert!(matches!(
                moved,
                Err(Error::Pjrt(PjrtError::Unimplemented { message, .. }))
                    if message == "the cross-host transfers extension is not provided by the PJRT plugin",
            ));
            (array.mesh().devices().to_vec(), array.is_committed(), array.is_locally_assigned(), values, executed)
        };
        assert_eq!(facts(placed), facts(&direct));
        assert_eq!(
            facts(placed),
            (
                mesh.devices().to_vec(),
                true,
                false,
                vec![3.0],
                Err(Error::Execution(ExecutionError::CommittedInputDeviceMismatch {
                    index: 0,
                    actual: vec![0, 1],
                    expected: vec![0],
                })),
            ),
        );

        // A capture that already lives on the devices of the function is not copied, but it is handed out with the same
        // facts as a placement onto those devices, so that every process holds the same facts whether the capture
        // started on the devices of the function or elsewhere (e.g., the same capture without a target, on the first
        // device of the process that holds the function and on the device of another process).
        let capture = upload(None);
        let function = StatefulCompiledFunction::<Type, Type>::compile(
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
        assert_eq!(facts(found), facts(&upload(Some(first))));
        assert_eq!(facts(found), (vec![mesh.devices()[0]], true, false, vec![3.0], Ok(())));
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
        let expected = CoreError::Program(
            TypeError::invalid(format!(
                "session constant `{retained}` retains an array of a different PJRT client than the client of this \
                 session",
            ))
            .into(),
        );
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
            let expected = ArrayError::UnknownDevice { device_id: remote.id(), process_index: remote.process_index() };
            assert_eq!(placed_constant(&narrow, capture, &target), Err(Error::from(expected.clone())));
            let lift = narrow.with_device_mesh(target.clone()).lift(Constant::Session(capture.clone()));
            for error in [capture.to_array(&narrow).unwrap_err(), lift.unwrap_err()] {
                assert_eq!(error.downcast_custom::<ArrayError>(), Some(&expected));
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
            assert!(matches!(
                result,
                Err(Error::Pjrt(PjrtError::Aborted { message, .. })) if message == "capture producer failed",
            ));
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
            let (program, captures) = session.compile(&lowered).unwrap();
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
        let misattributed = mesh(Device::new(device_id, process_index + 1));
        let expected_mismatch = Error::from(ArrayError::DeviceProcessIndexMismatch {
            device_id,
            expected: process_index + 1,
            actual: process_index,
        });
        assert_eq!(
            [
                placed_constant(&session, &retained, &misattributed),
                placed_constant(&session, &retained, &misattributed),
            ],
            [Err(expected_mismatch.clone()), Err(expected_mismatch)],
        );
        let missing = mesh(Device::new(device_id + 999, process_index));
        assert_eq!(
            placed_constant(&session, &retained, &missing),
            Err(Error::from(ArrayError::NonAddressableDevice { device_id: device_id + 999, process_index })),
        );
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
    fn test_capture_sharding() {
        let two_device_auto = LogicalMesh::new(vec![MeshAxis::new("a", 2, MeshAxisType::Auto).unwrap()]).unwrap();
        let two_device_explicit =
            LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let four_device_explicit =
            LogicalMesh::new(vec![MeshAxis::new("y", 4, MeshAxisType::Explicit).unwrap()]).unwrap();
        let vector_type = ArrayType::new_static(DataType::F32, [4]);

        // A capture over the same topology keeps its runtime sharding, including splits along auto axes.
        let auto_split = Sharding::new(two_device_auto.clone(), vec![ShardingDimension::sharded(["a"])]).unwrap();
        assert_eq!(capture_sharding("capture #0", &vector_type, &auto_split, &two_device_auto), Ok(auto_split.clone()),);

        // A capture over another topology whose declared type records nothing beyond replication or unconstrained
        // dimensions is received replicated over the target mesh.
        let target_replicated = Sharding::replicated(four_device_explicit.clone(), 1);
        assert_eq!(
            capture_sharding("capture #0", &vector_type, &auto_split, &four_device_explicit),
            Ok(target_replicated.clone()),
        );
        let unconstrained =
            Sharding::new(two_device_explicit.clone(), vec![ShardingDimension::unconstrained()]).unwrap();
        let unconstrained_type = vector_type.clone().with_sharding(unconstrained.clone()).unwrap();
        assert_eq!(
            capture_sharding("capture #0", &unconstrained_type, &unconstrained, &four_device_explicit),
            Ok(target_replicated),
        );

        // A capture over another topology whose declared type splits an explicit axis is rejected.
        let explicit_split =
            Sharding::new(two_device_explicit.clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let split_type = vector_type.with_sharding(explicit_split.clone()).unwrap();
        assert_eq!(
            capture_sharding("capture #0", &split_type, &explicit_split, &four_device_explicit),
            Err(Error::from(ProgramError::InvalidArgument {
                message: format!(
                    "capture #0 has the type `{split_type}` over a mesh of another topology than the mesh \
                     `{four_device_explicit}` that the function is compiled for, whose placement it cannot keep",
                ),
            })),
        );
    }

    #[test]
    fn test_commits_public_outputs() {
        let anonymous_single = DeviceMesh::new(LogicalMesh::single_device(), vec![Device::new(0, 0)]).unwrap();
        let named_single = DeviceMesh::new(
            LogicalMesh::new(vec![MeshAxis::new("x", 1, MeshAxisType::Explicit).unwrap()]).unwrap(),
            vec![Device::new(0, 0)],
        )
        .unwrap();
        let multi_device = DeviceMesh::new(
            LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Auto).unwrap()]).unwrap(),
            vec![Device::new(0, 0), Device::new(1, 0)],
        )
        .unwrap();

        // An anonymous single-device mesh commits outputs only when the program requests a placement explicitly.
        assert!(!commits_public_outputs(&anonymous_single, false, false));
        assert!(!commits_public_outputs(&anonymous_single, true, false));
        assert!(commits_public_outputs(&anonymous_single, false, true));
        assert!(commits_public_outputs(&anonymous_single, true, true));

        // A named single-device mesh commits outputs when it is the function's mesh or when a placement is requested.
        assert!(!commits_public_outputs(&named_single, false, false));
        assert!(commits_public_outputs(&named_single, true, false));
        assert!(commits_public_outputs(&named_single, false, true));
        assert!(commits_public_outputs(&named_single, true, true));

        // A multi-device mesh always commits outputs.
        assert!(commits_public_outputs(&multi_device, false, false));
        assert!(commits_public_outputs(&multi_device, true, false));
        assert!(commits_public_outputs(&multi_device, false, true));
        assert!(commits_public_outputs(&multi_device, true, true));
    }
}
