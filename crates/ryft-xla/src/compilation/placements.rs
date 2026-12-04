use ryft_core::{
    ArrayType, DeviceMesh, LogicalMesh, Parameterized, ProgramError, Sharding, Type as CoreType, TypeError,
};

use crate::compilation::{CompilationError, ProgramBoundarySide};
use crate::{Error, Type};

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

    apply_shardings(input_types.iter_mut(), input_shardings, ProgramBoundarySide::Input)?;

    Ok(InputType::from_parameters(input_structure, input_types).map_err(ProgramError::from)?)
}

/// Applies optional per-leaf sharding overrides to a public array IR signature, giving each overridden type its
/// override without auto mesh axes, which types never record. The runtime placement that an override requests over auto
/// mesh axes is applied by lowering instead. Input overrides must be applied before tracing, because tracers carry
/// their input types and sharding-aware operations read them. Retained dispatch applies them through
/// [`CompilationDomain::dispatch_signature`](ryft_core::CompilationDomain::dispatch_signature), the staging entry
/// points of this crate apply them through [`with_input_shardings`], and lowering rejects staged functions whose input
/// types do not carry them. Without overrides, the signature passes through unchecked here, and non-array boundary
/// leaves are rejected by later array-only conversions on the compile path.
///
/// # Errors
///
/// Returns [`CompilationError::UnsupportedReferenceAbi`] when input overrides are provided for a signature containing
/// an external reference input, because holder state derives its effective sharding from the compiled reference ABI.
/// Returns [`CompilationError::ShardingCountMismatch`] if the override count differs from the number of leaves, and
/// a [`TypeError`] or [`ShardingError`](ryft_core::ShardingError) if an override cannot be applied to a leaf type.
pub(super) fn apply_shardings<'t, T: ExactSizeIterator<Item = &'t mut Type>>(
    types: T,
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

// TODO(eaplatanios): Review from here onwards.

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
    use pretty_assertions::assert_eq;

    use ryft_core::{
        DataType, Device, DimensionBounds, DimensionType, MeshAxis, MeshAxisType, ReferenceType, ShardingDimension,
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
    fn test_apply_shardings() {
        let logical_mesh = LogicalMesh::new(vec![
            MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap(),
            MeshAxis::new("a", 2, MeshAxisType::Auto).unwrap(),
        ])
        .unwrap();
        let sharded = Sharding::new(logical_mesh, vec![ShardingDimension::sharded(["x", "a"])]).unwrap();
        let vector_type = ArrayType::new_static(DataType::F32, [4]);

        // Output overrides leave the signature untouched when `None` and strip auto axes when present.
        let mut types = vec![Type::Array(vector_type.clone())];
        assert_eq!(apply_shardings(types.iter_mut(), None, ProgramBoundarySide::Output), Ok(()));
        assert_eq!(types, vec![Type::Array(vector_type.clone())]);

        assert_eq!(
            apply_shardings(types.iter_mut(), Some(std::slice::from_ref(&sharded)), ProgramBoundarySide::Output),
            Ok(()),
        );
        assert_eq!(types, vec![Type::Array(vector_type.clone().with_sharding(sharded.without_auto_axes()).unwrap())]);

        // Output count mismatches report `ProgramBoundarySide::Output`, and non-array leaves fail with `TypeError`.
        assert_eq!(
            apply_shardings(types.iter_mut(), Some(&[]), ProgramBoundarySide::Output),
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
                apply_shardings(leaves.iter_mut(), Some(std::slice::from_ref(&sharded)), ProgramBoundarySide::Output),
                Err(expected),
            );
        }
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
