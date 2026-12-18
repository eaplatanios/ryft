//! Shared checkpoint layout checks for model parameters.

use std::collections::HashSet;

use ryft_checkpoints::{ArrayCheckpoint, ArraySpecification, CheckpointError, import_arrays};
use ryft_core::{Array, DataType, Parameter, ParameterPath, Parameterized, ParameterizedFamily, Typed};

/// Checks the stored shape and element type before reading a parameter or placing it on a device.
pub(crate) fn validate_parameter(
    checkpoint: &dyn ArrayCheckpoint,
    name: &str,
    shape: &[usize],
    types: &[DataType],
) -> Result<(), CheckpointError> {
    let array = checkpoint.array(name).ok_or_else(|| CheckpointError::UnknownArray { name: name.to_string() })?;
    if array.shape() != shape || !types.contains(&array.data_type()) {
        let types = types.iter().map(|data_type| format!("`{data_type}`")).collect::<Vec<_>>().join(" or ");
        return Err(CheckpointError::InvalidArray {
            name: name.to_string(),
            message: format!(
                "expected {types} with shape `{shape:?}` but got `{}` with shape `{:?}`",
                array.data_type(),
                array.shape(),
            ),
        });
    }
    Ok(())
}

/// Checks a floating-point parameter group before placing its first array. The prefixes select the part of the
/// checkpoint owned by this group. A single empty prefix selects a standalone checkpoint.
pub(crate) fn import_parameters<P: Parameter, S: Parameterized<ArraySpecification>>(
    specifications: S,
    prefixes: &[&str],
    types: &[DataType],
    checkpoint: &dyn ArrayCheckpoint,
    place: impl FnMut(&ParameterPath, Array) -> Result<P, CheckpointError>,
) -> Result<S::To<P>, CheckpointError>
where
    S::Family: ParameterizedFamily<P>,
{
    let mut expected = HashSet::new();
    for parameter in specifications.parameters() {
        let name = parameter.name();
        validate_parameter(checkpoint, name, &parameter.r#type().static_dimensions().unwrap(), types)?;
        expected.insert(name);
    }

    for array in checkpoint.arrays() {
        let name = array.name();
        if prefixes.iter().any(|prefix| name.starts_with(prefix)) && !expected.contains(name) {
            return Err(CheckpointError::Import { message: format!("unexpected checkpoint array `{name}`") });
        }
    }

    import_arrays(
        specifications,
        |parameter| Ok(checkpoint.read(parameter.name())?.converted_to(DataType::F32)?),
        place,
    )
}

/// Pairs each master array with its release name after checking the structure, element types and shapes.
pub(crate) fn export_parameters(
    specification: &impl Parameterized<ArraySpecification>,
    decoder: &impl Parameterized<Array>,
) -> Result<Vec<(String, Array)>, CheckpointError> {
    decoder.validate_parameter_structure(&specification.parameter_paths().collect::<Vec<_>>())?;
    specification
        .parameters()
        .zip(decoder.parameters())
        .map(|(parameter, array)| {
            if array.r#type().as_ref() != parameter.r#type() {
                return Err(CheckpointError::InvalidArray {
                    name: parameter.name().to_string(),
                    message: format!("expected `{}` but got `{}`", parameter.r#type(), array.r#type()),
                });
            }

            Ok((parameter.name().to_string(), array.clone()))
        })
        .collect()
}
