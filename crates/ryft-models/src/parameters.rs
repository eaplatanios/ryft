//! Shared checkpoint layout checks and initialization for model parameters.

use std::collections::HashSet;

use ryft_checkpoints::{ArrayCheckpoint, ArrayDescriptor, ArraySpecification, CheckpointError, import_arrays};
use ryft_core::{
    Array, ArrayMemberType, ArrayOperations, ArrayType, DataType, Parameter, ParameterPath, Parameterized,
    ParameterizedFamily, ProgramError, Typed,
};

/// Floating-point encodings accepted for checkpoint parameters.
pub(crate) const FLOAT_TYPES: &[DataType] = &[DataType::F32, DataType::BF16, DataType::F16];

/// Checks the stored shape and element type before reading a parameter or placing it on a device, and returns the
/// descriptor of its array.
pub(crate) fn validate_parameter<'c>(
    checkpoint: &'c dyn ArrayCheckpoint,
    name: &str,
    shape: &[usize],
    types: &[DataType],
) -> Result<&'c ArrayDescriptor, CheckpointError> {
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
    Ok(array)
}

/// Checks every parameter of `specification` with [`validate_parameter`] and returns the names of their arrays.
pub(crate) fn validate_parameters<'c>(
    checkpoint: &'c dyn ArrayCheckpoint,
    specification: &impl Parameterized<ArraySpecification>,
    types: &[DataType],
) -> Result<HashSet<&'c str>, CheckpointError> {
    specification
        .parameters()
        .map(|parameter| {
            let shape = parameter.r#type().static_dimensions().unwrap();
            Ok(validate_parameter(checkpoint, parameter.name(), &shape, types)?.name())
        })
        .collect()
}

/// Rejects the first checkpoint array that is neither `expected` nor `ignored` before any parameter is read.
pub(crate) fn validate_known_arrays(
    checkpoint: &dyn ArrayCheckpoint,
    expected: &HashSet<&str>,
    ignored: impl Fn(&str) -> bool,
) -> Result<(), CheckpointError> {
    for array in checkpoint.arrays() {
        let name = array.name();
        if !ignored(name) && !expected.contains(name) {
            return Err(CheckpointError::Import { message: format!("unexpected checkpoint array `{name}`") });
        }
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
    let expected = validate_parameters(checkpoint, &specifications, types)?;
    validate_known_arrays(checkpoint, &expected, |name| !prefixes.iter().any(|prefix| name.starts_with(prefix)))?;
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

/// Checks that the parameters bound to a `model` have the structure and shapes of `expected` and hold `F32` or `BF16`
/// values. Sharding remains a property of the supplied arrays.
pub(crate) fn validate_bound_parameters<V: ArrayOperations>(
    model: &str,
    expected: &impl Parameterized<ArraySpecification>,
    parameters: &impl Parameterized<V>,
) -> Result<(), ProgramError>
where
    V::Type: ArrayMemberType,
{
    if expected.parameter_paths().ne(parameters.parameter_paths()) {
        return Err(ProgramError::InvalidArgument {
            message: format!("{model} weights do not match the configured structure"),
        });
    }

    for (parameter, specification) in parameters.parameters().zip(expected.parameters()) {
        let actual = parameter.r#type();
        let actual = actual.as_array_type()?;
        let shape = specification.r#type().shape();
        if !matches!(actual.data_type(), DataType::F32 | DataType::BF16) || actual.shape() != shape {
            return Err(ProgramError::InvalidArgument {
                message: format!(
                    "expected {model} parameter `{}` of shape `{shape}` in `f32` or `bf16` but got `{actual}`",
                    specification.name(),
                ),
            });
        }
    }
    Ok(())
}

/// Returns the specification of an `f32` parameter named `name` within the checkpoint component `prefix`.
pub(crate) fn specification(prefix: &str, name: &str, shape: &[usize]) -> ArraySpecification {
    ArraySpecification::new(format!("{prefix}.{name}"), ArrayType::new_static(DataType::F32, shape.to_vec()))
}

/// Initializes an `f32` array uniformly around `center`. The name determines its stream independently of tree order.
pub(crate) fn random_array(
    specification: &ArraySpecification,
    center: f32,
    radius: f32,
    seed: u64,
) -> Result<Array, ProgramError> {
    let name = specification.name();
    let count = specification
        .r#type()
        .static_dimensions()
        .and_then(|shape| shape.into_iter().try_fold(1usize, usize::checked_mul))
        .ok_or_else(|| ProgramError::InvalidArgument {
            message: format!("expected a representable static size for parameter `{name}`"),
        })?;

    // The stream of a parameter is a SplitMix64 generator whose state starts at the seed combined with the FNV-1a hash
    // of the array name, and every value uses the upper 24 bits of one output.
    let mut state = name
        .bytes()
        .fold(0xcbf2_9ce4_8422_2325u64, |hash, byte| (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3))
        ^ seed;
    let values = (0..count)
        .map(|_| {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut output = state;
            output = (output ^ (output >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            output = (output ^ (output >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            output ^= output >> 31;
            let uniform = (output >> 40) as f32 / (1u32 << 24) as f32;
            center + radius * (2.0 * uniform - 1.0)
        })
        .collect::<Vec<_>>();
    Array::from_elements(specification.r#type().clone(), &values)
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use crate::tests::test_checkpoint;

    use super::*;

    /// Returns the specifications of a weight of shape `[2, 3]` and a bias of shape `[2]` in a `model.` group.
    fn specifications() -> (ArraySpecification, ArraySpecification) {
        (specification("model", "weight", &[2, 3]), specification("model", "bias", &[2]))
    }

    #[test]
    fn test_validate_parameter() {
        let checkpoint = test_checkpoint(&[("weight".to_string(), Array::matrix(2, 3, vec![0f32; 6]).unwrap())]);
        let descriptor = validate_parameter(&checkpoint, "weight", &[2, 3], FLOAT_TYPES).unwrap();
        assert_eq!(descriptor.name(), "weight");

        // A missing array, a different shape and a different element type are rejected.
        assert_eq!(
            validate_parameter(&checkpoint, "bias", &[2], FLOAT_TYPES),
            Err(CheckpointError::UnknownArray { name: "bias".to_string() }),
        );
        assert_eq!(
            validate_parameter(&checkpoint, "weight", &[3, 2], FLOAT_TYPES),
            Err(CheckpointError::InvalidArray {
                name: "weight".to_string(),
                message: "expected `f32` or `bf16` or `f16` with shape `[3, 2]` but got `f32` with shape `[2, 3]`"
                    .to_string(),
            }),
        );
        assert_eq!(
            validate_parameter(&checkpoint, "weight", &[2, 3], &[DataType::BF16]),
            Err(CheckpointError::InvalidArray {
                name: "weight".to_string(),
                message: "expected `bf16` with shape `[2, 3]` but got `f32` with shape `[2, 3]`".to_string(),
            }),
        );
    }

    #[test]
    fn test_validate_parameters() {
        let (weight, bias) = specifications();
        let arrays = [
            ("model.weight".to_string(), Array::matrix(2, 3, vec![0f32; 6]).unwrap()),
            ("model.bias".to_string(), Array::vector(vec![0f32; 2]).unwrap()),
        ];
        let checkpoint = test_checkpoint(&arrays);
        assert_eq!(
            validate_parameters(&checkpoint, &(weight.clone(), bias.clone()), FLOAT_TYPES),
            Ok(HashSet::from(["model.weight", "model.bias"])),
        );
        assert_eq!(
            validate_parameters(&test_checkpoint(&arrays[..1]), &(weight, bias), FLOAT_TYPES),
            Err(CheckpointError::UnknownArray { name: "model.bias".to_string() }),
        );
    }

    #[test]
    fn test_validate_known_arrays() {
        let arrays = [
            ("model.weight".to_string(), Array::scalar(0f32).unwrap()),
            ("vision.weight".to_string(), Array::scalar(0f32).unwrap()),
            ("model.extra".to_string(), Array::scalar(0f32).unwrap()),
            ("model.other".to_string(), Array::scalar(0f32).unwrap()),
        ];
        let checkpoint = test_checkpoint(&arrays[..2]);
        let expected = HashSet::from(["model.weight"]);
        let ignored = |name: &str| name.starts_with("vision.");
        assert_eq!(validate_known_arrays(&checkpoint, &expected, ignored), Ok(()));

        // The ignored predicate admits arrays that are not expected, and the first other array is rejected.
        assert_eq!(
            validate_known_arrays(&checkpoint, &expected, |_| false),
            Err(CheckpointError::Import { message: "unexpected checkpoint array `vision.weight`".to_string() }),
        );
        assert_eq!(
            validate_known_arrays(&test_checkpoint(&arrays), &expected, ignored),
            Err(CheckpointError::Import { message: "unexpected checkpoint array `model.extra`".to_string() }),
        );
    }

    #[test]
    fn test_import_parameters() {
        // Stored arrays are converted to `F32`, and arrays outside the prefixes are left unread.
        let weight = Array::matrix(2, 3, vec![1f32, 2., 3., 4., 5., 6.]).unwrap();
        let bias = Array::vector(vec![-1f32, 1.]).unwrap();
        let mut arrays = vec![
            ("model.weight".to_string(), weight.converted_to(DataType::BF16).unwrap()),
            ("model.bias".to_string(), bias.clone()),
            ("other.weight".to_string(), Array::scalar(0f32).unwrap()),
        ];
        let checkpoint = test_checkpoint(&arrays);
        let imported = import_parameters(specifications(), &["model."], FLOAT_TYPES, &checkpoint, |_, array| Ok(array));
        assert_eq!(imported, Ok((weight, bias)));

        // An unexpected array within the prefixes is rejected before any parameter is placed.
        arrays.push(("model.extra".to_string(), Array::scalar(0f32).unwrap()));
        let checkpoint = test_checkpoint(&arrays);
        assert_eq!(
            import_parameters::<Array, _>(specifications(), &["model."], FLOAT_TYPES, &checkpoint, |_, _| panic!()),
            Err(CheckpointError::Import { message: "unexpected checkpoint array `model.extra`".to_string() }),
        );
    }

    #[test]
    fn test_export_parameters() {
        let weight = Array::matrix(2, 3, vec![0f32; 6]).unwrap();
        let bias = Array::vector(vec![0f32; 2]).unwrap();
        assert_eq!(
            export_parameters(&specifications(), &(weight.clone(), bias.clone())),
            Ok(vec![("model.weight".to_string(), weight.clone()), ("model.bias".to_string(), bias)]),
        );

        // Each array must have the type of its specification.
        let longer = Array::vector(vec![0f32; 3]).unwrap();
        assert_eq!(
            export_parameters(&specifications(), &(weight, longer)),
            Err(CheckpointError::InvalidArray {
                name: "model.bias".to_string(),
                message: "expected `f32[2]` but got `f32[3]`".to_string(),
            }),
        );
    }

    #[test]
    fn test_validate_bound_parameters() {
        let weight = Array::matrix(2, 3, vec![0f32; 6]).unwrap();
        let bias = Array::vector(vec![0f32; 2]).unwrap();
        assert_eq!(validate_bound_parameters("Test", &specifications(), &(weight.clone(), bias.clone())), Ok(()));
        let rounded = bias.converted_to(DataType::BF16).unwrap();
        assert_eq!(validate_bound_parameters("Test", &specifications(), &(weight.clone(), rounded)), Ok(()));

        // The structure is checked before any shape or element type.
        assert!(matches!(
            validate_bound_parameters("Test", &specifications(), &(weight.clone(), bias.clone(), bias)),
            Err(ProgramError::InvalidArgument { message })
                if message == "Test weights do not match the configured structure",
        ));
        let longer = Array::vector(vec![0f32; 3]).unwrap();
        assert!(matches!(
            validate_bound_parameters("Test", &specifications(), &(weight.clone(), longer)),
            Err(ProgramError::InvalidArgument { message })
                if message == "expected Test parameter `model.bias` of shape `[2]` in `f32` or `bf16` but got `f32[3]`",
        ));
        let integers = Array::vector(vec![0i32; 2]).unwrap();
        assert!(matches!(
            validate_bound_parameters("Test", &specifications(), &(weight, integers)),
            Err(ProgramError::InvalidArgument { message })
                if message == "expected Test parameter `model.bias` of shape `[2]` in `f32` or `bf16` but got `i32[2]`",
        ));
    }

    #[test]
    fn test_specification() {
        assert_eq!(
            specification("model.layers.0", "mlp.weight", &[2, 3]),
            ArraySpecification::new("model.layers.0.mlp.weight", ArrayType::new_static(DataType::F32, vec![2, 3])),
        );
    }

    #[test]
    fn test_random_array() {
        // The name and the seed select the stream, independently of the order in which parameters are initialized.
        let specification = ArraySpecification::new("weight", ArrayType::new_static(DataType::F32, vec![2, 3]));
        let weight = random_array(&specification, 1.0, 0.5, 7).unwrap();
        assert_eq!(random_array(&specification, 1.0, 0.5, 7), Ok(weight.clone()));
        assert_ne!(random_array(&specification, 1.0, 0.5, 8), Ok(weight.clone()));
        let bias = ArraySpecification::new("bias", ArrayType::new_static(DataType::F32, vec![2, 3]));
        assert_ne!(random_array(&bias, 1.0, 0.5, 7), Ok(weight.clone()));

        // Every value lies within `radius` of `center`.
        assert_eq!(weight.r#type().as_ref(), specification.r#type());
        assert!(weight.elements::<f32>().unwrap().iter().all(|value| (0.5..1.5).contains(value)));
    }
}
