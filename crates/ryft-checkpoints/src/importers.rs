//! Import a model from a checkpoint written by another system.
//!
//! An [`Importer`] translates the array names, storage formats and layouts of a released [`ArrayCheckpoint`] into
//! the parameters your model expects. You decide where to put each parameter. For example, you can upload each host
//! [`Array`] to an accelerator and release the host copy before the importer reads the next array.
//!
//! To implement an importer, describe the model with one [`ArraySpecification`] per parameter. Pass that structure,
//! your decoder and the caller's placement function to [`import_arrays`]. The decoder looks up the checkpoint name.
//! The placement function receives the [`ParameterPath`] in the model, which can differ from that name.

use ryft_core::{Array, Parameter, ParameterPath, Parameterized, ParameterizedFamily, Typed};

use crate::{ArrayCheckpoint, ArraySpecification, CheckpointError};

// TODO(eaplatanios): Can we generalize `Importer` so that it's not specific to arrays?
// TODO(eaplatanios): All the docstrings of this module mention "model" a lot but there is nothing specific to models
//  here, right?

/// Maps the arrays in an [`ArrayCheckpoint`] to model parameters. The importer handles decoding and the caller controls
/// placement.
pub trait Importer {
    /// Model structure with each parameter represented by the caller's [`Parameter`] type.
    type Parameters<P: Parameter>: Parameterized<P>;

    /// Builds the model one parameter at a time in the order of [`Parameterized::parameters`].
    ///
    /// The importer reads a host [`Array`], decodes packed data as needed and passes ownership to `place` along with
    /// the parameter's [`ParameterPath`]. The importer holds at most one such array at a time. Returning the array
    /// itself from `place` keeps it in the resulting model.
    ///
    /// # Parameters
    ///
    ///   - `checkpoint`: Source of the model's arrays.
    ///   - `place`: Converts each host array into a parameter of type `P` at the given path.
    ///
    /// # Errors
    ///
    /// Returns a [`CheckpointError`] for missing or unexpected arrays, mismatched data types or shapes, failures to
    /// read or decode an array, or an error from `place`.
    fn import<P: Parameter, F: FnMut(&ParameterPath, Array) -> Result<P, CheckpointError>>(
        &self,
        checkpoint: &dyn ArrayCheckpoint,
        place: F,
    ) -> Result<Self::Parameters<P>, CheckpointError>;
}

/// Replaces each [`ArraySpecification`] with a parameter of type `P`, preserving the model structure.
///
/// For each entry in [`Parameterized::parameters`] order, `read` produces a host [`Array`]. Only after its type matches
/// the specification does `place` receive the array and its [`ParameterPath`]. For example, if the second field of a
/// tuple holds a vector of specifications, the first entry in that vector has path `$.1[0]` regardless of its
/// checkpoint name.
///
/// An [`Importer`] can use this function to share the traversal and type checks while supplying its own decoder.
/// The importer still needs to check for unexpected arrays in the checkpoint.
///
/// # Parameters
///
///   - `specifications`: Model structure with a specification for each parameter.
///   - `read`: Reads a host array for the given specification, decoding or converting it as needed.
///   - `place`: Takes ownership of the decoded array and returns the parameter for its path.
///
/// # Errors
///
/// Propagates the first error from `read` or `place`. Returns [`CheckpointError::InvalidArray`] if a decoded array has
/// the wrong type or [`CheckpointError::Parameter`] if the result cannot be assembled. An error does not undo side
/// effects of earlier calls to `place`.
pub fn import_arrays<S, P, R, F>(specifications: S, mut read: R, mut place: F) -> Result<S::To<P>, CheckpointError>
where
    S: Parameterized<ArraySpecification>,
    S::Family: ParameterizedFamily<P>,
    P: Parameter,
    R: FnMut(&ArraySpecification) -> Result<Array, CheckpointError>,
    F: FnMut(&ParameterPath, Array) -> Result<P, CheckpointError>,
{
    specifications.try_map_named_parameters(|path, specification| {
        let array = read(&specification)?;
        if array.r#type().as_ref() != specification.r#type() {
            return Err(CheckpointError::InvalidArray {
                name: specification.name().to_string(),
                message: format!(
                    "parameter `{}` must have type `{}` but the imported array has type `{}`",
                    path,
                    specification.r#type(),
                    array.r#type(),
                ),
            });
        }

        place(path, array)
    })
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use ryft_core::{ArrayType, DataType};

    use super::*;

    #[test]
    fn test_import_arrays() {
        let specifications = (
            ArraySpecification::new("scalar", ArrayType::scalar(DataType::U8)),
            vec![ArraySpecification::new("vector", ArrayType::new_static(DataType::F32, [2]))],
        );
        let mut placed = Vec::new();

        let imported = import_arrays(
            specifications,
            |specification| match specification.name() {
                "scalar" => Ok(Array::scalar(3u8)?),
                "vector" => Ok(Array::vector(vec![1f32, 2.0])?),
                name => panic!("unexpected array `{name}`"),
            },
            |path, array| {
                placed.push(path.to_string());
                Ok(array)
            },
        );

        assert_eq!(imported, Ok((Array::scalar(3u8).unwrap(), vec![Array::vector(vec![1f32, 2.0]).unwrap()])));
        assert_eq!(placed, ["$.0", "$.1[0]"]);
    }

    #[test]
    fn test_import_arrays_read_error() {
        let specification = ArraySpecification::new("scalar", ArrayType::scalar(DataType::F32));
        assert_eq!(
            import_arrays(
                specification,
                |_| Err(CheckpointError::UnknownArray { name: "scalar".to_string() }),
                |_, _| -> Result<Array, _> { panic!("a missing array cannot be placed") },
            ),
            Err(CheckpointError::UnknownArray { name: "scalar".to_string() }),
        );
    }

    #[test]
    fn test_import_arrays_type_mismatch() {
        assert_eq!(
            import_arrays(
                vec![ArraySpecification::new("scalar", ArrayType::scalar(DataType::F32))],
                |_| Ok(Array::scalar(3u8)?),
                |_, _| -> Result<Array, _> { panic!("a mistyped array cannot be placed") },
            ),
            Err(CheckpointError::InvalidArray {
                name: "scalar".to_string(),
                message: "parameter `$[0]` must have type `f32[]` but the imported array has type `u8[]`".to_string(),
            }),
        );
    }

    #[test]
    fn test_import_arrays_placement_error() {
        let specifications =
            ["first", "second", "third"].map(|name| ArraySpecification::new(name, ArrayType::scalar(DataType::U8)));
        let mut reads = Vec::new();
        let mut placed = Vec::new();
        let imported = import_arrays(
            specifications,
            |specification| {
                reads.push(specification.name().to_string());
                Ok(Array::scalar(3u8)?)
            },
            |path, array| {
                if path == &ParameterPath::root().index(1) {
                    return Err(CheckpointError::Import { message: "no room".to_string() });
                }
                placed.push(path.to_string());
                Ok(array)
            },
        );

        assert_eq!(imported, Err(CheckpointError::Import { message: "no room".to_string() }));
        assert_eq!(reads, ["first", "second"]);
        assert_eq!(placed, ["$[0]"]);
    }
}
