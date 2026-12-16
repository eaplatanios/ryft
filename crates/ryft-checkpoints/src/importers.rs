//! Importing model parameters from checkpoints written by other systems.
//!
//! An [`Importer`] knows the array names, storage formats, and layouts of a released [`Checkpoint`]. It passes each
//! host [`Array`] and its [`ParameterPath`] to a function that decides where to place the parameter. For example, the
//! function can upload the array to an accelerator and drop the host copy before the importer reads the next array.
//! Importers usually describe a model as a structure of [`ArraySpecification`]s and stream it with [`import_arrays`].

use ryft_core::{Array, Parameter, ParameterPath, Parameterized, ParameterizedFamily, Typed};

use crate::{ArraySpecification, Checkpoint, CheckpointError};

// TODO(eaplatanios): Review this module.

/// Mapping from the arrays of a [`Checkpoint`] to model parameters. The importer handles the storage format and the
/// caller chooses where to place the parameters.
pub trait Importer {
    /// Structure of the imported model with the [`Parameter`] type chosen by the caller.
    type Parameters<P: Parameter>: Parameterized<P>;

    /// Imports the parameters of a model from `checkpoint` in the order of [`Parameterized::parameters`]. For each
    /// parameter, the importer reads a host [`Array`], decoding packed data as needed, and passes it to `place` with
    /// its [`ParameterPath`]. The importer holds at most one imported array in host memory at a time. The caller can
    /// retain the array in `place`.
    ///
    /// # Parameters
    ///
    ///   - `checkpoint`: Checkpoint to import from.
    ///   - `place`: Function that turns a host [`Array`] into a parameter of type `P`.
    ///
    /// # Errors
    ///
    /// Returns a [`CheckpointError`] if the checkpoint does not contain exactly the arrays that this importer expects
    /// with the expected data types and shapes, if an array cannot be read or decoded, or if `place` fails.
    fn import<P: Parameter, F: FnMut(&ParameterPath, Array) -> Result<P, CheckpointError>>(
        &self,
        checkpoint: &dyn Checkpoint,
        place: F,
    ) -> Result<Self::Parameters<P>, CheckpointError>;
}

/// Imports the parameters described by `specifications` in the order of [`Parameterized::parameters`]. For each
/// parameter, this function checks the type of the array returned by `read` against its [`ArraySpecification`] before
/// passing the array and its [`ParameterPath`] to `place`. This lets [`Importer`] implementations share the same
/// streaming loop while providing their own decoding and leaving placement to the caller.
///
/// # Parameters
///
///   - `specifications`: Structure of the parameters to import, with a specification for each array.
///   - `read`: Function that reads a host [`Array`], decoding or converting it as needed.
///   - `place`: Function that turns a host [`Array`] into a parameter of type `P`.
///
/// # Errors
///
/// Returns the first error of `read` or `place`, [`CheckpointError::InvalidArray`] for an array of the wrong type, or
/// [`CheckpointError::Parameter`] if the result cannot be assembled.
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
                    "parameter `{path}` must have type `{}` but the imported array has type `{}`",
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
        assert_eq!(placed, vec!["$.0".to_string(), "$.1[0]".to_string()]);
    }

    #[test]
    fn test_import_arrays_errors() {
        let specification = ArraySpecification::new("scalar", ArrayType::scalar(DataType::F32));

        assert_eq!(
            import_arrays(
                specification.clone(),
                |_| Err(CheckpointError::UnknownArray { name: "scalar".to_string() }),
                |_, _| -> Result<Array, _> { panic!("a missing array cannot be placed") },
            ),
            Err(CheckpointError::UnknownArray { name: "scalar".to_string() }),
        );

        assert_eq!(
            import_arrays(
                specification.clone(),
                |_| Ok(Array::scalar(3u8)?),
                |_, _| -> Result<Array, _> { panic!("a mistyped array cannot be placed") },
            ),
            Err(CheckpointError::InvalidArray {
                name: "scalar".to_string(),
                message: "parameter `$` must have type `f32[]` but the imported array has type `u8[]`".to_string(),
            }),
        );

        assert_eq!(
            import_arrays(
                specification,
                |_| Ok(Array::scalar(3f32)?),
                |_, _| Err::<Array, _>(CheckpointError::Import { message: "no room".to_string() }),
            ),
            Err(CheckpointError::Import { message: "no room".to_string() }),
        );
    }
}
