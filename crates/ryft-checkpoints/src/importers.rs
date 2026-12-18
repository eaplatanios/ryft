//! Import a parameterized structure from a checkpoint written by another system.
//!
//! An [`Importer`] finds and decodes the value for each parameter. You decide how to store it. For example, you can
//! keep a decoded [`Array`] on the host or upload it to an accelerator and release the host copy before the importer
//! reads the next array.
//!
//! For an [`ArrayCheckpoint`](crate::ArrayCheckpoint), describe the result with one [`ArraySpecification`] per
//! parameter and pass that structure to [`import_arrays`]. Your decoder looks up each array by its checkpoint name.
//! The caller's placement function receives the [`ParameterPath`] in the result, which can differ from that name.
//!
//! # Combining Checkpoints
//!
//! Suppose one file stores the query and key biases together and another supplies the output bias. The new model also
//! needs a gate bias. Give each result its own specification. The decoder below splits the combined vector, reads the
//! output bias from the second file and initializes the gate bias to zero. [`import_arrays`] checks the type and shape
//! of each result before handing it to the placement function.
//!
//! ```rust
//! # use ryft_checkpoints::{ArrayCheckpoint, ArraySpecification, CheckpointError, Context, SaveOptions, import_arrays};
//! # use ryft_core::{Array, ArrayType, DataType};
//! # #[cfg(feature = "safetensors")]
//! # fn main() -> Result<(), CheckpointError> {
//! # let root = tempfile::tempdir().unwrap();
//! # let context = Context::default();
//! # let first = root.path().join("first");
//! # let second = root.path().join("second");
//! # context.save(&first, &Array::vector(vec![1f32, 2., 3., 4.])?, &SaveOptions::new())?;
//! # context.save(&second, &Array::vector(vec![5f32, 6.])?, &SaveOptions::new())?;
//! # let combined = context.handler().format().open(&first.join("state").into())?;
//! # let output = context.handler().format().open(&second.join("state").into())?;
//! // Both files store a single vector at the root path `$`.
//! let biases = ["query", "key", "output", "gate"]
//!     .map(|name| ArraySpecification::new(name, ArrayType::new_static(DataType::F32, [2])));
//! let [query, key, output, gate] = import_arrays(
//!     biases,
//!     |bias| match bias.name() {
//!         "query" => combined.read_leading("$", 0..2),
//!         "key" => combined.read_leading("$", 2..4),
//!         "output" => output.read("$"),
//!         "gate" => Ok(Array::vector(vec![0f32, 0.])?),
//!         name => Err(CheckpointError::UnknownArray { name: name.to_string() }),
//!     },
//!     |_, array| Ok(array),
//! )?;
//! # assert_eq!(query, Array::vector(vec![1f32, 2.])?);
//! assert_eq!(key, Array::vector(vec![3f32, 4.])?);
//! # assert_eq!(output, Array::vector(vec![5f32, 6.])?);
//! assert_eq!(gate, Array::vector(vec![0f32, 0.])?);
//! # Ok(())
//! # }
//! # #[cfg(not(feature = "safetensors"))]
//! # fn main() {}
//! ```

use ryft_core::{Array, Parameter, ParameterPath, Parameterized, ParameterizedFamily, Typed};

use crate::{ArraySpecification, CheckpointError};

/// Builds a [`Parameterized`] structure from a checkpoint of type `Source`.
///
/// `Source` is a type parameter so one importer can support several source types. Each implementation fixes the decoded
/// [`Self::Value`], while the caller chooses the final parameter type through `place`. For example, an `Importer<str>`
/// could read one label per line and let the caller map each `String` to a numeric identifier.
///
/// To read from any [`ArrayCheckpoint`](crate::ArrayCheckpoint), including one that borrows its data, implement
/// `Importer<dyn ArrayCheckpoint + '_>` with `type Value = Array`. An associated type declared as
/// `type Source = dyn ArrayCheckpoint` would implicitly require the checkpoint to be `'static`.
pub trait Importer<Source: ?Sized> {
    /// Decoded value passed to the caller. Only the result of `place` needs to implement [`Parameter`].
    type Value;

    /// Result of the import with each parameter represented by the caller's [`Parameter`] type.
    type Parameters<P: Parameter>: Parameterized<P>;

    /// Imports one parameter at a time in the order of [`Parameterized::parameters`].
    ///
    /// For each parameter, the importer reads a [`Self::Value`] from `checkpoint` and passes its destination
    /// [`ParameterPath`] and the owned value to `place`. The returned parameter goes at that path in the result.
    /// The importer waits for `place` to return before decoding the next value.
    ///
    /// # Errors
    ///
    /// Returns a [`CheckpointError`] if the checkpoint has an unexpected layout or a value cannot be read, decoded or
    /// placed. Import stops at the first error without undoing the side effects of earlier calls to `place`.
    fn import<P: Parameter, F: FnMut(&ParameterPath, Self::Value) -> Result<P, CheckpointError>>(
        &self,
        checkpoint: &Source,
        place: F,
    ) -> Result<Self::Parameters<P>, CheckpointError>;
}

/// Replaces each [`ArraySpecification`] with a parameter of type `P`, preserving the surrounding structure.
///
/// For each entry in [`Parameterized::parameters`] order, `read` produces a host [`Array`]. If its data type and shape
/// match the specification, `place` receives the array and its [`ParameterPath`]. For example, in a tuple whose second
/// field is a vector, the first entry in that vector has path `$.1[0]` regardless of its checkpoint name.
///
/// An [`Importer`] can supply its own decoder and use this function for traversal and type checks. The importer still
/// needs to check for unexpected arrays in the checkpoint.
///
/// # Parameters
///
///   - `specifications`: Parameterized structure with a specification for each array to import.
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
    fn test_importer_import() {
        struct LineImporter;

        impl Importer<str> for LineImporter {
            type Value = String;
            type Parameters<P: Parameter> = Vec<P>;

            fn import<P: Parameter, F: FnMut(&ParameterPath, String) -> Result<P, CheckpointError>>(
                &self,
                checkpoint: &str,
                mut place: F,
            ) -> Result<Vec<P>, CheckpointError> {
                checkpoint
                    .lines()
                    .enumerate()
                    .map(|(index, line)| place(&ParameterPath::root().index(index), line.to_owned()))
                    .collect()
            }
        }

        // A string literal could hide an accidental `'static` bound on the borrowed source.
        let source = String::from("red\nblue");
        let mut placed = Vec::new();
        let imported = LineImporter.import(source.as_str(), |path, line| {
            let length = line.len();
            placed.push((path.to_string(), line));
            Ok(length)
        });

        assert_eq!(imported, Ok(vec![3, 4]));
        assert_eq!(placed, [("$[0]".to_string(), "red".to_string()), ("$[1]".to_string(), "blue".to_string())]);
    }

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
