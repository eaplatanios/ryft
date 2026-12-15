//! Storage formats for the named arrays of a checkpointable.
//!
//! An [`ArrayFormat`] writes host [`Array`]s into a directory and opens it as a [`Checkpoint`] that reads the arrays on
//! demand. The [`ParameterizedHandler`](crate::ParameterizedHandler) converts leaves to host arrays independently of
//! the format and borrows the format that [`Context::array_format`](crate::Context::array_format) selects at runtime.
//!
//! The writer receives all names and types first so it can write a header. It then requests one array at a time,
//! allowing the handler to release each converted leaf before producing the next. The default `safetensors` feature
//! provides `SafetensorsFormat`, which writes a single file. The `zarr` feature provides `ZarrFormat`, which writes one
//! Zarr version 3 group with an array per leaf.

use std::borrow::Cow;

use ryft_core::Array;

use crate::{ArraySpecification, Checkpoint, CheckpointError, CheckpointPath};

// TODO(eaplatanios): Review this module.

/// Storage format of the arrays of one checkpointable. Refer to the [module documentation](self) for how formats are
/// used. Formats are [`Send`] and [`Sync`], so a [`Context`](crate::Context) that holds one can save on a background
/// thread.
pub trait ArrayFormat: Send + Sync {
    /// Returns the format name recorded in the [`ParameterizedMetadata`](crate::ParameterizedMetadata) of a saved
    /// parameter structure.
    fn name(&self) -> &'static str;

    /// Writes the arrays that `specifications` describe into `directory`, in order. Implementations may use the names
    /// and types of all arrays before they produce any of them, and then call `produce` with the index of every entry
    /// of `specifications` exactly once and in order, dropping each produced array before producing the next.
    ///
    /// # Parameters
    ///
    ///   - `directory`: Destination of the checkpointable. On file systems with real directories it already exists.
    ///   - `specifications`: Name and type of every array, in order.
    ///   - `produce`: Function that returns the array of the entry of `specifications` with the provided index.
    ///
    /// # Errors
    ///
    /// Returns the first error of `produce`, [`CheckpointError::InvalidArray`] if a specification cannot be stored in
    /// this format or a produced array does not have its specified type, [`CheckpointError::Program`] for invalid
    /// element encodings, and [`CheckpointError::Io`] if writing fails.
    fn write<'o>(
        &self,
        directory: &CheckpointPath,
        specifications: &[ArraySpecification],
        produce: &mut dyn FnMut(usize) -> Result<Cow<'o, Array>, CheckpointError>,
    ) -> Result<(), CheckpointError>;

    /// Opens the arrays that [`Self::write`] wrote into `directory`.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::Io`] if the stored arrays cannot be read, and the validation errors of the format if
    /// they are not stored in it.
    fn open(&self, directory: &CheckpointPath) -> Result<Box<dyn Checkpoint>, CheckpointError>;
}

#[cfg(test)]
pub(crate) mod tests {
    use std::ops::Range;

    use ryft_core::Typed;
    use serde::{Deserialize, Serialize};

    use crate::ArrayDescriptor;
    use crate::arrays::{data_type_from_tag, data_type_tag, little_endian_bytes};
    use crate::metadata::{read_json, write_json};

    use super::*;

    /// [`ArrayFormat`] that stores every array in a file of its own and lists the arrays in [`Self::INDEX_FILE_NAME`],
    /// which exercises the format abstraction in every feature configuration.
    #[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
    pub(crate) struct TestFormat;

    impl TestFormat {
        /// Name of the file that lists the stored arrays.
        pub(crate) const INDEX_FILE_NAME: &str = "arrays.json";
    }

    impl ArrayFormat for TestFormat {
        fn name(&self) -> &'static str {
            "test"
        }

        fn write<'o>(
            &self,
            directory: &CheckpointPath,
            specifications: &[ArraySpecification],
            produce: &mut dyn FnMut(usize) -> Result<Cow<'o, Array>, CheckpointError>,
        ) -> Result<(), CheckpointError> {
            let mut entries = Vec::with_capacity(specifications.len());
            for (index, specification) in specifications.iter().enumerate() {
                let array = produce(index)?;
                let bytes = little_endian_bytes(&array)?;
                directory.join(format!("array_{index}")).write(&bytes)?;

                let r#type = array.r#type();
                entries.push(TestIndexEntry {
                    name: specification.name().to_string(),
                    data_type: data_type_tag(r#type.data_type()).unwrap().to_string(),
                    shape: r#type.static_dimensions().unwrap(),
                    byte_count: bytes.len() as u64,
                });
            }
            write_json(&directory.join(Self::INDEX_FILE_NAME), &entries)
        }

        fn open(&self, directory: &CheckpointPath) -> Result<Box<dyn Checkpoint>, CheckpointError> {
            let entries: Vec<TestIndexEntry> = read_json(&directory.join(Self::INDEX_FILE_NAME))?;
            let mut descriptors = Vec::with_capacity(entries.len());
            let mut start = 0;
            for entry in entries {
                let data_type = data_type_from_tag(&entry.data_type).unwrap();
                let end = start + entry.byte_count;
                descriptors.push(ArrayDescriptor::new(entry.name, data_type, entry.shape, start..end));
                start = end;
            }
            Ok(Box::new(TestCheckpoint { directory: directory.clone(), descriptors }))
        }
    }

    /// Entry of the index file of a [`TestFormat`].
    #[derive(Serialize, Deserialize)]
    struct TestIndexEntry {
        /// Name of the array.
        name: String,

        /// Data type tag of the array.
        data_type: String,

        /// Shape of the array.
        shape: Vec<usize>,

        /// Number of bytes of the stored array.
        byte_count: u64,
    }

    /// Arrays that a [`TestFormat`] stored in one directory.
    struct TestCheckpoint {
        /// Directory that holds the arrays.
        directory: CheckpointPath,

        /// Descriptors of the arrays, whose byte ranges follow each other in the listed order.
        descriptors: Vec<ArrayDescriptor>,
    }

    impl Checkpoint for TestCheckpoint {
        fn arrays(&self) -> &[ArrayDescriptor] {
            &self.descriptors
        }

        fn array(&self, name: &str) -> Option<&ArrayDescriptor> {
            self.descriptors.iter().find(|descriptor| descriptor.name() == name)
        }

        fn read_bytes(&self, name: &str, byte_range: Range<u64>) -> Result<Vec<u8>, CheckpointError> {
            let index = self
                .descriptors
                .iter()
                .position(|descriptor| descriptor.name() == name)
                .ok_or_else(|| CheckpointError::UnknownArray { name: name.to_string() })?;
            self.descriptors[index].validate_read_range(&byte_range)?;
            self.directory.join(format!("array_{index}")).read_range(byte_range)
        }
    }
}
