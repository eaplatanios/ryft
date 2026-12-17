//! Check a downloaded model against the release your code expects.
//!
//! A [`Manifest`] identifies a release by repository and revision. Keep its JSON alongside the model code so changes to
//! the expected files and arrays are easy to review. [`Manifest::to_json`] puts each record on its own line.
//!
//! Use [`Manifest::validate_file`] to check a local download against the recorded size and, when available, SHA-256
//! digest. Without a digest, a change that preserves the file size can go undetected.
//!
//! After opening the [`ArrayCheckpoint`], call [`Manifest::validate_checkpoint`] before importing the parameters. It
//! checks the complete array table by name, including each array's data type, shape and byte range, without reading the
//! elements. For example, swapping two dimensions can leave the byte count unchanged but still fail the shape check.

use std::collections::HashSet;
use std::fs::File;
use std::io::Read;
use std::path::Path;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::arrays::{data_type_from_tag, data_type_tag};
use crate::{ArrayCheckpoint, ArrayDescriptor, CheckpointError};

// TODO(eaplatanios): Review this module.

/// Expected path, size and optional SHA-256 digest of a release file. [`Manifest::validate_file`] uses the path to
/// select the record even if the local copy has a different name.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FileRecord {
    /// Path of the file relative to the root of the release.
    path: String,

    /// Size of the file in bytes.
    byte_count: u64,

    /// Lowercase hexadecimal SHA-256 digest of the file contents, if one is known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    sha256: Option<String>,
}

impl FileRecord {
    /// Records a file's path relative to the release root and its expected size. Add a digest with
    /// [`Self::with_sha256`] to enable content checks.
    #[inline]
    pub fn new<P: Into<String>>(path: P, byte_count: u64) -> Self {
        Self { path: path.into(), byte_count, sha256: None }
    }

    /// Sets the expected SHA-256 digest on this [`FileRecord`]. Supply lowercase hexadecimal digits.
    /// [`Manifest::validate_file`] compares the strings exactly.
    #[inline]
    pub fn with_sha256<D: Into<String>>(mut self, sha256: D) -> Self {
        self.sha256 = Some(sha256.into());
        self
    }

    /// Returns the path of the file relative to the root of the release.
    #[inline]
    pub fn path(&self) -> &str {
        &self.path
    }

    /// Returns the expected size of the file in bytes.
    #[inline]
    pub fn byte_count(&self) -> u64 {
        self.byte_count
    }

    /// Returns the expected lowercase hexadecimal SHA-256 digest, or [`None`] for a size-only check.
    #[inline]
    pub fn sha256(&self) -> Option<&str> {
        self.sha256.as_deref()
    }
}

/// JSON representation of an [`ArrayDescriptor`] in a [`Manifest`]. Each record stores the data type as a safetensors
/// tag and the byte range as two offsets.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ArrayRecord {
    /// Name of the array.
    name: String,

    /// Safetensors data type tag of the array (e.g., `BF16`).
    data_type: String,

    /// Extent of each dimension in order.
    shape: Vec<usize>,

    /// Start and exclusive end of the array's byte range relative to the start of the data section.
    byte_range: [u64; 2],
}

impl ArrayRecord {
    /// Creates an [`ArrayRecord`] by checking the byte range of an [`ArrayDescriptor`] and encoding its data type as a
    /// safetensors tag.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::InvalidManifest`] if the data type of `descriptor` has no safetensors tag or if the
    /// byte range does not match the data type and shape.
    pub fn from_descriptor(descriptor: &ArrayDescriptor) -> Result<Self, CheckpointError> {
        let data_type = data_type_tag(descriptor.data_type()).ok_or_else(|| CheckpointError::InvalidManifest {
            message: format!(
                "array `{}` has data type `{}`, which has no safetensors data type tag",
                descriptor.name(),
                descriptor.data_type(),
            ),
        })?;
        validate_byte_range(descriptor)?;

        let byte_range = descriptor.byte_range();
        Ok(Self {
            name: descriptor.name().to_string(),
            data_type: data_type.to_string(),
            shape: descriptor.shape().to_vec(),
            byte_range: [byte_range.start, byte_range.end],
        })
    }

    /// Decodes the safetensors tag and checks the byte range before returning the [`ArrayDescriptor`].
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::InvalidManifest`] if the data type tag of this record is not supported or if the byte
    /// range does not match the data type and shape.
    pub fn to_descriptor(&self) -> Result<ArrayDescriptor, CheckpointError> {
        let data_type = data_type_from_tag(&self.data_type).ok_or_else(|| CheckpointError::InvalidManifest {
            message: format!("array `{}` has unsupported data type tag `{}`", self.name, self.data_type),
        })?;
        let descriptor = ArrayDescriptor::new(
            self.name.clone(),
            data_type,
            self.shape.clone(),
            self.byte_range[0]..self.byte_range[1],
        );
        validate_byte_range(&descriptor)?;
        Ok(descriptor)
    }
}

/// Identifies a release and records the files and arrays a model expects.
///
/// To pin a known checkpoint, copy its array table with [`Self::from_checkpoint`] and add the release's [`FileRecord`]s
/// with [`Self::with_files`]. To check another copy, load the saved manifest with [`Self::from_json`] and run the [file
/// and array checks](self).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Manifest {
    /// Name of the repository that hosts the release (e.g., an organization and model name).
    repository: String,

    /// Immutable revision of the release (e.g., a commit hash).
    revision: String,

    /// Files to check against local downloads.
    files: Vec<FileRecord>,

    /// Expected array descriptors in manifest order.
    arrays: Vec<ArrayDescriptor>,
}

impl Manifest {
    /// Creates an empty [`Manifest`] for the given repository and revision.
    #[inline]
    pub fn new<N: Into<String>, R: Into<String>>(repository: N, revision: R) -> Self {
        Self { repository: repository.into(), revision: revision.into(), files: Vec::new(), arrays: Vec::new() }
    }

    /// Copies the descriptors of `checkpoint` into a [`Manifest`] without reading the arrays. The manifest starts with
    /// no file records. Add them with [`Self::with_files`] to enable file validation.
    pub fn from_checkpoint<N: Into<String>, R: Into<String>>(
        repository: N,
        revision: R,
        checkpoint: &dyn ArrayCheckpoint,
    ) -> Self {
        Self::new(repository, revision).with_arrays(checkpoint.arrays().to_vec())
    }

    /// Parses the JSON produced by [`Self::to_json`]. Checks the records without opening any files.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::InvalidManifest`] for malformed JSON, missing required fields, unknown fields,
    /// invalid array records, duplicate file paths or duplicate array names.
    pub fn from_json(json: &str) -> Result<Self, CheckpointError> {
        let serialized: SerializedManifest = serde_json::from_str(json)
            .map_err(|error| CheckpointError::InvalidManifest { message: error.to_string() })?;
        let arrays = serialized.arrays.iter().map(ArrayRecord::to_descriptor).collect::<Result<Vec<_>, _>>()?;
        let manifest =
            Self { repository: serialized.repository, revision: serialized.revision, files: serialized.files, arrays };

        manifest.validate_names()?;
        Ok(manifest)
    }

    /// Replaces all file records in this [`Manifest`], leaving its array table unchanged.
    #[inline]
    pub fn with_files(mut self, files: Vec<FileRecord>) -> Self {
        self.files = files;
        self
    }

    /// Replaces the array table in this [`Manifest`] in the supplied order, leaving the file records unchanged.
    #[inline]
    pub fn with_arrays(mut self, arrays: Vec<ArrayDescriptor>) -> Self {
        self.arrays = arrays;
        self
    }

    /// Returns the name of the repository that hosts the release.
    #[inline]
    pub fn repository(&self) -> &str {
        &self.repository
    }

    /// Returns the immutable revision of the release.
    #[inline]
    pub fn revision(&self) -> &str {
        &self.revision
    }

    /// Returns the file records in manifest order.
    #[inline]
    pub fn files(&self) -> &[FileRecord] {
        &self.files
    }

    /// Returns the first [`FileRecord`] matching the exact release path, or [`None`] if no file matches.
    #[inline]
    pub fn file(&self, path: &str) -> Option<&FileRecord> {
        self.files.iter().find(|file| file.path() == path)
    }

    /// Returns the array table in manifest order. [`Self::from_checkpoint`] keeps the original byte range order.
    #[inline]
    pub fn arrays(&self) -> &[ArrayDescriptor] {
        &self.arrays
    }

    /// Serializes the manifest to JSON. Each file or array record occupies its own line, so changing one record
    /// produces a small diff.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::InvalidManifest`] if the manifest names a file or an array more than once, or if
    /// [`ArrayRecord::from_descriptor`] cannot represent an array.
    pub fn to_json(&self) -> Result<String, CheckpointError> {
        self.validate_names()?;

        // Serialize each record separately to keep it on one line. Once converted, the fields contain only strings,
        // integers and arrays of those values, which always serialize to JSON.
        let mut json = format!(
            "{{\n  \"repository\": {},\n  \"revision\": {},\n",
            serde_json::to_string(&self.repository).unwrap(),
            serde_json::to_string(&self.revision).unwrap(),
        );

        json.push_str("  \"files\": [");
        for (index, file) in self.files.iter().enumerate() {
            json.push_str(if index == 0 { "\n    " } else { ",\n    " });
            json.push_str(&serde_json::to_string(file).unwrap());
        }
        json.push_str(if self.files.is_empty() { "],\n" } else { "\n  ],\n" });

        json.push_str("  \"arrays\": [");
        for (index, array) in self.arrays.iter().enumerate() {
            json.push_str(if index == 0 { "\n    " } else { ",\n    " });
            json.push_str(&serde_json::to_string(&ArrayRecord::from_descriptor(array)?).unwrap());
        }
        json.push_str(if self.arrays.is_empty() { "]\n" } else { "\n  ]\n" });
        json.push_str("}\n");
        Ok(json)
    }

    /// Checks that `checkpoint` has exactly the recorded arrays, with matching data types, shapes and byte ranges.
    ///
    /// Records match by name, so their order can differ. This check reads only the descriptors. Use
    /// [`Self::validate_file`] with a recorded digest to check the file contents as well.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::InvalidManifest`] for duplicate file paths or array names, or for an invalid recorded
    /// byte range. [`CheckpointError::ManifestMismatch`] identifies the first missing or different array in manifest
    /// order. If all recorded arrays match, it identifies the first extra array in checkpoint order.
    pub fn validate_checkpoint(&self, checkpoint: &dyn ArrayCheckpoint) -> Result<(), CheckpointError> {
        let recorded = self.validate_names()?;
        for expected in &self.arrays {
            validate_byte_range(expected)?;
            match checkpoint.array(expected.name()) {
                None => {
                    return Err(CheckpointError::ManifestMismatch {
                        message: format!("array `{}` is missing from the checkpoint", expected.name()),
                    });
                }
                Some(actual) if actual != expected => {
                    return Err(CheckpointError::ManifestMismatch {
                        message: format!(
                            "array `{}` is recorded as `{}` {:?} at bytes {}..{} but the checkpoint holds `{}` {:?} \
                             at bytes {}..{}",
                            expected.name(),
                            expected.data_type(),
                            expected.shape(),
                            expected.byte_range().start,
                            expected.byte_range().end,
                            actual.data_type(),
                            actual.shape(),
                            actual.byte_range().start,
                            actual.byte_range().end,
                        ),
                    });
                }
                Some(_) => {}
            }
        }

        // The recorded names are unique and all are present, so only a longer table can contain an extra array.
        if checkpoint.arrays().len() > recorded.len()
            && let Some(array) = checkpoint.arrays().iter().find(|array| !recorded.contains(array.name()))
        {
            return Err(CheckpointError::ManifestMismatch {
                message: format!("array `{}` of the checkpoint is not recorded in the manifest", array.name()),
            });
        }
        Ok(())
    }

    /// Checks the local file at `path` against the [`FileRecord`] for `release_path`.
    ///
    /// The file must be a regular file of the recorded size. If the record includes a SHA-256 digest, this function
    /// then reads the entire file in chunks and compares the digests. Otherwise, it checks only the file metadata.
    ///
    /// # Parameters
    ///
    ///   - `release_path`: Path relative to the root of the release. This selects the [`FileRecord`].
    ///   - `path`: Location of the local copy, which may have a different name.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::InvalidManifest`] for duplicate file paths or a missing record and
    /// [`CheckpointError::Io`] if the file cannot be opened, inspected or read. Returns
    /// [`CheckpointError::ManifestMismatch`] for a non-regular file or a difference in size or digest.
    pub fn validate_file<P: AsRef<Path>>(&self, release_path: &str, path: P) -> Result<(), CheckpointError> {
        self.validate_file_paths()?;
        let record = self.file(release_path).ok_or_else(|| CheckpointError::InvalidManifest {
            message: format!("file `{release_path}` is not recorded in the manifest"),
        })?;

        let path = path.as_ref();
        let mut file = File::open(path).map_err(|error| CheckpointError::from_io_error(path, error))?;
        let metadata = file.metadata().map_err(|error| CheckpointError::from_io_error(path, error))?;
        if !metadata.is_file() {
            return Err(CheckpointError::ManifestMismatch {
                message: format!("`{}` is not a regular file", path.display()),
            });
        }

        let byte_count = metadata.len();
        if byte_count != record.byte_count() {
            return Err(CheckpointError::ManifestMismatch {
                message: format!(
                    "file `{release_path}` is recorded with {} bytes but `{}` holds {byte_count} bytes",
                    record.byte_count(),
                    path.display(),
                ),
            });
        }

        if let Some(expected) = record.sha256() {
            let mut hasher = Sha256::new();
            let mut buffer = vec![0u8; 1 << 20];
            loop {
                let count = file.read(&mut buffer).map_err(|error| CheckpointError::from_io_error(path, error))?;
                if count == 0 {
                    break;
                }
                hasher.update(&buffer[..count]);
            }

            let actual = hasher.finalize().iter().map(|byte| format!("{byte:02x}")).collect::<String>();
            if actual != expected {
                return Err(CheckpointError::ManifestMismatch {
                    message: format!(
                        "file `{release_path}` is recorded with SHA-256 digest `{expected}` but `{}` has digest \
                         `{actual}`",
                        path.display(),
                    ),
                });
            }
        }
        Ok(())
    }

    /// Checks that file paths and array names are unique and returns the recorded array names.
    fn validate_names(&self) -> Result<HashSet<&str>, CheckpointError> {
        self.validate_file_paths()?;

        let mut names = HashSet::with_capacity(self.arrays.len());
        for array in &self.arrays {
            if !names.insert(array.name()) {
                return Err(CheckpointError::InvalidManifest {
                    message: format!("array `{}` is recorded more than once", array.name()),
                });
            }
        }
        Ok(names)
    }

    /// Checks file paths separately so [`Self::validate_file`] can skip the array table on each call.
    fn validate_file_paths(&self) -> Result<(), CheckpointError> {
        let mut paths = HashSet::with_capacity(self.files.len());
        for file in &self.files {
            if !paths.insert(file.path()) {
                return Err(CheckpointError::InvalidManifest {
                    message: format!("file `{}` is recorded more than once", file.path()),
                });
            }
        }
        Ok(())
    }
}

/// JSON fields of a [`Manifest`] before validation and conversion to [`ArrayDescriptor`]s.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SerializedManifest {
    /// Name of the repository that hosts the release.
    repository: String,

    /// Immutable revision of the release.
    revision: String,

    /// Files in the order they appear in the JSON document.
    files: Vec<FileRecord>,

    /// Array records before checking their data type tags and ranges.
    arrays: Vec<ArrayRecord>,
}

/// Checks that the byte range holds exactly the declared elements and identifies the array in any error.
fn validate_byte_range(descriptor: &ArrayDescriptor) -> Result<(), CheckpointError> {
    descriptor.validate_byte_range().map_err(|message| CheckpointError::InvalidManifest {
        message: format!("array `{}`: {message}", descriptor.name()),
    })
}

#[cfg(test)]
mod tests {
    use indoc::{formatdoc, indoc};
    use pretty_assertions::assert_eq;
    use ryft_core::DataType;

    #[cfg(feature = "safetensors")]
    use crate::arrays::tests::test_checkpoint;

    use super::*;

    /// SHA-256 digest of the bytes `hello`.
    const HELLO_SHA256: &str = "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824";

    /// Pairs the array table from `test_checkpoint` with two independent file records. The digest covers the five bytes
    /// `hello` used in file tests.
    fn test_manifest() -> Manifest {
        Manifest::new("organization/model", "0123abcd")
            .with_files(vec![
                FileRecord::new("config.json", 3),
                FileRecord::new("model.safetensors", 5).with_sha256(HELLO_SHA256),
            ])
            .with_arrays(vec![
                ArrayDescriptor::new("matrix", DataType::BF16, [2, 2], 0..8),
                ArrayDescriptor::new("stack", DataType::F32, [3, 1, 2], 8..32),
                ArrayDescriptor::new("scalar", DataType::U8, [], 32..33),
            ])
    }

    #[test]
    fn test_file_record_new() {
        let record = FileRecord::new("model.safetensors", 42);
        assert_eq!(record.path(), "model.safetensors");
        assert_eq!(record.byte_count(), 42);
        assert_eq!(record.sha256(), None);
    }

    #[test]
    fn test_file_record_with_sha256() {
        let record = FileRecord::new("hello", 5).with_sha256(HELLO_SHA256);
        assert_eq!(record.sha256(), Some(HELLO_SHA256));
    }

    #[test]
    fn test_array_record_from_descriptor() {
        let descriptor = ArrayDescriptor::new("weights", DataType::F8E4M3FN, [2, 3], 4..10);
        let record = ArrayRecord::from_descriptor(&descriptor).unwrap();
        assert_eq!(
            serde_json::to_string(&record).unwrap(),
            r#"{"name":"weights","data_type":"F8_E4M3","shape":[2,3],"byte_range":[4,10]}"#,
        );

        assert_eq!(
            ArrayRecord::from_descriptor(&ArrayDescriptor::new("narrow", DataType::F4E2M1FN, [1], 0..1)),
            Err(CheckpointError::InvalidManifest {
                message: "array `narrow` has data type `f4e2m1fn`, which has no safetensors data type tag".to_string(),
            }),
        );

        assert_eq!(
            ArrayRecord::from_descriptor(&ArrayDescriptor::new("a", DataType::F32, [2], 0..4)),
            Err(CheckpointError::InvalidManifest {
                message: "array `a`: byte range 0..4 holds 4 bytes but `f32` elements of shape [2] occupy 8 bytes"
                    .to_string(),
            }),
        );
    }

    #[test]
    fn test_array_record_to_descriptor() {
        let mut record: ArrayRecord =
            serde_json::from_str(r#"{"name":"a","data_type":"U8","shape":[],"byte_range":[0,1]}"#).unwrap();
        assert_eq!(record.to_descriptor(), Ok(ArrayDescriptor::new("a", DataType::U8, [], 0..1)));

        record.byte_range = [2, 1];
        assert_eq!(
            record.to_descriptor(),
            Err(CheckpointError::InvalidManifest {
                message: "array `a`: byte range 2..1 ends before it starts".to_string(),
            }),
        );

        let unknown: ArrayRecord =
            serde_json::from_str(r#"{"name":"a","data_type":"F4","shape":[],"byte_range":[0,1]}"#).unwrap();
        assert_eq!(
            unknown.to_descriptor(),
            Err(CheckpointError::InvalidManifest {
                message: "array `a` has unsupported data type tag `F4`".to_string(),
            }),
        );
    }

    #[test]
    fn test_manifest_new() {
        let manifest = Manifest::new("organization/model", "0123abcd");
        assert_eq!(manifest.repository(), "organization/model");
        assert_eq!(manifest.revision(), "0123abcd");
        assert_eq!(manifest.files(), &[]);
        assert_eq!(manifest.arrays(), &[]);
    }

    #[cfg(feature = "safetensors")]
    #[test]
    fn test_manifest_from_checkpoint() {
        let checkpoint: &dyn ArrayCheckpoint = &test_checkpoint();
        let manifest = Manifest::from_checkpoint("organization/model", "0123abcd", checkpoint);
        assert_eq!(manifest.arrays(), checkpoint.arrays());
        assert_eq!(manifest.files(), &[]);
    }

    #[test]
    fn test_manifest_from_json() {
        let manifest = test_manifest();
        assert_eq!(Manifest::from_json(&manifest.to_json().unwrap()), Ok(manifest));

        assert!(matches!(
            Manifest::from_json("{}"),
            Err(CheckpointError::InvalidManifest { message }) if message.starts_with("missing field `repository`"),
        ));

        let repeated_file = concat!(
            r#"{"repository":"r","revision":"v","files":[{"path":"a","byte_count":1},"#,
            r#"{"path":"a","byte_count":2}],"arrays":[]}"#,
        );
        assert_eq!(
            Manifest::from_json(repeated_file),
            Err(CheckpointError::InvalidManifest { message: "file `a` is recorded more than once".to_string() }),
        );

        let repeated_array = concat!(
            r#"{"repository":"r","revision":"v","files":[],"arrays":["#,
            r#"{"name":"a","data_type":"U8","shape":[1],"byte_range":[0,1]},"#,
            r#"{"name":"a","data_type":"U8","shape":[1],"byte_range":[1,2]}]}"#,
        );
        assert_eq!(
            Manifest::from_json(repeated_array),
            Err(CheckpointError::InvalidManifest { message: "array `a` is recorded more than once".to_string() }),
        );
    }

    #[test]
    fn test_manifest_with_files() {
        let manifest = test_manifest();
        assert_eq!(manifest.files().len(), 2);
        assert!(manifest.with_files(Vec::new()).files().is_empty());
    }

    #[test]
    fn test_manifest_with_arrays() {
        let arrays = vec![ArrayDescriptor::new("a", DataType::U8, [1], 0..1)];
        assert_eq!(Manifest::new("r", "v").with_arrays(arrays.clone()).arrays(), arrays.as_slice());
    }

    #[test]
    fn test_manifest_file() {
        let manifest = test_manifest();
        assert_eq!(manifest.file("config.json"), Some(&FileRecord::new("config.json", 3)));
        assert_eq!(manifest.file("missing.json"), None);
    }

    #[test]
    fn test_manifest_to_json() {
        assert_eq!(
            Manifest::new("organization/model", "0123abcd").to_json().unwrap(),
            indoc! {r#"
                {
                  "repository": "organization/model",
                  "revision": "0123abcd",
                  "files": [],
                  "arrays": []
                }
            "#},
        );

        assert_eq!(
            test_manifest().to_json().unwrap(),
            formatdoc! {r#"
                {{
                  "repository": "organization/model",
                  "revision": "0123abcd",
                  "files": [
                    {{"path":"config.json","byte_count":3}},
                    {{"path":"model.safetensors","byte_count":5,"sha256":"{HELLO_SHA256}"}}
                  ],
                  "arrays": [
                    {{"name":"matrix","data_type":"BF16","shape":[2,2],"byte_range":[0,8]}},
                    {{"name":"stack","data_type":"F32","shape":[3,1,2],"byte_range":[8,32]}},
                    {{"name":"scalar","data_type":"U8","shape":[],"byte_range":[32,33]}}
                  ]
                }}
            "#},
        );
    }

    #[test]
    fn test_manifest_to_json_duplicate_names() {
        let manifest = Manifest::new("r", "v");
        let files = vec![FileRecord::new("a", 1), FileRecord::new("a", 2)];
        assert_eq!(
            manifest.clone().with_files(files).to_json(),
            Err(CheckpointError::InvalidManifest { message: "file `a` is recorded more than once".to_string() }),
        );

        let arrays = vec![ArrayDescriptor::new("a", DataType::U8, [1], 0..1); 2];
        assert_eq!(
            manifest.with_arrays(arrays).to_json(),
            Err(CheckpointError::InvalidManifest { message: "array `a` is recorded more than once".to_string() }),
        );
    }

    #[cfg(feature = "safetensors")]
    #[test]
    fn test_manifest_validate_checkpoint() {
        let checkpoint = test_checkpoint();
        let manifest = test_manifest();
        assert_eq!(manifest.validate_checkpoint(&checkpoint), Ok(()));

        // A duplicate can mask a missing entry even when the array counts agree.
        let mut arrays = manifest.arrays().to_vec();
        arrays[1] = arrays[0].clone();
        assert_eq!(
            manifest.clone().with_arrays(arrays).validate_checkpoint(&checkpoint),
            Err(CheckpointError::InvalidManifest { message: "array `matrix` is recorded more than once".to_string() }),
        );

        let mut arrays = manifest.arrays().to_vec();
        arrays.push(ArrayDescriptor::new("extra", DataType::U8, [1], 33..34));
        assert_eq!(
            manifest.clone().with_arrays(arrays).validate_checkpoint(&checkpoint),
            Err(CheckpointError::ManifestMismatch {
                message: "array `extra` is missing from the checkpoint".to_string(),
            }),
        );

        // The byte range alone cannot distinguish shapes with the same element count.
        let mut arrays = manifest.arrays().to_vec();
        arrays[1] = ArrayDescriptor::new("stack", DataType::F32, [3, 2, 1], 8..32);
        assert_eq!(
            manifest.clone().with_arrays(arrays).validate_checkpoint(&checkpoint),
            Err(CheckpointError::ManifestMismatch {
                message: "array `stack` is recorded as `f32` [3, 2, 1] at bytes 8..32 but the checkpoint holds `f32` \
                          [3, 1, 2] at bytes 8..32"
                    .to_string(),
            }),
        );

        let arrays = manifest.arrays()[..2].to_vec();
        assert_eq!(
            manifest.with_arrays(arrays).validate_checkpoint(&checkpoint),
            Err(CheckpointError::ManifestMismatch {
                message: "array `scalar` of the checkpoint is not recorded in the manifest".to_string(),
            }),
        );
    }

    #[test]
    fn test_manifest_validate_file() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("model.safetensors");
        std::fs::write(&path, b"hello").unwrap();
        let manifest = test_manifest();
        assert_eq!(manifest.validate_file("model.safetensors", &path), Ok(()));

        // Unix allows opening a directory as a file. Its reported size can even match the expected file size.
        #[cfg(unix)]
        {
            let size = directory.path().metadata().unwrap().len();
            let record = Manifest::new("r", "v").with_files(vec![FileRecord::new("a", size)]);
            assert_eq!(
                record.validate_file("a", directory.path()),
                Err(CheckpointError::ManifestMismatch {
                    message: format!("`{}` is not a regular file", directory.path().display()),
                }),
            );
        }

        let files = vec![FileRecord::new("a", 5), FileRecord::new("a", 6)];
        assert_eq!(
            manifest.clone().with_files(files).validate_file("a", &path),
            Err(CheckpointError::InvalidManifest { message: "file `a` is recorded more than once".to_string() }),
        );

        assert_eq!(
            manifest.validate_file("other.bin", &path),
            Err(CheckpointError::InvalidManifest {
                message: "file `other.bin` is not recorded in the manifest".to_string(),
            }),
        );

        assert_eq!(
            manifest.validate_file("config.json", &path),
            Err(CheckpointError::ManifestMismatch {
                message: format!("file `config.json` is recorded with 3 bytes but `{}` holds 5 bytes", path.display()),
            }),
        );

        // Changing the contents without changing the length isolates the digest check.
        std::fs::write(&path, b"world").unwrap();
        assert_eq!(
            manifest.validate_file("model.safetensors", &path),
            Err(CheckpointError::ManifestMismatch {
                message: format!(
                    "file `model.safetensors` is recorded with SHA-256 digest `{HELLO_SHA256}` but `{}` has digest \
                     `486ea46224d1bb4fb680f34f7c9ad96a8f24ec88be73ea8e5a6c65260e9cb8a7`",
                    path.display(),
                ),
            }),
        );

        let missing = directory.path().join("missing.safetensors");
        assert!(matches!(
            manifest.validate_file("model.safetensors", &missing),
            Err(CheckpointError::Io { path, .. }) if path == missing.display().to_string(),
        ));
    }
}
