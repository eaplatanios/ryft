//! Check a downloaded model against the release your code expects.
//!
//! A [`Manifest`] identifies a release by repository and revision. Keep its JSON alongside the model code so changes
//! to the expected files and arrays are easy to review. [`Manifest::to_json`] puts each record on its own line.
//!
//! Use [`Manifest::validate_file`] to check a local download against the recorded size and, when available, SHA-256
//! digest. Without a digest, a change that preserves the file size can go undetected.
//!
//! After opening the [`ArrayCheckpoint`], call [`Manifest::validate_checkpoint`] before importing the parameters. It
//! checks the complete array table by name, including each array's data type, shape and byte range, without reading the
//! elements. For example, swapping two dimensions can leave the byte count unchanged but still fail the shape check.

use std::collections::HashSet;
use std::fmt::Write as FormatWrite;
use std::fs::File;
use std::io::{ErrorKind, Read, Write};
use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::ser::{CompactFormatter, Formatter, PrettyFormatter, Serializer};
use sha2::{Digest, Sha256};

use crate::{ArrayCheckpoint, ArrayDescriptor, CheckpointError};

/// Expected path, size and optional SHA-256 digest of a release file. [`Manifest::validate_file`] uses the path
/// to select the record even if the local copy has a different name.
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

    /// Sets the expected SHA-256 digest. The manifest checks for exactly 64 lowercase hexadecimal digits before
    /// comparing the digest with a local file.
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

/// Identifies a release and records the files and arrays a model expects.
///
/// To pin a known checkpoint, copy its array table with [`Self::from_checkpoint`] and add the release's [`FileRecord`]s
/// with [`Self::with_files`]. To check another copy, load the saved manifest with [`Self::from_json`] and run the
/// [file and array checks](self).
///
/// You can embed a manifest in another Serde value. Direct serialization and deserialization skip the checks for
/// duplicate file paths, duplicate array names, malformed digests and invalid byte ranges. [`Self::from_json`] and
/// [`Self::to_json`] both run these checks.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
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

    /// Parses a JSON manifest and checks its records without opening any files. Accepts both the output of
    /// [`Self::to_json`] and JSON produced directly by Serde.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::InvalidManifest`] for malformed JSON, missing required fields, unknown fields,
    /// malformed digests, invalid array records, duplicate file paths or duplicate array names.
    pub fn from_json(json: &str) -> Result<Self, CheckpointError> {
        let manifest: Self = serde_json::from_str(json)
            .map_err(|error| CheckpointError::InvalidManifest { message: error.to_string() })?;
        manifest.validate_records()?;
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

    /// Checks the records and returns the same JSON fields as direct Serde serialization. The output uses two spaces
    /// per indentation level and keeps each file or array on one line so you can review individual changes. Empty lists
    /// appear as `[]` and the output ends with a newline.
    ///
    /// Each [`ArrayDescriptor`] uses the Ryft [`DataType`](ryft_core::DataType) variant name and a pair of byte offsets
    /// `[start, end]` with an exclusive end.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::InvalidManifest`] for duplicate file paths or array names, malformed digests or array
    /// byte ranges that do not match their data types and shapes.
    pub fn to_json(&self) -> Result<String, CheckpointError> {
        self.validate_records()?;

        // All manifest fields have a JSON representation, and serde_json writes valid UTF-8 to the buffer.
        let mut serializer = Serializer::with_formatter(Vec::new(), ManifestFormatter::default());
        self.serialize(&mut serializer).unwrap();
        let mut bytes = serializer.into_inner();
        bytes.push(b'\n');
        Ok(String::from_utf8(bytes).unwrap())
    }

    /// Checks that `checkpoint` has exactly the recorded arrays, with matching data types, shapes and byte ranges.
    ///
    /// Records match by name, so their order can differ. This check reads only the descriptors. Use
    /// [`Self::validate_file`] with a recorded digest to check the file contents as well.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::InvalidManifest`] for duplicate paths or names, malformed digests or invalid byte
    /// ranges. [`CheckpointError::ManifestMismatch`] identifies the first missing or different array in manifest order.
    /// If all recorded arrays match, it identifies the first extra array in checkpoint order.
    pub fn validate_checkpoint(&self, checkpoint: &dyn ArrayCheckpoint) -> Result<(), CheckpointError> {
        let recorded = self.validate_records()?;
        for expected in &self.arrays {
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
    /// Returns [`CheckpointError::InvalidManifest`] for duplicate file paths, malformed digests or a missing record and
    /// [`CheckpointError::FileSystem`] if the file cannot be opened, inspected or read. Returns
    /// [`CheckpointError::ManifestMismatch`] for a non-regular file or a difference in size or digest.
    pub fn validate_file<P: AsRef<Path>>(&self, release_path: &str, path: P) -> Result<(), CheckpointError> {
        self.validate_file_records()?;
        let record = self.file(release_path).ok_or_else(|| CheckpointError::InvalidManifest {
            message: format!("file `{release_path}` is not recorded in the manifest"),
        })?;

        let path = path.as_ref();
        let file = File::open(path).map_err(|error| CheckpointError::from_io_error(path, error))?;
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
                    "file `{}` is recorded with {} bytes but `{}` holds {} bytes",
                    release_path,
                    record.byte_count(),
                    path.display(),
                    byte_count,
                ),
            });
        }

        if let Some(expected) = record.sha256() {
            let actual = sha256(file).map_err(|error| CheckpointError::from_io_error(path, error))?;
            if actual != expected {
                return Err(CheckpointError::ManifestMismatch {
                    message: format!(
                        "file `{}` is recorded with SHA-256 digest `{}` but `{}` has digest `{}`",
                        release_path,
                        expected,
                        path.display(),
                        actual,
                    ),
                });
            }
        }

        Ok(())
    }

    /// Validates the file records and array ranges and returns the unique array names.
    fn validate_records(&self) -> Result<HashSet<&str>, CheckpointError> {
        self.validate_file_records()?;

        let mut names = HashSet::with_capacity(self.arrays.len());
        for array in &self.arrays {
            if !names.insert(array.name()) {
                return Err(CheckpointError::InvalidManifest {
                    message: format!("array `{}` is recorded more than once", array.name()),
                });
            }

            array
                .validate_byte_range()
                .map_err(|error| CheckpointError::InvalidManifest { message: error.to_string() })?;
        }

        Ok(names)
    }

    /// Checks paths and digests separately so [`Self::validate_file`] can skip the array table on each call.
    fn validate_file_records(&self) -> Result<(), CheckpointError> {
        let mut paths = HashSet::with_capacity(self.files.len());
        for file in &self.files {
            if !paths.insert(file.path()) {
                return Err(CheckpointError::InvalidManifest {
                    message: format!("file `{}` is recorded more than once", file.path()),
                });
            }

            if let Some(digest) = file.sha256()
                && (digest.len() != 64 || !digest.bytes().all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f')))
            {
                return Err(CheckpointError::InvalidManifest {
                    message: format!(
                        "expected 64 lowercase hexadecimal digits for the SHA-256 digest of `{}`",
                        file.path(),
                    ),
                });
            }
        }

        Ok(())
    }
}

/// Uses [`PrettyFormatter`] for the manifest and its record lists. [`CompactFormatter`] keeps each record on one line.
#[derive(Default)]
struct ManifestFormatter {
    /// Number of open objects and arrays.
    depth: usize,

    /// Keeps the indentation and empty list handling consistent across the whole manifest.
    pretty: PrettyFormatter<'static>,
}

impl ManifestFormatter {
    /// The manifest is at depth one and its record lists are at depth two. Everything deeper belongs to a record.
    fn in_record(&self) -> bool {
        self.depth > 2
    }
}

impl Formatter for ManifestFormatter {
    fn begin_array<W: Write + ?Sized>(&mut self, writer: &mut W) -> std::io::Result<()> {
        self.depth += 1;
        if self.in_record() { CompactFormatter.begin_array(writer) } else { self.pretty.begin_array(writer) }
    }

    fn end_array<W: Write + ?Sized>(&mut self, writer: &mut W) -> std::io::Result<()> {
        let result = if self.in_record() { CompactFormatter.end_array(writer) } else { self.pretty.end_array(writer) };
        self.depth -= 1;
        result
    }

    fn begin_array_value<W: Write + ?Sized>(&mut self, writer: &mut W, first: bool) -> std::io::Result<()> {
        if self.in_record() {
            CompactFormatter.begin_array_value(writer, first)
        } else {
            self.pretty.begin_array_value(writer, first)
        }
    }

    fn end_array_value<W: Write + ?Sized>(&mut self, writer: &mut W) -> std::io::Result<()> {
        if self.in_record() { CompactFormatter.end_array_value(writer) } else { self.pretty.end_array_value(writer) }
    }

    fn begin_object<W: Write + ?Sized>(&mut self, writer: &mut W) -> std::io::Result<()> {
        self.depth += 1;
        if self.in_record() { CompactFormatter.begin_object(writer) } else { self.pretty.begin_object(writer) }
    }

    fn end_object<W: Write + ?Sized>(&mut self, writer: &mut W) -> std::io::Result<()> {
        let result =
            if self.in_record() { CompactFormatter.end_object(writer) } else { self.pretty.end_object(writer) };
        self.depth -= 1;
        result
    }

    fn begin_object_key<W: Write + ?Sized>(&mut self, writer: &mut W, first: bool) -> std::io::Result<()> {
        if self.in_record() {
            CompactFormatter.begin_object_key(writer, first)
        } else {
            self.pretty.begin_object_key(writer, first)
        }
    }

    fn begin_object_value<W: Write + ?Sized>(&mut self, writer: &mut W) -> std::io::Result<()> {
        if self.in_record() {
            CompactFormatter.begin_object_value(writer)
        } else {
            self.pretty.begin_object_value(writer)
        }
    }

    fn end_object_value<W: Write + ?Sized>(&mut self, writer: &mut W) -> std::io::Result<()> {
        if self.in_record() { CompactFormatter.end_object_value(writer) } else { self.pretty.end_object_value(writer) }
    }
}

/// Hashes the complete stream, retrying reads interrupted before they returned any bytes.
fn sha256(mut reader: impl Read) -> std::io::Result<String> {
    let mut hasher = Sha256::new();
    let mut buffer = vec![0; 1 << 20];
    loop {
        match reader.read(&mut buffer) {
            Ok(0) => return Ok(sha256_hex(&hasher.finalize().into())),
            Ok(count) => hasher.update(&buffer[..count]),
            Err(error) if error.kind() == ErrorKind::Interrupted => continue,
            Err(error) => return Err(error),
        }
    }
}

/// Formats a SHA-256 digest as 64 lowercase hexadecimal digits.
pub(crate) fn sha256_hex(digest: &[u8; 32]) -> String {
    let mut hex = String::with_capacity(64);
    for byte in digest {
        write!(hex, "{byte:02x}").unwrap();
    }
    hex
}

#[cfg(test)]
mod tests {
    use indoc::{formatdoc, indoc};
    use pretty_assertions::assert_eq;
    use serde_json::{Value, json};

    use ryft_core::{DataType, FileSystemError};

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

        assert!(matches!(
            Manifest::from_json(r#"{"repository":"r","revision":"v","files":[],"arrays":[],"extra":true}"#),
            Err(CheckpointError::InvalidManifest { message }) if message.starts_with("unknown field `extra`"),
        ));

        // Serde preserves both records. The validated reader rejects the duplicate path.
        let manifest = Manifest::new("r", "v").with_files(vec![FileRecord::new("a", 1), FileRecord::new("a", 2)]);
        let repeated_file = serde_json::to_string(&manifest).unwrap();
        assert_eq!(serde_json::from_str::<Manifest>(&repeated_file).unwrap(), manifest);
        assert_eq!(
            Manifest::from_json(&repeated_file),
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
    fn test_manifest_from_json_invalid_digest() {
        let file = FileRecord::new("a", 5).with_sha256(HELLO_SHA256.to_ascii_uppercase());
        let manifest = Manifest::new("r", "v").with_files(vec![file]);
        assert_eq!(
            Manifest::from_json(&serde_json::to_string(&manifest).unwrap()),
            Err(CheckpointError::InvalidManifest {
                message: "expected 64 lowercase hexadecimal digits for the SHA-256 digest of `a`".to_string(),
            }),
        );
    }

    #[test]
    fn test_manifest_from_json_native_data_types() {
        let manifest = Manifest::new("r", "v").with_arrays(vec![
            ArrayDescriptor::new("mask", DataType::Boolean, [], 0..1),
            ArrayDescriptor::new("weights", DataType::F4E2M1FN, [1], 1..2),
        ]);
        let json = manifest.to_json().unwrap();
        assert_eq!(
            json,
            indoc! {r#"
                {
                  "repository": "r",
                  "revision": "v",
                  "files": [],
                  "arrays": [
                    {"name":"mask","data_type":"Boolean","shape":[],"byte_range":[0,1]},
                    {"name":"weights","data_type":"F4E2M1FN","shape":[1],"byte_range":[1,2]}
                  ]
                }
            "#},
        );
        assert_eq!(Manifest::from_json(&json), Ok(manifest));
    }

    #[test]
    fn test_manifest_from_json_invalid_array() {
        let mut manifest = json!({
            "repository": "r",
            "revision": "v",
            "files": [],
            "arrays": [{"name": "a", "data_type": "U8", "shape": [], "byte_range": [2, 1]}],
        });
        assert_eq!(
            Manifest::from_json(&manifest.to_string()),
            Err(CheckpointError::InvalidManifest {
                message: "invalid checkpoint array `a`: byte range 2..1 ends before it starts".to_string(),
            }),
        );

        manifest["arrays"][0]["byte_range"] = json!([0, 1]);
        manifest["arrays"][0]["data_type"] = json!("BOOL");
        assert!(matches!(
            Manifest::from_json(&manifest.to_string()),
            Err(CheckpointError::InvalidManifest { message }) if message.starts_with("unknown variant `BOOL`"),
        ));

        manifest["arrays"][0]["data_type"] = json!("Boolean");
        manifest["arrays"][0]["extra"] = json!(true);
        assert!(matches!(
            Manifest::from_json(&manifest.to_string()),
            Err(CheckpointError::InvalidManifest { message }) if message.starts_with("unknown field `extra`"),
        ));
    }

    #[test]
    fn test_manifest_with_files() {
        let manifest = test_manifest();
        assert_eq!(manifest.files().len(), 2);
        assert_eq!(manifest.with_files(Vec::new()).files(), &[]);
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
    fn test_manifest_to_json_files_only() {
        let manifest = Manifest::new("organization/模型", "0123abcd").with_files(vec![FileRecord::new("a\"b\nc", 3)]);
        assert_eq!(
            manifest.to_json().unwrap(),
            indoc! {r#"
                {
                  "repository": "organization/模型",
                  "revision": "0123abcd",
                  "files": [
                    {"path":"a\"b\nc","byte_count":3}
                  ],
                  "arrays": []
                }
            "#},
        );
    }

    #[test]
    fn test_manifest_to_json_truncated_digest() {
        let manifest = Manifest::new("r", "v").with_files(vec![FileRecord::new("a", 5).with_sha256("ab")]);
        assert_eq!(
            manifest.to_json(),
            Err(CheckpointError::InvalidManifest {
                message: "expected 64 lowercase hexadecimal digits for the SHA-256 digest of `a`".to_string(),
            }),
        );
    }

    #[test]
    fn test_manifest_to_json_invalid_byte_range() {
        let manifest = Manifest::new("r", "v").with_arrays(vec![ArrayDescriptor::new("a", DataType::F32, [2], 0..4)]);
        assert_eq!(
            manifest.to_json(),
            Err(CheckpointError::InvalidManifest {
                message: "invalid checkpoint array `a`: byte range 0..4 holds 4 bytes but `f32` elements of shape [2] \
                          occupy 8 bytes"
                    .to_string(),
            }),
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
            Err(CheckpointError::FileSystem(FileSystemError::Io { path, .. })) if path == missing.display().to_string(),
        ));
    }

    #[test]
    fn test_manifest_serialization() {
        let manifest = test_manifest();
        let json = serde_json::to_value(&manifest).unwrap();
        assert_eq!(json, serde_json::from_str::<Value>(&manifest.to_json().unwrap()).unwrap());
        assert_eq!(serde_json::from_value::<Manifest>(json).unwrap(), manifest);
    }

    #[test]
    fn test_sha256_interrupted() {
        struct InterruptOnce(bool);

        impl Read for InterruptOnce {
            fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
                let _ = buffer;
                if std::mem::take(&mut self.0) { Err(ErrorKind::Interrupted.into()) } else { Ok(0) }
            }
        }

        let reader = b"he".as_slice().chain(InterruptOnce(true)).chain(b"llo".as_slice());
        assert_eq!(sha256(reader).unwrap(), HELLO_SHA256);
    }
}
