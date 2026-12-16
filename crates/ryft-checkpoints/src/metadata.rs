//! Metadata for inspecting a checkpoint without loading its arrays.
//!
//! A checkpoint directory contains two kinds of JSON metadata.
//!
//!   - [`StepMetadata`] in [`STEP_METADATA_FILE_NAME`] records the handler for each checkpointable, metrics, custom
//!     metadata, the start time, and an optional commit time.
//!     [`save_checkpointables`](crate::save_checkpointables) writes it after every checkpointable has been saved.
//!     Readers also check the directory name and look for a commit timestamp or commit file (see
//!     [`is_checkpoint_finalized`](crate::paths::is_checkpoint_finalized)).
//!   - [`ParameterizedMetadata`] in [`PARAMETERIZED_METADATA_FILE_NAME`] describes one parameter structure. It lives in
//!     that checkpointable's directory and lists the format and the path, data type, and shape of every parameter.
//!
//! [`metadata()`](crate::metadata()) and [`checkpointables_metadata`](crate::checkpointables_metadata) return
//! [`CheckpointMetadata`], which pairs the result with the checkpoint path, timestamps, metrics, and custom metadata.
//! [`training::RootMetadata`](crate::training::RootMetadata) describes the training run as a whole.

use std::collections::BTreeMap;

use ryft_core::ParameterPath;
use serde::de::{DeserializeOwned, Error as DeserializationError};
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::{CheckpointError, CheckpointPath};

// TODO(eaplatanios): Review this module.

/// Name of the file in a step directory that holds its [`StepMetadata`].
pub const STEP_METADATA_FILE_NAME: &str = "_CHECKPOINT_METADATA";

/// Name of the file in a checkpointable directory that holds the [`ParameterizedMetadata`] of a saved parameter
/// structure.
pub const PARAMETERIZED_METADATA_FILE_NAME: &str = "_METADATA";

/// Metadata of a checkpoint and the information `M` requested by the caller (e.g., the [`ParameterizedMetadata`] of the
/// `state` checkpointable).
#[derive(Clone, Debug, PartialEq)]
pub struct CheckpointMetadata<M> {
    /// Path of the checkpoint.
    path: CheckpointPath,

    /// Metadata of what was asked for.
    metadata: M,

    /// Time at which saving started, in nanoseconds since the Unix epoch.
    initialization_timestamp_nanoseconds: u64,

    /// Time at which the checkpoint was committed, in nanoseconds since the Unix epoch, if its step metadata records
    /// it.
    commit_timestamp_nanoseconds: Option<u64>,

    /// Free-form custom metadata.
    custom_metadata: serde_json::Value,

    /// Metrics that the checkpoint was saved with, if any.
    metrics: Option<BTreeMap<String, f64>>,
}

impl<M> CheckpointMetadata<M> {
    /// Creates a new [`CheckpointMetadata`] for the checkpoint at `path` with the timestamps, the custom metadata, and
    /// the metrics that its `step_metadata` records.
    ///
    /// # Parameters
    ///
    ///   - `path`: Path of the checkpoint.
    ///   - `metadata`: Metadata of what was asked for.
    ///   - `step_metadata`: Step metadata of the checkpoint.
    pub fn new(path: CheckpointPath, metadata: M, step_metadata: &StepMetadata) -> Self {
        Self {
            path,
            metadata,
            initialization_timestamp_nanoseconds: step_metadata.initialization_timestamp_nanoseconds(),
            commit_timestamp_nanoseconds: step_metadata.commit_timestamp_nanoseconds(),
            custom_metadata: step_metadata.custom_metadata().clone(),
            metrics: step_metadata.metrics().cloned(),
        }
    }

    /// Returns the path of the checkpoint.
    #[inline]
    pub fn path(&self) -> &CheckpointPath {
        &self.path
    }

    /// Returns the metadata of what was asked for.
    #[inline]
    pub fn metadata(&self) -> &M {
        &self.metadata
    }

    /// Returns the time at which saving started, in nanoseconds since the Unix epoch.
    #[inline]
    pub fn initialization_timestamp_nanoseconds(&self) -> u64 {
        self.initialization_timestamp_nanoseconds
    }

    /// Returns the time at which the checkpoint was committed, in nanoseconds since the Unix epoch, if its step
    /// metadata records it, which only checkpoints that were finalized by renaming do.
    #[inline]
    pub fn commit_timestamp_nanoseconds(&self) -> Option<u64> {
        self.commit_timestamp_nanoseconds
    }

    /// Returns the free-form custom metadata.
    #[inline]
    pub fn custom_metadata(&self) -> &serde_json::Value {
        &self.custom_metadata
    }

    /// Returns the metrics that the checkpoint was saved with, if any.
    #[inline]
    pub fn metrics(&self) -> Option<&BTreeMap<String, f64>> {
        self.metrics.as_ref()
    }

    /// Returns the metadata of what was asked for, consuming this metadata.
    #[inline]
    pub fn into_metadata(self) -> M {
        self.metadata
    }
}

/// Metadata of one finalized checkpoint, stored in the [`STEP_METADATA_FILE_NAME`] file of its directory.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StepMetadata {
    /// Handler names keyed by checkpointable name, stored under `item_handlers` in JSON.
    #[serde(rename = "item_handlers")]
    checkpointable_handlers: BTreeMap<String, String>,

    /// Metrics that the checkpoint was saved with, if any. Values that are not finite are stored by name (refer to
    /// [`StoredMetric`]).
    #[serde(default, serialize_with = "serialize_metrics", deserialize_with = "deserialize_metrics")]
    metrics: Option<BTreeMap<String, f64>>,

    /// Time at which saving started, in nanoseconds since the Unix epoch.
    #[serde(rename = "init_timestamp_nsecs")]
    initialization_timestamp_nanoseconds: u64,

    /// Time at which the checkpoint was committed, in nanoseconds since the Unix epoch, if it was committed.
    #[serde(default, rename = "commit_timestamp_nsecs")]
    commit_timestamp_nanoseconds: Option<u64>,

    /// Free-form custom metadata.
    #[serde(default)]
    custom_metadata: serde_json::Value,
}

impl StepMetadata {
    /// Creates a new [`StepMetadata`] without metrics, commit timestamp, and custom metadata (i.e., with
    /// [`serde_json::Value::Null`] custom metadata).
    ///
    /// # Parameters
    ///
    ///   - `checkpointable_handlers`: Name of the handler of every checkpointable, keyed by the name of the
    ///     checkpointable.
    ///   - `initialization_timestamp_nanoseconds`: Time at which saving started, in nanoseconds since the Unix epoch.
    #[inline]
    pub fn new(checkpointable_handlers: BTreeMap<String, String>, initialization_timestamp_nanoseconds: u64) -> Self {
        Self {
            checkpointable_handlers,
            metrics: None,
            initialization_timestamp_nanoseconds,
            commit_timestamp_nanoseconds: None,
            custom_metadata: serde_json::Value::Null,
        }
    }

    /// Returns this metadata with the provided metrics.
    #[inline]
    pub fn with_metrics(mut self, metrics: Option<BTreeMap<String, f64>>) -> Self {
        self.metrics = metrics;
        self
    }

    /// Returns this metadata with the provided commit time, in nanoseconds since the Unix epoch.
    #[inline]
    pub fn with_commit_timestamp_nanoseconds(mut self, commit_timestamp_nanoseconds: u64) -> Self {
        self.commit_timestamp_nanoseconds = Some(commit_timestamp_nanoseconds);
        self
    }

    /// Returns this metadata with the provided free-form custom metadata.
    #[inline]
    pub fn with_custom_metadata(mut self, custom_metadata: serde_json::Value) -> Self {
        self.custom_metadata = custom_metadata;
        self
    }

    /// Returns the name of the handler of every checkpointable, keyed by the name of the checkpointable.
    #[inline]
    pub fn checkpointable_handlers(&self) -> &BTreeMap<String, String> {
        &self.checkpointable_handlers
    }

    /// Returns the metrics that the checkpoint was saved with, if any.
    #[inline]
    pub fn metrics(&self) -> Option<&BTreeMap<String, f64>> {
        self.metrics.as_ref()
    }

    /// Returns the time at which saving started, in nanoseconds since the Unix epoch.
    #[inline]
    pub fn initialization_timestamp_nanoseconds(&self) -> u64 {
        self.initialization_timestamp_nanoseconds
    }

    /// Returns the time at which the checkpoint was committed, in nanoseconds since the Unix epoch, if it was.
    #[inline]
    pub fn commit_timestamp_nanoseconds(&self) -> Option<u64> {
        self.commit_timestamp_nanoseconds
    }

    /// Returns the free-form custom metadata.
    #[inline]
    pub fn custom_metadata(&self) -> &serde_json::Value {
        &self.custom_metadata
    }

    /// Writes this metadata to the [`STEP_METADATA_FILE_NAME`] file of `directory`, replacing an existing file.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::Io`] if the file cannot be written.
    pub fn write(&self, directory: &CheckpointPath) -> Result<(), CheckpointError> {
        write_json(&directory.join(STEP_METADATA_FILE_NAME), self)
    }

    /// Reads the metadata from the [`STEP_METADATA_FILE_NAME`] file of `directory`.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::Io`] if the file cannot be read, and [`CheckpointError::InvalidFile`] if it does not
    /// hold valid step metadata.
    pub fn read(directory: &CheckpointPath) -> Result<Self, CheckpointError> {
        read_json(&directory.join(STEP_METADATA_FILE_NAME))
    }
}

/// Metadata of one saved parameter.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParameterMetadata {
    /// [`ParameterPath`] whose `Display` representation names the stored array (e.g., `$.layers[2].weight`).
    path: ParameterPath,

    /// Data type tag of the stored parameter (see [`Self::data_type`]).
    data_type: String,

    /// Extents of the dimensions of the stored parameter.
    shape: Vec<usize>,
}

impl ParameterMetadata {
    /// Creates a new [`ParameterMetadata`].
    ///
    /// # Parameters
    ///
    ///   - `path`: [`ParameterPath`] of the parameter.
    ///   - `data_type`: Data type tag of the stored parameter (see [`Self::data_type`]).
    ///   - `shape`: Extents of the dimensions of the stored parameter.
    #[inline]
    pub fn new<D: Into<String>, S: Into<Vec<usize>>>(path: ParameterPath, data_type: D, shape: S) -> Self {
        Self { path, data_type: data_type.into(), shape: shape.into() }
    }

    /// Returns the [`ParameterPath`] of the parameter.
    #[inline]
    pub fn path(&self) -> &ParameterPath {
        &self.path
    }

    /// Returns the data type tag of the stored parameter. Types with a safetensors tag retain that tag (e.g., `BF16`).
    /// Other types use the Ryft spelling of their [`DataType`](ryft_core::DataType) (e.g., `c128`).
    #[inline]
    pub fn data_type(&self) -> &str {
        &self.data_type
    }

    /// Returns the extents of the dimensions of the stored parameter.
    #[inline]
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }
}

/// Metadata of a saved parameter structure, stored in [`PARAMETERIZED_METADATA_FILE_NAME`] in its checkpointable
/// directory.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ParameterizedMetadata {
    /// Name of the [`ArrayFormat`](crate::ArrayFormat) that stores the parameters (e.g., `safetensors`).
    format: String,

    /// Metadata in the order of [`Parameterized::named_parameters`](ryft_core::Parameterized::named_parameters).
    #[serde(rename = "leaves")]
    parameters: Vec<ParameterMetadata>,

    /// Free-form custom metadata.
    #[serde(default)]
    custom_metadata: serde_json::Value,
}

impl ParameterizedMetadata {
    /// Creates a new [`ParameterizedMetadata`] for `parameters` stored in `format`, with [`serde_json::Value::Null`] as
    /// the custom metadata.
    #[inline]
    pub fn new<F: Into<String>>(format: F, parameters: Vec<ParameterMetadata>) -> Self {
        Self { format: format.into(), parameters, custom_metadata: serde_json::Value::Null }
    }

    /// Returns this metadata with the provided free-form custom metadata.
    #[inline]
    pub fn with_custom_metadata(mut self, custom_metadata: serde_json::Value) -> Self {
        self.custom_metadata = custom_metadata;
        self
    }

    /// Returns the name of the [`ArrayFormat`](crate::ArrayFormat) that stores the parameters.
    #[inline]
    pub fn format(&self) -> &str {
        &self.format
    }

    /// Returns the parameter metadata in the order in which the parameters were saved.
    #[inline]
    pub fn parameters(&self) -> &[ParameterMetadata] {
        &self.parameters
    }

    /// Returns the free-form custom metadata.
    #[inline]
    pub fn custom_metadata(&self) -> &serde_json::Value {
        &self.custom_metadata
    }

    /// Writes this metadata to the [`PARAMETERIZED_METADATA_FILE_NAME`] file of `directory`, replacing an existing
    /// file.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::Io`] if the file cannot be written.
    pub fn write(&self, directory: &CheckpointPath) -> Result<(), CheckpointError> {
        write_json(&directory.join(PARAMETERIZED_METADATA_FILE_NAME), self)
    }

    /// Reads the metadata from the [`PARAMETERIZED_METADATA_FILE_NAME`] file of `directory`.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::Io`] if the file cannot be read, and [`CheckpointError::InvalidFile`] if it does not
    /// hold valid parameterized metadata.
    pub fn read(directory: &CheckpointPath) -> Result<Self, CheckpointError> {
        read_json(&directory.join(PARAMETERIZED_METADATA_FILE_NAME))
    }
}

/// JSON representation of a metric in [`StepMetadata`]. JSON numbers must be finite. To preserve metrics even when
/// training diverges, the writer encodes nonfinite values as the strings `NaN`, `Infinity`, and `-Infinity`.
#[derive(Serialize, Deserialize)]
#[serde(untagged)]
enum StoredMetric {
    /// Finite metric stored as a JSON number.
    Number(f64),

    /// String representation of a nonfinite metric.
    Name(String),
}

/// Serializes the metrics of a [`StepMetadata`] with their values as [`StoredMetric`]s.
fn serialize_metrics<S: Serializer>(metrics: &Option<BTreeMap<String, f64>>, serializer: S) -> Result<S::Ok, S::Error> {
    let Some(metrics) = metrics else {
        return serializer.serialize_none();
    };
    serializer.collect_map(metrics.iter().map(|(name, value)| {
        let value = match *value {
            value if value.is_nan() => StoredMetric::Name("NaN".to_string()),
            f64::INFINITY => StoredMetric::Name("Infinity".to_string()),
            f64::NEG_INFINITY => StoredMetric::Name("-Infinity".to_string()),
            value => StoredMetric::Number(value),
        };
        (name, value)
    }))
}

/// Deserializes the metrics of a [`StepMetadata`] from values that are [`StoredMetric`]s.
fn deserialize_metrics<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Option<BTreeMap<String, f64>>, D::Error> {
    let Some(stored) = Option::<BTreeMap<String, StoredMetric>>::deserialize(deserializer)? else {
        return Ok(None);
    };

    let mut metrics = BTreeMap::new();
    for (name, value) in stored {
        let value = match value {
            StoredMetric::Number(value) => value,
            StoredMetric::Name(value) => match value.as_str() {
                "NaN" => f64::NAN,
                "Infinity" => f64::INFINITY,
                "-Infinity" => f64::NEG_INFINITY,
                _ => return Err(D::Error::custom(format!("metric `{name}` has the invalid value `{value}`"))),
            },
        };
        metrics.insert(name, value);
    }
    Ok(Some(metrics))
}

/// Writes `value` as pretty JSON to the file at `path`, replacing an existing file.
pub(crate) fn write_json<T: Serialize + ?Sized>(path: &CheckpointPath, value: &T) -> Result<(), CheckpointError> {
    let bytes = serde_json::to_vec_pretty(value)
        .map_err(|error| CheckpointError::InvalidFile { path: path.to_string(), message: error.to_string() })?;
    path.write(&bytes)
}

/// Reads the JSON file at `path` as a `T`.
pub(crate) fn read_json<T: DeserializeOwned>(path: &CheckpointPath) -> Result<T, CheckpointError> {
    serde_json::from_slice(&path.read()?)
        .map_err(|error| CheckpointError::InvalidFile { path: path.to_string(), message: error.to_string() })
}

#[cfg(test)]
mod tests {
    use std::fs;

    use pretty_assertions::assert_eq;
    use serde_json::json;

    use super::*;

    #[test]
    fn test_checkpoint_metadata_new() {
        let step_metadata = StepMetadata::new(BTreeMap::new(), 10)
            .with_commit_timestamp_nanoseconds(20)
            .with_custom_metadata(json!("note"));
        let metadata = CheckpointMetadata::new(CheckpointPath::local("root/1"), 3, &step_metadata);

        assert_eq!(metadata.path(), &CheckpointPath::local("root/1"));
        assert_eq!(metadata.metadata(), &3);
        assert_eq!(metadata.initialization_timestamp_nanoseconds(), 10);
        assert_eq!(metadata.commit_timestamp_nanoseconds(), Some(20));
        assert_eq!(metadata.custom_metadata(), &json!("note"));
        assert_eq!(metadata.into_metadata(), 3);
    }

    #[test]
    fn test_step_metadata_new() {
        let metadata = StepMetadata::new(BTreeMap::from([("state".to_string(), "Handler".to_string())]), 10)
            .with_metrics(Some(BTreeMap::from([("loss".to_string(), 0.5)])))
            .with_commit_timestamp_nanoseconds(20)
            .with_custom_metadata(json!({"epoch": 3}));
        assert_eq!(metadata.checkpointable_handlers(), &BTreeMap::from([("state".to_string(), "Handler".to_string())]));
        assert_eq!(metadata.metrics(), Some(&BTreeMap::from([("loss".to_string(), 0.5)])));
        assert_eq!(metadata.initialization_timestamp_nanoseconds(), 10);
        assert_eq!(metadata.commit_timestamp_nanoseconds(), Some(20));
        assert_eq!(metadata.custom_metadata(), &json!({"epoch": 3}));

        // The serialized field names are part of the checkpoint format.
        assert_eq!(
            serde_json::to_value(&metadata).unwrap(),
            json!({
                "item_handlers": {"state": "Handler"},
                "metrics": {"loss": 0.5},
                "init_timestamp_nsecs": 10,
                "commit_timestamp_nsecs": 20,
                "custom_metadata": {"epoch": 3},
            }),
        );
    }

    #[test]
    fn test_step_metadata_write() {
        let directory = tempfile::tempdir().unwrap();
        let directory = CheckpointPath::from(directory.path());

        // A one-bit loss of precision here can change which steps a metric-based policy keeps.
        let loss = 1.0000000000000007f64;
        let metadata = StepMetadata::new(BTreeMap::from([("a".to_string(), "Handler".to_string())]), 1)
            .with_metrics(Some(BTreeMap::from([("loss".to_string(), loss)])));

        assert_eq!(metadata.write(&directory), Ok(()));
        assert_eq!(StepMetadata::read(&directory), Ok(metadata));
    }

    #[test]
    fn test_step_metadata_read() {
        // Optional fields may be missing, as in files that other tools wrote.
        let temporary = tempfile::tempdir().unwrap();
        let directory = CheckpointPath::from(temporary.path());
        let path = temporary.path().join(STEP_METADATA_FILE_NAME);
        fs::write(&path, r#"{"item_handlers": {}, "init_timestamp_nsecs": 5}"#).unwrap();
        assert_eq!(StepMetadata::read(&directory), Ok(StepMetadata::new(BTreeMap::new(), 5)));

        // Metrics that are not finite are stored by name, so that the checkpoint of a diverged step stays readable.
        let metrics = BTreeMap::from([
            ("loss".to_string(), f64::NAN),
            ("norm".to_string(), f64::INFINITY),
            ("score".to_string(), f64::NEG_INFINITY),
            ("step".to_string(), 2.0),
        ]);
        let metadata = StepMetadata::new(BTreeMap::new(), 5).with_metrics(Some(metrics));
        assert_eq!(metadata.write(&directory), Ok(()));
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&fs::read_to_string(&path).unwrap()).unwrap()["metrics"],
            json!({"loss": "NaN", "norm": "Infinity", "score": "-Infinity", "step": 2.0}),
        );

        let metrics = StepMetadata::read(&directory).unwrap().metrics().cloned().unwrap();
        assert!(metrics["loss"].is_nan());
        assert_eq!((metrics["norm"], metrics["score"], metrics["step"]), (f64::INFINITY, f64::NEG_INFINITY, 2.0));

        fs::write(&path, r#"{"item_handlers": {}, "metrics": {"loss": "large"}, "init_timestamp_nsecs": 5}"#).unwrap();
        assert!(matches!(
            StepMetadata::read(&directory),
            Err(CheckpointError::InvalidFile { message, .. })
                if message.starts_with("metric `loss` has the invalid value `large`"),
        ));

        // Invalid and missing files are reported with their paths.
        fs::write(&path, "{}").unwrap();
        assert!(matches!(
            StepMetadata::read(&directory),
            Err(CheckpointError::InvalidFile { path: invalid, message })
                if invalid == path.display().to_string() && message.starts_with("missing field `item_handlers`"),
        ));

        fs::remove_file(&path).unwrap();
        assert!(matches!(
            StepMetadata::read(&directory),
            Err(CheckpointError::Io { path: missing, .. }) if missing == path.display().to_string(),
        ));
    }

    #[test]
    fn test_parameter_metadata_new() {
        let metadata = ParameterMetadata::new(ParameterPath::root().field("weights").index(0), "F32", [2, 3]);
        assert_eq!(metadata.path(), &ParameterPath::root().field("weights").index(0));
        assert_eq!(metadata.data_type(), "F32");
        assert_eq!(metadata.shape(), &[2, 3]);

        // The path is stored as a sequence of segments starting at the root.
        let value = serde_json::to_value(&metadata).unwrap();
        assert_eq!(
            value,
            json!({ "path": [{ "Field": "weights" }, { "Index": 0 }], "data_type": "F32", "shape": [2, 3] }),
        );
        assert_eq!(serde_json::from_value::<ParameterMetadata>(value).unwrap(), metadata);
    }

    #[test]
    fn test_parameterized_metadata_write() {
        let directory = tempfile::tempdir().unwrap();
        let parameters = vec![
            ParameterMetadata::new(ParameterPath::root().tuple_index(0), "F32", [2]),
            ParameterMetadata::new(ParameterPath::root().tuple_index(1), "U8", []),
        ];
        let metadata = ParameterizedMetadata::new("raw", parameters.clone()).with_custom_metadata(json!("note"));
        assert_eq!(metadata.format(), "raw");
        assert_eq!(metadata.parameters(), &parameters);
        assert_eq!(metadata.custom_metadata(), &json!("note"));

        let directory = CheckpointPath::from(directory.path());
        assert_eq!(metadata.write(&directory), Ok(()));
        assert_eq!(
            read_json::<serde_json::Value>(&directory.join(PARAMETERIZED_METADATA_FILE_NAME)).unwrap(),
            json!({ "format": "raw", "leaves": parameters, "custom_metadata": "note" }),
        );
        assert_eq!(ParameterizedMetadata::read(&directory), Ok(metadata));
    }
}
