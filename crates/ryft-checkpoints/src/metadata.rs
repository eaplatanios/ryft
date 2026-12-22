//! Inspect a checkpoint without loading its values.
//!
//! To find out what a checkpoint contains, use [`checkpointables_metadata`](crate::checkpointables_metadata). It reads
//! [`PersistedCheckpointMetadata`] from `_CHECKPOINT_METADATA` to list the saved names and the handler for each value.
//!
//! To inspect one entry, pass its name and a [`CheckpointableInspector`](crate::CheckpointableInspector)
//! to [`checkpointable_metadata`](crate::checkpointable_metadata).
//! [`Context::state_metadata`](crate::Context::state_metadata) uses the default handler for `state`. For a
//! parameterized structure, [`parameterized_metadata`](crate::parameterized_metadata) can also read the entry's
//! `_METADATA` file without a handler. It contains [`ParameterizedMetadata`] describing the storage format and each
//! parameter's path, shape and data type. It can also describe the containers and the logical mesh that partitioned
//! each parameter when it was saved.
//!
//! These queries check that the checkpoint is [finalized](crate::CheckpointDirectory::is_checkpoint_finalized) and
//! return [`CheckpointMetadata`] with the path, timestamps, metrics and custom metadata. The corresponding queries on
//! a [`Checkpointer`](crate::Checkpointer) return [`StepMetadata`](crate::StepMetadata), which adds the step number.
//! [`RootMetadata`](crate::RootMetadata) describes the whole run.

use std::collections::{BTreeMap, HashSet};
use std::fmt::{self, Formatter};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::de::{DeserializeOwned, Error as DeserializationError, MapAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use ryft_core::{DataType, FileSystemPath, Parameter, ParameterPath, Parameterized, Sharding};

use crate::CheckpointError;
use crate::generations::{GENERATIONS, is_generation_id};
use crate::saving::validate_checkpointable_name;

/// Name of the file that holds [`PersistedCheckpointMetadata`] at the root of a checkpoint.
pub const CHECKPOINT_METADATA_FILE_NAME: &str = "_CHECKPOINT_METADATA";

/// Name of the file that holds [`ParameterizedMetadata`] in the directory of a saved parameterized structure.
pub const PARAMETERIZED_METADATA_FILE_NAME: &str = "_METADATA";

/// A checkpoint's path, timestamps, metrics and custom metadata, together with any details requested by a query.
///
/// For a single entry, `M` is the inspector's metadata type, such as [`ParameterizedMetadata`] for a model.
/// [`checkpointables_metadata`](crate::checkpointables_metadata) supplies a map from saved names to handler names.
/// The [checkpoint history](crate::Checkpointer::checkpoints) uses `M = ()` because it needs neither.
///
/// The `with_*` functions consume this value and return updated metadata. They leave the saved checkpoint unchanged.
#[derive(Clone, Debug, PartialEq)]
pub struct CheckpointMetadata<M> {
    /// Path of the checkpoint.
    path: FileSystemPath,

    /// Information specific to the query, such as the list of parameters in `state`.
    metadata: M,

    /// Metrics that the checkpoint was saved with, if any.
    metrics: Option<BTreeMap<String, f64>>,

    /// Time at which saving started, in nanoseconds since the Unix epoch.
    initialization_timestamp_nanoseconds: u64,

    /// Commit time in nanoseconds since the Unix epoch. Checkpoints published with a commit file omit this timestamp.
    commit_timestamp_nanoseconds: Option<u64>,

    /// Free-form custom metadata.
    custom_metadata: serde_json::Value,
}

impl CheckpointMetadata<()> {
    /// Describes a proposed or pending save before the writer has created a [`PersistedCheckpointMetadata`] record.
    pub(crate) fn pending(path: FileSystemPath, initialization_timestamp_nanoseconds: u64) -> Self {
        Self {
            path,
            metadata: (),
            metrics: None,
            initialization_timestamp_nanoseconds,
            commit_timestamp_nanoseconds: None,
            custom_metadata: serde_json::Value::Null,
        }
    }
}

impl<M> CheckpointMetadata<M> {
    /// Combines the result `metadata` for `path` with the timestamps, custom metadata and metrics from `persisted`.
    /// This function reads no files.
    #[inline]
    pub fn new(path: FileSystemPath, metadata: M, persisted: &PersistedCheckpointMetadata) -> Self {
        Self {
            path,
            metadata,
            metrics: persisted.metrics().cloned(),
            initialization_timestamp_nanoseconds: persisted.initialization_timestamp_nanoseconds(),
            commit_timestamp_nanoseconds: persisted.commit_timestamp_nanoseconds(),
            custom_metadata: persisted.custom_metadata().clone(),
        }
    }

    /// Replaces the query result while preserving the checkpoint's path, timestamps, custom metadata and metrics.
    /// The result can change type. For example, you can replace a list of parameters with its length.
    #[inline]
    pub fn with_metadata<N>(self, metadata: N) -> CheckpointMetadata<N> {
        CheckpointMetadata {
            path: self.path,
            metadata,
            metrics: self.metrics,
            initialization_timestamp_nanoseconds: self.initialization_timestamp_nanoseconds,
            commit_timestamp_nanoseconds: self.commit_timestamp_nanoseconds,
            custom_metadata: self.custom_metadata,
        }
    }

    /// Replaces the checkpoint's metrics or clears them with [`None`].
    #[inline]
    pub fn with_metrics(self, metrics: Option<BTreeMap<String, f64>>) -> Self {
        Self { metrics, ..self }
    }

    /// Sets the commit time in nanoseconds since the Unix epoch. This updates [`Self::commit_time`] and [`Self::time`]
    /// without publishing the checkpoint.
    #[inline]
    pub fn with_commit_timestamp_nanoseconds(self, commit_timestamp_nanoseconds: u64) -> Self {
        Self { commit_timestamp_nanoseconds: Some(commit_timestamp_nanoseconds), ..self }
    }

    /// Replaces the checkpoint's custom JSON value.
    #[inline]
    pub fn with_custom_metadata(self, custom_metadata: serde_json::Value) -> Self {
        Self { custom_metadata, ..self }
    }

    /// Returns the path of the checkpoint.
    #[inline]
    pub fn path(&self) -> &FileSystemPath {
        &self.path
    }

    /// Borrows the query result, such as the [`ParameterizedMetadata`] that describes `state`.
    #[inline]
    pub fn metadata(&self) -> &M {
        &self.metadata
    }

    /// Returns the checkpoint's metrics by name, or [`None`] if the save supplied no metrics.
    #[inline]
    pub fn metrics(&self) -> Option<&BTreeMap<String, f64>> {
        self.metrics.as_ref()
    }

    /// Returns the value of `metric`, or [`None`] if the checkpoint has no metrics or lacks that name.
    #[inline]
    pub fn metric(&self, metric: &str) -> Option<f64> {
        self.metrics()?.get(metric).copied()
    }

    /// Returns the time at which saving started, in nanoseconds since the Unix epoch.
    #[inline]
    pub fn initialization_timestamp_nanoseconds(&self) -> u64 {
        self.initialization_timestamp_nanoseconds
    }

    /// Returns the recorded commit time in nanoseconds since the Unix epoch. A checkpoint published by renaming records
    /// this time. A checkpoint published with a commit file returns [`None`] even after publication.
    #[inline]
    pub fn commit_timestamp_nanoseconds(&self) -> Option<u64> {
        self.commit_timestamp_nanoseconds
    }

    /// Returns the start time of the save as a [`SystemTime`]. For the exact value in nanoseconds since the Unix epoch,
    /// use [`Self::initialization_timestamp_nanoseconds`].
    #[inline]
    pub fn initialization_time(&self) -> SystemTime {
        UNIX_EPOCH + Duration::from_nanos(self.initialization_timestamp_nanoseconds)
    }

    /// Returns the recorded commit time, if any. A checkpoint published with a commit file returns [`None`] even after
    /// publication. Use
    /// [`CheckpointDirectory::is_checkpoint_finalized`](crate::CheckpointDirectory::is_checkpoint_finalized) to check
    /// whether the checkpoint is ready to read.
    #[inline]
    pub fn commit_time(&self) -> Option<SystemTime> {
        self.commit_timestamp_nanoseconds.map(|nanoseconds| UNIX_EPOCH + Duration::from_nanos(nanoseconds))
    }

    /// Returns the [commit time](Self::commit_time) if recorded, otherwise the [start time](Self::initialization_time)
    /// of the save. Proposed or pending saves and checkpoints published with a commit file use the start time.
    #[inline]
    pub fn time(&self) -> SystemTime {
        self.commit_time().unwrap_or_else(|| self.initialization_time())
    }

    /// Returns the custom JSON value for the whole checkpoint, or [`serde_json::Value::Null`] if none was supplied.
    #[inline]
    pub fn custom_metadata(&self) -> &serde_json::Value {
        &self.custom_metadata
    }

    /// Returns the query result, discarding the path, timestamps, metrics and custom metadata.
    #[inline]
    pub fn into_metadata(self) -> M {
        self.metadata
    }
}

/// The record shared by all named values in a checkpoint.
/// [`Context::save_checkpointables`](crate::Context::save_checkpointables) writes it to
/// [`CHECKPOINT_METADATA_FILE_NAME`] after all handlers finish writing their data. The record omits the path so you can
/// move the checkpoint. A [`Checkpointer`](crate::Checkpointer) gets the step number from the directory name.
///
/// In the JSON file, `checkpointable_handlers` maps each saved name to its handler. The timestamps
/// `initialization_timestamp_nanoseconds` and `commit_timestamp_nanoseconds` count nanoseconds since the Unix epoch.
/// When a commit file marks publication, the commit timestamp is unset. An optional `generation` selects one
/// [entry directory](Self::entry_directory) for the whole checkpoint, even when a new edit replaces this record.
/// Durable saves by [`MultiTierCheckpointer`](crate::MultiTierCheckpointer) include the SHA-256 digest of `_SNAPSHOT`
/// in `snapshot_digest`. Recovery uses it to distinguish a missing inventory from an ordinary checkpoint.
///
/// A metric can be non-finite if training diverges. JSON has no numbers for these values, so the writer stores
/// them as `"NaN"`, `"Infinity"` or `"-Infinity"` and the reader converts them back to floating point.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PersistedCheckpointMetadata {
    /// Handler names keyed by checkpointable name.
    #[serde(deserialize_with = "deserialize_handlers")]
    checkpointable_handlers: BTreeMap<String, String>,

    /// Binds a durable multi-tier checkpoint to its required inventory. Ordinary saves have no inventory.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    snapshot_digest: Option<[u8; 32]>,

    /// Selects an immutable directory for a session edit. Direct saves store entries at the root.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    generation: Option<String>,

    /// Optional metrics keyed by name. [`StoredMetric`] preserves non-finite values in JSON.
    #[serde(default, serialize_with = "serialize_metrics", deserialize_with = "deserialize_metrics")]
    metrics: Option<BTreeMap<String, f64>>,

    /// Time at which saving started, in nanoseconds since the Unix epoch.
    initialization_timestamp_nanoseconds: u64,

    /// Commit time in nanoseconds since the Unix epoch. Leave this unset when a commit file signals publication.
    #[serde(default)]
    commit_timestamp_nanoseconds: Option<u64>,

    /// Free-form custom metadata.
    #[serde(default)]
    custom_metadata: serde_json::Value,
}

impl PersistedCheckpointMetadata {
    /// Creates a checkpoint record from the mapping of saved names to handler names and the start time in nanoseconds
    /// since the Unix epoch. The record starts without metrics or a commit time. Its custom metadata is
    /// [`serde_json::Value::Null`].
    #[inline]
    pub fn new(checkpointable_handlers: BTreeMap<String, String>, initialization_timestamp_nanoseconds: u64) -> Self {
        Self {
            checkpointable_handlers,
            snapshot_digest: None,
            generation: None,
            metrics: None,
            initialization_timestamp_nanoseconds,
            commit_timestamp_nanoseconds: None,
            custom_metadata: serde_json::Value::Null,
        }
    }

    /// Selects the immutable directory of a staged edit before publishing the record.
    #[inline]
    pub(crate) fn with_generation(mut self, generation: String) -> Self {
        self.generation = Some(generation);
        self
    }

    /// Attaches the named metrics to this checkpoint. [`None`] clears the metrics.
    #[inline]
    pub fn with_metrics(mut self, metrics: Option<BTreeMap<String, f64>>) -> Self {
        self.metrics = metrics;
        self
    }

    /// Records the commit time in nanoseconds since the Unix epoch. Use this for
    /// [`PublicationMode::AtomicRename`](crate::PublicationMode::AtomicRename) only. In commit file mode,
    /// a timestamp could make an interrupted save appear complete.
    #[inline]
    pub fn with_commit_timestamp_nanoseconds(mut self, commit_timestamp_nanoseconds: u64) -> Self {
        self.commit_timestamp_nanoseconds = Some(commit_timestamp_nanoseconds);
        self
    }

    /// Sets the custom JSON value for the whole checkpoint.
    #[inline]
    pub fn with_custom_metadata(mut self, custom_metadata: serde_json::Value) -> Self {
        self.custom_metadata = custom_metadata;
        self
    }

    /// Returns the map from checkpointable names to the names of the handlers that wrote them.
    #[inline]
    pub fn checkpointable_handlers(&self) -> &BTreeMap<String, String> {
        &self.checkpointable_handlers
    }

    /// Returns the digest of the required snapshot inventory, if this step belongs to a multi-tier run.
    #[inline]
    pub(crate) fn snapshot_digest(&self) -> Option<[u8; 32]> {
        self.snapshot_digest
    }

    /// Identifies the active generation for cleanup. Direct saves store entries at the root.
    #[inline]
    pub(crate) fn generation(&self) -> Option<&str> {
        self.generation.as_deref()
    }

    /// Returns the checkpoint's metrics by name, including non-finite values, or [`None`] if no metrics were recorded.
    #[inline]
    pub fn metrics(&self) -> Option<&BTreeMap<String, f64>> {
        self.metrics.as_ref()
    }

    /// Returns the recorded value of `metric`, including non-finite values, or [`None`] if the name is absent.
    #[inline]
    pub fn metric(&self, metric: &str) -> Option<f64> {
        self.metrics()?.get(metric).copied()
    }

    /// Returns the time at which saving started, in nanoseconds since the Unix epoch.
    #[inline]
    pub fn initialization_timestamp_nanoseconds(&self) -> u64 {
        self.initialization_timestamp_nanoseconds
    }

    /// Returns the recorded commit time in nanoseconds since the Unix epoch. A missing timestamp can mean that a commit
    /// file marks publication. Use
    /// [`CheckpointDirectory::is_checkpoint_finalized`](crate::CheckpointDirectory::is_checkpoint_finalized) to check
    /// both modes.
    #[inline]
    pub fn commit_timestamp_nanoseconds(&self) -> Option<u64> {
        self.commit_timestamp_nanoseconds
    }

    /// Returns the start time of the save as a [`SystemTime`]. For the exact value in nanoseconds since the Unix epoch,
    /// use [`Self::initialization_timestamp_nanoseconds`].
    #[inline]
    pub fn initialization_time(&self) -> SystemTime {
        UNIX_EPOCH + Duration::from_nanos(self.initialization_timestamp_nanoseconds)
    }

    /// Returns the recorded commit time, if any. A checkpoint published with a commit file returns [`None`] even after
    /// publication. Use
    /// [`CheckpointDirectory::is_checkpoint_finalized`](crate::CheckpointDirectory::is_checkpoint_finalized) to check
    /// whether the checkpoint is ready to read.
    #[inline]
    pub fn commit_time(&self) -> Option<SystemTime> {
        self.commit_timestamp_nanoseconds.map(|nanoseconds| UNIX_EPOCH + Duration::from_nanos(nanoseconds))
    }

    /// Returns the [commit time](Self::commit_time) if recorded, otherwise the [start time](Self::initialization_time)
    /// of the save.
    #[inline]
    pub fn time(&self) -> SystemTime {
        self.commit_time().unwrap_or_else(|| self.initialization_time())
    }

    /// Returns the checkpoint's custom JSON value. Missing custom metadata reads as [`serde_json::Value::Null`].
    #[inline]
    pub fn custom_metadata(&self) -> &serde_json::Value {
        &self.custom_metadata
    }

    /// Resolves all entries in this record relative to the checkpoint root. Read the record once and reuse the
    /// resulting directory for every entry, even if another process publishes an edit while you are reading.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::InvalidFile`] for an invalid generation identifier.
    pub fn entry_directory(&self, path: &FileSystemPath) -> Result<FileSystemPath, CheckpointError> {
        let Some(id) = &self.generation else {
            return Ok(path.clone());
        };

        if !is_generation_id(id) {
            return Err(CheckpointError::InvalidFile {
                path: path.join(CHECKPOINT_METADATA_FILE_NAME).to_string(),
                message: format!("invalid checkpoint generation `{id}`"),
            });
        }

        Ok(path.join(GENERATIONS).join(id).join("data"))
    }

    /// Sets the digest after verifying the inventory. Exclude the digest when hashing the record itself.
    #[inline]
    pub(crate) fn set_snapshot_digest(&mut self, digest: Option<[u8; 32]>) {
        self.snapshot_digest = digest;
    }

    /// Reads [`CHECKPOINT_METADATA_FILE_NAME`] from `directory` without checking whether the checkpoint is finalized.
    /// Use [`checkpointables_metadata`](crate::checkpointables_metadata) to inspect only published checkpoints.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::FileSystem`] if the file cannot be read or [`CheckpointError::InvalidFile`] if its
    /// contents cannot be decoded as checkpoint metadata.
    pub fn read(directory: &FileSystemPath) -> Result<Self, CheckpointError> {
        read_json(&directory.join(CHECKPOINT_METADATA_FILE_NAME))
    }

    /// Writes [`CHECKPOINT_METADATA_FILE_NAME`] in `directory`, replacing any previous record. The caller still needs
    /// to rename the temporary directory or write the commit file to publish a new checkpoint.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::InvalidFile`] if serialization fails or [`CheckpointError::FileSystem`] if the file
    /// cannot be written.
    pub fn write(&self, directory: &FileSystemPath) -> Result<(), CheckpointError> {
        write_json(&directory.join(CHECKPOINT_METADATA_FILE_NAME), self)
    }
}

/// Describes one parameter in a saved structure. [`ParameterizedMetadata`] records its [`ParameterPath`], [`DataType`],
/// shape and optional [placement](Self::placement) in `_METADATA` so you can inspect it without reading array data.
///
/// For example, if the first element of a tuple is a vector of two `F32` weights, this entry records the tuple index
/// `0`, the type [`DataType::F32`] and the shape `[2]`. Ryft uses the displayed path `$.0` as the array name. Pass that
/// name to [`ArrayCheckpoint::array`](crate::ArrayCheckpoint::array) to look up the
/// [`ArrayDescriptor`](crate::ArrayDescriptor) for the stored weights.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParameterMetadata {
    /// [`ParameterPath`] whose `Display` representation names the stored array (e.g., `$.layers[2].weight`).
    path: ParameterPath,

    /// Element type of the stored parameter.
    data_type: DataType,

    /// Extents of the dimensions of the stored parameter.
    shape: Vec<usize>,

    /// Logical placement at save time, when the handler can describe it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    placement: Option<Sharding>,
}

impl ParameterMetadata {
    /// Records the element type and shape of the array named by `path`. Supply the extents in dimension order.
    #[inline]
    pub fn new<S: Into<Vec<usize>>>(path: ParameterPath, data_type: DataType, shape: S) -> Self {
        Self { path, data_type, shape: shape.into(), placement: None }
    }

    /// Records how the parameter was partitioned on the source mesh. Passing [`None`] clears the placement.
    #[inline]
    pub fn with_placement(mut self, placement: Option<Sharding>) -> Self {
        self.placement = placement;
        self
    }

    /// Returns the original [`ParameterPath`] before any name mapping applied at load time.
    #[inline]
    pub fn path(&self) -> &ParameterPath {
        &self.path
    }

    /// Returns the element type saved for this parameter, before any conversion during loading.
    ///
    /// In `_METADATA`, Serde writes the [`DataType`] variant name. For example, [`DataType::F8E4M3FN`] appears as
    /// `"F8E4M3FN"` even when the safetensors header uses `"F8_E4M3"`.
    #[inline]
    pub fn data_type(&self) -> DataType {
        self.data_type
    }

    /// Returns the extent of each dimension in order. A scalar has an empty shape.
    #[inline]
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Returns the saved logical placement, or [`None`] if the checkpoint has no placement for this parameter.
    /// [`Sharding`] records the mesh axes and per-dimension partitions without device handles or physical device
    /// identifiers. Reuse the partitions on a compatible mesh or choose a new placement when loading.
    #[inline]
    pub fn placement(&self) -> Option<&Sharding> {
        self.placement.as_ref()
    }
}

/// Describes one saved structure. The JSON file [`PARAMETERIZED_METADATA_FILE_NAME`] in its directory records the array
/// format and any custom metadata for the structure. Its `parameters` array contains one [`ParameterMetadata`] entry
/// per parameter in the order they were saved.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ParameterizedMetadata {
    /// Name of the [`ArrayFormat`](crate::ArrayFormat) that stores the parameters (e.g., `safetensors`).
    format: String,

    /// Metadata in the order of [`Parameterized::named_parameters`].
    parameters: Vec<ParameterMetadata>,

    /// Paths to containers, including those with no parameters.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    container_paths: Option<Vec<ParameterPath>>,

    /// Free-form custom metadata.
    #[serde(default)]
    custom_metadata: serde_json::Value,
}

impl ParameterizedMetadata {
    /// Records the format name and the parameters in the given order. Custom metadata starts as
    /// [`serde_json::Value::Null`].
    #[inline]
    pub fn new<F: Into<String>>(format: F, parameters: Vec<ParameterMetadata>) -> Self {
        Self { format: format.into(), parameters, container_paths: None, custom_metadata: serde_json::Value::Null }
    }

    /// Records the containers in the saved structure. [`Parameterized::paths`] visits parameters in the same order as
    /// [`Parameterized::named_parameters`], so skipping those paths leaves each container exactly once.
    pub(crate) fn with_structure<P: Parameter>(self, structure: &impl Parameterized<P>) -> Self {
        let mut parameters = self.parameters.iter().peekable();
        let mut paths = structure.paths();
        paths.retain(|path| parameters.next_if(|parameter| parameter.path() == path).is_none());
        self.with_container_paths(paths)
    }

    /// Records the containers in traversal order, including those assembled from separately saved subtrees.
    pub(crate) fn with_container_paths(mut self, paths: Vec<ParameterPath>) -> Self {
        self.container_paths = (!paths.is_empty()).then_some(paths);
        self
    }

    /// Sets the custom JSON value for this structure independently of the checkpoint's custom metadata.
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

    /// Returns the parameter descriptions in the order [`Parameterized::named_parameters`] visited them when saving.
    #[inline]
    pub fn parameters(&self) -> &[ParameterMetadata] {
        &self.parameters
    }

    /// Returns the paths of the containers in traversal order, including empty containers. Returns [`None`] for a
    /// single parameter or when the checkpoint has no container information.
    ///
    /// For example, a tuple containing an empty vector and one parameter has containers `$` and `$.0` and a parameter
    /// at `$.1`. Child [segments](ryft_core::ParameterPathSegment) distinguish tuple positions, sequence indices,
    /// map keys, fields and variants. The paths alone cannot distinguish an empty vector from an empty map or
    /// recreate a custom Rust type. Use the original [parameter paths](ParameterMetadata::path) to access the values
    /// when the structure is unknown.
    #[inline]
    pub fn container_paths(&self) -> Option<&[ParameterPath]> {
        self.container_paths.as_deref()
    }

    /// Returns the custom JSON value for this structure, or [`serde_json::Value::Null`] if none was supplied.
    #[inline]
    pub fn custom_metadata(&self) -> &serde_json::Value {
        &self.custom_metadata
    }

    /// Reads [`PARAMETERIZED_METADATA_FILE_NAME`] from the physical directory of a saved structure. If you have a
    /// checkpoint path and an entry name, use [`parameterized_metadata`](crate::parameterized_metadata) to check
    /// publication and read the current generation. After an in-place edit, `state` under the checkpoint root can
    /// still contain the original values until cleanup removes it.
    ///
    /// To read a particular generation, join the entry name to [`PersistedCheckpointMetadata::entry_directory`]
    /// using the checkpoint record for that generation. Keep its files available until the read finishes.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::FileSystem`] if the file cannot be read or [`CheckpointError::InvalidFile`] if its
    /// contents cannot be decoded as parameter metadata, including an unrecognized [`DataType`] variant.
    pub fn read(directory: &FileSystemPath) -> Result<Self, CheckpointError> {
        read_json(&directory.join(PARAMETERIZED_METADATA_FILE_NAME))
    }

    /// Writes [`PARAMETERIZED_METADATA_FILE_NAME`] in `directory`, replacing any previous description of the parameter
    /// structure. The array data stays unchanged.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::InvalidFile`] if serialization fails or [`CheckpointError::FileSystem`] if the file
    /// cannot be written.
    pub fn write(&self, directory: &FileSystemPath) -> Result<(), CheckpointError> {
        write_json(&directory.join(PARAMETERIZED_METADATA_FILE_NAME), self)
    }
}

/// Stores non-finite metric values as JSON strings to distinguish a diverging loss from a missing metric. Serialization
/// borrows string literals as `&str`. Deserialization uses `String` so it can also read escaped JSON strings.
#[derive(Serialize, Deserialize)]
#[serde(untagged)]
enum StoredMetric<S> {
    /// Finite metric stored as a JSON number.
    Number(f64),

    /// Non-finite metric stored as `"NaN"`, `"Infinity"` or `"-Infinity"`.
    String(S),
}

/// Writes finite metric values as JSON numbers and non-finite values as strings.
fn serialize_metrics<S: Serializer>(metrics: &Option<BTreeMap<String, f64>>, serializer: S) -> Result<S::Ok, S::Error> {
    let Some(metrics) = metrics else {
        return serializer.serialize_none();
    };

    serializer.collect_map(metrics.iter().map(|(name, value)| {
        let value = match *value {
            value if value.is_nan() => StoredMetric::String("NaN"),
            f64::INFINITY => StoredMetric::String("Infinity"),
            f64::NEG_INFINITY => StoredMetric::String("-Infinity"),
            value => StoredMetric::Number(value),
        };
        (name, value)
    }))
}

/// Restores numeric metrics and the three non-finite values. Rejects any other string and identifies the offending
/// metric in the error.
fn deserialize_metrics<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Option<BTreeMap<String, f64>>, D::Error> {
    let Some(stored) = Option::<BTreeMap<String, StoredMetric<String>>>::deserialize(deserializer)? else {
        return Ok(None);
    };

    let mut metrics = BTreeMap::new();
    for (name, value) in stored {
        let value = match value {
            StoredMetric::Number(value) => value,
            StoredMetric::String(value) => match value.as_str() {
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

/// Validates names before any reader can resolve an entry path. Visit the original keys because collecting into a map
/// first would silently replace duplicate names.
fn deserialize_handlers<'de, D: Deserializer<'de>>(deserializer: D) -> Result<BTreeMap<String, String>, D::Error> {
    struct Handlers;

    impl<'de> Visitor<'de> for Handlers {
        type Value = BTreeMap<String, String>;

        fn expecting(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
            formatter.write_str("checkpointable names mapped to handler names")
        }

        fn visit_map<M: MapAccess<'de>>(self, mut map: M) -> Result<Self::Value, M::Error> {
            let mut names = HashSet::new();
            let mut handlers = BTreeMap::new();
            while let Some((name, handler)) = map.next_entry::<String, String>()? {
                validate_checkpointable_name(&name).map_err(M::Error::custom)?;
                if !names.insert(name.to_lowercase()) {
                    return Err(M::Error::custom(format!("duplicate checkpointable `{name}` ignoring case")));
                }
                handlers.insert(name, handler);
            }
            Ok(handlers)
        }
    }

    deserializer.deserialize_map(Handlers)
}

/// Decodes the JSON file at `path` as `T` and includes the path in any parse error.
pub(crate) fn read_json<T: DeserializeOwned>(path: &FileSystemPath) -> Result<T, CheckpointError> {
    decode_json(path, &path.read()?)
}

/// Decodes local or broadcast JSON bytes with the same file diagnostics.
pub(crate) fn decode_json<T: DeserializeOwned>(path: &FileSystemPath, bytes: &[u8]) -> Result<T, CheckpointError> {
    serde_json::from_slice(bytes)
        .map_err(|error| CheckpointError::InvalidFile { path: path.to_string(), message: error.to_string() })
}

/// Serializes `value` as pretty-printed JSON before replacing the file at `path` so a serialization failure leaves the
/// old file intact.
pub(crate) fn write_json<T: Serialize + ?Sized>(path: &FileSystemPath, value: &T) -> Result<(), CheckpointError> {
    let bytes = serde_json::to_vec_pretty(value)
        .map_err(|error| CheckpointError::InvalidFile { path: path.to_string(), message: error.to_string() })?;
    Ok(path.write(&bytes)?)
}

#[cfg(test)]
mod tests {
    use std::fs;

    use pretty_assertions::assert_eq;
    use serde_json::json;

    use ryft_core::{FileSystemError, LogicalMesh, MeshAxis, MeshAxisType};

    use super::*;

    #[test]
    fn test_checkpoint_metadata_new() {
        let persisted = PersistedCheckpointMetadata::new(BTreeMap::new(), 10)
            .with_commit_timestamp_nanoseconds(20)
            .with_custom_metadata(json!("note"));
        let metadata = CheckpointMetadata::new(FileSystemPath::local("root/1"), 3, &persisted);

        assert_eq!(metadata.path(), &FileSystemPath::local("root/1"));
        assert_eq!(metadata.metadata(), &3);
        assert_eq!(metadata.initialization_timestamp_nanoseconds(), 10);
        assert_eq!(metadata.commit_timestamp_nanoseconds(), Some(20));
        assert_eq!(metadata.custom_metadata(), &json!("note"));
        assert_eq!(metadata.into_metadata(), 3);
    }

    #[test]
    fn test_checkpoint_metadata_with_metadata() {
        let path = FileSystemPath::local("layer");
        let persisted = PersistedCheckpointMetadata::new(BTreeMap::new(), 10)
            .with_metrics(Some(BTreeMap::from([("loss".to_string(), 0.5)])))
            .with_commit_timestamp_nanoseconds(20)
            .with_custom_metadata(json!("note"));
        let metadata = CheckpointMetadata::new(path.clone(), ["weights", "bias"], &persisted);
        let count = metadata.metadata().len();
        assert_eq!(metadata.with_metadata(count), CheckpointMetadata::new(path, 2usize, &persisted));
    }

    #[test]
    fn test_checkpoint_metadata_with_metrics() {
        let metrics = BTreeMap::from([("loss".to_string(), 0.5)]);
        let metadata =
            CheckpointMetadata::pending(FileSystemPath::local("layer"), 10).with_metrics(Some(metrics.clone()));
        assert_eq!(metadata.metrics(), Some(&metrics));
        assert_eq!(metadata.with_metrics(None).metrics(), None);
    }

    #[test]
    fn test_checkpoint_metadata_with_commit_timestamp_nanoseconds() {
        let metadata = CheckpointMetadata::pending(FileSystemPath::local("layer"), 10);
        let committed = metadata.with_commit_timestamp_nanoseconds(20);
        assert_eq!(committed.initialization_timestamp_nanoseconds(), 10);
        assert_eq!(committed.commit_timestamp_nanoseconds(), Some(20));
    }

    #[test]
    fn test_checkpoint_metadata_with_custom_metadata() {
        let persisted = PersistedCheckpointMetadata::new(BTreeMap::new(), 10).with_custom_metadata(json!({"epoch": 1}));
        let metadata = CheckpointMetadata::new(FileSystemPath::local("layer"), (), &persisted);
        let updated = metadata.with_custom_metadata(json!({"epoch": 2}));
        assert_eq!(updated.custom_metadata(), &json!({"epoch": 2}));
        assert_eq!(persisted.custom_metadata(), &json!({"epoch": 1}));
    }

    #[test]
    fn test_checkpoint_metadata_metric() {
        let persisted = PersistedCheckpointMetadata::new(BTreeMap::new(), 10)
            .with_metrics(Some(BTreeMap::from([("loss".to_string(), 0.5)])));
        let metadata = CheckpointMetadata::new(FileSystemPath::local("layer"), (), &persisted);
        assert_eq!(metadata.metric("loss"), Some(0.5));
        assert_eq!(metadata.metric("accuracy"), None);
        assert_eq!(metadata.with_metrics(None).metric("loss"), None);
    }

    #[test]
    fn test_checkpoint_metadata_initialization_time() {
        let metadata = CheckpointMetadata::pending(FileSystemPath::local("layer"), 1_250_000_000);
        assert_eq!(metadata.initialization_time(), UNIX_EPOCH + Duration::from_millis(1250));
    }

    #[test]
    fn test_checkpoint_metadata_commit_time() {
        let metadata = CheckpointMetadata::pending(FileSystemPath::local("layer"), 1_000_000_000);
        assert_eq!(metadata.commit_time(), None);
        let committed = metadata.with_commit_timestamp_nanoseconds(2_500_000_000);
        assert_eq!(committed.commit_time(), Some(UNIX_EPOCH + Duration::from_millis(2500)));
    }

    #[test]
    fn test_checkpoint_metadata_time() {
        let persisted = PersistedCheckpointMetadata::new(BTreeMap::new(), 10_000_000_000);
        let metadata = CheckpointMetadata::new(FileSystemPath::local("layer"), (), &persisted);
        assert_eq!(metadata.time(), metadata.initialization_time());

        let committed = metadata.with_commit_timestamp_nanoseconds(20_000_000_000);
        assert_eq!(committed.time(), UNIX_EPOCH + Duration::from_secs(20));
    }

    #[test]
    fn test_persisted_checkpoint_metadata_new() {
        let metadata =
            PersistedCheckpointMetadata::new(BTreeMap::from([("state".to_string(), "Handler".to_string())]), 10)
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
                "checkpointable_handlers": {"state": "Handler"},
                "metrics": {"loss": 0.5},
                "initialization_timestamp_nanoseconds": 10,
                "commit_timestamp_nanoseconds": 20,
                "custom_metadata": {"epoch": 3},
            }),
        );
    }

    #[test]
    fn test_persisted_checkpoint_metadata_metric() {
        let metadata = PersistedCheckpointMetadata::new(BTreeMap::new(), 10);
        assert_eq!(metadata.metric("loss"), None);
        let metadata = metadata.with_metrics(Some(BTreeMap::from([("loss".to_string(), 0.5)])));
        assert_eq!(metadata.metric("loss"), Some(0.5));
        assert_eq!(metadata.metric("accuracy"), None);
    }

    #[test]
    fn test_persisted_checkpoint_metadata_initialization_time() {
        let metadata = PersistedCheckpointMetadata::new(BTreeMap::new(), 1_250_000_000);
        assert_eq!(metadata.initialization_time(), UNIX_EPOCH + Duration::from_millis(1250));
    }

    #[test]
    fn test_persisted_checkpoint_metadata_commit_time() {
        let metadata = PersistedCheckpointMetadata::new(BTreeMap::new(), 1_000_000_000);
        assert_eq!(metadata.commit_time(), None);
        let committed = metadata.with_commit_timestamp_nanoseconds(2_500_000_000);
        assert_eq!(committed.commit_time(), Some(UNIX_EPOCH + Duration::from_millis(2500)));
    }

    #[test]
    fn test_persisted_checkpoint_metadata_time() {
        let metadata = PersistedCheckpointMetadata::new(BTreeMap::new(), 10_000_000_000);
        assert_eq!(metadata.time(), UNIX_EPOCH + Duration::from_secs(10));
        let committed = metadata.with_commit_timestamp_nanoseconds(20_000_000_000);
        assert_eq!(committed.time(), UNIX_EPOCH + Duration::from_secs(20));
    }

    #[test]
    fn test_persisted_checkpoint_metadata_entry_directory() {
        let root = FileSystemPath::local("model");
        let record = PersistedCheckpointMetadata::new(BTreeMap::new(), 10);
        assert_eq!(record.entry_directory(&root), Ok(root.clone()));
        let id = "a".repeat(64);
        let record = record.with_generation(id.clone());
        assert_eq!(record.entry_directory(&root), Ok(root.join(GENERATIONS).join(id).join("data")));
        assert!(matches!(
            record.with_generation("../other".to_string()).entry_directory(&root),
            Err(CheckpointError::InvalidFile { path, message })
                if path == root.join(CHECKPOINT_METADATA_FILE_NAME).to_string()
                    && message == "invalid checkpoint generation `../other`",
        ));
    }

    #[test]
    fn test_persisted_checkpoint_metadata_read() {
        // Other writers may supply only the required fields.
        let temporary = tempfile::tempdir().unwrap();
        let directory = FileSystemPath::from(temporary.path());
        let path = temporary.path().join(CHECKPOINT_METADATA_FILE_NAME);
        fs::write(&path, r#"{"checkpointable_handlers": {}, "initialization_timestamp_nanoseconds": 5}"#).unwrap();
        assert_eq!(
            PersistedCheckpointMetadata::read(&directory),
            Ok(PersistedCheckpointMetadata::new(BTreeMap::new(), 5)),
        );

        // Invalid and missing files are reported with their paths.
        fs::write(&path, "{}").unwrap();
        assert!(matches!(
            PersistedCheckpointMetadata::read(&directory),
            Err(CheckpointError::InvalidFile { path: invalid, message })
                if invalid == path.display().to_string()
                    && message.starts_with("missing field `checkpointable_handlers`"),
        ));

        fs::remove_file(&path).unwrap();
        assert!(matches!(
            PersistedCheckpointMetadata::read(&directory),
            Err(CheckpointError::FileSystem(FileSystemError::Io { path: missing, .. }))
                if missing == path.display().to_string(),
        ));
    }

    #[test]
    fn test_persisted_checkpoint_metadata_read_invalid_names() {
        let root = tempfile::tempdir().unwrap();
        let directory = FileSystemPath::local(root.path());
        let path = directory.join(CHECKPOINT_METADATA_FILE_NAME);
        for entries in [r#""../other":"x""#, r#""state":"x","State":"y""#, r#""state":"x","state":"y""#] {
            let record =
                format!(r#"{{"checkpointable_handlers":{{{entries}}},"initialization_timestamp_nanoseconds":1}}"#,);
            path.write(record.as_bytes()).unwrap();
            assert!(matches!(
                PersistedCheckpointMetadata::read(&directory),
                Err(CheckpointError::InvalidFile { path: invalid, .. }) if invalid == path.to_string(),
            ));
        }
    }

    #[test]
    fn test_persisted_checkpoint_metadata_read_non_finite_metrics() {
        let temporary = tempfile::tempdir().unwrap();
        let directory = FileSystemPath::from(temporary.path());
        let path = temporary.path().join(CHECKPOINT_METADATA_FILE_NAME);

        // A diverging loss must survive the round trip without turning into a missing metric.
        let metrics = BTreeMap::from([
            ("loss".to_string(), f64::NAN),
            ("norm".to_string(), f64::INFINITY),
            ("score".to_string(), f64::NEG_INFINITY),
            ("step".to_string(), 2.0),
        ]);
        let metadata = PersistedCheckpointMetadata::new(BTreeMap::new(), 5).with_metrics(Some(metrics));
        assert_eq!(metadata.write(&directory), Ok(()));
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&fs::read_to_string(&path).unwrap()).unwrap()["metrics"],
            json!({"loss": "NaN", "norm": "Infinity", "score": "-Infinity", "step": 2.0}),
        );

        let metadata = PersistedCheckpointMetadata::read(&directory).unwrap();
        assert!(metadata.metric("loss").is_some_and(f64::is_nan));
        assert_eq!(metadata.metric("norm"), Some(f64::INFINITY));
        assert_eq!(metadata.metric("score"), Some(f64::NEG_INFINITY));
        assert_eq!(metadata.metric("step"), Some(2.0));

        // Report the decoded value even when the JSON string contains an escape.
        fs::write(
            &path,
            r#"{
                "checkpointable_handlers": {},
                "metrics": {"loss": "N\/A"},
                "initialization_timestamp_nanoseconds": 5
            }"#,
        )
        .unwrap();
        assert!(matches!(
            PersistedCheckpointMetadata::read(&directory),
            Err(CheckpointError::InvalidFile { path: invalid, message })
                if invalid == path.display().to_string()
                    && message.starts_with("metric `loss` has the invalid value `N/A`"),
        ));
    }

    #[test]
    fn test_persisted_checkpoint_metadata_write() {
        let directory = tempfile::tempdir().unwrap();
        let directory = FileSystemPath::from(directory.path());

        // A one-bit loss of precision here can change which steps a metric-based policy keeps.
        let loss = 1.0000000000000007f64;
        let metadata = PersistedCheckpointMetadata::new(BTreeMap::from([("a".to_string(), "Handler".to_string())]), 1)
            .with_metrics(Some(BTreeMap::from([("loss".to_string(), loss)])));

        assert_eq!(metadata.write(&directory), Ok(()));
        assert_eq!(PersistedCheckpointMetadata::read(&directory), Ok(metadata));
    }

    #[test]
    fn test_parameter_metadata_new() {
        let metadata =
            ParameterMetadata::new(ParameterPath::root().field("weights").index(0), DataType::F8E4M3FN, [2, 3]);
        assert_eq!(metadata.path(), &ParameterPath::root().field("weights").index(0));
        assert_eq!(metadata.data_type(), DataType::F8E4M3FN);
        assert_eq!(metadata.shape(), &[2, 3]);
        assert_eq!(metadata.placement(), None);

        // The path starts at the root and the data type uses its Rust variant name even for a safetensors array.
        let value = serde_json::to_value(&metadata).unwrap();
        assert_eq!(
            value,
            json!({ "path": [{ "Field": "weights" }, { "Index": 0 }], "data_type": "F8E4M3FN", "shape": [2, 3] }),
        );
        assert_eq!(serde_json::from_value::<ParameterMetadata>(value).unwrap(), metadata);
    }

    #[test]
    fn test_parameter_metadata_with_placement() {
        let mesh = LogicalMesh::new(vec![MeshAxis::new("data", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let placement = Sharding::along(mesh, "data", Some(1), 2).unwrap();
        let parameter = ParameterMetadata::new(ParameterPath::root(), DataType::I32, [3, 5]);
        let metadata = parameter.clone().with_placement(Some(placement.clone()));
        assert_eq!(metadata.placement(), Some(&placement));

        let mut value = serde_json::to_value(&metadata).unwrap();
        assert_eq!(value["placement"]["mesh"], json!([{"name": "data", "size": 2, "type": "Explicit"}]));
        assert_eq!(value["placement"]["dimensions"], json!(["Replicated", {"Sharded": ["data"]}]));
        assert_eq!(serde_json::from_value::<ParameterMetadata>(value.clone()).unwrap(), metadata);
        assert_eq!(metadata.with_placement(None), parameter);

        // Deserialization validates that every partition refers to an axis of the saved mesh.
        value["placement"]["dimensions"][1] = json!({"Sharded": ["missing"]});
        let error = serde_json::from_value::<ParameterMetadata>(value).unwrap_err();
        assert_eq!(error.to_string(), "unknown mesh axis name: `missing`");
    }

    #[test]
    fn test_parameterized_metadata_with_structure() {
        let parameter = ParameterMetadata::new(ParameterPath::root().tuple_index(1), DataType::U8, []);
        let structure = (vec![Vec::<u8>::new()], 7u8);
        let metadata = ParameterizedMetadata::new("raw", vec![parameter]).with_structure(&structure);
        let root = ParameterPath::root();
        let sequence = root.clone().tuple_index(0);
        let paths = [root.clone(), sequence.clone(), sequence.index(0)];
        assert_eq!(metadata.container_paths(), Some(paths.as_slice()));
        let value = serde_json::to_value(&metadata).unwrap();
        assert_eq!(value["container_paths"], json!([[], [{"TupleIndex": 0}], [{"TupleIndex": 0}, {"Index": 0}]]));
        assert_eq!(serde_json::from_value::<ParameterizedMetadata>(value).unwrap(), metadata);

        let empty = ParameterizedMetadata::new("raw", Vec::new()).with_structure(&Vec::<u8>::new());
        assert_eq!(empty.container_paths(), Some([root].as_slice()));
    }

    #[test]
    fn test_parameterized_metadata_read() {
        let temporary = tempfile::tempdir().unwrap();
        let directory = FileSystemPath::from(temporary.path());
        let path = directory.join(PARAMETERIZED_METADATA_FILE_NAME);
        path.write(br#"{"format":"raw","parameters":[]}"#).unwrap();
        assert_eq!(ParameterizedMetadata::read(&directory), Ok(ParameterizedMetadata::new("raw", Vec::new())));

        // Serde expects the variant name `Boolean` here, even for a safetensors checkpoint.
        path.write(br#"{"format":"safetensors","parameters":[{"path":[],"data_type":"BOOL","shape":[]}]}"#)
            .unwrap();
        assert!(matches!(
            ParameterizedMetadata::read(&directory),
            Err(CheckpointError::InvalidFile { path: invalid, message })
                if invalid == path.to_string() && message.starts_with("unknown variant `BOOL`"),
        ));
    }

    #[test]
    fn test_parameterized_metadata_write() {
        let directory = tempfile::tempdir().unwrap();
        let parameters = vec![
            ParameterMetadata::new(ParameterPath::root().tuple_index(0), DataType::Boolean, [2]),
            ParameterMetadata::new(ParameterPath::root().tuple_index(1), DataType::C128, []),
        ];
        let metadata = ParameterizedMetadata::new("raw", parameters.clone()).with_custom_metadata(json!("note"));
        assert_eq!(metadata.format(), "raw");
        assert_eq!(metadata.parameters(), &parameters);
        assert_eq!(metadata.custom_metadata(), &json!("note"));

        let directory = FileSystemPath::from(directory.path());
        assert_eq!(metadata.write(&directory), Ok(()));
        assert_eq!(
            read_json::<serde_json::Value>(&directory.join(PARAMETERIZED_METADATA_FILE_NAME)).unwrap(),
            json!({
                "format": "raw",
                "parameters": [
                    {"path": [{"TupleIndex": 0}], "data_type": "Boolean", "shape": [2]},
                    {"path": [{"TupleIndex": 1}], "data_type": "C128", "shape": []},
                ],
                "custom_metadata": "note",
            }),
        );
        assert_eq!(ParameterizedMetadata::read(&directory), Ok(metadata));
    }

    #[test]
    fn test_write_json_serialization_failure() {
        let temporary = tempfile::tempdir().unwrap();
        let path = FileSystemPath::from(temporary.path()).join("metadata");
        path.write(b"{}").unwrap();

        // JSON cannot represent a tuple as an object key. Keep the previous file intact.
        assert!(matches!(
            write_json(&path, &BTreeMap::from([((0, 1), true)])),
            Err(CheckpointError::InvalidFile { path: invalid, message })
                if invalid == path.to_string() && message == "key must be a string",
        ));
        assert_eq!(path.read(), Ok(b"{}".to_vec()));
    }
}
