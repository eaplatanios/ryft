//! Serialization of [`ExportedFunction`]s.
//!
//! [`ExportedFunction::serialize`] writes the envelope that the stored executables of
//! [`compilation::persistence`](crate::compilation::persistence) also use, with its own magic header, a JSON record of
//! the contract of the function, and the StableHLO portable artifact of its module. The record reuses the stable
//! encodings of logical signatures, shardings, logical meshes, and slot mappings of that module. It carries a schema
//! version and a calling convention version, both of which are 1, which this version of Ryft introduces for exported
//! functions. [`ExportedFunction::deserialize`] reads the versions before the rest of the record, so that a record of
//! another schema is reported as such rather than as malformed, and it validates everything that it reads.

// TODO(eaplatanios): Review this module.

use std::sync::Arc;

use ryft_core::{ArrayType, LogicalMesh, Sharding};
use ryft_mlir::dialects::stable_hlo::{stable_hlo_current_version, stable_hlo_minimum_version};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::compilation::CompilationError;
use crate::compilation::persistence::{
    PersistentArraySignature, PersistentBoundaryDimension, PersistentEnvelope, PersistentEnvelopeError,
    PersistentLogicalMesh, PersistentSharding, persistent_mapping,
};
use crate::compilation::programs::OutputDeviceAssignment;
use crate::{Error, MlirProgramBoundaryMapping, RuntimeRequirement, normalize_runtime_requirements};

use super::ExportError;
use super::functions::ExportedFunction;

/// Fixed header identifying the envelope of an exported function.
pub(super) const EXPORT_MAGIC: &[u8; 8] = b"RYFTEX01";

/// Schema version of the record of an exported function that this version of Ryft writes and reads.
pub(super) const EXPORT_SCHEMA_VERSION: u32 = 1;

/// Calling convention version of the modules of exported functions that this version of Ryft writes and reads. Version
/// 1 is the executable boundary of the compiled functions of a [`Session`](crate::Session), without captures (refer to
/// the [module documentation](crate::export)).
pub(super) const EXPORT_CALLING_CONVENTION_VERSION: u32 = 1;

impl ExportedFunction {
    /// Serializes this function as an envelope that consists of a magic header, the little-endian length of a JSON
    /// record of its contract, that record, and the StableHLO portable artifact of its module (refer to the
    /// [module documentation](crate::export)).
    ///
    /// # Errors
    ///
    /// Returns [`ExportError::MalformedArtifact`] when the record cannot be encoded.
    pub fn serialize(&self) -> Result<Vec<u8>, Error> {
        let record = ExportedFunctionRecord::encode(self)?;
        let record = serde_json::to_vec(&record).map_err(|error| ExportError::MalformedArtifact {
            reason: format!("failed to encode the record: {error}"),
        })?;
        Ok(PersistentEnvelope::write(EXPORT_MAGIC, record.as_slice(), self.module()))
    }

    /// Deserializes a function that [`Self::serialize`] wrote, validating everything that it reads without trusting
    /// any of it. The record must have the schema and calling convention versions of this build, its module must have
    /// the recorded size and SHA-256 digest and target a StableHLO version that this build reads, and its contract
    /// must be internally consistent. That is, the slot mapping must be the one that the logical types, the effects,
    /// and the inputs that the module does not read determine, the inputs that the module does not read must have
    /// static shapes, the effects must declare their runtime requirements, the shardings must be over the logical mesh
    /// and agree with the output types, the device count must be that of the logical mesh, the platforms must be
    /// distinct and non-empty with a platform index exactly when there are several, a module that Shardy does not
    /// partition must run on one device, and the flags of the inputs and outputs must have one entry each. The module
    /// itself is validated against this contract when it is loaded (refer to
    /// [`Session::load_exported_function`](crate::Session::load_exported_function)).
    ///
    /// # Errors
    ///
    /// Returns [`ExportError::TruncatedArtifact`] when `bytes` end before the header, the record, or the module does,
    /// [`ExportError::UnsupportedSchemaVersion`], [`ExportError::UnsupportedCallingConventionVersion`], and
    /// [`ExportError::UnsupportedStableHloVersion`] for records of other versions, and
    /// [`ExportError::MalformedArtifact`] for bytes with another magic header and for records that cannot be decoded
    /// or violate the invariants above.
    pub fn deserialize(bytes: &[u8]) -> Result<Self, Error> {
        let malformed = |reason: String| Error::from(ExportError::MalformedArtifact { reason });
        let envelope = match PersistentEnvelope::read(EXPORT_MAGIC, bytes) {
            Ok(Some(envelope)) => envelope,
            Ok(None) => return Err(malformed("the bytes do not start with the header of an exported function".into())),
            Err(PersistentEnvelopeError::MissingHeader) => {
                return Err(ExportError::TruncatedArtifact { reason: "the header is incomplete".to_string() }.into());
            }
            Err(PersistentEnvelopeError::UnrepresentableRecordLength { length }) => {
                return Err(malformed(format!("the record length {length} does not fit in `usize`")));
            }
            Err(PersistentEnvelopeError::TruncatedRecord) => {
                return Err(ExportError::TruncatedArtifact { reason: "the record is incomplete".to_string() }.into());
            }
        };
        let versions: ExportedFunctionRecordVersions = serde_json::from_slice(envelope.record())
            .map_err(|error| malformed(format!("failed to decode the record: {error}")))?;
        if versions.schema_version != EXPORT_SCHEMA_VERSION {
            return Err(ExportError::UnsupportedSchemaVersion { version: versions.schema_version }.into());
        }
        if versions.calling_convention_version != EXPORT_CALLING_CONVENTION_VERSION {
            return Err(ExportError::UnsupportedCallingConventionVersion {
                version: versions.calling_convention_version,
            }
            .into());
        }
        let record: ExportedFunctionRecord = serde_json::from_slice(envelope.record())
            .map_err(|error| malformed(format!("failed to decode the record: {error}")))?;
        record.decode(envelope.payload())
    }
}

/// Versions at the start of the record of an exported function, which deserialization reads before the rest of the
/// record, whose other fields can differ between versions.
#[derive(Deserialize)]
struct ExportedFunctionRecordVersions {
    /// Version of the record schema.
    schema_version: u32,

    /// Version of the calling convention of the module.
    calling_convention_version: u32,
}

/// Record of the contract of an exported function, stored before its module, in stable explicit encodings rather than
/// Rust enum discriminants.
#[derive(Serialize, Deserialize)]
struct ExportedFunctionRecord {
    /// Version of this record schema.
    schema_version: u32,

    /// Version of the calling convention of the module.
    calling_convention_version: u32,

    /// StableHLO version that the portable artifact of the module targets.
    stable_hlo_version: String,

    /// Size of the module in bytes.
    module_size: u64,

    /// Hexadecimal SHA-256 digest of the module.
    module_digest: String,

    /// Logical types of the public inputs and outputs with shared dimension variables.
    signature: PersistentArraySignature,

    /// Executable input slot of each logical input, or `None` for erased arrays.
    input_mapping: Vec<Option<u64>>,

    /// Whether each logical input is erased because the module never reads it, or empty when every input is read.
    unread_inputs: Vec<bool>,

    /// Executable output slot of each logical output, or `None` for erased arrays.
    output_mapping: Vec<Option<u64>>,

    /// Hidden extent inputs of the bounded dynamic input dimensions.
    input_dimensions: Vec<PersistentBoundaryDimension>,

    /// Hidden extent outputs of the bounded dynamic output dimensions.
    output_dimensions: Vec<PersistentBoundaryDimension>,

    /// Whether the module takes and returns an ordered I/O token after its array and extent slots.
    ordered_io: bool,

    /// Whether every ordered I/O occurrence is `DeviceOrderedIo`, permitting execution on several devices.
    device_ordered_io: bool,

    /// Whether completion includes unordered I/O without a boundary slot.
    unordered_io: bool,

    /// Whether the module requires the host runtime assertion handler.
    requires_assertion_handler: bool,

    /// Canonical runtime contracts that executions of the module need.
    runtime_requirements: Vec<RuntimeRequirement>,

    /// Platforms that the module was lowered for, in the order that the platform index selects them.
    platforms: Vec<String>,

    /// Whether the module takes the index of its platform as its last input.
    platform_index: bool,

    /// Logical mesh over which the shardings are expressed.
    mesh: PersistentLogicalMesh,

    /// Number of devices that the module runs on.
    device_count: u64,

    /// Sharding with which the module receives each array input, in executable order.
    expected_input_shardings: Vec<PersistentSharding>,

    /// Placement of each logical output over all mesh axes.
    output_shardings: Vec<PersistentSharding>,

    /// Whether the compiler chooses the placement of each logical output over auto mesh axes.
    open_outputs: Vec<bool>,

    /// Whether executions commit each logical output whatever the commitment of their inputs.
    committed_outputs: Vec<bool>,

    /// How an invocation assigns the devices of its outputs.
    output_device_assignment: OutputDeviceAssignment,

    /// Whether Shardy partitions the module.
    shardy_partitioner: bool,

    /// Default donation flag of each public input.
    donation_flags: Vec<bool>,

    /// Whether the donation of each public input cannot be used, or empty when no public input is donated.
    unusable_donations: Vec<bool>,
}

impl ExportedFunctionRecord {
    /// Encodes the contract of `function` and the size and digest of its module.
    fn encode(function: &ExportedFunction) -> Result<Self, Error> {
        let boundary_mapping = function.boundary_mapping();
        let rewrap = |error: Error| match error {
            Error::Compilation(CompilationError::InvalidPersistentExecutable { reason }) => {
                ExportError::MalformedArtifact { reason }.into()
            }
            error => error,
        };
        Ok(Self {
            schema_version: EXPORT_SCHEMA_VERSION,
            calling_convention_version: EXPORT_CALLING_CONVENTION_VERSION,
            stable_hlo_version: function.stable_hlo_version().to_string(),
            module_size: function.module().len() as u64,
            module_digest: hex::encode(Sha256::digest(function.module())),
            signature: PersistentArraySignature::encode(function.input_types(), function.output_types()),
            input_mapping: persistent_mapping(boundary_mapping.input_mapping()).map_err(rewrap)?,
            unread_inputs: boundary_mapping.unread_inputs().to_vec(),
            output_mapping: persistent_mapping(boundary_mapping.output_mapping()).map_err(rewrap)?,
            input_dimensions: PersistentBoundaryDimension::from_input_dimensions(boundary_mapping),
            output_dimensions: PersistentBoundaryDimension::from_output_dimensions(boundary_mapping),
            ordered_io: boundary_mapping.has_ordered_io(),
            device_ordered_io: boundary_mapping.has_device_ordered_io(),
            unordered_io: boundary_mapping.has_unordered_io(),
            requires_assertion_handler: boundary_mapping.requires_assertion_handler(),
            runtime_requirements: function.runtime_requirements().to_vec(),
            platforms: function.platforms().to_vec(),
            platform_index: boundary_mapping.platform_index_input_index().is_some(),
            mesh: PersistentLogicalMesh::from(function.mesh()),
            device_count: function.device_count() as u64,
            expected_input_shardings: function
                .expected_input_shardings()
                .iter()
                .map(PersistentSharding::from)
                .collect(),
            output_shardings: function.output_shardings().iter().map(PersistentSharding::from).collect(),
            open_outputs: function.open_outputs().to_vec(),
            committed_outputs: function.committed_outputs().to_vec(),
            output_device_assignment: function.output_device_assignment(),
            shardy_partitioner: function.shardy_partitioner(),
            donation_flags: function.donation_flags().to_vec(),
            unusable_donations: function.unusable_donations().to_vec(),
        })
    }

    /// Decodes this record and `module` into an exported function after validating them (refer to
    /// [`ExportedFunction::deserialize`] for what is validated).
    fn decode(self, module: &[u8]) -> Result<ExportedFunction, Error> {
        let malformed = |reason: String| Error::from(ExportError::MalformedArtifact { reason });
        let rewrap = |error: Error| match error {
            Error::Compilation(CompilationError::InvalidPersistentExecutable { reason }) => malformed(reason),
            error => error,
        };

        // The module must be the one that the record describes, for a StableHLO version that this build reads.
        let module_size = usize::try_from(self.module_size)
            .map_err(|_| malformed(format!("the module size {} does not fit in `usize`", self.module_size)))?;
        if module.len() < module_size {
            return Err(ExportError::TruncatedArtifact {
                reason: format!("the module has {} of its {module_size} bytes", module.len()),
            }
            .into());
        }
        if module.len() > module_size {
            return Err(malformed(format!("the module has {} bytes instead of {module_size}", module.len())));
        }
        if hex::encode(Sha256::digest(module)) != self.module_digest {
            return Err(malformed("the module does not have the recorded digest".to_string()));
        }
        let minimum = stable_hlo_minimum_version()?;
        let current = stable_hlo_current_version()?;
        let parse_version = |version: &str| {
            let components = version.split('.').map(str::parse::<u64>).collect::<Result<Vec<_>, _>>();
            match components.as_deref() {
                Ok([major, minor, patch]) => Some((*major, *minor, *patch)),
                _ => None,
            }
        };
        let version = parse_version(&self.stable_hlo_version)
            .ok_or_else(|| malformed(format!("`{}` is not a StableHLO version", self.stable_hlo_version)))?;
        if parse_version(&minimum).is_none_or(|minimum| version < minimum)
            || parse_version(&current).is_none_or(|current| version > current)
        {
            return Err(ExportError::UnsupportedStableHloVersion {
                version: self.stable_hlo_version,
                minimum,
                current,
            }
            .into());
        }

        // The platforms select the platform index, which the module takes exactly when there are several of them.
        if self.platforms.is_empty() {
            return Err(malformed("the record lists no platform".to_string()));
        }
        for (index, platform) in self.platforms.iter().enumerate() {
            if platform.is_empty() || self.platforms[..index].contains(platform) {
                return Err(malformed(format!("the platform `{platform}` is empty or listed more than once")));
            }
        }
        if self.platform_index != (self.platforms.len() > 1) {
            return Err(malformed("the module takes a platform index exactly when it has several platforms".into()));
        }

        // The device count is that of the logical mesh, and a module that Shardy does not partition runs as one
        // replica, which this version admits on one device only.
        let mesh = LogicalMesh::try_from(self.mesh).map_err(rewrap)?;
        let device_count = usize::try_from(self.device_count)
            .map_err(|_| malformed(format!("the device count {} does not fit in `usize`", self.device_count)))?;
        if device_count != mesh.device_count() {
            return Err(malformed(format!(
                "the device count {device_count} is not the device count {} of the logical mesh `{mesh}`",
                mesh.device_count(),
            )));
        }
        if !self.shardy_partitioner && device_count > 1 {
            return Err(ExportError::UnsupportedDynamicMultiDevice { device_count }.into());
        }

        // Effects declare the runtime extensions that they need.
        let runtime_requirements = normalize_runtime_requirements(self.runtime_requirements)
            .map_err(|error| malformed(format!("invalid runtime requirements: {error}")))?;
        if self.device_ordered_io && !self.ordered_io {
            return Err(malformed("device-ordered I/O requires an ordered boundary slot".to_string()));
        }
        for (required, identifier) in
            [(self.requires_assertion_handler, "ryft.assert"), (self.ordered_io, "ryft.ordered-io")]
        {
            if required && !runtime_requirements.contains(&RuntimeRequirement::builtin(identifier)) {
                return Err(malformed(format!("effects require runtime extension `{identifier}` with ABI version 1")));
            }
        }

        // The slot mapping is the one that the logical types, the inputs that the module does not read, and the
        // effects determine, and each unread input has a static shape (refer to
        // `MlirProgramBoundaryMapping::with_unread_inputs`). A module that Shardy partitions has no dynamic shapes.
        let (input_types, output_types) = self.signature.decode().map_err(rewrap)?;
        let unread_inputs = self.unread_inputs;
        if !unread_inputs.is_empty()
            && (unread_inputs.len() != input_types.len()
                || unread_inputs
                    .iter()
                    .zip(&input_types)
                    .any(|(is_unread, r#type)| *is_unread && r#type.static_shape().is_none()))
        {
            return Err(malformed("the unread inputs do not match the logical inputs".to_string()));
        }
        let boundary_mapping = MlirProgramBoundaryMapping::new(input_types.as_slice(), output_types.as_slice())
            .with_unread_inputs(&unread_inputs)
            .with_effects(self.ordered_io, self.unordered_io, self.requires_assertion_handler, self.device_ordered_io);
        let boundary_mapping =
            if self.platform_index { boundary_mapping.with_platform_index() } else { boundary_mapping };
        if persistent_mapping(boundary_mapping.input_mapping()).map_err(rewrap)? != self.input_mapping
            || persistent_mapping(boundary_mapping.output_mapping()).map_err(rewrap)? != self.output_mapping
            || PersistentBoundaryDimension::from_input_dimensions(&boundary_mapping) != self.input_dimensions
            || PersistentBoundaryDimension::from_output_dimensions(&boundary_mapping) != self.output_dimensions
        {
            return Err(malformed("the slot mapping does not match the logical input and output types".to_string()));
        }
        if self.shardy_partitioner
            && (!boundary_mapping.input_dimensions().is_empty() || !boundary_mapping.output_dimensions().is_empty())
        {
            return Err(malformed("a module that Shardy partitions cannot have dynamic shapes".to_string()));
        }

        // Shardings are over the logical mesh, one per array input and one per logical output, and the output types
        // record the placements of the outputs without their auto mesh axes.
        let decode_shardings = |shardings: Vec<PersistentSharding>| {
            shardings.into_iter().map(Sharding::try_from).collect::<Result<Vec<_>, _>>().map_err(rewrap)
        };
        let expected_input_shardings = decode_shardings(self.expected_input_shardings)?;
        let output_shardings = decode_shardings(self.output_shardings)?;
        if input_types
            .iter()
            .chain(&output_types)
            .filter_map(ArrayType::sharding)
            .chain(&expected_input_shardings)
            .chain(&output_shardings)
            .any(|sharding| !sharding.mesh().has_same_topology(&mesh))
        {
            return Err(malformed(format!("a sharding is not over the logical mesh `{mesh}`")));
        }
        if expected_input_shardings.len() != boundary_mapping.input_array_count() {
            return Err(malformed("the input shardings do not match the array inputs of the module".to_string()));
        }
        if output_shardings.len() != output_types.len()
            || output_types.iter().zip(&output_shardings).any(|(output_type, sharding)| {
                output_type.sharding().is_some_and(|type_sharding| *type_sharding != sharding.without_auto_axes())
            })
        {
            return Err(malformed("the output shardings do not match the output types".to_string()));
        }

        // Flags have one entry per input or output.
        if self.open_outputs.len() != output_types.len() || self.committed_outputs.len() != output_types.len() {
            return Err(malformed("the output flags do not match the output count".to_string()));
        }
        if self.donation_flags.len() != input_types.len()
            || !self.unusable_donations.is_empty() && self.unusable_donations.len() != input_types.len()
        {
            return Err(malformed("the donation flags do not match the input count".to_string()));
        }

        Ok(ExportedFunction::new(
            input_types,
            output_types,
            boundary_mapping,
            runtime_requirements,
            self.platforms,
            mesh,
            device_count,
            expected_input_shardings,
            output_shardings,
            self.open_outputs,
            self.committed_outputs,
            self.output_device_assignment,
            self.shardy_partitioner,
            self.donation_flags,
            self.unusable_donations,
            self.stable_hlo_version,
            Arc::from(module),
        ))
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;
    use ryft_core::{DataType, Dimension, Shape, ShardingDimension, Sin};
    use serde_json::Value as JsonValue;

    use crate::export::tests::sine_function;
    use crate::sessions::tests::domain_mesh;
    use crate::tests::cpu_client;
    use crate::{ExportOptions, Options, Session};

    use super::*;

    /// Returns `bytes`, an envelope of an exported function, with its record edited by `edit`.
    fn with_record(bytes: &[u8], edit: impl FnOnce(&mut JsonValue)) -> Vec<u8> {
        let envelope = PersistentEnvelope::read(EXPORT_MAGIC, bytes).unwrap().unwrap();
        let mut record = serde_json::from_slice::<JsonValue>(envelope.record()).unwrap();
        edit(&mut record);
        PersistentEnvelope::write(EXPORT_MAGIC, &serde_json::to_vec(&record).unwrap(), envelope.payload())
    }

    /// Returns `bytes`, an envelope of an exported function, with `module` in place of its module and with the module
    /// size and digest of its record updated, so that only loading can tell that the module does not fit the record.
    fn with_module(bytes: &[u8], module: &[u8]) -> Vec<u8> {
        let bytes = with_record(bytes, |record| {
            record["module_size"] = JsonValue::from(module.len());
            record["module_digest"] = JsonValue::from(hex::encode(Sha256::digest(module)));
        });
        let envelope = PersistentEnvelope::read(EXPORT_MAGIC, &bytes).unwrap().unwrap();
        PersistentEnvelope::write(EXPORT_MAGIC, envelope.record(), module)
    }

    /// Returns the module of `bytes`, an envelope of an exported function.
    fn module_of(bytes: &[u8]) -> Vec<u8> {
        PersistentEnvelope::read(EXPORT_MAGIC, bytes).unwrap().unwrap().payload().to_vec()
    }

    #[test]
    fn test_exported_function_serialize() {
        let (session, staged) = sine_function();
        let exported = session.export_staged_function(&staged, &ExportOptions::new()).unwrap();
        let bytes = exported.serialize().unwrap();

        // The envelope starts with the magic header of exported functions, and its record states both versions and
        // describes the module that follows it, which is MLIR bytecode.
        assert_eq!(&bytes[..8], b"RYFTEX01");
        let envelope = PersistentEnvelope::read(EXPORT_MAGIC, &bytes).unwrap().unwrap();
        let record = serde_json::from_slice::<JsonValue>(envelope.record()).unwrap();
        assert_eq!(record["schema_version"], JsonValue::from(1));
        assert_eq!(record["calling_convention_version"], JsonValue::from(1));
        assert_eq!(record["platforms"], JsonValue::from(vec!["cpu"]));
        assert_eq!(record["module_size"], JsonValue::from(envelope.payload().len()));
        assert_eq!(&envelope.payload()[..4], b"ML\xefR");
    }

    #[test]
    fn test_exported_function_deserialize() {
        let (session, staged) = sine_function();
        let exported = session.export_staged_function(&staged, &ExportOptions::new()).unwrap();
        let bytes = exported.serialize().unwrap();
        let deserialized = ExportedFunction::deserialize(&bytes).unwrap();
        assert_eq!(deserialized.input_types(), exported.input_types());
        assert_eq!(deserialized.output_types(), exported.output_types());
        assert_eq!(deserialized.platforms(), exported.platforms());
        assert_eq!(deserialized.mesh(), exported.mesh());
        assert_eq!(deserialized.device_count(), exported.device_count());
        assert_eq!(deserialized.input_shardings(), exported.input_shardings());
        assert_eq!(deserialized.output_shardings(), exported.output_shardings());
        assert_eq!(deserialized.donation_flags(), exported.donation_flags());
        assert_eq!(deserialized.runtime_requirements(), exported.runtime_requirements());
        assert_eq!(deserialized.stable_hlo_version(), exported.stable_hlo_version());
        assert_eq!(deserialized.to_stable_hlo().unwrap(), exported.to_stable_hlo().unwrap());
        assert_eq!(deserialized.serialize().unwrap(), bytes);
    }

    #[test]
    fn test_exported_function_deserialize_rejects_malformed_envelopes() {
        let (session, staged) = sine_function();
        let bytes = session.export_staged_function(&staged, &ExportOptions::new()).unwrap().serialize().unwrap();
        let module_size = module_of(&bytes).len();
        let malformed = |bytes: &[u8]| match ExportedFunction::deserialize(bytes) {
            Err(Error::Export(ExportError::MalformedArtifact { reason })) => reason,
            result => panic!("unexpected deserialization result `{result:?}`"),
        };
        let truncated = |bytes: &[u8]| match ExportedFunction::deserialize(bytes) {
            Err(Error::Export(ExportError::TruncatedArtifact { reason })) => reason,
            result => panic!("unexpected deserialization result `{result:?}`"),
        };

        // Envelopes of other formats are malformed, and envelopes that end early are truncated.
        let mut other_magic = bytes.clone();
        other_magic[..8].copy_from_slice(b"RYFTXL01");
        assert_eq!(malformed(&other_magic), "the bytes do not start with the header of an exported function");
        assert_eq!(truncated(&bytes[..12]), "the header is incomplete");
        assert_eq!(truncated(&bytes[..24]), "the record is incomplete");
        assert_eq!(
            truncated(&bytes[..bytes.len() - 1]),
            format!("the module has {} of its {module_size} bytes", module_size - 1),
        );

        // Modules with extra bytes or other contents than the recorded ones and records that do not decode are
        // malformed.
        let mut extended = bytes.clone();
        extended.push(0);
        assert_eq!(malformed(&extended), format!("the module has {} bytes instead of {module_size}", module_size + 1));
        let mut corrupted = bytes.clone();
        *corrupted.last_mut().unwrap() ^= 1;
        assert_eq!(malformed(&corrupted), "the module does not have the recorded digest");
        let record = PersistentEnvelope::write(EXPORT_MAGIC, b"{\"schema_version\":1}", &module_of(&bytes));
        assert!(malformed(&record).starts_with("failed to decode the record: "));
    }

    #[test]
    fn test_exported_function_deserialize_rejects_other_versions() {
        let (session, staged) = sine_function();
        let bytes = session.export_staged_function(&staged, &ExportOptions::new()).unwrap().serialize().unwrap();
        assert_eq!(
            ExportedFunction::deserialize(&with_record(&bytes, |record| record["schema_version"] = 2.into()))
                .map(|_| ()),
            Err(Error::Export(ExportError::UnsupportedSchemaVersion { version: 2 })),
        );
        assert_eq!(
            ExportedFunction::deserialize(&with_record(&bytes, |record| {
                record["calling_convention_version"] = 2.into();
            }))
            .map(|_| ()),
            Err(Error::Export(ExportError::UnsupportedCallingConventionVersion { version: 2 })),
        );
        assert_eq!(
            ExportedFunction::deserialize(&with_record(&bytes, |record| {
                record["stable_hlo_version"] = "999.0.0".into();
            }))
            .map(|_| ()),
            Err(Error::Export(ExportError::UnsupportedStableHloVersion {
                version: "999.0.0".to_string(),
                minimum: stable_hlo_minimum_version().unwrap(),
                current: stable_hlo_current_version().unwrap(),
            })),
        );
        assert_eq!(
            ExportedFunction::deserialize(&with_record(&bytes, |record| record["stable_hlo_version"] = "1.2".into()))
                .map(|_| ()),
            Err(Error::Export(ExportError::MalformedArtifact {
                reason: "`1.2` is not a StableHLO version".to_string(),
            })),
        );
    }

    #[test]
    fn test_exported_function_deserialize_rejects_inconsistent_contracts() {
        let (session, staged) = sine_function();
        let exported = session.export_staged_function(&staged, &ExportOptions::new()).unwrap();
        let bytes = exported.serialize().unwrap();
        let reason = |edit: fn(&mut JsonValue)| match ExportedFunction::deserialize(&with_record(&bytes, edit)) {
            Err(Error::Export(ExportError::MalformedArtifact { reason })) => reason,
            result => panic!("unexpected deserialization result `{result:?}`"),
        };
        assert_eq!(
            reason(|record| record["platforms"] = JsonValue::from(vec!["cpu", "cpu"])),
            "the platform `cpu` is empty or listed more than once",
        );
        assert_eq!(
            reason(|record| record["platform_index"] = true.into()),
            "the module takes a platform index exactly when it has several platforms",
        );
        assert_eq!(
            reason(|record| record["device_count"] = 2.into()),
            format!("the device count 2 is not the device count 1 of the logical mesh `{}`", exported.mesh()),
        );
        assert_eq!(
            reason(|record| record["output_mapping"] = JsonValue::from(vec![JsonValue::Null])),
            "the slot mapping does not match the logical input and output types",
        );
        assert_eq!(
            reason(|record| record["ordered_io"] = true.into()),
            "effects require runtime extension `ryft.ordered-io` with ABI version 1",
        );
        assert_eq!(
            reason(|record| record["donation_flags"] = JsonValue::from(Vec::<bool>::new())),
            "the donation flags do not match the input count",
        );
        assert_eq!(
            reason(|record| record["open_outputs"] = JsonValue::from(Vec::<bool>::new())),
            "the output flags do not match the output count",
        );
    }

    #[test]
    fn test_exported_function_deserialize_leaves_module_validation_to_loading() {
        let (session, staged) = sine_function();
        let mesh = domain_mesh(session.client(), "x", 1);
        let bytes = session.export_staged_function(&staged, &ExportOptions::new()).unwrap().serialize().unwrap();
        let load = |bytes: &[u8]| match session
            .load_exported_function(&ExportedFunction::deserialize(bytes).unwrap(), &mesh)
        {
            Err(Error::Export(ExportError::MalformedArtifact { reason })) => reason,
            result => panic!("unexpected load result `{:?}`", result.map(|_| ())),
        };

        // A module that is not a portable artifact, or that has no entry function, is rejected before compilation.
        assert!(load(&with_module(&bytes, b"garbage")).starts_with("the module cannot be deserialized: "));
        assert_eq!(load(&with_module(&bytes, b"")), "the module has no entry function `main`");

        // So is the module of another function, whose entry function has other types than the contract describes.
        let input_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(8)]));
        let other = crate::stage::<_, ArrayType, ArrayType>(
            |input| input.sin().unwrap(),
            input_type,
            Options::new(mesh.clone()),
        )
        .unwrap();
        let other = session.export_staged_function(&other, &ExportOptions::new()).unwrap().serialize().unwrap();
        assert_eq!(
            load(&with_module(&bytes, &module_of(&other))),
            "the entry function `main` has the type `(tensor<8xf32>) -> (tensor<8xf32>)`, but the contract describes \
             `(tensor<4xf32>) -> (tensor<4xf32>)`",
        );
    }

    #[test]
    fn test_exported_function_deserialize_leaves_boundary_sharding_validation_to_loading() {
        // The module of a function whose inputs and outputs are replicated has the types of the module of the same
        // function with sharded inputs and outputs, but not its boundary shardings.
        let client = cpu_client(4);
        let mesh = domain_mesh(client, "x", 4);
        let session = Session::builder().client(client).build().unwrap();
        let sharding = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let input_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(8)]));
        let export = |options: Options| {
            let staged =
                crate::stage::<_, ArrayType, ArrayType>(|input| input.sin().unwrap(), input_type.clone(), options)
                    .unwrap();
            session.export_staged_function(&staged, &ExportOptions::new()).unwrap().serialize().unwrap()
        };
        let sharded = export(
            Options::new(mesh.clone())
                .with_input_shardings(vec![sharding.clone()])
                .with_output_shardings(vec![sharding]),
        );
        let replicated = export(Options::new(mesh.clone()));
        let exported = ExportedFunction::deserialize(&with_module(&sharded, &module_of(&replicated))).unwrap();
        assert_eq!(
            session.load_exported_function(&exported, &mesh).map(|_| ()),
            Err(Error::Export(ExportError::MalformedArtifact {
                reason: "the sharding of argument 0 of the entry function `main` does not match the contract"
                    .to_string(),
            })),
        );
    }
}
