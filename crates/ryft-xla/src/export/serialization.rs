//! Serialization of [`ExportedFunction`]s. [`ExportedFunction::serialize`] writes the envelope that the stored
//! executables of [`compilation::persistence`](crate::compilation::persistence) also use, with its own magic header,
//! a JSON record of the contract of the function, and the StableHLO portable artifact of its module. The record reuses
//! the stable encodings of logical signatures, shardings, logical meshes, and slot mappings of that module. It carries
//! a schema version and a calling convention version, both of which are 1, which this version of Ryft introduces for
//! exported functions. [`ExportedFunction::deserialize`] reads the versions before the rest of the record, so that a
//! record of another schema is reported as such rather than as malformed, and it validates everything that it reads.

use std::borrow::Cow;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use ryft_core::{Array as CoreArray, ArrayType, DifferentiableType, LogicalMesh, Sharding, Type as CoreType};
use ryft_mlir::dialects::stable_hlo::{stable_hlo_current_version, stable_hlo_minimum_version};

use crate::compilation::persistence::{
    PersistentArraySignature, PersistentEnvelope, PersistentEnvelopeError, decode_automatic_layouts, persistent_mapping,
};
use crate::compilation::programs::OutputDeviceAssignment;
use crate::compilation::{BoundarySide, CompilationError};
use crate::export::ExportError;
use crate::export::functions::{ExportedFunction, StructurePaths};
use crate::{
    ArrayTypeExtension, BoundaryMapping, Error, HostConstant, ORDERED_IO_RUNTIME_IDENTIFIER, RuntimeRequirement,
    normalize_runtime_requirements,
};

/// Fixed header identifying the envelope of an exported function.
pub(super) const EXPORT_MAGIC: &[u8; 8] = b"RYFTEX01";

/// Schema version of the record of an exported function that this version of Ryft writes and reads.
pub(super) const EXPORT_SCHEMA_VERSION: u32 = 1;

/// Calling convention version of the modules of exported functions that this version of Ryft writes and reads. Version
/// 1 is the executable boundary of the compiled functions of a [`Session`](crate::Session), without captures.
pub(super) const EXPORT_CALLING_CONVENTION_VERSION: u32 = 1;

impl ExportedFunction {
    /// Serializes this function as an envelope that consists of a magic header, the little-endian length of a JSON
    /// record of its contract, that record, and a payload that consists of the StableHLO portable artifact of its
    /// module followed by the dense row-major bytes of each of its hidden inputs and by the serialization of its
    /// Vector-Jacobian Product (VJP), if it has one.
    ///
    /// # Errors
    ///
    /// Returns [`ExportError::EncodingFailed`] when the record cannot be encoded.
    pub fn serialize(&self) -> Result<Vec<u8>, Error> {
        let vjp = self.vjp().map(Self::serialize).transpose()?;
        let record = ExportedFunctionRecord::encode(self, vjp.as_deref())?;
        let record = serde_json::to_vec(&record).map_err(|error| ExportError::EncodingFailed {
            reason: format!("the record cannot be encoded: {error}"),
        })?;

        let mut payload = self.module().to_vec();
        for input in self.hidden_inputs() {
            payload.extend_from_slice(input.array().storage_bytes());
        }
        payload.extend_from_slice(vjp.as_deref().unwrap_or_default());

        Ok(PersistentEnvelope::write(EXPORT_MAGIC, record.as_slice(), payload.as_slice()))
    }

    /// Deserializes a function that [`Self::serialize`] wrote, validating everything that it reads without trusting any
    /// of it. The record must have the schema and calling convention versions of this build, its module must have the
    /// recorded size and SHA-256 digest and target a StableHLO version that this build reads, the bytes of each hidden
    /// input must follow the module and the previous hidden input, with the recorded size and digest, the serialization
    /// of the Vector-Jacobian Product (VJP), if any, must follow them with the recorded size and digest, nothing may
    /// follow the last of these sections, and its contract must be internally consistent. That is, the slot mapping
    /// must be the one that the logical types, the effects, and the inputs that the module does not read determine,
    /// the inputs that the module does not read must have static shapes, the effects must declare their runtime
    /// requirements, the shardings must be over the logical mesh with its axis types and agree with the types, the
    /// device count must be that of the logical mesh, the platforms must be distinct and non-empty with a platform
    /// index exactly when there are several, a module that Shardy does not partition must run on one device, each
    /// hidden input must have a static type whose dense size is the size of its bytes and which those bytes encode
    /// valid elements of, the structure paths must describe the public inputs and outputs, and the flags of the public
    /// inputs and outputs must have one entry each, so that no hidden input is donated. The VJP is deserialized in the
    /// same way, and it must have the platforms and the logical mesh of the function, take values with the data types
    /// and shapes of the public inputs followed by the cotangents of the outputs, and return values with those of the
    /// cotangents of the public inputs. The module itself is validated against this contract when it is loaded.
    ///
    /// # Errors
    ///
    /// Returns [`ExportError::TruncatedArtifact`] when `bytes` end before the header,
    /// the record, the module, a hidden input, or the VJP does, [`ExportError::UnsupportedSchemaVersion`],
    /// [`ExportError::UnsupportedCallingConventionVersion`], and [`ExportError::UnsupportedStableHloVersion`] for
    /// records of other versions, and [`ExportError::MalformedArtifact`] for bytes with another magic header and for
    /// records that cannot be decoded or violate the invariants above.
    pub fn deserialize(bytes: &[u8]) -> Result<Self, Error> {
        let envelope = match PersistentEnvelope::read(EXPORT_MAGIC, bytes) {
            Ok(Some(envelope)) => envelope,
            Ok(None) => {
                return Err(ExportError::MalformedArtifact {
                    reason: "the bytes do not start with the header of an exported function".to_string(),
                }
                .into());
            }
            Err(PersistentEnvelopeError::MissingHeader) => {
                return Err(ExportError::TruncatedArtifact { reason: "the header is incomplete".to_string() }.into());
            }
            Err(PersistentEnvelopeError::UnrepresentableRecordLength { length }) => {
                return Err(ExportError::MalformedArtifact {
                    reason: format!("the record length {length} does not fit in `usize`"),
                }
                .into());
            }
            Err(PersistentEnvelopeError::TruncatedRecord) => {
                return Err(ExportError::TruncatedArtifact { reason: "the record is incomplete".to_string() }.into());
            }
        };

        let versions: ExportedFunctionRecordVersions = serde_json::from_slice(envelope.record()).map_err(|error| {
            ExportError::MalformedArtifact { reason: format!("failed to decode the record: {error}") }
        })?;

        if versions.schema_version != EXPORT_SCHEMA_VERSION {
            return Err(ExportError::UnsupportedSchemaVersion { version: versions.schema_version }.into());
        }

        if versions.calling_convention_version != EXPORT_CALLING_CONVENTION_VERSION {
            return Err(ExportError::UnsupportedCallingConventionVersion {
                version: versions.calling_convention_version,
            }
            .into());
        }

        let record: ExportedFunctionRecord = serde_json::from_slice(envelope.record()).map_err(|error| {
            ExportError::MalformedArtifact { reason: format!("failed to decode the record: {error}") }
        })?;

        record.decode(envelope.payload())
    }

    /// Returns the SHA-256 digest of the JSON record of this function, which identifies the function, because the
    /// record holds the digests of its module and of its hidden inputs together with its contract.
    ///
    /// # Errors
    ///
    /// Returns [`ExportError::EncodingFailed`] when the record cannot be encoded.
    pub(crate) fn record_digest(&self) -> Result<[u8; 32], Error> {
        let vjp = self.vjp().map(Self::serialize).transpose()?;
        let record = ExportedFunctionRecord::encode(self, vjp.as_deref())?;
        let record = serde_json::to_vec(&record).map_err(|error| ExportError::EncodingFailed {
            reason: format!("the record cannot be encoded: {error}"),
        })?;
        Ok(Sha256::digest(record).into())
    }
}

/// Versions of the record of an exported function, which deserialization reads before the rest of the record, whose
/// other fields can differ between versions.
#[derive(Serialize, Deserialize)]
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
    /// Versions that govern how the rest of this record is read, stored as fields of the record itself so that
    /// [`ExportedFunctionRecordVersions`] can be decoded from the same JSON object on its own.
    #[serde(flatten)]
    versions: ExportedFunctionRecordVersions,

    /// StableHLO version that the portable artifact of the module targets.
    stable_hlo_version: String,

    /// Size of the module in bytes.
    module_size: u64,

    /// Hexadecimal SHA-256 digest of the module.
    module_digest: String,

    /// Logical types of all inputs, with the hidden inputs first, and of the public outputs, with shared dimension
    /// variables.
    signature: PersistentArraySignature,

    /// Node and leaf paths of the parameter structure of the public inputs.
    input_structure: StructurePaths,

    /// Node and leaf paths of the parameter structure of the public outputs.
    output_structure: StructurePaths,

    /// Placement and location in the payload of each hidden input, whose bytes follow the module.
    hidden_inputs: Vec<PersistentHiddenInput>,

    /// Executable input slot of each logical input, or `None` for erased arrays.
    input_mapping: Vec<Option<u64>>,

    /// Executable output slot of each logical output, or `None` for erased arrays.
    output_mapping: Vec<Option<u64>>,

    /// Whether each logical input is erased because the module never reads it, or empty when every input is read.
    unread_inputs: Vec<bool>,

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
    mesh: LogicalMesh,

    /// Number of devices that the module runs on.
    device_count: u64,

    /// Sharding with which the module receives each array input, in executable order.
    executable_input_shardings: Vec<Sharding>,

    /// Placement of each logical output over all mesh axes.
    output_shardings: Vec<Sharding>,

    /// Public inputs whose physical layout the compiler chooses, or empty when none is requested.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    automatic_input_layouts: Vec<bool>,

    /// Public outputs whose physical layout the compiler chooses, or empty when none is requested.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    automatic_output_layouts: Vec<bool>,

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

    /// Location in the payload of the serialized exported function that computes the vector-Jacobian product of the
    /// function, whose bytes follow the hidden inputs, if the function was exported with a positive VJP order.
    vjp: Option<PersistentPayloadSection>,
}

impl ExportedFunctionRecord {
    /// Encodes the contract of `function`, the size and digest of its module, and the location of `vjp`, which is the
    /// serialized exported function that computes the vector-Jacobian product of `function`, if any.
    fn encode(function: &ExportedFunction, vjp: Option<&[u8]>) -> Result<Self, Error> {
        let boundary_mapping = function.boundary_mapping();
        let logical_input_types = function.logical_input_types().map(Cow::into_owned).collect::<Vec<_>>();
        let mut offset = function.module().len() as u64;
        let hidden_inputs = function
            .hidden_inputs()
            .iter()
            .map(|input| {
                let size = input.array().storage_bytes().len() as u64;
                let hidden_input = PersistentHiddenInput {
                    sharding: input.sharding().clone(),
                    offset,
                    size,
                    digest: hex::encode(input.digest()),
                };
                offset += size;
                hidden_input
            })
            .collect();
        Ok(Self {
            versions: ExportedFunctionRecordVersions {
                schema_version: EXPORT_SCHEMA_VERSION,
                calling_convention_version: EXPORT_CALLING_CONVENTION_VERSION,
            },
            stable_hlo_version: function.stable_hlo_version().to_string(),
            module_size: function.module().len() as u64,
            module_digest: hex::encode(Sha256::digest(function.module())),
            signature: PersistentArraySignature::encode(&logical_input_types, function.output_types(), false).map_err(
                |error| match error {
                    Error::Compilation(CompilationError::EncodingFailed { reason }) => {
                        ExportError::EncodingFailed { reason }.into()
                    }
                    error => error,
                },
            )?,
            input_structure: function.input_structure().clone(),
            output_structure: function.output_structure().clone(),
            hidden_inputs,
            input_mapping: persistent_mapping(boundary_mapping.input_mapping()).map_err(|error| match error {
                Error::Compilation(CompilationError::EncodingFailed { reason }) => {
                    ExportError::EncodingFailed { reason }.into()
                }
                error => error,
            })?,
            output_mapping: persistent_mapping(boundary_mapping.output_mapping()).map_err(|error| match error {
                Error::Compilation(CompilationError::EncodingFailed { reason }) => {
                    ExportError::EncodingFailed { reason }.into()
                }
                error => error,
            })?,
            unread_inputs: boundary_mapping.unread_inputs().to_vec(),
            ordered_io: boundary_mapping.has_ordered_io(),
            device_ordered_io: boundary_mapping.has_device_ordered_io(),
            unordered_io: boundary_mapping.has_unordered_io(),
            requires_assertion_handler: boundary_mapping.requires_assertion_handler(),
            runtime_requirements: function.runtime_requirements().to_vec(),
            platforms: function.platforms().to_vec(),
            platform_index: boundary_mapping.platform_index_input_index().is_some(),
            mesh: function.mesh().clone(),
            device_count: function.device_count() as u64,
            executable_input_shardings: function.executable_input_shardings().to_vec(),
            output_shardings: function.output_shardings().to_vec(),
            automatic_input_layouts: function.automatic_input_layouts().to_vec(),
            automatic_output_layouts: function.automatic_output_layouts().to_vec(),
            open_outputs: function.open_outputs().to_vec(),
            committed_outputs: function.committed_outputs().to_vec(),
            output_device_assignment: function.output_device_assignment(),
            shardy_partitioner: function.uses_shardy_partitioner(),
            donation_flags: function.donation_flags().to_vec(),
            unusable_donations: function.unusable_donations().to_vec(),
            vjp: vjp.map(|bytes| PersistentPayloadSection {
                offset,
                size: bytes.len() as u64,
                digest: hex::encode(Sha256::digest(bytes)),
            }),
        })
    }

    /// Decodes this record and `payload` into an exported function after validating them.
    fn decode(self, payload: &[u8]) -> Result<ExportedFunction, Error> {
        // The payload consists of the module and then the bytes of each hidden input, contiguously and with nothing
        // after them, and each section has the recorded size and digest. The module must target a StableHLO version
        // that this build reads.
        let module_size = usize::try_from(self.module_size).map_err(|_| ExportError::MalformedArtifact {
            reason: format!("the module size {} does not fit in `usize`", self.module_size),
        })?;

        if payload.len() < module_size {
            return Err(ExportError::TruncatedArtifact {
                reason: format!("the module has {} of its {module_size} bytes", payload.len()),
            }
            .into());
        }

        let module = &payload[..module_size];
        if hex::encode(Sha256::digest(module)) != self.module_digest {
            return Err(ExportError::MalformedArtifact {
                reason: "the module does not have the recorded digest".to_string(),
            }
            .into());
        }

        let mut end = module_size;
        let mut hidden_bytes = Vec::with_capacity(self.hidden_inputs.len());
        for (index, hidden_input) in self.hidden_inputs.iter().enumerate() {
            let offset = usize::try_from(hidden_input.offset).map_err(|_| ExportError::MalformedArtifact {
                reason: format!("the hidden input offset {} does not fit in `usize`", hidden_input.offset),
            })?;

            let size = usize::try_from(hidden_input.size).map_err(|_| ExportError::MalformedArtifact {
                reason: format!("the hidden input size {} does not fit in `usize`", hidden_input.size),
            })?;

            if offset != end {
                let reason = format!(
                    "hidden input {index} starts at byte {offset} instead of byte {end}, where the previous section \
                     ends",
                );
                return Err(ExportError::MalformedArtifact { reason }.into());
            }

            end = offset.checked_add(size).ok_or_else(|| ExportError::MalformedArtifact {
                reason: format!("hidden input {index} ends beyond the largest `usize`"),
            })?;

            if payload.len() < end {
                return Err(ExportError::TruncatedArtifact {
                    reason: format!("hidden input {} has {} of its {} bytes", index, payload.len() - offset, size),
                }
                .into());
            }

            let bytes = &payload[offset..end];
            let digest: [u8; 32] = Sha256::digest(bytes).into();
            if hex::encode(digest) != hidden_input.digest {
                return Err(ExportError::MalformedArtifact {
                    reason: format!("hidden input {index} does not have the recorded digest"),
                }
                .into());
            }

            hidden_bytes.push((bytes, digest));
        }

        let vjp = match &self.vjp {
            Some(section) => {
                let offset = usize::try_from(section.offset).map_err(|_| ExportError::MalformedArtifact {
                    reason: format!("the VJP offset {} does not fit in `usize`", section.offset),
                })?;

                let size = usize::try_from(section.size).map_err(|_| ExportError::MalformedArtifact {
                    reason: format!("the VJP size {} does not fit in `usize`", section.size),
                })?;

                if offset != end {
                    let reason = format!(
                        "the VJP starts at byte {offset} instead of byte {end}, where the previous section ends",
                    );
                    return Err(ExportError::MalformedArtifact { reason }.into());
                }

                end = offset.checked_add(size).ok_or_else(|| ExportError::MalformedArtifact {
                    reason: "the VJP ends beyond the largest `usize`".to_string(),
                })?;

                if payload.len() < end {
                    return Err(ExportError::TruncatedArtifact {
                        reason: format!("the VJP has {} of its {} bytes", payload.len() - offset, size),
                    }
                    .into());
                }

                let bytes = &payload[offset..end];
                if hex::encode(Sha256::digest(bytes)) != section.digest {
                    return Err(ExportError::MalformedArtifact {
                        reason: "the VJP does not have the recorded digest".to_string(),
                    }
                    .into());
                }

                Some(ExportedFunction::deserialize(bytes)?)
            }
            None => None,
        };

        if payload.len() > end {
            return Err(ExportError::MalformedArtifact {
                reason: format!(
                    "the payload has {} bytes, but the module and the hidden inputs end at byte {}",
                    payload.len(),
                    end,
                ),
            }
            .into());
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

        let version = parse_version(&self.stable_hlo_version).ok_or_else(|| ExportError::MalformedArtifact {
            reason: format!("`{}` is not a StableHLO version", self.stable_hlo_version),
        })?;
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
            return Err(ExportError::MalformedArtifact { reason: "the record lists no platform".to_string() }.into());
        }

        for (index, platform) in self.platforms.iter().enumerate() {
            if platform.is_empty() || self.platforms[..index].contains(platform) {
                return Err(ExportError::MalformedArtifact {
                    reason: format!("the platform `{platform}` is empty or listed more than once"),
                }
                .into());
            }
        }

        if self.platform_index != (self.platforms.len() > 1) {
            return Err(ExportError::MalformedArtifact {
                reason: "the module takes a platform index exactly when it has several platforms".to_string(),
            }
            .into());
        }

        // The device count is that of the logical mesh, and a module that Shardy does not partition runs as one
        // replica, which export admits on one device only.
        let mesh = self.mesh;
        let device_count = usize::try_from(self.device_count).map_err(|_| ExportError::MalformedArtifact {
            reason: format!("the device count {} does not fit in `usize`", self.device_count),
        })?;
        if device_count != mesh.device_count() {
            return Err(ExportError::MalformedArtifact {
                reason: format!(
                    "the device count {} is not the device count {} of the logical mesh `{}`",
                    device_count,
                    mesh.device_count(),
                    mesh,
                ),
            }
            .into());
        }

        if !self.shardy_partitioner && device_count > 1 {
            return Err(ExportError::MalformedArtifact {
                reason: format!("a module that Shardy does not partition cannot run on {device_count} devices"),
            }
            .into());
        }

        // Effects declare the runtime extensions that they need.
        let runtime_requirements = normalize_runtime_requirements(self.runtime_requirements).map_err(|error| {
            ExportError::MalformedArtifact { reason: format!("invalid runtime requirements: {error}") }
        })?;

        if self.device_ordered_io && !self.ordered_io {
            return Err(ExportError::MalformedArtifact {
                reason: "device-ordered I/O requires an ordered boundary slot".to_string(),
            }
            .into());
        }

        for (required, identifier) in
            [(self.requires_assertion_handler, "ryft.assert"), (self.ordered_io, ORDERED_IO_RUNTIME_IDENTIFIER)]
        {
            if required && !runtime_requirements.contains(&RuntimeRequirement::builtin(identifier)) {
                return Err(ExportError::MalformedArtifact {
                    reason: format!("effects require runtime extension `{identifier}` with ABI version 1"),
                }
                .into());
            }
        }

        // The slot mapping is the one that the logical types, the inputs that the module does not read, and the effects
        // determine, and each unread input has a static shape. A module that Shardy partitions has no dynamic shapes.
        let (logical_input_types, output_types) = self.signature.decode().map_err(|error| match error {
            Error::Compilation(CompilationError::InvalidPersistentExecutable { reason }) => {
                ExportError::MalformedArtifact { reason }.into()
            }
            error => error,
        })?;

        let hidden_input_count = self.hidden_inputs.len();
        if hidden_input_count > logical_input_types.len() {
            return Err(ExportError::MalformedArtifact {
                reason: format!(
                    "the record has {} hidden input(s), but only {} input(s)",
                    hidden_input_count,
                    logical_input_types.len(),
                ),
            }
            .into());
        }

        let public_input_count = logical_input_types.len() - hidden_input_count;

        self.input_structure.validate(BoundarySide::Input, public_input_count)?;
        self.output_structure.validate(BoundarySide::Output, output_types.len())?;

        let automatic_input_layouts = decode_automatic_layouts(
            self.automatic_input_layouts,
            &logical_input_types[hidden_input_count..],
            BoundarySide::Input,
        )
        .map_err(|reason| ExportError::MalformedArtifact { reason })?;

        let automatic_output_layouts =
            decode_automatic_layouts(self.automatic_output_layouts, &output_types, BoundarySide::Output)
                .map_err(|reason| ExportError::MalformedArtifact { reason })?;

        let unread_inputs = self.unread_inputs;
        if !unread_inputs.is_empty()
            && (unread_inputs.len() != logical_input_types.len()
                || unread_inputs
                    .iter()
                    .zip(&logical_input_types)
                    .any(|(is_unread, r#type)| *is_unread && r#type.static_shape().is_none()))
        {
            return Err(ExportError::MalformedArtifact {
                reason: "the unread inputs do not match the logical inputs".to_string(),
            }
            .into());
        }

        let boundary_mapping = BoundaryMapping::new(logical_input_types.as_slice(), output_types.as_slice())
            .with_unread_inputs(&unread_inputs)
            .with_effects(self.ordered_io, self.unordered_io, self.requires_assertion_handler, self.device_ordered_io);
        let boundary_mapping =
            if self.platform_index { boundary_mapping.with_platform_index() } else { boundary_mapping };
        let input_mapping = persistent_mapping(boundary_mapping.input_mapping()).map_err(|error| match error {
            Error::Compilation(CompilationError::InvalidPersistentExecutable { reason }) => {
                ExportError::MalformedArtifact { reason }.into()
            }
            error => error,
        })?;

        if input_mapping != self.input_mapping
            || persistent_mapping(boundary_mapping.output_mapping()).map_err(|error| match error {
                Error::Compilation(CompilationError::InvalidPersistentExecutable { reason }) => {
                    ExportError::MalformedArtifact { reason }.into()
                }
                error => error,
            })? != self.output_mapping
        {
            return Err(ExportError::MalformedArtifact {
                reason: "the slot mapping does not match the logical input and output types".to_string(),
            }
            .into());
        }

        if self.shardy_partitioner
            && (!boundary_mapping.input_dimensions().is_empty() || !boundary_mapping.output_dimensions().is_empty())
        {
            return Err(ExportError::MalformedArtifact {
                reason: "a module that Shardy partitions cannot have dynamic shapes".to_string(),
            }
            .into());
        }

        // Shardings are over the logical mesh, with its axis types, one per array input, one per logical output, and
        // one per hidden input, and the output types record the placements of the outputs without their auto mesh axes.
        let executable_input_shardings = self.executable_input_shardings;
        let output_shardings = self.output_shardings;
        let hidden_input_shardings =
            self.hidden_inputs.into_iter().map(|hidden_input| hidden_input.sharding).collect::<Vec<_>>();
        if logical_input_types
            .iter()
            .chain(&output_types)
            .filter_map(ArrayType::sharding)
            .chain(&executable_input_shardings)
            .chain(&output_shardings)
            .chain(&hidden_input_shardings)
            .any(|sharding| sharding.mesh() != &mesh)
        {
            return Err(ExportError::MalformedArtifact {
                reason: format!("a sharding is not over the logical mesh `{mesh}`"),
            }
            .into());
        }

        if executable_input_shardings.len() != boundary_mapping.input_array_count() {
            return Err(ExportError::MalformedArtifact {
                reason: "the input shardings do not match the array inputs of the module".to_string(),
            }
            .into());
        }

        if output_shardings.len() != output_types.len()
            || output_types.iter().zip(&output_shardings).any(|(output_type, sharding)| {
                output_type.sharding().is_some_and(|type_sharding| *type_sharding != sharding.without_auto_axes())
            })
        {
            return Err(ExportError::MalformedArtifact {
                reason: "the output shardings do not match the output types".to_string(),
            }
            .into());
        }

        // Each hidden input has a static type whose dense size is the size of its bytes, which encode valid elements
        // of its data type, and the type records the placement of its sharding without its auto mesh axes.
        let mut hidden_inputs = Vec::with_capacity(hidden_input_count);
        for (index, ((bytes, digest), sharding)) in hidden_bytes.into_iter().zip(hidden_input_shardings).enumerate() {
            let r#type = &logical_input_types[index];
            if r#type.static_shape().is_none() {
                return Err(ExportError::MalformedArtifact {
                    reason: format!("hidden input {index} has the type `{type}`, which is not static"),
                }
                .into());
            }

            let size = r#type
                .dense_size_in_bytes()
                .map_err(|error| ExportError::MalformedArtifact { reason: format!("{error}") })?;
            if bytes.len() != size {
                return Err(ExportError::MalformedArtifact {
                    reason: format!(
                        "hidden input {} has {} bytes, but its type `{}` has {}",
                        index,
                        bytes.len(),
                        r#type,
                        size,
                    ),
                }
                .into());
            }

            if r#type.sharding().is_some_and(|type_sharding| *type_sharding != sharding.without_auto_axes()) {
                return Err(ExportError::MalformedArtifact {
                    reason: format!("the sharding of hidden input {index} does not match its type"),
                }
                .into());
            }

            let value_type = ArrayType::new(r#type.data_type(), r#type.shape().clone());
            let value = CoreArray::new(value_type, bytes.to_vec()).map_err(|error| ExportError::MalformedArtifact {
                reason: format!("hidden input {index} is not a value of type `{type}`: {error}"),
            })?;

            hidden_inputs.push(HostConstant::new(value, r#type.clone(), sharding, digest));
        }

        // Flags have one entry per output or public input, so hidden inputs are never donated.
        if self.open_outputs.len() != output_types.len() || self.committed_outputs.len() != output_types.len() {
            return Err(ExportError::MalformedArtifact {
                reason: "the output flags do not match the output count".to_string(),
            }
            .into());
        }

        if self.donation_flags.len() != public_input_count
            || !self.unusable_donations.is_empty() && self.unusable_donations.len() != public_input_count
        {
            return Err(ExportError::MalformedArtifact {
                reason: "the donation flags do not match the input count".to_string(),
            }
            .into());
        }

        // The VJP runs where the function runs, takes the public inputs followed by the output cotangents, and returns
        // the input cotangents, with the shapes and the data types of those values. The VJP is deserialized on its own,
        // so its bounded dynamic dimensions have identities of their own, and its shapes are compared with those of
        // the function up to a renaming of these identities. Each signature must instantiate the other as a whole,
        // so that the two have the same bounds and share their dimensions among the same values.
        if let Some(vjp) = &vjp {
            let tangent_types = |types: &[ArrayType]| {
                types
                    .iter()
                    .map(|r#type| {
                        r#type.tangent().map_err(|error| ExportError::MalformedArtifact { reason: format!("{error}") })
                    })
                    .collect::<Result<Vec<_>, _>>()
            };

            let public_input_types = &logical_input_types[hidden_input_count..];
            let expected_input_types =
                public_input_types.iter().cloned().chain(tangent_types(&output_types)?).collect::<Vec<_>>();
            let expected_output_types = tangent_types(public_input_types)?;

            let values = |input_types: &[ArrayType], output_types: &[ArrayType]| {
                input_types
                    .iter()
                    .chain(output_types)
                    .map(|r#type| ArrayType::new(r#type.data_type(), r#type.shape().clone()))
                    .collect::<Vec<_>>()
            };

            let instantiates = |declared: &[ArrayType], actual: &[ArrayType]| {
                ArrayType::derive_identity_renaming(declared, actual)
                    .and_then(|renaming| {
                        declared.iter().map(|r#type| r#type.rename_identities(&renaming)).collect::<Result<Vec<_>, _>>()
                    })
                    .is_ok_and(|renamed| renamed == actual)
            };

            let actual_values = values(vjp.input_types(), vjp.output_types());
            let expected_values = values(&expected_input_types, &expected_output_types);
            if vjp.platforms() != self.platforms.as_slice()
                || vjp.mesh() != &mesh
                || vjp.input_types().len() != expected_input_types.len()
                || vjp.output_types().len() != expected_output_types.len()
                || !instantiates(&actual_values, &expected_values)
                || !instantiates(&expected_values, &actual_values)
            {
                return Err(ExportError::MalformedArtifact {
                    reason: "the VJP does not match the function".to_string(),
                }
                .into());
            }
        }

        Ok(ExportedFunction::new(
            logical_input_types.into_iter().skip(hidden_input_count).collect(),
            output_types,
            self.input_structure,
            self.output_structure,
            hidden_inputs,
            boundary_mapping,
            runtime_requirements,
            self.platforms,
            mesh,
            device_count,
            executable_input_shardings,
            output_shardings,
            automatic_input_layouts,
            automatic_output_layouts,
            self.open_outputs,
            self.committed_outputs,
            self.output_device_assignment,
            self.shardy_partitioner,
            self.donation_flags,
            self.unusable_donations,
            self.stable_hlo_version,
            Arc::from(module),
            vjp.map(Arc::new),
        ))
    }
}

/// Record of a hidden input of an exported function, whose bytes the payload holds after the module.
#[derive(Serialize, Deserialize)]
struct PersistentHiddenInput {
    /// Sharding over the logical mesh with which loading places the hidden input.
    sharding: Sharding,

    /// Offset of the dense row-major bytes of the hidden input from the start of the payload.
    offset: u64,

    /// Size of those bytes.
    size: u64,

    /// Hexadecimal SHA-256 digest of those bytes.
    digest: String,
}

/// Record of a section of the payload of an exported function that holds the serialized exported function that
/// computes its vector-Jacobian product.
#[derive(Serialize, Deserialize)]
struct PersistentPayloadSection {
    /// Offset of the bytes of the section from the start of the payload.
    offset: u64,

    /// Size of those bytes.
    size: u64,

    /// Hexadecimal SHA-256 digest of those bytes.
    digest: String,
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;
    use serde_json::Value as JsonValue;

    use ryft_core::{
        DataType, Dimension, DimensionBounds, DimensionVariable, Placeholder, Reduce, ReductionKind, Shape, Sin, Typed,
    };

    use crate::export::tests::{add_capture_function, sine_function};
    use crate::sessions::tests::domain_mesh;
    use crate::tests::cpu_client;
    use crate::{CompilationOptions, ExportOptions, Session, stage};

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

    /// Returns `bytes`, an envelope of an exported function with a VJP, with `vjp` in place of its serialized VJP and
    /// with the VJP size and digest of its record updated.
    fn with_vjp(bytes: &[u8], vjp: &[u8]) -> Vec<u8> {
        let bytes = with_record(bytes, |record| {
            record["vjp"]["size"] = JsonValue::from(vjp.len());
            record["vjp"]["digest"] = JsonValue::from(hex::encode(Sha256::digest(vjp)));
        });
        let envelope = PersistentEnvelope::read(EXPORT_MAGIC, &bytes).unwrap().unwrap();
        let record = serde_json::from_slice::<JsonValue>(envelope.record()).unwrap();
        let offset = record["vjp"]["offset"].as_u64().unwrap() as usize;
        let payload = [&envelope.payload()[..offset], vjp].concat();
        PersistentEnvelope::write(EXPORT_MAGIC, envelope.record(), &payload)
    }

    /// Returns the module of `bytes`, an envelope of an exported function without hidden inputs.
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
        assert!(record.get("automatic_input_layouts").is_none());
        assert!(record.get("automatic_output_layouts").is_none());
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
        assert_eq!(deserialized.boundary_mapping(), exported.boundary_mapping());
        assert_eq!(deserialized.executable_input_shardings(), exported.executable_input_shardings());
        assert_eq!(deserialized.input_shardings(), exported.input_shardings());
        assert_eq!(deserialized.output_shardings(), exported.output_shardings());
        assert_eq!(deserialized.open_outputs(), exported.open_outputs());
        assert_eq!(deserialized.committed_outputs(), exported.committed_outputs());
        assert_eq!(deserialized.uses_shardy_partitioner(), exported.uses_shardy_partitioner());
        assert_eq!(deserialized.donation_flags(), exported.donation_flags());
        assert_eq!(deserialized.unusable_donations(), exported.unusable_donations());
        assert_eq!(deserialized.runtime_requirements(), exported.runtime_requirements());
        assert_eq!(deserialized.stable_hlo_version(), exported.stable_hlo_version());
        assert_eq!(deserialized.module(), exported.module());
        assert_eq!(deserialized.to_stable_hlo().unwrap(), exported.to_stable_hlo().unwrap());
        assert_eq!(deserialized.serialize().unwrap(), bytes);
    }

    #[test]
    fn test_exported_function_deserialize_with_automatic_layouts() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let staged = stage::<ArrayType, ArrayType, _>(
            |input| input.sin().unwrap(),
            ArrayType::new_static(DataType::F32, [2, 3]),
            CompilationOptions::new(mesh.clone())
                .with_automatic_input_layouts(vec![true])
                .with_automatic_output_layouts(vec![true]),
        )
        .unwrap();
        let exported = session.export_staged_function(&staged, &ExportOptions::new().with_vjp_order(1)).unwrap();
        let bytes = exported.serialize().unwrap();
        let restored = ExportedFunction::deserialize(&bytes).unwrap();
        assert_eq!(restored.automatic_input_layouts(), &[true]);
        assert_eq!(restored.automatic_output_layouts(), &[true]);
        assert!(restored.output_types()[0].layout().is_none());
        assert!(restored.vjp().unwrap().automatic_input_layouts().is_empty());
        assert!(restored.vjp().unwrap().automatic_output_layouts().is_empty());
        let load = |exported: &ExportedFunction| {
            session.load_exported_function::<ArrayType, ArrayType>(exported, &mesh, &Placeholder, Placeholder)
        };
        assert!(load(&restored).unwrap().output_types()[0].layout().is_some());

        // The original module still requests these layouts if the record drops either flag.
        for (field, side) in [("automatic_input_layouts", "argument"), ("automatic_output_layouts", "result")] {
            let bytes = with_record(&bytes, |record| {
                record.as_object_mut().unwrap().remove(field);
            });
            let expected =
                format!("the automatic {side} layouts of the entry function `main` do not match the contract");
            assert!(matches!(
                load(&ExportedFunction::deserialize(&bytes).unwrap()),
                Err(Error::Export(ExportError::MalformedArtifact { reason })) if reason == expected,
            ));
        }
    }

    #[test]
    fn test_exported_function_deserialize_with_bounded_dynamic_vjps() {
        // The function and its VJP are deserialized with separate dimension identities, and the VJP matches the
        // function when its dimensions are those of the function up to these identities.
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let export = |upper_bound: usize| {
            let extent = DimensionVariable::new("n", DimensionBounds::new(1, Some(upper_bound)).unwrap());
            let staged = stage::<ArrayType, ArrayType, _>(
                |input| input.clone() + input,
                ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(2), Dimension::Dynamic(extent)])),
                CompilationOptions::new(mesh.clone()),
            )
            .unwrap();
            session.export_staged_function(&staged, &ExportOptions::new().with_vjp_order(1)).unwrap()
        };
        let function = export(8);
        let bytes = function.serialize().unwrap();
        let envelope = PersistentEnvelope::read(EXPORT_MAGIC, &bytes).unwrap().unwrap();
        let record: JsonValue = serde_json::from_slice(envelope.record()).unwrap();
        assert_eq!(record.get("input_dimensions"), None);
        assert_eq!(record.get("output_dimensions"), None);
        let restored = ExportedFunction::deserialize(&bytes).unwrap();
        assert_eq!(restored.boundary_mapping(), function.boundary_mapping());
        let vjp = restored.vjp().unwrap();
        assert_eq!(vjp.input_types().len(), 2);
        assert_eq!(vjp.output_types().len(), 1);

        // The VJP of a function whose dimension has other bounds does not match.
        let other_vjp = export(16).vjp().unwrap().serialize().unwrap();
        assert_eq!(
            ExportedFunction::deserialize(&with_vjp(&bytes, &other_vjp)).map(|_| ()),
            Err(Error::Export(ExportError::MalformedArtifact {
                reason: "the VJP does not match the function".to_string(),
            })),
        );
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
        assert_eq!(
            malformed(&extended),
            format!(
                "the payload has {} bytes, but the module and the hidden inputs end at byte {module_size}",
                module_size + 1,
            ),
        );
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
            reason(|record| record["automatic_output_layouts"] = JsonValue::from(vec![true, false])),
            "the automatic output layout flags do not match the public output count",
        );
        assert_eq!(
            reason(|record| {
                record["automatic_input_layouts"] = JsonValue::from(vec![true]);
                record["signature"]["logical_input_types"][0]["layout"] =
                    serde_json::json!({ "Tiled": { "minor_to_major": [0], "tiles": [] } });
            }),
            "public input 0 requests both an automatic layout and an explicit layout",
        );
        assert_eq!(
            reason(|record| record["platforms"] = JsonValue::from(Vec::<String>::new())),
            "the record lists no platform",
        );
        assert_eq!(
            reason(|record| record["platforms"] = JsonValue::from(vec!["cpu", "cpu"])),
            "the platform `cpu` is empty or listed more than once",
        );
        assert_eq!(
            reason(|record| record["platforms"] = JsonValue::from(vec![""])),
            "the platform `` is empty or listed more than once",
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
            reason(|record| record["unread_inputs"] = JsonValue::from(vec![true, false])),
            "the unread inputs do not match the logical inputs",
        );
        assert_eq!(
            reason(|record| record["device_ordered_io"] = true.into()),
            "device-ordered I/O requires an ordered boundary slot",
        );
        assert_eq!(
            reason(|record| record["ordered_io"] = true.into()),
            "effects require runtime extension `ryft.ordered-io` with ABI version 1",
        );
        assert_eq!(
            reason(|record| record["requires_assertion_handler"] = true.into()),
            "effects require runtime extension `ryft.assert` with ABI version 1",
        );
        assert_eq!(
            reason(|record| record["executable_input_shardings"] = JsonValue::from(Vec::<JsonValue>::new())),
            "the input shardings do not match the array inputs of the module",
        );
        assert_eq!(
            reason(|record| record["output_shardings"] = JsonValue::from(Vec::<JsonValue>::new())),
            "the output shardings do not match the output types",
        );
        assert_eq!(
            reason(|record| record["donation_flags"] = JsonValue::from(Vec::<bool>::new())),
            "the donation flags do not match the input count",
        );
        assert_eq!(
            reason(|record| record["unusable_donations"] = JsonValue::from(vec![true, false])),
            "the donation flags do not match the input count",
        );
        assert_eq!(
            reason(|record| record["open_outputs"] = JsonValue::from(Vec::<bool>::new())),
            "the output flags do not match the output count",
        );
        assert_eq!(
            reason(|record| record["committed_outputs"] = JsonValue::from(Vec::<bool>::new())),
            "the output flags do not match the output count",
        );
        assert_eq!(
            reason(|record| record["input_structure"]["leaf_paths"] = JsonValue::from(Vec::<JsonValue>::new())),
            "the input structure paths do not describe the 1 input(s)",
        );
        assert_eq!(
            reason(|record| {
                record["mesh"][0]["size"] = 4.into();
                record["device_count"] = 4.into();
                record["shardy_partitioner"] = false.into();
            }),
            "a module that Shardy does not partition cannot run on 4 devices",
        );

        // Shardings name the logical mesh exactly, including the types of its axes.
        assert_eq!(
            reason(|record| record["output_shardings"][0]["mesh"][0]["type"] = "Explicit".into()),
            format!("a sharding is not over the logical mesh `{}`", exported.mesh()),
        );
    }

    #[test]
    fn test_exported_function_deserialize_rejects_malformed_hidden_inputs() {
        let (session, _, staged) = add_capture_function();
        let exported = session.export_staged_function(&staged, &ExportOptions::new()).unwrap();
        let bytes = exported.serialize().unwrap();
        let envelope = PersistentEnvelope::read(EXPORT_MAGIC, &bytes).unwrap().unwrap();
        let record = serde_json::from_slice::<JsonValue>(envelope.record()).unwrap();
        let module_size = record["module_size"].as_u64().unwrap() as usize;
        let payload_size = envelope.payload().len();
        let malformed = |bytes: &[u8]| match ExportedFunction::deserialize(bytes) {
            Err(Error::Export(ExportError::MalformedArtifact { reason })) => reason,
            result => panic!("unexpected deserialization result `{result:?}`"),
        };

        // The bytes of the hidden input follow the module, with the size and digest that the record states.
        assert_eq!(record["hidden_inputs"][0]["offset"], JsonValue::from(module_size));
        assert_eq!(record["hidden_inputs"][0]["size"], JsonValue::from(16));
        assert_eq!(payload_size, module_size + 16);
        assert_eq!(envelope.payload()[module_size..], exported.hidden_inputs()[0].array().storage_bytes()[..]);

        // Hidden inputs that end early are truncated, and bytes after them, other contents, another location, or a
        // size other than that of the type are malformed.
        assert_eq!(
            ExportedFunction::deserialize(&bytes[..bytes.len() - 1]).map(|_| ()),
            Err(Error::Export(ExportError::TruncatedArtifact {
                reason: "hidden input 0 has 15 of its 16 bytes".to_string(),
            })),
        );
        let mut extended = bytes.clone();
        extended.push(0);
        assert_eq!(
            malformed(&extended),
            format!(
                "the payload has {} bytes, but the module and the hidden inputs end at byte {payload_size}",
                payload_size + 1,
            ),
        );
        let mut corrupted = bytes.clone();
        *corrupted.last_mut().unwrap() ^= 1;
        assert_eq!(malformed(&corrupted), "hidden input 0 does not have the recorded digest");
        let moved = with_record(&bytes, |record| record["hidden_inputs"][0]["offset"] = (module_size + 1).into());
        assert_eq!(
            malformed(&moved),
            format!(
                "hidden input 0 starts at byte {} instead of byte {module_size}, where the previous section ends",
                module_size + 1,
            ),
        );
        let hidden_bytes = &envelope.payload()[module_size..module_size + 12];
        let shortened = with_record(&bytes, |record| {
            record["hidden_inputs"][0]["size"] = 12.into();
            record["hidden_inputs"][0]["digest"] = hex::encode(Sha256::digest(hidden_bytes)).into();
        });
        let shortened = PersistentEnvelope::write(
            EXPORT_MAGIC,
            PersistentEnvelope::read(EXPORT_MAGIC, &shortened).unwrap().unwrap().record(),
            &envelope.payload()[..module_size + 12],
        );
        assert_eq!(
            malformed(&shortened),
            format!("hidden input 0 has 12 bytes, but its type `{}` has 16", exported.hidden_inputs()[0].r#type()),
        );
    }

    #[test]
    fn test_exported_function_deserialize_rejects_malformed_vjps() {
        let (session, staged) = sine_function();
        let exported = session.export_staged_function(&staged, &ExportOptions::new().with_vjp_order(1)).unwrap();
        let bytes = exported.serialize().unwrap();
        let envelope = PersistentEnvelope::read(EXPORT_MAGIC, &bytes).unwrap().unwrap();
        let record = serde_json::from_slice::<JsonValue>(envelope.record()).unwrap();
        let module_size = record["module_size"].as_u64().unwrap() as usize;
        let payload_size = envelope.payload().len();
        let vjp_size = payload_size - module_size;
        let malformed = |bytes: &[u8]| match ExportedFunction::deserialize(bytes) {
            Err(Error::Export(ExportError::MalformedArtifact { reason })) => reason,
            result => panic!("unexpected deserialization result `{result:?}`"),
        };

        // The serialized VJP follows the module, with the size and digest that the record states.
        assert_eq!(record["vjp"]["offset"], JsonValue::from(module_size));
        assert_eq!(record["vjp"]["size"], JsonValue::from(vjp_size));
        assert_eq!(envelope.payload()[module_size..], exported.vjp().unwrap().serialize().unwrap()[..]);

        // A VJP that ends early is truncated, and other contents or a record without it are malformed.
        assert_eq!(
            ExportedFunction::deserialize(&bytes[..bytes.len() - 1]).map(|_| ()),
            Err(Error::Export(ExportError::TruncatedArtifact {
                reason: format!("the VJP has {} of its {vjp_size} bytes", vjp_size - 1),
            })),
        );
        let mut corrupted = bytes.clone();
        *corrupted.last_mut().unwrap() ^= 1;
        assert_eq!(malformed(&corrupted), "the VJP does not have the recorded digest");
        assert_eq!(
            malformed(&with_record(&bytes, |record| record["vjp"] = JsonValue::Null)),
            format!(
                "the payload has {payload_size} bytes, but the module and the hidden inputs end at byte {module_size}"
            ),
        );

        // So is the VJP of another function, whose signature is not that of the VJP of this function.
        let sum = stage::<ArrayType, ArrayType, _>(
            |input| input.reduce(&[0], ReductionKind::Sum).unwrap(),
            ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(4)])),
            CompilationOptions::new(domain_mesh(session.client(), "x", 1)),
        )
        .unwrap();
        let sum = session.export_staged_function(&sum, &ExportOptions::new().with_vjp_order(1)).unwrap();
        let other_vjp = sum.vjp().unwrap().serialize().unwrap();
        assert_eq!(malformed(&with_vjp(&bytes, &other_vjp)), "the VJP does not match the function");
    }

    #[test]
    fn test_exported_function_deserialize_leaves_module_validation_to_loading() {
        let (session, staged) = sine_function();
        let mesh = domain_mesh(session.client(), "x", 1);
        let bytes = session.export_staged_function(&staged, &ExportOptions::new()).unwrap().serialize().unwrap();
        let load = |bytes: &[u8]| match session.load_exported_function::<ArrayType, ArrayType>(
            &ExportedFunction::deserialize(bytes).unwrap(),
            &mesh,
            &Placeholder,
            Placeholder,
        ) {
            Err(Error::Export(ExportError::MalformedArtifact { reason })) => reason,
            result => panic!("unexpected load result `{:?}`", result.map(|_| ())),
        };

        // A module that is not a portable artifact, or that has no entry function, is rejected before compilation.
        assert!(load(&with_module(&bytes, b"garbage")).starts_with("the module cannot be deserialized: "));
        assert_eq!(load(&with_module(&bytes, b"")), "the module has no entry function `main`");

        // So is the module of another function, whose entry function has other types than the contract describes.
        let input_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(8)]));
        let other = stage::<ArrayType, ArrayType, _>(
            |input| input.sin().unwrap(),
            input_type,
            CompilationOptions::new(mesh.clone()),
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
    fn test_exported_function_record_digest() {
        // The digest is that of the record that serialization writes, so a serialization round trip preserves it,
        // and it differs between functions.
        let (session, staged) = sine_function();
        let exported = session.export_staged_function(&staged, &ExportOptions::new()).unwrap();
        let bytes = exported.serialize().unwrap();
        let envelope = PersistentEnvelope::read(EXPORT_MAGIC, &bytes).unwrap().unwrap();
        let digest: [u8; 32] = Sha256::digest(envelope.record()).into();
        assert_eq!(exported.record_digest(), Ok(digest));
        assert_eq!(ExportedFunction::deserialize(&bytes).unwrap().record_digest(), Ok(digest));
        let (session, _, staged) = add_capture_function();
        let other = session.export_staged_function(&staged, &ExportOptions::new()).unwrap();
        assert_ne!(other.record_digest(), Ok(digest));
    }
}
