use std::time::Duration;

use prost::Message;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use ryft_core::programs::serialization::{SerializationDecoder, SerializationEncoder};
use ryft_core::{
    ArrayType, Device, DeviceMesh, ExternalReferenceBinding, LogicalMesh, ReferenceSource, SemanticKeyEncoder,
    SerializedArrayType, SerializedDimensionVariable, Sharding,
};
use ryft_kernels::KernelExecutionKey;
use ryft_pjrt::protos::CompilationOptions as PjrtCompilationOptions;
use ryft_pjrt::{BufferType, DeviceAssignment, LoadOptions};

use crate::compilation::authentication::{CacheKey, Purpose};
use crate::compilation::keys::COMPILER_IDENTITY;
use crate::compilation::options::PjrtCompilationOptionsExtension;
use crate::compilation::programs::{CompiledProgram, InvocationMetadata, LoweredProgram, OutputDeviceAssignment};
use crate::compilation::{BoundarySide, CompilationError};
use crate::lowering::programs::BoundaryMapping;
use crate::sessions::targets::TargetIdentity;
use crate::{
    Error, KernelRuntime, ORDERED_IO_RUNTIME_IDENTIFIER, RuntimeRequirement, Session, Target,
    normalize_runtime_requirements,
};

/// Fixed header identifying the executable envelope. Refer to [`PersistentEnvelope`] for more information.
const PERSISTENT_EXECUTABLE_MAGIC: &[u8; 8] = b"RYFTXL01";

/// Metadata schema version emitted by executable serialization.
const PERSISTENT_EXECUTABLE_SCHEMA_VERSION: u32 = 2;

/// Program input and output types with a shared table of dimension variables. Decoding recreates each variable once
/// and preserves its diagnostic name.
#[derive(Serialize, Deserialize)]
pub(crate) struct PersistentArraySignature {
    /// Shared dynamic variables numbered by first occurrence across inputs and outputs.
    variables: Vec<SerializedDimensionVariable>,

    /// Logical input array types, which start with the captures.
    logical_input_types: Vec<SerializedArrayType>,

    /// Logical output array types, which end with the hidden final reference states.
    logical_output_types: Vec<SerializedArrayType>,
}

impl PersistentArraySignature {
    /// Encodes logical input and output types with shared dynamic dimension variables numbered by first occurrence. A
    /// `canonical` signature is the stable representation that compilation keys use. It omits the names of the
    /// variables, which only serve diagnostics, and it is not subject to the limits of a portable encoder, so encoding
    /// it does not fail.
    pub(crate) fn encode(
        logical_input_types: &[ArrayType],
        logical_output_types: &[ArrayType],
        canonical: bool,
    ) -> Result<Self, Error> {
        let mut key_encoder = SemanticKeyEncoder::new();
        let mut transport_encoder = SerializationEncoder::new();
        let encoder = if canonical { key_encoder.encoder() } else { &mut transport_encoder };

        let mut encode_types = |types: &[ArrayType]| {
            types.iter().map(|r#type| r#type.encode(encoder)).collect::<Result<Vec<_>, _>>().map_err(|error| {
                Error::Compilation(CompilationError::EncodingFailed {
                    reason: format!("logical array signature: {error}"),
                })
            })
        };

        let logical_input_types = encode_types(logical_input_types)?;
        let logical_output_types = encode_types(logical_output_types)?;
        let variables = if canonical { key_encoder.into_variables() } else { transport_encoder.into_variables() };
        Ok(Self { variables, logical_input_types, logical_output_types })
    }

    /// Decodes input and output types while recreating each shared dynamic dimension variable exactly once.
    pub(crate) fn decode(self) -> Result<(Vec<ArrayType>, Vec<ArrayType>), Error> {
        let decoder = SerializationDecoder::from_variables(self.variables).map_err(|error| {
            Error::Compilation(CompilationError::InvalidPersistentExecutable { reason: error.to_string() })
        })?;

        let decode_types = |types: Vec<SerializedArrayType>| {
            types
                .into_iter()
                .map(|r#type| ArrayType::decode(r#type, &decoder))
                .collect::<Result<Vec<_>, _>>()
                .map_err(|error| {
                    Error::Compilation(CompilationError::InvalidPersistentExecutable { reason: error.to_string() })
                })
        };

        Ok((decode_types(self.logical_input_types)?, decode_types(self.logical_output_types)?))
    }
}

/// Logical mesh and ordered device identities in the transport format, either concrete or positional.
#[derive(PartialEq, Serialize, Deserialize)]
struct PersistentDeviceMesh {
    /// Logical shape and axis kinds of the mesh.
    logical_mesh: LogicalMesh,

    /// Devices in the concrete mesh order.
    devices: Vec<PersistentDevice>,
}

impl PersistentDeviceMesh {
    /// Encodes `mesh` with its concrete device identifiers and process indices, or, when `positional_devices` is set,
    /// with the position of each device in the mesh in place of its identifier and with process indices renumbered by
    /// first occurrence. The positional encoding keeps the logical mesh, the device count, and which positions share a
    /// process (e.g., one process with eight devices and two processes with four devices each differ), but not which
    /// devices and processes those are. Persistent compilation keys use it on the platforms whose executables do not
    /// depend on which devices of the same kinds they run on, and the loading of persisted executables compares meshes
    /// through it.
    fn new(mesh: &DeviceMesh, positional_devices: bool) -> Self {
        let mut processes = Vec::<usize>::new();
        let devices = mesh
            .devices()
            .iter()
            .enumerate()
            .map(|(position, device)| {
                if !positional_devices {
                    return PersistentDevice { id: device.id() as u64, process_index: device.process_index() as u64 };
                }
                let process =
                    processes.iter().position(|process| *process == device.process_index()).unwrap_or_else(|| {
                        processes.push(device.process_index());
                        processes.len() - 1
                    });
                PersistentDevice { id: position as u64, process_index: process as u64 }
            })
            .collect();
        Self { logical_mesh: mesh.logical_mesh().clone(), devices }
    }
}

impl TryFrom<PersistentDeviceMesh> for DeviceMesh {
    type Error = Error;

    fn try_from(value: PersistentDeviceMesh) -> Result<Self, Self::Error> {
        DeviceMesh::new(
            value.logical_mesh,
            value
                .devices
                .into_iter()
                .map(|device| {
                    Ok(Device::new(
                        usize::try_from(device.id).map_err(|_| {
                            Error::Compilation(CompilationError::InvalidPersistentExecutable {
                                reason: format!("value {} does not fit in `usize`", device.id),
                            })
                        })?,
                        usize::try_from(device.process_index).map_err(|_| {
                            Error::Compilation(CompilationError::InvalidPersistentExecutable {
                                reason: format!("value {} does not fit in `usize`", device.process_index),
                            })
                        })?,
                    ))
                })
                .collect::<Result<Vec<_>, Error>>()?,
        )
        .map_err(|error| {
            Error::Compilation(CompilationError::InvalidPersistentExecutable { reason: error.to_string() })
        })
    }
}

/// Persisted form of the [`InvocationMetadata`] fields shared by compilation keys and stored executables.
/// The logical signature and PJRT compilation options are encoded beside it, because a key encodes them canonically
/// (i.e., without the names of dimension variables and with sorted protobuf maps), while a stored executable encodes
/// them so that they decode to what they were. The logical signature and `unread_inputs` determine the hidden extent
/// slots for bounded dynamic dimensions.
#[derive(Serialize, Deserialize)]
pub(super) struct PersistentInvocationMetadata {
    /// Compilation and execution mesh, which is concrete in stored executables and positional in the persistent
    /// compilation keys of the platforms that identify devices by position.
    mesh: PersistentDeviceMesh,

    /// Runtime placements of all logical outputs, including the auto mesh axes that output types never record.
    logical_output_shardings: Vec<Sharding>,

    /// Whether executions commit each program output whatever the commitment of their inputs. Lowerings of the same
    /// module can differ here. For example, placing an array in memory it already occupies lowers to the same module
    /// as the identity but commits the output.
    logical_committed_outputs: Vec<bool>,

    /// Number of leading program inputs supplied by captures.
    capture_count: u64,

    /// Number of leading program outputs exposed in the public result.
    output_count: u64,

    /// Maps caller-owned references to the program inputs that supply their current values and the outputs that supply
    /// any updates.
    reference_states: Vec<ExternalReferenceBinding>,

    /// Executable input slot for each logical input, or `None` for erased arrays.
    input_mapping: Vec<Option<u64>>,

    /// Executable output slot for each logical output, or `None` for erased arrays.
    output_mapping: Vec<Option<u64>>,

    /// Whether each logical input is erased because the executable never reads it, or empty when every input is read.
    unread_inputs: Vec<bool>,

    /// Whether a native ordered I/O slot is present after the array and extent slots.
    ordered_io: bool,

    /// Whether every ordered I/O occurrence is `DeviceOrderedIo`, permitting per-device execution.
    device_ordered_io: bool,

    /// Whether completion includes unordered I/O without a boundary slot.
    unordered_io: bool,

    /// Whether the executable requires the host runtime assertion handler.
    requires_assertion_handler: bool,

    /// Whether the executable takes the index of its target platform as its last input, which the executable of a
    /// module that was lowered for several target platforms does.
    platform_index: bool,

    /// Canonical runtime contracts resolved against the invoking session.
    runtime_requirements: Vec<RuntimeRequirement>,

    /// Donation flags for public inputs.
    donation_flags: Vec<bool>,

    /// Public inputs whose physical layout the compiler chooses, or empty when none is requested.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    automatic_input_layouts: Vec<bool>,

    /// Public outputs whose physical layout the compiler chooses, or empty when none is requested.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    automatic_output_layouts: Vec<bool>,

    /// Array input shardings in executable order.
    executable_input_shardings: Vec<Sharding>,

    /// Execution key recorded during lowering, or [`None`] for programs without embedded kernels.
    kernel_execution_key: Option<KernelExecutionKey>,

    /// Whether the module embeds a native peer call, or absent when it does not.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    has_native_peer_call: bool,
}

impl PersistentInvocationMetadata {
    /// Encodes the contract of `invocation` in its stable format, with the positional encoding of its mesh when
    /// `positional_devices` is set (refer to [`PersistentDeviceMesh::new`]).
    pub(super) fn encode(invocation: &InvocationMetadata, positional_devices: bool) -> Result<Self, Error> {
        let boundary_mapping = invocation.boundary_mapping();
        Ok(Self {
            mesh: PersistentDeviceMesh::new(invocation.mesh(), positional_devices),
            logical_output_shardings: invocation.logical_output_shardings().to_vec(),
            logical_committed_outputs: invocation.logical_committed_outputs().to_vec(),
            capture_count: invocation.capture_count() as u64,
            output_count: invocation.output_count() as u64,
            reference_states: invocation.reference_states().to_vec(),
            input_mapping: persistent_mapping(boundary_mapping.input_mapping())?,
            output_mapping: persistent_mapping(boundary_mapping.output_mapping())?,
            unread_inputs: boundary_mapping.unread_inputs().to_vec(),
            ordered_io: boundary_mapping.has_ordered_io(),
            device_ordered_io: boundary_mapping.has_device_ordered_io(),
            unordered_io: boundary_mapping.has_unordered_io(),
            requires_assertion_handler: boundary_mapping.requires_assertion_handler(),
            platform_index: boundary_mapping.platform_index_input_index().is_some(),
            runtime_requirements: invocation.runtime_requirements().to_vec(),
            donation_flags: invocation.donation_flags().to_vec(),
            automatic_input_layouts: invocation.automatic_input_layouts().to_vec(),
            automatic_output_layouts: invocation.automatic_output_layouts().to_vec(),
            executable_input_shardings: invocation.executable_input_shardings().to_vec(),
            kernel_execution_key: invocation.kernel_execution_key().cloned(),
            has_native_peer_call: invocation.has_native_peer_call(),
        })
    }

    /// Decodes this contract and validates it against the logical signature that was stored beside it and against the
    /// loading `target`, without trusting any of it, because executions trust the result. Returns `None` when the
    /// contract is valid for another target configuration than this one (i.e., other kernel execution facts, device
    /// kinds, or devices) or for another mesh than `requester_mesh`, so that the caller compiles the program instead.
    ///
    /// # Parameters
    ///
    ///   - `requester_mesh`: Mesh of the program that requests the executable, which replaces the stored mesh when the
    ///     two have the same encoding in persistent compilation keys, or [`None`] to keep the stored mesh. Every check
    ///     below that involves the mesh uses the resulting mesh.
    ///   - `signature`: Logical input and output types of the executable.
    ///   - `compilation_options`: Options that the executable is loaded with and that the result records.
    ///   - `output_device_assignment`: How an invocation of the executable assigns its output devices.
    ///   - `identity`: Identity of the target and of the compiler that the executable was compiled for.
    ///   - `target`: Target of the session that loads the executable.
    fn decode(
        self,
        requester_mesh: Option<&DeviceMesh>,
        signature: PersistentArraySignature,
        compilation_options: PjrtCompilationOptions,
        output_device_assignment: OutputDeviceAssignment,
        identity: &TargetIdentity,
        target: &Target,
    ) -> Result<Option<InvocationMetadata>, Error> {
        let stored_mesh = DeviceMesh::try_from(self.mesh)?;
        let mesh = match requester_mesh {
            Some(requester_mesh) => {
                let positional_devices = identity.identifies_devices_by_position();
                if PersistentDeviceMesh::new(&stored_mesh, positional_devices)
                    != PersistentDeviceMesh::new(requester_mesh, positional_devices)
                {
                    return Ok(None);
                }
                requester_mesh.clone()
            }
            None => stored_mesh,
        };

        let runtime_requirements = normalize_runtime_requirements(self.runtime_requirements)?;

        let device_kinds = match target.mesh_device_kinds(&mesh) {
            Err(CompilationError::UnknownTargetDevice { .. }) => return Ok(None),
            result => result?,
        };

        if let Some(expected) = &self.kernel_execution_key {
            let actual = crate::kernels::KernelExecutionFacts::from_target(target, &mesh)?.execution_key()?;
            if expected != &actual {
                return Ok(None);
            }
        }

        let capture_count =
            usize::try_from(self.capture_count).map_err(|_| CompilationError::InvalidPersistentExecutable {
                reason: format!("value {} does not fit in `usize`", self.capture_count),
            })?;

        let output_count =
            usize::try_from(self.output_count).map_err(|_| CompilationError::InvalidPersistentExecutable {
                reason: format!("value {} does not fit in `usize`", self.output_count),
            })?;

        let reference_states = self.reference_states;
        if !reference_states.is_empty() && !target.is_participating_mesh(&mesh) {
            return Err(CompilationError::InvalidPersistentExecutable {
                reason: "reference-state mesh does not include an addressable device of this process".into(),
            }
            .into());
        }

        if identity.device_kinds() != device_kinds
            || mesh
                .devices()
                .iter()
                .any(|device| target.device(device.id()).is_none_or(|live| live.device() != *device))
        {
            return Ok(None);
        }

        // Lowering admits reference states by the same rules, which are checked again here with its errors.
        let (logical_input_types, logical_output_types) = signature.decode()?;
        let reference_state_input_indices = InvocationMetadata::reference_state_input_indices(
            &reference_states,
            &logical_input_types,
            capture_count,
            output_count,
            logical_output_types.len(),
        )
        .map_err(|error| CompilationError::InvalidPersistentExecutable { reason: error.to_string() })?;

        if capture_count > logical_input_types.len()
            || self.donation_flags.len() != logical_input_types.len() - capture_count
        {
            return Err(CompilationError::InvalidPersistentExecutable {
                reason: "capture or donation metadata has an invalid arity".into(),
            }
            .into());
        }

        let automatic_input_layouts = decode_automatic_layouts(
            self.automatic_input_layouts,
            &logical_input_types[capture_count..],
            BoundarySide::Input,
        )
        .map_err(|reason| CompilationError::InvalidPersistentExecutable { reason })?;

        let automatic_output_layouts = decode_automatic_layouts(
            self.automatic_output_layouts,
            &logical_output_types[..output_count],
            BoundarySide::Output,
        )
        .map_err(|reason| CompilationError::InvalidPersistentExecutable { reason })?;

        for &input_index in &reference_state_input_indices {
            let input_type = &logical_input_types[input_index];
            if input_type.static_shape().is_some() {
                continue;
            }

            if input_type.sharding().is_some_and(|sharding| !sharding.is_replicated()) {
                return Err(CompilationError::InvalidPersistentExecutable {
                    reason: format!(
                        "bounded dynamic reference-state input {input_index} logical sharding is not replicated",
                    ),
                }
                .into());
            }

            if !target.is_fully_addressable_single_process_mesh(&mesh) {
                return Err(CompilationError::InvalidPersistentExecutable {
                    reason: format!(
                        "bounded dynamic reference-state input {input_index} requires a fully addressable \
                         single-process mesh",
                    ),
                }
                .into());
            }
        }

        if self.device_ordered_io && !self.ordered_io {
            return Err(CompilationError::InvalidPersistentExecutable {
                reason: "device-ordered I/O metadata requires an ordered boundary slot".into(),
            }
            .into());
        }

        for (required, identifier) in
            [(self.requires_assertion_handler, "ryft.assert"), (self.ordered_io, ORDERED_IO_RUNTIME_IDENTIFIER)]
        {
            if required && !runtime_requirements.contains(&RuntimeRequirement::builtin(identifier)) {
                return Err(CompilationError::InvalidPersistentExecutable {
                    reason: format!("effect metadata requires runtime extension `{identifier}` with ABI version 1"),
                }
                .into());
            }
        }

        // Lowering records which inputs the executable never reads. An erased slot can also represent a read input
        // without a buffer. Each unread input must have a static shape and back no reference state. After checking
        // these conditions, rebuild the boundary mapping including the hidden extent slots and check the saved array
        // slots.
        let unread_inputs = self.unread_inputs;
        if !unread_inputs.is_empty()
            && (unread_inputs.len() != logical_input_types.len()
                || unread_inputs.iter().zip(&logical_input_types).enumerate().any(|(index, (is_unread, r#type))| {
                    *is_unread && (r#type.static_shape().is_none() || reference_state_input_indices.contains(&index))
                }))
        {
            return Err(CompilationError::InvalidPersistentExecutable {
                reason: "unread input metadata does not match the logical inputs".into(),
            }
            .into());
        }

        let boundary_mapping = BoundaryMapping::new(logical_input_types.as_slice(), logical_output_types.as_slice())
            .with_unread_inputs(&unread_inputs)
            .with_effects(self.ordered_io, self.unordered_io, self.requires_assertion_handler, self.device_ordered_io);
        let boundary_mapping =
            if self.platform_index { boundary_mapping.with_platform_index() } else { boundary_mapping };
        if persistent_mapping(boundary_mapping.input_mapping())? != self.input_mapping
            || persistent_mapping(boundary_mapping.output_mapping())? != self.output_mapping
        {
            return Err(CompilationError::InvalidPersistentExecutable {
                reason: "executable signature does not match logical input and output types".into(),
            }
            .into());
        }

        if logical_input_types
            .iter()
            .chain(logical_output_types.iter())
            .filter_map(ArrayType::sharding)
            .any(|sharding| !sharding.mesh().has_same_topology(mesh.logical_mesh()))
        {
            return Err(CompilationError::InvalidPersistentExecutable {
                reason: "input or output sharding mesh does not match executable mesh".into(),
            }
            .into());
        }

        let executable_input_shardings = self.executable_input_shardings;
        if executable_input_shardings
            .iter()
            .any(|sharding| !sharding.mesh().has_same_topology(mesh.logical_mesh()))
        {
            return Err(CompilationError::InvalidPersistentExecutable {
                reason: "input sharding mesh does not match executable mesh".into(),
            }
            .into());
        }

        let logical_output_shardings = self.logical_output_shardings;
        if logical_output_shardings.len() != logical_output_types.len()
            || logical_output_types.iter().zip(&logical_output_shardings).any(|(output_type, sharding)| {
                !sharding.mesh().has_same_topology(mesh.logical_mesh())
                    || output_type
                        .sharding()
                        .is_some_and(|type_sharding| *type_sharding != sharding.without_auto_axes())
            })
        {
            return Err(CompilationError::InvalidPersistentExecutable {
                reason: "output shardings do not match the output types or the executable mesh".into(),
            }
            .into());
        }

        if self.logical_committed_outputs.len() != logical_output_types.len() {
            return Err(CompilationError::InvalidPersistentExecutable {
                reason: "output commitment metadata does not match the output count".into(),
            }
            .into());
        }

        if executable_input_shardings.len() != boundary_mapping.input_array_count() {
            return Err(CompilationError::InvalidPersistentExecutable {
                reason: "executable input shardings do not match the executable array input count".into(),
            }
            .into());
        }

        // Lowering derives the hidden final state of a reference from its input, so these hold for every lowering
        // and are only checked here.
        for (state, &input_index) in reference_states.iter().zip(&reference_state_input_indices) {
            let executable_input_index = boundary_mapping.input_mapping()[input_index].ok_or_else(|| {
                CompilationError::InvalidPersistentExecutable {
                    reason: "reference-state input is erased from the executable boundary".into(),
                }
            })?;

            let input_type = &logical_input_types[input_index];
            let executable_sharding = &executable_input_shardings[executable_input_index];
            if input_type.static_shape().is_none() && !executable_sharding.is_replicated() {
                return Err(CompilationError::InvalidPersistentExecutable {
                    reason: format!(
                        "bounded dynamic reference-state input {input_index} executable input sharding is not \
                         replicated",
                    ),
                }
                .into());
            }

            if executable_sharding.rank() != input_type.rank()
                || input_type.sharding().is_some_and(|sharding| *sharding != executable_sharding.without_auto_axes())
            {
                return Err(CompilationError::InvalidPersistentExecutable {
                    reason: format!(
                        "reference-state input {input_index} logical sharding does not match its executable input \
                         sharding",
                    ),
                }
                .into());
            }

            if let Some(output_index) = state.output_index() {
                if let ReferenceSource::Input { index } = state.source()
                    && automatic_input_layouts.get(index) == Some(&true)
                {
                    return Err(CompilationError::InvalidPersistentExecutable {
                        reason: format!("mutated reference-state input {input_index} requests an automatic layout"),
                    }
                    .into());
                }

                boundary_mapping.output_mapping()[output_index].ok_or_else(|| {
                    CompilationError::InvalidPersistentExecutable {
                        reason: "reference-state output is erased from the executable boundary".into(),
                    }
                })?;

                let output_type = &logical_output_types[output_index];
                if output_type.sharding().is_some_and(|sharding| *sharding != executable_sharding.without_auto_axes()) {
                    return Err(CompilationError::InvalidPersistentExecutable {
                        reason: format!(
                            "reference-state output {output_index} logical sharding does not match state input \
                             {input_index}",
                        ),
                    }
                    .into());
                }

                if input_type != output_type {
                    return Err(CompilationError::InvalidPersistentExecutable {
                        reason: "reference-state output is not type-compatible with its input".into(),
                    }
                    .into());
                }
            }
        }

        Ok(Some(
            InvocationMetadata::new(
                compilation_options,
                mesh,
                logical_input_types.into(),
                logical_output_types.into(),
                logical_output_shardings.into(),
                None,
                self.logical_committed_outputs.into(),
                capture_count,
                output_count,
                reference_states.into(),
                boundary_mapping,
                runtime_requirements.into(),
                self.donation_flags.into(),
                executable_input_shardings.into(),
                output_device_assignment,
                self.kernel_execution_key,
            )
            .with_automatic_layouts(automatic_input_layouts.into(), automatic_output_layouts.into())
            .with_native_peer_call(self.has_native_peer_call),
        ))
    }
}

impl CompiledProgram {
    /// Serializes the executable and its versioned invocation contract, or returns `None` when PJRT does not support
    /// executable serialization or when the executable takes a platform index, whose value the envelope does not
    /// record. This envelope carries no authority. The disk cache authenticates fresh compiler output separately.
    pub(crate) fn serialize(&self) -> Result<Option<Vec<u8>>, Error> {
        if self.invocation().boundary_mapping().platform_index_input_index().is_some() {
            return Ok(None);
        }

        let executable = match self.executable().executable() {
            Ok(executable) => executable,
            Err(ryft_pjrt::Error::Unimplemented { .. }) => return Ok(None),
            Err(error) => return Err(error.into()),
        };

        let serialized = match executable.serialize() {
            Ok(serialized) => serialized,
            Err(ryft_pjrt::Error::Unimplemented { .. }) => return Ok(None),
            Err(error) => return Err(error.into()),
        };

        let invocation = self.invocation();
        let device_assignment = self.executable().device_assignment()?;
        let metadata = PersistentExecutableMetadata {
            schema_version: PERSISTENT_EXECUTABLE_SCHEMA_VERSION,
            compilation_options: invocation.pjrt_compilation_options().encode_to_vec(),
            signature: PersistentArraySignature::encode(
                invocation.logical_input_types(),
                invocation.logical_output_types(),
                false,
            )?,
            invocation: PersistentInvocationMetadata::encode(invocation, false)?,
            output_device_assignment: invocation.output_device_assignment(),
            identity: self.target_identity().clone(),
            replica_count: device_assignment.replica_count() as u64,
            partition_count: device_assignment.computation_count() as u64,
            device_assignment: flatten_device_assignment(&device_assignment)?,
            compilation_duration_nanoseconds: self
                .compilation_duration()
                .map(|duration| duration.as_nanos())
                .map(|nanoseconds| u64::try_from(nanoseconds).unwrap_or(u64::MAX)),
        };

        metadata.to_envelope(serialized.data()).map(Some)
    }
}

impl Session {
    /// Checks a disk entry against the live request before decoding even the envelope header. The public disk
    /// restoration hook can receive arbitrary bytes, so derive the digest here independently of the filename.
    pub(super) fn restore_authenticated_program<'b>(
        &self,
        program: &LoweredProgram,
        key: &CacheKey,
        bytes: &'b [u8],
    ) -> Result<Option<(CompiledProgram, &'b [u8])>, Error> {
        let digest = Sha256::digest(program.persistent_compilation_key()?);
        let Some(payload) = key.open(Purpose::Executable, &digest, bytes) else { return Ok(None) };
        Ok(self.restore_for_lowering(program, payload)?.map(|compiled| (compiled, payload)))
    }

    /// Restores an ordinary envelope supplied by an explicit caller or a peer. These bytes can never use a private
    /// launcher, even when the requesting program has one.
    pub(crate) fn restore_compiled_program(
        &self,
        program: &LoweredProgram,
        bytes: &[u8],
    ) -> Result<Option<CompiledProgram>, Error> {
        if !program.invocation().kernel_runtimes().is_empty() {
            return Ok(None);
        }
        self.restore_for_lowering(program, bytes)
    }

    /// Restores the executable that `program` requests from an envelope that has passed the checks for its source.
    /// Only an authenticated disk entry can reach this function with a private launcher. Unsupported schemas, PJRT
    /// loading, and contracts that cannot serve `program` return `None`. Malformed supported metadata returns an error.
    ///
    /// The persistent compilation key identifies devices by their positions in the mesh on the platforms of
    /// [`TargetIdentity::identifies_devices_by_position`], so the envelope may have been written for other devices
    /// of the same kinds than those of `program`. The envelope keeps the concrete contract of its writer, and this
    /// function compares everything that the key covers with `program` again before it takes anything from `program`.
    /// The target identity (i.e., the platform and its version, the device kinds by position, the compiler identity,
    /// and the canonical XLA flags) must equal that of `program`. The stored compilation options must have the same
    /// persistent encoding as those of `program`, which keeps the replica and computation counts, the partitioning
    /// mode, and every option that changes generated code. The stored mesh must have the same persistent encoding as
    /// the mesh of `program`, which keeps the logical mesh, the device count, and which positions share a process, and
    /// also the device identifiers on the other platforms. The logical signature, shardings, slot mapping, reference
    /// states, effects, and runtime requirements come from the envelope and are validated as for any envelope, and the
    /// cache compares them with `program` afterwards.
    ///
    /// Only the concrete devices and processes of the mesh and the compilation options are then taken from `program`.
    /// Taking the devices is safe, because on these platforms an executable depends on its devices only through their
    /// positions, kinds, and processes, which were compared, and PJRT loads it for the device assignment of the options
    /// that it receives. The device checks of the stored contract (i.e., that the devices are live, have the recorded
    /// kinds, and admit its reference states) and its kernel execution facts are evaluated for that mesh, and the
    /// device assignment of the loaded executable must equal the one that the options of `program` request. Taking the
    /// options is safe, because they differ from the stored ones only in which devices they assign and in options that
    /// do not change generated code, so a restored executable also stops writing the diagnostics that its writer
    /// requested. On the other platforms the compared meshes are equal, so nothing changes but the options.
    ///
    /// A `program` without a target identity cannot be compiled by this process, so restoring an executable for it
    /// fails with [`ProgramError::UnsupportedOperation`](ryft_core::ProgramError::UnsupportedOperation) before the
    /// envelope is read.
    fn restore_for_lowering(&self, program: &LoweredProgram, bytes: &[u8]) -> Result<Option<CompiledProgram>, Error> {
        let identity = program.required_identity()?;

        let Some((metadata, executable_bytes)) = self.read_persisted_executable(bytes)? else {
            return Ok(None);
        };

        if *identity != metadata.identity {
            return Ok(None);
        }

        let positional_devices = metadata.identity.identifies_devices_by_position();
        let invocation = program.invocation();

        if metadata.compilation_options()?.encode_persistent(positional_devices)
            != invocation.pjrt_compilation_options().encode_persistent(positional_devices)
        {
            return Ok(None);
        }

        self.load_persisted_executable(
            metadata,
            executable_bytes,
            Some(invocation),
            invocation.pjrt_compilation_options().clone(),
            invocation.kernel_runtimes().to_vec(),
        )
    }

    /// Loads the executable of an envelope with the contract and the devices that it was written with, for
    /// callers that have no lowering to bind it to and validate the result themselves. Unsupported schemas, target
    /// configurations, and PJRT loading return `None`. Malformed supported metadata returns an error. Only a locally
    /// compiled standalone kernel can supply `kernel_runtime`. External artifacts must come from a trusted source.
    pub(crate) fn load_compiled_program(
        &self,
        bytes: &[u8],
        kernel_runtime: Option<KernelRuntime>,
    ) -> Result<Option<CompiledProgram>, Error> {
        let Some((metadata, executable_bytes)) = self.read_persisted_executable(bytes)? else {
            return Ok(None);
        };
        let compilation_options = metadata.compilation_options()?;
        self.load_persisted_executable(
            metadata,
            executable_bytes,
            None,
            compilation_options,
            kernel_runtime.into_iter().collect(),
        )
    }

    /// Reads the metadata record and the serialized executable from the envelope `bytes`. Returns `None` for an
    /// envelope of another format or schema, and for one that another platform, platform version, compiler, or set
    /// of XLA flags wrote than those of this session.
    fn read_persisted_executable<'b>(
        &self,
        bytes: &'b [u8],
    ) -> Result<Option<(PersistentExecutableMetadata, &'b [u8])>, Error> {
        let Some((metadata, executable_bytes)) = PersistentExecutableMetadata::from_envelope(bytes)? else {
            return Ok(None);
        };

        let target = self.target()?;
        let identity = &metadata.identity;

        // The identity records canonical flags, so executables written under other diagnostic flags still load.
        let xla_flags = TargetIdentity::canonical_xla_flags(&std::env::var("XLA_FLAGS").unwrap_or_default());
        if identity.platform_name() != target.platform_name()
            || identity.platform_version() != target.platform_version()
            || identity.compiler_identity() != COMPILER_IDENTITY.as_str()
            || identity.xla_flags() != xla_flags
        {
            return Ok(None);
        }

        Ok(Some((metadata, executable_bytes)))
    }

    /// Validates the contract of `metadata` and loads its executable from `executable_bytes` with
    /// `compilation_options`, on the devices of `request` when one is provided and on the stored devices otherwise. The
    /// target, the runtime contracts, and the mapping from logical values to executable slots are validated before the
    /// native PJRT executable bytes are loaded. Returns `None` when the contract is valid for another target
    /// configuration than this one.
    fn load_persisted_executable(
        &self,
        metadata: PersistentExecutableMetadata,
        executable_bytes: &[u8],
        request: Option<&InvocationMetadata>,
        compilation_options: PjrtCompilationOptions,
        kernel_runtimes: Vec<KernelRuntime>,
    ) -> Result<Option<CompiledProgram>, Error> {
        let target = self.target()?;
        let identity = metadata.identity;

        let Some(invocation) = metadata.invocation.decode(
            request.map(InvocationMetadata::mesh),
            metadata.signature,
            compilation_options,
            metadata.output_device_assignment,
            &identity,
            target,
        )?
        else {
            return Ok(None);
        };

        let replica_count =
            usize::try_from(metadata.replica_count).map_err(|_| CompilationError::InvalidPersistentExecutable {
                reason: format!("value {} does not fit in `usize`", metadata.replica_count),
            })?;
        let partition_count =
            usize::try_from(metadata.partition_count).map_err(|_| CompilationError::InvalidPersistentExecutable {
                reason: format!("value {} does not fit in `usize`", metadata.partition_count),
            })?;
        let device_count = invocation.mesh().device_count();
        if replica_count.checked_mul(partition_count) != Some(device_count)
            || metadata.device_assignment.len() != device_count
        {
            return Err(CompilationError::InvalidPersistentExecutable {
                reason: "device assignment does not match executable mesh".into(),
            }
            .into());
        }

        let invocation = invocation.with_kernel_runtimes(kernel_runtimes);
        if let Some(request) = request
            && !request.kernel_runtimes().is_empty()
            && request.incompatible_field(&invocation).is_some()
        {
            return Ok(None);
        }

        // Loading an executable may resolve its custom-call target. Only a live verified request or the original
        // in-memory standalone kernel can supply a private runtime.
        self.runtimes()
            .ensure_with_kernels(invocation.runtime_requirements(), invocation.kernel_runtimes())?;
        let executable = self.client().deserialize_and_load_executable(
            executable_bytes,
            Some(invocation.pjrt_compilation_options()),
            &LoadOptions::default(),
        )?;

        let boundary_mapping = invocation.boundary_mapping();
        let output_element_types = executable.executable()?.output_element_types()?;
        if output_element_types.len() != boundary_mapping.executable_output_count()
            || boundary_mapping
                .ordered_io_output_index()
                .is_some_and(|index| output_element_types[index] != BufferType::Token)
        {
            return Err(CompilationError::InvalidPersistentExecutable {
                reason: "effect signature does not match executable outputs".into(),
            }
            .into());
        }

        // PJRT assigns the devices of the options that it loads with. Options without an assignment (i.e., those of
        // portable executables) leave the assignment to PJRT, which assigns the devices that the writer recorded.
        let expected_device_assignment = match invocation
            .pjrt_compilation_options()
            .executable_build_options
            .as_ref()
            .and_then(|options| options.device_assignment.as_ref())
        {
            Some(assignment) => {
                let (Ok(replica_count), Ok(computation_count)) =
                    (usize::try_from(assignment.replica_count), usize::try_from(assignment.computation_count))
                else {
                    return Ok(None);
                };

                if assignment.computation_devices.len() != computation_count {
                    return Ok(None);
                }

                // The proto groups devices by computation. Iterate by replica first to match
                // `flatten_device_assignment`.
                let Some(devices) = (0..replica_count)
                    .flat_map(|replica| {
                        assignment.computation_devices.iter().map(move |devices| {
                            devices.replica_device_ids.get(replica).and_then(|device| u64::try_from(*device).ok())
                        })
                    })
                    .collect::<Option<Vec<_>>>()
                else {
                    return Ok(None);
                };

                devices
            }
            None => metadata.device_assignment,
        };

        let device_assignment = executable.device_assignment()?;
        if device_assignment.replica_count() != replica_count
            || device_assignment.computation_count() != partition_count
            || flatten_device_assignment(&device_assignment)? != expected_device_assignment
        {
            return Ok(None);
        }

        let compilation_duration = metadata.compilation_duration_nanoseconds.map(Duration::from_nanos);

        Ok(Some(CompiledProgram::from_loaded_executable(
            executable,
            invocation,
            identity.into(),
            compilation_duration,
        )?))
    }
}

/// Metadata record stored before the serialized PJRT executable bytes.
#[derive(Serialize, Deserialize)]
struct PersistentExecutableMetadata {
    /// Version of this persistent record schema.
    schema_version: u32,

    /// Protobuf encoding of the complete PJRT compilation options.
    compilation_options: Vec<u8>,

    /// Logical array types with shared dynamic dimension variables.
    signature: PersistentArraySignature,

    /// Invocation contract of the executable.
    invocation: PersistentInvocationMetadata,

    /// How a detached invocation assigns output devices. It belongs to each request for the executable, so it is not
    /// part of the compilation key.
    output_device_assignment: OutputDeviceAssignment,

    /// Identity of the target and of the compiler that the loading session must have.
    identity: TargetIdentity,

    /// Number of executable replicas in the device assignment.
    replica_count: u64,

    /// Number of computation partitions per executable replica.
    partition_count: u64,

    /// Flattened device IDs ordered by replica first and by partition second.
    device_assignment: Vec<u64>,

    /// Original PJRT compilation duration in nanoseconds, saturating at the maximum `u64` value.
    compilation_duration_nanoseconds: Option<u64>,
}

impl PersistentExecutableMetadata {
    /// Reads the metadata record and the serialized executable from the envelope `bytes`. Returns `None` for an
    /// envelope of another format or schema.
    fn from_envelope(bytes: &[u8]) -> Result<Option<(Self, &[u8])>, Error> {
        let Some(envelope) = PersistentEnvelope::read(PERSISTENT_EXECUTABLE_MAGIC, bytes).map_err(|error| {
            CompilationError::InvalidPersistentExecutable {
                reason: match error {
                    PersistentEnvelopeError::MissingHeader => "missing persistent executable header".into(),
                    PersistentEnvelopeError::UnrepresentableRecordLength { length } => {
                        format!("value {length} does not fit in `usize`")
                    }
                    PersistentEnvelopeError::TruncatedRecord => "persistent executable metadata is truncated".into(),
                },
            }
        })?
        else {
            return Ok(None);
        };

        let metadata: Self = serde_json::from_slice(envelope.record()).map_err(|error| {
            CompilationError::InvalidPersistentExecutable { reason: format!("failed to decode metadata: {error}") }
        })?;

        if metadata.schema_version != PERSISTENT_EXECUTABLE_SCHEMA_VERSION {
            return Ok(None);
        }

        Ok(Some((metadata, envelope.payload())))
    }

    /// Writes the envelope of this metadata record and the serialized `executable`.
    fn to_envelope(&self, executable: &[u8]) -> Result<Vec<u8>, Error> {
        let metadata = serde_json::to_vec(self).map_err(|error| {
            Error::Compilation(CompilationError::EncodingFailed {
                reason: format!("persistent executable metadata: {error}"),
            })
        })?;
        Ok(PersistentEnvelope::write(PERSISTENT_EXECUTABLE_MAGIC, metadata.as_slice(), executable))
    }

    /// Decodes the PJRT compilation options that the executable of this record was compiled with.
    fn compilation_options(&self) -> Result<PjrtCompilationOptions, Error> {
        PjrtCompilationOptions::decode(self.compilation_options.as_slice()).map_err(|error| {
            Error::Compilation(CompilationError::InvalidPersistentExecutable {
                reason: format!("failed to decode compilation options: {error}"),
            })
        })
    }
}

/// Versioned envelope that the stored executables of this module and the exported functions of
/// [`export`](crate::export) share. An envelope consists of a fixed magic header that identifies its format, the
/// little-endian `u64` length of a JSON record, that record, and an opaque payload that extends to the end of the
/// bytes. Each format decodes and validates its own record and payload.
pub(crate) struct PersistentEnvelope<'b> {
    /// Encoded JSON record that follows the header.
    record: &'b [u8],

    /// Opaque payload that follows the record.
    payload: &'b [u8],
}

impl<'b> PersistentEnvelope<'b> {
    /// Splits the envelope `bytes` of the format that `magic` identifies into its record and its payload. Returns
    /// `None` when the bytes have a complete header with another magic, which is an envelope of another format.
    pub(crate) fn read(magic: &[u8; 8], bytes: &'b [u8]) -> Result<Option<Self>, PersistentEnvelopeError> {
        let header_size = magic.len() + size_of::<u64>();
        if bytes.len() < header_size {
            return Err(PersistentEnvelopeError::MissingHeader);
        }

        if &bytes[..magic.len()] != magic {
            return Ok(None);
        }

        let length = u64::from_le_bytes(bytes[magic.len()..header_size].try_into().unwrap());
        let record_size =
            usize::try_from(length).map_err(|_| PersistentEnvelopeError::UnrepresentableRecordLength { length })?;
        let record_end = header_size
            .checked_add(record_size)
            .filter(|record_end| *record_end <= bytes.len())
            .ok_or(PersistentEnvelopeError::TruncatedRecord)?;

        Ok(Some(Self { record: &bytes[header_size..record_end], payload: &bytes[record_end..] }))
    }

    /// Writes the envelope of the format that `magic` identifies with the encoded `record` and the `payload`.
    pub(crate) fn write(magic: &[u8; 8], record: &[u8], payload: &[u8]) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(magic.len() + size_of::<u64>() + record.len() + payload.len());
        bytes.extend_from_slice(magic);
        bytes.extend_from_slice(&(record.len() as u64).to_le_bytes());
        bytes.extend_from_slice(record);
        bytes.extend_from_slice(payload);
        bytes
    }

    /// Returns the encoded JSON record of this envelope.
    pub(crate) fn record(&self) -> &'b [u8] {
        self.record
    }

    /// Returns the payload of this envelope.
    pub(crate) fn payload(&self) -> &'b [u8] {
        self.payload
    }
}

/// Reason for which [`PersistentEnvelope::read`] cannot split bytes into an envelope. Each format reports it with
/// its own error.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum PersistentEnvelopeError {
    /// The bytes are shorter than the magic header and the record length.
    MissingHeader,

    /// The record length does not fit in `usize`.
    UnrepresentableRecordLength { length: u64 },

    /// The record extends past the end of the bytes.
    TruncatedRecord,
}

/// Device identity used to reconstruct a concrete mesh without retaining live PJRT handles, or the positional identity
/// of a device in a mesh.
#[derive(PartialEq, Serialize, Deserialize)]
struct PersistentDevice {
    /// Global PJRT device identifier, or the position of the device in its mesh.
    id: u64,

    /// Index of the process that owns this device, or the rank of that process among the processes of the mesh by
    /// first occurrence.
    process_index: u64,
}

/// Converts executable slot indices from an in-memory boundary mapping to their stable persistent representation.
pub(crate) fn persistent_mapping(mapping: &[Option<usize>]) -> Result<Vec<Option<u64>>, Error> {
    mapping
        .iter()
        .map(|index| {
            index
                .map(|index| {
                    u64::try_from(index).map_err(|_| {
                        Error::Compilation(CompilationError::EncodingFailed {
                            reason: format!("executable signature index {index} does not fit in `u64`"),
                        })
                    })
                })
                .transpose()
        })
        .collect()
}

/// Decodes the layout requests of the public inputs or outputs of a persisted executable or exported function.
pub(crate) fn decode_automatic_layouts(
    flags: Vec<bool>,
    types: &[ArrayType],
    side: BoundarySide,
) -> Result<Vec<bool>, String> {
    if !flags.is_empty() && flags.len() != types.len() {
        return Err(format!("the automatic {side} layout flags do not match the public {side} count"));
    }

    for (index, (&automatic, r#type)) in flags.iter().zip(types).enumerate() {
        if !automatic {
            continue;
        }

        if r#type.layout().is_some() {
            return Err(format!("public {side} {index} requests both an automatic layout and an explicit layout"));
        }

        if side == BoundarySide::Output && r#type.rank() > 1 && r#type.static_shape().is_none() {
            return Err(format!(
                "public output {index} requests an automatic layout for a dynamic shape of rank greater than one",
            ));
        }
    }

    Ok(if flags.contains(&true) { flags } else { Vec::new() })
}

/// Returns the device IDs of `assignment` ordered by replica first and by computation partition second.
fn flatten_device_assignment(assignment: &DeviceAssignment) -> Result<Vec<u64>, Error> {
    let mut devices = Vec::with_capacity(assignment.replica_count() * assignment.computation_count());
    for replica in 0..assignment.replica_count() {
        for partition in 0..assignment.computation_count() {
            devices.push(assignment.device_id(replica, partition)? as u64);
        }
    }
    Ok(devices)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    #[cfg(unix)]
    use std::fs::{Permissions, set_permissions, write};
    #[cfg(unix)]
    use std::os::unix::fs::PermissionsExt;

    use pretty_assertions::assert_eq;
    use tempfile::tempdir;

    use ryft_core::{
        AddOperation, ArrayReference, AssertOperation, CompilationCacheDomain, CompilationDomain, CompilationTracer,
        CompiledFunction as CoreCompiledFunction, DataType, Dimension, DimensionBounds, DimensionVariable, DiskCache,
        Error as CoreError, FlatProgram, Layout, Memory, MeshAxis, MeshAxisType, Place, Placeholder, Placement,
        PrintOperation, ProgramBuilder, ProgramError, ReferenceAddUpdateOperation, ReferenceReadOperation,
        ReferenceType, Shape, ShardingDimension, Sin, StagedFunction as CoreStagedFunction, TiledLayout, Typed,
        ValueProjection,
    };
    use ryft_pjrt::protos::{OptionOverride, OptionValue};
    use ryft_pjrt::{BufferSpecification, Error as PjrtError};

    #[cfg(unix)]
    use ryft_core::FileSystemPath;

    use crate::compilation::functions::{compile, stage};
    use crate::compilation::options::CompilationOptions;
    use crate::compilation::tests::{OutputAssignmentFixture, external_reference_read_program};
    use crate::sessions::targets::tests::target as test_target;
    use crate::sessions::tests::{
        domain_mesh, f32_scalar, f64_vector, program_array, read_first_shard, replicated_scalar_type,
        replicated_vector_type,
    };
    use crate::tests::{cpu_client, execution_client, session_with_print_capture, values_to_bytes};
    use crate::{
        Array, Constant, FromPjrt, KernelExecutionFacts, LoweringOptions, Operation, ProgramLoweringExtension,
        Reference, RuntimeError, ToPjrt, Type, Value,
    };

    use super::*;

    /// Decodes the metadata and native executable payload of a serialized executable envelope.
    fn decode_envelope(bytes: &[u8]) -> (PersistentExecutableMetadata, &[u8]) {
        PersistentExecutableMetadata::from_envelope(bytes).unwrap().unwrap()
    }

    /// Encodes a serialized executable envelope from a metadata record and native executable bytes.
    fn encode_envelope(metadata: &PersistentExecutableMetadata, executable: &[u8]) -> Vec<u8> {
        metadata.to_envelope(executable).unwrap()
    }

    #[test]
    fn test_persistent_array_signature_encode() {
        let batch = DimensionVariable::new("batch", DimensionBounds::non_negative(Some(4)).unwrap());
        let width = DimensionVariable::new("width", DimensionBounds::non_negative(Some(8)).unwrap());
        let input_types = [
            ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(width), Dimension::Static(2)]))
                .with_layout(Layout::Tiled(TiledLayout::new(vec![0, 1], vec![]))),
            ArrayType::new(DataType::Zero, Shape::new(vec![Dimension::Dynamic(batch.clone())]))
                .with_memory(Memory::Host { pinned: true }),
        ];
        let output_types = [ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(batch)]))];

        // Variables are shared between inputs and outputs and numbered by first occurrence. A bounded dynamic type may
        // carry an explicit layout.
        let signature = PersistentArraySignature::encode(&input_types, &output_types, false).unwrap();
        assert_eq!(
            serde_json::to_value(&signature).unwrap(),
            serde_json::json!({
                "variables": [
                    {"name": "width", "lower": 0, "upper": 8},
                    {"name": "batch", "lower": 0, "upper": 4},
                ],
                "logical_input_types": [
                    {
                        "data_type": "F32",
                        "shape": [{"Dynamic": 0}, {"Static": 2}],
                        "layout": {"Tiled": {"minor_to_major": [0, 1], "tiles": []}},
                        "memory": "Device",
                        "sharding": null,
                    },
                    {
                        "data_type": "Zero",
                        "shape": [{"Dynamic": 1}],
                        "layout": null,
                        "memory": {"Host": {"pinned": true}},
                        "sharding": null,
                    },
                ],
                "logical_output_types": [
                    {
                        "data_type": "F32",
                        "shape": [{"Dynamic": 1}],
                        "layout": null,
                        "memory": "Device",
                        "sharding": null,
                    },
                ],
            }),
        );

        // A canonical signature differs only in that it omits the names of the variables.
        let mut expected = serde_json::to_value(&signature).unwrap();
        expected["variables"][0]["name"] = "".into();
        expected["variables"][1]["name"] = "".into();
        let canonical = PersistentArraySignature::encode(&input_types, &output_types, true).unwrap();
        assert_eq!(serde_json::to_value(&canonical).unwrap(), expected);

        // A stored signature enforces portable encoder limits on both inputs and outputs, unlike a canonical one.
        let oversized = [ArrayType::new(
            DataType::F32,
            Shape::new(vec![Dimension::Dynamic(DimensionVariable::new(
                "n".repeat(64 * 1024 + 1),
                DimensionBounds::non_negative(Some(4)).unwrap(),
            ))]),
        )];
        for (inputs, outputs) in [(&oversized[..], &[][..]), (&[][..], &oversized[..])] {
            assert!(matches!(
                PersistentArraySignature::encode(inputs, outputs, false),
                Err(Error::Compilation(CompilationError::EncodingFailed { reason }))
                    if reason == "logical array signature: serialization does not support string byte length 65537 \
                                  exceeding 65536",
            ));
            assert!(PersistentArraySignature::encode(inputs, outputs, true).is_ok());
        }
    }

    #[test]
    fn test_persistent_array_signature_decode() {
        let batch = DimensionVariable::new("batch", DimensionBounds::non_negative(Some(4)).unwrap());
        let array_type =
            ArrayType::new(DataType::Zero, Shape::new(vec![Dimension::Static(2), Dimension::Dynamic(batch.clone())]))
                .with_memory(Memory::Host { pinned: true });
        let output_type =
            ArrayType::new(DataType::Zero, Shape::new(vec![Dimension::Dynamic(batch), Dimension::Static(2)]));

        // Decoding recreates each variable once, with its name and bounds, and preserves its sharing.
        let (restored_inputs, restored_outputs) = PersistentArraySignature::encode(
            std::slice::from_ref(&array_type),
            std::slice::from_ref(&output_type),
            false,
        )
        .unwrap()
        .decode()
        .unwrap();
        assert_eq!(restored_inputs[0].data_type(), array_type.data_type());
        assert_eq!(restored_inputs[0].memory(), array_type.memory());
        assert_eq!(restored_inputs[0].dimension(0), Dimension::Static(2));
        assert_eq!(restored_inputs[0].dimension(1).variable().unwrap().name(), "batch");
        assert_eq!(
            restored_inputs[0].dimension(1).variable().unwrap().bounds(),
            DimensionBounds::non_negative(Some(4)).unwrap(),
        );
        assert_eq!(restored_outputs[0].data_type(), output_type.data_type());
        assert_eq!(restored_inputs[0].dimension(1), restored_outputs[0].dimension(0));

        // Static types decode to equal types.
        let static_types = [
            ArrayType::new_static(DataType::F32, [2, 3])
                .with_layout(Layout::Tiled(TiledLayout::new(vec![0, 1], vec![]))),
            ArrayType::scalar(DataType::Boolean),
        ];
        assert_eq!(
            PersistentArraySignature::encode(&static_types, &static_types[1..], false)
                .unwrap()
                .decode()
                .unwrap(),
            (static_types.to_vec(), static_types[1..].to_vec()),
        );

        // Invalid variable bounds and out-of-bounds variable references in inputs or outputs are rejected.
        let mut invalid_bounds = serde_json::to_value(
            PersistentArraySignature::encode(std::slice::from_ref(&array_type), &[], false).unwrap(),
        )
        .unwrap();
        invalid_bounds["variables"] = serde_json::json!([{"name": "batch", "lower": 4, "upper": 2}]);
        assert!(matches!(
            serde_json::from_value::<PersistentArraySignature>(invalid_bounds).unwrap().decode(),
            Err(Error::Compilation(CompilationError::InvalidPersistentExecutable { reason }))
                if reason == "invalid serialized program: invalid dimension bounds [4, 2)",
        ));

        for (inputs, outputs) in
            [(std::slice::from_ref(&array_type), &[][..]), (&[][..], std::slice::from_ref(&output_type))]
        {
            let mut record =
                serde_json::to_value(PersistentArraySignature::encode(inputs, outputs, false).unwrap()).unwrap();
            record["variables"] = serde_json::json!([]);
            assert!(matches!(
                serde_json::from_value::<PersistentArraySignature>(record).unwrap().decode(),
                Err(Error::Compilation(CompilationError::InvalidPersistentExecutable { reason }))
                    if reason == "invalid serialized program: dimension identity 0 is out of bounds",
            ));
        }
    }

    #[test]
    fn test_persistent_device_mesh_new() {
        let logical_mesh = |name: &str| LogicalMesh::new(vec![MeshAxis::new(name, 4, MeshAxisType::Auto).unwrap()]);
        let mesh = |name: &str, devices: [(usize, usize); 4]| {
            let devices = devices.into_iter().map(|(id, process_index)| Device::new(id, process_index)).collect();
            DeviceMesh::new(logical_mesh(name).unwrap(), devices).unwrap()
        };
        let first = mesh("x", [(0, 0), (1, 0), (2, 1), (3, 1)]);
        let second = mesh("x", [(7, 3), (6, 3), (5, 2), (4, 2)]);

        // The concrete encoding keeps device identifiers and process indices.
        let concrete = PersistentDeviceMesh::new(&first, false);
        assert_eq!(
            concrete.devices.iter().map(|device| (device.id, device.process_index)).collect::<Vec<_>>(),
            vec![(0, 0), (1, 0), (2, 1), (3, 1)],
        );
        assert!(concrete != PersistentDeviceMesh::new(&second, false));

        // The positional encoding numbers devices by position and processes by first occurrence.
        let positional = PersistentDeviceMesh::new(&second, true);
        assert_eq!(
            positional.devices.iter().map(|device| (device.id, device.process_index)).collect::<Vec<_>>(),
            vec![(0, 0), (1, 0), (2, 1), (3, 1)],
        );
        assert!(positional == PersistentDeviceMesh::new(&first, true));

        // It keeps the logical mesh and which positions share a process.
        assert!(positional != PersistentDeviceMesh::new(&mesh("y", [(0, 0), (1, 0), (2, 1), (3, 1)]), true));
        assert!(positional != PersistentDeviceMesh::new(&mesh("x", [(0, 0), (1, 0), (2, 0), (3, 0)]), true));
        assert!(positional != PersistentDeviceMesh::new(&mesh("x", [(0, 0), (1, 1), (2, 0), (3, 1)]), true));
    }

    #[test]
    fn test_device_mesh_try_from_persistent_device_mesh() {
        let logical_mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Auto).unwrap()]).unwrap();
        let mesh = DeviceMesh::new(logical_mesh.clone(), vec![Device::new(3, 0), Device::new(7, 1)]).unwrap();
        assert_eq!(DeviceMesh::try_from(PersistentDeviceMesh::new(&mesh, false)), Ok(mesh));

        // Reconstructing a mesh with a mismatched device count or duplicate devices fails validation.
        let wrong_count = PersistentDeviceMesh {
            logical_mesh: logical_mesh.clone(),
            devices: vec![PersistentDevice { id: 0, process_index: 0 }],
        };
        assert!(matches!(
            DeviceMesh::try_from(wrong_count),
            Err(Error::Compilation(CompilationError::InvalidPersistentExecutable { reason }))
                if reason == "mesh has 1 device(s), but its axis sizes imply 2 device(s)",
        ));

        let duplicate = PersistentDeviceMesh {
            logical_mesh,
            devices: vec![PersistentDevice { id: 0, process_index: 0 }, PersistentDevice { id: 0, process_index: 0 }],
        };
        assert!(matches!(
            DeviceMesh::try_from(duplicate),
            Err(Error::Compilation(CompilationError::InvalidPersistentExecutable { reason }))
                if reason == "device ID `0` appears more than once",
        ));
    }

    #[test]
    fn test_persistent_invocation_metadata_encode() {
        let logical_mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let mesh = DeviceMesh::new(logical_mesh.clone(), vec![Device::new(4, 2), Device::new(5, 2)]).unwrap();
        let sharding = Sharding::replicated(logical_mesh, 0);
        let scalar_type = ArrayType::scalar(DataType::F32).with_sharding(sharding.clone()).unwrap();
        let boundary_mapping = BoundaryMapping::new(
            &[scalar_type.clone(), scalar_type.clone(), scalar_type.clone()],
            &[scalar_type.clone(), scalar_type.clone()],
        )
        .with_unread_inputs(&[false, false, true])
        .with_effects(true, true, true, true)
        .with_platform_index();
        let invocation = InvocationMetadata::new(
            PjrtCompilationOptions::default(),
            mesh,
            [scalar_type.clone(), scalar_type.clone(), scalar_type.clone()].into(),
            [scalar_type.clone(), scalar_type].into(),
            [sharding.clone(), sharding.clone()].into(),
            None,
            [true, false].into(),
            1,
            1,
            [ExternalReferenceBinding::new(ReferenceSource::Capture { index: 0 }, Some(1))].into(),
            boundary_mapping,
            [RuntimeRequirement::builtin("ryft.assert"), RuntimeRequirement::builtin(ORDERED_IO_RUNTIME_IDENTIFIER)]
                .into(),
            [true, false].into(),
            [sharding.clone(), sharding].into(),
            OutputDeviceAssignment::Fixed,
            Some(KernelExecutionKey::new(b"facts".as_slice()).unwrap()),
        );

        // Empty automatic layout flags are omitted from JSON, while concrete and positional encodings record all
        // invocation fields and renumber devices only when requested.
        let concrete = PersistentInvocationMetadata::encode(&invocation, false).unwrap();
        assert_eq!(
            concrete.mesh.devices.iter().map(|device| (device.id, device.process_index)).collect::<Vec<_>>(),
            vec![(4, 2), (5, 2)],
        );
        assert_eq!(concrete.capture_count, 1);
        assert_eq!(concrete.output_count, 1);
        assert_eq!(concrete.input_mapping, vec![Some(0), Some(1), None]);
        assert_eq!(concrete.output_mapping, vec![Some(0), Some(1)]);
        assert_eq!(concrete.unread_inputs, vec![false, false, true]);
        assert!(concrete.ordered_io);
        assert!(concrete.device_ordered_io);
        assert!(concrete.unordered_io);
        assert!(concrete.requires_assertion_handler);
        assert!(concrete.platform_index);
        assert_eq!(concrete.donation_flags, vec![true, false]);
        assert!(concrete.automatic_input_layouts.is_empty());
        assert!(concrete.automatic_output_layouts.is_empty());
        assert_eq!(concrete.kernel_execution_key.as_ref(), invocation.kernel_execution_key());

        let encoded_json = serde_json::to_value(&concrete).unwrap();
        assert_eq!(encoded_json["kernel_execution_key"], serde_json::json!(b"facts"));
        assert_eq!(encoded_json.get("automatic_input_layouts"), None);
        assert_eq!(encoded_json.get("automatic_output_layouts"), None);
        assert_eq!(encoded_json.get("has_native_peer_call"), None);

        let positional = PersistentInvocationMetadata::encode(
            &invocation.with_automatic_layouts([false, true].into(), [true].into()).with_native_peer_call(true),
            true,
        )
        .unwrap();
        assert_eq!(
            positional.mesh.devices.iter().map(|device| (device.id, device.process_index)).collect::<Vec<_>>(),
            vec![(0, 0), (1, 0)],
        );
        let positional_json = serde_json::to_value(&positional).unwrap();
        assert_eq!(positional_json["automatic_input_layouts"], serde_json::json!([false, true]));
        assert_eq!(positional_json["automatic_output_layouts"], serde_json::json!([true]));
        assert_eq!(positional_json["has_native_peer_call"], serde_json::json!(true));
    }

    #[test]
    fn test_persistent_invocation_metadata_decode() {
        let client = cpu_client(2);
        let devices = client
            .addressable_devices()
            .unwrap()
            .into_iter()
            .map(|device| Device::from_pjrt(device).unwrap())
            .collect::<Vec<_>>();
        let mesh = DeviceMesh::new(
            LogicalMesh::new(vec![MeshAxis::new("x", 1, MeshAxisType::Auto).unwrap()]).unwrap(),
            vec![devices[0]],
        )
        .unwrap();
        let other_mesh = DeviceMesh::new(mesh.logical_mesh().clone(), vec![devices[1]]).unwrap();
        let session = Session::builder().client(client).build().unwrap();
        let target = session.target().unwrap();
        let identity = TargetIdentity::new(target, &mesh).unwrap();
        let array_type = replicated_scalar_type(&mesh, DataType::F32);
        let sharding = Sharding::replicated(mesh.logical_mesh().clone(), 0);
        let types = [array_type];

        // Round-tripping preserves the complete contract with or without a platform index and rebinds to a compatible
        // requesting mesh.
        for (boundary_mapping, has_native_peer_call) in [
            (BoundaryMapping::new(&types, &types), true),
            (BoundaryMapping::new(&types, &types).with_platform_index(), false),
        ] {
            let invocation = InvocationMetadata::new(
                PjrtCompilationOptions::default(),
                mesh.clone(),
                types.clone().into(),
                types.clone().into(),
                [sharding.clone()].into(),
                None,
                [false].into(),
                0,
                1,
                [].into(),
                boundary_mapping.clone(),
                [].into(),
                [false].into(),
                [sharding.clone()].into(),
                OutputDeviceAssignment::Fixed,
                None,
            )
            .with_native_peer_call(has_native_peer_call);
            let persistent = PersistentInvocationMetadata::encode(&invocation, false).unwrap();
            let restored = persistent
                .decode(
                    Some(&other_mesh),
                    PersistentArraySignature::encode(&types, &types, false).unwrap(),
                    PjrtCompilationOptions::default(),
                    OutputDeviceAssignment::Fixed,
                    &identity,
                    target,
                )
                .unwrap()
                .unwrap();
            assert_eq!(restored.mesh(), &other_mesh);
            assert_eq!(restored.boundary_mapping(), &boundary_mapping);
            assert_eq!(
                restored.boundary_mapping().platform_index_input_index(),
                boundary_mapping.platform_index_input_index(),
            );
            assert_eq!(
                restored.incompatible_field(
                    &InvocationMetadata::new(
                        PjrtCompilationOptions::default(),
                        other_mesh.clone(),
                        types.clone().into(),
                        types.clone().into(),
                        [sharding.clone()].into(),
                        None,
                        [false].into(),
                        0,
                        1,
                        [].into(),
                        boundary_mapping,
                        [].into(),
                        [false].into(),
                        [sharding.clone()].into(),
                        OutputDeviceAssignment::Fixed,
                        None,
                    )
                    .with_native_peer_call(has_native_peer_call),
                ),
                None,
            );
        }

        // Valid contracts written for another mesh, unknown device, kernel configuration, device kind, or process
        // assignment return `None` rather than failing.
        let baseline = || {
            let invocation = InvocationMetadata::new(
                PjrtCompilationOptions::default(),
                mesh.clone(),
                types.clone().into(),
                types.clone().into(),
                [sharding.clone()].into(),
                None,
                [false].into(),
                0,
                1,
                [].into(),
                BoundaryMapping::new(&types, &types),
                [].into(),
                [false].into(),
                [sharding.clone()].into(),
                OutputDeviceAssignment::Fixed,
                None,
            );
            PersistentInvocationMetadata::encode(&invocation, false).unwrap()
        };
        let decode_with = |persistent: PersistentInvocationMetadata,
                           requester_mesh: Option<&DeviceMesh>,
                           identity: &TargetIdentity| {
            persistent
                .decode(
                    requester_mesh,
                    PersistentArraySignature::encode(&types, &types, false).unwrap(),
                    PjrtCompilationOptions::default(),
                    OutputDeviceAssignment::Fixed,
                    identity,
                    target,
                )
                .unwrap()
        };

        let other_axis_mesh = DeviceMesh::new(
            LogicalMesh::new(vec![MeshAxis::new("y", 1, MeshAxisType::Auto).unwrap()]).unwrap(),
            vec![devices[0]],
        )
        .unwrap();
        assert!(decode_with(baseline(), Some(&other_axis_mesh), &identity).is_none());

        let mut unknown_device = baseline();
        unknown_device.mesh.devices[0].id = 99;
        assert!(decode_with(unknown_device, None, &identity).is_none());

        let mut wrong_facts = baseline();
        wrong_facts.kernel_execution_key = Some(KernelExecutionKey::new(vec![255]).unwrap());
        assert!(decode_with(wrong_facts, Some(&mesh), &identity).is_none());

        let mut wrong_kinds_json = serde_json::to_value(&identity).unwrap();
        wrong_kinds_json["device_kinds"] = serde_json::json!(["other-kind"]);
        let wrong_kinds: TargetIdentity = serde_json::from_value(wrong_kinds_json).unwrap();
        assert!(decode_with(baseline(), Some(&mesh), &wrong_kinds).is_none());

        let mut wrong_process = baseline();
        wrong_process.mesh.devices[0].process_index = 7;
        assert!(decode_with(wrong_process, None, &identity).is_none());
    }

    #[test]
    fn test_persistent_invocation_metadata_decode_rejects_invalid_metadata() {
        let client = cpu_client(1);
        let local_device = Device::from_pjrt(&client.addressable_devices().unwrap()[0]).unwrap();
        let mesh = DeviceMesh::new(
            LogicalMesh::new(vec![MeshAxis::new("x", 1, MeshAxisType::Explicit).unwrap()]).unwrap(),
            vec![local_device],
        )
        .unwrap();
        let session = Session::builder().client(client).build().unwrap();
        let target = session.target().unwrap();
        let identity = TargetIdentity::new(target, &mesh).unwrap();
        let sharding = Sharding::replicated(mesh.logical_mesh().clone(), 1);
        let vector_type = ArrayType::new_static(DataType::F32, [2]).with_sharding(sharding.clone()).unwrap();

        let base_invocation = InvocationMetadata::new(
            PjrtCompilationOptions::default(),
            mesh.clone(),
            [vector_type.clone(), vector_type.clone()].into(),
            [vector_type.clone(), vector_type.clone()].into(),
            [sharding.clone(), sharding.clone()].into(),
            None,
            [false, false].into(),
            1,
            1,
            [ExternalReferenceBinding::new(ReferenceSource::Capture { index: 0 }, Some(1))].into(),
            BoundaryMapping::new(
                &[vector_type.clone(), vector_type.clone()],
                &[vector_type.clone(), vector_type.clone()],
            ),
            [].into(),
            [false].into(),
            [sharding.clone(), sharding.clone()].into(),
            OutputDeviceAssignment::Fixed,
            None,
        );
        let decode_error = |persistent: PersistentInvocationMetadata,
                            inputs: &[ArrayType],
                            outputs: &[ArrayType],
                            decode_target: &Target| {
            persistent
                .decode(
                    None,
                    PersistentArraySignature::encode(inputs, outputs, false).unwrap(),
                    PjrtCompilationOptions::default(),
                    OutputDeviceAssignment::Fixed,
                    &identity,
                    decode_target,
                )
                .unwrap_err()
        };
        let baseline = || PersistentInvocationMetadata::encode(&base_invocation, false).unwrap();
        let default_types = [vector_type.clone(), vector_type.clone()];

        // Conflicting runtime requirement versions fail requirement normalization.
        let mut conflicting_requirements = baseline();
        conflicting_requirements.runtime_requirements = vec![
            RuntimeRequirement::new("test.runtime", 1).unwrap(),
            RuntimeRequirement::new("test.runtime", 2).unwrap(),
        ];
        assert_eq!(
            decode_error(conflicting_requirements, &default_types, &default_types, target),
            Error::Runtime(RuntimeError::ConflictingRequirements { identifier: "test.runtime".to_string() }),
        );

        // Reference states require a participating mesh, valid binding indices, and matching capture/donation arities.
        let mut non_participating = baseline();
        non_participating.mesh.devices[0].process_index = 1;
        assert!(matches!(
            decode_error(non_participating, &default_types, &default_types, target),
            Error::Compilation(CompilationError::InvalidPersistentExecutable { reason })
                if reason == "reference-state mesh does not include an addressable device of this process",
        ));

        let mut reordered_states = baseline();
        reordered_states.reference_states = vec![
            ExternalReferenceBinding::new(ReferenceSource::Input { index: 0 }, None),
            ExternalReferenceBinding::new(ReferenceSource::Capture { index: 0 }, Some(1)),
        ];
        let malformed_order = Error::from(ProgramError::MalformedProgram(
            "external reference states must follow strictly increasing logical input order".to_string(),
        ))
        .to_string();
        assert!(matches!(
            decode_error(reordered_states, &default_types, &default_types, target),
            Error::Compilation(CompilationError::InvalidPersistentExecutable { reason }) if reason == malformed_order,
        ));

        let mut invalid_donation = baseline();
        invalid_donation.donation_flags = vec![false, true];
        assert!(matches!(
            decode_error(invalid_donation, &default_types, &default_types, target),
            Error::Compilation(CompilationError::InvalidPersistentExecutable { reason })
                if reason == "capture or donation metadata has an invalid arity",
        ));

        let mut invalid_output_layouts = baseline();
        invalid_output_layouts.automatic_output_layouts = vec![true, false];
        assert!(matches!(
            decode_error(invalid_output_layouts, &default_types, &default_types, target),
            Error::Compilation(CompilationError::InvalidPersistentExecutable { reason })
                if reason == "the automatic output layout flags do not match the public output count",
        ));

        // Bounded dynamic reference states must be replicated over a single-process mesh and in executable shardings.
        let dynamic_extent = DimensionVariable::new("n", DimensionBounds::new(1, Some(5)).unwrap());
        let sharded_dynamic_type =
            ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(dynamic_extent.clone())]))
                .with_sharding(
                    Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap(),
                )
                .unwrap();
        let mut sharded_dynamic = baseline();
        sharded_dynamic.reference_states =
            vec![ExternalReferenceBinding::new(ReferenceSource::Capture { index: 0 }, None)];
        sharded_dynamic.output_mapping = vec![Some(0)];
        sharded_dynamic.logical_output_shardings = vec![sharding.clone()];
        sharded_dynamic.logical_committed_outputs = vec![false];
        assert!(matches!(
            decode_error(sharded_dynamic, &[sharded_dynamic_type, vector_type.clone()], std::slice::from_ref(&vector_type), target),
            Error::Compilation(CompilationError::InvalidPersistentExecutable { reason })
                if reason == "bounded dynamic reference-state input 0 logical sharding is not replicated",
        ));

        let remote_device = Device::new(local_device.id() + 10, 1);
        let multi_process_target = test_target(&[(local_device.id(), 0, "cpu"), (remote_device.id(), 1, "cpu")]);
        let multi_process_logical = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Auto).unwrap()]).unwrap();
        let multi_process_mesh =
            DeviceMesh::new(multi_process_logical.clone(), vec![local_device, remote_device]).unwrap();
        let multi_process_identity = TargetIdentity::new(&multi_process_target, &multi_process_mesh).unwrap();
        let multi_process_replicated = Sharding::replicated(multi_process_logical, 1);
        let input_types = [ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(dynamic_extent)]))];
        let output_types = [ArrayType::new_static(DataType::F32, [2])];
        let multi_process_invocation = InvocationMetadata::new(
            PjrtCompilationOptions::default(),
            multi_process_mesh,
            input_types.clone().into(),
            output_types.clone().into(),
            [multi_process_replicated.clone()].into(),
            None,
            [true].into(),
            0,
            1,
            [ExternalReferenceBinding::new(ReferenceSource::Input { index: 0 }, None)].into(),
            BoundaryMapping::new(&input_types, &output_types),
            [].into(),
            [false].into(),
            [multi_process_replicated].into(),
            OutputDeviceAssignment::Fixed,
            None,
        );
        let multi_process_persistent = PersistentInvocationMetadata::encode(&multi_process_invocation, false).unwrap();
        assert!(matches!(
            multi_process_persistent.decode(
                None,
                PersistentArraySignature::encode(&input_types, &output_types, false).unwrap(),
                PjrtCompilationOptions::default(),
                OutputDeviceAssignment::Fixed,
                &multi_process_identity,
                &multi_process_target,
            ),
            Err(Error::Compilation(CompilationError::InvalidPersistentExecutable { reason }))
                if reason == "bounded dynamic reference-state input 0 requires a fully addressable single-process mesh",
        ));

        let two_device_client = cpu_client(2);
        let two_device_session = Session::builder().client(two_device_client).build().unwrap();
        let two_device_target = two_device_session.target().unwrap();
        let auto_mesh = domain_mesh(two_device_client, "a", 2);
        let auto_identity = TargetIdentity::new(two_device_target, &auto_mesh).unwrap();
        let auto_split =
            Sharding::new(auto_mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["a"])]).unwrap();
        let auto_replicated = Sharding::replicated(auto_mesh.logical_mesh().clone(), 1);
        let auto_scalar_replicated = Sharding::replicated(auto_mesh.logical_mesh().clone(), 0);
        let dynamic_auto_invocation = InvocationMetadata::new(
            PjrtCompilationOptions::default(),
            auto_mesh,
            input_types.clone().into(),
            output_types.clone().into(),
            [auto_replicated].into(),
            None,
            [true].into(),
            0,
            1,
            [ExternalReferenceBinding::new(ReferenceSource::Input { index: 0 }, None)].into(),
            BoundaryMapping::new(&input_types, &output_types),
            [].into(),
            [false].into(),
            [auto_split, auto_scalar_replicated].into(),
            OutputDeviceAssignment::Fixed,
            None,
        );
        assert_eq!(
            PersistentInvocationMetadata::encode(&dynamic_auto_invocation, false)
                .unwrap()
                .decode(
                    None,
                    PersistentArraySignature::encode(&input_types, &output_types, false).unwrap(),
                    PjrtCompilationOptions::default(),
                    OutputDeviceAssignment::Fixed,
                    &auto_identity,
                    two_device_target,
                )
                .err(),
            Some(Error::Compilation(CompilationError::InvalidPersistentExecutable {
                reason: "bounded dynamic reference-state input 0 executable input sharding is not replicated"
                    .to_string(),
            })),
        );

        // Effect flags, unread inputs, slot mappings, sharding topologies, commitments, and reference ABI invariants
        // are all verified before loading native executable bytes.
        let mut device_ordered_without_slot = baseline();
        device_ordered_without_slot.device_ordered_io = true;
        assert!(matches!(
            decode_error(device_ordered_without_slot, &default_types, &default_types, target),
            Error::Compilation(CompilationError::InvalidPersistentExecutable { reason })
                if reason == "device-ordered I/O metadata requires an ordered boundary slot",
        ));

        let mut unread_reference = baseline();
        unread_reference.unread_inputs = vec![true, false];
        assert!(matches!(
            decode_error(unread_reference, &default_types, &default_types, target),
            Error::Compilation(CompilationError::InvalidPersistentExecutable { reason })
                if reason == "unread input metadata does not match the logical inputs",
        ));

        let mut wrong_output_mapping = baseline();
        wrong_output_mapping.output_mapping[0] = None;
        assert!(matches!(
            decode_error(wrong_output_mapping, &default_types, &default_types, target),
            Error::Compilation(CompilationError::InvalidPersistentExecutable { reason })
                if reason == "executable signature does not match logical input and output types",
        ));

        let foreign_mesh = LogicalMesh::new(vec![MeshAxis::new("other", 1, MeshAxisType::Explicit).unwrap()]).unwrap();
        let foreign_sharding = Sharding::replicated(foreign_mesh, 1);
        let foreign_type = ArrayType::new_static(DataType::F32, [2]).with_sharding(foreign_sharding.clone()).unwrap();
        assert!(matches!(
            decode_error(baseline(), &[vector_type.clone(), foreign_type], &default_types, target),
            Error::Compilation(CompilationError::InvalidPersistentExecutable { reason })
                if reason == "input or output sharding mesh does not match executable mesh",
        ));

        let mut foreign_executable_sharding = baseline();
        foreign_executable_sharding.executable_input_shardings[1] = foreign_sharding;
        assert!(matches!(
            decode_error(foreign_executable_sharding, &default_types, &default_types, target),
            Error::Compilation(CompilationError::InvalidPersistentExecutable { reason })
                if reason == "input sharding mesh does not match executable mesh",
        ));

        let unreduced = sharding.clone().with_unreduced_axes(["x"]).unwrap();
        let mut mismatched_output_sharding = baseline();
        mismatched_output_sharding.logical_output_shardings[0] = unreduced.clone();
        assert!(matches!(
            decode_error(mismatched_output_sharding, &default_types, &default_types, target),
            Error::Compilation(CompilationError::InvalidPersistentExecutable { reason })
                if reason == "output shardings do not match the output types or the executable mesh",
        ));

        let mut wrong_commitment_count = baseline();
        wrong_commitment_count.logical_committed_outputs = vec![false];
        assert!(matches!(
            decode_error(wrong_commitment_count, &default_types, &default_types, target),
            Error::Compilation(CompilationError::InvalidPersistentExecutable { reason })
                if reason == "output commitment metadata does not match the output count",
        ));

        let mut truncated_executable_shardings = baseline();
        truncated_executable_shardings.executable_input_shardings.pop();
        assert!(matches!(
            decode_error(truncated_executable_shardings, &default_types, &default_types, target),
            Error::Compilation(CompilationError::InvalidPersistentExecutable { reason })
                if reason == "executable input shardings do not match the executable array input count",
        ));

        let mut mismatched_state_executable_sharding = baseline();
        mismatched_state_executable_sharding.executable_input_shardings[0] = unreduced.clone();
        assert!(matches!(
            decode_error(mismatched_state_executable_sharding, &default_types, &default_types, target),
            Error::Compilation(CompilationError::InvalidPersistentExecutable { reason })
                if reason == "reference-state input 0 logical sharding does not match its executable input sharding",
        ));

        let mut mutated_automatic_layout = baseline();
        mutated_automatic_layout.reference_states = vec![
            ExternalReferenceBinding::new(ReferenceSource::Capture { index: 0 }, None),
            ExternalReferenceBinding::new(ReferenceSource::Input { index: 0 }, Some(1)),
        ];
        mutated_automatic_layout.automatic_input_layouts = vec![true];
        let unsharded_input = ArrayType::new_static(DataType::F32, [2]);
        assert!(matches!(
            decode_error(mutated_automatic_layout, &[vector_type.clone(), unsharded_input], &default_types, target),
            Error::Compilation(CompilationError::InvalidPersistentExecutable { reason })
                if reason == "mutated reference-state input 1 requests an automatic layout",
        ));

        let zero_output_type = vector_type.clone().with_data_type(DataType::Zero);
        let mut erased_state_output = baseline();
        erased_state_output.output_mapping = vec![Some(0), None];
        assert!(matches!(
            decode_error(erased_state_output, &default_types, &[vector_type.clone(), zero_output_type], target),
            Error::Compilation(CompilationError::InvalidPersistentExecutable { reason })
                if reason == "reference-state output is erased from the executable boundary",
        ));

        let unreduced_type = vector_type.clone().with_sharding(unreduced.clone()).unwrap();
        let mut mismatched_state_output_sharding = baseline();
        mismatched_state_output_sharding.logical_output_shardings[1] = unreduced;
        assert!(matches!(
            decode_error(mismatched_state_output_sharding, &default_types, &[vector_type.clone(), unreduced_type], target),
            Error::Compilation(CompilationError::InvalidPersistentExecutable { reason })
                if reason == "reference-state output 1 logical sharding does not match state input 0",
        ));

        let wrong_element_output = vector_type.clone().with_data_type(DataType::I32);
        assert!(matches!(
            decode_error(baseline(), &default_types, &[vector_type, wrong_element_output], target),
            Error::Compilation(CompilationError::InvalidPersistentExecutable { reason })
                if reason == "reference-state output is not type-compatible with its input",
        ));
    }

    #[test]
    fn test_compiled_program_serialize() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap().with_device_mesh(mesh.clone());
        let input_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(4)]))
            .with_sharding(Sharding::replicated(mesh.logical_mesh().clone(), 1))
            .unwrap();
        let capture = Array::from_host_buffer(
            &session,
            input_type.clone(),
            mesh.clone(),
            None,
            values_to_bytes::<f32>(&[10.0, 20.0, 30.0, 40.0]).as_slice(),
        )
        .unwrap();
        fn add_capture(
            _: Vec<Constant>,
            captures: Vec<CompilationTracer<Session>>,
            input: CompilationTracer<Session>,
        ) -> Result<CompilationTracer<Session>, Error> {
            let capture = ValueProjection::<ArrayType>::into_projected(captures.into_iter().next().unwrap())
                .map_err(ProgramError::from)?;
            let input = ValueProjection::<ArrayType>::into_projected(input).map_err(ProgramError::from)?;
            Ok(ValueProjection::<ArrayType>::from_projected(capture + input))
        }
        let staged: CoreStagedFunction<Session, Type, Type> = CoreStagedFunction::<Session, Type, Type>::stage(
            add_capture,
            vec![Value::Array(capture.clone())],
            Type::Array(input_type.clone()),
            CompilationOptions::new(mesh.clone()).with_donation_flags(true),
        )
        .unwrap();
        let lowered = staged.lower(&session).unwrap();
        let compiled = lowered.compile(&session).unwrap();
        assert!(compiled.program().compilation_duration().is_some());

        let bytes = session.serialize_program(compiled.program()).unwrap().unwrap();
        let lowered = lowered.lowered_program();
        let restored = session.deserialize_program(lowered, bytes.as_slice()).unwrap().unwrap();
        assert!(restored.compilation_duration().is_some());
        let stored = restored.invocation();
        let original = compiled.program().invocation();
        assert_eq!(stored.logical_input_types(), original.logical_input_types());
        assert_eq!(stored.logical_output_types(), original.logical_output_types());
        assert_eq!(stored.boundary_mapping(), original.boundary_mapping());
        assert_eq!(stored.runtime_requirements(), original.runtime_requirements());
        assert_eq!(stored.donation_flags(), original.donation_flags());
        assert_eq!(stored.capture_count(), original.capture_count());
        assert_eq!(stored.executable_input_shardings(), original.executable_input_shardings());
        assert_eq!(stored.mesh(), original.mesh());

        let input = Array::from_host_buffer(
            &session,
            input_type.clone(),
            mesh.clone(),
            None,
            values_to_bytes::<f32>(&[1.0, 2.0, 3.0, 4.0]).as_slice(),
        )
        .unwrap();

        // A restored program owns the complete declaration contract, including the hidden capture prefix.
        assert!(matches!(
            session.execute(&restored, vec![Value::Array(capture.clone())]),
            Err(Error::Core(core_error)) if matches!(
                core_error.as_ref(),
                CoreError::Program(ProgramError::InvalidInputCount { expected: 2, actual: 1 }),
            ),
        ));
        let wrong_type = f64_vector(&session, &mesh, &[1.0, 2.0, 3.0, 4.0]);
        for index in 0..2 {
            let expected = format!(
                "runtime input type `{}` does not refine declared type `{}`",
                wrong_type.r#type(),
                restored.invocation().logical_input_types()[index],
            );
            let mut inputs = vec![Value::Array(capture.clone()), Value::Array(input.clone())];
            inputs[index] = Value::Array(wrong_type.clone());
            assert!(matches!(
                session.execute(&restored, inputs),
                Err(Error::Core(core_error)) if matches!(
                    core_error.as_ref(),
                    CoreError::Program(ProgramError::InvalidArgument { message }) if *message == expected,
                ),
            ));
        }
        let outputs = session.execute(&restored, vec![Value::Array(capture), Value::Array(input)]).unwrap();
        assert_eq!(read_first_shard::<f32>(client, program_array(&outputs[0])), vec![11.0, 22.0, 33.0, 44.0]);

        let analysis = restored.analyze().unwrap();
        assert_eq!(restored.analyze().unwrap(), analysis);
        assert!(!analysis.to_string().is_empty());

        // Executables lowered for several platforms take a runtime platform index that the envelope does not record,
        // so `serialize` declines to persist them.
        let multi_platform_staged =
            stage::<ArrayType, ArrayType, _>(|x| x.sin().unwrap(), input_type, CompilationOptions::new(mesh)).unwrap();
        let multi_platform_lowered = session
            .lower_staged_program(
                multi_platform_staged.staged_program(),
                Some(&["cuda".to_string(), "cpu".to_string()]),
            )
            .unwrap();
        let multi_platform_compiled = session.compile_program(&multi_platform_lowered).unwrap();
        assert!(multi_platform_compiled.invocation().boundary_mapping().platform_index_input_index().is_some());
        assert!(multi_platform_compiled.serialize().unwrap().is_none());
    }

    #[test]
    fn test_compiled_program_serialize_round_trips_automatic_layouts() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let staged = CoreStagedFunction::<Session, Type, Type>::stage(
            |_, _, input| Ok(input),
            vec![],
            Type::Array(ArrayType::new_static(DataType::F32, [2, 3])),
            CompilationOptions::new(mesh.clone())
                .with_automatic_input_layouts(vec![true])
                .with_automatic_output_layouts(vec![true]),
        )
        .unwrap();
        let lowered = staged.lower(&session).unwrap();

        // Select column-major through PJRT options so the test detects substituting the CPU default on restore.
        let layout = Layout::Tiled(TiledLayout::new(vec![0, 1], vec![]));
        let shape = BufferSpecification::with_layout(BufferType::F32, [2, 3], layout.to_pjrt().unwrap())
            .proto()
            .unwrap();
        let lowered = lowered.lowered_program().clone();
        let mut options = lowered.invocation().pjrt_compilation_options().clone();
        options.argument_layouts = vec![shape.clone()];
        options.executable_build_options.as_mut().unwrap().result_shape = Some(shape);
        let compiled = session.compile_program(&lowered.with_pjrt_compilation_options(options)).unwrap();
        let bytes = compiled.serialize().unwrap().unwrap();
        let restored = session.load_compiled_program(&bytes, None).unwrap().unwrap();
        assert_eq!(restored.invocation().automatic_input_layouts(), &[true]);
        assert_eq!(restored.invocation().automatic_output_layouts(), &[true]);
        assert!(restored.invocation().output_types()[0].layout().is_none());
        assert_eq!(restored.output_types()[0].layout(), Some(&layout));
        assert_eq!(restored.output_types(), compiled.output_types());
        let values = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let input = Array::from_host_buffer(
            &session,
            ArrayType::new_static(DataType::F32, [2, 3]),
            mesh,
            None,
            values_to_bytes(&values),
        )
        .unwrap();
        let outputs = session.execute(&restored, vec![Value::Array(input)]).unwrap();
        let result = program_array(&outputs[0]);
        assert_eq!(result.layout(), Some(&layout));
        assert_eq!(result.copy_to_host().unwrap().elements::<f32>().unwrap(), values);
    }

    #[test]
    fn test_compiled_program_serialize_round_trips_committed_outputs() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let sharding = Sharding::replicated(mesh.logical_mesh().clone(), 1);
        let input_type = ArrayType::new_static(DataType::F32, [3]).with_sharding(sharding.clone()).unwrap();
        let input =
            Array::from_host_buffer(&session, input_type.clone(), None, None, values_to_bytes(&[1.0f32, 2.0, 3.0]))
                .unwrap();
        assert!(!input.is_committed());
        let restore = |options: CompilationOptions, input_type: &ArrayType| {
            let staged = CoreStagedFunction::<Session, Type, Type>::stage(
                |_, _, input| Ok(input),
                vec![],
                Type::Array(input_type.clone()),
                options,
            )
            .unwrap();
            let lowered = staged.lower(&session).unwrap();
            let compiled = lowered.compile(&session).unwrap();
            let bytes = session.serialize_program(compiled.program()).unwrap().unwrap();
            (compiled, session.deserialize_program(lowered.lowered_program(), &bytes).unwrap().unwrap())
        };

        // A program that is deserialized on its own commits the outputs that the program that was serialized commits
        // (i.e., every output of a function with an explicit output sharding), even for an uncommitted input.
        let (compiled, restored) =
            restore(CompilationOptions::new(mesh.clone()).with_output_shardings(vec![sharding]), &input_type);
        assert_eq!(compiled.program().invocation().logical_committed_outputs(), &[true]);
        assert_eq!(restored.invocation().logical_committed_outputs(), &[true]);
        let output = session.execute(&restored, vec![Value::Array(input.clone())]).unwrap().pop().unwrap();
        let output = program_array(&output);
        output.block_until_ready().unwrap();
        assert!(output.is_committed());
        assert_eq!(output.copy_to_host().unwrap().elements::<f32>().unwrap(), vec![1.0, 2.0, 3.0]);

        // Without an explicit placement, a function compiled for a named mesh of one device commits its outputs too,
        // as JAX does under `set_mesh`, and so does the program that is deserialized.
        let (compiled, restored) = restore(CompilationOptions::new(mesh.clone()), &input_type);
        assert_eq!(compiled.program().invocation().logical_committed_outputs(), &[true]);
        assert_eq!(restored.invocation().logical_committed_outputs(), &[true]);
        let output = session.execute(&restored, vec![Value::Array(input)]).unwrap().pop().unwrap();
        assert!(program_array(&output).is_committed());

        // On the anonymous mesh of one device, the outputs follow the commitment of the inputs.
        let anonymous = DeviceMesh::new(LogicalMesh::single_device(), mesh.devices().to_vec()).unwrap();
        let input_type = ArrayType::new_static(DataType::F32, [3]);
        let (compiled, restored) = restore(CompilationOptions::new(anonymous), &input_type);
        assert_eq!(compiled.program().invocation().logical_committed_outputs(), &[false]);
        assert_eq!(restored.invocation().logical_committed_outputs(), &[false]);
        let input =
            Array::from_host_buffer(&session, input_type, None, None, values_to_bytes(&[1.0f32, 2.0, 3.0])).unwrap();
        let output = session.execute(&restored, vec![Value::Array(input)]).unwrap().pop().unwrap();
        assert!(!program_array(&output).is_committed());
    }

    #[test]
    fn test_compiled_program_serialize_round_trips_output_device_assignments() {
        let session = Session::builder().client(cpu_client(2)).build().unwrap();
        let fixture = OutputAssignmentFixture::new(&session);
        let reader = Session::builder()
            .client(session.client())
            .build()
            .unwrap()
            .with_default_device(fixture.device())
            .unwrap();
        let explicit_lowered = fixture.stage(true).into_inner().lower(fixture.shared()).unwrap();
        let explicit = fixture.shared().compile_program(explicit_lowered.lowered_program()).unwrap();
        let bytes = session.serialize_program(&explicit).unwrap().unwrap();
        let restored = reader.deserialize_program(explicit_lowered.lowered_program(), &bytes).unwrap().unwrap();
        fixture.execute(&reader, &restored, false);

        let relative_lowered = fixture.stage(false).into_inner().lower(fixture.local()).unwrap();
        let relative = fixture.local().compile_program(relative_lowered.lowered_program()).unwrap();
        let bytes = session.serialize_program(&relative).unwrap().unwrap();
        let restored = reader.deserialize_program(relative_lowered.lowered_program(), &bytes).unwrap().unwrap();
        fixture.execute(&reader, &restored, true);
        fixture.execute(fixture.shared(), &restored, false);
    }

    #[test]
    fn test_compiled_program_serialize_round_trips_calls_of_functions_that_name_devices() {
        // A caller of a function that places its value on the second device runs that call there and commits its
        // output, as a direct execution of the function does, also after the program of the caller is serialized and
        // deserialized on its own.
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let second_device = Device::from_pjrt(&client.addressable_devices().unwrap()[1]).unwrap();
        let logical_mesh = LogicalMesh::new(vec![MeshAxis::new("x", 1, MeshAxisType::Explicit).unwrap()]).unwrap();
        let second_mesh = DeviceMesh::new(logical_mesh.clone(), vec![second_device]).unwrap();
        let placement = Placement::new(second_mesh.clone(), Sharding::replicated(logical_mesh, 1)).unwrap();
        let vector_type = ArrayType::new_static(DataType::F32, [3]);
        let callee = compile::<ArrayType, ArrayType, _>(
            move |x| x.place(&placement, None).unwrap(),
            vector_type.clone(),
            &session,
            CompilationOptions::new(second_mesh.clone()),
        )
        .unwrap();
        let staged = stage::<ArrayType, ArrayType, _>(
            |x| callee.call(x).unwrap(),
            vector_type.clone(),
            CompilationOptions::new(second_mesh),
        )
        .unwrap()
        .into_inner();
        let lowered = staged.lower(&session).unwrap();
        let compiled = lowered.compile(&session).unwrap();
        let bytes = session.serialize_program(compiled.program()).unwrap().unwrap();
        let restored = session.deserialize_program(lowered.lowered_program(), &bytes).unwrap().unwrap();
        assert_eq!(restored.invocation().logical_committed_outputs(), &[true]);
        let input =
            Array::from_host_buffer(&session, vector_type, None, None, values_to_bytes(&[1.0f32, 2.0, 3.0])).unwrap();
        let output = session.execute(&restored, vec![Value::Array(input.clone())]).unwrap().pop().unwrap();
        let output = program_array(&output);
        let executed = callee.executable().execute(&session, input).unwrap();
        assert_eq!(output.mesh().devices(), &[second_device]);
        assert_eq!(output.mesh().devices(), executed.mesh().devices());
        assert!(output.is_committed());
        assert!(executed.is_committed());
        assert_eq!(output.copy_to_host().unwrap().elements::<f32>().unwrap(), vec![1.0, 2.0, 3.0]);
    }

    #[test]
    fn test_compiled_program_serialize_round_trips_external_reference_state() {
        let client = cpu_client(1);
        let mesh = DeviceMesh::new(
            LogicalMesh::new(vec![MeshAxis::new("x", 1, MeshAxisType::Explicit).unwrap()]).unwrap(),
            vec![Device::from_pjrt(&client.addressable_devices().unwrap()[0]).unwrap()],
        )
        .unwrap();
        let session = Session::builder().client(client).build().unwrap();
        let scalar_type = replicated_scalar_type(&mesh, DataType::F32);

        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let reference = builder.add_input(Type::Reference(ReferenceType::new(scalar_type.clone())));
        let read_only = builder.add_input(Type::Reference(ReferenceType::new(scalar_type)));
        let read_only_output =
            builder.add_instruction(ReferenceReadOperation::new(), Vec::new(), vec![read_only], None).unwrap()[0];
        builder
            .add_instruction(ReferenceAddUpdateOperation::new(), Vec::new(), vec![reference, read_only_output], None)
            .unwrap();
        let left =
            builder.add_instruction(ReferenceReadOperation::new(), Vec::new(), vec![reference], None).unwrap()[0];
        let output = builder
            .add_instruction(AddOperation::new(), Vec::new(), vec![left, read_only_output], None)
            .unwrap()[0];
        let program: FlatProgram<Session> = builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder; 2], vec![Placeholder])
            .unwrap();
        let lowered = session.lower_program(&program, 1, &CompilationOptions::new(mesh.clone())).unwrap();
        let compiled = session.compile_program(&lowered).unwrap();
        let bytes = compiled.serialize().unwrap().unwrap();
        let envelope = PersistentEnvelope::read(PERSISTENT_EXECUTABLE_MAGIC, &bytes).unwrap().unwrap();
        let metadata: serde_json::Value = serde_json::from_slice(envelope.record()).unwrap();
        assert_eq!(
            metadata["invocation"]["reference_states"],
            serde_json::json!([
                {"source": {"capture": {"index": 0}}, "output_index": 1},
                {"source": {"input": {"index": 0}}, "output_index": null},
            ]),
        );

        let restored = session.restore_compiled_program(&lowered, bytes.as_slice()).unwrap().unwrap();
        assert_eq!(compiled.invocation().output_count(), 1);
        assert_eq!(compiled.invocation().reference_states().len(), 2);
        assert_eq!(compiled.invocation().reference_states()[0].source(), ReferenceSource::Capture { index: 0 });
        assert_eq!(
            compiled.invocation().reference_states()[0]
                .source()
                .flat_input_index(compiled.invocation().capture_count()),
            Ok(0),
        );
        assert_eq!(compiled.invocation().reference_states()[0].output_index(), Some(1));
        assert_eq!(compiled.invocation().reference_states()[1].source(), ReferenceSource::Input { index: 0 });
        assert_eq!(
            compiled.invocation().reference_states()[1]
                .source()
                .flat_input_index(compiled.invocation().capture_count()),
            Ok(1),
        );
        assert_eq!(compiled.invocation().reference_states()[1].output_index(), None);
        assert_eq!(restored.invocation().output_count(), compiled.invocation().output_count());
        assert_eq!(restored.invocation().reference_states(), compiled.invocation().reference_states());
        let outputs = session
            .execute_using_arrays(&restored, vec![f32_scalar(&session, &mesh, 1.0), f32_scalar(&session, &mesh, 2.0)])
            .unwrap();
        assert_eq!(read_first_shard::<f32>(client, &outputs[0]), vec![5.0]);
        assert_eq!(read_first_shard::<f32>(client, &outputs[1]), vec![3.0]);
    }

    #[test]
    fn test_compiled_program_serialize_round_trips_bounded_dynamic_read_only_reference_state() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let extent = DimensionVariable::new("state_extent", DimensionBounds::new(1, Some(5)).unwrap());
        let state_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(extent)]))
            .with_sharding(Sharding::replicated(mesh.logical_mesh().clone(), 1))
            .unwrap();
        let lowered = session
            .lower_program(
                &external_reference_read_program(state_type.clone()),
                0,
                &CompilationOptions::new(mesh.clone()),
            )
            .unwrap();
        let compiled = session.compile_program(&lowered).unwrap();
        let bytes = compiled.serialize().unwrap().unwrap();
        let envelope = PersistentEnvelope::read(PERSISTENT_EXECUTABLE_MAGIC, &bytes).unwrap().unwrap();
        let metadata: serde_json::Value = serde_json::from_slice(envelope.record()).unwrap();
        assert_eq!(metadata["invocation"].get("input_dimensions"), None);
        assert_eq!(metadata["invocation"].get("output_dimensions"), None);
        let restored = session.restore_compiled_program(&lowered, bytes.as_slice()).unwrap().unwrap();

        assert_eq!(restored.invocation().boundary_mapping(), compiled.invocation().boundary_mapping());
        assert_eq!(restored.invocation().logical_input_types()[0].data_type(), state_type.data_type());
        assert_eq!(restored.invocation().logical_input_types()[0].shape().to_string(), state_type.shape().to_string());
        assert_eq!(restored.invocation().logical_input_types()[0].sharding(), state_type.sharding());
        assert_eq!(restored.invocation().logical_input_types()[0].memory(), state_type.memory());
        assert_eq!(restored.invocation().output_count(), 1);
        assert_eq!(
            restored.invocation().reference_states(),
            &[ExternalReferenceBinding::new(ReferenceSource::Input { index: 0 }, None)],
        );

        // Runtime holders have exact extents. The restored declarations retain the bounds against which they refine.
        let array = Array::from_host_buffer(
            &session,
            replicated_vector_type(&mesh, 3),
            mesh,
            None,
            values_to_bytes::<f32>(&[1.0, 2.0, 3.0]).as_slice(),
        )
        .unwrap();
        let holder = ArrayReference::new(array);
        let reference = Value::Reference(Reference::new(holder, session.clone()));
        let outputs = session.execute_async(&restored, vec![reference]).r#await().unwrap();
        assert_eq!(read_first_shard::<f32>(client, program_array(&outputs[0])), vec![1.0, 2.0, 3.0]);
    }

    #[test]
    fn test_compiled_program_serialize_preserves_static_sharded_reference_metadata() {
        let client = cpu_client(2);

        // Types record placement over explicit mesh axes only, so the statically sharded state uses an explicit axis.
        let mesh = DeviceMesh::new(
            LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap(),
            client
                .addressable_devices()
                .unwrap()
                .into_iter()
                .map(|device| Device::from_pjrt(device).unwrap())
                .collect(),
        )
        .unwrap();
        let session = Session::builder().client(client).build().unwrap();
        let state_sharding =
            Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let state_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(4)]))
            .with_sharding(state_sharding.clone())
            .unwrap();
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let reference = builder.add_input(Type::Reference(ReferenceType::new(state_type.clone())));
        let update = builder.add_input(Type::Array(state_type.clone()));
        builder
            .add_instruction(ReferenceAddUpdateOperation::new(), Vec::new(), vec![reference, update], None)
            .unwrap();
        let output =
            builder.add_instruction(ReferenceReadOperation::new(), Vec::new(), vec![reference], None).unwrap()[0];
        let program: FlatProgram<Session> = builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder; 2], vec![Placeholder])
            .unwrap();
        let lowered = session.lower_program(&program, 0, &CompilationOptions::new(mesh.clone())).unwrap();
        let compiled = session.compile_program(&lowered).unwrap();
        assert_eq!(compiled.invocation().logical_input_types(), &[state_type.clone(), state_type.clone()]);
        assert_eq!(compiled.invocation().logical_output_types(), &[state_type.clone(), state_type.clone()]);
        assert_eq!(compiled.invocation().executable_input_shardings(), &[state_sharding.clone(), state_sharding]);
        assert_eq!(compiled.invocation().mesh(), &mesh);
        assert_eq!(
            compiled.invocation().reference_states(),
            &[ExternalReferenceBinding::new(ReferenceSource::Input { index: 0 }, Some(1))],
        );
        match compiled.serialize().unwrap() {
            Some(bytes) => {
                let restored = session.restore_compiled_program(&lowered, bytes.as_slice()).unwrap().unwrap();
                assert_eq!(restored.invocation().logical_input_types(), compiled.invocation().logical_input_types());
                assert_eq!(restored.invocation().logical_output_types(), compiled.invocation().logical_output_types());
                assert_eq!(restored.invocation().reference_states(), compiled.invocation().reference_states());
                assert_eq!(
                    restored.invocation().executable_input_shardings(),
                    compiled.invocation().executable_input_shardings(),
                );
                assert_eq!(restored.invocation().mesh(), compiled.invocation().mesh());
            }
            None => {
                // The CPU plugin does not implement executable serialization for this two-device program, so `None`
                // is the documented answer for an optional capability rather than a silently skipped round trip.
                // Either the executable query or its serialization may be the unimplemented step.
                let unsupported = match compiled.executable().executable() {
                    Ok(executable) => executable.serialize().err(),
                    Err(error) => Some(error),
                };
                assert!(matches!(unsupported, Some(PjrtError::Unimplemented { .. })));
            }
        }
    }

    #[test]
    fn test_session_restore_compiled_program() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let input_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(4)]))
            .with_sharding(Sharding::replicated(mesh.logical_mesh().clone(), 1))
            .unwrap();
        let directory = tempdir().unwrap();

        // A fresh session restores the executable from disk without invoking backend compilation.
        let disk_cache = || DiskCache::open(directory.path()).unwrap().with_write_thresholds(Duration::ZERO, 0);
        let first_session = Session::builder().client(client).disk_cache(disk_cache()).build().unwrap();
        let staged = stage::<ArrayType, ArrayType, _>(
            |x| x.sin().unwrap(),
            input_type.clone(),
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap()
        .into_inner();
        let first: CoreCompiledFunction<Session, Type, Type> =
            staged.lower(&first_session).unwrap().compile(&first_session).unwrap();
        assert_eq!(first_session.compilation_cache().statistics().compilations, 1);
        drop(first);
        drop(first_session);

        let session = Session::builder().client(client).disk_cache(disk_cache()).build().unwrap();
        let staged =
            stage::<ArrayType, ArrayType, _>(|x| x.sin().unwrap(), input_type, CompilationOptions::new(mesh.clone()))
                .unwrap()
                .into_inner();
        let lowered_function = staged.lower(&session).unwrap();
        let lowered = lowered_function.lowered_program();
        let restored_function: CoreCompiledFunction<Session, Type, Type> =
            lowered_function.clone().compile(&session).unwrap();
        let statistics = session.compilation_cache().statistics();
        assert_eq!(statistics.persistent_hits, 1);
        assert_eq!(statistics.compilations, 0);

        // A lowering without a target identity fails before reading the envelope bytes.
        let mlir_program = staged.lifted_program().unwrap().to_mlir("main", &LoweringOptions::new()).unwrap();
        let remote = LoweredProgram::new(mlir_program, lowered.invocation().clone(), Arc::new([]));
        assert_eq!(
            session.restore_compiled_program(&remote, b"truncated").err(),
            Some(Error::from(ProgramError::UnsupportedOperation {
                message: "a program lowered for a device of another process has no target identity, so this process \
                          cannot compile it"
                    .to_string(),
            })),
        );

        // Envelope framing and JSON record errors fail, while foreign formats, other schemas, and target or option
        // mismatches return `None`.
        let bytes = session.serialize_program(restored_function.program()).unwrap().unwrap();
        assert!(matches!(
            session.restore_compiled_program(lowered, b"truncated"),
            Err(Error::Compilation(CompilationError::InvalidPersistentExecutable { reason }))
                if reason == "missing persistent executable header",
        ));
        let mut truncated_record = PERSISTENT_EXECUTABLE_MAGIC.to_vec();
        truncated_record.extend_from_slice(&10u64.to_le_bytes());
        truncated_record.extend_from_slice(b"{}");
        assert!(matches!(
            session.restore_compiled_program(lowered, &truncated_record),
            Err(Error::Compilation(CompilationError::InvalidPersistentExecutable { reason }))
                if reason == "persistent executable metadata is truncated",
        ));
        let invalid_json = PersistentEnvelope::write(PERSISTENT_EXECUTABLE_MAGIC, b"not-json", &[]);
        assert!(matches!(
            session.restore_compiled_program(lowered, &invalid_json),
            Err(Error::Compilation(CompilationError::InvalidPersistentExecutable { reason }))
                if reason.starts_with("failed to decode metadata: "),
        ));
        let foreign_magic = PersistentEnvelope::write(b"RYFTXLA8", b"{}", &[]);
        assert!(session.restore_compiled_program(lowered, &foreign_magic).unwrap().is_none());

        let (_, executable) = decode_envelope(&bytes);
        let encode = |metadata: PersistentExecutableMetadata| encode_envelope(&metadata, executable);

        let mut previous_schema = decode_envelope(&bytes).0;
        previous_schema.schema_version = 1;
        assert!(session.restore_compiled_program(lowered, &encode(previous_schema)).unwrap().is_none());

        let mut future_schema = decode_envelope(&bytes).0;
        future_schema.schema_version = PERSISTENT_EXECUTABLE_SCHEMA_VERSION + 1;
        assert!(session.restore_compiled_program(lowered, &encode(future_schema)).unwrap().is_none());

        for (field, value) in [
            ("platform_name", serde_json::json!("other-platform")),
            ("platform_version", serde_json::json!("other-version")),
            ("compiler_identity", serde_json::json!("other-compiler")),
            ("device_kinds", serde_json::json!(["other-kind"])),
        ] {
            let mut changed = serde_json::to_value(decode_envelope(&bytes).0).unwrap();
            changed["identity"][field] = value;
            let changed: PersistentExecutableMetadata = serde_json::from_value(changed).unwrap();
            assert!(session.restore_compiled_program(lowered, &encode(changed)).unwrap().is_none(), "{field}");
        }

        // Invalid compilation option bytes fail, diagnostic writer options are stripped on restore, and mismatches in
        // options that affect generated code return `None`.
        let mut corrupt_options = decode_envelope(&bytes).0;
        corrupt_options.compilation_options = vec![255];
        assert!(matches!(
            session.restore_compiled_program(lowered, &encode(corrupt_options)),
            Err(Error::Compilation(CompilationError::InvalidPersistentExecutable { reason }))
                if reason.starts_with("failed to decode compilation options: "),
        ));

        let mut diagnostic_writer = decode_envelope(&bytes).0;
        let mut writer_options = diagnostic_writer.compilation_options().unwrap();
        writer_options.environment_option_overrides.insert(
            "xla_dump_to".to_string(),
            OptionOverride { value: Some(OptionValue::StringField("dump".to_string())) },
        );
        diagnostic_writer.compilation_options = writer_options.encode_to_vec();
        let restored = session.restore_compiled_program(lowered, &encode(diagnostic_writer)).unwrap().unwrap();
        assert_eq!(restored.invocation().pjrt_compilation_options(), lowered.invocation().pjrt_compilation_options());

        let mut code_affecting_writer = decode_envelope(&bytes).0;
        let mut changed_options = code_affecting_writer.compilation_options().unwrap();
        changed_options.environment_option_overrides.insert(
            "xla_cpu_enable_fast_math".to_string(),
            OptionOverride { value: Some(OptionValue::BoolField(false)) },
        );
        code_affecting_writer.compilation_options = changed_options.encode_to_vec();
        assert!(session.restore_compiled_program(lowered, &encode(code_affecting_writer)).unwrap().is_none());

        // Live kernel execution facts, runtime providers, and device assignment arities are checked before loading.
        let facts = KernelExecutionFacts::from_target(session.target().unwrap(), &mesh).unwrap();
        let key = facts.execution_key().unwrap();
        let mut matching_facts = decode_envelope(&bytes).0;
        matching_facts.invocation.kernel_execution_key = Some(key.clone());
        let restored_facts = session.restore_compiled_program(lowered, &encode(matching_facts)).unwrap().unwrap();
        assert_eq!(restored_facts.invocation().kernel_execution_key(), Some(&key));

        let mut mismatching_facts = decode_envelope(&bytes).0;
        let mut changed_key: serde_json::Value = serde_json::from_slice(key.as_bytes()).unwrap();
        changed_key[4] = serde_json::json!(facts.pjrt_version().minor + 1);
        mismatching_facts.invocation.kernel_execution_key =
            Some(KernelExecutionKey::new(serde_json::to_vec(&changed_key).unwrap()).unwrap());
        assert!(session.restore_compiled_program(lowered, &encode(mismatching_facts)).unwrap().is_none());

        let mut missing_runtime = decode_envelope(&bytes).0;
        missing_runtime.invocation.runtime_requirements = vec![RuntimeRequirement::builtin("test.missing-runtime")];
        assert!(matches!(
            session.restore_compiled_program(lowered, &encode(missing_runtime)),
            Err(Error::Runtime(RuntimeError::MissingProvider { identifier })) if identifier == "test.missing-runtime",
        ));

        let mut wrong_replicas = decode_envelope(&bytes).0;
        wrong_replicas.replica_count = 2;
        assert!(matches!(
            session.restore_compiled_program(lowered, &encode(wrong_replicas)),
            Err(Error::Compilation(CompilationError::InvalidPersistentExecutable { reason }))
                if reason == "device assignment does not match executable mesh",
        ));

        let mut wrong_assignment_len = decode_envelope(&bytes).0;
        wrong_assignment_len.device_assignment.clear();
        assert!(matches!(
            session.restore_compiled_program(lowered, &encode(wrong_assignment_len)),
            Err(Error::Compilation(CompilationError::InvalidPersistentExecutable { reason }))
                if reason == "device assignment does not match executable mesh",
        ));
    }

    #[test]
    fn test_session_restore_compiled_program_across_output_device_assignments() {
        let client = cpu_client(2);
        let directory = tempdir().unwrap();
        let session = || {
            let disk_cache = DiskCache::open(directory.path()).unwrap().with_write_thresholds(Duration::ZERO, 0);
            Session::builder().client(client).disk_cache(disk_cache).build().unwrap()
        };
        let writer = session();
        let fixture = OutputAssignmentFixture::new(&writer);
        fixture.shared().compile_staged_function(fixture.stage(true)).unwrap();

        // The disk entry carries the explicit assignment, while the restored invocation follows its own caller.
        let reader = session().with_default_device(fixture.device()).unwrap();
        let lowered = fixture.stage(false).into_inner().lower(&reader).unwrap();
        let cache = reader.compilation_cache();
        let relative = cache.compile(&reader, lowered.lowered_program()).unwrap();
        let statistics = cache.statistics();
        assert_eq!((statistics.persistent_hits, statistics.compilations), (1, 0));
        fixture.execute(&reader, &relative, true);
    }

    #[cfg(unix)]
    #[test]
    fn test_session_restore_compiled_program_from_remote_directory() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let remote = tempdir().unwrap();

        // Compiles the same function in a session of a new machine, which has its own local directory and the key that
        // consists of `byte`. Returns the numbers of persistent hits and compilations.
        let compile_on_machine = |byte: u8| {
            let home = tempdir().unwrap();
            let key_file = home.path().join("shared.key");
            write(&key_file, [byte; 32]).unwrap();
            set_permissions(&key_file, Permissions::from_mode(0o600)).unwrap();
            let disk_cache = DiskCache::open(home.path().join("cache"))
                .unwrap()
                .with_write_thresholds(Duration::ZERO, 0)
                .with_remote_directory(FileSystemPath::local(remote.path()))
                .with_key_file(key_file);
            let session = Session::builder().client(client).disk_cache(disk_cache).build().unwrap();
            compile::<ArrayType, ArrayType, _>(
                |x| x.sin().unwrap(),
                ArrayType::new_static(DataType::F32, [4]),
                &session,
                CompilationOptions::new(mesh.clone()),
            )
            .unwrap();
            let statistics = session.compilation_cache().statistics();
            (statistics.persistent_hits, statistics.compilations)
        };
        assert_eq!(compile_on_machine(1), (0, 1));
        assert_eq!(compile_on_machine(1), (1, 0));

        // A machine with another key rejects the entry and replaces it with its own.
        assert_eq!(compile_on_machine(2), (0, 1));
        assert_eq!(compile_on_machine(2), (1, 0));
    }

    #[test]
    fn test_session_restore_compiled_program_across_devices() {
        let client = cpu_client(4);
        let devices = client
            .addressable_devices()
            .unwrap()
            .into_iter()
            .map(|device| Device::from_pjrt(device).unwrap())
            .collect::<Vec<_>>();
        let directory = tempdir().unwrap();
        let session = || {
            let disk_cache = DiskCache::open(directory.path()).unwrap().with_write_thresholds(Duration::ZERO, 0);
            Session::builder().client(client).disk_cache(disk_cache).build().unwrap()
        };
        let mesh = |axis: &str, devices: &[Device]| {
            let axis = MeshAxis::new(axis, devices.len(), MeshAxisType::Explicit).unwrap();
            DeviceMesh::new(LogicalMesh::new(vec![axis]).unwrap(), devices.to_vec()).unwrap()
        };

        // Compiles `sin` over a vector split along the only axis of `mesh` in a fresh session that shares the disk
        // cache, and returns its output for an input on `mesh` with the persistent hits and the compilations of that
        // session.
        let compile_on_mesh = |mesh: &DeviceMesh| {
            let session = session();
            let axis = mesh.logical_mesh().axes()[0].name().to_string();
            let sharding =
                Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded([axis])]).unwrap();
            let vector_type = ArrayType::new_static(DataType::F32, [4]).with_sharding(sharding).unwrap();
            let function = compile::<ArrayType, ArrayType, _>(
                |x| x.sin().unwrap(),
                vector_type.clone(),
                &session,
                CompilationOptions::new(mesh.clone()),
            )
            .unwrap();
            let statistics = session.compilation_cache().statistics();
            let input = Array::from_host_buffer(
                &session,
                vector_type,
                mesh.clone(),
                None,
                values_to_bytes::<f32>(&[0.0, 1.0, 2.0, 3.0]).as_slice(),
            )
            .unwrap();
            (function.call(input).unwrap(), statistics.persistent_hits, statistics.compilations)
        };
        let expected = [0.0f32, 1.0, 2.0, 3.0].map(f32::sin).to_vec();

        // The first compilation writes the executable for the first two devices.
        let (output, hits, compilations) = compile_on_mesh(&mesh("x", &devices[..2]));
        assert_eq!((hits, compilations), (0, 1));
        assert_eq!(output.mesh().devices(), &devices[..2]);
        assert_eq!(output.copy_to_host().unwrap().elements::<f32>().unwrap(), expected);

        // The same program on the last two devices restores that executable without compiling and runs it there.
        let (output, hits, compilations) = compile_on_mesh(&mesh("x", &devices[2..]));
        assert_eq!((hits, compilations), (1, 0));
        assert_eq!(output.mesh().devices(), &devices[2..]);
        assert_eq!(output.copy_to_host().unwrap().elements::<f32>().unwrap(), expected);

        // Another logical mesh or another device count needs another executable.
        let (_, hits, compilations) = compile_on_mesh(&mesh("y", &devices[2..]));
        assert_eq!((hits, compilations), (0, 1));
        let (_, hits, compilations) = compile_on_mesh(&mesh("x", &devices[..1]));
        assert_eq!((hits, compilations), (0, 1));
    }

    #[test]
    fn test_session_restore_compiled_program_binds_the_requesting_mesh() {
        let client = cpu_client(4);
        let devices = client
            .addressable_devices()
            .unwrap()
            .into_iter()
            .map(|device| Device::from_pjrt(device).unwrap())
            .collect::<Vec<_>>();
        let session = Session::builder().client(client).build().unwrap();
        let lower = |axis: &str, devices: &[Device]| {
            let axis = MeshAxis::new(axis, devices.len(), MeshAxisType::Explicit).unwrap();
            let mesh = DeviceMesh::new(LogicalMesh::new(vec![axis]).unwrap(), devices.to_vec()).unwrap();
            let program = external_reference_read_program(replicated_vector_type(&mesh, 4));
            session.lower_program(&program, 0, &CompilationOptions::new(mesh)).unwrap()
        };
        let writer = lower("x", &devices[..2]);
        let bytes = session.serialize_program(&session.compile_program(&writer).unwrap()).unwrap().unwrap();

        // A program on two other devices loads the executable for its own devices with its own options.
        let reader = lower("x", &devices[2..]);
        let restored = session.deserialize_program(&reader, &bytes).unwrap().unwrap();
        assert_eq!(restored.invocation().mesh(), reader.invocation().mesh());
        assert_eq!(restored.invocation().pjrt_compilation_options(), reader.invocation().pjrt_compilation_options());
        assert_eq!(
            flatten_device_assignment(&restored.executable().device_assignment().unwrap()).unwrap(),
            vec![devices[2].id() as u64, devices[3].id() as u64],
        );

        // Another logical mesh, or another pattern of processes over the positions of the mesh, needs another
        // executable.
        assert!(session.deserialize_program(&lower("y", &devices[2..]), &bytes).unwrap().is_none());
        let (mut metadata, executable) = decode_envelope(&bytes);
        metadata.invocation.mesh.devices[1].process_index += 1;
        assert!(session.deserialize_program(&reader, &encode_envelope(&metadata, executable)).unwrap().is_none());
    }

    #[test]
    fn test_session_restore_compiled_program_with_unavailable_devices() {
        let writer_client = cpu_client(2);
        let writer = Session::builder().client(writer_client).build().unwrap();
        let writer_device = Device::from_pjrt(&writer_client.addressable_devices().unwrap()[1]).unwrap();
        let writer_mesh = DeviceMesh::new(LogicalMesh::single_device(), vec![writer_device]).unwrap();
        let program = external_reference_read_program(replicated_scalar_type(&writer_mesh, DataType::F32));
        let lowered = writer.lower_program(&program, 0, &CompilationOptions::new(writer_mesh)).unwrap();
        let bytes = writer.compile_program(&lowered).unwrap().serialize().unwrap().unwrap();

        let reader_client = cpu_client(1);
        let reader = Session::builder().client(reader_client).build().unwrap();
        assert!(reader.target().unwrap().device(writer_device.id()).is_none());
        assert!(reader.restore_compiled_program(&lowered, &bytes).unwrap().is_none());

        // A requester can still use the executable by binding its mesh position to a device the reader has.
        let reader_device = Device::from_pjrt(&reader_client.addressable_devices().unwrap()[0]).unwrap();
        let reader_mesh = DeviceMesh::new(LogicalMesh::single_device(), vec![reader_device]).unwrap();
        let rebound = reader.lower_program(&program, 0, &CompilationOptions::new(reader_mesh.clone())).unwrap();
        assert_eq!(
            reader.restore_compiled_program(&rebound, &bytes).unwrap().unwrap().invocation().mesh(),
            &reader_mesh,
        );
    }

    #[test]
    fn test_session_restore_compiled_program_ignores_diagnostic_xla_flags() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let program = external_reference_read_program(replicated_scalar_type(&mesh, DataType::F32));
        let lowered = session.lower_program(&program, 0, &CompilationOptions::new(mesh)).unwrap();
        let bytes = session.serialize_program(&session.compile_program(&lowered).unwrap()).unwrap().unwrap();
        let (metadata, executable) = decode_envelope(&bytes);
        let xla_flags = std::env::var("XLA_FLAGS").unwrap_or_default();

        // The envelope records the canonical flags of the process that wrote it, which is simulated here for a writer
        // whose `XLA_FLAGS` extend those of this process.
        let written_under = |xla_flags: String| {
            let mut metadata = serde_json::to_value(&metadata).unwrap();
            metadata["identity"]["xla_flags"] = serde_json::json!(TargetIdentity::canonical_xla_flags(&xla_flags));
            encode_envelope(&serde_json::from_value(metadata).unwrap(), executable)
        };

        // An executable written by a process that also dumped its programs restores in this one, while an executable
        // written under a flag that changes generated code does not.
        let dumped = written_under(format!("{xla_flags} --xla_dump_to=dump --xla_dump_hlo_as_text"));
        assert!(session.deserialize_program(&lowered, &dumped).unwrap().is_some());
        let changed = written_under(format!("{xla_flags} --xla_cpu_enable_fast_math=true"));
        assert!(session.deserialize_program(&lowered, &changed).unwrap().is_none());
    }

    #[test]
    fn test_session_restore_compiled_program_requires_runtime_contracts_for_effect_metadata() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap().with_device_mesh(mesh.clone());
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let predicate = builder.add_input(replicated_scalar_type(&mesh, DataType::Boolean).into());
        let value = builder.add_input(replicated_scalar_type(&mesh, DataType::F32).into());
        builder
            .add_instruction(AssertOperation::<Type>::new("test predicate"), Vec::new(), vec![predicate], None)
            .unwrap();
        builder
            .add_instruction(PrintOperation::<ArrayType>::new("test value"), Vec::new(), vec![value], None)
            .unwrap();
        let program = builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![value], vec![Placeholder; 2], vec![Placeholder])
            .unwrap();
        let lowered = session.lower_program(&program, 0, &CompilationOptions::new(mesh)).unwrap();
        let compiled = session.compile_program(&lowered).unwrap();
        let bytes = session.serialize_program(&compiled).unwrap().unwrap();
        let envelope = PersistentEnvelope::read(PERSISTENT_EXECUTABLE_MAGIC, &bytes).unwrap().unwrap();
        let baseline: PersistentExecutableMetadata = serde_json::from_slice(envelope.record()).unwrap();
        assert!(baseline.invocation.requires_assertion_handler);
        assert!(baseline.invocation.ordered_io);
        let restored = session.deserialize_program(&lowered, &bytes).unwrap().unwrap();
        assert_eq!(restored.invocation().runtime_requirements(), baseline.invocation.runtime_requirements);

        // Only the identifier and ABI version of each requirement are written into the envelope.
        let metadata: serde_json::Value = serde_json::from_slice(envelope.record()).unwrap();
        assert_eq!(
            metadata["invocation"]["runtime_requirements"],
            serde_json::json!([
                {"identifier": "ryft.assert", "abi_version": 1},
                {"identifier": "ryft.ordered-io", "abi_version": 1},
                {"identifier": "ryft.print", "abi_version": 1},
            ]),
        );

        // Each declared effect handler requires a matching ABI version 1 contract.
        for identifier in ["ryft.assert", ORDERED_IO_RUNTIME_IDENTIFIER] {
            for replacement in [None, Some(2)] {
                let mut metadata = decode_envelope(&bytes).0;
                metadata
                    .invocation
                    .runtime_requirements
                    .retain(|requirement| requirement.identifier() != identifier);
                if let Some(version) = replacement {
                    metadata
                        .invocation
                        .runtime_requirements
                        .push(RuntimeRequirement::new(identifier, version).unwrap());
                }
                assert!(matches!(
                    session.deserialize_program(&lowered, &encode_envelope(&metadata, envelope.payload())),
                    Err(Error::Compilation(CompilationError::InvalidPersistentExecutable { reason }))
                        if reason == format!(
                            "effect metadata requires runtime extension `{identifier}` with ABI version 1",
                        ),
                ));
            }
        }
    }

    #[test]
    fn test_session_restore_compiled_program_validates_ordered_io_signature() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let (session, captured) = session_with_print_capture(client).unwrap();
        let input = f64_vector(&session, &mesh, &[3.0]);
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let input_atom = builder.add_input(input.r#type().into_owned().into());
        builder
            .add_instruction(PrintOperation::<ArrayType>::new("ordered"), Vec::new(), vec![input_atom], None)
            .unwrap();
        let program = builder.build::<Vec<Constant>, Vec<Constant>>(Vec::new(), vec![Placeholder], Vec::new()).unwrap();
        let lowered = session.lower_program(&program, 0, &CompilationOptions::new(mesh)).unwrap();
        let compiled = session.compile_program(&lowered).unwrap();
        assert!(compiled.invocation().boundary_mapping().has_ordered_io());
        let bytes = compiled.serialize().unwrap().unwrap();

        let restored = session.restore_compiled_program(&lowered, &bytes).unwrap().unwrap();
        assert_eq!(restored.invocation().boundary_mapping(), compiled.invocation().boundary_mapping());
        let outputs = session.execute_using_arrays(&restored, vec![input]).unwrap();
        session.synchronize().unwrap();
        let prints = captured.take_lines();
        assert!(outputs.is_empty());
        assert_eq!(prints, vec!["ordered: [3.0]"]);

        let (mut metadata, executable) = decode_envelope(&bytes);
        metadata.invocation.ordered_io = false;
        let corrupted = encode_envelope(&metadata, executable);
        assert!(matches!(
            session.restore_compiled_program(&lowered, &corrupted),
            Err(Error::Compilation(CompilationError::InvalidPersistentExecutable { reason }))
                if reason == "effect signature does not match executable outputs",
        ));
    }

    #[test]
    fn test_session_load_compiled_program() {
        let writer_client = cpu_client(2);
        let writer = Session::builder().client(writer_client).build().unwrap();
        let second_device = Device::from_pjrt(&writer_client.addressable_devices().unwrap()[1]).unwrap();
        let writer_mesh = DeviceMesh::new(LogicalMesh::single_device(), vec![second_device]).unwrap();
        let program = external_reference_read_program(replicated_scalar_type(&writer_mesh, DataType::F32));
        let lowered = writer.lower_program(&program, 0, &CompilationOptions::new(writer_mesh.clone())).unwrap();
        let bytes = writer.compile_program(&lowered).unwrap().serialize().unwrap().unwrap();

        // Detached loading preserves the writer's stored mesh and executes on that device.
        let loaded = writer.load_compiled_program(&bytes, None).unwrap().unwrap();
        assert_eq!(loaded.invocation().mesh(), &writer_mesh);
        let array = f32_scalar(&writer, &writer_mesh, 6.0);
        let reference = Value::Reference(Reference::new(ArrayReference::new(array), writer.clone()));
        let outputs = writer.execute_async(&loaded, vec![reference]).r#await().unwrap();
        assert_eq!(program_array(&outputs[0]).mesh().devices(), &[second_device]);
        assert_eq!(program_array(&outputs[0]).copy_to_host().unwrap().elements::<f32>().unwrap(), vec![6.0]);

        // A session that lacks the writer's device or sees another format returns `None`.
        let reader = Session::builder().client(cpu_client(1)).build().unwrap();
        assert!(reader.load_compiled_program(&bytes, None).unwrap().is_none());
        let foreign = PersistentEnvelope::write(b"RYFTXLA8", b"{}", &[]);
        assert!(writer.load_compiled_program(&foreign, None).unwrap().is_none());

        // When the options carry no device assignment (i.e., portable loading) and the recorded device assignment
        // disagrees with the loaded executable's devices, detached loading returns `None`.
        let (mut wrong_portable_devices, executable) = decode_envelope(&bytes);
        let mut portable_options = wrong_portable_devices.compilation_options().unwrap();
        portable_options.executable_build_options.as_mut().unwrap().device_assignment = None;
        wrong_portable_devices.compilation_options = portable_options.encode_to_vec();
        wrong_portable_devices.device_assignment = vec![second_device.id() as u64 + 10];
        assert!(
            writer
                .load_compiled_program(&encode_envelope(&wrong_portable_devices, executable), None)
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn test_persistent_envelope_read() {
        let bytes = PersistentEnvelope::write(b"RYFTTEST", b"{}", b"payload");
        assert_eq!(&bytes[..8], b"RYFTTEST");
        assert_eq!(&bytes[8..16], &2u64.to_le_bytes());
        let envelope = PersistentEnvelope::read(b"RYFTTEST", &bytes).unwrap().unwrap();
        assert_eq!(envelope.record(), b"{}");
        assert_eq!(envelope.payload(), b"payload");

        let empty = PersistentEnvelope::write(b"RYFTTEST", b"", b"");
        let empty_envelope = PersistentEnvelope::read(b"RYFTTEST", &empty).unwrap().unwrap();
        assert!(empty_envelope.record().is_empty());
        assert!(empty_envelope.payload().is_empty());

        // An envelope of another format is not an error, while a missing header and a truncated record are.
        assert!(matches!(PersistentEnvelope::read(b"RYFTELSE", &bytes), Ok(None)));
        assert_eq!(
            PersistentEnvelope::read(b"RYFTTEST", &bytes[..15]).err(),
            Some(PersistentEnvelopeError::MissingHeader),
        );
        assert_eq!(
            PersistentEnvelope::read(b"RYFTTEST", &bytes[..17]).err(),
            Some(PersistentEnvelopeError::TruncatedRecord),
        );
        let mut oversized = bytes;
        oversized[8..16].copy_from_slice(&u64::MAX.to_le_bytes());
        assert_eq!(
            PersistentEnvelope::read(b"RYFTTEST", &oversized).err(),
            Some(PersistentEnvelopeError::TruncatedRecord),
        );
    }

    #[test]
    fn test_persistent_mapping() {
        assert_eq!(persistent_mapping(&[]), Ok(Vec::new()));
        assert_eq!(persistent_mapping(&[Some(0), None, Some(3)]), Ok(vec![Some(0), None, Some(3)]));
    }

    #[test]
    fn test_decode_automatic_layouts() {
        let explicit = ArrayType::new_static(DataType::F32, [2, 3])
            .with_layout(Layout::Tiled(TiledLayout::new(vec![0, 1], Vec::new())));
        let bounds = DimensionBounds::new(1, Some(4)).unwrap();
        let dynamic_vector =
            ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(DimensionVariable::new("n", bounds))]));
        let dynamic_matrix = ArrayType::new(
            DataType::F32,
            Shape::new(vec![
                Dimension::Dynamic(DimensionVariable::new("m", bounds)),
                Dimension::Dynamic(DimensionVariable::new("n", bounds)),
            ]),
        );

        // Empty and all-false vectors normalize to empty without requiring eligible types on unflagged slots.
        assert_eq!(
            decode_automatic_layouts(Vec::new(), std::slice::from_ref(&explicit), BoundarySide::Input),
            Ok(Vec::new()),
        );
        assert_eq!(
            decode_automatic_layouts(
                vec![false, false],
                &[explicit.clone(), dynamic_matrix.clone()],
                BoundarySide::Output,
            ),
            Ok(Vec::new()),
        );

        // Dynamic rank-2 inputs and dynamic rank-1 outputs both admit automatic layouts when they have no layout.
        assert_eq!(
            decode_automatic_layouts(
                vec![true, false],
                &[dynamic_matrix.clone(), explicit.clone()],
                BoundarySide::Input,
            ),
            Ok(vec![true, false]),
        );
        assert_eq!(
            decode_automatic_layouts(vec![true], std::slice::from_ref(&dynamic_vector), BoundarySide::Output),
            Ok(vec![true]),
        );

        // Arity mismatches, explicit layouts on flagged slots, and dynamic outputs above rank-1 are rejected.
        assert_eq!(
            decode_automatic_layouts(vec![true], &[], BoundarySide::Input),
            Err("the automatic input layout flags do not match the public input count".to_string()),
        );
        assert_eq!(
            decode_automatic_layouts(vec![true], &[], BoundarySide::Output),
            Err("the automatic output layout flags do not match the public output count".to_string()),
        );
        assert_eq!(
            decode_automatic_layouts(vec![true], std::slice::from_ref(&explicit), BoundarySide::Input),
            Err("public input 0 requests both an automatic layout and an explicit layout".to_string()),
        );
        assert_eq!(
            decode_automatic_layouts(vec![true], std::slice::from_ref(&explicit), BoundarySide::Output),
            Err("public output 0 requests both an automatic layout and an explicit layout".to_string()),
        );
        assert_eq!(
            decode_automatic_layouts(vec![true], std::slice::from_ref(&dynamic_matrix), BoundarySide::Output),
            Err("public output 0 requests an automatic layout for a dynamic shape of rank greater than one".to_string()),
        );
    }
}
