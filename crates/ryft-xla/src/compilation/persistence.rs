//! Persistent serialization of compiled XLA executables together with their invocation contracts.
//!
//! `CompiledProgram::serialize` writes a versioned envelope that consists of a fixed magic header, the little-endian
//! length of a JSON metadata record, that record, and the serialized PJRT executable bytes. The metadata records
//! everything that executions need besides the native executable (i.e., the logical signature with its shared dynamic
//! dimension variables, the mapping between logical values and executable slots, external reference states,
//! effects, runtime requirements, shardings, the device mesh and assignment, and the identity of the target and the
//! compiler) in stable explicit encodings rather than Rust enum discriminants.
//!
//! `Session::restore_compiled_program` validates that metadata against the loading session and the requesting
//! lowered program before it loads the native bytes, and binds the executable to the devices of that program when the
//! platform identifies devices by position. `Session::load_compiled_program` loads an envelope with the contract and
//! the devices that it was written with. Envelopes from other schemas, targets, compilers, meshes, or device
//! assignments load as `None` so that callers can recompile, while malformed metadata of a supported schema is an
//! error. Persistent cache directories must be trusted sources of executable code.
//!
//! `PersistentArraySignature::into_canonical` also provides the representation of program input and output types
//! that compilation keys use, which omits the diagnostic names of dimension variables.

use std::time::Duration;

use prost::Message;
use serde::{Deserialize, Serialize};

use ryft_core::{
    ArrayType, DataType, Device, DeviceMesh, Dimension, DimensionBounds, DimensionVariable, ExternalReferenceBinding,
    Layout, LogicalMesh, Memory, MeshAxis, MeshAxisType, ReferenceSource, Shape, Sharding, ShardingDimension,
    StridedLayout, Tile, TileDimension, TiledLayout, UnreducedKind,
};
use ryft_pjrt::protos::{CompilationOptions as PjrtCompilationOptions, DeviceAssignment};
use ryft_pjrt::{BufferType, LoadOptions};

use crate::compilation::keys::COMPILER_IDENTITY;
use crate::compilation::options::persistent_compilation_options_bytes;
use crate::compilation::programs::{
    CompiledProgram, LoweredProgram, OutputDeviceAssignment, ProgramInvocationMetadata,
};
use crate::compilation::{CompilationError, ProgramBoundarySide};
use crate::execution::flatten_device_assignment;
use crate::lowering::programs::MlirProgramBoundaryMapping;
use crate::sessions::targets::TargetIdentity;
use crate::{
    Error, ORDERED_IO_RUNTIME_IDENTIFIER, RuntimeRequirement, Session, Target, normalize_runtime_requirements,
};

// TODO(eaplatanios): Review this module.

/// Fixed header identifying the executable envelope (refer to [`PersistentEnvelope`]).
const PERSISTENT_EXECUTABLE_MAGIC: &[u8; 8] = b"RYFTXL01";

/// Metadata schema emitted by executable serialization.
const PERSISTENT_EXECUTABLE_SCHEMA_VERSION: u32 = 1;

/// Persisted binding recipe for one program reference state.
#[derive(Copy, Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
struct PersistentReferenceState {
    /// Source of the external reference among the captures or the public inputs.
    source: PersistentReferenceSource,

    /// Hidden program output containing the final state, or `None` for a read-only reference.
    logical_output_index: Option<u64>,
}

impl PersistentReferenceState {
    /// Encodes program reference state bindings in their stable format without runtime reference handles.
    fn encode(states: &[ExternalReferenceBinding]) -> Vec<Self> {
        states
            .iter()
            .map(|state| Self {
                source: match state.source() {
                    ReferenceSource::Capture { index } => PersistentReferenceSource::Capture { index: index as u64 },
                    ReferenceSource::Input { index } => PersistentReferenceSource::PublicInput { index: index as u64 },
                },
                logical_output_index: state.output_index().map(|index| index as u64),
            })
            .collect()
    }

    /// Decodes program reference state bindings without runtime reference handles.
    fn decode(states: Vec<Self>) -> Result<Vec<ExternalReferenceBinding>, Error> {
        let to_usize = |value: u64| {
            usize::try_from(value).map_err(|_| {
                Error::Compilation(CompilationError::InvalidPersistentExecutable {
                    reason: format!("value {value} does not fit in `usize`"),
                })
            })
        };
        states
            .into_iter()
            .map(|state| {
                let source = match state.source {
                    PersistentReferenceSource::Capture { index } => {
                        ReferenceSource::Capture { index: to_usize(index)? }
                    }
                    PersistentReferenceSource::PublicInput { index } => {
                        ReferenceSource::Input { index: to_usize(index)? }
                    }
                };
                Ok(ExternalReferenceBinding::new(source, state.logical_output_index.map(to_usize).transpose()?))
            })
            .collect()
    }
}

/// Persisted mapping from a logical axis to a hidden executable slot for one bounded dynamic dimension.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub(crate) struct PersistentBoundaryDimension {
    /// Logical flattened input or output index containing the dynamic axis.
    logical_index: u64,

    /// Axis within the logical array.
    axis: u64,

    /// Executable index of the hidden input or output carrying the runtime extent.
    executable_index: u64,
}

impl PersistentBoundaryDimension {
    /// Encodes the hidden extent slots of the bounded dynamic inputs in the boundary mapping.
    pub(crate) fn from_input_dimensions(boundary_mapping: &MlirProgramBoundaryMapping) -> Vec<Self> {
        boundary_mapping
            .input_dimensions()
            .iter()
            .map(|dimension| Self {
                logical_index: dimension.logical_input_index() as u64,
                axis: dimension.axis() as u64,
                executable_index: dimension.executable_input_index() as u64,
            })
            .collect()
    }

    /// Encodes the hidden extent slots of the bounded dynamic outputs in the boundary mapping.
    pub(crate) fn from_output_dimensions(boundary_mapping: &MlirProgramBoundaryMapping) -> Vec<Self> {
        boundary_mapping
            .output_dimensions()
            .iter()
            .map(|dimension| Self {
                logical_index: dimension.logical_output_index() as u64,
                axis: dimension.axis() as u64,
                executable_index: dimension.executable_output_index() as u64,
            })
            .collect()
    }
}

/// Program input and output types with a shared table of dimension variables. Decoding recreates each variable once
/// and preserves its diagnostic name.
#[derive(Serialize, Deserialize)]
pub(crate) struct PersistentArraySignature {
    /// Shared dynamic variables numbered by first occurrence across inputs and outputs.
    variables: Vec<PersistentDimensionVariable>,

    /// Logical input array types, which start with the captures.
    logical_input_types: Vec<PersistentArrayType>,

    /// Logical output array types, which end with the hidden final reference states.
    logical_output_types: Vec<PersistentArrayType>,
}

impl PersistentArraySignature {
    /// Encodes logical input and output types with shared dynamic dimension variables numbered by first occurrence.
    pub(crate) fn encode(logical_input_types: &[ArrayType], logical_output_types: &[ArrayType]) -> Self {
        let mut variables = Vec::<DimensionVariable>::new();
        let mut encode_type = |r#type: &ArrayType| {
            let shape = r#type
                .shape()
                .dimensions()
                .iter()
                .map(|dimension| match dimension {
                    Dimension::Static(value) => PersistentDimension::Static(*value as u64),
                    Dimension::Dynamic(variable) => {
                        let index = variables.iter().position(|existing| existing == variable).unwrap_or_else(|| {
                            variables.push(variable.clone());
                            variables.len() - 1
                        });
                        PersistentDimension::Dynamic { variable: index as u64 }
                    }
                })
                .collect();
            PersistentArrayType {
                data_type: encode_data_type(r#type.data_type()),
                shape,
                layout: r#type.layout().map(PersistentLayout::from),
                sharding: r#type.sharding().map(PersistentSharding::from),
                memory: match r#type.memory() {
                    Memory::Device => PersistentMemory::Device,
                    Memory::Host { pinned } => PersistentMemory::Host(pinned),
                },
            }
        };
        let logical_input_types = logical_input_types.iter().map(&mut encode_type).collect();
        let logical_output_types = logical_output_types.iter().map(&mut encode_type).collect();
        let variables = variables
            .into_iter()
            .map(|variable| PersistentDimensionVariable {
                name: variable.name().to_string(),
                lower: variable.bounds().lower() as u64,
                upper: variable.bounds().upper().map(|upper| upper as u64),
            })
            .collect();
        Self { variables, logical_input_types, logical_output_types }
    }

    /// Removes variable names, which only serve diagnostics, from the stable representation that compilation keys use.
    pub(super) fn into_canonical(self) -> PersistentCanonicalArraySignature {
        PersistentCanonicalArraySignature {
            variables: self
                .variables
                .into_iter()
                .map(|variable| PersistentCanonicalDimensionVariable { lower: variable.lower, upper: variable.upper })
                .collect(),
            logical_input_types: self.logical_input_types,
            logical_output_types: self.logical_output_types,
        }
    }

    /// Decodes input and output types while recreating each shared dynamic dimension variable exactly once.
    pub(crate) fn decode(self) -> Result<(Vec<ArrayType>, Vec<ArrayType>), Error> {
        let variables = self
            .variables
            .into_iter()
            .map(|variable| {
                let bounds = DimensionBounds::new(
                    usize::try_from(variable.lower).map_err(|_| {
                        Error::Compilation(CompilationError::InvalidPersistentExecutable {
                            reason: format!("value {} does not fit in `usize`", variable.lower),
                        })
                    })?,
                    variable
                        .upper
                        .map(|value| {
                            usize::try_from(value).map_err(|_| {
                                Error::Compilation(CompilationError::InvalidPersistentExecutable {
                                    reason: format!("value {value} does not fit in `usize`"),
                                })
                            })
                        })
                        .transpose()?,
                )
                .map_err(|error| {
                    Error::Compilation(CompilationError::InvalidPersistentExecutable { reason: error.to_string() })
                })?;
                Ok(DimensionVariable::new(variable.name, bounds))
            })
            .collect::<Result<Vec<_>, Error>>()?;
        let decode_type = |r#type: PersistentArrayType| -> Result<ArrayType, Error> {
            let shape = Shape::new(
                r#type
                    .shape
                    .into_iter()
                    .map(|dimension| match dimension {
                        PersistentDimension::Static(value) => usize::try_from(value)
                            .map_err(|_| {
                                Error::Compilation(CompilationError::InvalidPersistentExecutable {
                                    reason: format!("value {value} does not fit in `usize`"),
                                })
                            })
                            .map(Dimension::Static),
                        PersistentDimension::Dynamic { variable } => variables
                            .get(usize::try_from(variable).map_err(|_| {
                                Error::Compilation(CompilationError::InvalidPersistentExecutable {
                                    reason: format!("value {variable} does not fit in `usize`"),
                                })
                            })?)
                            .cloned()
                            .map(Dimension::Dynamic)
                            .ok_or_else(|| {
                                Error::Compilation(CompilationError::InvalidPersistentExecutable {
                                    reason: "array type references an unknown dimension variable".into(),
                                })
                            }),
                    })
                    .collect::<Result<Vec<_>, _>>()?,
            );
            let memory = match r#type.memory {
                PersistentMemory::Device => Memory::Device,
                PersistentMemory::Host(pinned) => Memory::Host { pinned },
            };
            ArrayType::new(decode_data_type(r#type.data_type)?, shape)
                .with_layout(r#type.layout.map(Layout::try_from).transpose()?)
                .with_sharding(r#type.sharding.map(Sharding::try_from).transpose()?)
                .map(|r#type| r#type.with_memory(memory))
                .map_err(|error| {
                    Error::Compilation(CompilationError::InvalidPersistentExecutable { reason: error.to_string() })
                })
        };
        let logical_input_types =
            self.logical_input_types.into_iter().map(&decode_type).collect::<Result<Vec<_>, _>>()?;
        let logical_output_types =
            self.logical_output_types.into_iter().map(decode_type).collect::<Result<Vec<_>, _>>()?;
        Ok((logical_input_types, logical_output_types))
    }
}

/// Cache identity for program input and output types. Variable names are omitted and variables are numbered by
/// first occurrence, preserving their sharing and bounds.
#[derive(Serialize)]
pub(super) struct PersistentCanonicalArraySignature {
    /// Shared dynamic variables numbered by first occurrence across inputs and outputs.
    variables: Vec<PersistentCanonicalDimensionVariable>,

    /// Logical input array types, which start with the captures.
    logical_input_types: Vec<PersistentArrayType>,

    /// Logical output array types, which end with the hidden final reference states.
    logical_output_types: Vec<PersistentArrayType>,
}

/// Stable logical sharding record. Conversions retain the mesh, dimension assignments, and reduction state.
#[derive(Serialize, Deserialize)]
pub(crate) struct PersistentSharding {
    /// Logical mesh used by the sharding.
    mesh: PersistentLogicalMesh,

    /// Sharding of each array dimension in axis order.
    dimensions: Vec<PersistentShardingDimension>,

    /// Mesh axes whose partial values await reduction.
    unreduced_axes: Vec<String>,

    /// Reduction required to combine partial values.
    unreduced_kind: PersistentUnreducedKind,

    /// Mesh axes along which the value has already been reduced.
    reduced_axes: Vec<String>,

    /// Manual mesh axes across which the value can vary.
    varying_manual_axes: Vec<String>,
}

impl From<&Sharding> for PersistentSharding {
    fn from(value: &Sharding) -> Self {
        Self {
            mesh: PersistentLogicalMesh::from(value.mesh()),
            dimensions: value
                .dimensions()
                .iter()
                .map(|dimension| match dimension {
                    ShardingDimension::Replicated => PersistentShardingDimension::Replicated,
                    ShardingDimension::Sharded(axes) => PersistentShardingDimension::Sharded(axes.clone()),
                    ShardingDimension::Unconstrained => PersistentShardingDimension::Unconstrained,
                })
                .collect(),
            unreduced_axes: value.unreduced_axes().iter().cloned().collect(),
            unreduced_kind: value.unreduced_kind().into(),
            reduced_axes: value.reduced_axes().iter().cloned().collect(),
            varying_manual_axes: value.varying_manual_axes().iter().cloned().collect(),
        }
    }
}

impl TryFrom<PersistentSharding> for Sharding {
    type Error = Error;

    fn try_from(value: PersistentSharding) -> Result<Self, Self::Error> {
        Sharding::new(
            LogicalMesh::try_from(value.mesh)?,
            value
                .dimensions
                .into_iter()
                .map(|dimension| match dimension {
                    PersistentShardingDimension::Replicated => ShardingDimension::Replicated,
                    PersistentShardingDimension::Sharded(axes) => ShardingDimension::Sharded(axes),
                    PersistentShardingDimension::Unconstrained => ShardingDimension::Unconstrained,
                })
                .collect(),
        )
        .and_then(|sharding| sharding.with_unreduced_axes(value.unreduced_axes))
        .and_then(|sharding| sharding.with_unreduced_kind(value.unreduced_kind.into()))
        .and_then(|sharding| sharding.with_reduced_axes(value.reduced_axes))
        .and_then(|sharding| sharding.with_varying_manual_axes(value.varying_manual_axes))
        .map_err(|error| {
            Error::Compilation(CompilationError::InvalidPersistentExecutable { reason: error.to_string() })
        })
    }
}

/// Logical mesh and ordered device identities in the transport format, either concrete or positional.
#[derive(PartialEq, Serialize, Deserialize)]
struct PersistentDeviceMesh {
    /// Logical shape and axis kinds of the mesh.
    logical_mesh: PersistentLogicalMesh,

    /// Devices in the concrete mesh order.
    devices: Vec<PersistentDevice>,
}

impl PersistentDeviceMesh {
    /// Encodes `mesh` with its concrete device identifiers and process indices, or, when `positional_devices` is set,
    /// with the position of each device in the mesh in place of its identifier and with process indices renumbered by
    /// first occurrence. The positional encoding keeps the logical mesh, the device count, and which positions share a
    /// process (e.g., one process with eight devices and two processes with four devices each differ), but not which
    /// devices and processes those are. Persistent compilation keys use it on the platforms whose executables do not
    /// depend on which devices of the same kinds they run on (refer to
    /// [`TargetIdentity::identifies_devices_by_position`]), and the loading of persisted executables compares meshes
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
        Self { logical_mesh: PersistentLogicalMesh::from(mesh.logical_mesh()), devices }
    }
}

impl TryFrom<PersistentDeviceMesh> for DeviceMesh {
    type Error = Error;

    fn try_from(value: PersistentDeviceMesh) -> Result<Self, Self::Error> {
        DeviceMesh::new(
            LogicalMesh::try_from(value.logical_mesh)?,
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

/// Persisted form of the [`ProgramInvocationMetadata`] fields shared by compilation keys and stored executables.
/// The logical signature and PJRT compilation options are encoded beside it, because a key encodes them canonically
/// (i.e., without the names of dimension variables and with sorted protobuf maps), while a stored executable encodes
/// them so that they decode to what they were.
#[derive(Serialize, Deserialize)]
pub(super) struct PersistentInvocation {
    /// Compilation and execution mesh, which is concrete in stored executables and positional in the persistent
    /// compilation keys of the platforms that identify devices by position.
    mesh: PersistentDeviceMesh,

    /// Number of leading program inputs supplied by captures.
    capture_count: u64,

    /// Number of leading program outputs exposed in the public result.
    output_count: u64,

    /// External reference binding recipes without live reference handles.
    reference_states: Vec<PersistentReferenceState>,

    /// Executable input slot for each logical input, or `None` for erased arrays.
    input_mapping: Vec<Option<u64>>,

    /// Whether each logical input is erased because the executable never reads it, or empty when every input is read.
    unread_inputs: Vec<bool>,

    /// Executable output slot for each logical output, or `None` for erased arrays.
    output_mapping: Vec<Option<u64>>,

    /// Hidden extent inputs for bounded dynamic input dimensions.
    input_dimensions: Vec<PersistentBoundaryDimension>,

    /// Hidden extent outputs for bounded dynamic output dimensions.
    output_dimensions: Vec<PersistentBoundaryDimension>,

    /// Whether a native ordered I/O slot is present after the array and extent slots.
    ordered_io: bool,

    /// Whether completion includes unordered I/O without a boundary slot.
    unordered_io: bool,

    /// Whether every ordered I/O occurrence is `DeviceOrderedIo`, permitting per-device execution.
    device_ordered_io: bool,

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

    /// Array input shardings in executable order.
    executable_input_shardings: Vec<PersistentSharding>,

    /// Public outputs whose physical layout the compiler chooses, or empty when none is requested.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    automatic_output_layouts: Vec<bool>,

    /// Runtime placements of all logical outputs, including the auto mesh axes that output types never record.
    logical_output_shardings: Vec<PersistentSharding>,

    /// Whether executions commit each program output whatever the commitment of their inputs. Lowerings of the same
    /// module can differ here. For example, placing an array in memory it already occupies lowers to the same module
    /// as the identity but commits the output.
    logical_committed_outputs: Vec<bool>,

    /// Exact execution facts for selected kernels, absent for ordinary executables.
    kernel_execution_facts: Option<Vec<u8>>,
}

impl PersistentInvocation {
    /// Encodes the contract of `invocation` in its stable format, with the positional encoding of its mesh when
    /// `positional_devices` is set (refer to [`PersistentDeviceMesh::new`]).
    pub(super) fn encode(invocation: &ProgramInvocationMetadata, positional_devices: bool) -> Result<Self, Error> {
        let boundary_mapping = invocation.boundary_mapping();
        Ok(Self {
            mesh: PersistentDeviceMesh::new(invocation.mesh(), positional_devices),
            capture_count: invocation.capture_count() as u64,
            output_count: invocation.output_count() as u64,
            reference_states: PersistentReferenceState::encode(invocation.reference_states()),
            input_mapping: persistent_mapping(boundary_mapping.input_mapping())?,
            unread_inputs: boundary_mapping.unread_inputs().to_vec(),
            output_mapping: persistent_mapping(boundary_mapping.output_mapping())?,
            input_dimensions: PersistentBoundaryDimension::from_input_dimensions(boundary_mapping),
            output_dimensions: PersistentBoundaryDimension::from_output_dimensions(boundary_mapping),
            ordered_io: boundary_mapping.has_ordered_io(),
            unordered_io: boundary_mapping.has_unordered_io(),
            device_ordered_io: boundary_mapping.has_device_ordered_io(),
            requires_assertion_handler: boundary_mapping.requires_assertion_handler(),
            platform_index: boundary_mapping.platform_index_input_index().is_some(),
            runtime_requirements: invocation.runtime_requirements().to_vec(),
            donation_flags: invocation.donation_flags().to_vec(),
            automatic_input_layouts: invocation.automatic_input_layouts().to_vec(),
            executable_input_shardings: invocation
                .executable_input_shardings()
                .iter()
                .map(PersistentSharding::from)
                .collect(),
            automatic_output_layouts: invocation.automatic_output_layouts().to_vec(),
            logical_output_shardings: invocation
                .logical_output_shardings()
                .iter()
                .map(PersistentSharding::from)
                .collect(),
            logical_committed_outputs: invocation.logical_committed_outputs().to_vec(),
            kernel_execution_facts: invocation.kernel_execution_facts().map(<[u8]>::to_vec),
        })
    }

    /// Decodes this contract and validates it against the logical signature that was stored beside it and against
    /// the loading `target`, without trusting any of it, because executions trust the result. Returns `None` when
    /// the contract is valid for another target configuration than this one (i.e., other kernel execution facts,
    /// device kinds, or devices) or for another mesh than `requester_mesh`, so that the caller compiles the program
    /// instead.
    ///
    /// # Parameters
    ///
    ///   - `requester_mesh`: Mesh of the program that requests the executable, which replaces the stored mesh when the
    ///     two have the same encoding in persistent compilation keys (refer to [`PersistentDeviceMesh::new`]), or
    ///     [`None`] to keep the stored mesh. Every check below that involves the mesh uses the resulting mesh.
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
    ) -> Result<Option<ProgramInvocationMetadata>, Error> {
        let invalid = |reason: String| Error::Compilation(CompilationError::InvalidPersistentExecutable { reason });
        let to_usize =
            |value: u64| usize::try_from(value).map_err(|_| invalid(format!("value {value} does not fit in `usize`")));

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
        if let Some(expected) = &self.kernel_execution_facts {
            let actual = crate::kernels::KernelExecutionFacts::from_target(target, &mesh)?.configuration_key()?;
            if expected != &actual {
                return Ok(None);
            }
        }
        let capture_count = to_usize(self.capture_count)?;
        let output_count = to_usize(self.output_count)?;
        let reference_states = PersistentReferenceState::decode(self.reference_states)?;
        if !reference_states.is_empty() && !target.is_participating_mesh(&mesh) {
            return Err(invalid("reference-state mesh does not include an addressable device of this process".into()));
        }
        if identity.device_kinds() != device_kinds
            || mesh
                .devices()
                .iter()
                .any(|device| target.device(device.id()).is_none_or(|live| live.device() != *device))
        {
            return Ok(None);
        }

        // Lowering admits reference states by the same rules (refer to
        // `ProgramInvocationMetadata::reference_state_input_indices`), which are checked again here with its errors.
        let (logical_input_types, logical_output_types) = signature.decode()?;
        let reference_state_input_indices = ProgramInvocationMetadata::reference_state_input_indices(
            &reference_states,
            &logical_input_types,
            capture_count,
            output_count,
            logical_output_types.len(),
        )
        .map_err(|error| invalid(error.to_string()))?;
        if capture_count > logical_input_types.len()
            || self.donation_flags.len() != logical_input_types.len() - capture_count
        {
            return Err(invalid("capture or donation metadata has an invalid arity".into()));
        }
        let automatic_input_layouts = decode_automatic_layouts(
            self.automatic_input_layouts,
            &logical_input_types[capture_count..],
            ProgramBoundarySide::Input,
        )
        .map_err(invalid)?;
        let automatic_output_layouts = decode_automatic_layouts(
            self.automatic_output_layouts,
            &logical_output_types[..output_count],
            ProgramBoundarySide::Output,
        )
        .map_err(invalid)?;
        for &input_index in &reference_state_input_indices {
            let input_type = &logical_input_types[input_index];
            if input_type.static_shape().is_some() {
                continue;
            }
            if input_type.sharding().is_some_and(|sharding| !sharding.is_replicated()) {
                return Err(invalid(format!(
                    "bounded-dynamic reference-state input {input_index} logical sharding is not replicated",
                )));
            }
            if !target.is_fully_addressable_single_process_mesh(&mesh) {
                return Err(invalid(format!(
                    "bounded-dynamic reference-state input {input_index} requires a fully addressable \
                     single-process mesh",
                )));
            }
        }

        if self.device_ordered_io && !self.ordered_io {
            return Err(invalid("device-ordered I/O metadata requires an ordered boundary slot".into()));
        }
        for (required, identifier) in
            [(self.requires_assertion_handler, "ryft.assert"), (self.ordered_io, ORDERED_IO_RUNTIME_IDENTIFIER)]
        {
            if required && !runtime_requirements.contains(&RuntimeRequirement::builtin(identifier)) {
                return Err(invalid(format!(
                    "effect metadata requires runtime extension `{identifier}` with ABI version 1",
                )));
            }
        }

        // Lowering records which inputs the executable never reads (refer to
        // `MlirProgramBoundaryMapping::with_unread_inputs`). An erased slot can also represent a read input without
        // a buffer. Each unread input must have a static shape and back no reference state. After checking these
        // conditions, rebuild the boundary mapping and compare its slots with the persisted ones.
        let unread_inputs = self.unread_inputs;
        if !unread_inputs.is_empty()
            && (unread_inputs.len() != logical_input_types.len()
                || unread_inputs.iter().zip(&logical_input_types).enumerate().any(|(index, (is_unread, r#type))| {
                    *is_unread && (r#type.static_shape().is_none() || reference_state_input_indices.contains(&index))
                }))
        {
            return Err(invalid("unread input metadata does not match the logical inputs".into()));
        }
        let boundary_mapping =
            MlirProgramBoundaryMapping::new(logical_input_types.as_slice(), logical_output_types.as_slice())
                .with_unread_inputs(&unread_inputs)
                .with_effects(
                    self.ordered_io,
                    self.unordered_io,
                    self.requires_assertion_handler,
                    self.device_ordered_io,
                );
        let boundary_mapping =
            if self.platform_index { boundary_mapping.with_platform_index() } else { boundary_mapping };
        if persistent_mapping(boundary_mapping.input_mapping())? != self.input_mapping
            || persistent_mapping(boundary_mapping.output_mapping())? != self.output_mapping
            || PersistentBoundaryDimension::from_input_dimensions(&boundary_mapping) != self.input_dimensions
            || PersistentBoundaryDimension::from_output_dimensions(&boundary_mapping) != self.output_dimensions
        {
            return Err(invalid("executable signature does not match logical input and output types".into()));
        }

        if logical_input_types
            .iter()
            .chain(logical_output_types.iter())
            .filter_map(ArrayType::sharding)
            .any(|sharding| !sharding.mesh().has_same_topology(mesh.logical_mesh()))
        {
            return Err(invalid("input or output sharding mesh does not match executable mesh".into()));
        }
        let executable_input_shardings =
            self.executable_input_shardings.into_iter().map(Sharding::try_from).collect::<Result<Vec<_>, _>>()?;
        if executable_input_shardings
            .iter()
            .any(|sharding| !sharding.mesh().has_same_topology(mesh.logical_mesh()))
        {
            return Err(invalid("input sharding mesh does not match executable mesh".into()));
        }
        let logical_output_shardings =
            self.logical_output_shardings.into_iter().map(Sharding::try_from).collect::<Result<Vec<_>, _>>()?;
        if logical_output_shardings.len() != logical_output_types.len()
            || logical_output_types.iter().zip(&logical_output_shardings).any(|(output_type, sharding)| {
                !sharding.mesh().has_same_topology(mesh.logical_mesh())
                    || output_type
                        .sharding()
                        .is_some_and(|type_sharding| *type_sharding != sharding.without_auto_axes())
            })
        {
            return Err(invalid("output shardings do not match the output types or the executable mesh".into()));
        }
        if self.logical_committed_outputs.len() != logical_output_types.len() {
            return Err(invalid("output commitment metadata does not match the output count".into()));
        }
        if executable_input_shardings.len() != boundary_mapping.input_array_count() {
            return Err(invalid("executable input shardings do not match the executable array input count".into()));
        }

        // Lowering derives the hidden final state of a reference from its input, so these hold for every lowering
        // and are only checked here.
        for (state, &input_index) in reference_states.iter().zip(&reference_state_input_indices) {
            let executable_input_index = boundary_mapping.input_mapping()[input_index]
                .ok_or_else(|| invalid("reference-state input is erased from the executable boundary".into()))?;
            let input_type = &logical_input_types[input_index];
            let executable_sharding = &executable_input_shardings[executable_input_index];
            if input_type.static_shape().is_none() && !executable_sharding.is_replicated() {
                return Err(invalid(format!(
                    "bounded-dynamic reference-state input {input_index} executable input sharding is not replicated",
                )));
            }
            if executable_sharding.rank() != input_type.rank()
                || input_type.sharding().is_some_and(|sharding| *sharding != executable_sharding.without_auto_axes())
            {
                return Err(invalid(format!(
                    "reference-state input {input_index} logical sharding does not match its executable input sharding",
                )));
            }
            if let Some(output_index) = state.output_index() {
                if let ReferenceSource::Input { index } = state.source()
                    && automatic_input_layouts.get(index) == Some(&true)
                {
                    return Err(invalid(format!(
                        "mutated reference-state input {input_index} requests an automatic layout"
                    )));
                }
                boundary_mapping.output_mapping()[output_index]
                    .ok_or_else(|| invalid("reference-state output is erased from the executable boundary".into()))?;
                let output_type = &logical_output_types[output_index];
                if output_type.sharding().is_some_and(|sharding| *sharding != executable_sharding.without_auto_axes()) {
                    return Err(invalid(format!(
                        "reference-state output {output_index} logical sharding does not match state input \
                         {input_index}",
                    )));
                }
                if input_type != output_type {
                    return Err(invalid("reference-state output is not type-compatible with its input".into()));
                }
            }
        }

        Ok(Some(
            ProgramInvocationMetadata::new(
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
                self.kernel_execution_facts,
            )
            .with_automatic_layouts(automatic_input_layouts.into(), automatic_output_layouts.into()),
        ))
    }
}

/// Decodes the layout requests of the public inputs or outputs of a persisted executable or exported function.
pub(crate) fn decode_automatic_layouts(
    flags: Vec<bool>,
    types: &[ArrayType],
    side: ProgramBoundarySide,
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
        if side == ProgramBoundarySide::Output && r#type.rank() > 1 && r#type.static_shape().is_none() {
            return Err(format!(
                "public output {index} requests an automatic layout for a dynamic shape of rank greater than one"
            ));
        }
    }
    Ok(if flags.contains(&true) { flags } else { Vec::new() })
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

impl CompiledProgram {
    /// Serializes the executable and its versioned invocation contract, or returns `None` when PJRT does not support
    /// executable serialization or when the executable takes a platform index (refer to
    /// [`MlirProgramBoundaryMapping::platform_index_input_index`]), whose value the envelope does not record.
    /// Persistent cache directories must be trusted sources of executable code.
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
            ),
            invocation: PersistentInvocation::encode(invocation, false)?,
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
    /// Restores the executable that `program` requests from an envelope that a persistent cache or an artifact
    /// exchange found under the persistent compilation key of `program`. Unsupported schemas, target configurations,
    /// PJRT loading, and contracts that cannot serve `program` return `None`. Malformed supported metadata returns an
    /// error. Persistent cache directories must be trusted sources of executable code.
    ///
    /// The persistent compilation key identifies devices by their positions in the mesh on the platforms of
    /// [`TargetIdentity::identifies_devices_by_position`], so the envelope may have been written for other devices of
    /// the same kinds than those of `program`. The envelope keeps the concrete contract of its writer, and this
    /// function compares everything that the key covers with `program` again before it takes anything from `program`.
    /// The target identity (i.e., the platform and its version, the device kinds by position, the compiler identity,
    /// and the canonical XLA flags) must equal that of `program`. The stored compilation options must have the same
    /// persistent encoding as those of `program`, which keeps the replica and computation counts, the partitioning
    /// mode, and every option that changes generated code. The stored mesh must have the same persistent encoding as
    /// the mesh of `program`, which keeps the logical mesh, the device count, and which positions share a process, and
    /// also the device identifiers on the other platforms. The logical signature, shardings, slot mapping, reference
    /// states, effects, and runtime requirements come from the envelope and are validated as for any envelope, and the
    /// cache compares them with `program` afterwards (refer to
    /// [`CompilationCacheDomain::reuse_cached_program`](ryft_core::CompilationCacheDomain::reuse_cached_program)).
    ///
    /// Only the concrete devices and processes of the mesh and the compilation options are then taken from `program`.
    /// Taking the devices is safe, because on these platforms an executable depends on its devices only through their
    /// positions, kinds, and processes, which were compared, and PJRT loads it for the device assignment of the
    /// options that it receives. The device checks of the stored contract (i.e., that the devices are live, have the
    /// recorded kinds, and admit its reference states) and its kernel execution facts are evaluated for that mesh, and
    /// the device assignment of the loaded executable must equal the one that the options of `program` request.
    /// Taking the options is safe, because they differ from the stored ones only in which devices they assign and in
    /// options that do not change generated code, so a restored executable also stops writing the diagnostics that its
    /// writer requested. On the other platforms the compared meshes are equal, so nothing changes but the options.
    ///
    /// A `program` without a target identity (refer to [`LoweredProgram::required_identity`]) cannot be compiled by
    /// this process, so restoring an executable for it fails with
    /// [`ProgramError::UnsupportedOperation`](ryft_core::ProgramError::UnsupportedOperation) before the envelope is
    /// read.
    pub(crate) fn restore_compiled_program(
        &self,
        program: &LoweredProgram,
        bytes: &[u8],
    ) -> Result<Option<CompiledProgram>, Error> {
        let identity = program.required_identity()?;
        let Some((metadata, executable_bytes)) = self.read_persisted_executable(bytes)? else {
            return Ok(None);
        };
        if *identity != metadata.identity {
            return Ok(None);
        }
        let positional_devices = metadata.identity.identifies_devices_by_position();
        let invocation = program.invocation();
        if persistent_compilation_options_bytes(&metadata.compilation_options()?, positional_devices)
            != persistent_compilation_options_bytes(invocation.pjrt_compilation_options(), positional_devices)
        {
            return Ok(None);
        }
        self.load_persisted_executable(
            metadata,
            executable_bytes,
            Some(invocation.mesh()),
            invocation.pjrt_compilation_options().clone(),
        )
    }

    /// Loads the executable of an envelope with the contract and the devices that it was written with, for callers
    /// that have no lowering to bind it to and validate the result themselves (e.g.,
    /// [`KernelAotBundle::load`](crate::KernelAotBundle::load)). Unsupported schemas, target configurations, and PJRT
    /// loading return `None`. Malformed supported metadata returns an error. Persistent cache directories must be
    /// trusted sources of executable code.
    pub(crate) fn load_compiled_program(&self, bytes: &[u8]) -> Result<Option<CompiledProgram>, Error> {
        let Some((metadata, executable_bytes)) = self.read_persisted_executable(bytes)? else {
            return Ok(None);
        };
        let compilation_options = metadata.compilation_options()?;
        self.load_persisted_executable(metadata, executable_bytes, None, compilation_options)
    }

    /// Reads the metadata record and the serialized executable from the envelope `bytes`. Returns `None` for an
    /// envelope of another format or schema, and for one that another platform, platform version, compiler, or set of
    /// XLA flags wrote than those of this session.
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
    /// `compilation_options`, on the devices of `mesh` when one is provided and on the stored devices otherwise. The
    /// target, the runtime contracts, and the mapping from logical values to executable slots are validated before
    /// the native PJRT executable bytes are loaded. Returns `None` when the contract is valid for another target
    /// configuration than this one.
    fn load_persisted_executable(
        &self,
        metadata: PersistentExecutableMetadata,
        executable_bytes: &[u8],
        mesh: Option<&DeviceMesh>,
        compilation_options: PjrtCompilationOptions,
    ) -> Result<Option<CompiledProgram>, Error> {
        let invalid = |reason: String| Error::Compilation(CompilationError::InvalidPersistentExecutable { reason });
        let to_usize =
            |value: u64| usize::try_from(value).map_err(|_| invalid(format!("value {value} does not fit in `usize`")));

        let target = self.target()?;
        let identity = metadata.identity;
        let Some(invocation) = metadata.invocation.decode(
            mesh,
            metadata.signature,
            compilation_options,
            metadata.output_device_assignment,
            &identity,
            target,
        )?
        else {
            return Ok(None);
        };
        let replica_count = to_usize(metadata.replica_count)?;
        let partition_count = to_usize(metadata.partition_count)?;
        let device_count = invocation.mesh().device_count();
        if replica_count.checked_mul(partition_count) != Some(device_count)
            || metadata.device_assignment.len() != device_count
        {
            return Err(invalid("device assignment does not match executable mesh".into()));
        }

        // Register before deserialization because loading an executable may resolve its custom-call target. The
        // persisted requirements are authoritative on cache hits, where the source program is no longer available.
        self.ensure_runtime_requirements(invocation.runtime_requirements())?;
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
            return Err(invalid("effect signature does not match executable outputs".into()));
        }
        // PJRT assigns the devices of the options that it loads with. Options without an assignment (i.e., those of
        // portable executables) leave the assignment to PJRT, which assigns the devices that the writer recorded.
        let expected_device_assignment = match invocation
            .pjrt_compilation_options()
            .executable_build_options
            .as_ref()
            .and_then(|options| options.device_assignment.as_ref())
        {
            Some(assignment) => match flatten_requested_device_assignment(assignment) {
                Some(assignment) => assignment,
                None => return Ok(None),
            },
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
    invocation: PersistentInvocation,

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
        let invalid = |reason: String| Error::Compilation(CompilationError::InvalidPersistentExecutable { reason });
        let envelope = match PersistentEnvelope::read(PERSISTENT_EXECUTABLE_MAGIC, bytes) {
            Ok(Some(envelope)) => envelope,
            Ok(None) => return Ok(None),
            Err(PersistentEnvelopeError::MissingHeader) => {
                return Err(invalid("missing persistent executable header".into()));
            }
            Err(PersistentEnvelopeError::UnrepresentableRecordLength { length }) => {
                return Err(invalid(format!("value {length} does not fit in `usize`")));
            }
            Err(PersistentEnvelopeError::TruncatedRecord) => {
                return Err(invalid("persistent executable metadata is truncated".into()));
            }
        };
        let metadata: Self = serde_json::from_slice(envelope.record())
            .map_err(|error| invalid(format!("failed to decode metadata: {error}")))?;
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

/// Persisted source descriptor for one external reference state of a program. It contains no runtime reference handle.
#[derive(Copy, Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum PersistentReferenceSource {
    /// Runtime capture position.
    Capture { index: u64 },

    /// Runtime position among the public inputs.
    PublicInput { index: u64 },
}

/// Named dynamic dimension in the executable signature, together with its inclusive lower and exclusive upper bound.
#[derive(Serialize, Deserialize)]
struct PersistentDimensionVariable {
    /// Diagnostic name restored with this dynamic variable.
    name: String,

    /// Inclusive lower bound on the runtime extent.
    lower: u64,

    /// Exclusive upper bound on the runtime extent, or `None` for an unbounded dimension.
    upper: Option<u64>,
}

/// Dynamic dimension bounds in a canonical key, with diagnostic names omitted.
#[derive(Serialize)]
struct PersistentCanonicalDimensionVariable {
    /// Inclusive lower bound on the runtime extent.
    lower: u64,

    /// Exclusive upper bound on the runtime extent, or `None` for an unbounded dimension.
    upper: Option<u64>,
}

/// Stable array type record, using explicit tags rather than Rust enum discriminants.
#[derive(Serialize, Deserialize)]
struct PersistentArrayType {
    /// Stable numeric element type tag defined by [`encode_data_type`].
    data_type: u8,

    /// Logical dimensions in array axis order.
    shape: Vec<PersistentDimension>,

    /// Explicit physical layout, or `None` when unspecified.
    layout: Option<PersistentLayout>,

    /// Logical sharding, or `None` when unspecified.
    sharding: Option<PersistentSharding>,

    /// Memory placement of the array.
    memory: PersistentMemory,
}

/// Static extent or index into the shared dynamic dimension table.
#[derive(Serialize, Deserialize)]
#[serde(tag = "kind", content = "value", rename_all = "snake_case")]
enum PersistentDimension {
    /// Concrete dimension extent.
    Static(u64),

    /// Index into the signature's shared dynamic dimension table.
    Dynamic { variable: u64 },
}

/// Stable encoding of tiled and strided physical layouts.
#[derive(Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum PersistentLayout {
    /// Minor-to-major axis order and tile dimensions from outermost to innermost tile.
    Tiled { minor_to_major: Vec<u64>, tiles: Vec<Vec<PersistentTileDimension>> },

    /// Signed byte strides in logical axis order.
    Strided { strides: Vec<i64> },
}

impl From<&Layout> for PersistentLayout {
    fn from(value: &Layout) -> Self {
        match value {
            Layout::Tiled(layout) => Self::Tiled {
                minor_to_major: layout.minor_to_major().iter().map(|dimension| *dimension as u64).collect(),
                tiles: layout
                    .tiles()
                    .iter()
                    .map(|tile| {
                        tile.dimensions()
                            .iter()
                            .map(|dimension| match dimension {
                                TileDimension::Sized(size) => PersistentTileDimension::Sized(*size as u64),
                                TileDimension::Combined => PersistentTileDimension::Combined,
                            })
                            .collect()
                    })
                    .collect(),
            },
            Layout::Strided(layout) => {
                Self::Strided { strides: layout.strides().iter().map(|stride| *stride as i64).collect() }
            }
        }
    }
}

impl TryFrom<PersistentLayout> for Layout {
    type Error = Error;

    fn try_from(value: PersistentLayout) -> Result<Self, Self::Error> {
        Ok(match value {
            PersistentLayout::Tiled { minor_to_major, tiles } => TiledLayout::new(
                minor_to_major
                    .into_iter()
                    .map(|value| {
                        usize::try_from(value).map_err(|_| {
                            Error::Compilation(CompilationError::InvalidPersistentExecutable {
                                reason: format!("value {value} does not fit in `usize`"),
                            })
                        })
                    })
                    .collect::<Result<Vec<_>, _>>()?,
                tiles
                    .into_iter()
                    .map(|tile| {
                        tile.into_iter()
                            .map(|dimension| match dimension {
                                PersistentTileDimension::Sized(size) => usize::try_from(size)
                                    .map_err(|_| {
                                        Error::Compilation(CompilationError::InvalidPersistentExecutable {
                                            reason: format!("value {size} does not fit in `usize`"),
                                        })
                                    })
                                    .map(TileDimension::Sized),
                                PersistentTileDimension::Combined => Ok(TileDimension::Combined),
                            })
                            .collect::<Result<Vec<_>, _>>()
                            .map(Tile::new)
                    })
                    .collect::<Result<Vec<_>, _>>()?,
            )
            .into(),
            PersistentLayout::Strided { strides } => StridedLayout::new(
                strides
                    .into_iter()
                    .map(|stride| {
                        isize::try_from(stride).map_err(|_| {
                            Error::Compilation(CompilationError::InvalidPersistentExecutable {
                                reason: "layout stride does not fit in `isize`".into(),
                            })
                        })
                    })
                    .collect::<Result<Vec<_>, _>>()?,
            )
            .into(),
        })
    }
}

/// Stable encoding of a tile extent or a combined tile dimension.
#[derive(Serialize, Deserialize)]
#[serde(tag = "kind", content = "value", rename_all = "snake_case")]
enum PersistentTileDimension {
    /// Fixed extent of one tile dimension.
    Sized(u64),

    /// Combines this dimension with the next more minor logical dimension.
    Combined,
}

/// Stable encoding of device or host memory placement.
#[derive(Serialize, Deserialize)]
#[serde(tag = "kind", content = "pinned", rename_all = "snake_case")]
enum PersistentMemory {
    /// Default device memory.
    Device,

    /// Host memory, with a flag indicating whether it is pinned.
    Host(bool),
}

/// Stable reduction tag for partial values.
#[derive(Copy, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum PersistentUnreducedKind {
    /// Partial values combined by addition.
    Sum,

    /// Partial values combined by a maximum.
    Max,

    /// Partial values combined by a minimum.
    Min,
}

impl From<UnreducedKind> for PersistentUnreducedKind {
    fn from(value: UnreducedKind) -> Self {
        match value {
            UnreducedKind::Sum => Self::Sum,
            UnreducedKind::Max => Self::Max,
            UnreducedKind::Min => Self::Min,
        }
    }
}

impl From<PersistentUnreducedKind> for UnreducedKind {
    fn from(value: PersistentUnreducedKind) -> Self {
        match value {
            PersistentUnreducedKind::Sum => Self::Sum,
            PersistentUnreducedKind::Max => Self::Max,
            PersistentUnreducedKind::Min => Self::Min,
        }
    }
}

/// Stable sharding assignment for one array dimension.
#[derive(Serialize, Deserialize)]
#[serde(tag = "kind", content = "axes", rename_all = "snake_case")]
enum PersistentShardingDimension {
    /// Array dimension partitioned over no mesh axes.
    Replicated,

    /// Array dimension partitioned over the named mesh axes, in order.
    Sharded(Vec<String>),

    /// Array dimension left unconstrained for the partitioner.
    Unconstrained,
}

/// Ordered logical mesh axes in the transport format.
#[derive(PartialEq, Serialize, Deserialize)]
pub(crate) struct PersistentLogicalMesh {
    /// Mesh axes in their declared order.
    axes: Vec<PersistentMeshAxis>,
}

impl From<&LogicalMesh> for PersistentLogicalMesh {
    fn from(value: &LogicalMesh) -> Self {
        Self {
            axes: value
                .axes()
                .iter()
                .map(|axis| PersistentMeshAxis {
                    name: axis.name().into(),
                    size: axis.size() as u64,
                    r#type: match axis.r#type() {
                        MeshAxisType::Auto => 0,
                        MeshAxisType::Explicit => 1,
                        MeshAxisType::Manual => 2,
                    },
                })
                .collect(),
        }
    }
}

impl TryFrom<PersistentLogicalMesh> for LogicalMesh {
    type Error = Error;

    fn try_from(value: PersistentLogicalMesh) -> Result<Self, Self::Error> {
        LogicalMesh::new(
            value
                .axes
                .into_iter()
                .map(|axis| {
                    let r#type = match axis.r#type {
                        0 => MeshAxisType::Auto,
                        1 => MeshAxisType::Explicit,
                        2 => MeshAxisType::Manual,
                        value => {
                            return Err(Error::Compilation(CompilationError::InvalidPersistentExecutable {
                                reason: format!("unknown mesh axis type {value}"),
                            }));
                        }
                    };
                    MeshAxis::new(
                        axis.name,
                        usize::try_from(axis.size).map_err(|_| {
                            Error::Compilation(CompilationError::InvalidPersistentExecutable {
                                reason: format!("value {} does not fit in `usize`", axis.size),
                            })
                        })?,
                        r#type,
                    )
                    .map_err(|error| {
                        Error::Compilation(CompilationError::InvalidPersistentExecutable { reason: error.to_string() })
                    })
                })
                .collect::<Result<Vec<_>, _>>()?,
        )
        .map_err(|error| {
            Error::Compilation(CompilationError::InvalidPersistentExecutable { reason: error.to_string() })
        })
    }
}

/// Named mesh axis and the stable tag of its partitioning kind.
#[derive(PartialEq, Serialize, Deserialize)]
struct PersistentMeshAxis {
    /// Name used to identify this mesh axis in shardings.
    name: String,

    /// Number of devices along the axis.
    size: u64,

    /// Stable tag of the axis kind, which selects automatic, explicit, or manual partitioning.
    r#type: u8,
}

/// Device identity used to reconstruct a concrete mesh without retaining live PJRT handles, or the positional
/// identity of a device in a mesh (refer to [`PersistentDeviceMesh::new`]).
#[derive(PartialEq, Serialize, Deserialize)]
struct PersistentDevice {
    /// Global PJRT device identifier, or the position of the device in its mesh.
    id: u64,

    /// Index of the process that owns this device, or the rank of that process among the processes of the mesh by
    /// first occurrence.
    process_index: u64,
}

/// Encodes `data_type` as a stable one-byte code for persistent executables. These codes are persisted, so new data
/// types must be appended with fresh codes and existing codes must never be renumbered.
fn encode_data_type(data_type: DataType) -> u8 {
    match data_type {
        DataType::Token => 0,
        DataType::Boolean => 1,
        DataType::I1 => 2,
        DataType::I2 => 3,
        DataType::I4 => 4,
        DataType::I8 => 5,
        DataType::I16 => 6,
        DataType::I32 => 7,
        DataType::I64 => 8,
        DataType::U1 => 9,
        DataType::U2 => 10,
        DataType::U4 => 11,
        DataType::U8 => 12,
        DataType::U16 => 13,
        DataType::U32 => 14,
        DataType::U64 => 15,
        DataType::F4E2M1FN => 16,
        DataType::F8E3M4 => 17,
        DataType::F8E4M3 => 18,
        DataType::F8E4M3FN => 19,
        DataType::F8E4M3FNUZ => 20,
        DataType::F8E4M3B11FNUZ => 21,
        DataType::F8E5M2 => 22,
        DataType::F8E5M2FNUZ => 23,
        DataType::F8E8M0FNU => 24,
        DataType::BF16 => 25,
        DataType::F16 => 26,
        DataType::F32 => 27,
        DataType::F64 => 28,
        DataType::C64 => 29,
        DataType::C128 => 30,
        DataType::F6E2M3FN => 31,
        DataType::F6E3M2FN => 32,
        DataType::Zero => 33,
    }
}

/// Flattens the device assignment that compilation options request into device identifiers ordered by replica first
/// and by computation second, which is the order of [`flatten_device_assignment`]. Returns `None` for an assignment
/// whose counts do not match its devices or that names a negative device identifier.
fn flatten_requested_device_assignment(assignment: &DeviceAssignment) -> Option<Vec<u64>> {
    let replica_count = usize::try_from(assignment.replica_count).ok()?;
    let computation_count = usize::try_from(assignment.computation_count).ok()?;
    if assignment.computation_devices.len() != computation_count {
        return None;
    }
    (0..replica_count)
        .flat_map(|replica| {
            assignment.computation_devices.iter().map(move |devices| {
                devices.replica_device_ids.get(replica).and_then(|device| u64::try_from(*device).ok())
            })
        })
        .collect()
}

/// Decodes an explicit persistent element type tag and rejects tags unknown to this schema.
fn decode_data_type(value: u8) -> Result<DataType, Error> {
    Ok(match value {
        0 => DataType::Token,
        1 => DataType::Boolean,
        2 => DataType::I1,
        3 => DataType::I2,
        4 => DataType::I4,
        5 => DataType::I8,
        6 => DataType::I16,
        7 => DataType::I32,
        8 => DataType::I64,
        9 => DataType::U1,
        10 => DataType::U2,
        11 => DataType::U4,
        12 => DataType::U8,
        13 => DataType::U16,
        14 => DataType::U32,
        15 => DataType::U64,
        16 => DataType::F4E2M1FN,
        17 => DataType::F8E3M4,
        18 => DataType::F8E4M3,
        19 => DataType::F8E4M3FN,
        20 => DataType::F8E4M3FNUZ,
        21 => DataType::F8E4M3B11FNUZ,
        22 => DataType::F8E5M2,
        23 => DataType::F8E5M2FNUZ,
        24 => DataType::F8E8M0FNU,
        25 => DataType::BF16,
        26 => DataType::F16,
        27 => DataType::F32,
        28 => DataType::F64,
        29 => DataType::C64,
        30 => DataType::C128,
        31 => DataType::F6E2M3FN,
        32 => DataType::F6E3M2FN,
        33 => DataType::Zero,
        value => {
            return Err(Error::Compilation(CompilationError::InvalidPersistentExecutable {
                reason: format!("unknown data type tag {value}"),
            }));
        }
    })
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use pretty_assertions::assert_eq;
    use ryft_core::{
        AddOperation, AnalyzableCompilationDomain, ArrayReference, ArrayType, AssertOperation, CompilationCacheDomain,
        CompilationDomain, CompilationTracer, CompiledFunction, DataType, Device, DeviceMesh, Dimension,
        DimensionBounds, DimensionVariable, DiskCache, Error as CoreError, ExternalReferenceBinding, FlatProgram,
        LogicalMesh, Memory, MeshAxis, MeshAxisType, Place, Placeholder, Placement, PrintOperation, ProgramBuilder,
        ProgramError, ReferenceAddUpdateOperation, ReferenceReadOperation, ReferenceSource, ReferenceType, Shape,
        Sharding, ShardingDimension, Sin, StagedFunction, StatefulCompilationDomain, Typed, ValueProjection,
    };
    use tempfile::tempdir;

    use crate::compilation::CompilationError;
    use crate::compilation::functions::stage;
    use crate::compilation::options::CompilationOptions;
    use crate::compilation::tests::external_reference_read_program;
    use crate::sessions::tests::{
        domain_mesh, f32_scalar, f64_vector, program_array, read_first_shard, replicated_scalar_type,
        replicated_vector_type,
    };
    use crate::tests::{cpu_client, session_with_print_capture, values_to_bytes};
    use crate::{Array, Constant, Error, FromPjrt, Operation, Session, ToPjrt, Type, Value};

    use super::*;

    /// Sessions that share native code on the same device but differ in how they select that device.
    struct OutputAssignmentFixture {
        device: Device,
        local: Session,
        shared: Session,
    }

    impl OutputAssignmentFixture {
        fn new(session: &Session) -> Self {
            let device = session.addressable_devices().unwrap()[1];
            let local = session.with_default_device(device).unwrap();
            let shared = session.with_device_mesh(local.device_mesh().unwrap().clone());
            Self { device, local, shared }
        }

        fn stage(&self, places_on_device: bool) -> crate::StagedFunction<ArrayType, ArrayType> {
            let device = self.device;
            stage::<_, ArrayType, ArrayType>(
                move |input| {
                    if places_on_device {
                        input.place(&device, None).unwrap()
                    } else {
                        input.place(&Memory::Device, None).unwrap()
                    }
                },
                ArrayType::scalar(DataType::F32),
                CompilationOptions::new(self.local.device_mesh().unwrap().clone()),
            )
            .unwrap()
        }

        fn upload(caller: &Session) -> Array {
            Array::from_host_buffer(caller, ArrayType::scalar(DataType::F32), None, None, 4f32.to_ne_bytes()).unwrap()
        }

        fn check(&self, output: &Array, locally_assigned: bool) {
            assert_eq!(output.mesh().devices(), &[self.device]);
            assert!(output.is_committed());
            assert_eq!(output.is_locally_assigned(), locally_assigned);
            assert_eq!(output.copy_to_host_bytes().unwrap(), 4f32.to_ne_bytes());
        }

        fn execute(&self, caller: &Session, program: &CompiledProgram, locally_assigned: bool) {
            let outputs = caller.execute(program, vec![Value::Array(Self::upload(caller))]).unwrap();
            self.check(program_array(&outputs[0]), locally_assigned);
        }
    }

    /// Splits a serialized executable envelope into its encoded metadata and its native executable bytes.
    fn envelope_sections(bytes: &[u8]) -> (&[u8], &[u8]) {
        let header_size = PERSISTENT_EXECUTABLE_MAGIC.len() + size_of::<u64>();
        let metadata_size =
            u64::from_le_bytes(bytes[PERSISTENT_EXECUTABLE_MAGIC.len()..header_size].try_into().unwrap());
        let metadata_end = header_size + metadata_size as usize;
        (&bytes[header_size..metadata_end], &bytes[metadata_end..])
    }

    /// Decodes the metadata of a serialized executable envelope.
    fn decode_envelope(bytes: &[u8]) -> (PersistentExecutableMetadata, &[u8]) {
        PersistentExecutableMetadata::from_envelope(bytes).unwrap().unwrap()
    }

    /// Encodes a serialized executable envelope from a metadata record and native executable bytes.
    fn encode_envelope(metadata: &PersistentExecutableMetadata, executable: &[u8]) -> Vec<u8> {
        metadata.to_envelope(executable).unwrap()
    }

    #[test]
    fn test_persistent_array_type_round_trips_zero_space_metadata() {
        let batch = DimensionVariable::new("batch", DimensionBounds::non_negative(Some(4)).unwrap());
        let array_type =
            ArrayType::new(DataType::Zero, Shape::new(vec![Dimension::Static(2), Dimension::Dynamic(batch.clone())]))
                .with_memory(Memory::Host { pinned: true });
        let output_type =
            ArrayType::new(DataType::Zero, Shape::new(vec![Dimension::Dynamic(batch), Dimension::Static(2)]));

        let (restored_inputs, restored_outputs) =
            PersistentArraySignature::encode(std::slice::from_ref(&array_type), std::slice::from_ref(&output_type))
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
    }

    #[test]
    fn test_persistent_array_signature_decodes_legacy_anonymous_sharding() {
        let plain = ArrayType::new_static(DataType::F32, [2]);
        let boundary = std::slice::from_ref(&plain);
        let mut signature = PersistentArraySignature::encode(boundary, boundary);
        let legacy = Sharding::replicated(LogicalMesh::single_device(), 1);
        signature.logical_input_types[0].sharding = Some(PersistentSharding::from(&legacy));
        signature.logical_output_types[0].sharding = Some(PersistentSharding::from(&legacy));

        assert_eq!(signature.decode().unwrap(), (vec![plain.clone()], vec![plain]));
    }

    #[test]
    fn test_persistent_sharding_round_trips_placement_over_auto_axes() {
        // Persisted output shardings are runtime placements, which may name auto mesh axes that types never record, so
        // their encoding preserves both the placement and the axis types of the mesh.
        let mesh = LogicalMesh::new(vec![
            MeshAxis::new("x", 2, MeshAxisType::Auto).unwrap(),
            MeshAxis::new("y", 2, MeshAxisType::Explicit).unwrap(),
        ])
        .unwrap();
        let sharding =
            Sharding::new(mesh, vec![ShardingDimension::sharded(["x"]), ShardingDimension::sharded(["y"])]).unwrap();
        let payload = serde_json::to_string(&PersistentSharding::from(&sharding)).unwrap();
        let restored = Sharding::try_from(serde_json::from_str::<PersistentSharding>(&payload).unwrap()).unwrap();
        assert_eq!(restored, sharding);
    }

    #[test]
    fn test_persistent_sharding_unreduced_kinds() {
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let sum = Sharding::replicated(mesh, 1).with_unreduced_axes(["x"]).unwrap();
        let encode = |sharding: &Sharding| serde_json::to_string(&PersistentSharding::from(sharding)).unwrap();
        let decode =
            |payload: &str| Sharding::try_from(serde_json::from_str::<PersistentSharding>(payload).unwrap()).unwrap();

        // Every kind round trips through its name.
        for kind in [UnreducedKind::Sum, UnreducedKind::Max, UnreducedKind::Min] {
            let sharding = sum.clone().with_unreduced_kind(kind).unwrap();
            assert_eq!(
                encode(&sharding),
                format!(
                    r#"{{"mesh":{{"axes":[{{"name":"x","size":2,"type":1}}]}},"dimensions":[{{"kind":"replicated"}}],"unreduced_axes":["x"],"unreduced_kind":"{kind}","reduced_axes":[],"varying_manual_axes":[]}}"#,
                ),
            );
            assert_eq!(decode(&encode(&sharding)), sharding);
        }

        // A kind without unreduced axes is malformed.
        let malformed = encode(&Sharding::replicated(sum.mesh().clone(), 1))
            .replace("\"unreduced_kind\":\"sum\"", "\"unreduced_kind\":\"max\"");
        assert!(matches!(
            Sharding::try_from(serde_json::from_str::<PersistentSharding>(&malformed).unwrap()),
            Err(Error::Compilation(CompilationError::InvalidPersistentExecutable { reason }))
                if reason == "unreduced kind `max` requires at least one unreduced mesh axis",
        ));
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
    fn test_persistent_invocation_round_trips_the_platform_index() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let target = session.target().unwrap();
        let identity = TargetIdentity::new(target, &mesh).unwrap();
        let array_type = replicated_scalar_type(&mesh, DataType::F32);
        let sharding = Sharding::replicated(mesh.logical_mesh().clone(), 0);
        let types = [array_type];

        // The executable of a module that was lowered for several platforms takes the platform index after its
        // array inputs, which is part of its boundary mapping and therefore of its persisted contract.
        for boundary_mapping in [
            MlirProgramBoundaryMapping::new(&types, &types),
            MlirProgramBoundaryMapping::new(&types, &types).with_platform_index(),
        ] {
            let invocation = ProgramInvocationMetadata::new(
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
            );
            let persistent = PersistentInvocation::encode(&invocation, false).unwrap();
            assert_eq!(persistent.platform_index, boundary_mapping.platform_index_input_index().is_some());
            let restored = persistent
                .decode(
                    Some(&mesh),
                    PersistentArraySignature::encode(&types, &types),
                    PjrtCompilationOptions::default(),
                    OutputDeviceAssignment::Fixed,
                    &identity,
                    target,
                )
                .unwrap()
                .unwrap();
            assert_eq!(restored.boundary_mapping(), &boundary_mapping);
            assert_eq!(
                restored.boundary_mapping().platform_index_input_index(),
                boundary_mapping.platform_index_input_index(),
            );
            assert_eq!(restored.incompatible_field(&invocation), None);
        }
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
        let staged: StagedFunction<Session, Type, Type> = StagedFunction::<Session, Type, Type>::stage(
            add_capture,
            vec![Value::Array(capture.clone())],
            Type::Array(input_type.clone()),
            CompilationOptions::new(mesh.clone()).with_donation_flags(true),
        )
        .unwrap();
        let lowered = staged.lower(&session).unwrap();
        let compiled = lowered.compile(&session).unwrap();
        let compiled_analysis = session.analyze(compiled.executable()).unwrap();
        assert_eq!(session.analyze(compiled.executable()).unwrap(), compiled_analysis);

        let bytes = session.serialize_program(compiled.compiled_program()).unwrap().unwrap();
        let lowered = lowered.lowered_program();
        let restored = session.deserialize_program(lowered, bytes.as_slice()).unwrap().unwrap();
        let stored = restored.invocation();
        let original = compiled.compiled_program().invocation();
        assert_eq!(stored.logical_input_types(), original.logical_input_types());
        assert_eq!(stored.logical_output_types(), original.logical_output_types());
        assert_eq!(stored.boundary_mapping(), original.boundary_mapping());
        assert_eq!(stored.runtime_requirements(), original.runtime_requirements());
        assert_eq!(stored.donation_flags(), original.donation_flags());
        assert_eq!(stored.capture_count(), original.capture_count());
        assert_eq!(stored.executable_input_shardings(), original.executable_input_shardings());
        assert_eq!(stored.mesh(), original.mesh());

        // Reload validates the live facts before handing any native executable bytes to PJRT.
        let (_, executable) = decode_envelope(&bytes);
        let encode = |metadata: PersistentExecutableMetadata| encode_envelope(&metadata, executable);
        let mut matching = decode_envelope(&bytes).0;
        assert_eq!(matching.invocation.kernel_execution_facts, None);
        let facts = crate::kernels::KernelExecutionFacts::from_target(session.target().unwrap(), &mesh).unwrap();
        matching.invocation.kernel_execution_facts = Some(facts.configuration_key().unwrap());
        let matching = session.deserialize_program(lowered, &encode(matching)).unwrap().unwrap();
        assert_eq!(matching.invocation().kernel_execution_facts(), Some(facts.configuration_key().unwrap().as_slice()));
        let mut mismatch = decode_envelope(&bytes).0;
        // The key is a JSON array whose fifth element is the minor version of the PJRT C API, so incrementing that
        // element gives the well-formed key of facts that differ from the live ones.
        let mut changed_key: serde_json::Value = serde_json::from_slice(&facts.configuration_key().unwrap()).unwrap();
        changed_key[4] = serde_json::json!(facts.pjrt_version().minor + 1);
        mismatch.invocation.kernel_execution_facts = Some(serde_json::to_vec(&changed_key).unwrap());
        assert!(session.deserialize_program(lowered, &encode(mismatch)).unwrap().is_none());
        let mut corrupt = decode_envelope(&bytes).0;
        corrupt.invocation.kernel_execution_facts = Some(vec![255]);
        assert!(session.deserialize_program(lowered, &encode(corrupt)).unwrap().is_none());
        let baseline = serde_json::to_value(decode_envelope(&bytes).0).unwrap();
        assert_eq!(baseline["invocation"]["runtime_requirements"], serde_json::json!([]));
        let mut missing: PersistentExecutableMetadata = serde_json::from_value(baseline).unwrap();
        missing.invocation.runtime_requirements = vec![RuntimeRequirement::builtin("test.missing-runtime")];
        assert!(matches!(
            session.deserialize_program(lowered, &encode(missing)),
            Err(Error::Runtime(crate::sessions::runtimes::RuntimeError::MissingProvider { identifier }))
                if identifier == "test.missing-runtime"
        ));
        let mut explicit = decode_envelope(&bytes).0;
        explicit.invocation.runtime_requirements = vec![
            RuntimeRequirement::builtin("ryft.assert"),
            RuntimeRequirement::builtin(ORDERED_IO_RUNTIME_IDENTIFIER),
        ];
        let explicit = session.deserialize_program(lowered, &encode(explicit)).unwrap().unwrap();
        assert_eq!(
            explicit.invocation().runtime_requirements(),
            &[RuntimeRequirement::builtin("ryft.assert"), RuntimeRequirement::builtin(ORDERED_IO_RUNTIME_IDENTIFIER)],
        );
        assert!(!explicit.invocation().boundary_mapping().requires_assertion_handler());
        assert!(!explicit.invocation().boundary_mapping().has_ordered_io());

        let mut invalid_signature_metadata = decode_envelope(&bytes).0;
        invalid_signature_metadata.invocation.input_mapping[0] = None;
        assert!(matches!(
            session.deserialize_program(lowered, &encode(invalid_signature_metadata)),
            Err(Error::Compilation(CompilationError::InvalidPersistentExecutable { reason }))
                if reason == "executable signature does not match logical input and output types",
        ));

        let mut incompatible_metadata = serde_json::to_value(decode_envelope(&bytes).0).unwrap();
        let platform_version = incompatible_metadata["identity"]["platform_version"].as_str().unwrap().to_string();
        incompatible_metadata["identity"]["platform_version"] = serde_json::json!(format!("{platform_version}-other"));
        let incompatible_metadata = serde_json::from_value(incompatible_metadata).unwrap();
        assert!(session.deserialize_program(lowered, &encode(incompatible_metadata)).unwrap().is_none());

        let input = Array::from_host_buffer(
            &session,
            input_type,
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
                    CoreError::Program(ProgramError::InvalidArgument { message })
                        if *message == expected,
                ),
            ));
        }
        let outputs = session.execute(&restored, vec![Value::Array(capture), Value::Array(input)]).unwrap();
        assert_eq!(read_first_shard::<f32>(client, program_array(&outputs[0])), vec![11.0, 22.0, 33.0, 44.0]);

        let analysis = restored.analyze().unwrap();
        assert_eq!(restored.analyze().unwrap(), analysis);
        assert!(analysis.to_json().unwrap().contains("\"properties\""));
        assert!(!analysis.to_string().is_empty());
    }

    #[test]
    fn test_compiled_program_serialize_round_trips_automatic_layouts() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let staged = StagedFunction::<Session, Type, Type>::stage(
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
        let shape = ryft_pjrt::BufferSpecification::with_layout(BufferType::F32, [2, 3], layout.to_pjrt().unwrap())
            .proto()
            .unwrap();
        let lowered = lowered.lowered_program().clone();
        let mut options = lowered.invocation().pjrt_compilation_options().clone();
        options.argument_layouts = vec![shape.clone()];
        options.executable_build_options.as_mut().unwrap().result_shape = Some(shape);
        let compiled = session.compile_program(&lowered.with_pjrt_compilation_options(options)).unwrap();
        let bytes = compiled.serialize().unwrap().unwrap();
        let restored = session.load_compiled_program(&bytes).unwrap().unwrap();
        assert_eq!(restored.invocation().automatic_input_layouts(), &[true]);
        assert_eq!(restored.invocation().automatic_output_layouts(), &[true]);
        assert!(restored.invocation().output_types()[0].layout().is_none());
        assert_eq!(restored.output_types()[0].layout(), Some(&layout));
        assert_eq!(restored.output_types(), compiled.output_types());
        let values = [1f32, 2., 3., 4., 5., 6.];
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

        let (mut record, executable) = decode_envelope(&bytes);
        record.invocation.automatic_input_layouts.push(false);
        assert!(matches!(
            session.load_compiled_program(&encode_envelope(&record, executable)),
            Err(Error::Compilation(CompilationError::InvalidPersistentExecutable { reason }))
                if reason == "the automatic input layout flags do not match the public input count",
        ));
    }

    #[test]
    fn test_compiled_program_serialize_round_trips_committed_outputs() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let sharding = Sharding::replicated(mesh.logical_mesh().clone(), 1);
        let input_type = ArrayType::new_static(DataType::F32, [3]).with_sharding(sharding.clone()).unwrap();
        let input = Array::from_host_buffer(&session, input_type.clone(), None, None, values_to_bytes(&[1f32, 2., 3.]))
            .unwrap();
        assert!(!input.is_committed());
        let restore = |options: CompilationOptions, input_type: &ArrayType| {
            let staged = StagedFunction::<Session, Type, Type>::stage(
                |_, _, input| Ok(input),
                vec![],
                Type::Array(input_type.clone()),
                options,
            )
            .unwrap();
            let lowered = staged.lower(&session).unwrap();
            let compiled = lowered.compile(&session).unwrap();
            let bytes = session.serialize_program(compiled.compiled_program()).unwrap().unwrap();
            (compiled, session.deserialize_program(lowered.lowered_program(), &bytes).unwrap().unwrap())
        };

        // A program that is deserialized on its own commits the outputs that the program that was serialized commits
        // (i.e., every output of a function with an explicit output sharding), even for an uncommitted input.
        let (compiled, restored) =
            restore(CompilationOptions::new(mesh.clone()).with_output_shardings(vec![sharding]), &input_type);
        assert_eq!(compiled.compiled_program().invocation().logical_committed_outputs(), &[true]);
        assert_eq!(restored.invocation().logical_committed_outputs(), &[true]);
        let output = session.execute(&restored, vec![Value::Array(input.clone())]).unwrap().pop().unwrap();
        let output = program_array(&output);
        output.block_until_ready().unwrap();
        assert!(output.is_committed());
        assert_eq!(output.copy_to_host().unwrap().elements::<f32>().unwrap(), vec![1., 2., 3.]);

        // Without an explicit placement, a function compiled for a named mesh of one device commits its outputs too, as
        // JAX does under `set_mesh`, and so does the program that is deserialized.
        let (compiled, restored) = restore(CompilationOptions::new(mesh.clone()), &input_type);
        assert_eq!(compiled.compiled_program().invocation().logical_committed_outputs(), &[true]);
        assert_eq!(restored.invocation().logical_committed_outputs(), &[true]);
        let output = session.execute(&restored, vec![Value::Array(input)]).unwrap().pop().unwrap();
        assert!(program_array(&output).is_committed());

        // On the anonymous mesh of one device, the outputs follow the commitment of the inputs.
        let anonymous = DeviceMesh::new(LogicalMesh::single_device(), mesh.devices().to_vec()).unwrap();
        let input_type = ArrayType::new_static(DataType::F32, [3]);
        let (compiled, restored) = restore(CompilationOptions::new(anonymous), &input_type);
        assert_eq!(compiled.compiled_program().invocation().logical_committed_outputs(), &[false]);
        assert_eq!(restored.invocation().logical_committed_outputs(), &[false]);
        let input =
            Array::from_host_buffer(&session, input_type, None, None, values_to_bytes(&[1f32, 2., 3.])).unwrap();
        let output = session.execute(&restored, vec![Value::Array(input)]).unwrap().pop().unwrap();
        assert!(!program_array(&output).is_committed());
    }

    #[test]
    fn test_compilation_cache_reuses_native_code_across_output_device_assignments() {
        let session = Session::builder().client(cpu_client(2)).build().unwrap();
        let fixture = OutputAssignmentFixture::new(&session);
        let explicit = fixture.stage(true).into_inner().lower(&fixture.shared).unwrap();
        let relative = fixture.stage(false).into_inner().lower(&fixture.local).unwrap();
        assert_eq!(explicit.lowered_program().stable_hlo(), relative.lowered_program().stable_hlo());

        let cache = session.compilation_cache();
        let explicit = cache.compile(&fixture.shared, explicit.lowered_program()).unwrap();
        let relative = cache.compile(&fixture.local, relative.lowered_program()).unwrap();
        assert!(!std::sync::Arc::ptr_eq(&explicit, &relative));
        assert!(std::ptr::eq(explicit.executable(), relative.executable()));
        fixture.execute(&fixture.local, &explicit, false);
        fixture.execute(&fixture.local, &relative, true);
        assert_eq!(cache.statistics().compilations, 1);
        assert_eq!(cache.program_count(), 1);
    }

    #[test]
    fn test_compiled_function_call_and_execution_preserve_output_device_assignment() {
        let session = Session::builder().client(cpu_client(2)).build().unwrap();
        let fixture = OutputAssignmentFixture::new(&session);
        for places_on_device in [true, false] {
            let function = fixture.shared.compile_staged_function(fixture.stage(places_on_device)).unwrap();
            let executable = function.executable();
            for (caller, locally_assigned) in [(&fixture.local, !places_on_device), (&fixture.shared, false)] {
                let input = OutputAssignmentFixture::upload(caller);
                let direct = if places_on_device {
                    input.place(&fixture.device, None).unwrap()
                } else {
                    input.place(&Memory::Device, None).unwrap()
                };
                fixture.check(&direct, locally_assigned);
                fixture.check(&function.call(input.clone()).unwrap(), locally_assigned);
                fixture.check(&executable.execute(caller, input.clone()).unwrap(), locally_assigned);
                fixture.check(&executable.execute_async(caller, input).unwrap().into_output(), locally_assigned);
            }
        }
        assert_eq!(session.compilation_cache().statistics().compilations, 1);
        assert_eq!(session.compilation_cache().program_count(), 1);
    }

    #[test]
    fn test_compilation_cache_restores_native_code_across_output_device_assignments() {
        let client = cpu_client(2);
        let directory = tempdir().unwrap();
        let session = || {
            let disk_cache = DiskCache::open(directory.path()).unwrap().with_write_thresholds(Duration::ZERO, 0);
            Session::builder().client(client).disk_cache(disk_cache).build().unwrap()
        };
        let writer = session();
        let fixture = OutputAssignmentFixture::new(&writer);
        fixture.shared.compile_staged_function(fixture.stage(true)).unwrap();

        // The disk entry carries the explicit assignment. The new invocation follows its own caller.
        let reader = session().with_default_device(fixture.device).unwrap();
        let lowered = fixture.stage(false).into_inner().lower(&reader).unwrap();
        let cache = reader.compilation_cache();
        let relative = cache.compile(&reader, lowered.lowered_program()).unwrap();
        let statistics = cache.statistics();
        assert_eq!((statistics.persistent_hits, statistics.compilations), (1, 0));
        fixture.execute(&reader, &relative, true);
    }

    #[test]
    fn test_compilation_cache_restores_native_code_across_devices() {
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
        let compile = |mesh: &DeviceMesh| {
            let session = session();
            let axis = mesh.logical_mesh().axes()[0].name().to_string();
            let sharding =
                Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded([axis])]).unwrap();
            let vector_type = ArrayType::new_static(DataType::F32, [4]).with_sharding(sharding).unwrap();
            let function = crate::compile::<_, ArrayType, ArrayType>(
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
        let expected = [0f32, 1.0, 2.0, 3.0].map(f32::sin).to_vec();

        // The first compilation writes the executable for the first two devices.
        let (output, hits, compilations) = compile(&mesh("x", &devices[..2]));
        assert_eq!((hits, compilations), (0, 1));
        assert_eq!(output.mesh().devices(), &devices[..2]);
        assert_eq!(output.copy_to_host().unwrap().elements::<f32>().unwrap(), expected);

        // The same program on the last two devices restores that executable without compiling and runs it there.
        let (output, hits, compilations) = compile(&mesh("x", &devices[2..]));
        assert_eq!((hits, compilations), (1, 0));
        assert_eq!(output.mesh().devices(), &devices[2..]);
        assert_eq!(output.copy_to_host().unwrap().elements::<f32>().unwrap(), expected);

        // Another logical mesh or another device count needs another executable.
        let (_, hits, compilations) = compile(&mesh("y", &devices[2..]));
        assert_eq!((hits, compilations), (0, 1));
        let (_, hits, compilations) = compile(&mesh("x", &devices[..1]));
        assert_eq!((hits, compilations), (0, 1));
    }

    #[test]
    fn test_compiled_program_serialize_round_trips_output_device_assignments() {
        let session = Session::builder().client(cpu_client(2)).build().unwrap();
        let fixture = OutputAssignmentFixture::new(&session);
        let reader = Session::builder()
            .client(session.client())
            .build()
            .unwrap()
            .with_default_device(fixture.device)
            .unwrap();
        let explicit_lowered = fixture.stage(true).into_inner().lower(&fixture.shared).unwrap();
        let explicit = fixture.shared.compile_program(explicit_lowered.lowered_program()).unwrap();
        let bytes = session.serialize_program(&explicit).unwrap().unwrap();
        let restored = reader.deserialize_program(explicit_lowered.lowered_program(), &bytes).unwrap().unwrap();
        fixture.execute(&reader, &restored, false);

        let relative_lowered = fixture.stage(false).into_inner().lower(&fixture.local).unwrap();
        let relative = fixture.local.compile_program(relative_lowered.lowered_program()).unwrap();
        let bytes = session.serialize_program(&relative).unwrap().unwrap();
        let restored = reader.deserialize_program(relative_lowered.lowered_program(), &bytes).unwrap().unwrap();
        fixture.execute(&reader, &restored, true);
        fixture.execute(&fixture.shared, &restored, false);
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
        let callee = crate::compile::<_, ArrayType, ArrayType>(
            move |x| x.place(&placement, None).unwrap(),
            vector_type.clone(),
            &session,
            CompilationOptions::new(second_mesh.clone()),
        )
        .unwrap();
        let staged = stage::<_, ArrayType, ArrayType>(
            |x| callee.call(x).unwrap(),
            vector_type.clone(),
            CompilationOptions::new(second_mesh),
        )
        .unwrap()
        .into_inner();
        let lowered = staged.lower(&session).unwrap();
        let compiled = lowered.compile(&session).unwrap();
        let bytes = session.serialize_program(compiled.compiled_program()).unwrap().unwrap();
        let restored = session.deserialize_program(lowered.lowered_program(), &bytes).unwrap().unwrap();
        assert_eq!(restored.invocation().logical_committed_outputs(), &[true]);
        let input =
            Array::from_host_buffer(&session, vector_type, None, None, values_to_bytes(&[1f32, 2., 3.])).unwrap();
        let output = session.execute(&restored, vec![Value::Array(input.clone())]).unwrap().pop().unwrap();
        let output = program_array(&output);
        let executed = callee.executable().execute(&session, input).unwrap();
        assert_eq!(output.mesh().devices(), &[second_device]);
        assert_eq!(output.mesh().devices(), executed.mesh().devices());
        assert!(output.is_committed());
        assert!(executed.is_committed());
        assert_eq!(output.copy_to_host().unwrap().elements::<f32>().unwrap(), vec![1., 2., 3.]);
    }

    #[test]
    fn test_compiled_program_serialize_round_trips_external_reference_state() {
        let client = cpu_client(1);
        // The corruptions below add unreduced placement to persisted shardings, which types and persisted reference
        // state checks record over explicit mesh axes only.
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
        let restored = session.restore_compiled_program(&lowered, bytes.as_slice()).unwrap().unwrap();
        assert_eq!(compiled.invocation().output_count(), 1);
        assert_eq!(compiled.invocation().reference_states().len(), 2);
        assert_eq!(compiled.invocation().reference_states()[0].source(), ReferenceSource::Capture { index: 0 });
        assert_eq!(
            compiled.invocation().reference_states()[0]
                .source()
                .flat_input_index(compiled.invocation().capture_count())
                .unwrap(),
            0
        );
        assert_eq!(compiled.invocation().reference_states()[0].output_index(), Some(1));
        assert_eq!(compiled.invocation().reference_states()[1].source(), ReferenceSource::Input { index: 0 });
        assert_eq!(
            compiled.invocation().reference_states()[1]
                .source()
                .flat_input_index(compiled.invocation().capture_count())
                .unwrap(),
            1
        );
        assert_eq!(compiled.invocation().reference_states()[1].output_index(), None);
        assert_eq!(restored.invocation().output_count(), compiled.invocation().output_count());
        assert_eq!(restored.invocation().reference_states(), compiled.invocation().reference_states());
        let outputs = session
            .execute_program(&restored, vec![f32_scalar(&session, &mesh, 1.0), f32_scalar(&session, &mesh, 2.0)])
            .unwrap();
        assert_eq!(read_first_shard::<f32>(client, &outputs[0]), vec![5.0]);
        assert_eq!(read_first_shard::<f32>(client, &outputs[1]), vec![3.0]);

        // The rules by which lowering admits reference states are checked again with the errors of lowering.
        let malformed = |message: &str| Error::from(ProgramError::MalformedProgram(message.to_string())).to_string();
        let unsupported = |reason: &str| {
            Error::Compilation(CompilationError::UnsupportedReferenceAbi { reason: reason.to_string() }).to_string()
        };
        let (_, executable) = decode_envelope(&bytes);
        let corrupt = |metadata: PersistentExecutableMetadata| encode_envelope(&metadata, executable);
        let mut mutated_public_input = decode_envelope(&bytes).0;
        mutated_public_input.invocation.reference_states[0].logical_output_index = None;
        mutated_public_input.invocation.reference_states[1].logical_output_index = Some(1);
        mutated_public_input.invocation.automatic_input_layouts = vec![true];
        assert!(matches!(
            session.load_compiled_program(&corrupt(mutated_public_input)),
            Err(Error::Compilation(CompilationError::InvalidPersistentExecutable { reason }))
                if reason == "mutated reference-state input 1 requests an automatic layout",
        ));
        let mut metadata = decode_envelope(&bytes).0;
        assert_eq!(metadata.invocation.reference_states[0].source, PersistentReferenceSource::Capture { index: 0 });
        assert_eq!(metadata.invocation.reference_states[1].source, PersistentReferenceSource::PublicInput { index: 0 });
        metadata.invocation.reference_states[0].source = PersistentReferenceSource::PublicInput { index: 1 };
        let corrupted = corrupt(metadata);
        assert!(matches!(
            session.restore_compiled_program(&lowered, corrupted.as_slice()),
            Err(Error::Compilation(CompilationError::InvalidPersistentExecutable { reason }))
                if reason == malformed("external reference states must follow strictly increasing logical input order"),
        ));

        // An output count beyond the decoded complete output arity cannot name a hidden suffix of final states.
        let mut invalid_outputs = decode_envelope(&bytes).0;
        invalid_outputs.invocation.output_count = 3;
        let corrupted = corrupt(invalid_outputs);
        assert!(matches!(
            session.restore_compiled_program(&lowered, corrupted.as_slice()),
            Err(Error::Compilation(CompilationError::InvalidPersistentExecutable { reason }))
                if reason == malformed("output count 3 exceeds the complete discharged output count 2"),
        ));

        // Dropping one executable input sharding leaves the persisted list shorter than the executable's array input
        // list, so no reference state input could be checked against its own sharding.
        let mut truncated_executable_shardings = decode_envelope(&bytes).0;
        assert_eq!(truncated_executable_shardings.invocation.executable_input_shardings.len(), 2);
        truncated_executable_shardings.invocation.executable_input_shardings.pop();
        let corrupted = corrupt(truncated_executable_shardings);
        assert!(matches!(
            session.restore_compiled_program(&lowered, corrupted.as_slice()),
            Err(Error::Compilation(CompilationError::InvalidPersistentExecutable { reason }))
                if reason == "executable input shardings do not match the executable array input count",
        ));

        let mut reordered = decode_envelope(&bytes).0;
        reordered.invocation.reference_states.swap(0, 1);
        let corrupted = corrupt(reordered);
        assert!(matches!(
            session.restore_compiled_program(&lowered, corrupted.as_slice()),
            Err(Error::Compilation(CompilationError::InvalidPersistentExecutable { reason }))
                if reason == malformed("external reference states must follow strictly increasing logical input order"),
        ));

        // A mesh of one device of another process has the positional encoding of the mesh of the requesting program,
        // so loading for that program binds the executable to its mesh, while loading the stored contract as written
        // rejects the stored mesh, because this process owns none of its devices.
        let mut foreign_process_mesh = decode_envelope(&bytes).0;
        foreign_process_mesh.invocation.mesh.devices[0].process_index += 1;
        let corrupted = corrupt(foreign_process_mesh);
        let rebound = session.restore_compiled_program(&lowered, corrupted.as_slice()).unwrap().unwrap();
        assert_eq!(rebound.invocation().mesh(), &mesh);
        assert!(matches!(
            session.load_compiled_program(corrupted.as_slice()),
            Err(Error::Compilation(CompilationError::InvalidPersistentExecutable { reason }))
                if reason == "reference-state mesh does not include an addressable device of this process",
        ));

        let mut mismatched_executable_sharding = decode_envelope(&bytes).0;
        mismatched_executable_sharding.invocation.executable_input_shardings[0]
            .unreduced_axes
            .push("x".to_string());
        let corrupted = corrupt(mismatched_executable_sharding);
        assert!(matches!(
            session.restore_compiled_program(&lowered, corrupted.as_slice()),
            Err(Error::Compilation(CompilationError::InvalidPersistentExecutable { reason }))
                if reason == "reference-state input 0 logical sharding does not match its executable input sharding",
        ));

        let mut mismatched_input = decode_envelope(&bytes).0;
        mismatched_input.signature.logical_input_types[0]
            .sharding
            .as_mut()
            .unwrap()
            .unreduced_axes
            .push("x".to_string());
        mismatched_input.signature.logical_output_types[1]
            .sharding
            .as_mut()
            .unwrap()
            .unreduced_axes
            .push("x".to_string());
        mismatched_input.invocation.logical_output_shardings[1].unreduced_axes.push("x".to_string());
        let corrupted = corrupt(mismatched_input);
        assert!(matches!(
            session.restore_compiled_program(&lowered, corrupted.as_slice()),
            Err(Error::Compilation(CompilationError::InvalidPersistentExecutable { reason }))
                if reason == "reference-state input 0 logical sharding does not match its executable input sharding",
        ));

        let mut mismatched_output = decode_envelope(&bytes).0;
        mismatched_output.signature.logical_output_types[1]
            .sharding
            .as_mut()
            .unwrap()
            .unreduced_axes
            .push("x".to_string());
        mismatched_output.invocation.logical_output_shardings[1].unreduced_axes.push("x".to_string());
        let corrupted = corrupt(mismatched_output);
        assert!(matches!(
            session.restore_compiled_program(&lowered, corrupted.as_slice()),
            Err(Error::Compilation(CompilationError::InvalidPersistentExecutable { reason }))
                if reason == "reference-state output 1 logical sharding does not match state input 0",
        ));

        // The runtime placement of every output must agree with its type over the mesh axes that are not auto.
        let mut mismatched_output_sharding = decode_envelope(&bytes).0;
        mismatched_output_sharding.invocation.logical_output_shardings[1]
            .unreduced_axes
            .push("x".to_string());
        let corrupted = corrupt(mismatched_output_sharding);
        assert!(matches!(
            session.restore_compiled_program(&lowered, corrupted.as_slice()),
            Err(Error::Compilation(CompilationError::InvalidPersistentExecutable { reason }))
                if reason == "output shardings do not match the output types or the executable mesh",
        ));

        let mut zero_space = decode_envelope(&bytes).0;
        zero_space.signature.logical_input_types[0].data_type = encode_data_type(DataType::Zero);
        let corrupted = corrupt(zero_space);
        assert!(matches!(
            session.restore_compiled_program(&lowered, corrupted.as_slice()),
            Err(Error::Compilation(CompilationError::InvalidPersistentExecutable { reason }))
                if reason == unsupported(
                    "external reference state at logical input 0 cannot use a zero-space type because it has no \
                     executable buffer",
                ),
        ));

        let mut host_memory = decode_envelope(&bytes).0;
        host_memory.signature.logical_input_types[0].memory = PersistentMemory::Host(true);
        let corrupted = corrupt(host_memory);
        assert!(matches!(
            session.restore_compiled_program(&lowered, corrupted.as_slice()),
            Err(Error::Compilation(CompilationError::InvalidPersistentExecutable { reason }))
                if reason == unsupported("external reference state at logical input 0 must use device memory"),
        ));

        let mut unbounded_dynamic = decode_envelope(&bytes).0;
        unbounded_dynamic.signature.variables.push(PersistentDimensionVariable {
            name: "unbounded".to_string(),
            lower: 0,
            upper: None,
        });
        unbounded_dynamic.signature.logical_input_types[1].shape = vec![PersistentDimension::Dynamic { variable: 0 }];
        unbounded_dynamic.signature.logical_input_types[1].sharding.as_mut().unwrap().dimensions =
            vec![PersistentShardingDimension::Replicated];
        let corrupted = corrupt(unbounded_dynamic);
        assert!(matches!(
            session.restore_compiled_program(&lowered, corrupted.as_slice()),
            Err(Error::Compilation(CompilationError::InvalidPersistentExecutable { reason }))
                if reason == unsupported(
                    "external reference state at logical input 1 has an unbounded dynamic dimension",
                ),
        ));

        let mut mutated_dynamic = decode_envelope(&bytes).0;
        mutated_dynamic.signature.variables.push(PersistentDimensionVariable {
            name: "bounded_mutation".to_string(),
            lower: 0,
            upper: Some(5),
        });
        mutated_dynamic.signature.logical_input_types[0].shape = vec![PersistentDimension::Dynamic { variable: 0 }];
        mutated_dynamic.signature.logical_input_types[0].sharding.as_mut().unwrap().dimensions =
            vec![PersistentShardingDimension::Replicated];
        let corrupted = corrupt(mutated_dynamic);
        assert!(matches!(
            session.restore_compiled_program(&lowered, corrupted.as_slice()),
            Err(Error::Compilation(CompilationError::InvalidPersistentExecutable { reason }))
                if reason == unsupported(
                    "mutated bounded-dynamic external state input 0 is unsupported because backend alias \
                     compatibility has not been verified",
                ),
        ));

        let mut sharded_dynamic = decode_envelope(&bytes).0;
        sharded_dynamic.signature.variables.push(PersistentDimensionVariable {
            name: "bounded_sharded".to_string(),
            lower: 0,
            upper: Some(5),
        });
        sharded_dynamic.signature.logical_input_types[1].shape = vec![PersistentDimension::Dynamic { variable: 0 }];
        sharded_dynamic.signature.logical_input_types[1].sharding.as_mut().unwrap().dimensions =
            vec![PersistentShardingDimension::Sharded(vec!["x".to_string()])];
        let corrupted = corrupt(sharded_dynamic);
        assert!(matches!(
            session.restore_compiled_program(&lowered, corrupted.as_slice()),
            Err(Error::Compilation(CompilationError::InvalidPersistentExecutable { reason }))
                if reason == "bounded-dynamic reference-state input 1 logical sharding is not replicated",
        ));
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
        let restored = session.restore_compiled_program(&lowered, bytes.as_slice()).unwrap().unwrap();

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
        let reference = Value::Reference(crate::Reference::new(holder, session.clone()));
        let outputs = session.execute_statefully(&restored, vec![reference]).r#await().unwrap();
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
                    compiled.invocation().executable_input_shardings()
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
                assert!(matches!(unsupported, Some(ryft_pjrt::Error::Unimplemented { .. })));
            }
        }
    }

    #[test]
    fn test_session_restore_compiled_program_requires_runtime_contracts_for_effect_metadata() {
        let client = cpu_client(1);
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
        let (metadata, executable) = envelope_sections(&bytes);
        let baseline: PersistentExecutableMetadata = serde_json::from_slice(metadata).unwrap();
        assert!(baseline.invocation.requires_assertion_handler);
        assert!(baseline.invocation.ordered_io);
        let restored = session.deserialize_program(&lowered, &bytes).unwrap().unwrap();
        assert_eq!(restored.invocation().runtime_requirements(), baseline.invocation.runtime_requirements);

        // Only the identifier and ABI version of each requirement are written into the envelope.
        let metadata: serde_json::Value = serde_json::from_slice(metadata).unwrap();
        assert_eq!(
            metadata["invocation"]["runtime_requirements"],
            serde_json::json!([
                {"identifier": "ryft.assert", "abi_version": 1},
                {"identifier": "ryft.ordered-io", "abi_version": 1},
                {"identifier": "ryft.print", "abi_version": 1},
            ]),
        );

        // The effect ABI requires a compatible runtime contract for each declared handler.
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
                    session.deserialize_program(&lowered, &encode_envelope(&metadata, executable)),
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
        let outputs = session.execute_program(&restored, vec![input]).unwrap();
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
    fn test_session_restore_compiled_program_restores_into_a_fresh_compilation_cache() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let input_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(4)]))
            .with_sharding(Sharding::replicated(mesh.logical_mesh().clone(), 1))
            .unwrap();
        let directory = tempdir().unwrap();

        let disk_cache = || DiskCache::open(directory.path()).unwrap().with_write_thresholds(Duration::ZERO, 0);
        let first_session = Session::builder().client(client).disk_cache(disk_cache()).build().unwrap();
        let staged = stage::<_, ArrayType, ArrayType>(
            |x| x.sin().unwrap(),
            input_type.clone(),
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap()
        .into_inner();
        let first: CompiledFunction<Session, Type, Type> =
            staged.lower(&first_session).unwrap().compile(&first_session).unwrap();
        assert_eq!(first_session.compilation_cache().statistics().compilations, 1);
        drop(first);
        drop(first_session);

        let second_session = Session::builder().client(client).disk_cache(disk_cache()).build().unwrap();
        let staged = stage::<_, ArrayType, ArrayType>(|x| x.sin().unwrap(), input_type, CompilationOptions::new(mesh))
            .unwrap()
            .into_inner();
        let _restored: CompiledFunction<Session, Type, Type> =
            staged.lower(&second_session).unwrap().compile(&second_session).unwrap();
        let statistics = second_session.compilation_cache().statistics();
        assert_eq!(statistics.persistent_hits, 1);
        assert_eq!(statistics.compilations, 0, "restoration must not invoke backend compilation");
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
        let dumped = written_under(format!("{xla_flags} --xla_dump_to=/tmp/elsewhere --xla_dump_hlo_as_text"));
        assert!(session.deserialize_program(&lowered, &dumped).unwrap().is_some());
        let changed = written_under(format!("{xla_flags} --xla_cpu_enable_fast_math=true"));
        assert!(session.deserialize_program(&lowered, &changed).unwrap().is_none());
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

        // The stored contract as written keeps the devices of its writer.
        let stored = session.load_compiled_program(&bytes).unwrap().unwrap();
        assert_eq!(stored.invocation().mesh(), writer.invocation().mesh());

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
        let lowered = writer.lower_program(&program, 0, &CompilationOptions::new(writer_mesh.clone())).unwrap();
        let bytes = writer.compile_program(&lowered).unwrap().serialize().unwrap().unwrap();
        assert_eq!(writer.load_compiled_program(&bytes).unwrap().unwrap().invocation().mesh(), &writer_mesh);

        let reader_client = cpu_client(1);
        let reader = Session::builder().client(reader_client).build().unwrap();
        assert!(reader.target().unwrap().device(writer_device.id()).is_none());
        assert!(reader.load_compiled_program(&bytes).unwrap().is_none());
        assert!(reader.restore_compiled_program(&lowered, &bytes).unwrap().is_none());

        // A requester can still use the executable by binding its mesh position to a device the reader has.
        let reader_device = Device::from_pjrt(&reader_client.addressable_devices().unwrap()[0]).unwrap();
        let reader_mesh = DeviceMesh::new(LogicalMesh::single_device(), vec![reader_device]).unwrap();
        let rebound = reader.lower_program(&program, 0, &CompilationOptions::new(reader_mesh.clone())).unwrap();
        assert_eq!(
            reader.restore_compiled_program(&rebound, &bytes).unwrap().unwrap().invocation().mesh(),
            &reader_mesh
        );
    }

    #[test]
    fn test_session_restore_compiled_program_rejects_malformed_and_incompatible_metadata() {
        let client = cpu_client(1);
        let session = Session::builder().client(client).build().unwrap();
        let mesh = domain_mesh(client, "x", 1);
        let program = external_reference_read_program(replicated_scalar_type(&mesh, DataType::F32));
        let lowered = session.lower_program(&program, 0, &CompilationOptions::new(mesh)).unwrap();

        assert!(matches!(
            session.deserialize_program(&lowered, b"truncated"),
            Err(Error::Compilation(CompilationError::InvalidPersistentExecutable { reason }))
                if reason == "missing persistent executable header",
        ));
        let mut legacy = b"RYFTXLA8".to_vec();
        legacy.extend_from_slice(&0u64.to_le_bytes());
        assert!(session.deserialize_program(&lowered, legacy.as_slice()).unwrap().is_none());

        let bytes = session.serialize_program(&session.compile_program(&lowered).unwrap()).unwrap().unwrap();
        let (mut metadata, executable) = decode_envelope(&bytes);
        metadata.schema_version = PERSISTENT_EXECUTABLE_SCHEMA_VERSION + 1;
        assert!(session.deserialize_program(&lowered, &encode_envelope(&metadata, executable)).unwrap().is_none());
    }

    #[test]
    fn test_persistent_envelope_read() {
        let bytes = PersistentEnvelope::write(b"RYFTTEST", b"{}", b"payload");
        assert_eq!(&bytes[..8], b"RYFTTEST");
        assert_eq!(&bytes[8..16], &2u64.to_le_bytes());
        let envelope = PersistentEnvelope::read(b"RYFTTEST", &bytes).unwrap().unwrap();
        assert_eq!(envelope.record(), b"{}");
        assert_eq!(envelope.payload(), b"payload");

        // An envelope of another format is not an error, while a missing header and a truncated record are.
        assert!(matches!(PersistentEnvelope::read(b"RYFTELSE", &bytes), Ok(None)));
        assert!(matches!(
            PersistentEnvelope::read(b"RYFTTEST", &bytes[..15]),
            Err(PersistentEnvelopeError::MissingHeader),
        ));
        assert!(matches!(
            PersistentEnvelope::read(b"RYFTTEST", &bytes[..17]),
            Err(PersistentEnvelopeError::TruncatedRecord),
        ));
        let mut oversized = bytes.clone();
        oversized[8..16].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(matches!(
            PersistentEnvelope::read(b"RYFTTEST", &oversized),
            Err(PersistentEnvelopeError::TruncatedRecord),
        ));
    }

    #[test]
    fn test_persistent_data_type_codes() {
        // The persistent executable encoding assigns each data type a stable one-byte code, and so this test pins
        // every assignment. New data types must be appended with fresh codes and existing codes must never be
        // renumbered, because persisted executables would otherwise decode to the wrong types.
        let data_types = [
            (DataType::Token, 0),
            (DataType::Boolean, 1),
            (DataType::I1, 2),
            (DataType::I2, 3),
            (DataType::I4, 4),
            (DataType::I8, 5),
            (DataType::I16, 6),
            (DataType::I32, 7),
            (DataType::I64, 8),
            (DataType::U1, 9),
            (DataType::U2, 10),
            (DataType::U4, 11),
            (DataType::U8, 12),
            (DataType::U16, 13),
            (DataType::U32, 14),
            (DataType::U64, 15),
            (DataType::F4E2M1FN, 16),
            (DataType::F8E3M4, 17),
            (DataType::F8E4M3, 18),
            (DataType::F8E4M3FN, 19),
            (DataType::F8E4M3FNUZ, 20),
            (DataType::F8E4M3B11FNUZ, 21),
            (DataType::F8E5M2, 22),
            (DataType::F8E5M2FNUZ, 23),
            (DataType::F8E8M0FNU, 24),
            (DataType::BF16, 25),
            (DataType::F16, 26),
            (DataType::F32, 27),
            (DataType::F64, 28),
            (DataType::C64, 29),
            (DataType::C128, 30),
            (DataType::F6E2M3FN, 31),
            (DataType::F6E3M2FN, 32),
            (DataType::Zero, 33),
        ];
        for (data_type, code) in data_types {
            assert_eq!(encode_data_type(data_type), code);
            assert_eq!(decode_data_type(code).unwrap(), data_type);
        }
        assert!(matches!(
            decode_data_type(34),
            Err(Error::Compilation(CompilationError::InvalidPersistentExecutable { reason }))
                if reason == "unknown data type tag 34",
        ));
    }
}
