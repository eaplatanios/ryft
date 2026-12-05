//! Execution of compiled XLA programs through PJRT.
//!
//! Every [`CompiledProgram`] carries a `ProgramExecutionMetadata` that is derived once when the program is compiled or
//! loaded. It records the executable input types, the default donation requests, the addressable devices, and, when
//! every output has a static type and a fixed placement, the metadata of the outputs, so that each execution only
//! reads it.
//!
//! Programs without external reference state execute through `Session::execute_compiled_async`, which validates the
//! inputs, materializes their physical form (i.e., pads bounded dynamic inputs, allocates carriers for inputs of the
//! zero data type, reshards them, and converts their layouts), submits them to PJRT, and reconstructs the logical
//! outputs from the returned buffers. Programs with external reference state execute through
//! [`StatefulCompilationDomain::execute_statefully`], which locks the bound references in ascending identity order,
//! submits the execution with snapshots of their states, and commits the hidden final state outputs as reference
//! replacements. [`ExecutionArguments`] groups input buffers by device, and [`ExecutionError`] describes the
//! failures of this lifecycle, including those of ordered effects.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Debug;
use std::sync::Arc;

use ryft_core::macros::check_count;
use ryft_core::{
    ArrayReference, ArrayType, DataType, Device, DeviceId, DeviceMesh, Dimension, Layout, Memory, Pad, Placement,
    ProgramError, ReadyOrPendingReferenceGuard, ReferenceCompletion as CoreReferenceCompletion,
    ReferenceCompletionBackend, ReferenceError, ReferenceId, ReferenceReplacementPreparation, ReferenceType, Shape,
    Sharding, ShardingDimension, ShardingError, StatefulCompilationDomain, StatefulExecution, Type as CoreType,
    TypeRefinements, Typed, UnreducedKind, ValueProjection, validate_reference_boundary,
};
use ryft_pjrt::extensions::layouts::Layout as PjrtExecutableLayout;
use ryft_pjrt::{
    Buffer, BufferSpecification, BufferType, Client, Error as PjrtError, Execution, ExecutionDeviceInputs,
    ExecutionFence, ExecutionInput, LoadedExecutable,
};

use crate::arrays::metadata::OutputArrayMetadata;
use crate::compilation::programs::OutputDeviceAssignment;
use crate::devices::MemoryExtension;
use crate::lowering::programs::MlirProgramBoundaryMapping;
use crate::sessions::effects::ensure_effect_dispatch_is_allowed;
use crate::types::DataTypeExtension;
use crate::{
    Array, ArrayError, ArrayShard, CompilationError, CompiledProgram, Error, ExecutionResources, FromPjrt,
    ProgramBoundarySide, ProgramInvocationMetadata, RuntimeRequirement, Session, ToPjrt, Type, Value,
};

// TODO(eaplatanios): Review this module.

/// Represents errors produced while invoking a [`CompiledProgram`], waiting for submitted work to finish, or
/// recovering an effect scope.
#[derive(Clone, Debug, PartialEq, Eq, Hash, thiserror::Error)]
pub enum ExecutionError {
    /// The executable belongs to a different live PJRT client.
    #[error("XLA executable belongs to a different PJRT client")]
    ClientMismatch,

    /// Runtime donation metadata has a different arity than the invocation inputs.
    #[error("got {actual_count} donation flag(s), but expected {expected_count}")]
    DonationFlagCountMismatch { expected_count: usize, actual_count: usize },

    /// A public input is committed to a physical device assignment incompatible with the executable.
    #[error("public input #{index} is committed to devices {actual:?}, but the executable requires {expected:?}")]
    CommittedInputDeviceMismatch { index: usize, actual: Vec<DeviceId>, expected: Vec<DeviceId> },

    #[error("public input #{index} belongs to a different PJRT client than the execution")]
    InputClientMismatch { index: usize },

    #[error("captured array #{index} belongs to a different PJRT client than the execution")]
    CaptureClientMismatch { index: usize },

    #[error(
        "public input #{index} is unreduced along the mesh axes {axes:?}, which the executable cannot receive \
         because a staged type does not record a pending reduction over auto mesh axes; reduce the input (e.g., \
         with `Array::to_placement` onto a sharding without unreduced axes), or place it over explicit mesh axes, \
         before passing it to a compiled function or an eager operation"
    )]
    UnreducedAutoAxisInput { index: usize, axes: Vec<String> },

    #[error(
        "captured array #{index} is unreduced along the mesh axes {axes:?}, which the executable cannot receive \
         because a staged type does not record a pending reduction over auto mesh axes; reduce the array (e.g., with \
         `Array::to_placement` onto a sharding without unreduced axes), or place it over explicit mesh axes, before \
         a compiled function or an eager operation captures it"
    )]
    UnreducedAutoAxisCapture { index: usize, axes: Vec<String> },

    /// An input array has no buffered shard for a device required by the executable assignment.
    #[error("input array #{array_index} has no addressable shard for device {device_id}")]
    MissingArrayShardForDevice { array_index: usize, device_id: DeviceId },

    /// An input array has a buffered shard outside the executable's device assignment.
    #[error("input array #{array_index} has an unexpected addressable shard for device {device_id}")]
    UnexpectedArrayShardDevice { array_index: usize, device_id: DeviceId },

    /// An executable with external mutable reference state was called through a stateless API.
    #[error("external reference state requires the stateful invocation API")]
    StatefulInvocationRequired,

    /// Assertion callbacks are unavailable on the selected platform or in this feature configuration.
    #[error("compiled runtime assertions are not supported on XLA platform `{platform}`")]
    UnsupportedAssertionPlatform { platform: String },

    /// The selected platform has no qualified native token transport for ordered I/O. A caller that has verified it
    /// on the platform can admit it with [`ordered_io_runtime_provider`](crate::ordered_io_runtime_provider).
    #[error("native ordered I/O transport is not yet verified on platform `{platform}`")]
    UnsupportedEffectPlatform { platform: String },

    /// Ordered I/O cannot execute over the selected distributed or non-addressable assignment.
    #[error("ordered I/O requires a fixed fully addressable single-process device assignment")]
    UnsupportedEffectDeviceAssignment,

    /// Ordered I/O that is not per device was about to run on several devices that each execute the whole program,
    /// which cannot provide one order across them.
    #[error("multi-device ordered I/O requires every ordered occurrence to declare `DeviceOrderedIo`")]
    MissingDeviceOrderedEffect,

    /// Previously failed ordered work must be observed and acknowledged before further ordered submission.
    #[error("ordered I/O has failed; call `effects_barrier()` and then `acknowledge_effect_errors()` before retrying")]
    ScopeNeedsRecovery,

    /// An existing ordered effect chain cannot change its device assignment.
    #[error("ordered I/O device changed from {expected:?} to {actual:?}; use `with_new_effect_scope()`")]
    ScopeDeviceMismatch { expected: Vec<DeviceId>, actual: Vec<DeviceId> },

    /// Execution or an effect barrier was entered from a managed callback.
    #[error("execution and effect barriers cannot be entered from a managed callback")]
    ReentrantDispatch,

    /// The executable takes the index of its target platform, but its program was not given one.
    #[error(
        "the executable of a module lowered for several platforms takes a platform index, but its program was not \
         given one"
    )]
    MissingPlatformIndex,

    /// Submitted work failed asynchronously, including invocations that have no external reference state.
    #[error("asynchronous XLA execution failed: {reason}")]
    AsynchronousFailure { reason: Arc<str> },

    /// Session synchronization observed failed executions or transfers in registration order.
    #[error(
        "session work failed: {}",
        .failures
            .iter()
            .map(|(identity, error)| format!("submission {identity}: {error}"))
            .collect::<Vec<_>>()
            .join("; "),
    )]
    SynchronizationFailures { failures: Vec<(u64, Error)> },

    /// An effect barrier observed failed submissions, retaining their reservation order and diagnostics.
    #[error(
        "{}; call `effects_barrier()` again if more work was submitted, then `acknowledge_effect_errors()` to recover \
         once affected work is complete",
        .failures
            .iter()
            .map(|(identity, error)| format!("submission {identity}: {error}"))
            .collect::<Vec<_>>()
            .join("; "),
    )]
    EffectSubmissionFailures { failures: Vec<(u64, Arc<str>)> },

    /// Pending or unobserved failed work prevents acknowledgment of the current effect scope.
    #[error(
        "effect failures are pending or unreported; call `effects_barrier()` and then `acknowledge_effect_errors()` \
         again"
    )]
    PrematureAcknowledgment,
}

/// Execution metadata of a [`CompiledProgram`] that does not depend on the values that it is called with. It is
/// computed once when the program is compiled or loaded, so that each execution only reads it instead of re-deriving
/// physical types, device assignments, donation requests, and output placements, and instead of querying PJRT.
pub(super) struct ProgramExecutionMetadata {
    /// Logical input index of each executable array input, excluding hidden extent scalars and tokens.
    executable_input_logical_indices: Vec<usize>,

    /// Physical types of the executable array inputs, including hidden extent scalars.
    executable_input_types: Vec<ArrayType>,

    /// Donation request of each executable array input when the caller overrides no donation.
    default_donation_flags: Vec<bool>,

    /// Identifiers of the executable's addressable devices, in execution order.
    addressable_device_ids: Arc<[DeviceId]>,

    /// Whether every logical input type has a static shape. Refining such inputs reduces to comparing types.
    static_inputs: bool,

    /// Whether any executable array input has the zero data type (i.e., [`DataType::Zero`]) and thus needs a
    /// materialized carrier.
    zero_space_inputs: bool,

    /// Placement of every logical output, present when every output has a static type, every output without an
    /// executable output has the zero data type, the program runs on a single device or declares a sharding without
    /// `Unconstrained` dimensions for every output, which XLA must then honor, and the executable reports the memory
    /// of every output, which [`Self::new`] compares with the declared one. The outputs of such programs are built
    /// directly from the returned buffers.
    logical_output_metadata: Option<Vec<OutputArrayMetadata>>,

    /// One scalar `i32` buffer per addressable device, in execution order, that holds the index of the target platform
    /// of an executable whose module was lowered for several platforms (refer to
    /// [`MlirProgramBoundaryMapping::platform_index_input_index`]), or [`None`] when no index was provided.
    platform_index_buffers: Option<Vec<Arc<Buffer<'static>>>>,
}

impl ProgramExecutionMetadata {
    /// Computes the execution metadata of a program loaded as `executable`. Returns its logical output types with the
    /// layouts selected by the compiler when at least one public output requests an automatic layout and has an
    /// executable output.
    pub(super) fn new(
        executable: &LoadedExecutable<'_>,
        invocation: &ProgramInvocationMetadata,
    ) -> Result<(Self, Option<Arc<[ArrayType]>>), Error> {
        let logical_input_types = invocation.logical_input_types();
        let logical_output_types = invocation.logical_output_types();
        let boundary_mapping = invocation.boundary_mapping();
        let logical_output_shardings = invocation.logical_output_shardings();
        let mesh = invocation.mesh();
        let executable_input_logical_indices =
            boundary_mapping.select_input_entries(&(0..logical_input_types.len()).collect::<Vec<_>>())?;
        let mut executable_input_types = boundary_mapping.executable_input_types(logical_input_types)?;
        let compiled_executable = executable.executable()?;
        let needs_input_layouts = invocation
            .automatic_input_layouts()
            .iter()
            .zip(boundary_mapping.input_mapping().iter().skip(invocation.capture_count()))
            .any(|(&automatic, executable_index)| automatic && executable_index.is_some());
        // A plugin without the layouts extension (e.g., MPS) can pass inputs with no layout request as they are.
        // An automatic input needs the layout for relayout, and a concrete input layout needs it for validation.
        let input_layouts = if executable_input_types.is_empty() {
            Some(Vec::new())
        } else {
            match compiled_executable.input_layouts() {
                Ok(layouts) => Some(layouts),
                Err(PjrtError::Unimplemented { .. } | PjrtError::MissingFunction { .. }) if !needs_input_layouts => {
                    None
                }
                Err(error) => return Err(error.into()),
            }
        };
        let executable_output_types = boundary_mapping.executable_output_types(logical_output_types)?;
        let mut automatic_outputs = invocation
            .automatic_output_layouts()
            .iter()
            .zip(boundary_mapping.output_mapping())
            .enumerate()
            .filter_map(|(logical_index, (&automatic, &executable_index))| {
                executable_index.filter(|_| automatic).map(|executable_index| (logical_index, executable_index))
            })
            .peekable();
        let needs_output_layouts = automatic_outputs.peek().is_some()
            || executable_output_types.iter().any(|array_type| array_type.layout().is_some());
        let output_layouts = if needs_output_layouts { compiled_executable.output_layouts()? } else { Vec::new() };
        let read_layout = |layouts: &[PjrtExecutableLayout<'_>], side, index: usize| -> Result<Layout, Error> {
            let layout = layouts.get(index).ok_or_else(|| {
                Error::Compilation(CompilationError::IncompatibleExecutable {
                    reason: format!("executable {side} {index} has no physical layout"),
                })
            })?;
            Ok(Layout::from_pjrt(ryft_pjrt::Layout::from_proto(layout.proto()?)?)?)
        };
        // Low-level compile options can override MLIR layout attributes. Validate the compiled ABI before trusting
        // declared layouts, including when rebuilding the metadata of a persistent executable. Unspecified layouts
        // impose no constraint, and tokens are excluded from these executable array type lists.
        for (side, types, layouts) in [
            (
                ProgramBoundarySide::Input,
                executable_input_types.as_slice(),
                input_layouts.as_deref().unwrap_or_default(),
            ),
            (ProgramBoundarySide::Output, executable_output_types.as_slice(), output_layouts.as_slice()),
        ] {
            for (index, array_type) in types.iter().enumerate() {
                if let Some(expected) = array_type.layout() {
                    let actual = read_layout(layouts, side, index)?;
                    if &actual != expected {
                        return Err(Error::Compilation(CompilationError::IncompatibleExecutable {
                            reason: format!(
                                "executable {side} {index} uses layout `{actual}` but its type declares `{expected}`",
                            ),
                        }));
                    }
                }
            }
        }
        let mut resolved_logical_output_types = None;
        for (logical_index, executable_index) in automatic_outputs {
            let output_type = &logical_output_types[logical_index];
            let layout = read_layout(&output_layouts, ProgramBoundarySide::Output, executable_index)?;
            // The bounded dynamic output ABI uses SliceToDynamic and requires row-major dimension order.
            if output_type.static_shape().is_none()
                && !matches!(&layout, Layout::Tiled(tiled)
                    if tiled.minor_to_major().iter().copied().eq((0..output_type.rank()).rev()))
            {
                return Err(CompilationError::IncompatibleExecutable {
                    reason: format!(
                        "executable bounded-dynamic output {logical_index} uses non-row-major layout `{layout}`"
                    ),
                }
                .into());
            }
            resolved_logical_output_types.get_or_insert_with(|| logical_output_types.to_vec())[logical_index] =
                output_type.clone().with_layout(layout);
        }
        let logical_output_types = resolved_logical_output_types.as_deref().unwrap_or(logical_output_types);
        // The same compile options can override the MLIR memory attributes, so the memories of the compiled ABI are
        // validated like its layouts. A plugin that does not report them leaves the inputs to the execution itself and
        // the outputs to the validation of their returned buffers, which the output metadata below skips. Device
        // placement means the default memory of the plugin, whose kind is platform-dependent.
        let devices = executable.addressable_devices()?;
        let default_memory_kind = match devices.first() {
            Some(device) => device.default_memory()?.kind()?.into_owned(),
            None => Memory::Device.placement_kind().to_string(),
        };
        let input_memory_kinds = if executable_input_types.is_empty() {
            Some(Vec::new())
        } else {
            match compiled_executable.input_memory_kinds() {
                Ok(memory_kinds) => Some(memory_kinds),
                Err(PjrtError::Unimplemented { .. } | PjrtError::MissingFunction { .. }) => None,
                Err(error) => return Err(error.into()),
            }
        };
        let output_memory_kinds = if executable_output_types.is_empty() {
            Some(Vec::new())
        } else {
            match compiled_executable.output_memory_kinds() {
                Ok(memory_kinds) => Some(memory_kinds),
                Err(PjrtError::Unimplemented { .. } | PjrtError::MissingFunction { .. }) => None,
                Err(error) => return Err(error.into()),
            }
        };
        for (side, types, memory_kinds) in [
            (ProgramBoundarySide::Input, executable_input_types.as_slice(), &input_memory_kinds),
            (ProgramBoundarySide::Output, executable_output_types.as_slice(), &output_memory_kinds),
        ] {
            let Some(memory_kinds) = memory_kinds else {
                continue;
            };
            for (index, array_type) in types.iter().enumerate() {
                let expected = match array_type.memory() {
                    Memory::Device => default_memory_kind.as_str(),
                    memory => memory.placement_kind(),
                };
                let actual = memory_kinds.get(index).ok_or_else(|| {
                    Error::Compilation(CompilationError::IncompatibleExecutable {
                        reason: format!("executable {side} {index} has no memory kind"),
                    })
                })?;
                if actual.as_ref() != expected {
                    return Err(CompilationError::ExecutableMemoryKindMismatch {
                        side,
                        index,
                        expected: expected.to_string(),
                        actual: actual.to_string(),
                    }
                    .into());
                }
            }
        }
        // These types describe the executable signature, including layouts chosen for unconstrained
        // logical inputs. Keep the logical declarations unchanged so they still admit other representations.
        if let Some(input_layouts) = &input_layouts {
            for (index, array_type) in executable_input_types.iter_mut().enumerate() {
                let layout = read_layout(input_layouts, ProgramBoundarySide::Input, index)?;
                *array_type = array_type.clone().with_layout(layout);
            }
        }
        let logical_donation_flags = std::iter::repeat_n(false, invocation.capture_count())
            .chain(invocation.donation_flags().iter().copied())
            .collect::<Vec<_>>();
        let mut default_donation_flags = boundary_mapping.select_input_entries(logical_donation_flags.as_slice())?;
        default_donation_flags.extend(std::iter::repeat_n(false, boundary_mapping.input_dimensions().len()));
        for (donation, input_type) in default_donation_flags.iter_mut().zip(executable_input_types.iter()) {
            if input_type.data_type().is_zero() {
                *donation = false;
            }
        }
        let addressable_device_ids =
            devices.iter().map(|device| device.id().map_err(Error::from)).collect::<Result<Arc<[_]>, _>>()?;
        let static_inputs = logical_input_types.iter().all(|input_type| input_type.static_shape().is_some());
        let zero_space_inputs = executable_input_types.iter().any(|input_type| input_type.data_type().is_zero());
        let static_outputs = boundary_mapping.output_dimensions().is_empty()
            && logical_output_types.iter().zip(boundary_mapping.output_mapping()).all(
                |(output_type, executable_index)| {
                    output_type.static_shape().is_some()
                        && (executable_index.is_some() || output_type.data_type().is_zero())
                },
            );
        // Declared shardings only fix output placement when XLA must honor them. Lowering emits no result shardings
        // when any output lacks one, so XLA chooses the placement of such outputs. Outputs whose placements record
        // `Unconstrained` dimensions, which their result annotations replicate, are not planned either. The buffers of
        // these outputs are validated by the general constructor instead. Every placement on a single device holds the
        // whole array, so it is always fixed.
        let declared_placement = mesh.devices().len() == 1
            || logical_output_types.iter().all(|output_type| output_type.sharding().is_some())
                && logical_output_shardings.iter().all(|sharding| {
                    !sharding.dimensions().iter().any(|dimension| matches!(dimension, ShardingDimension::Unconstrained))
                });
        let logical_output_metadata = if static_outputs && declared_placement && output_memory_kinds.is_some() {
            Some(
                logical_output_types
                    .iter()
                    .zip(logical_output_shardings)
                    .map(|(output_type, sharding)| {
                        OutputArrayMetadata::new(
                            output_type.clone(),
                            Some(sharding.clone()),
                            mesh,
                            &addressable_device_ids,
                        )
                    })
                    .collect::<Result<Vec<_>, Error>>()?,
            )
        } else {
            None
        };
        let metadata = Self {
            executable_input_logical_indices,
            executable_input_types,
            default_donation_flags,
            addressable_device_ids,
            static_inputs,
            zero_space_inputs,
            logical_output_metadata,
            platform_index_buffers: None,
        };
        Ok((metadata, resolved_logical_output_types.map(Arc::from)))
    }

    /// Returns this metadata with `platform_index` as the index of the target platform that executes the executable,
    /// which every execution passes after the ordered I/O token (refer to
    /// [`MlirProgramBoundaryMapping::platform_index_input_index`]) as one scalar `i32` buffer per addressable device.
    /// The buffers are uploaded once through `client`, which must own the executable, and they are never donated.
    pub(super) fn with_platform_index(
        mut self,
        client: &'static Client<'static>,
        platform_index: i32,
    ) -> Result<Self, Error> {
        let bytes = platform_index.to_ne_bytes();
        let buffers = self
            .addressable_device_ids
            .iter()
            .map(|&device_id| {
                let device = client.lookup_device(device_id)?;
                let buffer = client.buffer(&bytes, BufferType::I32, [], None, device, None)?;
                Ok(Arc::new(buffer))
            })
            .collect::<Result<Vec<_>, Error>>()?;
        self.platform_index_buffers = Some(buffers);
        Ok(self)
    }
}

/// Input buffers of one PJRT execution, grouped by addressable device in the order in which
/// [`LoadedExecutable::execute`] consumes them.
pub struct ExecutionArguments {
    /// Addressable devices in the same order as [`Self::inputs_by_device`].
    addressable_device_ids: Arc<[DeviceId]>,

    /// Execution inputs grouped by addressable device.
    inputs_by_device: Vec<Vec<ExecutionInput<'static>>>,
}

impl ExecutionArguments {
    /// Creates execution arguments that pass `arrays` to [`ryft_pjrt::LoadedExecutable::execute`] without donating any
    /// of them. The inputs of each device are in `addressable_device_ids` order, and
    /// [`Self::as_execution_device_inputs`] converts the result to the form that PJRT consumes. Every array must
    /// belong to the PJRT client of the first one, which must also own the executable that the arguments are passed
    /// to, because PJRT cannot use the buffers of another client.
    pub fn from_arrays(arrays: Vec<Array>, addressable_device_ids: &[DeviceId]) -> Result<Self, Error> {
        let donation_flags = vec![false; arrays.len()];
        Self::from_arrays_with_donation(arrays, addressable_device_ids.into(), donation_flags.as_slice())
    }

    /// Creates execution arguments from `arrays` like [`Self::from_arrays`], honoring `donation_flags` only for arrays
    /// that this function can take exclusive ownership of. A requested donation is silently downgraded to a
    /// non-donating input when the array has another clone or any of its shard buffers is shared (e.g., through a
    /// clone of the [`Arc`] that [`ArrayShard::buffer`] returns). Otherwise every shard buffer of the array leaves the
    /// allocation that the array shared with any [`Weak`](std::sync::Weak) handle of it, so that no handle other than
    /// the result can reach a buffer that a donating execution invalidates. Donation is all or nothing per array,
    /// because PJRT requires the same donation flag for an input on every device. A clone of a donatable buffer that a
    /// caller takes from [`Self::inputs_by_device`] observes an invalid buffer once an execution has consumed it.
    /// Callers that need to observe the effective decision can inspect [`ExecutionInput::donatable`] on the result.
    /// Donation only permits PJRT to reuse the buffers of an input for the outputs, which it may not do.
    pub fn from_arrays_with_donation(
        arrays: Vec<Array>,
        addressable_device_ids: Arc<[DeviceId]>,
        donation_flags: &[bool],
    ) -> Result<Self, Error> {
        if donation_flags.len() != arrays.len() {
            return Err(Error::Execution(ExecutionError::DonationFlagCountMismatch {
                expected_count: arrays.len(),
                actual_count: donation_flags.len(),
            }));
        }
        for (position, &device_id) in addressable_device_ids.iter().enumerate() {
            if addressable_device_ids[..position].contains(&device_id) {
                return Err(ShardingError::DuplicateDeviceId { id: device_id }.into());
            }
        }

        // Every array must have exactly one buffer on each addressable device and none elsewhere. Its shards are
        // looked up by device in constant time, and counting its buffers detects buffers on other devices.
        let client = arrays.first().map(Array::client);
        let mut inputs_by_device = (0..addressable_device_ids.len())
            .map(|_| Vec::with_capacity(arrays.len()))
            .collect::<Vec<Vec<ExecutionInput<'static>>>>();
        for (array_index, (array, &requested)) in arrays.into_iter().zip(donation_flags).enumerate() {
            if client.is_some_and(|client| !std::ptr::eq(array.client(), client)) {
                return Err(Error::Execution(ExecutionError::InputClientMismatch { index: array_index }));
            }
            if array.shards().iter().filter(|shard| shard.buffer().is_some()).count() != addressable_device_ids.len()
                && let Some(device_id) = array
                    .shards()
                    .iter()
                    .filter(|shard| shard.buffer().is_some())
                    .map(|shard| shard.device().id())
                    .find(|device_id| !addressable_device_ids.contains(device_id))
            {
                return Err(Error::Execution(ExecutionError::UnexpectedArrayShardDevice { array_index, device_id }));
            }
            let missing_shard = |device_id| ExecutionError::MissingArrayShardForDevice { array_index, device_id };
            if requested && array.has_unique_shard_buffers() {
                // The array is consumed here, so the shard of each device is found before its buffers are taken.
                let shard_indices = addressable_device_ids
                    .iter()
                    .map(|&device_id| {
                        array
                            .device_shard(device_id)
                            .filter(|shard| shard.buffer().is_some())
                            .map(ArrayShard::index)
                            .ok_or(Error::Execution(missing_shard(device_id)))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                let (mut buffers, donatable) = array.into_exclusive_shard_buffers();
                for (device_inputs, shard_index) in inputs_by_device.iter_mut().zip(shard_indices) {
                    let buffer = buffers[shard_index].take().unwrap();
                    device_inputs.push(ExecutionInput { buffer, donatable });
                }
            } else {
                for (device_inputs, &device_id) in inputs_by_device.iter_mut().zip(addressable_device_ids.iter()) {
                    let buffer = array
                        .device_shard(device_id)
                        .and_then(ArrayShard::buffer)
                        .ok_or(Error::Execution(missing_shard(device_id)))?;
                    device_inputs.push(ExecutionInput { buffer: Arc::clone(buffer), donatable: false });
                }
            }
        }
        Ok(Self { addressable_device_ids, inputs_by_device })
    }

    /// Returns addressable device IDs corresponding to [`Self::inputs_by_device`].
    pub fn addressable_device_ids(&self) -> &[DeviceId] {
        &self.addressable_device_ids
    }

    /// Returns execution inputs grouped by device.
    pub fn inputs_by_device(&self) -> &[Vec<ExecutionInput<'static>>] {
        self.inputs_by_device.as_slice()
    }

    /// Creates PJRT [`ExecutionDeviceInputs`] in the same device order as [`Self::addressable_device_ids`].
    pub fn as_execution_device_inputs<'l>(&'l self) -> Vec<ExecutionDeviceInputs<'static, 'l>> {
        self.inputs_by_device.iter().map(|inputs| ExecutionDeviceInputs::from(inputs.as_slice())).collect()
    }

    /// Appends one non-donatable hidden input per addressable device. The execution boundary validates the device
    /// assignment before calling this function, and hidden tokens never pass through numerical array construction.
    fn push_input_buffers(&mut self, buffers: Vec<Arc<Buffer<'static>>>) {
        assert_eq!(buffers.len(), self.inputs_by_device.len());
        for (inputs, buffer) in self.inputs_by_device.iter_mut().zip(buffers) {
            inputs.push(ExecutionInput::from(buffer));
        }
    }
}

impl Debug for ExecutionArguments {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let input_counts = self.inputs_by_device.iter().map(Vec::len).collect::<Vec<_>>();
        formatter
            .debug_struct("ExecutionArguments")
            .field("addressable_device_ids", &self.addressable_device_ids)
            .field("input_counts_per_device", &input_counts)
            .finish()
    }
}

impl Session {
    /// Initializes required extensions on the invoking session before compilation or native loading.
    pub(super) fn ensure_runtime_requirements(&self, requirements: &[RuntimeRequirement]) -> Result<(), Error> {
        self.runtimes().ensure(requirements)
    }

    /// Validates that this session's PJRT client owns `program`.
    pub(super) fn validate_program_owner(&self, program: &CompiledProgram) -> Result<(), Error> {
        if program.executable().is_owned_by(self.client()) {
            Ok(())
        } else {
            Err(Error::Execution(ExecutionError::ClientMismatch))
        }
    }

    /// Enqueues a stateless `program` and returns its possibly still pending flat outputs together with the fence of
    /// the whole execution, which also reports a failure of the producer of an input (refer to
    /// `Self::execute_pjrt_buffers`). Programs with external reference state must flow through the stateful call
    /// surface instead, which owns the reference transaction and the hidden outputs that carry final reference states.
    ///
    /// The backend may execute inline or return pending arrays and a completion fence. This function adds no wait
    /// solely because public outputs are empty. Bounded dynamic boundaries can introduce additional waits. Inputs
    /// below their bounds are padded to those bounds before launch (refer to
    /// `Self::materialize_bounded_dynamic_inputs`), and each dynamic output reads its hidden extent scalar before
    /// constructing the logical output type. Erased inputs of the zero data type await producer completion before
    /// launch because they have no physical buffer to carry that dependency.
    pub(crate) fn execute_compiled_async(
        &self,
        program: &CompiledProgram,
        inputs: Vec<Array>,
    ) -> Result<Execution<Vec<Array>>, Error> {
        // Public call surfaces screen stateful programs out before reaching this entry point, because only the
        // stateful call path owns holder leases and pending generations. A stateful program arriving here must
        // therefore already carry state values as plain arrays (e.g., as ABI tests do), and its hidden outputs that
        // carry final reference states are returned verbatim.
        let mut resources = Some(self.prepare_execution_resources(program)?);
        let prepared = self.prepare_compiled_execution(program, inputs, &[])?;
        let output_assignment = prepared.output_assignment;
        let (arguments, input_fences, input_refinements, array_output_count) = prepared.into_arguments()?;
        let execution =
            self.execute_pjrt_buffers(program, arguments, input_fences, array_output_count, &mut resources, |_| {})?;
        let (executable_outputs, fence) = execution.into_parts();
        let mut executable_outputs = executable_outputs.into_iter().map(Some).collect::<Vec<_>>();
        let outputs = self.reconstruct_compiled_outputs(
            program,
            &mut executable_outputs,
            fence.clone(),
            0..program.logical_output_types().len(),
            output_assignment,
        )?;
        // Static outputs cannot disagree with the input refinements, so only builds with debug assertions re-validate
        // them.
        if program.execution_metadata().logical_output_metadata.is_none() || cfg!(debug_assertions) {
            validate_compiled_output_refinements(
                program,
                &input_refinements,
                program.logical_output_types(),
                &outputs,
            )?;
        }
        if executable_outputs.iter().any(Option::is_some) {
            return Err(ProgramError::MalformedProgram("executable returned an unclaimed output".to_string()).into());
        }
        Ok(Execution::new(outputs, fence))
    }

    /// Executes a compiled program without external reference state on flat `inputs`, which implements
    /// [`CompilationDomain::execute`](ryft_core::CompilationDomain::execute), and returns its public outputs together
    /// with the completion fence of the whole execution.
    ///
    /// The returned output arrays already carry the fence individually, so `CompilationDomain::execute` drops the
    /// returned fence. The stateful asynchronous surface threads it into a completion instead, so that awaiting a
    /// reference-free invocation still observes asynchronous execution errors. When the program has no outputs, the
    /// effect scope retains effectful completion. Only pure calls without outputs explicitly wait.
    pub(super) fn execute_stateless(
        &self,
        program: &CompiledProgram,
        inputs: Vec<Value>,
    ) -> Result<(Vec<Value>, ExecutionFence), Error> {
        if program.requires_stateful_call() {
            return Err(Error::Execution(ExecutionError::StatefulInvocationRequired));
        }
        check_count!("input", inputs, program.invocation().logical_input_types().len(), ProgramError);
        for (declared, input) in program.invocation().logical_input_types().iter().zip(&inputs) {
            // Array inputs borrow their types, while the array IR type of other inputs is built only to report them.
            match input {
                Value::Array(array) => validate_input_type(declared, &array.r#type())?,
                input => validate_input_type(
                    declared,
                    <&ArrayType>::try_from(input.r#type().as_ref()).map_err(ProgramError::from)?,
                )?,
            }
        }
        let inputs = inputs
            .into_iter()
            .map(ValueProjection::<ArrayType>::into_projected)
            .collect::<Result<Vec<_>, _>>()
            .map_err(ProgramError::from)?;
        let execution = self.execute_compiled_async(program, inputs)?;
        if execution.output().is_empty() && !program.invocation().boundary_mapping().has_effects() {
            execution.fence().block_until_ready()?;
        }
        let (outputs, fence) = execution.into_parts();
        validate_runtime_outputs(program.output_types(), &outputs)?;
        Ok((outputs.into_iter().map(Value::Array).collect(), fence))
    }

    /// Executes a program with array inputs. Output arrays retain completion, while an execution without outputs or
    /// effects waits here so failures remain observable.
    pub(crate) fn execute_program(&self, program: &CompiledProgram, inputs: Vec<Array>) -> Result<Vec<Array>, Error> {
        let execution = self.execute_compiled_async(program, inputs)?;
        if execution.output().is_empty() && !program.invocation().boundary_mapping().has_effects() {
            // No output array carries the execution fence out of this call, so an asynchronous execution error would
            // otherwise be unobservable. Block here so this synchronous entry point still reports it.
            let (outputs, fence) = execution.into_parts();
            fence.block_until_ready()?;
            return Ok(outputs);
        }
        Ok(execution.into_output())
    }

    /// Validates the program and prepares its runtime resources before input materialization and effect reservation.
    fn prepare_execution_resources(&self, program: &CompiledProgram) -> Result<ExecutionResources, Error> {
        ensure_effect_dispatch_is_allowed()?;
        self.validate_program_owner(program)?;
        let invocation = program.invocation();
        if invocation.kernel_execution_facts().is_some() {
            crate::kernels::distributed::validate_kernel_participants(self.client(), invocation.mesh())?;
        }
        self.runtimes().prepare(invocation.runtime_requirements(), invocation.mesh())
    }

    /// Materializes and validates execution arguments without submitting the executable.
    fn prepare_compiled_execution(
        &self,
        program: &CompiledProgram,
        inputs: Vec<Array>,
        donation_overrides: &[(usize, bool)],
    ) -> Result<PreparedExecution, Error> {
        let mesh = program.invocation().mesh();
        if inputs.len() != program.invocation().logical_input_types().len() {
            return Err(Error::from(ProgramError::InvalidInputCount {
                expected: program.invocation().logical_input_types().len(),
                actual: inputs.len(),
            }));
        }
        // An input that the executable never reads has no executable input, and the boundary mapping records it as
        // unread (refer to `unread_logical_inputs`), so it is neither checked, nor required to hold buffers, nor waited
        // for, whatever its data type. An erased input of the zero data type that the executable reads is not unread,
        // and its producer is still observed below.
        let is_unread = |index: usize| program.invocation().boundary_mapping().is_unread_input(index);
        // Check every input, captures included, before anything observes, erases, converts, or donates it. The session
        // owns the program (refer to `Self::validate_program_owner`).
        let checked = inputs.iter().enumerate().map(|(index, input)| (!is_unread(index)).then_some(input));
        validate_input_clients(self, checked, program.invocation().capture_count())?;
        // Outputs are committed when a public input is (refer to `Self::reconstruct_compiled_outputs`), which is
        // decided here, once, for every execution path. An input that the executable never reads (i.e., a capture
        // that the program of an eager call passes on to a callee that never reads it, refer to
        // `CompilationOptions::with_unread_inputs`) commits nothing.
        let public_inputs = || {
            inputs
                .iter()
                .enumerate()
                .skip(program.invocation().capture_count())
                .filter_map(|(index, input)| (!is_unread(index)).then_some(input))
        };
        let committed = public_inputs().any(Array::is_committed);
        let locally_assigned = match program.invocation().output_device_assignment() {
            OutputDeviceAssignment::FromCaller if committed => {
                // The committed inputs select the same devices as the executable, by admission below. Where an
                // uncommitted input must move, it contributes nothing to the assignment of those devices.
                let moved = public_inputs().any(|input| input.mesh().devices() != mesh.devices());
                self.assigns_placement_locally(public_inputs(), &[], false, moved)
            }
            OutputDeviceAssignment::FromCaller => self.uses_local_default_device(mesh),
            OutputDeviceAssignment::Fixed => false,
        };
        let metadata = program.execution_metadata();

        // Static input types establish no refinements, so refining them reduces to comparing every component except
        // the sharding, which is normalized separately at the executable boundary. Inputs that differ, as well as
        // dynamic input types, take the general path below, which also produces the precise diagnostic.
        let static_inputs_match = metadata.static_inputs
            && program.invocation().logical_input_types().iter().zip(inputs.iter()).all(|(declared, input)| {
                let actual = input.r#type();
                declared.data_type() == actual.data_type()
                    && declared.shape() == actual.shape()
                    && declared.layout() == actual.layout()
                    && declared.memory() == actual.memory()
            });
        let (input_refinements, actual_input_types) = if static_inputs_match {
            (<ArrayType as CoreType>::Refinements::default(), None)
        } else {
            let actual_input_types = inputs.iter().map(|input| input.r#type().into_owned()).collect::<Vec<_>>();
            let refinement_input_types = program
                .invocation()
                .logical_input_types()
                .iter()
                .zip(actual_input_types.iter())
                .map(|(declared, actual)| {
                    // Preserve every observed type component except the sharding, so that refinement still rejects a
                    // wrong data type, layout, memory space, rank, or extent.
                    actual.clone().with_sharding(declared.sharding().cloned()).map_err(Error::from)
                })
                .collect::<Result<Vec<_>, _>>()?;
            let input_refinements = <ArrayType as CoreType>::Refinements::from_local_declarations(
                program.invocation().logical_input_types().iter(),
                refinement_input_types.iter(),
            )
            .map_err(ProgramError::from)?;
            (input_refinements, Some(actual_input_types))
        };

        // Validate the logical public inputs before padding, erasing, donating, or moving any buffers.
        // Captures, including hidden session constants, are placed on the executable's mesh.
        for (index, input) in inputs.iter().skip(program.invocation().capture_count()).enumerate() {
            if !is_unread(program.invocation().capture_count() + index) {
                validate_committed_input_devices(input, index, mesh)?;
            }
        }

        // The runtime sharding of an input records a pending reduction over auto mesh axes, which its type omits, so
        // validation against the declared type cannot see it. Every execution path prepares its inputs here. Every
        // logical input is admitted, also one that has no executable input (i.e., a static input of the zero data
        // type, which is erased below), because the admission concerns the logical value and not its buffers, and an
        // eager call admits the same input alike. The executable receives such an input as its declared type states.
        // A capture that the executable never reads is not admitted.
        for (index, (input, executable_index)) in
            inputs.iter().zip(program.invocation().boundary_mapping().input_mapping()).enumerate()
        {
            match executable_index {
                Some(executable_index) => {
                    let expected = &program.invocation().executable_input_shardings()[*executable_index];
                    validate_input_reduction(input, expected, index, program.invocation().capture_count())?;
                }
                None if input.sharding().unreduced_axes().is_empty() || is_unread(index) => {}
                None => {
                    let expected =
                        program.invocation().logical_input_types()[index].sharding().cloned().unwrap_or_else(|| {
                            Sharding::replicated(input.sharding().mesh().clone(), input.sharding().rank())
                        });
                    validate_input_reduction(input, &expected, index, program.invocation().capture_count())?;
                }
            }
        }

        // Erased inputs of the zero data type have no buffers through which PJRT could order consumer work after their
        // producers. Observe completion before dropping those inputs, including before any consumer effects run.
        for (index, (input, executable_index)) in
            inputs.iter().zip(program.invocation().boundary_mapping().input_mapping()).enumerate()
        {
            if executable_index.is_none() && !is_unread(index) {
                input.block_until_ready()?;
            }
        }

        // Without hidden extent scalars, executable inputs are a projection of the logical inputs, which is the
        // identity for most programs. Bounded dynamic inputs are padded to their bounds instead.
        let inputs = if program.invocation().boundary_mapping().input_dimensions().is_empty() {
            if metadata.executable_input_logical_indices.iter().copied().eq(0..inputs.len()) {
                inputs
            } else {
                metadata.executable_input_logical_indices.iter().map(|&index| inputs[index].clone()).collect()
            }
        } else {
            let actual_input_types = match actual_input_types {
                Some(actual_input_types) => actual_input_types,
                None => inputs.iter().map(|input| input.r#type().into_owned()).collect(),
            };
            // Place every input on the sharding with which the executable receives it before padding it, as an eager
            // call does, because padding an input that arrives split unevenly would compile that uneven split. Inputs
            // of the zero data type carry no payload to pad, and `Self::materialize_zero_space_carriers` builds their
            // carriers on the receiving placement. Placing first would also introduce a pending reduction that the
            // receiving sharding has and an input below its bound does not, which padding then refuses (refer to the
            // register entry "A bounded-dynamic input sharding does not introduce a pending reduction below the
            // bound"). Such an input is rejected here, from global facts alone, so every process rejects it alike,
            // before any input is placed.
            for (logical_input_index, (input, executable_index)) in
                inputs.iter().zip(program.invocation().boundary_mapping().input_mapping()).enumerate()
            {
                let Some(executable_index) = executable_index else {
                    continue;
                };
                let expected = &program.invocation().executable_input_shardings()[*executable_index];
                let actual_shape = actual_input_types[logical_input_index].static_shape();
                let bound_shape = metadata.executable_input_types[*executable_index].static_shape();
                if let (Some(actual_shape), Some(bound_shape)) = (actual_shape, bound_shape)
                    && actual_shape != bound_shape
                    && !input.data_type().is_zero()
                    && !expected.unreduced_axes().is_empty()
                    && input.sharding().unreduced_axes().is_empty()
                {
                    return Err(ProgramError::InvalidArgument {
                        message: format!(
                            "bounded-dynamic executable input {logical_input_index} has runtime shape {:?} below its \
                             bound {:?}, and the input sharding of the function introduces a pending reduction along \
                             the mesh axes {:?}, which padding does not support; pass it at its bound or declare the \
                             input without the pending reduction",
                            actual_shape.as_slice(),
                            bound_shape.as_slice(),
                            expected.unreduced_axes(),
                        ),
                    }
                    .into());
                }
            }
            let inputs = inputs
                .into_iter()
                .zip(program.invocation().boundary_mapping().input_mapping())
                .map(|(input, executable_index)| match executable_index {
                    Some(executable_index) if !input.data_type().is_zero() => self.reshard_input_if_needed(
                        mesh,
                        &program.invocation().executable_input_shardings()[*executable_index],
                        input,
                    ),
                    _ => Ok(input),
                })
                .collect::<Result<Vec<_>, Error>>()?;
            self.materialize_bounded_dynamic_inputs(
                mesh,
                program.invocation().boundary_mapping(),
                program.invocation().logical_input_types(),
                actual_input_types.as_slice(),
                inputs,
            )?
        };
        let inputs = if metadata.zero_space_inputs {
            self.materialize_zero_space_carriers(mesh, metadata.executable_input_types.as_slice(), inputs)?
        } else {
            inputs
        };
        let mut inputs =
            self.reshard_inputs_if_needed(mesh, program.invocation().executable_input_shardings(), inputs)?;
        // A logical input without a layout constraint admits any physical representation. Match the compiled
        // signature before handing buffers to PJRT, which otherwise reads their storage in its expected order. A
        // declared layout that differs from the expected one always needs a conversion, and an input without a
        // declared layout needs one only when the buffer of one of its shards has another layout, which requires
        // observing the buffers. Either way the shards are converted on their own (refer to
        // `Self::convert_input_storage`), because the input was admitted above and keeps every logical fact.
        for (input, physical_type) in inputs.iter_mut().zip(&metadata.executable_input_types) {
            if input.data_type().is_zero() {
                continue;
            }
            // The executable of a plugin without the layouts extension reports no layout to match.
            let Some(expected) = physical_type.layout() else {
                continue;
            };
            let needs_conversion = match input.layout() {
                Some(actual) => actual != expected,
                None => {
                    let expected_buffer_layout = expected.to_pjrt()?;
                    let mut needs_conversion = false;
                    for shard in input.addressable_shards() {
                        if let Some(buffer) = shard.buffer()
                            && buffer.specification()?.layout != expected_buffer_layout
                        {
                            needs_conversion = true;
                            break;
                        }
                    }
                    needs_conversion
                }
            };
            if needs_conversion {
                *input = self.convert_input_storage(input.clone(), expected)?;
            }
        }
        let donation_flags = if donation_overrides.is_empty() {
            metadata.default_donation_flags.clone()
        } else {
            let mut logical_donation_flags = std::iter::repeat_n(false, program.invocation().capture_count())
                .chain(program.invocation().donation_flags().iter().copied())
                .collect::<Vec<_>>();
            for &(logical_input_index, donation) in donation_overrides {
                let flag = logical_donation_flags.get_mut(logical_input_index).ok_or_else(|| {
                    Error::from(ProgramError::InvalidArgument {
                        message: format!("donation override input {logical_input_index} is out of range"),
                    })
                })?;
                *flag = donation;
            }
            let mut donation_flags =
                program.invocation().boundary_mapping().select_input_entries(logical_donation_flags.as_slice())?;
            donation_flags
                .extend(std::iter::repeat_n(false, program.invocation().boundary_mapping().input_dimensions().len()));
            for (donation, input_type) in donation_flags.iter_mut().zip(metadata.executable_input_types.iter()) {
                if input_type.data_type().is_zero() {
                    *donation = false;
                }
            }
            donation_flags
        };
        Ok(PreparedExecution {
            inputs,
            addressable_device_ids: Arc::clone(&metadata.addressable_device_ids),
            donation_flags,
            input_refinements,
            array_output_count: program.invocation().boundary_mapping().output_array_count(),
            output_assignment: OutputAssignment { committed, locally_assigned },
        })
    }

    /// Locks one stateful reference while preserving reference lifecycle errors through [`Error::Core`].
    fn lock_stateful_reference<'g>(
        reference: &'g ArrayReference<Array>,
    ) -> Result<ReadyOrPendingReferenceGuard<'g, Array>, Error> {
        reference.lock_storage().map_err(|error| {
            if let Some(reference_error) = error.downcast_custom::<ReferenceError>().cloned() {
                Error::from(reference_error)
            } else {
                Error::from(error)
            }
        })
    }

    /// Submits a stateful execution of a compiled program on flat `inputs`, which implements
    /// [`StatefulCompilationDomain::execute_statefully`], publishes its dependencies, and commits hidden final states
    /// without waiting for device completion when the logical boundary is static.
    fn execute_stateful_async(
        &self,
        program: &CompiledProgram,
        inputs: Vec<Value>,
    ) -> StatefulExecution<Vec<Value>, Error> {
        if let Err(error) = ensure_effect_dispatch_is_allowed() {
            return StatefulExecution::ready(Err(error));
        }
        if program.invocation().reference_states().is_empty() {
            // A reference-free invocation binds no holders, but the completion contract still promises that awaiting
            // the result observes completion of the whole invocation, so the execution fence rides along as the
            // completion.
            return match self.execute_stateless(program, inputs) {
                Ok((output, fence)) => StatefulExecution::pending(
                    Ok(output),
                    CoreReferenceCompletion::new(ReferenceCompletion { fence }),
                    |reason| Error::Execution(ExecutionError::AsynchronousFailure { reason }),
                ),
                Err(error) => StatefulExecution::ready(Err(error)),
            };
        }
        let prepared = (|| -> Result<_, Error> {
            check_count!("input", inputs, program.invocation().logical_input_types().len(), ProgramError);
            let reference_state_input_indices = program
                .invocation()
                .reference_states()
                .iter()
                .map(|state| state.source().flat_input_index(program.invocation().capture_count()))
                .collect::<Result<Vec<_>, _>>()?;

            // Discharge retains each reference's position but replaces its type with the referent's array type.
            // The compiled binding table restores that distinction without a signature supplied by the caller. Its
            // indices are validated in increasing order during lowering and persistent executable restoration.
            for (index, (declared, input)) in program.invocation().logical_input_types().iter().zip(&inputs).enumerate()
            {
                let expects_reference = reference_state_input_indices.binary_search(&index).is_ok();
                match (expects_reference, input) {
                    (false, Value::Array(array)) => validate_input_type(declared, &array.r#type())?,
                    (true, Value::Reference(reference)) => {
                        validate_input_type(declared, reference.r#type().referent())?;
                    }
                    _ => {
                        let actual = input.r#type();
                        let declared = if expects_reference {
                            Type::Reference(ReferenceType::new(declared.clone()))
                        } else {
                            Type::Array(declared.clone())
                        };
                        return Err(ProgramError::InvalidArgument {
                            message: format!("runtime input type `{actual}` does not match declared type `{declared}`"),
                        }
                        .into());
                    }
                }
            }

            let (captures, public_inputs) = inputs.split_at(program.invocation().capture_count().min(inputs.len()));
            validate_reference_boundary(public_inputs.iter(), captures.iter()).map_err(ProgramError::from)?;
            let mut bindings = Vec::<(ReferenceId, ArrayReference<Array>)>::with_capacity(
                program.invocation().reference_states().len(),
            );
            for &logical_input_index in &reference_state_input_indices {
                let reference = match inputs.get(logical_input_index) {
                    Some(Value::Reference(reference)) => reference.handle(),
                    Some(value) => {
                        return Err(Error::from(ProgramError::InvalidArgument {
                            message: format!(
                                "external state input {logical_input_index} must be a reference, but received `{}`",
                                value.r#type(),
                            ),
                        }));
                    }
                    None => {
                        return Err(ProgramError::InvalidInputCount {
                            expected: program.invocation().logical_input_types().len(),
                            actual: inputs.len(),
                        }
                        .into());
                    }
                };
                let executable_input_index =
                    program.invocation().boundary_mapping().input_mapping()[logical_input_index].unwrap();
                let expected_sharding = &program.invocation().executable_input_shardings()[executable_input_index];
                let declared_type = &program.invocation().logical_input_types()[logical_input_index];
                let effective_type = if declared_type.sharding().is_some() {
                    declared_type.clone()
                } else {
                    declared_type.clone().with_sharding(expected_sharding.clone())?
                };
                let actual_type = reference.r#type();
                if !effective_type.is_refined_by(actual_type.referent()) {
                    return Err(Error::from(ProgramError::InvalidArgument {
                        message: format!(
                            "external state input {logical_input_index} reference type `{}` does not refine effective \
                             compiled state type `{effective_type}`",
                            actual_type.referent(),
                        ),
                    }));
                }
                if !reference.is_storage_root() {
                    return Err(Error::from(ProgramError::InvalidArgument {
                        message: format!(
                            "external state input {logical_input_index} must be a root reference handle that uses its \
                             allocation's stored type identities",
                        ),
                    }));
                }
                bindings.push((reference.id(), reference.clone()));
            }
            // Every path in this repository that locks multiple holders acquires their guards in ascending identity
            // order. This ordering is the invariant that prevents deadlocks between overlapping stateful calls, and it
            // must be preserved while guards remain held from submission through the commit of hidden state
            // replacements below.
            bindings.sort_by_key(|(id, _)| *id);
            let guard_indices =
                bindings.iter().enumerate().map(|(index, (id, _))| (*id, index)).collect::<BTreeMap<_, _>>();

            let mut mutated_outputs = BTreeMap::new();
            for (state, &logical_input_index) in
                program.invocation().reference_states().iter().zip(&reference_state_input_indices)
            {
                let Value::Reference(reference) = &inputs[logical_input_index] else {
                    unreachable!("reference bindings were validated before holder acquisition")
                };
                let guard_index = guard_indices[&reference.handle().id()];
                if let Some(logical_output_index) = state.output_index() {
                    mutated_outputs.insert(guard_index, logical_output_index);
                }
            }
            let mut inputs = Some(inputs);

            // Snapshot retries reuse the same invocation resources. Prepare them before acquiring reference guards.
            let mut resources = Some(self.prepare_execution_resources(program)?);
            let donation_overrides =
                reference_state_input_indices.iter().map(|&index| (index, false)).collect::<Vec<_>>();

            // Each attempt derives its output assignment from its public inputs, including reference snapshots,
            // before it can be submitted.
            let mut output_assignment;
            let (
                execution,
                input_refinements,
                publication,
                replacement_transactions,
                read_only_guards,
                prepared_replacements,
            ) = 'snapshot: loop {
                let guards = bindings
                    .iter()
                    .map(|(_, reference)| Self::lock_stateful_reference(reference))
                    .collect::<Result<Vec<ReadyOrPendingReferenceGuard<'_, Array>>, Error>>()?;
                let observations =
                    guards.iter().map(ReadyOrPendingReferenceGuard::observe).collect::<Result<Vec<_>, _>>()?;
                let logical_inputs = inputs.as_ref().unwrap();
                let mut execution_inputs = logical_inputs.clone();
                for &logical_input_index in &reference_state_input_indices {
                    let Value::Reference(reference) = &logical_inputs[logical_input_index] else {
                        unreachable!("reference bindings were validated before holder acquisition")
                    };
                    let snapshot = observations[guard_indices[&reference.handle().id()]].snapshot().clone();
                    if snapshot.mesh() != program.invocation().mesh() {
                        return Err(Error::from(ProgramError::InvalidArgument {
                            message: format!(
                                "external state input {logical_input_index} reference mesh does not match the compiled \
                                 device mesh",
                            ),
                        }));
                    }
                    execution_inputs[logical_input_index] = Value::Array(snapshot);
                }
                drop(guards);

                let arrays = execution_inputs
                    .into_iter()
                    .map(ValueProjection::<ArrayType>::into_projected)
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(ProgramError::from)?;
                let prepared_execution =
                    self.prepare_compiled_execution(program, arrays, donation_overrides.as_slice())?;
                output_assignment = prepared_execution.output_assignment;

                let guards = bindings
                    .iter()
                    .map(|(_, reference)| Self::lock_stateful_reference(reference))
                    .collect::<Result<Vec<ReadyOrPendingReferenceGuard<'_, Array>>, Error>>()?;
                if !guards.iter().zip(&observations).all(|(guard, observation)| observation.is_current(guard)) {
                    continue;
                }
                let mut read_only_guards = Vec::with_capacity(bindings.len() - mutated_outputs.len());
                let mut prepared_replacements = Vec::with_capacity(mutated_outputs.len());
                let mut read_leases = Vec::new();
                for (guard_index, guard) in guards.into_iter().enumerate() {
                    if let Some(&logical_output_index) = mutated_outputs.get(&guard_index) {
                        match guard.prepare_replacement()? {
                            ReferenceReplacementPreparation::Prepared(prepared) => {
                                prepared_replacements.push((logical_output_index, prepared));
                            }
                            ReferenceReplacementPreparation::Waiting(mut leases) => read_leases.append(&mut leases),
                        }
                    } else {
                        read_only_guards.push(guard);
                    }
                }
                if !read_leases.is_empty() {
                    drop(prepared_replacements);
                    drop(read_only_guards);
                    for lease in read_leases {
                        match lease.r#await() {
                            Ok(()) | Err(_) => {
                                // A completed read lease releases its input snapshot regardless of execution outcome.
                            }
                        }
                    }
                    continue;
                }

                // Current observations still describe these snapshots. A pending observation may have become ready at
                // the same generation. Retaining its dependency, which has now completed, is harmless and keeps the
                // value, generation, and dependency of each observation coherent throughout the retry attempt.
                let dependencies =
                    observations.iter().filter_map(|observation| observation.dependency().cloned()).collect::<Vec<_>>();
                // Observation validation under the ordered guards commits this attempt. Dropping the original logical
                // inputs here releases only retry ownership, allowing ordinary inputs to remain donatable.
                drop(inputs.take());
                // Nothing has been submitted or published yet, so a failed projection simply releases the guards.
                let (execution_inputs, input_fences, input_refinements, array_output_count) =
                    prepared_execution.into_arguments()?;
                let read_only_guard_storage = RefCell::new(read_only_guards);
                let prepared_replacement_storage = RefCell::new(prepared_replacements);
                let publication: RefCell<Option<CoreReferenceCompletion>> = RefCell::new(None);
                let replacement_transactions = RefCell::new(Vec::with_capacity(mutated_outputs.len()));
                let after_submission = |fence: &ExecutionFence| {
                    let mut completions = dependencies.clone();
                    completions.push(CoreReferenceCompletion::new(ReferenceCompletion { fence: fence.clone() }));
                    #[cfg(test)]
                    if let Some(injected) = tests::take_stateful_completion_injection() {
                        completions.push(injected);
                    }
                    let completion = CoreReferenceCompletion::joined(completions);
                    for guard in read_only_guard_storage.borrow_mut().iter_mut() {
                        guard.preserve_value_until(completion.clone());
                    }
                    let mut transactions = replacement_transactions.borrow_mut();
                    for (logical_output_index, prepared) in
                        std::mem::take(&mut *prepared_replacement_storage.borrow_mut())
                    {
                        transactions.push((logical_output_index, prepared.begin(completion.clone())));
                    }
                    *publication.borrow_mut() = Some(completion);
                };
                let execution = self.execute_pjrt_buffers(
                    program,
                    execution_inputs,
                    input_fences,
                    array_output_count,
                    &mut resources,
                    after_submission,
                );
                break 'snapshot (
                    execution,
                    input_refinements,
                    publication.into_inner(),
                    replacement_transactions.into_inner(),
                    read_only_guard_storage.into_inner(),
                    prepared_replacement_storage.into_inner(),
                );
            };
            let Some(completion) = publication else {
                drop(prepared_replacements);
                drop(read_only_guards);
                return match execution {
                    Err(error) => Ok(StatefulExecution::ready(Err(error))),
                    Ok(_) => unreachable!("successful PJRT submission must publish reference state"),
                };
            };
            let execution = match execution {
                Ok(execution) => execution,
                Err(error) => {
                    let reason = error.to_string();
                    for (_, transaction) in replacement_transactions {
                        transaction.poison(reason.clone());
                    }
                    drop(read_only_guards);
                    return Ok(StatefulExecution::pending(Err(error), completion, |reason| {
                        Error::Execution(ExecutionError::AsynchronousFailure { reason })
                    }));
                }
            };
            let (executable_outputs, fence) = execution.into_parts();
            let mut executable_outputs = executable_outputs.into_iter().map(Some).collect::<Vec<_>>();
            debug_assert!(prepared_replacements.is_empty());
            let replacements = (|| -> Result<Vec<_>, Error> {
                #[cfg(test)]
                if tests::take_stateful_failure_injection(
                    tests::StatefulFailureInjection::BeforeHiddenReplacementCommit,
                ) {
                    return Err(Error::Pjrt(ryft_pjrt::Error::internal(
                        "injected failure before hidden state replacement commit".to_string(),
                    )));
                }
                let hidden_outputs = self.reconstruct_compiled_outputs(
                    program,
                    &mut executable_outputs,
                    fence.clone(),
                    program.invocation().output_count()..program.logical_output_types().len(),
                    output_assignment,
                )?;
                let mut hidden_outputs = (program.invocation().output_count()..program.logical_output_types().len())
                    .zip(hidden_outputs)
                    .collect::<BTreeMap<_, _>>();
                if replacement_transactions.len() != mutated_outputs.len() {
                    return Err(ProgramError::MalformedProgram(
                        "submitted reference replacement count does not match mutated reference count".to_string(),
                    )
                    .into());
                }
                let replacements = replacement_transactions
                    .iter()
                    .map(|(logical_output_index, _)| {
                        hidden_outputs.remove(logical_output_index).ok_or_else(|| {
                            ProgramError::MalformedProgram("hidden state output was claimed twice".to_string())
                        })
                    })
                    .collect::<Result<Vec<_>, ProgramError>>()?;
                if !hidden_outputs.is_empty() {
                    return Err(ProgramError::MalformedProgram(
                        "hidden state output was not claimed by a mutated reference".to_string(),
                    )
                    .into());
                }
                Ok(replacements)
            })();
            let replacements = match replacements {
                Ok(replacements) => replacements,
                Err(error) => {
                    let reason = error.to_string();
                    for (_, transaction) in replacement_transactions {
                        transaction.poison(reason.clone());
                    }
                    drop(read_only_guards);
                    return Ok(StatefulExecution::pending(Err(error), completion, |reason| {
                        Error::Execution(ExecutionError::AsynchronousFailure { reason })
                    }));
                }
            };
            let mut submitted_replacements = replacement_transactions.into_iter().zip(replacements);
            let mut validated_replacements = Vec::with_capacity(mutated_outputs.len());
            while let Some(((_, transaction), replacement)) = submitted_replacements.next() {
                match transaction.validate(replacement) {
                    Ok(replacement) => validated_replacements.push(replacement),
                    Err(error) => {
                        let reason = error.to_string();
                        for replacement in validated_replacements {
                            replacement.poison(reason.clone());
                        }
                        for ((_, transaction), _) in submitted_replacements {
                            transaction.poison(reason.clone());
                        }
                        drop(read_only_guards);
                        return Ok(StatefulExecution::pending(Err(error.into()), completion, |reason| {
                            Error::Execution(ExecutionError::AsynchronousFailure { reason })
                        }));
                    }
                }
            }
            let committed_replacement_guards =
                validated_replacements.into_iter().map(|replacement| replacement.commit()).collect::<Vec<_>>();
            // Mutated hidden outputs are statically shaped under the current ABI, so neither queries of logical buffer
            // shapes nor materialization of runtime extents can wait for device execution during the replacement
            // commit. Release every reference guard before public reconstruction, where dynamic outputs may require
            // either wait.
            drop(committed_replacement_guards);
            drop(read_only_guards);

            let public_result = (|| -> Result<_, Error> {
                #[cfg(test)]
                if tests::take_stateful_failure_injection(tests::StatefulFailureInjection::BeforePublicReconstruction) {
                    return Err(Error::Pjrt(ryft_pjrt::Error::internal(
                        "injected failure before public output reconstruction".to_string(),
                    )));
                }
                let public_outputs = self.reconstruct_compiled_outputs(
                    program,
                    &mut executable_outputs,
                    fence,
                    0..program.invocation().output_count(),
                    output_assignment,
                )?;
                validate_compiled_output_refinements(
                    program,
                    &input_refinements,
                    program.output_types(),
                    &public_outputs,
                )?;
                if executable_outputs.iter().any(Option::is_some) {
                    return Err(
                        ProgramError::MalformedProgram("executable returned an unclaimed output".to_string()).into()
                    );
                }
                validate_runtime_outputs(program.output_types(), &public_outputs)?;
                Ok(public_outputs.into_iter().map(Value::Array).collect())
            })();
            Ok(StatefulExecution::pending(public_result, completion, |reason| {
                Error::Execution(ExecutionError::AsynchronousFailure { reason })
            }))
        })();
        match prepared {
            Ok(execution) => execution,
            Err(error) => StatefulExecution::ready(Err(error)),
        }
    }

    /// Submits at the common executable boundary and transposes array outputs, retaining hidden effect tokens in the
    /// active scope. No scope lock is held across PJRT, which may execute callbacks inline on this thread.
    ///
    /// # Parameters
    ///
    ///   - `program`: Compiled program to execute.
    ///   - `arguments`: Executable array inputs grouped by device, to which this function appends the hidden effect
    ///     tokens of ordered programs and then the platform index of programs lowered for several platforms.
    ///   - `input_fences`: Execution fences of the inputs that are pending or failed. The fence that this function
    ///     returns and passes to `after_submission` joins them with the completion of the execution, so that the
    ///     outputs and the reference states that it produces report a failure of the producer of an input. The session
    ///     work and the effect scope track the completion of the execution alone. PJRT cannot order an execution after
    ///     these fences, so a program with effects waits for them on this thread before it is submitted, and it is
    ///     not submitted when one of them failed. An effect therefore never observes an input that failed (e.g., one
    ///     whose value comparison across processes failed), and the failure is recorded in the effect scope, so that
    ///     its barrier reports it. Programs without effects never wait for them.
    ///   - `array_output_count`: Number of executable array outputs that every device returns.
    ///   - `resources`: Prepared invocation resources. This function takes them at the PJRT handoff so the caller
    ///     can release any reference guards before dropping the resources after an earlier failure.
    ///   - `after_submission`: Callback that runs synchronously on this thread, exactly once, with the fence of the
    ///     whole execution right after PJRT accepts the submission and before the outputs are checked. It does not
    ///     run when submission fails.
    fn execute_pjrt_buffers(
        &self,
        program: &CompiledProgram,
        mut arguments: ExecutionArguments,
        input_fences: Vec<ExecutionFence>,
        array_output_count: usize,
        resources: &mut Option<ExecutionResources>,
        after_submission: impl FnOnce(&ExecutionFence),
    ) -> Result<Execution<Vec<Vec<Buffer<'static>>>>, Error> {
        ensure_effect_dispatch_is_allowed()?;
        let addressable_device_count = arguments.addressable_device_ids().len();
        let platform_index_buffers = match program.invocation().boundary_mapping().platform_index_input_index() {
            Some(_) => Some(
                program
                    .execution_metadata()
                    .platform_index_buffers
                    .as_ref()
                    .ok_or(ExecutionError::MissingPlatformIndex)?,
            ),
            None => None,
        };
        let ordered = program.invocation().boundary_mapping().has_ordered_io();
        if ordered {
            if !self.target()?.is_fully_addressable_single_process_mesh(program.invocation().mesh()) {
                return Err(ExecutionError::UnsupportedEffectDeviceAssignment.into());
            }
            // A program that is partitioned across its devices runs every `OrderedIo` effect on the first of them
            // (refer to `lower_host_callbacks_on_first_device`), so one order spans the devices. Devices that each run
            // a replica of the program provide an order only per device.
            let is_partitioned = program
                .invocation()
                .pjrt_compilation_options()
                .executable_build_options
                .as_ref()
                .is_some_and(|options| options.use_shardy_partitioner);
            if addressable_device_count > 1
                && !is_partitioned
                && !program.invocation().boundary_mapping().has_device_ordered_io()
            {
                return Err(ExecutionError::MissingDeviceOrderedEffect.into());
            }
        }
        let devices = ordered.then_some(arguments.addressable_device_ids());
        let mut work = self.reserve_work();
        let mut reservation = if program.invocation().boundary_mapping().has_effects() {
            Some(self.reserve_effects(devices)?)
        } else {
            None
        };
        if reservation.is_some()
            && !input_fences.is_empty()
            && let Err(error) = ExecutionFence::join(input_fences.iter().cloned()).block_until_ready()
        {
            let error = Error::from(error);
            let reservation = reservation.take().unwrap();
            reservation.publish(Err(Arc::from(error.to_string())), &ExecutionFence::new(Vec::new()));
            return Err(error);
        }
        if let Some(reservation) = &reservation
            && ordered
        {
            let predecessor_tokens = reservation
                .wait_for_predecessor_tokens()
                .map_err(|reason| Error::Execution(ExecutionError::AsynchronousFailure { reason }))?;
            let tokens = match predecessor_tokens {
                Some(tokens) => tokens,
                None => {
                    let client = self.client();
                    let devices = client.addressable_devices()?;
                    let process_index = client.process_index()?;
                    let mut tokens = Vec::with_capacity(addressable_device_count);
                    for &device_id in arguments.addressable_device_ids() {
                        let selected = devices
                            .iter()
                            .find(|candidate| {
                                Device::from_pjrt(*candidate).is_ok_and(|candidate| candidate.id() == device_id)
                            })
                            .ok_or(ArrayError::NonAddressableDevice { device_id, process_index })?;
                        let manager = client.host_to_device_transfer_manager(
                            vec![BufferSpecification::new(BufferType::Token, [])],
                            selected.default_memory()?,
                        )?;
                        let token = manager.retrieve_buffer(0)?;
                        // Only the initial creation of empty tokens is awaited. Predecessor token buffers can be used
                        // as pending inputs.
                        manager.transfer_data(0, Arc::new([] as [u8; 0]), 0, true)?.r#await()?;
                        tokens.push(Arc::new(token));
                    }
                    tokens
                }
            };
            arguments.push_input_buffers(tokens);
        }
        // The platform index is the last executable input, after the ordered I/O token.
        if let Some(buffers) = platform_index_buffers {
            arguments.push_input_buffers(buffers.clone());
        }
        debug_assert!(
            arguments
                .inputs_by_device()
                .iter()
                .all(|inputs| inputs.len() == program.invocation().boundary_mapping().executable_input_count())
        );
        #[cfg(test)]
        if tests::take_stateful_failure_injection(tests::StatefulFailureInjection::BeforeSubmission) {
            return Err(Error::Pjrt(ryft_pjrt::Error::internal(
                "injected failure before execution submission".to_string(),
            )));
        }
        // The custom options mark exactly the executions that carry a context, for native handlers to check.
        let (context, custom_options, retained_resources) = resources.take().unwrap().into_parts();
        // These leases stay in this stack frame on every error path. PJRT destroys the context before returning an
        // error, and if submission succeeded it first waits for every device, so the leases outlive all native use.
        let (mut device_outputs, fence) = program
            .executable()
            .execute(arguments.as_execution_device_inputs(), Vec::new(), 0, context, None, None, None, &custom_options)?
            .into_parts();
        work.track_fence(fence.clone());
        // The fence releases the context before it reports readiness, and the session releases these leases only after
        // that, so pointees of the context's user data outlive native context destruction.
        self.runtimes().retain(&fence, retained_resources);
        let joined_fence = (!input_fences.is_empty())
            .then(|| ExecutionFence::join(std::iter::once(fence.clone()).chain(input_fences)));
        // Reference publication must happen after every successful handoff, including a subsequent marshalling error.
        after_submission(joined_fence.as_ref().unwrap_or(&fence));
        let output_count = program.invocation().boundary_mapping().executable_output_count();
        debug_assert_eq!(array_output_count, program.invocation().boundary_mapping().output_array_count());
        let invalid_outputs = device_outputs
            .iter()
            .find(|outputs| outputs.outputs.len() != output_count)
            .map(|outputs| format!("expected {output_count} output(s) per device, but got {}", outputs.outputs.len()));
        let boundary_error = invalid_outputs.as_ref().map(|message| {
            let error = Error::Pjrt(ryft_pjrt::Error::invalid_argument(message.clone()));
            work.track_error(error.clone());
            error
        });
        if let Some(reservation) = reservation {
            let tokens = if let Some(message) = invalid_outputs {
                Err(Arc::from(message))
            } else if ordered {
                Ok(Some(
                    device_outputs
                        .iter_mut()
                        .map(|outputs| {
                            Arc::new(
                                outputs
                                    .outputs
                                    .remove(program.invocation().boundary_mapping().ordered_io_output_index().unwrap()),
                            )
                        })
                        .collect(),
                ))
            } else {
                Ok(None)
            };
            reservation.publish(tokens, &fence);
        }
        if let Some(error) = boundary_error {
            return Err(error);
        }

        #[cfg(test)]
        if tests::take_stateful_failure_injection(tests::StatefulFailureInjection::AfterHandoff) {
            return Err(Error::Pjrt(ryft_pjrt::Error::internal(
                "injected failure after execution handoff".to_string(),
            )));
        }
        let mut per_output_buffers =
            (0..array_output_count).map(|_| Vec::with_capacity(addressable_device_count)).collect::<Vec<_>>();
        for device_output in device_outputs {
            for (output_index, buffer) in device_output.outputs.into_iter().enumerate() {
                per_output_buffers[output_index].push(buffer);
            }
        }
        Ok(Execution::new(per_output_buffers, joined_fence.unwrap_or(fence)))
    }

    /// Returns `input`, an input of an execution that its executable has admitted, with every addressable shard stored
    /// in `layout`, and with the type, the placement (including the splits along auto mesh axes and the contributions
    /// along unreduced axes, which its type may not record), the commitment, and the [locally assigned
    /// devices](Array::is_locally_assigned) of `input`. This is the one storage conversion of input preparation. It
    /// converts each mismatching shard on the device of that shard, or through host memory in the background, and
    /// keeps the others, so that preparation never waits for the producer of a shard, and the result joins the
    /// execution fence of `input` with the completion of every conversion. It never goes through an operation with an
    /// admission of its own (e.g., a whole-array cast through `Session::bind`), which could reject or alter what the
    /// admission of the executable accepted (e.g., a pending sum over an auto mesh axis that an input sharding override
    /// states), because a conversion of storage changes none of the logical facts of the input.
    fn convert_input_storage(&self, input: Array, layout: &Layout) -> Result<Array, Error> {
        let (committed, locally_assigned) = (input.is_committed(), input.is_locally_assigned());
        // A placement onto the mesh and the sharding of an array only places its storage (refer to
        // `Array::place_within_client`), so it consults neither the reduction state nor the variation of the array.
        let target = Placement::new(input.mesh().clone(), input.sharding().clone())?.with_layout(layout.clone());
        Ok(input
            .place_within_client(self, &target, false)?
            .with_committed(committed)
            .with_locally_assigned(locally_assigned))
    }

    /// Places `inputs` on `mesh` according to `expected_shardings` at the call boundary. Inputs that already match skip
    /// the placement entirely, and the implicit placement is the cold path. An input matches only if it is also on
    /// `mesh`, because the same sharding assigns its shards to other devices on another device mesh (e.g., one that
    /// lists the same devices in another order). An executable reads the buffer of every device of this process, so a
    /// matching input that lacks some of them receives a copy of a local replica of the same contribution for each
    /// (refer to [`Array::can_fill_missing_local_buffers`] and [`Array::with_filled_local_buffers`]), also with a pending
    /// reduction or with manual variation, and a placement serves the missing buffers of the other inputs. A matching
    /// input with a missing contribution that no local replica holds is passed as it is and keeps the error of the
    /// executable.
    fn reshard_inputs_if_needed(
        &self,
        mesh: &DeviceMesh,
        expected_shardings: &[Sharding],
        inputs: Vec<Array>,
    ) -> Result<Vec<Array>, Error> {
        let process_index = self.client().process_index()?;
        let matches = |array: &Array, expected: &Sharding| array.sharding() == expected && array.mesh() == mesh;
        let ready = |array: &Array, expected: &Sharding| {
            matches(array, expected) && !array.can_fill_missing_local_buffers(process_index)
        };
        if inputs.iter().zip(expected_shardings).all(|(array, expected)| ready(array, expected)) {
            return Ok(inputs);
        }
        inputs
            .into_iter()
            .zip(expected_shardings)
            .map(|(array, expected)| {
                if !matches(&array, expected) {
                    return array.reshard_on_devices(self, mesh, expected, false);
                }
                if !array.can_fill_missing_local_buffers(process_index) {
                    return Ok(array);
                }
                Ok(array.with_filled_local_buffers()?.unwrap_or(array))
            })
            .collect()
    }

    /// Places `input` on `mesh` according to `expected_sharding`, unless it already matches both (refer to
    /// `Self::reshard_inputs_if_needed`).
    pub(crate) fn reshard_input_if_needed(
        &self,
        mesh: &DeviceMesh,
        expected_sharding: &Sharding,
        input: Array,
    ) -> Result<Array, Error> {
        Ok(self
            .reshard_inputs_if_needed(mesh, std::slice::from_ref(expected_sharding), vec![input])?
            .pop()
            .unwrap())
    }

    /// Pads bounded-dynamic inputs to static executable storage and appends their logical extents. An executable
    /// compiled for bounded dynamic shapes takes every such input with its static bound shape, followed by a scalar
    /// input for each logical extent, and this function produces those executable inputs in that order. Each extent
    /// scalar is uploaded replicated over `mesh`, on which the executable receives it, and not on the devices of its
    /// input. An input of the zero data type is not placed before this point, and its devices may be ones that each
    /// process chose on its own, which an explicit upload would then name as if every process knew them.
    ///
    /// Every bounded input takes one of four paths:
    ///
    ///   - An input whose actual shape equals its bound is passed through as it is.
    ///   - A smaller input whose storage at its bound is at most the limit of this session (refer to
    ///     [`SessionBuilder::host_padding_byte_limit`](crate::SessionBuilder::host_padding_byte_limit)) is padded on
    ///     the host with zeros after its last element along every axis. Its bytes are read back and uploaded at the
    ///     bound in the background (refer to [`Array::from_host_buffer_in_background`]), with the mesh, the sharding,
    ///     the memory, and the layout of the input. Nothing is compiled, so the many shapes that such an input can
    ///     take below one bound (e.g., the token indices of a function with bucketed input extents) cost no program
    ///     each.
    ///   - Any other smaller input is padded on its devices in the same way, by applying [`Pad`] to it through this
    ///     session. That is an input with more storage at its bound, an input of a plugin that hands out no buffers
    ///     for background uploads, and an input whose value one host array cannot hold (refer to
    ///     [`Array::validate_host_readback`]). The padding is an ordinary eager operation, so its compiled program is
    ///     cached by the session per input type and padding amounts, and no data moves through the host.
    ///   - A zero-space input below its bound is passed through as well, because
    ///     [`Self::materialize_zero_space_carriers`] synthesizes its carrier with the bound shape directly.
    ///
    /// A padded array is owned by the returned inputs alone. Nothing is retained on the source array, so the copy
    /// with the bound shape is released as soon as the execution that consumes it lets go of it.
    ///
    /// The padded arrays may still be pending when this function returns. The executable that takes them as inputs
    /// waits for them, and a failure of the padding, or of an input that is padded on the host, surfaces as a failure
    /// of that execution.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::InvalidArgument`] if a bounded input has no static bound shape or no static runtime
    /// shape, exceeds its bound, has shards in other processes while it is below its bound, or has an extent that does
    /// not fit in an `i32`. Errors of starting a padding on the host, of the padding operation, and of the uploads of
    /// the scalars are returned unchanged.
    fn materialize_bounded_dynamic_inputs(
        &self,
        mesh: &DeviceMesh,
        boundary_mapping: &MlirProgramBoundaryMapping,
        declared_types: &[ArrayType],
        actual_types: &[ArrayType],
        inputs: Vec<Array>,
    ) -> Result<Vec<Array>, Error> {
        assert_eq!(declared_types.len(), inputs.len());
        assert_eq!(actual_types.len(), inputs.len());
        let executable_input_types = boundary_mapping.executable_input_types(declared_types)?;
        let mut executable_inputs = boundary_mapping.select_input_entries(inputs.as_slice())?;
        for logical_input_index in 0..inputs.len() {
            if !boundary_mapping
                .input_dimensions()
                .iter()
                .any(|input_dimension| input_dimension.logical_input_index() == logical_input_index)
            {
                continue;
            }
            let executable_input_index = boundary_mapping.input_mapping()[logical_input_index].unwrap();
            let physical_type = &executable_input_types[executable_input_index];
            let physical_shape = physical_type.static_shape().ok_or_else(|| ProgramError::InvalidArgument {
                message: format!("bounded-dynamic executable input {logical_input_index} has no static upper shape"),
            })?;
            let actual_shape =
                actual_types[logical_input_index].static_shape().ok_or_else(|| ProgramError::InvalidArgument {
                    message: format!("runtime executable input {logical_input_index} must have a static shape"),
                })?;

            // A zero-space input below its bound carries no payload to pad. The zero-space carrier materialization
            // that follows this boundary synthesizes its all-false predicate with the bound shape directly instead.
            if actual_shape == physical_shape || physical_type.data_type().is_zero() {
                continue;
            }

            let input = &inputs[logical_input_index];
            if !input.shards().iter().all(ArrayShard::is_addressable) {
                // Padding below runs on the devices of this process alone. Reject an input with a shard in another
                // process explicitly instead of failing deep inside the execution of the padding.
                return Err(ProgramError::InvalidArgument {
                    message: format!(
                        "bounded-dynamic executable input {logical_input_index} is below its bound but has \
                         non-addressable shards, so it cannot be padded on this process",
                    ),
                }
                .into());
            }
            // Padding is an eager operation that would admit the input again and combine its pending reduction with
            // that of the padding value, so an input with a pending reduction must arrive at its bound (refer to the
            // register entry "A bounded-dynamic input with a pending reduction arrives at its bound"). The rule
            // reads only global facts of the input, so every process rejects it alike, before it is padded.
            if !input.sharding().unreduced_axes().is_empty() {
                return Err(ProgramError::InvalidArgument {
                    message: format!(
                        "bounded-dynamic executable input {logical_input_index} has runtime shape {:?} below its bound \
                         {:?} and reaches padding with a pending reduction along the mesh axes {:?} (its own or one \
                         that the input sharding of the function introduces), which padding does not support; pass \
                         it at its bound, or complete its reduction and declare the input without one",
                        actual_shape.as_slice(),
                        physical_shape.as_slice(),
                        input.sharding().unreduced_axes(),
                    ),
                }
                .into());
            }

            // The elements stay at the origin, so all padding follows the last element along every axis.
            let actual_extents = actual_shape.as_slice();
            let bound_extents = physical_shape.as_slice();
            let padding = (actual_extents.len() == bound_extents.len())
                .then(|| {
                    actual_extents
                        .iter()
                        .zip(bound_extents)
                        .map(|(actual, bound)| {
                            bound.checked_sub(*actual).and_then(|padding| i64::try_from(padding).ok())
                        })
                        .collect::<Option<Vec<_>>>()
                })
                .flatten()
                .ok_or_else(|| ProgramError::InvalidArgument {
                    message: format!(
                        "cannot pad runtime shape `{actual_extents:?}` into bounded physical shape `{bound_extents:?}`",
                    ),
                })?;

            // An input with little storage at its bound is padded on the host, which compiles nothing. Its bytes are
            // read back and uploaded at the bound in the background, so this function does not wait for the input.
            // The padded array keeps the mesh, the sharding, the memory, and the declared layout of the input. A
            // plugin without host to device transfer managers hands out no target buffers, and an input whose value
            // one host array cannot hold cannot be read back, so both are padded on their devices below instead.
            let data_type = input.data_type();
            let input_type = input.r#type();
            let element_size = data_type.size_in_bytes()?;
            let bound_byte_count =
                bound_extents.iter().try_fold(element_size, |count, extent| count.checked_mul(*extent));
            if bound_byte_count.is_some_and(|count| count <= self.host_padding_byte_limit())
                && input.validate_host_readback().is_ok()
            {
                let source = input.clone();
                let (actual_extents, bound_extents) = (actual_extents.to_vec(), bound_extents.to_vec());
                let padded = Array::from_host_buffer_in_background(
                    self,
                    input_type.as_ref().clone().with_shape(physical_shape.clone()),
                    input.mesh().clone(),
                    input.sharding().clone(),
                    input.host_readback_fence()?,
                    move || {
                        let bytes = source.copy_to_host_bytes()?;
                        Ok(pad_row_major_bytes(&bytes, element_size, &actual_extents, &bound_extents))
                    },
                    Error::into_pjrt_error,
                )?;
                if let Some(padded) = padded {
                    executable_inputs[executable_input_index] = padded;
                    continue;
                }
            }

            // The padding value lives in the memory of the input, as `Pad` requires, a scalar has no layout, and it
            // carries the completed reductions and the manual variation that the type of the input records, which
            // `Pad` requires of it.
            let rank = padding.len();
            let mut zero_sharding = Sharding::replicated(input.sharding().mesh().clone(), 0);
            if let Some(input_sharding) = input_type.sharding() {
                zero_sharding = zero_sharding
                    .with_reduced_axes(input_sharding.reduced_axes().iter().cloned())?
                    .with_varying_manual_axes(input_sharding.varying_manual_axes().iter().cloned())?;
            }
            let zero_type =
                ArrayType::scalar(data_type).with_memory(input_type.memory()).with_sharding(zero_sharding)?;
            let zero_bytes = vec![0u8; element_size];
            let zero = Array::from_host_buffer(self, zero_type, input.mesh().clone(), None, zero_bytes)?;

            // The operation runs in this session, which executes the program and is not necessarily the session of
            // the input.
            let input = input.clone().with_session(self)?;
            executable_inputs[executable_input_index] =
                input.pad(&zero, vec![0i64; rank].as_slice(), padding.as_slice(), vec![0usize; rank].as_slice())?;
        }

        for input_dimension in boundary_mapping.input_dimensions() {
            let extent = actual_types[input_dimension.logical_input_index()].shape().dimensions()
                [input_dimension.axis()]
            .value()
            .unwrap();
            let extent = i32::try_from(extent).map_err(|_| ProgramError::InvalidArgument {
                message: format!("runtime dimension extent {extent} does not fit in a StableHLO `i32` scalar"),
            })?;

            // The scalar is uploaded for this call alone and replicated over the receiving mesh.
            let extent_type =
                ArrayType::scalar(DataType::I32).with_sharding(Sharding::replicated(mesh.logical_mesh().clone(), 0))?;
            let extent_scalar = Array::from_host_buffer(self, extent_type, mesh.clone(), None, extent.to_ne_bytes())?;
            executable_inputs.push(extent_scalar);
        }
        assert_eq!(executable_inputs.len(), boundary_mapping.input_array_count());
        Ok(executable_inputs)
    }

    /// Materializes private carriers of false predicates for inputs of the zero data type that remain in the
    /// executable signature, currently because their declared type contains dynamic dimensions. Static inputs of the
    /// zero data type are erased before this point and never allocate a carrier.
    ///
    /// Each carrier is allocated at the *physical* type of the input (i.e., its type padded to its bounds) from
    /// `executable_input_types`, not at the runtime type of the value. The compiled module declares the `i1` argument
    /// at the bounds and the hidden extent scalar transports the logical size, so an input of the zero data type that
    /// is smaller than its bounds must still hand PJRT a buffer of the bounded shape. Each carrier is built on `mesh`,
    /// on which the executable receives it, and not on the devices of the input, which may be elsewhere because an
    /// input of the zero data type is not placed before this point. The carrier is built only after the input
    /// completes.
    fn materialize_zero_space_carriers(
        &self,
        mesh: &DeviceMesh,
        executable_input_types: &[ArrayType],
        inputs: Vec<Array>,
    ) -> Result<Vec<Array>, Error> {
        assert_eq!(executable_input_types.len(), inputs.len());
        executable_input_types
            .iter()
            .zip(inputs)
            .map(|(physical_type, input)| {
                if !physical_type.data_type().is_zero() {
                    return Ok(input);
                }
                input.block_until_ready()?;
                let carrier_type = physical_type.clone().with_data_type(DataType::Boolean);
                let element_count = carrier_type.element_count()?.unwrap();
                Array::from_host_buffer(self, carrier_type, mesh.clone(), None, vec![0u8; element_count])
            })
            .collect()
    }

    /// Reconstructs selected logical outputs from one submitted execution's output buffers. The outputs are
    /// [committed](Array::is_committed) when the assignment records a committed public input. The arrays that the
    /// program captures never commit them. The outputs that `ProgramInvocationMetadata::committed_outputs` flags
    /// (e.g., the public outputs of a program that requests a placement explicitly or of a function compiled for a
    /// named mesh, or all of them when the program runs on more
    /// than one device, refer to `commits_public_outputs`) are committed in either case, which both the plain and the
    /// stateful execution paths rely on. Public outputs also retain whether the executable's devices were chosen by
    /// this process. Eager operations and compiled reshards set these properties for their own outputs.
    fn reconstruct_compiled_outputs(
        &self,
        program: &CompiledProgram,
        executable_outputs: &mut [Option<Vec<Buffer<'static>>>],
        fence: ExecutionFence,
        logical_indices: impl IntoIterator<Item = usize>,
        assignment: OutputAssignment,
    ) -> Result<Vec<Array>, Error> {
        let invocation = program.invocation();
        let committed =
            |logical_index: usize| assignment.committed || invocation.logical_committed_outputs()[logical_index];
        let locally_assigned =
            |logical_index| assignment.locally_assigned && logical_index < program.output_types().len();
        // Programs with only static outputs build each output directly from its metadata, without querying the returned
        // buffers or re-deriving their placement.
        if let Some(logical_output_metadata) = &program.execution_metadata().logical_output_metadata {
            return logical_indices
                .into_iter()
                .map(|logical_index| {
                    let buffers = match invocation.boundary_mapping().output_mapping()[logical_index] {
                        Some(executable_index) => {
                            executable_outputs.get_mut(executable_index).and_then(Option::take).ok_or_else(|| {
                                ProgramError::MalformedProgram(format!(
                                    "executable output {executable_index} for logical output {logical_index} is \
                                     missing or was claimed twice",
                                ))
                            })?
                        }
                        None => Vec::new(),
                    };
                    let output = Array::from_execution_output(
                        self,
                        &logical_output_metadata[logical_index],
                        buffers,
                        fence.clone(),
                    );
                    Ok(output
                        .with_committed(committed(logical_index))
                        .with_locally_assigned(locally_assigned(logical_index)))
                })
                .collect();
        }
        let logical_indices = logical_indices.into_iter().collect::<Vec<_>>();
        let scalar_type = ArrayType::scalar(DataType::I64).replicated(invocation.mesh())?;
        let mut output_extents = BTreeMap::new();
        for output_dimension in program
            .invocation()
            .boundary_mapping()
            .output_dimensions()
            .iter()
            .filter(|dimension| logical_indices.contains(&dimension.logical_output_index()))
        {
            let executable_output_index = output_dimension.executable_output_index();
            let executable_output =
                executable_outputs.get_mut(executable_output_index).and_then(Option::take).ok_or_else(|| {
                    ProgramError::MalformedProgram(format!(
                        "executable output {executable_output_index} for runtime extent of output {} axis {} is \
                         missing or was claimed twice",
                        output_dimension.logical_output_index(),
                        output_dimension.axis(),
                    ))
                })?;
            let scalar = Array::from_canonical_addressable_buffers(
                self,
                scalar_type.clone(),
                None,
                invocation.mesh().clone(),
                executable_output,
            )?
            .with_execution_fence(fence.clone());
            let bytes = scalar.copy_to_host_bytes()?;
            let extent = bytes
                .get(..size_of::<i64>())
                .map(|bytes| i64::from_ne_bytes(bytes.try_into().unwrap()))
                .and_then(|extent| usize::try_from(extent).ok())
                .ok_or_else(|| ProgramError::InvalidArgument {
                    message: format!(
                        "runtime extent for output {} axis {} is negative, missing, or exceeds `usize`",
                        output_dimension.logical_output_index(),
                        output_dimension.axis(),
                    ),
                })?;
            output_extents.insert((output_dimension.logical_output_index(), output_dimension.axis()), extent);
        }

        logical_indices
            .into_iter()
            .map(|logical_index| {
                let output_type = &program.logical_output_types()[logical_index];
                match invocation.boundary_mapping().output_mapping()[logical_index] {
                    Some(executable_index) => {
                        let dimensions = output_type
                            .shape()
                            .dimensions()
                            .iter()
                            .enumerate()
                            .map(|(axis, dimension)| {
                                dimension
                                    .value()
                                    .or_else(|| output_extents.get(&(logical_index, axis)).copied())
                                    .map_or_else(
                                        || {
                                            Err(ProgramError::MalformedProgram(format!(
                                                "executable omitted runtime extent for output {logical_index} \
                                                 axis {axis}",
                                            )))
                                        },
                                        |extent| Ok(Dimension::Static(extent)),
                                    )
                            })
                            .collect::<Result<Vec<_>, _>>()?;
                        let output_type = output_type.clone().with_shape(Shape::new(dimensions));
                        Ok(Array::from_canonical_addressable_buffers(
                            self,
                            output_type,
                            Some(invocation.logical_output_shardings()[logical_index].clone()),
                            invocation.mesh().clone(),
                            executable_outputs.get_mut(executable_index).and_then(Option::take).ok_or_else(|| {
                                ProgramError::MalformedProgram(format!(
                                    "executable output {executable_index} for logical output {logical_index} is \
                                     missing or was claimed twice",
                                ))
                            })?,
                        )?
                        .with_execution_fence(fence.clone())
                        .with_committed(committed(logical_index))
                        .with_locally_assigned(locally_assigned(logical_index)))
                    }
                    None => Ok(Array::zero(
                        self,
                        output_type.clone(),
                        Some(invocation.logical_output_shardings()[logical_index].clone()),
                        invocation.mesh().clone(),
                    )?
                    .with_execution_fence(fence.clone())
                    .with_committed(committed(logical_index))
                    .with_locally_assigned(locally_assigned(logical_index))),
                }
            })
            .collect()
    }
}

impl StatefulCompilationDomain for Session {
    fn execute_statefully(
        &self,
        program: &CompiledProgram,
        inputs: Vec<Value>,
    ) -> StatefulExecution<Vec<Value>, Self::Error> {
        self.execute_stateful_async(program, inputs)
    }
}

/// Returns the device IDs of `assignment` ordered by replica first and by computation partition second.
pub(super) fn flatten_device_assignment(assignment: &ryft_pjrt::DeviceAssignment) -> Result<Vec<u64>, Error> {
    let mut devices = Vec::with_capacity(assignment.replica_count() * assignment.computation_count());
    for replica in 0..assignment.replica_count() {
        for partition in 0..assignment.computation_count() {
            devices.push(assignment.device_id(replica, partition)? as u64);
        }
    }
    Ok(devices)
}

/// Checks that every array among `inputs`, whose first `capture_count` positions are captures, belongs to the PJRT
/// client of `session`, where [`None`] marks an input that is not an array. The buffers of an array of another client
/// must never reach PJRT, and nothing else tells them apart, because two clients can number their devices alike, so
/// that the mesh, the sharding, and the layout of such an array can match those that a call expects. This is the client
/// admission of every call boundary: of an execution and of an eager call, so that they reject such an array alike.
pub(crate) fn validate_input_clients<'a>(
    session: &Session,
    inputs: impl IntoIterator<Item = Option<&'a Array>>,
    capture_count: usize,
) -> Result<(), ExecutionError> {
    let foreign = |input: Option<&Array>| input.is_some_and(|input| !std::ptr::eq(input.client(), session.client()));
    match inputs.into_iter().position(foreign) {
        Some(index) if index < capture_count => Err(ExecutionError::CaptureClientMismatch { index }),
        Some(index) => Err(ExecutionError::InputClientMismatch { index: index - capture_count }),
        None => Ok(()),
    }
}

/// Checks the commitment of a public input against the physical devices of a fixed call boundary.
/// The order identifies the device assigned to each partition. Logical mesh names and shardings can differ.
pub(crate) fn validate_committed_input_devices(
    input: &Array,
    index: usize,
    mesh: &DeviceMesh,
) -> Result<(), ExecutionError> {
    if input.is_committed() && input.mesh().devices() != mesh.devices() {
        return Err(ExecutionError::CommittedInputDeviceMismatch {
            index,
            actual: input.mesh().devices().iter().map(Device::id).collect(),
            expected: mesh.devices().iter().map(Device::id).collect(),
        });
    }
    Ok(())
}

/// Validates that `input`, the input at `index` of an execution whose first `capture_count` inputs are captures, can
/// enter the executable at the `expected` sharding of its executable input. A reshard moves shards but never completes
/// a pending reduction, so the unreduced axes of the runtime sharding of `input` and their kind must be those of
/// `expected`. Types record a pending reduction over explicit and manual mesh axes, and input validation compares it
/// (refer to [`validate_input_type`]). They omit one over auto mesh axes (refer to [`ArrayType::with_sharding`]), so an
/// executable that was compiled for the type of such an input expects it reduced, and nothing could carry the reduction
/// across its boundary. Such an input is rejected with [`ExecutionError::UnreducedAutoAxisInput`] or
/// [`ExecutionError::UnreducedAutoAxisCapture`] instead. An input without a pending reduction, which is the common
/// case, costs one branch. Compilation applies the same rule to every array that a function captures, through
/// [`validate_capture_reduction`].
pub(crate) fn validate_input_reduction(
    input: &Array,
    expected: &Sharding,
    index: usize,
    capture_count: usize,
) -> Result<(), ExecutionError> {
    validate_reduction(input.sharding(), expected, index, capture_count)
}

/// Validates that an array that a function captures (i.e., an explicit capture or the array of a session constant),
/// whose runtime array is placed as `sharding`, can enter the executable of that function as its input at `index`,
/// whose first `capture_count` inputs are captures, by the rule of [`validate_input_reduction`]. The executable
/// receives a capture as it receives a public input without an input sharding override, which drops a pending reduction
/// over auto mesh axes (refer to [`Sharding::without_auto_reduction_axes`]), so such a capture is
/// rejected with [`ExecutionError::UnreducedAutoAxisCapture`], whatever the mesh of the function. Compilation applies
/// it before it places a capture on the mesh of the function, because that placement would otherwise complete the
/// reduction silently, as an execution never does for a public input.
pub(crate) fn validate_capture_reduction(
    sharding: &Sharding,
    expected: &Sharding,
    index: usize,
    capture_count: usize,
) -> Result<(), ExecutionError> {
    validate_reduction(sharding, expected, index, capture_count)
}

/// Shared rule of [`validate_input_reduction`] and [`validate_capture_reduction`] for an input whose runtime array is
/// placed as `sharding`.
fn validate_reduction(
    sharding: &Sharding,
    expected: &Sharding,
    index: usize,
    capture_count: usize,
) -> Result<(), ExecutionError> {
    if sharding.unreduced_axes().is_empty() {
        return Ok(());
    }
    let same_axes = sharding.unreduced_axes() == expected.unreduced_axes();
    if same_axes && sharding.unreduced_kind() == expected.unreduced_kind() {
        return Ok(());
    }
    let axes = sharding.unreduced_axes().iter().cloned().collect();
    Err(if index < capture_count {
        ExecutionError::UnreducedAutoAxisCapture { index, axes }
    } else {
        ExecutionError::UnreducedAutoAxisInput { index: index - capture_count, axes }
    })
}

/// Validates runtime refinement of a declared logical input type, excluding the placement that a sharding describes,
/// because an execution reshards its inputs as its executable expects. A reshard cannot change a pending reduction
/// (i.e., the unreduced axes of a sharding and their kind), so the two types must agree on it. This is the rule by
/// which an executable accepts its inputs. The type rule of a `call` accepts the inputs of a call by a stricter
/// rule, because a call does not reshard its inputs (refer to `CallOperation::validate_input_types`).
pub(crate) fn validate_input_type(declared: &ArrayType, actual: &ArrayType) -> Result<(), Error> {
    // Calls of a specialization ordinarily pass inputs of exactly its declared types, which refine them trivially.
    if declared == actual {
        return Ok(());
    }
    fn pending_reduction(r#type: &ArrayType) -> Option<(&BTreeSet<String>, UnreducedKind)> {
        r#type
            .sharding()
            .filter(|sharding| !sharding.unreduced_axes().is_empty())
            .map(|sharding| (sharding.unreduced_axes(), sharding.unreduced_kind()))
    }
    let declared_without_sharding = declared.clone().with_sharding(None)?;
    let actual_without_sharding = actual.clone().with_sharding(None)?;
    if pending_reduction(declared) == pending_reduction(actual)
        && declared_without_sharding.is_refined_by(&actual_without_sharding)
    {
        Ok(())
    } else {
        Err(ProgramError::InvalidArgument {
            message: format!("runtime input type `{actual}` does not refine declared type `{declared}`"),
        }
        .into())
    }
}

/// Validates output arity and refinement of the declared logical output types, including sharding.
pub(crate) fn validate_runtime_outputs(declared: &[ArrayType], outputs: &[Array]) -> Result<(), Error> {
    if declared.len() != outputs.len() {
        return Err(ProgramError::InvalidOutputCount { expected: declared.len(), actual: outputs.len() }.into());
    }
    for (declared, actual) in declared.iter().zip(outputs.iter().map(Typed::r#type)) {
        if declared != actual.as_ref() && !declared.is_refined_by(actual.as_ref()) {
            return Err(ProgramError::InvalidArgument {
                message: format!("runtime output type `{actual}` does not refine declared type `{declared}`"),
            }
            .into());
        }
    }
    Ok(())
}

/// Completion adapter for one submitted PJRT execution that implements the backend neutral
/// [`ReferenceCompletionBackend`].
struct ReferenceCompletion {
    /// Fence of the whole execution, which joins every addressable device event.
    fence: ExecutionFence,
}

impl ReferenceCompletionBackend for ReferenceCompletion {
    fn r#await(&self) -> Result<(), Arc<str>> {
        self.fence.block_until_ready().map_err(|error| Arc::from(error.to_string()))
    }

    fn is_ready(&self) -> Result<bool, Arc<str>> {
        self.fence.is_ready().map_err(|error| Arc::from(error.to_string()))
    }
}

/// Assignment of a prepared invocation's output devices.
#[derive(Copy, Clone)]
struct OutputAssignment {
    /// Whether a public input is committed, which commits every output of the execution.
    committed: bool,

    /// Whether this process chose the devices of this invocation independently.
    locally_assigned: bool,
}

/// Fully materialized executable inputs and logical refinements prepared before PJRT submission.
struct PreparedExecution {
    /// Fully materialized arrays in executable input order.
    inputs: Vec<Array>,

    /// Addressable devices in executable order.
    addressable_device_ids: Arc<[DeviceId]>,

    /// Effective donation request for every executable input.
    donation_flags: Vec<bool>,

    /// Runtime refinements established from the unmaterialized logical inputs.
    input_refinements: <ArrayType as CoreType>::Refinements,

    /// Number of array outputs expected from every addressable device.
    array_output_count: usize,

    /// Placement derived from logical inputs before preparing their buffers.
    output_assignment: OutputAssignment,
}

impl PreparedExecution {
    /// Consumes the materialized arrays into PJRT arguments grouped by device, and returns them together with the
    /// execution fences of those arrays (i.e., of the public inputs and the captures) that are pending or failed, the
    /// input refinements, and the array output count.
    ///
    /// An execution fence of an input can carry the failure of work that no buffer of the input depends on (e.g., of a
    /// storage conversion or of an effect of its producer), which PJRT therefore cannot order the execution after, so
    /// the fence of the outputs of the execution joins these fences (refer to `Session::execute_pjrt_buffers`). Fences
    /// that completed successfully carry nothing, and an input without a fence (e.g., a host upload) costs only that
    /// check.
    fn into_arguments(
        self,
    ) -> Result<(ExecutionArguments, Vec<ExecutionFence>, <ArrayType as CoreType>::Refinements, usize), Error> {
        let input_fences = self
            .inputs
            .iter()
            .filter_map(Array::execution_fence)
            .filter(|fence| !matches!(fence.is_ready(), Ok(true)))
            .cloned()
            .collect();
        let arguments = ExecutionArguments::from_arrays_with_donation(
            self.inputs,
            self.addressable_device_ids,
            self.donation_flags.as_slice(),
        )?;
        Ok((arguments, input_fences, self.input_refinements, self.array_output_count))
    }
}

/// Validates reconstructed logical outputs against the runtime input refinements.
fn validate_compiled_output_refinements(
    program: &CompiledProgram,
    input_refinements: &<ArrayType as CoreType>::Refinements,
    declared_output_types: &[ArrayType],
    outputs: &[Array],
) -> Result<(), Error> {
    let mut closed_identities = Vec::new();
    for (_, identity) in program
        .invocation()
        .logical_input_types()
        .iter()
        .chain(program.logical_output_types().iter())
        .flat_map(CoreType::identities)
    {
        if !closed_identities.contains(identity) {
            closed_identities.push(identity.clone());
        }
    }
    input_refinements
        .validate_refinement(
            declared_output_types.iter(),
            outputs.iter().map(|output| output.r#type().into_owned()),
            closed_identities.as_slice(),
        )
        .map_err(ProgramError::from)
        .map_err(Into::into)
}

/// Returns the dense row-major bytes of an array with the extents `bound` that holds the array with the extents
/// `actual` and the dense row-major `bytes` at its origin and zeros everywhere else. Every extent of `actual` must be
/// at most the extent of `bound` along the same axis, and `element_size` is the size of one element in bytes.
fn pad_row_major_bytes(bytes: &[u8], element_size: usize, actual: &[usize], bound: &[usize]) -> Vec<u8> {
    let mut padded = vec![0u8; bound.iter().product::<usize>() * element_size];
    if bytes.is_empty() {
        return padded;
    }

    // The elements along the axes that follow the last padded axis are contiguous in both arrays, so they are
    // copied together with the elements along that axis.
    let Some(last_padded_axis) = actual.iter().zip(bound).rposition(|(actual, bound)| actual != bound) else {
        padded.copy_from_slice(bytes);
        return padded;
    };
    let run = actual[last_padded_axis..].iter().product::<usize>() * element_size;
    let strides = (0..last_padded_axis)
        .map(|axis| bound[axis + 1..].iter().product::<usize>() * element_size)
        .collect::<Vec<_>>();
    let mut index = vec![0usize; last_padded_axis];
    for source in bytes.chunks_exact(run) {
        let offset = index.iter().zip(&strides).map(|(index, stride)| index * stride).sum::<usize>();
        padded[offset..offset + run].copy_from_slice(source);
        for axis in (0..last_padded_axis).rev() {
            index[axis] += 1;
            if index[axis] < actual[axis] {
                break;
            }
            index[axis] = 0;
        }
    }
    padded
}

#[cfg(test)]
mod tests {
    use std::cell::{Cell, RefCell};
    use std::collections::HashMap;
    use std::sync::{Arc, Barrier, Condvar, Mutex, mpsc};
    use std::time::Duration;

    use pretty_assertions::assert_eq;
    use ryft_core::{
        Add, ArrayReferenceTransform, ArrayReferenceTransformIndex, ArrayType, CastOperation, CompilationCacheDomain,
        CompiledFunction, ConstrainSharding, Context, ConvertElementTypeOperation, DataType, Device, DeviceMesh,
        Dimension, DimensionBounds, DimensionFromScalarOperation, DimensionValue, DimensionVariable,
        DynamicBroadcastOperation, DynamicSliceOperation, EffectClass, Error as CoreError, FlatProgram, LogicalMesh,
        LoweredFunction, Memory, MeshAxis, MeshAxisType, Place, Placeholder, Placement, Print, PrintOperation,
        ProgramBuilder, ReduceOperation, ReductionKind, ReferenceAddUpdate, ReferenceAddUpdateOperation,
        ReferenceError, ReferenceRead, ReferenceReadOperation, ReferenceType, Shape, ShardMapBoundary, Sharding,
        ShardingDimension, ShardingError, Sin, StagedFunction, StaticShape, TiledLayout, Typed,
    };
    use ryft_mlir::{Block, Context as MlirContext};
    use ryft_pjrt::protos::Shape as ShapeProto;
    use ryft_pjrt::{BufferType, Client, ClientOptions, CpuClientOptions, Program};

    use crate::execution::ExecutionArguments;
    use crate::lowering::sharding::{LogicalMeshExtension, OpenDimensions, ShardingExtension};
    use crate::lowering::tests::static_sharded_array_type;
    use crate::sessions::tests::{
        boolean_vector, domain_mesh, f32_scalar, f32_vector, program_array, read_first_shard, read_sharded_f32_array,
        replicated_scalar_type, replicated_vector_type, two_device_mesh,
    };
    use crate::tests::{
        cpu_client, execution_client, other_cpu_client, session_with_print_capture, test_compilation_options,
        values_from_bytes, values_to_bytes,
    };
    use crate::{
        Array, ArrayCompilationTracer, CompilationOptions, Constant, Error, ExecutionError, Operation,
        PRINT_CUSTOM_CALL_TARGET, Platform, Reference, RetainedArray, RuntimeError, RuntimeExtension,
        RuntimeExtensions, RuntimeProvider, Session, StatefulCompiledFunction, Type, Value, compile_statefully, stage,
    };

    use super::*;

    /// Deterministic failure point of stateful execution, used by regression tests of its transaction protocol.
    #[derive(Copy, Clone, Debug, PartialEq, Eq)]
    pub(super) enum StatefulFailureInjection {
        /// Fails immediately before PJRT submission, after input preparation but before publication.
        BeforeSubmission,

        /// Fails after mutable inputs cross the execution handoff boundary.
        AfterHandoff,

        /// Fails after state publication but before the hidden replacements of final states are reconstructed and
        /// committed.
        BeforeHiddenReplacementCommit,

        /// Fails after the hidden replacements of final states are committed but before public outputs are
        /// reconstructed.
        BeforePublicReconstruction,
    }

    thread_local! {
        /// One-shot failure injection scoped to the invoking test thread.
        static STATEFUL_FAILURE_INJECTION: Cell<Option<StatefulFailureInjection>> = const {
            Cell::new(None)
        };

        /// One-shot dependency, independent of the backend, joined into the next stateful execution on the current
        /// test thread.
        static STATEFUL_COMPLETION_INJECTION: RefCell<Option<CoreReferenceCompletion>> = const { RefCell::new(None) };
    }

    /// Consumes the pending failure only when execution reaches its selected injection point.
    pub(super) fn take_stateful_failure_injection(expected: StatefulFailureInjection) -> bool {
        STATEFUL_FAILURE_INJECTION.with(|injection| {
            if injection.get() != Some(expected) {
                return false;
            }
            injection.set(None);
            true
        })
    }

    /// Takes the dependency to join into the next stateful execution on the current test thread.
    pub(super) fn take_stateful_completion_injection() -> Option<CoreReferenceCompletion> {
        STATEFUL_COMPLETION_INJECTION.with(|injection| injection.borrow_mut().take())
    }

    /// Injects one deterministic failure into the next stateful call on the current test thread.
    fn inject_stateful_failure(failure: StatefulFailureInjection) {
        STATEFUL_FAILURE_INJECTION.with(|injection| injection.set(Some(failure)));
    }

    /// Joins one deterministic dependency into the next stateful call on the current test thread.
    fn inject_stateful_completion(completion: CoreReferenceCompletion) {
        STATEFUL_COMPLETION_INJECTION.with(|injection| *injection.borrow_mut() = Some(completion));
    }

    /// Deterministic completion gate used by stateful asynchronous integration tests.
    #[derive(Clone)]
    struct ControlledReferenceCompletion {
        /// Shared terminal result and wait notification.
        state: Arc<(Mutex<ControlledReferenceCompletionState>, Condvar)>,
    }

    /// Mutable state of one [`ControlledReferenceCompletion`].
    struct ControlledReferenceCompletionState {
        /// Terminal result, absent while the completion is pending.
        result: Option<Result<(), Arc<str>>>,

        /// Optional single notification emitted when a caller starts waiting, carrying this gate's label so that
        /// tests sharing one channel across several gates can pin which gate was awaited first.
        await_started: Option<(&'static str, mpsc::Sender<&'static str>)>,
    }

    impl ControlledReferenceCompletion {
        /// Creates a pending completion gate.
        fn new() -> Self {
            Self {
                state: Arc::new((
                    Mutex::new(ControlledReferenceCompletionState { result: None, await_started: None }),
                    Condvar::new(),
                )),
            }
        }

        /// Creates a pending completion that reports `label` when its blocking wait begins.
        fn with_await_notification(label: &'static str, await_started: mpsc::Sender<&'static str>) -> Self {
            Self {
                state: Arc::new((
                    Mutex::new(ControlledReferenceCompletionState {
                        result: None,
                        await_started: Some((label, await_started)),
                    }),
                    Condvar::new(),
                )),
            }
        }

        /// Completes this gate exactly once and wakes blocking waiters.
        fn complete(&self, result: Result<(), Arc<str>>) {
            let (state, ready) = &*self.state;
            let mut state = state.lock().unwrap();
            assert!(state.result.is_none());
            state.result = Some(result);
            ready.notify_all();
        }
    }

    impl ReferenceCompletionBackend for ControlledReferenceCompletion {
        fn r#await(&self) -> Result<(), Arc<str>> {
            let (state, ready) = &*self.state;
            let mut state = state.lock().unwrap();
            if let Some((label, await_started)) = state.await_started.take() {
                await_started.send(label).unwrap();
            }
            while state.result.is_none() {
                state = ready.wait(state).unwrap();
            }
            state.result.clone().unwrap()
        }

        fn is_ready(&self) -> Result<bool, Arc<str>> {
            let state = self.state.0.lock().unwrap();
            state.result.clone().map_or(Ok(false), |result| result.map(|_| true))
        }
    }

    // Returns the type of an `f32` vector with the placement `sharding` whose extent is dynamic and at most eight.
    fn bounded_vector_type(sharding: Sharding) -> ArrayType {
        ArrayType::new(
            DataType::F32,
            Shape::new(vec![DimensionVariable::new("extent", DimensionBounds::new(0, Some(9)).unwrap()).into()]),
        )
        .with_sharding(sharding)
        .unwrap()
    }

    #[test]
    fn test_program_execution_metadata_new_rejects_compilation_options_with_conflicting_layouts() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let input_type = ArrayType::new_static(DataType::F64, [2, 3]);
        let layout = Layout::Tiled(TiledLayout::new(vec![0, 1], vec![]));
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(input_type.clone().into());
        let output = builder
            .add_instruction(
                CastOperation::<Type>::unchecked(
                    input_type.clone().with_layout(layout.clone()).into(),
                    vec![input_type.into()],
                )
                .unwrap(),
                vec![],
                vec![input],
                None,
            )
            .unwrap()[0];
        let program = builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])
            .unwrap();
        let lowered = session.lower_program(&program, 0, &CompilationOptions::new(mesh.clone())).unwrap();
        let row_major = BufferSpecification::new(BufferType::F64, [2, 3]).proto().unwrap();
        // Explicit argument layouts bypass the MLIR layout attributes in PJRT. A conflicting result override must
        // fail before its buffers can be wrapped in types that claim another layout.
        let mut compilation_options = lowered.invocation().pjrt_compilation_options().clone();
        compilation_options.argument_layouts = vec![row_major.clone()];
        compilation_options.executable_build_options.as_mut().unwrap().result_shape = Some(row_major);
        let lowered = lowered.with_pjrt_compilation_options(compilation_options.clone());
        let Err(error) = session.compile_program(&lowered) else {
            panic!("conflicting executable layout unexpectedly accepted");
        };
        assert!(matches!(&error, Error::Compilation(CompilationError::IncompatibleExecutable { .. })));
        assert_eq!(
            error.to_string(),
            "incompatible XLA executable: executable output 0 uses layout `tiled{1,0}` but its type declares \
             `tiled{0,1}`",
        );
        let column_major = BufferSpecification::with_layout(BufferType::F64, [2, 3], layout.to_pjrt().unwrap())
            .proto()
            .unwrap();
        compilation_options.executable_build_options.as_mut().unwrap().result_shape = Some(column_major.clone());
        let lowered = lowered.with_pjrt_compilation_options(compilation_options.clone());
        session.compile_program(&lowered).unwrap();
        compilation_options.argument_layouts = vec![column_major];
        let lowered = lowered.with_pjrt_compilation_options(compilation_options);
        let compiled = session.compile_program(&lowered).unwrap();
        let values = vec![1f64, 2., 3., 4., 5., 6.];
        let input = Array::from_host_buffer(
            &session,
            ArrayType::new_static(DataType::F64, [2, 3]),
            mesh,
            None,
            values_to_bytes(&values),
        )
        .unwrap();
        let outputs = session.execute_program(&compiled, vec![input]).unwrap();
        assert_eq!(outputs[0].copy_to_host().unwrap().elements::<f64>().unwrap(), values);
        let input = Array::from_host_buffer(
            &session,
            ArrayType::new_static(DataType::F64, [2, 3])
                .with_layout(Layout::Tiled(TiledLayout::new(vec![1, 0], vec![]))),
            compiled.invocation().mesh().clone(),
            None,
            values_to_bytes(&values),
        )
        .unwrap();
        let outputs = session.execute_program(&compiled, vec![input]).unwrap();
        assert_eq!(outputs[0].copy_to_host().unwrap().elements::<f64>().unwrap(), values);
    }

    #[test]
    fn test_program_execution_metadata_new_rejects_compilation_options_with_conflicting_memories() {
        // CPU accepts the conflicting layouts at compilation, so this exercises validation of the compiled ABI.
        // CUDA can reject the conflicting memory placements during compilation.
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let device_type = ArrayType::new_static(DataType::F64, [2]);
        let host_type = device_type.clone().with_memory(Memory::Host { pinned: true });
        let lower = |r#type: &ArrayType| {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let input = builder.add_input(r#type.clone().into());
            let program = builder
                .build::<Vec<Constant>, Vec<Constant>>(vec![input], vec![Placeholder], vec![Placeholder])
                .unwrap();
            session.lower_program(&program, 0, &CompilationOptions::new(mesh.clone())).unwrap()
        };
        // XLA marks host memory in a layout with the memory space `Layout::kHostMemorySpace`, which is five.
        let device_shape = BufferSpecification::new(BufferType::F64, [2]).proto().unwrap();
        let mut host_shape = device_shape.clone();
        host_shape.layout.as_mut().unwrap().memory_space = Some(5);
        // Explicit argument and result layouts bypass the MLIR memory attributes in PJRT. A conflicting override must
        // fail before its buffers can be wrapped in types that claim another memory, in either direction.
        let compile = |r#type: &ArrayType, argument_shape: &ShapeProto, result_shape: &ShapeProto| {
            let lowered = lower(r#type);
            let mut compilation_options = lowered.invocation().pjrt_compilation_options().clone();
            compilation_options.argument_layouts = vec![argument_shape.clone()];
            compilation_options.executable_build_options.as_mut().unwrap().result_shape = Some(result_shape.clone());
            session.compile_program(&lowered.with_pjrt_compilation_options(compilation_options))
        };
        for (r#type, argument_shape, result_shape, side, expected, actual) in [
            (&host_type, &device_shape, &host_shape, ProgramBoundarySide::Input, "pinned_host", "device"),
            (&device_type, &host_shape, &device_shape, ProgramBoundarySide::Input, "device", "pinned_host"),
            (&host_type, &host_shape, &device_shape, ProgramBoundarySide::Output, "pinned_host", "device"),
            (&device_type, &device_shape, &host_shape, ProgramBoundarySide::Output, "device", "pinned_host"),
        ] {
            let Err(error) = compile(r#type, argument_shape, result_shape) else {
                panic!("conflicting executable memory unexpectedly accepted");
            };
            assert_eq!(
                error,
                Error::Compilation(CompilationError::ExecutableMemoryKindMismatch {
                    side,
                    index: 0,
                    expected: expected.to_string(),
                    actual: actual.to_string(),
                }),
            );
            assert_eq!(
                error.to_string(),
                format!(
                    "incompatible XLA executable: executable {side} 0 uses memory kind `{actual}` but its type \
                     declares `{expected}`"
                ),
            );
        }

        // Overrides that agree with the declared memories are accepted, and the output occupies the declared memory.
        let compiled = compile(&host_type, &host_shape, &host_shape).unwrap();
        let values = [1f64, 2.];
        let input = Array::from_host_buffer(&session, host_type.clone(), mesh, None, values_to_bytes(&values)).unwrap();
        let outputs = session.execute_program(&compiled, vec![input]).unwrap();
        assert_eq!(outputs[0].r#type().memory(), Memory::Host { pinned: true });
        let buffer = outputs[0].addressable_shards().next().unwrap().buffer().unwrap();
        assert_eq!(buffer.memory().unwrap().kind().unwrap(), "pinned_host");
        assert_eq!(outputs[0].copy_to_host().unwrap().elements::<f64>().unwrap(), values);
    }

    #[test]
    fn test_program_execution_metadata_new_with_static_outputs_on_multiple_cpu_devices() {
        let client = cpu_client(4);
        let mesh = domain_mesh(client, "x", 4);
        let session = Session::builder().client(client).build().unwrap().with_device_mesh(mesh.clone());
        // Types record no placement over auto mesh axes, so the placements are input and output sharding overrides.
        let sharding = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let input_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(8)]));
        let staged = stage::<_, ArrayType, ArrayType>(
            |input| input.clone() + input,
            input_type.clone(),
            CompilationOptions::new(mesh.clone())
                .with_input_shardings(vec![sharding.clone()])
                .with_output_shardings(vec![sharding.clone()]),
        )
        .unwrap()
        .into_inner();
        let compiled: CompiledFunction<Session, Type, Type> =
            staged.lower(&session).unwrap().compile(&session).unwrap();
        assert_eq!(
            compiled.compiled_program().execution_metadata().logical_output_metadata.as_ref().map(Vec::len),
            Some(1)
        );

        // Outputs are built from the program's output metadata, which places every shard like the validating
        // constructors do and are shared by the outputs of every execution.
        let values = (0..8).map(|value| value as f32).collect::<Vec<_>>();
        let input = Array::from_host_buffer(
            &session,
            input_type,
            mesh.clone(),
            Some(sharding.clone()),
            values_to_bytes(values.as_slice()).as_slice(),
        )
        .unwrap();
        let call = || {
            let output = compiled.executable().execute(&session, Value::Array(input.clone())).unwrap();
            let Value::Array(output) = output else {
                panic!("array-only compiled function returned a first-class dimension");
            };
            output
        };
        let output = call();
        let other_output = call();
        output.block_until_ready().unwrap();
        assert_eq!(output.r#type(), input.r#type());
        assert_eq!(output.sharding(), &sharding);
        assert_eq!(output.mesh(), &mesh);
        assert_eq!(
            output.shards().iter().map(|shard| shard.descriptor()).collect::<Vec<_>>(),
            input.shards().iter().map(|shard| shard.descriptor()).collect::<Vec<_>>(),
        );
        assert_eq!(
            other_output.shards().iter().map(|shard| shard.descriptor()).collect::<Vec<_>>(),
            output.shards().iter().map(|shard| shard.descriptor()).collect::<Vec<_>>(),
        );
        let shards = output
            .shards()
            .iter()
            .map(|shard| {
                values_from_bytes::<f32>(
                    shard.buffer().unwrap().copy_to_host(None).unwrap().r#await().unwrap().as_slice(),
                )
            })
            .collect::<Vec<_>>();
        assert_eq!(shards, vec![vec![0.0, 2.0], vec![4.0, 6.0], vec![8.0, 10.0], vec![12.0, 14.0]]);
    }

    #[test]
    fn test_program_execution_metadata_new_without_declared_output_placement() {
        let client = cpu_client(4);
        let mesh = domain_mesh(client, "x", 4);
        let session = Session::builder().client(client).build().unwrap().with_device_mesh(mesh.clone());
        let unconstrained_sharding =
            Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::unconstrained()]).unwrap();
        let unconstrained_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(8)]))
            .with_sharding(unconstrained_sharding)
            .unwrap();
        let unsharded_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(8)]));

        // Outputs with open (i.e., `Unconstrained`) dimensions and outputs without declared shardings have no output
        // metadata, so their programs validate the returned buffers instead.
        for input_type in [unconstrained_type, unsharded_type] {
            let staged = stage::<_, ArrayType, ArrayType>(
                |input| input.clone() + input,
                input_type,
                CompilationOptions::new(mesh.clone()),
            )
            .unwrap()
            .into_inner();
            let compiled: CompiledFunction<Session, Type, Type> =
                staged.lower(&session).unwrap().compile(&session).unwrap();
            assert_eq!(
                compiled.compiled_program().execution_metadata().logical_output_metadata.as_ref().map(Vec::len),
                None
            );

            // Without output metadata, the outputs are built from the returned buffers by the validating constructor.
            let values = (0..8).map(|value| value as f32).collect::<Vec<_>>();
            let input = f32_vector(&session, &mesh, values.as_slice());
            let Value::Array(output) = compiled.executable().execute(&session, Value::Array(input)).unwrap() else {
                panic!("array-only compiled function returned a first-class dimension");
            };
            assert_eq!(output.mesh(), &mesh);
            assert_eq!(
                output.copy_to_host().unwrap().elements::<f32>().unwrap(),
                values.iter().map(|value| value * 2.0).collect::<Vec<_>>(),
            );
        }
    }

    #[test]
    fn test_program_execution_metadata_with_platform_index() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let vector_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(4)]));
        let staged = stage::<_, (ArrayType, ArrayType), ArrayType>(
            |(left, right)| left + right,
            (vector_type.clone(), vector_type),
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let platforms = ["cuda".to_string(), "cpu".to_string()];
        let lowered = session.lower_staged_program(staged.staged_program(), Some(&platforms)).unwrap();
        let inputs = vec![
            f32_vector(&session, &mesh, &[1.0, 5.0, -3.0, 0.0]),
            f32_vector(&session, &mesh, &[2.0, 4.0, -4.0, 0.5]),
        ];

        // The executable of a module for several platforms takes the platform index after its array inputs, which an
        // execution cannot supply when the program was not given one.
        let compiled = session.compile_program(&lowered).unwrap();
        assert_eq!(compiled.invocation().boundary_mapping().platform_index_input_index(), Some(2));
        assert!(matches!(
            session.execute_program(&compiled, inputs.clone()),
            Err(Error::Execution(ExecutionError::MissingPlatformIndex)),
        ));

        // A program that was given the index of its platform executes, and its index never reaches persistent caches.
        let compiled = compiled.with_platform_index(&session, 1).unwrap();
        let outputs = session.execute_program(&compiled, inputs.clone()).unwrap();
        assert_eq!(read_first_shard::<f32>(client, &outputs[0]), vec![3.0, 9.0, -7.0, 0.5]);
        let outputs = session.execute_program(&compiled, inputs).unwrap();
        assert_eq!(read_first_shard::<f32>(client, &outputs[0]), vec![3.0, 9.0, -7.0, 0.5]);
        assert!(matches!(compiled.serialize(), Ok(None)));

        // The index is uploaded into the metadata of one program, so a program whose metadata is shared cannot take
        // one, and neither can a program that takes no platform index.
        let shared = compiled.clone();
        assert!(matches!(
            shared.with_platform_index(&session, 1),
            Err(Error::Compilation(CompilationError::IncompatibleExecutable { reason }))
                if reason == "the execution metadata of a shared compiled program cannot take a platform index",
        ));
        let single_platform =
            session.compile_program(&session.lower_staged_program(staged.staged_program(), None).unwrap());
        assert!(matches!(
            single_platform.unwrap().with_platform_index(&session, 0),
            Err(Error::Compilation(CompilationError::IncompatibleExecutable { reason }))
                if reason == "the executable takes no platform index",
        ));
    }

    #[test]
    fn test_execution_arguments_from_arrays() {
        // Use the same 8-device CPU setup as `ryft_pjrt` tests.
        let client = cpu_client(8);
        let session = Session::builder().client(client).build().unwrap();
        let client_devices = client.addressable_devices().unwrap();
        assert_eq!(client_devices.len(), 8);

        // Build the mesh used for runtime arrays. Just-in-time compilation derives StableHLO Shardy annotations
        // directly from these arrays.
        let mesh = domain_mesh(client, "x", 8);

        let left_sharding = Sharding::new(
            mesh.logical_mesh().clone(),
            vec![ShardingDimension::sharded(["x"]), ShardingDimension::replicated()],
        )
        .unwrap();
        let right_sharding = Sharding::replicated(mesh.logical_mesh().clone(), 2);

        // The global left-hand side input matrix is 8x4 and split by rows across 8 devices, so each shard is 1x4.
        // Row i is [i, i+1, i+2, i+3].
        let left_buffers = client_devices
            .iter()
            .enumerate()
            .map(|(row_index, device)| {
                let row = row_index as f32;
                client
                    .buffer(
                        values_to_bytes::<f32>(&[row, row + 1.0, row + 2.0, row + 3.0]).as_slice(),
                        BufferType::F32,
                        [1u64, 4u64],
                        None,
                        device.clone(),
                        None,
                    )
                    .unwrap()
            })
            .collect::<Vec<_>>();

        // The global right-hand side input matrix is replicated on each device.
        // [[1, 2], [0, 1], [1, 0], [2, 1]]
        let right_values = [1.0f32, 2.0, 0.0, 1.0, 1.0, 0.0, 2.0, 1.0];
        let right_buffers = client_devices
            .iter()
            .map(|device| {
                client
                    .buffer(
                        values_to_bytes::<f32>(right_values.as_slice()).as_slice(),
                        BufferType::F32,
                        [4u64, 2u64],
                        None,
                        device.clone(),
                        None,
                    )
                    .unwrap()
            })
            .collect::<Vec<_>>();

        let left_array_type =
            ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(8), Dimension::Static(4)]));
        let right_array_type =
            ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(4), Dimension::Static(2)]));
        let left_array =
            Array::from_addressable_buffers(&session, left_array_type, mesh.clone(), Some(left_sharding), left_buffers)
                .unwrap();
        let right_array = Array::from_addressable_buffers(
            &session,
            right_array_type,
            mesh.clone(),
            Some(right_sharding),
            right_buffers,
        )
        .unwrap();

        assert_eq!(left_array.data_type(), DataType::F32);
        assert_eq!(right_array.data_type(), DataType::F32);
        assert_eq!(left_array.addressable_shards().count(), 8);
        assert!(left_array.shards().iter().all(|shard| shard.buffer().is_some()));

        // Derive Shardy attributes from runtime arrays, as just-in-time compilation does.
        let context = ryft_mlir::Context::new();
        let location = context.unknown_location();
        let mesh_module = context.module(location).unwrap();
        let mesh_operation = mesh_module
            .body()
            .unwrap()
            .append_operation(left_array.sharding().mesh().lower(location).unwrap())
            .unwrap()
            .to_string();
        let left_sharding_attribute = left_array.sharding().lower(OpenDimensions::None, location).unwrap().to_string();
        let right_sharding_attribute =
            right_array.sharding().lower(OpenDimensions::None, location).unwrap().to_string();

        assert_eq!(mesh_operation, "sdy.mesh @mesh = <[\"x\"=8]>");
        assert_eq!(left_sharding_attribute, "#sdy.sharding<@mesh, [{\"x\"}, {}]>");
        assert_eq!(right_sharding_attribute, "#sdy.sharding<@mesh, [{}, {}]>");

        let mlir_program = format!(
            r#"
                    module {{
                        {mesh_operation}
                        func.func @main(
                            %arg0: tensor<8x4xf32> {{sdy.sharding = {left_sharding_attribute}}},
                            %arg1: tensor<4x2xf32> {{sdy.sharding = {right_sharding_attribute}}}
                        ) -> (tensor<8x2xf32> {{sdy.sharding = {left_sharding_attribute}}}) {{
                            %0 = stablehlo.dot_general %arg0, %arg1, batching_dims = [] x [], contracting_dims = [1] x [0]
                                : (tensor<8x4xf32>, tensor<4x2xf32>) -> tensor<8x2xf32>
                            return %0 : tensor<8x2xf32>
                        }}
                    }}
                "#
        );
        let program = Program::Mlir { bytecode: mlir_program.into_bytes() };
        let executable = client.compile(&program, &test_compilation_options(client, Some(8))).unwrap();

        let execution_devices = executable.addressable_devices().unwrap();
        assert_eq!(execution_devices.len(), 8);
        let execution_device_ids = execution_devices.iter().map(|device| device.id().unwrap()).collect::<Vec<_>>();
        let row_start_by_device = execution_device_ids
            .iter()
            .map(|device_id| {
                let row_start = left_array.device_shard(*device_id).unwrap().slice()[0].start;
                (*device_id, row_start)
            })
            .collect::<HashMap<_, _>>();

        let execute_arguments =
            ExecutionArguments::from_arrays(vec![left_array, right_array], execution_device_ids.as_slice()).unwrap();
        let outputs = executable
            .execute(
                execute_arguments.as_execution_device_inputs(),
                Vec::new(),
                0,
                None,
                Some(file!()),
                None,
                None,
                &[],
            )
            .unwrap()
            .block_until_ready()
            .unwrap();

        // Validate each output shard, whose row r should be [4r + 8, 4r + 4].
        assert_eq!(outputs.len(), execution_device_ids.len());
        for (output, device_id) in outputs.into_iter().zip(execution_device_ids.iter().copied()) {
            assert_eq!(output.outputs.len(), 1);
            let output_bytes = output.outputs[0].copy_to_host(None).unwrap().r#await().unwrap();
            let values: [f32; 2] = values_from_bytes::<f32>(output_bytes.as_slice()).try_into().unwrap();
            let row = *row_start_by_device.get(&device_id).unwrap() as f32;
            assert_eq!(values[0], 4.0 * row + 8.0);
            assert_eq!(values[1], 4.0 * row + 4.0);
        }
    }

    #[test]
    fn test_execution_arguments_from_arrays_executes_manual_computation_on_cpu() {
        let client = Platform::Cpu
            .client(Some(ClientOptions::CPU(CpuClientOptions { device_count: Some(4), ..Default::default() })))
            .expect("failed to create 4-device CPU client");
        let session = Session::builder().client(client).build().unwrap();
        let client_devices = client.addressable_devices().unwrap();
        assert_eq!(client_devices.len(), 4);

        let devices = client_devices.iter().map(|device| Device::from_pjrt(device).unwrap()).collect::<Vec<_>>();
        let device_mesh = DeviceMesh::new(
            LogicalMesh::new(vec![MeshAxis::new("x", 4, MeshAxisType::Manual).unwrap()]).unwrap(),
            devices,
        )
        .unwrap();

        let sharding =
            Sharding::new(device_mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let boundary = ShardMapBoundary::new(
            device_mesh.logical_mesh().clone(),
            vec![sharding.clone()],
            vec![sharding.clone()],
            vec![],
        )
        .unwrap();
        assert_eq!(
            boundary.local_input_type(0, &ArrayType::new_static(DataType::F32, [8])).unwrap().shape(),
            &Shape::new(vec![Dimension::Static(2)]),
        );

        let context = MlirContext::new();
        let input_sharding = boundary.input_shardings()[0]
            .lower(OpenDimensions::None, context.unknown_location())
            .unwrap()
            .to_string();
        let output_sharding = boundary.output_shardings()[0]
            .lower(OpenDimensions::None, context.unknown_location())
            .unwrap()
            .to_string();
        let manual_computation_attributes =
            r#"in_shardings=[<@mesh, [{"x"}]>] out_shardings=[<@mesh, [{"x"}]>] manual_axes={"x"}"#;
        let mesh_module = context.module(context.unknown_location()).unwrap();
        let mesh_operation = mesh_module
            .body()
            .unwrap()
            .append_operation(boundary.mesh().lower(context.unknown_location()).unwrap())
            .unwrap()
            .to_string();

        let mlir_program = format!(
            r#"
                module {{
                    {mesh_operation}
                    func.func @main(
                        %arg0: tensor<8xf32> {{sdy.sharding = {input_sharding}}}
                    ) -> (tensor<8xf32> {{sdy.sharding = {output_sharding}}}) {{
                        %0 = sdy.manual_computation(%arg0) {manual_computation_attributes} (%arg1: tensor<2xf32>) {{
                            %1 = stablehlo.add %arg1, %arg1 : tensor<2xf32>
                            sdy.return %1 : tensor<2xf32>
                        }} : (tensor<8xf32>) -> tensor<8xf32>
                        return %0 : tensor<8xf32>
                    }}
                }}
            "#,
        );

        let input_buffers = client_devices
            .iter()
            .enumerate()
            .map(|(device_index, device)| {
                let shard_values = [device_index as f32 * 2.0 + 1.0, device_index as f32 * 2.0 + 2.0];
                client
                    .buffer(
                        values_to_bytes::<f32>(&shard_values).as_slice(),
                        BufferType::F32,
                        [2u64],
                        None,
                        device.clone(),
                        None,
                    )
                    .unwrap()
            })
            .collect::<Vec<_>>();

        let input_array = Array::from_addressable_buffers(
            &session,
            static_sharded_array_type(DataType::F32, &[8], sharding),
            device_mesh,
            None,
            input_buffers,
        )
        .unwrap();
        let program = Program::Mlir { bytecode: mlir_program.into_bytes() };
        let executable = client.compile(&program, &test_compilation_options(client, Some(4))).unwrap();

        let execution_devices = executable.addressable_devices().unwrap();
        assert_eq!(execution_devices.len(), 4);
        let expected_values_by_device = client_devices
            .iter()
            .enumerate()
            .map(|(device_index, device)| {
                (device.id().unwrap(), [device_index as f32 * 4.0 + 2.0, device_index as f32 * 4.0 + 4.0])
            })
            .collect::<HashMap<_, _>>();
        let execution_device_ids = execution_devices.iter().map(|device| device.id().unwrap()).collect::<Vec<_>>();

        let execute_arguments =
            ExecutionArguments::from_arrays(vec![input_array], execution_device_ids.as_slice()).unwrap();
        let outputs = executable
            .execute(
                execute_arguments.as_execution_device_inputs(),
                Vec::new(),
                0,
                None,
                Some(file!()),
                None,
                None,
                &[],
            )
            .unwrap()
            .block_until_ready()
            .unwrap();

        assert_eq!(outputs.len(), execution_device_ids.len());
        for (output, device_id) in outputs.into_iter().zip(execution_device_ids.iter().copied()) {
            assert_eq!(output.outputs.len(), 1);
            let output_bytes = output.outputs[0].copy_to_host(None).unwrap().r#await().unwrap();
            let values: [f32; 2] = values_from_bytes::<f32>(output_bytes.as_slice()).try_into().unwrap();
            assert_eq!(values, *expected_values_by_device.get(&device_id).unwrap());
        }
    }

    #[test]
    fn test_execution_arguments_from_arrays_with_donation_respects_buffer_ownership() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let device_id = client.addressable_devices().unwrap()[0].id().unwrap();

        let unique = ArrayReference::new(f32_scalar(&session, &mesh, 1.0));
        let unique_guard = unique.lock_storage().unwrap();
        let mut inputs = vec![unique_guard.observe().unwrap().snapshot().clone()];
        drop(ExecutionArguments::from_arrays_with_donation(inputs.clone(), [device_id].into(), &[true]).unwrap());
        let (value, unique_taken) = unique_guard.wait_until_ready().unwrap().take().unwrap();
        inputs[0] = value;
        let arguments = ExecutionArguments::from_arrays_with_donation(inputs, [device_id].into(), &[true]).unwrap();
        assert!(arguments.inputs_by_device()[0][0].donatable);
        unique_taken.poison("test transaction consumed unique input");

        let shared_value = f32_scalar(&session, &mesh, 2.0);
        let retained = shared_value.clone();
        let shared = ArrayReference::new(shared_value);
        let shared_guard = shared.lock_storage().unwrap();
        let mut inputs = vec![shared_guard.observe().unwrap().snapshot().clone()];
        drop(ExecutionArguments::from_arrays_with_donation(inputs.clone(), [device_id].into(), &[true]).unwrap());
        let (value, shared_taken) = shared_guard.wait_until_ready().unwrap().take().unwrap();
        inputs[0] = value;
        let arguments = ExecutionArguments::from_arrays_with_donation(inputs, [device_id].into(), &[true]).unwrap();
        assert!(!arguments.inputs_by_device()[0][0].donatable);
        shared_taken.poison("test transaction consumed shared input");
        assert_eq!(read_first_shard::<f32>(client, &retained), vec![2.0]);
    }

    #[test]
    fn test_execution_arguments_from_arrays_with_donation_takes_exclusive_ownership() {
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let mesh = two_device_mesh(client, MeshAxisType::Explicit);
        let device_ids = mesh.devices().iter().map(Device::id).collect::<Arc<[_]>>();
        let weak_buffers = |array: &Array| {
            array.shards().iter().map(|shard| Arc::downgrade(shard.buffer().unwrap())).collect::<Vec<_>>()
        };

        // A donated array hands its buffers over without sharing them, so a weak handle that a caller took before
        // the donation can no longer reach a buffer that the execution may invalidate.
        let input = f32_vector(&session, &mesh, &[1.0, 2.0]);
        let weak = weak_buffers(&input);
        let arguments =
            ExecutionArguments::from_arrays_with_donation(vec![input], Arc::clone(&device_ids), &[true]).unwrap();
        assert!(arguments.inputs_by_device().iter().all(|inputs| inputs[0].donatable));
        assert!(weak.iter().all(|weak| weak.upgrade().is_none()));

        // Donation is all or nothing per array, because PJRT requires the same donation flag for an input on every
        // device. One shared shard buffer keeps every shard of the array in its allocation, and a weak handle of
        // another shard still reaches its buffer.
        let input = f32_vector(&session, &mesh, &[3.0, 4.0]);
        let weak = weak_buffers(&input);
        let held = Arc::clone(input.shards()[1].buffer().unwrap());
        let arguments =
            ExecutionArguments::from_arrays_with_donation(vec![input], Arc::clone(&device_ids), &[true]).unwrap();
        assert!(arguments.inputs_by_device().iter().all(|inputs| !inputs[0].donatable));
        assert!(Arc::ptr_eq(&weak[0].upgrade().unwrap(), &arguments.inputs_by_device()[0][0].buffer));
        assert!(Arc::ptr_eq(&held, &arguments.inputs_by_device()[1][0].buffer));

        // Arguments without donation keep the buffers in their allocations.
        let input = f32_vector(&session, &mesh, &[5.0, 6.0]);
        let weak = weak_buffers(&input);
        let arguments = ExecutionArguments::from_arrays(vec![input], &device_ids).unwrap();
        assert!(arguments.inputs_by_device().iter().all(|inputs| !inputs[0].donatable));
        for (weak, inputs) in weak.iter().zip(arguments.inputs_by_device()) {
            assert!(Arc::ptr_eq(&weak.upgrade().unwrap(), &inputs[0].buffer));
        }
    }

    #[test]
    fn test_execution_arguments_from_arrays_with_donation_rejects_flag_count() {
        assert!(matches!(
            ExecutionArguments::from_arrays_with_donation(Vec::new(), Arc::from([]), &[true]),
            Err(Error::Execution(ExecutionError::DonationFlagCountMismatch { expected_count: 0, actual_count: 1 })),
        ));
    }

    #[test]
    fn test_execution_arguments_from_arrays_with_donation_rejects_duplicate_devices() {
        assert!(matches!(
            ExecutionArguments::from_arrays_with_donation(Vec::new(), Arc::from([7, 7]), &[]),
            Err(Error::Core(core_error)) if matches!(
                core_error.as_ref(),
                CoreError::Sharding(ShardingError::DuplicateDeviceId { id: 7 }),
            ),
        ));
    }

    #[test]
    fn test_session_execute_compiled_async_prepares_runtime_before_inputs() {
        /// Print runtime that initializes successfully but rejects invocation preparation.
        struct RejectingPrintRuntime;

        impl RuntimeProvider for RejectingPrintRuntime {
            fn identifier(&self) -> &str {
                PRINT_CUSTOM_CALL_TARGET
            }

            fn initialize(
                &self,
                client: &'static Client<'static>,
                requirement: &RuntimeRequirement,
            ) -> Result<Arc<dyn RuntimeExtension>, Error> {
                let _ = (client, requirement);
                Ok(Arc::new(Self))
            }
        }

        impl RuntimeExtension for RejectingPrintRuntime {
            fn prepare(&self, resources: &mut ExecutionResources) -> Result<(), Error> {
                let _ = resources;
                Err(RuntimeError::InvalidConfiguration {
                    identifier: PRINT_CUSTOM_CALL_TARGET.to_owned(),
                    reason: "test runtime rejected the invocation".to_owned(),
                }
                .into())
            }
        }

        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(replicated_scalar_type(&mesh, DataType::F32).into());
        builder
            .add_instruction(PrintOperation::<ArrayType>::new("test value"), vec![], vec![input], None)
            .unwrap();
        let program = builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![input], vec![Placeholder], vec![Placeholder])
            .unwrap();
        let lowered = session.lower_program(&program, 0, &CompilationOptions::new(mesh)).unwrap();
        let compiled = session.compile_program(&lowered).unwrap();
        let extensions = RuntimeExtensions::new().with_replaced_provider(Arc::new(RejectingPrintRuntime)).unwrap();
        let session = Session::builder().client(client).runtime_extensions(extensions).build().unwrap();

        // The missing input makes the error distinguish preparation from input validation.
        assert!(matches!(
            session.execute_compiled_async(&compiled, vec![]),
            Err(Error::Runtime(RuntimeError::InvalidConfiguration { identifier, reason }))
                if identifier == PRINT_CUSTOM_CALL_TARGET && reason == "test runtime rejected the invocation",
        ));
    }

    #[test]
    fn test_session_execute_compiled_async_commits_outputs_of_committed_inputs() {
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let wide_mesh = two_device_mesh(client, MeshAxisType::Auto);
        // Every output of a function compiled for a named mesh is committed, so the function is compiled for the
        // anonymous mesh of one device, where the commitment of its inputs decides.
        let second_mesh = DeviceMesh::new(LogicalMesh::single_device(), vec![wide_mesh.devices()[1]]).unwrap();
        let scalar_type = replicated_scalar_type(&second_mesh, DataType::F32);
        let staged = stage::<_, (ArrayType, ArrayType), (ArrayType, ArrayType)>(
            |(left, right)| (right, left),
            (scalar_type.clone(), scalar_type.clone()),
            CompilationOptions::new(second_mesh.clone()),
        )
        .unwrap()
        .into_inner();
        let compiled: CompiledFunction<Session, (Type, Type), (Type, Type)> =
            staged.lower(&session).unwrap().compile(&session).unwrap();
        let committed = f32_scalar(&session, &second_mesh, 1.0);
        let uncommitted =
            Array::from_host_buffer(&session, scalar_type, None, None, 2f32.to_ne_bytes().as_slice()).unwrap();
        assert_eq!(uncommitted.mesh().devices(), [wide_mesh.devices()[0]]);
        assert!(!uncommitted.is_committed());

        // The function moves both inputs to the devices that it was compiled for, and its outputs are committed when
        // one of its inputs is, whichever of them an output comes from.
        let inputs = (Value::Array(committed.clone()), Value::Array(uncommitted.clone()));
        let (first, second) = compiled.executable().execute(&session, inputs).unwrap();
        for output in [program_array(&first), program_array(&second)] {
            assert_eq!(output.mesh(), &second_mesh);
            assert!(output.is_committed());
        }
        assert_eq!(read_sharded_f32_array(program_array(&first)), vec![2.0]);
        assert_eq!(read_sharded_f32_array(program_array(&second)), vec![1.0]);

        // Without a committed input, the outputs are uncommitted.
        let inputs = (Value::Array(committed.with_committed(false)), Value::Array(uncommitted));
        let (first, second) = compiled.executable().execute(&session, inputs).unwrap();
        assert!(!program_array(&first).is_committed());
        assert!(!program_array(&second).is_committed());
    }

    #[test]
    fn test_session_execute_compiled_async_commits_outputs_of_explicit_placements() {
        // Every output of a function compiled for more than one device or for a named mesh is committed, so the
        // function runs on the anonymous mesh of one device here, where only the rules below commit its outputs.
        let client = cpu_client(1);
        let session = Session::builder().client(client).build().unwrap();
        let device = Device::from_pjrt(&client.addressable_devices().unwrap()[0]).unwrap();
        let mesh = DeviceMesh::new(LogicalMesh::single_device(), vec![device]).unwrap();
        let sharded = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["device"])]).unwrap();
        let vector_type = ArrayType::new_static(DataType::F32, [2]);
        let uncommitted =
            Array::from_host_buffer(&session, vector_type.clone(), None, None, values_to_bytes(&[1f32, 2.])).unwrap();
        assert!(!uncommitted.is_committed());

        // Staged types record no placement over auto mesh axes, so overrides and runtime placements over them leave
        // the same staged input type.
        let staged_type = vector_type.with_sharding(sharded.without_auto_axes()).unwrap();
        let lower = |function: fn(ArrayCompilationTracer, &Placement) -> ArrayCompilationTracer,
                     options: CompilationOptions| {
            let target = Placement::new(mesh.clone(), sharded.clone()).unwrap();
            stage::<_, ArrayType, ArrayType>(move |input| function(input, &target), staged_type.clone(), options)
                .unwrap()
                .into_inner()
                .lower(&session)
                .unwrap()
        };
        let execute = |lowered: &LoweredFunction<Session, Type, Type>| {
            let compiled: CompiledFunction<Session, Type, Type> = lowered.compile(&session).unwrap();
            let output = compiled.executable().execute(&session, Value::Array(uncommitted.clone())).unwrap();
            assert_eq!(program_array(&output).copy_to_host().unwrap().elements::<f32>().unwrap(), vec![2.0, 4.0]);
            program_array(&output).is_committed()
        };
        let double = |input: ArrayCompilationTracer, _: &Placement| input.clone() + input;
        let double_and_place =
            |input: ArrayCompilationTracer, target: &Placement| (input.clone() + input).place(target, None).unwrap();
        let place_and_double = |input: ArrayCompilationTracer, target: &Placement| {
            let placed = input.place(target, None).unwrap();
            placed.clone() + placed
        };
        let constrain_and_double = |input: ArrayCompilationTracer, target: &Placement| {
            let constrained = input.constrain_sharding(target.sharding()).unwrap();
            constrained.clone() + constrained
        };

        // The outputs of a function on uncommitted inputs are committed when the function requests a placement
        // explicitly anywhere, through a `place` with a target, a sharding constraint, or any sharding override, as in
        // JAX, whether or not that request produces the outputs.
        assert!(execute(&lower(double_and_place, CompilationOptions::new(mesh.clone()))));
        assert!(execute(&lower(place_and_double, CompilationOptions::new(mesh.clone()))));
        assert!(execute(&lower(constrain_and_double, CompilationOptions::new(mesh.clone()))));
        assert!(execute(&lower(
            double,
            CompilationOptions::new(mesh.clone()).with_output_shardings(vec![sharded.clone()])
        )));
        assert!(execute(&lower(
            double,
            CompilationOptions::new(mesh.clone()).with_input_shardings(vec![sharded.clone()])
        )));

        // A request commits every output of the function, including outputs that it does not reach.
        let target = Placement::new(mesh.clone(), sharded.clone()).unwrap();
        let staged = stage::<_, ArrayType, (ArrayType, ArrayType)>(
            move |input: ArrayCompilationTracer| {
                let placed = input.clone().place(&target, None).unwrap();
                (placed.clone() + placed, input)
            },
            staged_type.clone(),
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap()
        .into_inner();
        let compiled: CompiledFunction<Session, Type, (Type, Type)> =
            staged.lower(&session).unwrap().compile(&session).unwrap();
        let (first, second) = compiled.executable().execute(&session, Value::Array(uncommitted.clone())).unwrap();
        assert_eq!(program_array(&first).copy_to_host().unwrap().elements::<f32>().unwrap(), vec![2.0, 4.0]);
        assert_eq!(program_array(&second).copy_to_host().unwrap().elements::<f32>().unwrap(), vec![1.0, 2.0]);
        assert!(program_array(&first).is_committed());
        assert!(program_array(&second).is_committed());

        // Without an explicit request, the outputs keep the rule for the commitment of the inputs.
        assert!(!execute(&lower(double, CompilationOptions::new(mesh.clone()))));

        // A function that places its input as an override requests and one that places it as its runtime array is
        // placed lower to the same module, but only the first one requests the placement of its output explicitly, so
        // their compilation keys differ and neither reuses the program of the other from the cache, in either order.
        let requested =
            lower(double, CompilationOptions::new(mesh.clone()).with_input_shardings(vec![sharded.clone()]));
        let observed = lower(
            double,
            CompilationOptions::new(mesh.clone()).with_input_placements(vec![Some(sharded.clone())].into()),
        );
        assert_eq!(requested.lowered_program().stable_hlo(), observed.lowered_program().stable_hlo());
        assert!(
            session.compilation_key(requested.lowered_program()).unwrap()
                != session.compilation_key(observed.lowered_program()).unwrap(),
        );
        session.clear_cache();
        assert!(execute(&requested));
        assert!(!execute(&observed));
        session.clear_cache();
        assert!(!execute(&observed));
        assert!(execute(&requested));
    }

    #[test]
    fn test_session_execute_compiled_async_commits_outputs_of_nested_boundary_shardings() {
        // The function runs on the anonymous mesh of one device, where only explicit placement requests commit its
        // outputs (every output of a function compiled for a named mesh is committed).
        let client = cpu_client(1);
        let session = Session::builder().client(client).build().unwrap();
        let device = Device::from_pjrt(&client.addressable_devices().unwrap()[0]).unwrap();
        let mesh = DeviceMesh::new(LogicalMesh::single_device(), vec![device]).unwrap();
        let replicated = Sharding::replicated(mesh.logical_mesh().clone(), 1);
        let vector_type = ArrayType::new_static(DataType::I32, [2]);
        let uncommitted =
            Array::from_host_buffer(&session, vector_type.clone(), None, None, values_to_bytes(&[1i32, 2])).unwrap();
        assert!(!uncommitted.is_committed());
        let execute = |options: CompilationOptions| {
            let double = crate::compile::<_, ArrayType, ArrayType>(
                |input| input.clone() + input,
                vector_type.clone(),
                &session,
                options,
            )
            .unwrap();
            let wrapper = crate::compile::<_, ArrayType, (ArrayType, ArrayType)>(
                |input| (double.call(input.clone()).unwrap(), input),
                vector_type.clone(),
                &session,
                CompilationOptions::new(mesh.clone()),
            )
            .unwrap();
            let (doubled, forwarded) = wrapper.executable().execute(&session, uncommitted.clone()).unwrap();
            [(doubled, vec![2i32, 4]), (forwarded, vec![1i32, 2])]
                .into_iter()
                .map(|(output, values)| {
                    output.block_until_ready().unwrap();
                    assert_eq!(output.mesh(), &mesh);
                    assert_eq!(output.sharding(), &replicated);
                    assert_eq!(
                        output.shards().iter().map(|shard| shard.shape().to_string()).collect::<Vec<_>>(),
                        ["[2]"]
                    );
                    assert_eq!(output.copy_to_host().unwrap().elements::<i32>().unwrap(), values);
                    output.is_committed()
                })
                .collect::<Vec<_>>()
        };

        // A call of a compiled function with a sharding override requests the placement of the boundary of that
        // function, like the shardings of a nested `jit` call in JAX, although a replicated override over an auto mesh
        // axis stages nothing. Every output of the calling function is therefore committed, including one that the
        // call does not produce.
        assert_eq!(
            execute(CompilationOptions::new(mesh.clone()).with_input_shardings(vec![replicated.clone()])),
            [true, true]
        );
        assert_eq!(
            execute(CompilationOptions::new(mesh.clone()).with_output_shardings(vec![replicated.clone()])),
            [true, true]
        );

        // A call without overrides requests nothing, so the outputs keep the rule for the commitment of the inputs.
        assert_eq!(execute(CompilationOptions::new(mesh.clone())), [false, false]);
    }

    #[test]
    fn test_session_execute_compiled_async_commits_outputs_on_multiple_devices() {
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let wide_mesh = two_device_mesh(client, MeshAxisType::Auto);
        let logical_mesh = LogicalMesh::new(vec![MeshAxis::new("x", 1, MeshAxisType::Auto).unwrap()]).unwrap();
        let named_narrow_mesh = DeviceMesh::new(logical_mesh, vec![wide_mesh.devices()[0]]).unwrap();
        let narrow_mesh = DeviceMesh::new(LogicalMesh::single_device(), vec![wide_mesh.devices()[0]]).unwrap();
        let uncommitted = Array::from_host_buffer(
            &session,
            ArrayType::new_static(DataType::F32, [2]),
            None,
            None,
            values_to_bytes(&[1f32, 2.]),
        )
        .unwrap();
        assert!(!uncommitted.is_committed());
        let execute = |mesh: &DeviceMesh| {
            let staged = stage::<_, ArrayType, (ArrayType, ArrayType)>(
                |input: ArrayCompilationTracer| (input.clone() + input.clone(), input),
                replicated_vector_type(mesh, 2),
                CompilationOptions::new(mesh.clone()),
            )
            .unwrap()
            .into_inner();
            let compiled: CompiledFunction<Session, Type, (Type, Type)> =
                staged.lower(&session).unwrap().compile(&session).unwrap();
            let (first, second) = compiled.executable().execute(&session, Value::Array(uncommitted.clone())).unwrap();
            let (first, second) = (program_array(&first), program_array(&second));
            assert_eq!(first.mesh(), mesh);
            assert_eq!(second.mesh(), mesh);
            assert_eq!(first.copy_to_host().unwrap().elements::<f32>().unwrap(), vec![2.0, 4.0]);
            assert_eq!(second.copy_to_host().unwrap().elements::<f32>().unwrap(), vec![1.0, 2.0]);
            (first.is_committed(), second.is_committed())
        };

        // A function on uncommitted inputs that requests no placement commits every output when it is compiled for
        // more than one device, as JAX commits every output of a computation over more than one device, and it keeps
        // the rule for the commitment of its inputs when it is compiled for the anonymous mesh of a single device. On a
        // named mesh of a single device, it commits every public output, as JAX does under `set_mesh`.
        assert_eq!(execute(&wide_mesh), (true, true));
        assert_eq!(execute(&narrow_mesh), (false, false));
        assert_eq!(execute(&named_narrow_mesh), (true, true));
    }

    #[test]
    fn test_session_execute_compiled_async_ignores_the_commitment_of_captures() {
        let client = cpu_client(1);
        let session = Session::builder().client(client).build().unwrap();
        let scalar_type = ArrayType::scalar(DataType::F32);
        let uncommitted =
            Array::from_host_buffer(&session, scalar_type.clone(), None, None, 1f32.to_ne_bytes().as_slice()).unwrap();
        let placement = Placement::new(uncommitted.mesh().clone(), uncommitted.sharding().clone()).unwrap();
        let committed = uncommitted.to_placement(&session, placement).unwrap();
        assert!(!uncommitted.is_committed());
        assert!(committed.is_committed());
        assert_ne!(RetainedArray::new(&uncommitted), RetainedArray::new(&committed));
        assert!(Arc::ptr_eq(uncommitted.shards()[0].buffer().unwrap(), committed.shards()[0].buffer().unwrap()));
        let execute = |first: &Array, second: &Array| {
            let (first, second) = (RetainedArray::new(first), RetainedArray::new(second));
            let staged = stage::<_, ArrayType, ArrayType>(
                move |input: ArrayCompilationTracer| {
                    let context = input.value().context().clone();
                    let first = context.lift(Constant::Session(first)).unwrap();
                    let second = context.lift(Constant::Session(second)).unwrap();
                    let first = ValueProjection::<ArrayType>::into_projected(first).unwrap();
                    let second = ValueProjection::<ArrayType>::into_projected(second).unwrap();
                    input + first + second
                },
                scalar_type.clone(),
                CompilationOptions::new(uncommitted.mesh().clone()),
            )
            .unwrap()
            .into_inner();
            let compiled: CompiledFunction<Session, Type, Type> =
                staged.lower(&session).unwrap().compile(&session).unwrap();
            let output = compiled.executable().execute(&session, Value::Array(uncommitted.clone())).unwrap();
            assert_eq!(program_array(&output).copy_to_host().unwrap().elements::<f32>().unwrap(), vec![3.0]);
            program_array(&output).is_committed()
        };

        // A capture never commits the outputs, whichever of two aliases of the same buffers the function captures
        // first, as JAX returns `jit(lambda x: x + c)(x)` uncommitted for an uncommitted `x` and a committed `c`, and
        // also after the second function reuses the executable of the first one from the cache.
        assert!(!execute(&uncommitted, &committed));
        assert!(!execute(&committed, &uncommitted));
        session.clear_cache();
        assert!(!execute(&committed, &uncommitted));
        assert!(!execute(&uncommitted, &committed));
        assert!(!execute(&uncommitted, &uncommitted));
    }

    #[test]
    fn test_session_execute_stateless_zero_identity_preserves_logical_type_and_canonical_value() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap().with_device_mesh(mesh.clone());
        let input_type = ArrayType::new(DataType::Zero, Shape::new(vec![Dimension::Static(3)]))
            .with_sharding(Sharding::replicated(mesh.logical_mesh().clone(), 1))
            .unwrap();
        let staged =
            stage::<_, ArrayType, ArrayType>(|input| input, input_type.clone(), CompilationOptions::new(mesh.clone()))
                .unwrap()
                .into_inner();
        let compiled: CompiledFunction<Session, Type, Type> =
            staged.lower(&session).unwrap().compile(&session).unwrap();
        assert_eq!(compiled.compiled_program().output_types(), std::slice::from_ref(&input_type));

        let donated_staged: StagedFunction<Session, Type, Type> = stage::<_, ArrayType, ArrayType>(
            |input| input,
            input_type.clone(),
            CompilationOptions::new(mesh.clone()).with_donation_flags(true),
        )
        .unwrap()
        .into_inner();
        let donated_lowered = donated_staged.lower(&session).unwrap();
        assert_eq!(donated_lowered.lowered_program().invocation().donation_flags(), &[false]);
        assert_eq!(
            session.compilation_key(compiled.lowered().lowered_program()).unwrap(),
            session.compilation_key(donated_lowered.lowered_program()).unwrap(),
        );

        // Boolean values retain executable `i1` inputs and outputs while the identity over the zero data type has an
        // empty executable signature. Their retained logical metadata also keeps their compilation identities distinct.
        let boolean_type = input_type.clone().with_data_type(DataType::Boolean);
        let boolean_staged: StagedFunction<Session, Type, Type> =
            stage::<_, ArrayType, ArrayType>(|input| input, boolean_type, CompilationOptions::new(mesh.clone()))
                .unwrap()
                .into_inner();
        let boolean_lowered = boolean_staged.lower(&session).unwrap();
        assert_ne!(
            session.compilation_key(compiled.lowered().lowered_program()).unwrap(),
            session.compilation_key(boolean_lowered.lowered_program()).unwrap(),
        );

        let input = Array::from_host_buffer(&session, input_type, mesh, None, []).unwrap();
        let output = compiled.executable().execute(&session, Value::Array(input)).unwrap();
        let Value::Array(output) = output else {
            panic!("array-only compiled function returned a first-class dimension");
        };
        assert_eq!(output.data_type(), DataType::Zero);
        assert!(output.addressable_shards().next().unwrap().buffer().is_none());
    }

    #[test]
    fn test_session_execute_stateless_projects_and_reconstructs_mixed_zero_signatures() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap().with_device_mesh(mesh.clone());
        let sharding = Sharding::replicated(mesh.logical_mesh().clone(), 1);
        let value_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(3)]))
            .with_sharding(sharding.clone())
            .unwrap();
        let zero_type = ArrayType::new(DataType::Zero, Shape::new(vec![Dimension::Static(3)]))
            .with_sharding(sharding)
            .unwrap();
        let options = CompilationOptions::new(mesh.clone()).with_donation_flags((false, true));
        let staged = stage::<_, (ArrayType, ArrayType), (ArrayType, ArrayType)>(
            |(value, zero)| (zero, value),
            (value_type.clone(), zero_type.clone()),
            options,
        )
        .unwrap()
        .into_inner();
        let lowered = staged.lower(&session).unwrap();
        assert!(lowered.lowered_program().stable_hlo().contains("func.func @main(%arg0: tensor<3xf32>"));
        let compiled: CompiledFunction<Session, (Type, Type), (Type, Type)> = lowered.compile(&session).unwrap();
        let value = Array::from_host_buffer(
            &session,
            value_type.clone(),
            mesh.clone(),
            None,
            values_to_bytes::<f32>(&[1.0, 2.0, 3.0]),
        )
        .unwrap();
        let zero = Array::from_host_buffer(&session, zero_type.clone(), mesh, None, []).unwrap();

        let (zero_output, value_output) =
            compiled.executable().execute(&session, (Value::Array(value), Value::Array(zero))).unwrap();
        let Value::Array(zero_output) = zero_output else {
            panic!("array-only compiled function returned a first-class dimension");
        };
        let Value::Array(value_output) = value_output else {
            panic!("array-only compiled function returned a first-class dimension");
        };

        assert_eq!(zero_output.r#type().as_ref(), &zero_type);
        assert!(zero_output.addressable_shards().next().unwrap().buffer().is_none());
        assert_eq!(value_output.r#type().as_ref(), &value_type);
        let value_bytes = value_output
            .addressable_shards()
            .next()
            .unwrap()
            .buffer()
            .unwrap()
            .copy_to_host(None)
            .unwrap()
            .r#await()
            .unwrap();
        assert_eq!(values_from_bytes::<f32>(value_bytes.as_slice()), vec![1.0, 2.0, 3.0]);
    }

    #[test]
    fn test_session_execute_program_bounded_dynamic_program_on_multiple_cpu_devices() {
        let client = cpu_client(4);
        let mesh = domain_mesh(client, "x", 4);
        let session = Session::builder().client(client).build().unwrap().with_device_mesh(mesh.clone());
        let sharding = Sharding::replicated(mesh.logical_mesh().clone(), 4);
        let rows = DimensionVariable::new("rows", DimensionBounds::new(1, Some(4)).unwrap());
        let columns = DimensionVariable::new("columns", DimensionBounds::new(2, Some(5)).unwrap());
        let depth = DimensionVariable::new("depth", DimensionBounds::new(4, Some(7)).unwrap());
        let declared_type = ArrayType::new(
            DataType::F32,
            Shape::new(vec![
                Dimension::Static(4),
                Dimension::Dynamic(rows),
                Dimension::Dynamic(columns),
                Dimension::Dynamic(depth),
            ]),
        )
        .with_sharding(sharding.clone())
        .unwrap();
        let staged = stage::<_, ArrayType, ArrayType>(
            |input| input.clone() + input,
            declared_type,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap()
        .into_inner();
        let compiled: CompiledFunction<Session, Type, Type> =
            staged.lower(&session).unwrap().compile(&session).unwrap();
        let executable_options = compiled
            .compiled_program()
            .invocation()
            .pjrt_compilation_options()
            .executable_build_options
            .as_ref()
            .unwrap();
        assert_eq!(executable_options.replica_count, 4);
        assert_eq!(executable_options.partition_count, 1);
        assert!(!executable_options.use_spmd_partitioning);
        assert!(!executable_options.use_shardy_partitioner);
        assert_eq!(
            compiled.compiled_program().execution_metadata().logical_output_metadata.as_ref().map(Vec::len),
            None
        );

        for shape in [[4usize, 2, 3, 5], [4, 3, 4, 6]] {
            let actual_type =
                ArrayType::new(DataType::F32, Shape::new(shape.into_iter().map(Dimension::Static).collect()))
                    .with_sharding(sharding.clone())
                    .unwrap();
            let values = (0..shape.iter().product()).map(|value| value as f32).collect::<Vec<_>>();
            let input = Array::from_host_buffer(
                &session,
                actual_type,
                mesh.clone(),
                None,
                values_to_bytes(values.as_slice()).as_slice(),
            )
            .unwrap();
            let output = compiled.executable().execute(&session, Value::Array(input)).unwrap();
            let Value::Array(output) = output else {
                panic!("array-only compiled function returned a first-class dimension");
            };
            output.block_until_ready().unwrap();

            assert_eq!(output.shape().as_slice(), shape.as_slice());
            assert_eq!(
                read_first_shard::<f32>(client, &output),
                values.iter().map(|value| value * 2.0).collect::<Vec<_>>()
            );
        }

        // The session caches the compiled function alone. The input that is below its bound is padded on the host,
        // which compiles nothing.
        assert_eq!(session.cached_program_count(), 1);

        // Dynamic tensor partitioning remains an explicit backend limitation rather than silently changing a user's
        // requested placement to replication. Types record no placement over auto mesh axes, so that placement is an
        // input sharding override.
        let extent = DimensionVariable::new("extent", DimensionBounds::new(1, Some(8)).unwrap());
        let dynamic_type =
            ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(4), Dimension::Dynamic(extent)]));
        let sharded = Sharding::new(
            mesh.logical_mesh().clone(),
            vec![ShardingDimension::sharded(["x"]), ShardingDimension::replicated()],
        )
        .unwrap();
        let staged = stage::<_, ArrayType, ArrayType>(
            |input| input.clone() + input,
            dynamic_type,
            CompilationOptions::new(mesh).with_input_shardings(vec![sharded]),
        )
        .unwrap()
        .into_inner();
        let Err(error) = staged.lower(&session) else {
            panic!("bounded-dynamic sharded program unexpectedly lowered");
        };
        assert_eq!(
            error.to_string(),
            "invalid compilation options: bounded-dynamic multi-device programs currently require fully replicated \
             shardings because Shardy rejects dynamic tensors",
        );
    }

    #[test]
    fn test_session_execute_program_data_derived_prefix_slice_at_multiple_extents() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap().with_device_mesh(mesh.clone());
        let input_sharding = Sharding::replicated(mesh.logical_mesh().clone(), 1);
        let mask_type = ArrayType::new(DataType::Boolean, Shape::new(vec![Dimension::Static(4)]))
            .with_sharding(input_sharding.clone())
            .unwrap();
        let values_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(4)]))
            .with_sharding(input_sharding)
            .unwrap();
        let count_variable = DimensionVariable::new("count", DimensionBounds::new(0, Some(5)).unwrap());

        // The mask determines a count on the device, the checked gateway turns that count into a bounded dimension, and
        // the slice returns that many leading values without a host readback.
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let mask = builder.add_input(mask_type.into());
        let values = builder.add_input(values_type.into());
        let mask = builder
            .add_instruction(
                ConvertElementTypeOperation::<ArrayType>::new(DataType::I64, false),
                Vec::new(),
                vec![mask],
                None,
            )
            .unwrap()[0];
        let count = builder
            .add_instruction(ReduceOperation::new(vec![0], ReductionKind::Sum), Vec::new(), vec![mask], None)
            .unwrap()[0];
        let count = builder
            .add_instruction(DimensionFromScalarOperation::new(count_variable.into()), Vec::new(), vec![count], None)
            .unwrap()[0];
        let start = builder.add_constant(Constant::Dimension(DimensionValue::constant(0).unwrap()));
        let output = builder
            .add_instruction(DynamicSliceOperation::<Type>::from_rank(1), Vec::new(), vec![values, start, count], None)
            .unwrap()[0];
        let program = builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder, Placeholder], vec![Placeholder])
            .unwrap();

        let lowered = session.lower_program(&program, 0, &CompilationOptions::new(mesh.clone())).unwrap();
        let compiled = session.compile_program(&lowered).unwrap();
        let values = || f32_vector(&session, &mesh, &[10.0, 20.0, 30.0, 40.0]);
        let execute = |mask: &[bool]| {
            session.execute_program(&compiled, vec![boolean_vector(&session, &mesh, mask), values()]).unwrap()
        };

        let two = execute(&[true, false, true, false]);
        assert_eq!(two[0].shape(), StaticShape::new(vec![2]));
        assert_eq!(read_first_shard::<f32>(client, &two[0]), vec![10.0, 20.0]);
        let four = execute(&[true, true, true, true]);
        assert_eq!(four[0].shape(), StaticShape::new(vec![4]));
        assert_eq!(read_first_shard::<f32>(client, &four[0]), vec![10.0, 20.0, 30.0, 40.0]);
    }

    #[test]
    fn test_session_execute_program_data_derived_prefix_slice_with_duplicate_and_equal_outputs() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap().with_device_mesh(mesh.clone());
        let input_sharding = Sharding::replicated(mesh.logical_mesh().clone(), 1);
        let mask_type = ArrayType::new(DataType::Boolean, Shape::new(vec![Dimension::Static(4)]))
            .with_sharding(input_sharding.clone())
            .unwrap();
        let values_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(4)]))
            .with_sharding(input_sharding)
            .unwrap();
        let count_variable = DimensionVariable::new("count", DimensionBounds::new(0, Some(5)).unwrap());

        // XLA merges bounded dynamic outputs that it proves equal and, on CPU, fills the duplicate output with a plain
        // copy that leaves its runtime size trailer at zero, while CUDA preserves the trailer. The program returns the
        // same prefix slice twice and then an equal slice built separately, which covers duplicate entry outputs and
        // outputs merged by XLA's CSE.
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let mask = builder.add_input(mask_type.into());
        let values = builder.add_input(values_type.into());
        let mask = builder
            .add_instruction(
                ConvertElementTypeOperation::<ArrayType>::new(DataType::I64, false),
                Vec::new(),
                vec![mask],
                None,
            )
            .unwrap()[0];
        let count = builder
            .add_instruction(ReduceOperation::new(vec![0], ReductionKind::Sum), Vec::new(), vec![mask], None)
            .unwrap()[0];
        let count = builder
            .add_instruction(DimensionFromScalarOperation::new(count_variable.into()), Vec::new(), vec![count], None)
            .unwrap()[0];
        let start = builder.add_constant(Constant::Dimension(DimensionValue::constant(0).unwrap()));
        let mut prefix = || {
            builder
                .add_instruction(
                    DynamicSliceOperation::<Type>::from_rank(1),
                    Vec::new(),
                    vec![values, start, count],
                    None,
                )
                .unwrap()[0]
        };
        let output = prefix();
        let equal_output = prefix();
        let program = builder
            .build::<Vec<Constant>, Vec<Constant>>(
                vec![output, output, equal_output],
                vec![Placeholder, Placeholder],
                vec![Placeholder; 3],
            )
            .unwrap();

        let lowered = session.lower_program(&program, 0, &CompilationOptions::new(mesh.clone())).unwrap();
        let compiled = session.compile_program(&lowered).unwrap();
        let values = || f32_vector(&session, &mesh, &[10.0, 20.0, 30.0, 40.0]);
        let execute = |mask: &[bool]| {
            session.execute_program(&compiled, vec![boolean_vector(&session, &mesh, mask), values()]).unwrap()
        };

        let two = execute(&[true, false, true, false]);
        assert_eq!(two.len(), 3);
        for output in &two {
            assert_eq!(output.shape(), StaticShape::new(vec![2]));
            assert_eq!(read_first_shard::<f32>(client, output), vec![10.0, 20.0]);
        }
        let four = execute(&[true, true, true, true]);
        assert_eq!(four.len(), 3);
        for output in &four {
            assert_eq!(output.shape(), StaticShape::new(vec![4]));
            assert_eq!(read_first_shard::<f32>(client, output), vec![10.0, 20.0, 30.0, 40.0]);
        }
    }

    #[test]
    fn test_session_execute_program_rejects_ordered_io_on_the_replica_path() {
        let client = cpu_client(2);
        let mesh = domain_mesh(client, "x", 2);
        let session = Session::builder().client(client).build().unwrap().with_device_mesh(mesh.clone());
        let extent = DimensionVariable::new("extent", DimensionBounds::new(1, Some(5)).unwrap());
        let size_type = replicated_scalar_type(&mesh, DataType::I64);
        let value_type = replicated_scalar_type(&mesh, DataType::F32);

        // The dynamic interior of this program selects the replica path, on which every device runs the whole
        // program and so prints the value itself.
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let size = builder.add_input(size_type.clone().into());
        let value = builder.add_input(value_type.clone().into());
        let value = builder
            .add_instruction(PrintOperation::<ArrayType>::new("value"), Vec::new(), vec![value], None)
            .unwrap()[0];
        let dimension = builder
            .add_instruction(DimensionFromScalarOperation::new(extent.into()), Vec::new(), vec![size], None)
            .unwrap()[0];
        let broadcast = builder
            .add_instruction(DynamicBroadcastOperation::new(Vec::new()), Vec::new(), vec![value, dimension], None)
            .unwrap()[0];
        let output = builder
            .add_instruction(ReduceOperation::new(vec![0], ReductionKind::Sum), Vec::new(), vec![broadcast], None)
            .unwrap()[0];
        let program = builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder; 2], vec![Placeholder])
            .unwrap();
        let lowered = session.lower_program(&program, 0, &CompilationOptions::new(mesh.clone())).unwrap();
        assert!(
            lowered
                .invocation()
                .pjrt_compilation_options()
                .executable_build_options
                .as_ref()
                .is_some_and(|options| options.replica_count == 2 && !options.use_shardy_partitioner),
        );
        let compiled = session.compile_program(&lowered).unwrap();

        // Replicas cannot order a print across the devices, so only prints that are ordered per device may run.
        let size =
            Array::from_host_buffer(&session, size_type, mesh.clone(), None, 3i64.to_ne_bytes().as_slice()).unwrap();
        let value =
            Array::from_host_buffer(&session, value_type, mesh, None, values_to_bytes::<f32>(&[2.0]).as_slice())
                .unwrap();
        assert!(matches!(
            session.execute_program(&compiled, vec![size, value]),
            Err(Error::Execution(ExecutionError::MissingDeviceOrderedEffect)),
        ));
    }

    #[test]
    fn test_session_prepare_execution_resources_validates_kernel_participants() {
        let client = execution_client();
        let mesh = domain_mesh(client, "device", 1);
        let session = Session::builder().client(client).build().unwrap();
        let input = f32_vector(&session, &mesh, &[2.0, 5.0]);
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let program_input = builder.add_input(input.r#type().into_owned().into());
        let source = builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![program_input], vec![Placeholder], vec![Placeholder])
            .unwrap();
        let lowered = session.lower_program(&source, 0, &CompilationOptions::new(mesh.clone())).unwrap();
        let program = session.compile_program(&lowered).unwrap();
        // Attach the same validated marker carried by executables with native kernels. The identity program isolates
        // submission admission from any backend-specific kernel compiler or custom-call handler.
        let program = program.with_kernel_execution_facts(Some(
            crate::kernels::KernelExecutionFacts::from_target(session.target().unwrap(), &mesh)
                .unwrap()
                .configuration_key()
                .unwrap(),
        ));
        let execution = session.execute_compiled_async(&program, vec![input.clone()]).unwrap();
        execution.fence().block_until_ready().unwrap();
        assert_eq!(read_first_shard::<f32>(client, &execution.output()[0]), vec![2.0, 5.0]);
        let program = program.with_mesh(
            DeviceMesh::new(
                mesh.logical_mesh().clone(),
                vec![Device::new(mesh.devices()[0].id(), client.process_index().unwrap() + 1)],
            )
            .unwrap(),
        );
        // A topology change cannot reach resharding, donation, or PJRT execution, and the retained input stays
        // readable.
        assert!(matches!(
            session.prepare_execution_resources(&program),
            Err(error)
                if matches!(error.downcast_custom::<crate::kernels::KernelEmbeddingError>(),
                    Some(crate::kernels::KernelEmbeddingError::Invalid { message })
                        if message == "cross-process kernel execution requires a qualified collective ordering and \
                                       completion contract"),
        ));
        assert_eq!(read_first_shard::<f32>(client, &input), vec![2.0, 5.0]);
    }

    #[test]
    fn test_session_prepare_compiled_execution_preserves_erased_input_producer_completion() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap().with_device_mesh(mesh.clone());
        let zero_type = ArrayType::new_static(DataType::Zero, [2]);
        let extent = DimensionVariable::new("extent", DimensionBounds::new(0, Some(5)).unwrap());
        // Exercise both the ordinary input projection and the branch that materializes bounded inputs. The failed
        // producer belongs to an erased input of the zero data type, so no input buffer can carry its failure.
        for value_type in
            [ArrayType::new_static(DataType::F32, [2]), ArrayType::new(DataType::F32, Shape::new(vec![extent.into()]))]
        {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let zero_input = builder.add_input(zero_type.clone().into());
            let value_input = builder.add_input(value_type.into());
            let program = builder
                .build::<Vec<Constant>, Vec<Constant>>(
                    vec![zero_input, value_input],
                    vec![Placeholder; 2],
                    vec![Placeholder; 2],
                )
                .unwrap();
            let lowered = session.lower_program(&program, 0, &CompilationOptions::new(mesh.clone())).unwrap();
            assert_eq!(lowered.invocation().boundary_mapping().input_mapping(), &[None, Some(0)]);
            let compiled = session.compile_program(&lowered).unwrap();
            let (event, promise) = client.event(()).unwrap();
            promise.set(Some(ryft_pjrt::Error::invalid_argument("erased producer failed"))).unwrap();
            let zero = Array::from_host_buffer(&session, zero_type.clone(), mesh.clone(), None, [])
                .unwrap()
                .with_execution_fence(ExecutionFence::new(vec![event]));
            let value = Array::from_host_buffer(
                &session,
                ArrayType::new_static(DataType::F32, [2]),
                mesh.clone(),
                None,
                values_to_bytes::<f32>(&[1.0, 2.0]),
            )
            .unwrap();
            assert!(matches!(
                session.execute_compiled_async(&compiled, vec![zero, value]),
                Err(Error::Pjrt(ryft_pjrt::Error::InvalidArgument { message, .. }))
                    if message == "erased producer failed",
            ));
        }
    }

    #[test]
    fn test_session_prepare_compiled_execution_rejects_inputs_of_another_client() {
        let client = cpu_client(1);
        let other_client = other_cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let other_session = Session::builder().client(other_client).build().unwrap();

        // Both clients number their only device 0 in process 0, so an array of the other client has the mesh, the
        // sharding, and the layout that an executable of this client expects, and nothing but its client tells it
        // apart from an array of this client.
        let foreign_mesh = domain_mesh(other_client, "x", 1);
        assert_eq!(foreign_mesh, mesh);
        let local = f32_scalar(&session, &mesh, 1.0);
        let foreign = f32_scalar(&other_session, &foreign_mesh, 2.0);
        let input_error = ExecutionError::InputClientMismatch { index: 0 };
        let capture_error = ExecutionError::CaptureClientMismatch { index: 0 };

        // A program with one capture and one public input, which enter it as hidden and public inputs.
        let scalar_type = replicated_scalar_type(&mesh, DataType::F32);
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let capture = builder.add_input(scalar_type.clone().into());
        let input = builder.add_input(scalar_type.clone().into());
        let program = builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![capture, input], vec![Placeholder; 2], vec![Placeholder; 2])
            .unwrap();
        let lowered = session.lower_program(&program, 1, &CompilationOptions::new(mesh.clone())).unwrap();
        let compiled = session.compile_program(&lowered).unwrap();
        for (inputs, expected) in [
            (vec![local.clone(), foreign.clone()], &input_error),
            (vec![foreign.clone(), local.clone()], &capture_error),
        ] {
            assert!(matches!(
                session.prepare_compiled_execution(&compiled, inputs.clone(), &[]),
                Err(Error::Execution(error)) if error.to_string() == expected.to_string(),
            ));
            assert!(matches!(
                session.execute_compiled_async(&compiled, inputs.clone()),
                Err(Error::Execution(error)) if error.to_string() == expected.to_string(),
            ));
            let values = inputs.into_iter().map(Value::Array).collect::<Vec<_>>();
            assert!(matches!(
                session.execute_statefully(&compiled, values).r#await(),
                Err(Error::Execution(error)) if error.to_string() == expected.to_string(),
            ));
        }

        // Direct and asynchronous executions of a compiled function reject the input the same way. An eager call runs
        // in the session of its first input, so the input of the other client comes second, and the placement decision
        // of the call rejects it with the error of an execution before anything moves.
        let add = crate::compile::<_, (ArrayType, ArrayType), ArrayType>(
            |(left, right)| left + right,
            (scalar_type.clone(), scalar_type.clone()),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let second_error = ExecutionError::InputClientMismatch { index: 1 };
        assert_eq!(
            add.executable().execute(&session, (local.clone(), foreign.clone())).unwrap_err().to_string(),
            second_error.to_string(),
        );
        assert_eq!(
            add.executable()
                .execute_async(&session, (local.clone(), foreign.clone()))
                .err()
                .unwrap()
                .to_string(),
            second_error.to_string(),
        );
        assert_eq!(
            add.call((local.clone(), foreign.clone())).unwrap_err(),
            ProgramError::InvalidArgument { message: second_error.to_string() },
        );

        // A stateful execution rejects a public input of the other client before it binds its references, which
        // keep their state.
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let reference = builder.add_input(Type::Reference(ReferenceType::new(scalar_type.clone())));
        let update = builder.add_input(Type::Array(scalar_type));
        builder
            .add_instruction(ReferenceAddUpdateOperation::new(), Vec::new(), vec![reference, update], None)
            .unwrap();
        let program: FlatProgram<Session> =
            builder.build::<Vec<Constant>, Vec<Constant>>(Vec::new(), vec![Placeholder; 2], Vec::new()).unwrap();
        let lowered = session.lower_program(&program, 1, &CompilationOptions::new(mesh.clone())).unwrap();
        let compiled = session.compile_program(&lowered).unwrap();
        let holder = ArrayReference::new(f32_scalar(&session, &mesh, 1.0));
        let reference = Value::Reference(crate::Reference::new(holder.clone(), session.clone()));
        assert!(matches!(
            session.execute_statefully(&compiled, vec![reference, Value::Array(foreign.clone())]).r#await(),
            Err(Error::Execution(error)) if error.to_string() == input_error.to_string(),
        ));
        assert_eq!(read_first_shard::<f32>(client, &holder.read().unwrap()), vec![1.0]);

        // Execution arguments that PJRT consumes directly reject an array of another client than the first one.
        let device_ids = [mesh.devices()[0].id()];
        assert!(matches!(
            ExecutionArguments::from_arrays(vec![local.clone(), foreign.clone()], &device_ids),
            Err(Error::Execution(ExecutionError::InputClientMismatch { index: 1 })),
        ));
        assert_eq!(read_first_shard::<f32>(other_client, &foreign), vec![2.0]);
    }

    #[test]
    fn test_session_prepare_compiled_execution_preserves_unreduced_shards_during_relayout() {
        let client = cpu_client(2);
        let mesh = two_device_mesh(client, MeshAxisType::Explicit);
        let session = Session::builder().client(client).build().unwrap();
        let sharding = Sharding::replicated(mesh.logical_mesh().clone(), 2).with_unreduced_axes(["x"]).unwrap();
        let shape = [2, 2];
        let input_type = ArrayType::new_static(DataType::F32, shape).with_sharding(sharding.clone()).unwrap();
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(input_type.clone().into());
        let program = builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![input], vec![Placeholder], vec![Placeholder])
            .unwrap();
        let lowered = session.lower_program(&program, 0, &CompilationOptions::new(mesh.clone())).unwrap();
        let compiled = session.compile_program(&lowered).unwrap();

        // Supply buffers in a different layout from the executable's, with no layout declared on the input type.
        let expected = compiled.execution_metadata().executable_input_types[0].layout().unwrap();
        let row_major = Layout::Tiled(TiledLayout::new(vec![1, 0], vec![]));
        let column_major = Layout::Tiled(TiledLayout::new(vec![0, 1], vec![]));
        let layout = if expected == &row_major { column_major } else { row_major }.to_pjrt().unwrap();
        let summands = [[1.0f32, 2.0, 3.0, 4.0], [10.0, 20.0, 30.0, 40.0]].map(|values| values_to_bytes(&values));
        let buffers = client
            .addressable_devices()
            .unwrap()
            .into_iter()
            .zip(&summands)
            .map(|(device, bytes)| {
                client
                    .buffer(
                        bytes.as_slice(),
                        BufferType::F32,
                        shape.map(|extent| extent as u64),
                        None,
                        device,
                        Some(layout.clone()),
                    )
                    .unwrap()
            })
            .collect();
        let input = Array::from_addressable_buffers(&session, input_type, mesh, None, buffers).unwrap();
        let prepared = session.prepare_compiled_execution(&compiled, vec![input], &[]).unwrap();

        let input = &prepared.inputs[0];
        assert_eq!(input.layout(), Some(expected));
        assert_eq!(input.sharding(), &sharding);
        for (shard, bytes) in input.addressable_shards().zip(summands) {
            assert_eq!(shard.copy_to_host_bytes().unwrap(), bytes);
        }
    }

    #[test]
    fn test_session_prepare_compiled_execution_preserves_auto_axis_shards_during_relayout() {
        let client = cpu_client(2);
        let mesh = two_device_mesh(client, MeshAxisType::Auto);
        let session = Session::builder().client(client).build().unwrap();
        let sharding = Sharding::new(
            mesh.logical_mesh().clone(),
            vec![ShardingDimension::sharded(["x"]), ShardingDimension::replicated()],
        )
        .unwrap();
        let input_type = ArrayType::new_static(DataType::U8, [4, 4]);
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(input_type.clone().into());
        let program = builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![input], vec![Placeholder], vec![Placeholder])
            .unwrap();
        let options = CompilationOptions::new(mesh.clone()).with_input_shardings(vec![sharding.clone()]);
        let lowered = session.lower_program(&program, 0, &options).unwrap();
        let compiled = session.compile_program(&lowered).unwrap();

        // Supply row shards in column-major order, which differs from the executable's, with no layout declared on the
        // input type, whose sharding does not record the split along the auto axis `x`. Each shard is converted on its
        // own, so the input keeps the split instead of being uploaded again as replicated.
        let expected = compiled.execution_metadata().executable_input_types[0].layout().unwrap();
        assert_eq!(expected, &Layout::Tiled(TiledLayout::new(vec![1, 0], vec![])));
        let column_major = Layout::Tiled(TiledLayout::new(vec![0, 1], vec![])).to_pjrt().unwrap();
        let buffers = client
            .addressable_devices()
            .unwrap()
            .into_iter()
            .zip([(0..8).collect::<Vec<u8>>(), (8..16).collect::<Vec<u8>>()])
            .map(|(device, bytes)| {
                client
                    .buffer(bytes.as_slice(), BufferType::U8, [2, 4], None, device, Some(column_major.clone()))
                    .unwrap()
            })
            .collect();
        let input =
            Array::from_addressable_buffers(&session, input_type, mesh, Some(sharding.clone()), buffers).unwrap();
        let prepared = session.prepare_compiled_execution(&compiled, vec![input], &[]).unwrap();

        let input = &prepared.inputs[0];
        input.block_until_ready().unwrap();
        assert_eq!(input.layout(), Some(expected));
        assert_eq!(input.sharding(), &sharding);
        assert_eq!(
            input.addressable_shards().map(|shard| shard.shape().to_string()).collect::<Vec<_>>(),
            vec!["[2, 4]", "[2, 4]"],
        );
        assert_eq!(
            input.addressable_shards().map(|shard| shard.copy_to_host_bytes().unwrap()).collect::<Vec<_>>(),
            vec![(0..8).collect::<Vec<u8>>(), (8..16).collect::<Vec<u8>>()],
        );
    }

    #[test]
    fn test_session_prepare_compiled_execution_rejects_reduction_state_over_auto_axes() {
        let client = cpu_client(2);
        let mesh = two_device_mesh(client, MeshAxisType::Auto);
        let session = Session::builder().client(client).build().unwrap();
        let scalar_type = ArrayType::scalar(DataType::F32);
        let replicated = Sharding::replicated(mesh.logical_mesh().clone(), 0);
        let input = |sharding: &Sharding| {
            let buffers = client
                .addressable_devices()
                .unwrap()
                .into_iter()
                .zip([1.0f32, 2.0])
                .map(|(device, value)| {
                    client.buffer(value.to_ne_bytes().as_slice(), BufferType::F32, [], None, device, None).unwrap()
                })
                .collect();
            Array::from_addressable_buffers(
                &session,
                scalar_type.clone(),
                mesh.clone(),
                Some(sharding.clone()),
                buffers,
            )
            .unwrap()
        };
        let function = crate::compile::<_, ArrayType, ArrayType>(
            |x: ArrayCompilationTracer| x.place(&None::<Placement>, None).unwrap(),
            scalar_type.clone(),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let reference = builder.add_input(Type::Reference(ReferenceType::new(scalar_type.clone())));
        let update = builder.add_input(Type::Array(scalar_type.clone()));
        builder
            .add_instruction(ReferenceAddUpdateOperation::new(), Vec::new(), vec![reference, update], None)
            .unwrap();
        let output =
            builder.add_instruction(ReferenceReadOperation::new(), Vec::new(), vec![reference], None).unwrap()[0];
        let program: FlatProgram<Session> = builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder; 2], vec![Placeholder])
            .unwrap();
        let lowered = session.lower_program(&program, 1, &CompilationOptions::new(mesh.clone())).unwrap();
        let stateful = session.compile_program(&lowered).unwrap();

        // A pending sum over the auto axis cannot cross the boundary of an executable compiled for the type of the
        // input, whichever path executes it, so it is rejected before any reshard is attempted.
        let unreduced = input(&replicated.clone().with_unreduced_axes(["x"]).unwrap());
        let is_rejected = |result: Result<(), Error>| {
            matches!(
                result,
                Err(Error::Execution(ExecutionError::UnreducedAutoAxisInput { index: 0, axes }))
                    if axes == vec!["x".to_string()],
            )
        };
        assert!(is_rejected(function.executable().execute(&session, unreduced.clone()).map(|_| ())));
        assert!(is_rejected(function.executable().execute_async(&session, unreduced.clone()).map(|_| ())));
        let holder = ArrayReference::new(f32_scalar(&session, &mesh, 1.0));
        let reference = Value::Reference(crate::Reference::new(holder.clone(), session.clone()));
        let stateful_inputs = vec![reference.clone(), Value::Array(unreduced)];
        assert!(is_rejected(session.execute_statefully(&stateful, stateful_inputs).r#await().map(|_| ())));
        assert_eq!(read_first_shard::<f32>(client, &holder.read().unwrap()), vec![1.0]);
        let message = "public input #0 is unreduced along the mesh axes [\"x\"], which the executable cannot receive \
                       because a staged type does not record a pending reduction over auto mesh axes; reduce the \
                       input (e.g., with `Array::to_placement` onto a sharding without unreduced axes), or place it \
                       over explicit mesh axes, before passing it to a compiled function or an eager operation";
        let error = ExecutionError::UnreducedAutoAxisInput { index: 0, axes: vec!["x".to_string()] };
        assert_eq!(error.to_string(), message);

        // An eager call moves its input to the boundary of its callee before it compiles anything, and the same
        // admission rule rejects it there.
        assert!(matches!(
            function.call(input(&replicated.clone().with_unreduced_axes(["x"]).unwrap())),
            Err(ProgramError::InvalidArgument { message: actual }) if actual == message,
        ));

        // An eager operation receives its inputs placed as their runtime arrays are, but the types of the values that
        // its program computes from them cannot record such a reduction either, so the same admission rule rejects
        // such an input of every eager operation that compiles a program, whether the eager dispatch cache of the
        // session already holds that program or not. A placement without a target compiles nothing and returns the
        // value as it is, and a placement of the array onto a sharding without unreduced axes completes the reduction.
        let unreduced = input(&replicated.clone().with_unreduced_axes(["x"]).unwrap());
        for _ in 0..2 {
            assert_eq!(
                unreduced.clone().sin().map(|_| ()),
                Err(ProgramError::InvalidArgument { message: message.to_string() }),
            );
        }
        assert_eq!(unreduced.clone().place(&None::<Placement>, None).unwrap().sharding(), unreduced.sharding());
        let placement = Placement::new(mesh.clone(), replicated.clone()).unwrap();
        let reduced = unreduced.to_placement(&session, placement).unwrap();
        assert_eq!(reduced.sharding(), &replicated);
        assert_eq!(reduced.copy_to_host_bytes().unwrap(), 3f32.to_ne_bytes().to_vec());

        // A captured array is admitted by the same rule as a public input, for a pending sum, maximum, or minimum
        // alike, whether the function is compiled for the mesh of the array or for a mesh of another topology (here,
        // one device), so that placing it on the mesh of the function never completes its reduction silently. Its
        // placement is known when the function is compiled, so compilation rejects it. An input in the same state is
        // rejected by a function compiled for a mesh of another topology too, by a direct execution for its committed
        // devices, which it checks first, and by an eager call, which runs on those devices, for its reduction.
        let single_device_mesh = DeviceMesh::new(LogicalMesh::single_device(), vec![mesh.devices()[0]]).unwrap();
        for kind in [UnreducedKind::Sum, UnreducedKind::Max, UnreducedKind::Min] {
            let pending = replicated.clone().with_unreduced_axes(["x"]).unwrap().with_unreduced_kind(kind).unwrap();
            for function_mesh in [mesh.clone(), single_device_mesh.clone()] {
                let compiled = crate::CompiledFunction::<ArrayType, ArrayType>::compile(
                    |_, captures: Vec<ArrayCompilationTracer>, x: ArrayCompilationTracer| {
                        Ok(x.add(&captures[0]).unwrap())
                    },
                    vec![input(&pending)],
                    scalar_type.clone(),
                    &session,
                    CompilationOptions::new(function_mesh.clone()),
                );
                assert!(
                    matches!(
                        compiled,
                        Err(Error::Execution(ExecutionError::UnreducedAutoAxisCapture { index: 0, ref axes }))
                            if *axes == vec!["x".to_string()],
                    ),
                    "{kind:?} on {:?}: {:?}",
                    function_mesh.logical_mesh(),
                    compiled.map(|_| ()),
                );
            }
        }
        let other_topology = crate::compile::<_, ArrayType, ArrayType>(
            |x: ArrayCompilationTracer| x.place(&None::<Placement>, None).unwrap(),
            scalar_type.clone(),
            &session,
            CompilationOptions::new(single_device_mesh),
        )
        .unwrap();
        let unreduced = input(&replicated.clone().with_unreduced_axes(["x"]).unwrap());
        assert!(matches!(
            other_topology.executable().execute(&session, unreduced.clone()),
            Err(Error::Execution(ExecutionError::CommittedInputDeviceMismatch { index: 0, ref actual, ref expected }))
                if *actual == vec![0, 1] && *expected == vec![0],
        ));
        assert!(matches!(
            other_topology.call(unreduced),
            Err(ProgramError::InvalidArgument { message: actual }) if actual == message,
        ));

        // A value that is reduced along the auto axis is replicated along it, which is what the executable expects.
        let reduced = input(&replicated.with_reduced_axes(["x"]).unwrap());
        let output = function.executable().execute(&session, reduced.clone()).unwrap();
        assert_eq!(output.copy_to_host_bytes().unwrap(), 1f32.to_ne_bytes().to_vec());
        let outputs = session.execute_statefully(&stateful, vec![reference, Value::Array(reduced)]).r#await().unwrap();
        assert_eq!(read_first_shard::<f32>(client, program_array(&outputs[0])), vec![2.0]);
    }

    #[test]
    fn test_session_prepare_compiled_execution_converts_declared_layouts_of_admitted_pending_reductions() {
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let column_major = Layout::Tiled(TiledLayout::new(vec![0, 1], vec![]));
        let contributions = [(0..4).map(|value| value as f32).collect::<Vec<_>>(), vec![10.0, 20.0, 30.0, 40.0]];
        let sums = vec![10.0, 21.0, 32.0, 43.0];
        for axis_type in [MeshAxisType::Auto, MeshAxisType::Explicit] {
            let mesh = two_device_mesh(client, axis_type);
            let replicated = Sharding::replicated(mesh.logical_mesh().clone(), 2);
            let pending = replicated.clone().with_unreduced_axes(["x"]).unwrap();
            let logical_type = ArrayType::new_static(DataType::F32, [2, 2]);
            let input_type = match axis_type {
                MeshAxisType::Explicit => logical_type.clone().with_sharding(pending.clone()).unwrap(),
                _ => logical_type.clone(),
            };

            // The input override states the pending sum with which the input arrives, which the executable admits, and
            // the input declares a layout that differs from the one that the executable expects.
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let program_input = builder.add_input(input_type.into());
            let program = builder
                .build::<Vec<Constant>, Vec<Constant>>(vec![program_input], vec![Placeholder], vec![Placeholder])
                .unwrap();
            let options = CompilationOptions::new(mesh.clone()).with_input_shardings(vec![pending.clone()]);
            let compiled = session.compile_program(&session.lower_program(&program, 0, &options).unwrap()).unwrap();
            assert_ne!(compiled.execution_metadata().executable_input_types[0].layout(), Some(&column_major));
            let shards = mesh
                .devices()
                .iter()
                .zip(&contributions)
                .map(|(device, values)| (device.id(), Arc::<[u8]>::from(values_to_bytes(values.as_slice()))));
            let input = Array::from_host_shards(
                &session,
                logical_type.with_layout(column_major.clone()),
                mesh.clone(),
                Some(pending.clone()),
                shards,
            )
            .unwrap();

            // The storage of each shard is converted on its own, so the input keeps its contributions and the
            // executable completes the sum over the auto axis where the input enters and keeps it over the explicit
            // axis, whose type records it.
            let prepared = session.prepare_compiled_execution(&compiled, vec![input.clone()], &[]).unwrap();
            let converted = &prepared.inputs[0];
            assert_eq!(converted.sharding(), &pending);
            assert_eq!(converted.layout(), compiled.execution_metadata().executable_input_types[0].layout());
            assert_eq!(
                converted.addressable_shards().map(|shard| shard.copy_to_host_bytes().unwrap()).collect::<Vec<_>>(),
                contributions.iter().map(|values| values_to_bytes(values.as_slice())).collect::<Vec<_>>(),
            );
            let output = session.execute_program(&compiled, vec![input.clone()]).unwrap().pop().unwrap();
            let expected_sharding = match axis_type {
                MeshAxisType::Explicit => &pending,
                _ => &replicated,
            };
            assert_eq!(output.sharding(), expected_sharding);
            assert_eq!(output.copy_to_host().unwrap().elements::<f32>().unwrap(), sums);

            // Placing the input through borrowing and consuming placements agrees, as both complete the sum on the
            // devices.
            let target = Placement::new(mesh.clone(), replicated.clone()).unwrap();
            let borrowed = input.to_placement(&session, target.clone()).unwrap();
            let consumed = input.into_placement(&session, target).unwrap();
            assert_eq!(borrowed.copy_to_host().unwrap().elements::<f32>().unwrap(), sums);
            assert_eq!(consumed.copy_to_host().unwrap().elements::<f32>().unwrap(), sums);
        }
    }

    #[test]
    fn test_session_prepare_compiled_execution_admits_inputs_without_executable_inputs() {
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        for device_count in [1, 2] {
            let axis = MeshAxis::new("d", device_count, MeshAxisType::Auto).unwrap();
            let client_devices = client.addressable_devices().unwrap();
            let devices = client_devices.iter().take(device_count).map(|device| Device::from_pjrt(device).unwrap());
            let devices = devices.collect::<Vec<_>>();
            let mesh = DeviceMesh::new(LogicalMesh::new(vec![axis]).unwrap(), devices).unwrap();
            let replicated = Sharding::replicated(mesh.logical_mesh().clone(), 0);
            let zero_type = ArrayType::scalar(DataType::Zero).with_sharding(replicated.clone()).unwrap();
            let identity = crate::compile::<_, ArrayType, ArrayType>(
                |x: ArrayCompilationTracer| x,
                zero_type.clone(),
                &session,
                CompilationOptions::new(mesh.clone()),
            )
            .unwrap();
            let input = |sharding: &Sharding| {
                let shards = mesh.devices().iter().map(|device| (device.id(), Arc::<[u8]>::from([])));
                Array::from_host_shards(&session, zero_type.clone(), mesh.clone(), Some(sharding.clone()), shards)
                    .unwrap()
            };

            // An input of the zero data type has no executable input, but it is admitted like one that has one, so
            // a pending sum over an auto axis is rejected as an eager call of the same function rejects it, rather than
            // returned with its reduction state erased.
            let pending = input(&replicated.clone().with_unreduced_axes(["d"]).unwrap());
            let error = ExecutionError::UnreducedAutoAxisInput { index: 0, axes: vec!["d".to_string()] };
            assert!(matches!(
                identity.executable().execute(&session, pending.clone()),
                Err(Error::Execution(ref actual)) if actual.to_string() == error.to_string(),
            ));
            assert_eq!(
                identity.call(pending).map(|_| ()),
                Err(ProgramError::InvalidArgument { message: error.to_string() }),
            );

            // A value without reduction state is admitted and returned as the canonical zero.
            let output = identity.executable().execute(&session, input(&replicated)).unwrap();
            assert_eq!(output.sharding(), &replicated);
            assert_eq!(output.data_type(), DataType::Zero);
        }
    }

    #[test]
    fn test_session_prepare_compiled_execution_relayouts_only_mismatching_shards_without_waiting() {
        let client = cpu_client(2);
        let mesh = two_device_mesh(client, MeshAxisType::Auto);
        let session = Session::builder().client(client).build().unwrap();
        let sharding = Sharding::new(
            mesh.logical_mesh().clone(),
            vec![ShardingDimension::sharded(["x"]), ShardingDimension::replicated()],
        )
        .unwrap();
        let input_type = ArrayType::new_static(DataType::U8, [4, 4]);
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(input_type.clone().into());
        let program = builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![input], vec![Placeholder], vec![Placeholder])
            .unwrap();
        let options = CompilationOptions::new(mesh.clone()).with_input_shardings(vec![sharding.clone()]);
        let lowered = session.lower_program(&program, 0, &options).unwrap();
        let compiled = session.compile_program(&lowered).unwrap();
        let expected = compiled.execution_metadata().executable_input_types[0].layout().unwrap().clone();
        assert_eq!(expected, Layout::Tiled(TiledLayout::new(vec![1, 0], vec![])));

        // The first row shard is ready in column-major order, and the second one is still pending in the row-major
        // order of the executable. The source also carries the execution fence of its producer.
        let devices = client.addressable_devices().unwrap();
        let column_major = Layout::Tiled(TiledLayout::new(vec![0, 1], vec![])).to_pjrt().unwrap();
        let first = client
            .buffer(
                (0..8).collect::<Vec<u8>>().as_slice(),
                BufferType::U8,
                [2, 4],
                None,
                devices[0].clone(),
                Some(column_major),
            )
            .unwrap();
        let specification = BufferSpecification::new(BufferType::U8, [2u64, 4]);
        let manager = client
            .host_to_device_transfer_manager(vec![specification], devices[1].default_memory().unwrap())
            .unwrap();
        let second = manager.retrieve_buffer(0).unwrap();
        let (producer, producer_promise) = client.event(()).unwrap();
        let input =
            Array::from_addressable_buffers(&session, input_type, mesh, Some(sharding.clone()), vec![first, second])
                .unwrap()
                .with_execution_fence(ExecutionFence::new(vec![producer]));
        let second = Arc::clone(input.addressable_shards().nth(1).unwrap().buffer().unwrap());

        // Preparation returns before the pending shard has its data, so a caller that supplies that data only after
        // preparation returns can proceed. The pending shard already has the expected layout and is kept as it is.
        let (sender, receiver) = mpsc::channel();
        let preparing_session = session.clone();
        let preparing_compiled = compiled.clone();
        std::thread::spawn(move || {
            let prepared = preparing_session.prepare_compiled_execution(&preparing_compiled, vec![input], &[]);
            sender.send(prepared.map(|prepared| prepared.inputs.into_iter().next().unwrap())).unwrap();
        });
        let input = receiver.recv_timeout(Duration::from_secs(60)).unwrap().unwrap();
        assert_eq!(input.layout(), Some(&expected));
        assert_eq!(input.sharding(), &sharding);
        assert_eq!(input.r#type().memory(), Memory::Device);
        assert_eq!(
            input.addressable_shards().map(|shard| shard.shape().to_string()).collect::<Vec<_>>(),
            vec!["[2, 4]", "[2, 4]"],
        );
        assert!(Arc::ptr_eq(input.addressable_shards().nth(1).unwrap().buffer().unwrap(), &second));
        assert_eq!(input.execution_fence().unwrap().is_ready(), Ok(false));

        // Once the pending shard and the producer complete, the converted input holds the values of both shards and
        // reports the failure of the producer of its source.
        manager
            .transfer_data(0, Arc::new((8..16).collect::<Vec<u8>>()), 0, true)
            .unwrap()
            .r#await()
            .unwrap();
        assert_eq!(
            input.addressable_shards().map(|shard| shard.copy_to_host_bytes().unwrap()).collect::<Vec<_>>(),
            vec![(0..8).collect::<Vec<u8>>(), (8..16).collect::<Vec<u8>>()],
        );
        producer_promise.set(Some(ryft_pjrt::Error::aborted("producer failed"))).unwrap();
        assert!(matches!(
            input.block_until_ready(),
            Err(Error::Pjrt(ryft_pjrt::Error::Aborted { message, .. })) if message == "producer failed",
        ));
    }

    #[test]
    fn test_session_execute_compiled_async_carries_failures_of_input_producers() {
        let client = cpu_client(2);
        let mesh = two_device_mesh(client, MeshAxisType::Auto);
        let session = Session::builder().client(client).build().unwrap();
        let sharding = Sharding::new(
            mesh.logical_mesh().clone(),
            vec![ShardingDimension::sharded(["x"]), ShardingDimension::replicated()],
        )
        .unwrap();
        let input_type = ArrayType::new_static(DataType::U8, [4, 4]);
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(input_type.clone().into());
        let program = builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![input], vec![Placeholder], vec![Placeholder])
            .unwrap();
        let options = CompilationOptions::new(mesh.clone()).with_input_shardings(vec![sharding.clone()]);
        let lowered = session.lower_program(&program, 0, &options).unwrap();
        let compiled = session.compile_program(&lowered).unwrap();

        // As in `test_session_prepare_compiled_execution_relayouts_only_mismatching_shards_without_waiting`, the input
        // holds shards in another layout than the executable's, which preparation converts, and the fence of a
        // producer that fails after the execution was submitted, while every buffer of the input succeeds. Only the
        // fence carries that failure, so the outputs of the execution must carry it as well.
        let devices = client.addressable_devices().unwrap();
        let column_major = Layout::Tiled(TiledLayout::new(vec![0, 1], vec![])).to_pjrt().unwrap();
        let failing_input = || {
            let buffers = devices
                .iter()
                .zip([(0..8).collect::<Vec<u8>>(), (8..16).collect::<Vec<u8>>()])
                .map(|(device, bytes)| {
                    client
                        .buffer(
                            bytes.as_slice(),
                            BufferType::U8,
                            [2, 4],
                            None,
                            device.clone(),
                            Some(column_major.clone()),
                        )
                        .unwrap()
                })
                .collect();
            let (producer, producer_promise) = client.event(()).unwrap();
            let input = Array::from_addressable_buffers(
                &session,
                input_type.clone(),
                mesh.clone(),
                Some(sharding.clone()),
                buffers,
            )
            .unwrap()
            .with_execution_fence(ExecutionFence::new(vec![producer]));
            (input, producer_promise)
        };
        let is_producer_failure = |result: Result<(), Error>| match result {
            Err(Error::Pjrt(ryft_pjrt::Error::Aborted { message, .. })) => message == "producer failed",
            _ => false,
        };

        // The synchronous path returns outputs whose readiness and readback report the failure.
        let (input, producer_promise) = failing_input();
        let outputs = session.execute_program(&compiled, vec![input]).unwrap();
        producer_promise.set(Some(ryft_pjrt::Error::aborted("producer failed"))).unwrap();
        assert!(is_producer_failure(outputs[0].block_until_ready()));
        assert!(is_producer_failure(outputs[0].copy_to_host().map(|_| ())));

        // The asynchronous path returns a fence that reports it as well.
        let (input, producer_promise) = failing_input();
        let execution = session.execute_compiled_async(&compiled, vec![input]).unwrap();
        producer_promise.set(Some(ryft_pjrt::Error::aborted("producer failed"))).unwrap();
        assert!(is_producer_failure(execution.fence().block_until_ready().map_err(Error::from)));
        assert!(is_producer_failure(execution.output()[0].block_until_ready()));

        // The stateful path reports it through the completion of the invocation and the state of its references.
        let scalar_type = replicated_scalar_type(&mesh, DataType::F32);
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let reference = builder.add_input(Type::Reference(ReferenceType::new(scalar_type.clone())));
        let update = builder.add_input(Type::Array(scalar_type));
        builder
            .add_instruction(ReferenceAddUpdateOperation::new(), Vec::new(), vec![reference, update], None)
            .unwrap();
        let output =
            builder.add_instruction(ReferenceReadOperation::new(), Vec::new(), vec![reference], None).unwrap()[0];
        let program: FlatProgram<Session> = builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder; 2], vec![Placeholder])
            .unwrap();
        let lowered = session.lower_program(&program, 1, &CompilationOptions::new(mesh.clone())).unwrap();
        let compiled = session.compile_program(&lowered).unwrap();
        let holder = ArrayReference::new(f32_scalar(&session, &mesh, 1.0));
        let reference = Value::Reference(crate::Reference::new(holder.clone(), session.clone()));
        let (producer, producer_promise) = client.event(()).unwrap();
        let update = f32_scalar(&session, &mesh, 2.0).with_execution_fence(ExecutionFence::new(vec![producer]));
        let execution = session.execute_statefully(&compiled, vec![reference, Value::Array(update)]);
        producer_promise.set(Some(ryft_pjrt::Error::aborted("producer failed"))).unwrap();
        assert!(matches!(
            execution.r#await(),
            Err(Error::Execution(ExecutionError::AsynchronousFailure { reason })) if &*reason == "producer failed",
        ));
        assert!(matches!(
            holder.read().unwrap_err().downcast_custom::<ReferenceError>(),
            Some(ReferenceError::ExecutionPoisoned { reason }) if reason == "producer failed",
        ));
    }

    #[test]
    fn test_session_execute_pjrt_buffers_withholds_effects_from_failed_inputs() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let (session, prints) = session_with_print_capture(client).unwrap();
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(replicated_scalar_type(&mesh, DataType::F32).into());
        builder
            .add_instruction(PrintOperation::<ArrayType>::new("value"), vec![], vec![input], None)
            .unwrap();
        let program = builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![input], vec![Placeholder], vec![Placeholder])
            .unwrap();
        let lowered = session.lower_program(&program, 0, &CompilationOptions::new(mesh.clone())).unwrap();
        let compiled = session.compile_program(&lowered).unwrap();

        // The input has healthy buffers and a failed fence, as an array whose value comparison across processes
        // failed has. No entry point prints it, each returns the failure, and the barrier of its effect scope reports
        // it. Before, every entry point printed `value: 41.0` and the barriers succeeded.
        let failed_input = |session: &Session| {
            let (event, promise) = client.event(()).unwrap();
            promise.set(Some(ryft_pjrt::Error::failed_precondition("values differ"))).unwrap();
            f32_scalar(session, &mesh, 41.0).with_execution_fence(ExecutionFence::new(vec![event]))
        };
        let results = {
            let entry_points: [&dyn Fn(&Session) -> Result<(), String>; 4] = [
                &|scope| {
                    let outputs = scope.execute_program(&compiled, vec![failed_input(scope)]);
                    outputs.map(|_| ()).map_err(|error| error.to_string())
                },
                &|scope| {
                    let execution = scope.execute_compiled_async(&compiled, vec![failed_input(scope)]);
                    execution.map(|_| ()).map_err(|error| error.to_string())
                },
                &|scope| failed_input(scope).print("value").map(|_| ()).map_err(|error| error.to_string()),
                &|scope| {
                    let printed = failed_input(scope).print_with_effect_class("value", EffectClass::UnorderedIo);
                    printed.map(|_| ()).map_err(|error| error.to_string())
                },
            ];
            entry_points
                .iter()
                .map(|entry_point| {
                    let scope = session.with_new_effect_scope();
                    let result = entry_point(&scope);
                    (result, scope.effects_barrier().map_err(|error| error.to_string()))
                })
                .collect::<Vec<_>>()
        };
        let lines = prints.take_lines();
        let barrier_failure = "submission 0: values differ; call `effects_barrier()` again if more work was submitted, \
                               then `acknowledge_effect_errors()` to recover once affected work is complete";
        assert_eq!(lines, Vec::<String>::new());
        assert_eq!(results, vec![(Err("values differ".to_string()), Err(barrier_failure.to_string())); 4]);
    }

    #[test]
    fn test_session_reshard_inputs_if_needed() {
        let client = cpu_client(4);
        let mesh = domain_mesh(client, "x", 4);
        let session = Session::builder().client(client).build().unwrap().with_device_mesh(mesh.clone());
        let replicated = Sharding::replicated(mesh.logical_mesh().clone(), 1);
        let sharded = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let device_values = |array: &Array| {
            array
                .shards()
                .iter()
                .map(|shard| {
                    let bytes = shard.buffer().unwrap().copy_to_host(None).unwrap().r#await().unwrap();
                    values_from_bytes::<f32>(bytes.as_slice())
                })
                .collect::<Vec<_>>()
        };

        // An input that already has the expected sharding passes through.
        let input = f32_vector(&session, &mesh, &[1., 2., 3., 4.]);
        let inputs = session
            .reshard_inputs_if_needed(&mesh, std::slice::from_ref(&replicated), vec![input.clone()])
            .unwrap();
        assert_eq!(inputs, vec![input.clone()]);

        // An input on one device of the mesh is placed on every device by copying its shard, which compiles nothing.
        let single_device_mesh = DeviceMesh::new(
            LogicalMesh::new(vec![MeshAxis::new("x", 1, MeshAxisType::Auto).unwrap()]).unwrap(),
            vec![mesh.devices()[0]],
        )
        .unwrap();
        let single_device_input = f32_vector(&session, &single_device_mesh, &[1., 2., 3., 4.]);
        let inputs = session
            .reshard_inputs_if_needed(
                &mesh,
                &[replicated.clone(), replicated],
                vec![input.clone(), single_device_input.clone()],
            )
            .unwrap();
        assert_eq!(inputs[0], input);
        assert_eq!(inputs[1].r#type(), input.r#type());
        assert_eq!(inputs[1].mesh(), &mesh);
        assert!(Arc::ptr_eq(
            inputs[1].shards()[0].buffer().unwrap(),
            single_device_input.shards()[0].buffer().unwrap(),
        ));
        assert_eq!(device_values(&inputs[1]), vec![vec![1., 2., 3., 4.]; 4]);
        assert_eq!(session.cached_program_count(), 0);

        // An input whose shards have to be sliced goes through a compiled reshard.
        let inputs = session.reshard_inputs_if_needed(&mesh, std::slice::from_ref(&sharded), vec![input]).unwrap();
        assert_eq!(inputs[0].sharding(), &sharded);
        assert_eq!(device_values(&inputs[0]), vec![vec![1.], vec![2.], vec![3.], vec![4.]]);
        assert_eq!(session.cached_program_count(), 1);

        // An input with the expected sharding on a mesh that lists the devices in another order holds each slice on
        // another device, so its shards are moved to the devices that the program expects them on.
        let reversed_mesh =
            DeviceMesh::new(mesh.logical_mesh().clone(), mesh.devices().iter().rev().copied().collect()).unwrap();
        let reversed_input = Array::from_host_buffer(
            &session,
            ArrayType::new_static(DataType::F32, [4]),
            reversed_mesh.clone(),
            Some(sharded.clone()),
            values_to_bytes(&[1f32, 2., 3., 4.]),
        )
        .unwrap();
        assert_eq!(reversed_input.sharding(), &sharded);
        let inputs = session
            .reshard_inputs_if_needed(&mesh, std::slice::from_ref(&sharded), vec![reversed_input])
            .unwrap();
        assert_eq!(inputs[0].mesh(), &mesh);
        assert_eq!(device_values(&inputs[0]), vec![vec![1.], vec![2.], vec![3.], vec![4.]]);
        assert_eq!(session.cached_program_count(), 1);
    }

    #[test]
    fn test_session_materialize_bounded_dynamic_inputs() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let declared_type = bounded_vector_type(Sharding::replicated(mesh.logical_mesh().clone(), 1));
        let boundary_mapping = MlirProgramBoundaryMapping::new(std::slice::from_ref(&declared_type), &[]);

        // An input that is already at its bound is passed through with its storage, followed by its extent scalar.
        let exact_type = replicated_vector_type(&mesh, 8);
        let exact_values = values_to_bytes::<f32>(&[0.0; 8]);
        let exact =
            Array::from_host_buffer(&session, exact_type.clone(), mesh.clone(), None, exact_values.as_slice()).unwrap();
        let at_bound = session
            .materialize_bounded_dynamic_inputs(
                &mesh,
                &boundary_mapping,
                std::slice::from_ref(&declared_type),
                std::slice::from_ref(&exact_type),
                vec![exact.clone()],
            )
            .unwrap();
        assert_eq!(at_bound.len(), 2);
        assert_eq!(at_bound[0], exact);
        assert_eq!(at_bound[1].copy_to_host().unwrap().elements::<i32>().unwrap(), vec![8]);

        // A smaller input is padded with zeros after its elements up to the bound, and its extent scalar records its
        // actual extent.
        let smaller_type = replicated_vector_type(&mesh, 4);
        let smaller_values = values_to_bytes::<f32>(&[1.0, 2.0, 3.0, 4.0]);
        let smaller =
            Array::from_host_buffer(&session, smaller_type.clone(), mesh.clone(), None, smaller_values.as_slice())
                .unwrap();
        let padded = session
            .materialize_bounded_dynamic_inputs(
                &mesh,
                &boundary_mapping,
                std::slice::from_ref(&declared_type),
                std::slice::from_ref(&smaller_type),
                vec![smaller.clone()],
            )
            .unwrap();
        assert_eq!(padded.len(), 2);
        assert_eq!(
            padded[0].copy_to_host().unwrap().elements::<f32>().unwrap(),
            vec![1.0, 2.0, 3.0, 4.0, 0.0, 0.0, 0.0, 0.0],
        );
        assert_eq!(padded[1].copy_to_host().unwrap().elements::<i32>().unwrap(), vec![4]);

        // An input with this little storage at its bound is padded on the host, so the session compiled nothing.
        assert_eq!(session.cached_program_count(), 0);

        // The padded array and the extent scalar are owned by the result alone. The source array retains neither, so
        // the source can still donate its buffers, and dropping the result releases both.
        assert!(padded[0].has_unique_shard_buffers());
        assert!(smaller.has_unique_shard_buffers());
        let live_arrays = session.array_statistics().live_arrays;
        drop(padded);
        assert_eq!(session.array_statistics().live_arrays, live_arrays - 2);
    }

    #[test]
    fn test_session_materialize_bounded_dynamic_inputs_pads_every_bounded_input() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let declared_type = bounded_vector_type(Sharding::replicated(mesh.logical_mesh().clone(), 1));
        let left_type = replicated_vector_type(&mesh, 4);
        let right_type = replicated_vector_type(&mesh, 2);
        let left_values = values_to_bytes::<f32>(&[1.0, 2.0, 3.0, 4.0]);
        let right_values = values_to_bytes::<f32>(&[5.0, 6.0]);
        let left =
            Array::from_host_buffer(&session, left_type.clone(), mesh.clone(), None, left_values.as_slice()).unwrap();
        let right =
            Array::from_host_buffer(&session, right_type.clone(), mesh.clone(), None, right_values.as_slice()).unwrap();
        let declared_types = [declared_type.clone(), declared_type];
        let boundary_mapping = MlirProgramBoundaryMapping::new(&declared_types, &[]);

        // The padded inputs come first, in input order, followed by one extent scalar per bounded dimension.
        let padded = session
            .materialize_bounded_dynamic_inputs(
                &mesh,
                &boundary_mapping,
                &declared_types,
                &[left_type, right_type],
                vec![left, right],
            )
            .unwrap();
        assert_eq!(padded.len(), 4);
        assert_eq!(
            padded[0].copy_to_host().unwrap().elements::<f32>().unwrap(),
            vec![1.0, 2.0, 3.0, 4.0, 0.0, 0.0, 0.0, 0.0],
        );
        assert_eq!(
            padded[1].copy_to_host().unwrap().elements::<f32>().unwrap(),
            vec![5.0, 6.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        );
        assert_eq!(padded[2].copy_to_host().unwrap().elements::<i32>().unwrap(), vec![4]);
        assert_eq!(padded[3].copy_to_host().unwrap().elements::<i32>().unwrap(), vec![2]);
    }

    #[test]
    fn test_session_materialize_bounded_dynamic_inputs_pads_sharded_inputs() {
        let client = cpu_client(4);
        // Executable signatures record placement over explicit mesh axes only, so the sharded input uses one.
        let mesh = DeviceMesh::new(
            LogicalMesh::new(vec![MeshAxis::new("x", 4, MeshAxisType::Explicit).unwrap()]).unwrap(),
            client
                .addressable_devices()
                .unwrap()
                .iter()
                .map(|device| Device::from_pjrt(device).unwrap())
                .collect(),
        )
        .unwrap();
        let session = Session::builder().client(client).build().unwrap();
        let sharding = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let declared_type = bounded_vector_type(sharding.clone());
        let actual_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(4)]))
            .with_sharding(sharding)
            .unwrap();
        let source_values = values_to_bytes::<f32>(&[1.0, 2.0, 3.0, 4.0]);
        let source =
            Array::from_host_buffer(&session, actual_type.clone(), mesh.clone(), None, source_values.as_slice())
                .unwrap();
        let boundary_mapping = MlirProgramBoundaryMapping::new(std::slice::from_ref(&declared_type), &[]);

        // The padded array keeps the sharding of the input over the four devices.
        let padded = session
            .materialize_bounded_dynamic_inputs(
                &mesh,
                &boundary_mapping,
                &[declared_type],
                &[actual_type],
                vec![source],
            )
            .unwrap();
        assert_eq!(
            padded[0].copy_to_host().unwrap().elements::<f32>().unwrap(),
            vec![1.0, 2.0, 3.0, 4.0, 0.0, 0.0, 0.0, 0.0],
        );
        assert_eq!(padded[0].shards().len(), 4);
        assert_eq!(padded[0].shards()[0].shape(), StaticShape::new(vec![2]));
    }

    #[test]
    fn test_session_materialize_bounded_dynamic_inputs_pads_inputs_above_the_limit_on_their_devices() {
        let client = cpu_client(4);
        let mesh = DeviceMesh::new(
            LogicalMesh::new(vec![MeshAxis::new("x", 4, MeshAxisType::Explicit).unwrap()]).unwrap(),
            client
                .addressable_devices()
                .unwrap()
                .iter()
                .map(|device| Device::from_pjrt(device).unwrap())
                .collect(),
        )
        .unwrap();
        let sharding = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();

        // The storage of the input at its bound, which is eight `f32` elements, is one byte above the limit.
        let session = Session::builder().client(client).host_padding_byte_limit(31).build().unwrap();
        let declared_type = bounded_vector_type(sharding.clone());
        let actual_type = ArrayType::new_static(DataType::F32, [4]).with_sharding(sharding).unwrap();
        let source_values = values_to_bytes::<f32>(&[1.0, 2.0, 3.0, 4.0]);
        let source =
            Array::from_host_buffer(&session, actual_type.clone(), mesh.clone(), None, source_values.as_slice())
                .unwrap();
        let boundary_mapping = MlirProgramBoundaryMapping::new(std::slice::from_ref(&declared_type), &[]);
        let padded = session
            .materialize_bounded_dynamic_inputs(
                &mesh,
                &boundary_mapping,
                &[declared_type],
                &[actual_type],
                vec![source],
            )
            .unwrap();
        assert_eq!(
            padded[0].copy_to_host().unwrap().elements::<f32>().unwrap(),
            vec![1.0, 2.0, 3.0, 4.0, 0.0, 0.0, 0.0, 0.0],
        );
        assert_eq!(padded[0].shards().len(), 4);

        // The padding runs on the four devices as an eager operation, whose program the session caches.
        assert_eq!(session.cached_program_count(), 1);
    }

    #[test]
    fn test_session_materialize_bounded_dynamic_inputs_propagates_input_failures() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let declared_type = bounded_vector_type(Sharding::replicated(mesh.logical_mesh().clone(), 1));
        let boundary_mapping = MlirProgramBoundaryMapping::new(std::slice::from_ref(&declared_type), &[]);

        // The input has healthy buffers and a failed fence. Its padded copy is handed out before the input is read
        // back and reports the failure of the input to whatever waits for it.
        let (event, promise) = client.event(()).unwrap();
        promise.set(Some(ryft_pjrt::Error::failed_precondition("values differ"))).unwrap();
        let failed = f32_vector(&session, &mesh, &[1.0, 2.0]).with_execution_fence(ExecutionFence::new(vec![event]));
        let actual_type = failed.r#type().into_owned();
        let padded = session
            .materialize_bounded_dynamic_inputs(
                &mesh,
                &boundary_mapping,
                std::slice::from_ref(&declared_type),
                std::slice::from_ref(&actual_type),
                vec![failed],
            )
            .unwrap();
        assert_eq!(padded[0].shape(), StaticShape::new(vec![8]));
        assert_eq!(padded[0].block_until_ready().map_err(|error| error.to_string()), Err("values differ".to_string()));
    }

    #[test]
    fn test_session_materialize_bounded_dynamic_inputs_pads_every_axis() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let sharding = Sharding::replicated(mesh.logical_mesh().clone(), 2);
        let declared_type = ArrayType::new(
            DataType::I32,
            Shape::new(vec![
                DimensionVariable::new("rows", DimensionBounds::new(0, Some(4)).unwrap()).into(),
                DimensionVariable::new("columns", DimensionBounds::new(0, Some(5)).unwrap()).into(),
            ]),
        )
        .with_sharding(sharding.clone())
        .unwrap();
        let actual_type = ArrayType::new_static(DataType::I32, [2, 2]).with_sharding(sharding).unwrap();
        let values = values_to_bytes::<i32>(&[1, 2, 3, 4]);
        let input =
            Array::from_host_buffer(&session, actual_type.clone(), mesh.clone(), None, values.as_slice()).unwrap();
        let boundary_mapping = MlirProgramBoundaryMapping::new(std::slice::from_ref(&declared_type), &[]);

        // The elements stay at the origin and zeros follow them along every axis, with one extent scalar per axis.
        let padded = session
            .materialize_bounded_dynamic_inputs(&mesh, &boundary_mapping, &[declared_type], &[actual_type], vec![input])
            .unwrap();
        assert_eq!(padded.len(), 3);
        assert_eq!(padded[0].shape(), StaticShape::new(vec![3, 4]));
        assert_eq!(
            padded[0].copy_to_host().unwrap().elements::<i32>().unwrap(),
            vec![1, 2, 0, 0, 3, 4, 0, 0, 0, 0, 0, 0]
        );
        assert_eq!(padded[1].copy_to_host().unwrap().elements::<i32>().unwrap(), vec![2]);
        assert_eq!(padded[2].copy_to_host().unwrap().elements::<i32>().unwrap(), vec![2]);
    }

    #[test]
    fn test_session_materialize_bounded_dynamic_inputs_pads_inputs_in_host_memory() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let replicated = Sharding::replicated(mesh.logical_mesh().clone(), 1);

        // A session with the first limit pads the input on the host and one with the second limit on its device.
        let limits = [usize::MAX, 0];
        let memories = [Memory::Host { pinned: true }, Memory::Host { pinned: false }];
        for (limit, memory) in limits.into_iter().flat_map(|limit| memories.map(|memory| (limit, memory))) {
            let session = Session::builder().client(client).host_padding_byte_limit(limit).build().unwrap();
            let declared_type = bounded_vector_type(replicated.clone()).with_memory(memory);
            let identity = crate::compile::<_, ArrayType, ArrayType>(
                |x: ArrayCompilationTracer| x,
                declared_type.clone(),
                &session,
                CompilationOptions::new(mesh.clone()),
            )
            .unwrap();
            let input = |extent: usize| {
                let values = (0..extent).map(|value| value as f32 + 1.0).collect::<Vec<_>>();
                let r#type = replicated_vector_type(&mesh, extent);
                let array = Array::from_host_buffer(&session, r#type, mesh.clone(), None, values_to_bytes(&values));
                array.unwrap().to_placement(&session, memory).unwrap()
            };

            // An input below its bound is padded into the memory that it is in, by an upload into that memory or by
            // a padding value that lives in it, as `Pad` requires, like an input at its bound is passed as it is.
            for extent in [8, 3] {
                let output = identity.executable().execute(&session, input(extent)).unwrap();
                assert_eq!(output.r#type().memory(), memory);
                assert_eq!(
                    output.copy_to_host().unwrap().elements::<f32>().unwrap(),
                    (0..extent).map(|value| value as f32 + 1.0).collect::<Vec<_>>(),
                );
            }

            // An input above its bound is rejected.
            let above = input(9);
            let message =
                format!("runtime input type `{}` does not refine declared type `{}`", above.r#type(), declared_type);
            assert_eq!(
                identity.executable().execute(&session, above).map(|_| ()).map_err(|error| error.to_string()),
                Err(message),
            );
        }
    }

    #[test]
    fn test_session_materialize_bounded_dynamic_inputs_rejects_pending_reductions_below_their_bounds() {
        // An input with a pending sum is passed as it is at its bound and rejected below it, over an auto axis and
        // over an explicit one alike, with one error that names the limit. Before, padding admitted the input again
        // over the auto axis and combined its pending sum with a replicated padding value over the explicit axis, and
        // each rejected it with an error of its own.
        let client = cpu_client(1);
        let session = Session::builder().client(client).build().unwrap();
        for axis_type in [MeshAxisType::Auto, MeshAxisType::Explicit] {
            let logical_mesh = LogicalMesh::new(vec![MeshAxis::new("q", 1, axis_type).unwrap()]).unwrap();
            let mesh = domain_mesh(client, "q", 1);
            let mesh = DeviceMesh::new(logical_mesh.clone(), mesh.devices().to_vec()).unwrap();
            let pending = Sharding::replicated(logical_mesh, 1).with_unreduced_axes(["q"]).unwrap();
            let typed = |r#type: ArrayType| match axis_type {
                MeshAxisType::Explicit => r#type.with_sharding(pending.clone()).unwrap(),
                _ => r#type,
            };
            let extent = DimensionVariable::new("extent", DimensionBounds::new(1, Some(5)).unwrap());
            let declared_type = typed(ArrayType::new(DataType::F32, Shape::new(vec![extent.into()])));
            let identity = crate::compile::<_, ArrayType, ArrayType>(
                |x: ArrayCompilationTracer| x,
                declared_type,
                &session,
                CompilationOptions::new(mesh.clone()).with_input_shardings(vec![pending.clone()]),
            )
            .unwrap();
            let execute = |extent: usize| {
                let values = (0..extent).map(|value| value as f32 + 1.0).collect::<Vec<_>>();
                let shards = [(mesh.devices()[0].id(), Arc::<[u8]>::from(values_to_bytes(&values)))];
                let r#type = typed(ArrayType::new_static(DataType::F32, [extent]));
                let input = Array::from_host_shards(&session, r#type, mesh.clone(), Some(pending.clone()), shards);
                identity
                    .executable()
                    .execute(&session, input.unwrap())
                    .map(|output| output.copy_to_host().unwrap().elements::<f32>().unwrap())
                    .map_err(|error| error.to_string())
            };
            let message = format!(
                "bounded-dynamic executable input 0 has runtime shape [2] below its bound [4] and reaches padding with \
                 a pending reduction along the mesh axes {:?} (its own or one that the input sharding of the function \
                 introduces), which padding does not support; pass it at its bound, or complete its reduction and \
                 declare the input without one",
                pending.unreduced_axes(),
            );
            assert_eq!(
                (execute(4), execute(2)),
                (Ok(vec![1.0, 2.0, 3.0, 4.0]), Err(Error::from(ProgramError::InvalidArgument { message }).to_string())),
                "{axis_type:?}",
            );
        }
    }

    #[test]
    fn test_session_prepare_compiled_execution_places_split_inputs_before_padding_them() {
        // A bounded identity compiled for replicated inputs receives its input split over two devices. Every
        // length below the bound is placed on the replicated sharding before it is padded, as an eager call places
        // it, so the uneven lengths `1` and `3` also return their values through both entry points. Before, direct
        // execution padded the uneven split first and failed to compile it.
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        for axis_type in [MeshAxisType::Auto, MeshAxisType::Explicit] {
            let logical_mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, axis_type).unwrap()]).unwrap();
            let mesh = DeviceMesh::new(logical_mesh.clone(), domain_mesh(client, "x", 2).devices().to_vec()).unwrap();
            let split = Sharding::new(logical_mesh, vec![ShardingDimension::sharded(["x"])]).unwrap();
            let extent = DimensionVariable::new("n", DimensionBounds::new(1, Some(5)).unwrap());
            let identity = crate::compile::<_, ArrayType, ArrayType>(
                |x: ArrayCompilationTracer| x,
                ArrayType::new(DataType::F32, Shape::new(vec![extent.into()])),
                &session,
                CompilationOptions::new(mesh.clone()),
            )
            .unwrap();
            for length in 1..=4usize {
                let values = (0..length).map(|value| value as f32 + 1.0).collect::<Vec<_>>();
                let input = Array::from_host_buffer(
                    &session,
                    ArrayType::new_static(DataType::F32, [length]),
                    mesh.clone(),
                    Some(split.clone()),
                    values_to_bytes(&values),
                )
                .unwrap();
                let executed = identity.executable().execute(&session, input.clone()).unwrap();
                let called = identity.call(input).unwrap();
                assert_eq!(
                    (
                        executed.copy_to_host().unwrap().elements::<f32>().unwrap(),
                        called.copy_to_host().unwrap().elements::<f32>().unwrap(),
                    ),
                    (values.clone(), values),
                    "{axis_type:?} {length}",
                );
            }
        }
    }

    #[test]
    fn test_session_prepare_compiled_execution_rejects_pending_reductions_introduced_below_bounds() {
        // A bounded identity whose input sharding has a pending sum over a singleton auto axis receives a replicated
        // input without one. At the bound both entry points return its values. Below it direct execution rejects the
        // input before placing it, with an error that names the input sharding of the function. Before, it placed the
        // input on the pending sum and padding told the caller to complete a reduction that the input never had. An
        // eager call places the input on the input sharding before it executes, so the input arrives with the pending
        // sum and keeps the error of the register entry "A bounded-dynamic input with a pending reduction arrives at
        // its bound".
        let client = cpu_client(1);
        let session = Session::builder().client(client).build().unwrap();
        let logical_mesh = LogicalMesh::new(vec![MeshAxis::new("x", 1, MeshAxisType::Auto).unwrap()]).unwrap();
        let mesh = DeviceMesh::new(logical_mesh.clone(), domain_mesh(client, "x", 1).devices().to_vec()).unwrap();
        let pending = Sharding::replicated(logical_mesh, 1).with_unreduced_axes(["x"]).unwrap();
        let extent = DimensionVariable::new("n", DimensionBounds::new(1, Some(5)).unwrap());
        let identity = crate::compile::<_, ArrayType, ArrayType>(
            |x: ArrayCompilationTracer| x,
            ArrayType::new(DataType::F32, Shape::new(vec![extent.into()])),
            &session,
            CompilationOptions::new(mesh.clone()).with_input_shardings(vec![pending.clone()]),
        )
        .unwrap();
        for length in 1..=4usize {
            let values = (0..length).map(|value| value as f32 + 1.0).collect::<Vec<_>>();
            let input = Array::from_host_buffer(
                &session,
                ArrayType::new_static(DataType::F32, [length]),
                mesh.clone(),
                None,
                values_to_bytes(&values),
            )
            .unwrap();
            let executed = identity
                .executable()
                .execute(&session, input.clone())
                .map(|output| output.copy_to_host().unwrap().elements::<f32>().unwrap())
                .map_err(|error| error.to_string());
            let called = identity
                .call(input)
                .map(|output| output.copy_to_host().unwrap().elements::<f32>().unwrap())
                .map_err(|error| error.to_string());
            let expected = if length == 4 {
                (Ok(values.clone()), Ok(values))
            } else {
                let introduced = format!(
                    "bounded-dynamic executable input 0 has runtime shape [{length}] below its bound [4], and the \
                     input sharding of the function introduces a pending reduction along the mesh axes {:?}, which \
                     padding does not support; pass it at its bound or declare the input without the pending \
                     reduction",
                    pending.unreduced_axes(),
                );
                let arrived = format!(
                    "bounded-dynamic executable input 0 has runtime shape [{length}] below its bound [4] and reaches \
                     padding with a pending reduction along the mesh axes {:?} (its own or one that the input sharding \
                     of the function introduces), which padding does not support; pass it at its bound, or complete \
                     its reduction and declare the input without one",
                    pending.unreduced_axes(),
                );
                (
                    Err(Error::from(ProgramError::InvalidArgument { message: introduced }).to_string()),
                    Err(Error::from(ProgramError::InvalidArgument { message: arrived }).to_string()),
                )
            };
            assert_eq!((executed, called), expected, "{length}");
        }
    }

    #[test]
    fn test_session_prepare_compiled_execution_builds_zero_space_carriers_on_receiving_placement() {
        // An uncommitted input of the zero data type on device 0 is passed to a bounded identity whose input
        // sharding replicates it on a mesh of other devices. Both entry points return the same committed zero there,
        // at the bound and below it. Before, direct execution built the carrier of the input on its own mesh and
        // failed with a mesh mismatch.
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let mut devices = domain_mesh(client, "q", 2).devices().to_vec();
        devices.reverse();
        for (device_count, axis_type) in [(1, MeshAxisType::Explicit), (1, MeshAxisType::Auto), (2, MeshAxisType::Auto)]
        {
            let logical_mesh = LogicalMesh::new(vec![MeshAxis::new("q", device_count, axis_type).unwrap()]).unwrap();
            let mesh = DeviceMesh::new(logical_mesh.clone(), devices[..device_count].to_vec()).unwrap();
            let replicated = Sharding::replicated(logical_mesh, 1);
            let extent = DimensionVariable::new("n", DimensionBounds::new(1, Some(5)).unwrap());
            let identity = crate::compile::<_, ArrayType, ArrayType>(
                |x: ArrayCompilationTracer| x,
                ArrayType::new(DataType::Zero, Shape::new(vec![extent.into()])),
                &session,
                CompilationOptions::new(mesh.clone()).with_input_shardings(vec![replicated.clone()]),
            )
            .unwrap();
            let observe = |output: Array| (output.r#type().into_owned(), output.mesh().clone(), output.is_committed());
            for length in [2usize, 4] {
                let input =
                    Array::from_host_buffer(&session, ArrayType::new_static(DataType::Zero, [length]), None, None, [])
                        .unwrap();
                let expected = (
                    ArrayType::new_static(DataType::Zero, [length]).with_sharding(replicated.clone()).unwrap(),
                    mesh.clone(),
                    true,
                );
                let executed = identity.executable().execute(&session, input.clone()).map(observe);
                let called = identity.call(input).map(observe);
                assert_eq!(
                    (executed.map_err(|error| error.to_string()), called.map_err(|error| error.to_string())),
                    (Ok(expected.clone()), Ok(expected)),
                    "{device_count} {axis_type:?} {length}",
                );
            }
        }
    }

    #[test]
    fn test_session_prepare_compiled_execution_serves_missing_local_replicas() {
        // An `f32[4]` replicated over two devices is imported with the buffer of the first device only. An executable
        // reads the buffer of every device of this process, so preparation copies the replica of the first device to
        // the second, and both entry points return the four elements. Before, both rejected the absent buffer, because
        // an input whose mesh and sharding match skipped preparation. A split input whose second half has no
        // buffer on this process has no replica to serve it and keeps that error.
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let mesh = two_device_mesh(client, MeshAxisType::Auto);
        let devices = client.addressable_devices().unwrap();
        let second_device_id = devices[1].id().unwrap();
        let vector_type = ArrayType::new_static(DataType::F32, [4]);
        let replicated = Sharding::replicated(mesh.logical_mesh().clone(), 1);
        let split = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let missing = format!("input array #0 has no addressable shard for device {second_device_id}");
        for (sharding, values, expected) in
            [(replicated, vec![1f32, 2., 3., 4.], Ok(vec![1f32, 2., 3., 4.])), (split, vec![1f32, 2.], Err(missing))]
        {
            let identity = crate::compile::<_, ArrayType, ArrayType>(
                |x: ArrayCompilationTracer| x,
                vector_type.clone(),
                &session,
                CompilationOptions::new(mesh.clone()).with_input_shardings(vec![sharding.clone()]),
            )
            .unwrap();
            let bytes = values_to_bytes(&values);
            let dimensions = [values.len() as u64];
            let buffer = client
                .buffer(bytes.as_slice(), BufferType::F32, dimensions, None, devices[0].clone(), None)
                .unwrap();
            let input = Array::from_addressable_buffers(
                &session,
                vector_type.clone(),
                mesh.clone(),
                Some(sharding),
                vec![buffer],
            )
            .unwrap();
            let read = |output: Array| values_from_bytes::<f32>(&output.copy_to_host_bytes().unwrap());
            let executed = identity.executable().execute(&session, input.clone()).map(read);
            let called = identity.call(input).map(read);
            assert_eq!(
                (executed.map_err(|error| error.to_string()), called.map_err(|error| error.to_string())),
                (expected.clone(), expected),
            );
        }

        // On a 2x2 mesh, an `f32[4]` imported with the buffers of the devices at `y = 1` only holds one local replica
        // of every tile, and of every contribution of a pending sum along `x`. An identity that takes it replicated
        // from split, split from replicated, or with the same pending sum serves the missing buffers from those
        // replicas, through a compiled reshard for the first two and directly for the third. Before, the compiled
        // reshard rejected the absent buffers, and the matching input with a pending sum kept them absent.
        let client = cpu_client(4);
        let session = Session::builder().client(client).build().unwrap();
        let devices = client.addressable_devices().unwrap();
        let axes = vec![
            MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap(),
            MeshAxis::new("y", 2, MeshAxisType::Auto).unwrap(),
        ];
        let logical_mesh = LogicalMesh::new(axes).unwrap();
        let mesh_devices = devices.iter().map(|device| Device::from_pjrt(device).unwrap()).collect();
        let mesh = DeviceMesh::new(logical_mesh.clone(), mesh_devices).unwrap();
        let replicated = Sharding::replicated(logical_mesh.clone(), 1);
        let split = Sharding::new(logical_mesh, vec![ShardingDimension::sharded(["x"])]).unwrap();
        let sum = replicated.clone().with_unreduced_axes(["x"]).unwrap();
        let cases = [
            (&replicated, &split, [[1f32, 2., 3., 4.], [1., 2., 3., 4.]], vec![1f32, 2., 3., 4.]),
            (&split, &replicated, [[1., 2., 0., 0.], [3., 4., 0., 0.]], vec![1., 2., 3., 4.]),
            (&sum, &sum, [[1., 2., 3., 4.], [5., 6., 7., 8.]], vec![6., 8., 10., 12.]),
        ];
        for (source, expected_sharding, tiles, expected) in cases {
            let identity = crate::compile::<_, ArrayType, ArrayType>(
                |x: ArrayCompilationTracer| x,
                vector_type.clone(),
                &session,
                CompilationOptions::new(mesh.clone()).with_input_shardings(vec![expected_sharding.clone()]),
            )
            .unwrap();
            let length = if source == &split { 2 } else { 4 };
            let buffers = [1, 3]
                .into_iter()
                .map(|index| {
                    let bytes = values_to_bytes(&tiles[index / 2][..length]);
                    let (device, dimensions) = (devices[index].clone(), [length as u64]);
                    client.buffer(bytes.as_slice(), BufferType::F32, dimensions, None, device, None).unwrap()
                })
                .collect();
            let (r#type, sharding) = (vector_type.clone(), Some(source.clone()));
            let input = Array::from_addressable_buffers(&session, r#type, mesh.clone(), sharding, buffers).unwrap();
            let read = |output: Array| values_from_bytes::<f32>(&output.copy_to_host_bytes().unwrap());
            let executed = identity.executable().execute(&session, input.clone()).map(read);
            let called = identity.call(input).map(read);
            assert_eq!(
                (executed.map_err(|error| error.to_string()), called.map_err(|error| error.to_string())),
                (Ok(expected.clone()), Ok(expected)),
                "{source:?} -> {expected_sharding:?}",
            );
        }

        // A column-major `f32[4, 2]` split along `x` with the buffers of the devices at `y = 1`, for an identity that
        // takes it replicated on a differently named mesh over the same devices, is gathered on its own mesh, which
        // first serves the missing buffers from the local replicas of the same tiles. Before, the gather rejected them.
        let renamed_axes = vec![
            MeshAxis::new("q", 2, MeshAxisType::Explicit).unwrap(),
            MeshAxis::new("r", 2, MeshAxisType::Auto).unwrap(),
        ];
        let renamed = DeviceMesh::new(LogicalMesh::new(renamed_axes).unwrap(), mesh.devices().to_vec()).unwrap();
        let layout = Layout::Tiled(TiledLayout::new(vec![0, 1], Vec::new()));
        let matrix_type = ArrayType::new_static(DataType::F32, [4, 2]).with_layout(layout);
        let replicated = Sharding::replicated(renamed.logical_mesh().clone(), 2);
        let identity = crate::compile::<_, ArrayType, ArrayType>(
            |x: ArrayCompilationTracer| x,
            matrix_type.clone(),
            &session,
            CompilationOptions::new(renamed).with_input_shardings(vec![replicated]),
        )
        .unwrap();
        let rows = vec![ShardingDimension::sharded(["x"]), ShardingDimension::Replicated];
        let rows = Sharding::new(mesh.logical_mesh().clone(), rows).unwrap();
        let values = (1..=8).map(|value| value as f32).collect::<Vec<_>>();
        let (r#type, sharding) = (matrix_type.clone(), Some(rows.clone()));
        let original = Array::from_host_buffer(&session, r#type, mesh.clone(), sharding, values_to_bytes(&values));
        let original = original.unwrap();
        let buffers = [1, 3]
            .into_iter()
            .map(|index| {
                let buffer = original.shards()[index].buffer().unwrap();
                buffer.copy_to_memory(buffer.memory().unwrap()).unwrap()
            })
            .collect();
        let input = Array::from_addressable_buffers(&session, matrix_type, mesh.clone(), Some(rows), buffers).unwrap();
        let read = |output: Array| values_from_bytes::<f32>(&output.copy_to_host_bytes().unwrap());
        let executed = identity.executable().execute(&session, input.clone()).map(read);
        let called = identity.call(input).map(read);
        assert_eq!(
            (executed.map_err(|error| error.to_string()), called.map_err(|error| error.to_string())),
            (Ok(values.clone()), Ok(values)),
        );
    }

    #[test]
    fn test_session_materialize_bounded_dynamic_inputs_uploads_extents_on_receiving_mesh() {
        // An uncommitted input of the zero data type on a device that this process chose on its own is not placed
        // before its extent scalar is uploaded. The scalar is uploaded on the receiving mesh, like the scalar of an
        // ordinary input that was placed there. Before, it was uploaded on the devices of the input, which named
        // a device that this process chose on its own as if every process knew it.
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let logical_mesh = LogicalMesh::new(vec![MeshAxis::new("q", 1, MeshAxisType::Auto).unwrap()]).unwrap();
        let device = domain_mesh(client, "q", 2).devices()[1];
        let mesh = DeviceMesh::new(logical_mesh.clone(), vec![device]).unwrap();
        let replicated = Sharding::replicated(logical_mesh, 1);
        let bounded_type = |data_type: DataType, name: &str| {
            let extent = DimensionVariable::new(name, DimensionBounds::new(1, Some(5)).unwrap());
            ArrayType::new(data_type, Shape::new(vec![extent.into()]))
                .with_sharding(replicated.clone())
                .unwrap()
        };
        let declared_types = [bounded_type(DataType::Zero, "n"), bounded_type(DataType::F32, "m")];
        let boundary_mapping = MlirProgramBoundaryMapping::new(&declared_types, &[]);
        let zero =
            Array::from_host_buffer(&session, ArrayType::new_static(DataType::Zero, [2]), None, None, []).unwrap();
        let value_type = ArrayType::new_static(DataType::F32, [3]).with_sharding(replicated.clone()).unwrap();
        let value_bytes = values_to_bytes::<f32>(&[1.0, 2.0, 3.0]);
        let value = Array::from_host_buffer(&session, value_type, mesh.clone(), None, value_bytes).unwrap();
        assert_eq!((zero.is_committed(), zero.is_locally_assigned()), (false, true));
        let actual_types = [zero.r#type().into_owned(), value.r#type().into_owned()];
        let inputs = session
            .materialize_bounded_dynamic_inputs(
                &mesh,
                &boundary_mapping,
                &declared_types,
                &actual_types,
                vec![zero, value],
            )
            .unwrap();
        let observe = |scalar: &Array| {
            let values = scalar.copy_to_host().unwrap().elements::<i32>().unwrap();
            (scalar.mesh().clone(), scalar.is_locally_assigned(), values)
        };
        assert_eq!(
            inputs[2..].iter().map(observe).collect::<Vec<_>>(),
            vec![(mesh.clone(), false, vec![2]), (mesh, false, vec![3])],
        );
    }

    #[test]
    fn test_session_materialize_bounded_dynamic_inputs_pads_completed_reductions_and_manual_variation() {
        // An input with a completed reduction or with manual variation is padded below its bound, on the host by an
        // upload that carries the same markers and on its device with a padding value that carries them, which `Pad`
        // requires of it. Before, the padding value was plainly replicated and padding rejected the input below its
        // bound. A session with the first limit pads the input on the host and one with the second limit on its device.
        let client = cpu_client(1);
        let limits = [usize::MAX, 0];
        let markers = [(MeshAxisType::Explicit, false), (MeshAxisType::Manual, false), (MeshAxisType::Manual, true)];
        for (limit, (axis_type, varies)) in limits.into_iter().flat_map(|limit| markers.map(|marker| (limit, marker))) {
            let session = Session::builder().client(client).host_padding_byte_limit(limit).build().unwrap();
            let logical_mesh = LogicalMesh::new(vec![MeshAxis::new("x", 1, axis_type).unwrap()]).unwrap();
            let mesh = DeviceMesh::new(logical_mesh.clone(), domain_mesh(client, "x", 1).devices().to_vec()).unwrap();
            let replicated = Sharding::replicated(logical_mesh, 1);
            let marked = if varies {
                replicated.with_varying_manual_axes(["x"]).unwrap()
            } else {
                replicated.with_reduced_axes(["x"]).unwrap()
            };
            let extent = DimensionVariable::new("n", DimensionBounds::new(1, Some(5)).unwrap());
            let identity = crate::compile::<_, ArrayType, ArrayType>(
                |x: ArrayCompilationTracer| x,
                ArrayType::new(DataType::F32, Shape::new(vec![extent.into()]))
                    .with_sharding(marked.clone())
                    .unwrap(),
                &session,
                CompilationOptions::new(mesh.clone()),
            )
            .unwrap();
            let execute = |length: usize| {
                let values = (0..length).map(|value| value as f32 + 1.0).collect::<Vec<_>>();
                let input = Array::from_host_buffer(
                    &session,
                    ArrayType::new_static(DataType::F32, [length]),
                    mesh.clone(),
                    Some(marked.clone()),
                    values_to_bytes(&values),
                )
                .unwrap();
                identity
                    .executable()
                    .execute(&session, input)
                    .map(|output| output.copy_to_host().unwrap().elements::<f32>().unwrap())
                    .map_err(|error| error.to_string())
            };
            assert_eq!(execute(4), Ok(vec![1.0, 2.0, 3.0, 4.0]), "{limit} {axis_type:?} {varies}");
            let program_count = session.cached_program_count();
            assert_eq!(execute(2), Ok(vec![1.0, 2.0]), "{limit} {axis_type:?} {varies}");

            // Only the padding on the device compiles a program.
            let padding_program_count = usize::from(limit == 0);
            assert_eq!(
                session.cached_program_count() - program_count,
                padding_program_count,
                "{limit} {axis_type:?} {varies}",
            );
        }
    }

    #[test]
    fn test_session_materialize_zero_space_carriers() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let sharding = Sharding::replicated(mesh.logical_mesh().clone(), 1);
        // The compiled module declares the `[3]` argument at its bounds, so a `[2]` runtime value below those bounds
        // must still produce a `[3]` carrier. The hidden extent scalar transports the logical size.
        let physical_zero_type = ArrayType::new(DataType::Zero, Shape::new(vec![Dimension::Static(3)]))
            .with_sharding(sharding.clone())
            .unwrap();
        let runtime_zero_type = ArrayType::new(DataType::Zero, Shape::new(vec![Dimension::Static(2)]))
            .with_sharding(sharding)
            .unwrap();
        let zero = Array::from_host_buffer(&session, runtime_zero_type, mesh.clone(), None, []).unwrap();

        let carriers = session.materialize_zero_space_carriers(&mesh, &[physical_zero_type], vec![zero]).unwrap();

        assert_eq!(carriers.len(), 1);
        assert_eq!(carriers[0].data_type(), DataType::Boolean);
        assert_eq!(carriers[0].shape().as_slice(), &[3]);
        let carrier_bytes = carriers[0]
            .addressable_shards()
            .next()
            .unwrap()
            .buffer()
            .unwrap()
            .copy_to_host(None)
            .unwrap()
            .r#await()
            .unwrap();
        assert_eq!(carrier_bytes.as_slice(), &[0, 0, 0]);
    }

    #[test]
    fn test_session_materialize_zero_space_carriers_for_inputs_below_their_bounds() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let sharding = Sharding::replicated(mesh.logical_mesh().clone(), 1);
        let declared_type = ArrayType::new(
            DataType::Zero,
            Shape::new(vec![DimensionVariable::new("extent", DimensionBounds::non_negative(Some(4)).unwrap()).into()]),
        )
        .with_sharding(sharding.clone())
        .unwrap();
        let boundary_mapping = MlirProgramBoundaryMapping::new(std::slice::from_ref(&declared_type), &[]);
        let actual_type = ArrayType::new(DataType::Zero, Shape::new(vec![Dimension::Static(2)]))
            .with_sharding(sharding)
            .unwrap();
        let zero = Array::from_host_buffer(&session, actual_type.clone(), mesh.clone(), None, []).unwrap();

        // The input of the zero data type below its bounds must bypass the padding, because it has no payload, and
        // rely on the carrier materialization to synthesize the predicate input at its bounds.
        let inputs = session
            .materialize_bounded_dynamic_inputs(
                &mesh,
                &boundary_mapping,
                std::slice::from_ref(&declared_type),
                std::slice::from_ref(&actual_type),
                vec![zero.clone()],
            )
            .unwrap();
        assert_eq!(inputs.len(), 2);
        assert_eq!(inputs[0], zero);

        let executable_input_types =
            boundary_mapping.executable_input_types(std::slice::from_ref(&declared_type)).unwrap();
        let carriers = session.materialize_zero_space_carriers(&mesh, &executable_input_types, inputs).unwrap();
        assert_eq!(carriers[0].data_type(), DataType::Boolean);
        assert_eq!(carriers[0].shape().as_slice(), &[3]);
        assert_eq!(carriers[1].data_type(), DataType::I32);
    }

    #[test]
    fn test_session_execute_statefully_uses_compiled_input_types() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let scalar_type = replicated_scalar_type(&mesh, DataType::F32);
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let reference = builder.add_input(Type::Reference(ReferenceType::new(scalar_type.clone())));
        let update = builder.add_input(Type::Array(scalar_type));
        builder
            .add_instruction(ReferenceAddUpdateOperation::new(), Vec::new(), vec![reference, update], None)
            .unwrap();
        let output =
            builder.add_instruction(ReferenceReadOperation::new(), Vec::new(), vec![reference], None).unwrap()[0];
        let program: FlatProgram<Session> = builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder; 2], vec![Placeholder])
            .unwrap();
        let lowered = session.lower_program(&program, 1, &CompilationOptions::new(mesh.clone())).unwrap();
        let compiled = session.compile_program(&lowered).unwrap();
        let bytes = compiled.serialize().unwrap().unwrap();
        let restored = session.restore_compiled_program(&lowered, &bytes).unwrap().unwrap();

        for program in [&compiled, &restored] {
            let holder = ArrayReference::new(f32_scalar(&session, &mesh, 1.0));
            let reference = Value::Reference(crate::Reference::new(holder.clone(), session.clone()));
            let update = Value::Array(f32_scalar(&session, &mesh, 2.0));

            // Kind checks use the stored binding positions, including captures, before acquiring mutable state.
            let expected = format!(
                "runtime input type `{}` does not match declared type `{}`",
                update.r#type(),
                reference.r#type(),
            );
            assert!(matches!(
                session.execute_statefully(program, vec![update.clone(), update.clone()]).r#await(),
                Err(Error::Core(core_error)) if matches!(
                    core_error.as_ref(),
                    CoreError::Program(ProgramError::InvalidArgument { message })
                        if *message == expected,
                ),
            ));
            let expected = format!(
                "runtime input type `{}` does not match declared type `{}`",
                reference.r#type(),
                update.r#type(),
            );
            assert!(matches!(
                session.execute_statefully(program, vec![reference.clone(), reference.clone()]).r#await(),
                Err(Error::Core(core_error)) if matches!(
                    core_error.as_ref(),
                    CoreError::Program(ProgramError::InvalidArgument { message })
                        if *message == expected,
                ),
            ));
            assert!(matches!(
                session.execute_statefully(program, Vec::new()).r#await(),
                Err(Error::Core(core_error)) if matches!(
                    core_error.as_ref(),
                    CoreError::Program(ProgramError::InvalidInputCount { expected: 2, actual: 0 }),
                ),
            ));
            assert_eq!(read_first_shard::<f32>(client, &holder.read().unwrap()), vec![1.0]);

            let outputs = session.execute_statefully(program, vec![reference, update]).r#await().unwrap();
            assert_eq!(read_first_shard::<f32>(client, program_array(&outputs[0])), vec![3.0]);
            assert_eq!(read_first_shard::<f32>(client, &holder.read().unwrap()), vec![3.0]);
        }
    }

    #[test]
    fn test_session_execute_statefully_rejects_non_root_views() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let vector_type = replicated_vector_type(&mesh, 2);
        let scalar_type = replicated_scalar_type(&mesh, DataType::F32);
        let compiled = compile_statefully::<_, Type, Type>(
            |reference| reference.read().map_err(Into::into),
            Type::Reference(ReferenceType::new(scalar_type)),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let root = ArrayReference::new(
            Array::from_host_buffer(&session, vector_type, mesh, None, values_to_bytes::<f32>(&[4.0, 9.0]).as_slice())
                .unwrap(),
        );
        let view = root
            .with_transform(ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Static(1) })
            .unwrap();
        assert!(matches!(
            compiled.execute_statefully_and_wait(&session, Value::Reference(Reference::new(view, session.clone()))),
            Err(Error::Core(core_error)) if matches!(
                core_error.as_ref(),
                CoreError::Program(ProgramError::InvalidArgument { message: reason })
                    if *reason
                        == "external state input 0 must be a root reference handle that uses its allocation's stored \
                            type identities",
            ),
        ));
        assert_eq!(read_first_shard::<f32>(client, &root.read().unwrap()), vec![4.0, 9.0]);
    }

    #[test]
    fn test_session_execute_statefully_validates_holder_sharding() {
        let client = execution_client();
        // Types record placement over explicit mesh axes only, so the alternate static sharding uses an explicit axis.
        let device = Device::from_pjrt(&client.addressable_devices().unwrap()[0]).unwrap();
        let mesh = DeviceMesh::new(
            LogicalMesh::new(vec![MeshAxis::new("x", 1, MeshAxisType::Explicit).unwrap()]).unwrap(),
            vec![device],
        )
        .unwrap();
        let session = Session::builder().client(client).build().unwrap();
        let shape = Shape::new(vec![Dimension::Static(2)]);
        let replicated_type = ArrayType::new(DataType::F32, shape.clone())
            .with_sharding(Sharding::replicated(mesh.logical_mesh().clone(), 1))
            .unwrap();
        let alternate_type = ArrayType::new(DataType::F32, shape)
            .with_sharding(Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap())
            .unwrap();
        let sharded = compile_statefully::<_, Type, Type>(
            |reference| reference.read().map_err(Into::into),
            Type::Reference(ReferenceType::new(alternate_type.clone())),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let reference = ArrayReference::new(
            Array::from_host_buffer(
                &session,
                alternate_type.clone(),
                mesh.clone(),
                None,
                values_to_bytes::<f32>(&[1.0, 2.0]).as_slice(),
            )
            .unwrap(),
        );
        let Value::Array(output) = sharded
            .execute_statefully_and_wait(&session, Value::Reference(Reference::new(reference.clone(), session.clone())))
            .unwrap()
        else {
            panic!("stateful read output must be an array")
        };
        assert_eq!(read_first_shard::<f32>(client, &output), vec![1.0, 2.0]);
        let compiled = compile_statefully::<_, (Type, Type), Type>(
            |(reference, update)| {
                reference.add_update(&update)?;
                reference.read().map_err(Into::into)
            },
            (Type::Reference(ReferenceType::new(replicated_type.clone())), Type::Array(replicated_type.clone())),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let update = Array::from_host_buffer(
            &session,
            replicated_type.clone(),
            mesh,
            None,
            values_to_bytes::<f32>(&[3.0, 4.0]).as_slice(),
        )
        .unwrap();
        assert!(matches!(
            compiled.execute_statefully_and_wait(
                &session,
                (Value::Reference(Reference::new(reference.clone(), session.clone())), Value::Array(update)),
            ),
            Err(Error::Core(core_error)) if matches!(
                core_error.as_ref(),
                CoreError::Program(ProgramError::InvalidArgument { message: reason })
                    if *reason == format!(
                        "external state input 0 reference type `{alternate_type}` does not refine effective \
                         compiled state type `{replicated_type}`",
                    ),
            ),
        ));
        assert_eq!(read_first_shard::<f32>(client, &reference.read().unwrap()), vec![1.0, 2.0]);
    }

    #[test]
    fn test_session_execute_statefully_updates_sharded_holder() {
        let client = cpu_client(2);
        // Types record placement over explicit mesh axes only, so the statically sharded state uses an explicit axis.
        let mesh = two_device_mesh(client, MeshAxisType::Explicit);
        let session = Session::builder().client(client).build().unwrap();
        let sharding = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let array_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(4)]))
            .with_sharding(sharding)
            .unwrap();
        let compiled = compile_statefully::<_, (Type, Type), Type>(
            |(reference, update)| {
                reference.add_update(&update)?;
                reference.read().map_err(Into::into)
            },
            (Type::Reference(ReferenceType::new(array_type.clone())), Type::Array(array_type.clone())),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let reference = ArrayReference::new(
            Array::from_host_buffer(
                &session,
                array_type.clone(),
                mesh.clone(),
                None,
                values_to_bytes::<f32>(&[1.0, 2.0, 3.0, 4.0]).as_slice(),
            )
            .unwrap(),
        );
        let update = Array::from_host_buffer(
            &session,
            array_type.clone(),
            mesh.clone(),
            None,
            values_to_bytes::<f32>(&[10.0, 20.0, 30.0, 40.0]).as_slice(),
        )
        .unwrap();

        let Value::Array(output) = compiled
            .execute_statefully_and_wait(
                &session,
                (Value::Reference(Reference::new(reference.clone(), session.clone())), Value::Array(update)),
            )
            .unwrap()
        else {
            panic!("stateful sharded output must be an array")
        };
        let expected = vec![11.0, 22.0, 33.0, 44.0];
        assert_eq!(read_sharded_f32_array(&output), expected);
        assert_eq!(read_sharded_f32_array(&reference.read().unwrap()), expected);

        let reversed_mesh =
            DeviceMesh::new(mesh.logical_mesh().clone(), mesh.devices().iter().rev().cloned().collect()).unwrap();
        let reversed_reference = ArrayReference::new(
            Array::from_host_buffer(
                &session,
                array_type.clone(),
                reversed_mesh,
                None,
                values_to_bytes::<f32>(&[1.0, 2.0, 3.0, 4.0]).as_slice(),
            )
            .unwrap(),
        );
        let update = Array::from_host_buffer(
            &session,
            array_type,
            mesh,
            None,
            values_to_bytes::<f32>(&[10.0, 20.0, 30.0, 40.0]).as_slice(),
        )
        .unwrap();
        assert!(matches!(
            compiled.execute_statefully_and_wait(
                &session,
                (
                    Value::Reference(Reference::new(reversed_reference.clone(), session.clone())),
                    Value::Array(update),
                ),
            ),
            Err(Error::Core(core_error)) if matches!(
                core_error.as_ref(),
                CoreError::Program(ProgramError::InvalidArgument { message: reason })
                    if *reason == "external state input 0 reference mesh does not match the compiled device mesh",
            ),
        ));
        assert_eq!(read_sharded_f32_array(&reversed_reference.read().unwrap()), vec![1.0, 2.0, 3.0, 4.0],);
    }

    #[test]
    fn test_session_execute_statefully_rejects_capture_aliasing_input() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let array_type = replicated_scalar_type(&mesh, DataType::F32);
        let reference_type = Type::Reference(ReferenceType::new(array_type.clone()));
        let reference = ArrayReference::new(
            Array::from_host_buffer(&session, array_type, mesh.clone(), None, 1.0f32.to_ne_bytes().as_slice()).unwrap(),
        );
        let compiled = StatefulCompiledFunction::<Type, Type>::compile(
            |_, captures, public_reference| {
                let update = public_reference.read()?;
                captures[0].add_update(&update)?;
                captures[0].read().map_err(Into::into)
            },
            vec![Value::Reference(Reference::new(reference.clone(), session.clone()))],
            reference_type.clone(),
            &session,
            CompilationOptions::new(mesh),
        )
        .unwrap();
        let error = compiled
            .execute_statefully_and_wait(&session, Value::Reference(Reference::new(reference.clone(), session.clone())))
            .err();
        assert!(
            matches!(
                &error,
                Some(Error::Core(core_error)) if matches!(
                    core_error.as_ref(),
                    CoreError::Program(ProgramError::InvalidArgument { message })
                        if *message == "capture 0 and input 0 bind the same reference allocation",
                ),
            ),
            "{error:?}",
        );
        assert_eq!(read_first_shard::<f32>(client, &reference.read().unwrap()), vec![1.0]);
    }

    #[test]
    fn test_session_execute_statefully_commits_references_in_reverse_identity_order() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let array_type = replicated_scalar_type(&mesh, DataType::F32);
        let reference_type = Type::Reference(ReferenceType::new(array_type.clone()));
        let compiled = compile_statefully::<_, (Type, Type, Type), (Type, Type)>(
            |(first, second, update)| {
                first.add_update(&update)?;
                second.add_update(&update)?;
                Ok((first.read()?, second.read()?))
            },
            (reference_type.clone(), reference_type, Type::Array(array_type.clone())),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let first = ArrayReference::new(
            Array::from_host_buffer(&session, array_type.clone(), mesh.clone(), None, 1.0f32.to_ne_bytes().as_slice())
                .unwrap(),
        );
        let second = ArrayReference::new(
            Array::from_host_buffer(&session, array_type.clone(), mesh.clone(), None, 1.0f32.to_ne_bytes().as_slice())
                .unwrap(),
        );
        let (lower_reference, higher_reference) =
            if first.id() < second.id() { (first, second) } else { (second, first) };
        let update =
            Array::from_host_buffer(&session, array_type, mesh, None, 2.0f32.to_ne_bytes().as_slice()).unwrap();

        let (higher_output, lower_output) = compiled
            .execute_statefully_and_wait(
                &session,
                (
                    Value::Reference(Reference::new(higher_reference.clone(), session.clone())),
                    Value::Reference(Reference::new(lower_reference.clone(), session.clone())),
                    Value::Array(update),
                ),
            )
            .unwrap();
        let Value::Array(higher_output) = higher_output else {
            panic!("first stateful public output must be an array")
        };
        let Value::Array(lower_output) = lower_output else { panic!("second stateful public output must be an array") };
        assert_eq!(read_first_shard::<f32>(client, &higher_output), vec![3.0]);
        assert_eq!(read_first_shard::<f32>(client, &lower_output), vec![3.0]);
        assert_eq!(read_first_shard::<f32>(client, &higher_reference.read().unwrap()), vec![3.0]);
        assert_eq!(read_first_shard::<f32>(client, &lower_reference.read().unwrap()), vec![3.0]);
    }

    #[test]
    fn test_session_execute_statefully_locks_shared_holders_in_identity_order() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let array_type = replicated_scalar_type(&mesh, DataType::F32);
        let reference_type = Type::Reference(ReferenceType::new(array_type.clone()));
        let compiled = compile_statefully::<_, (Type, Type, Type), ()>(
            |(first, second, update)| {
                first.add_update(&update)?;
                second.add_update(&update).map_err(Into::into)
            },
            (reference_type.clone(), reference_type, Type::Array(array_type.clone())),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let first = ArrayReference::new(
            Array::from_host_buffer(&session, array_type.clone(), mesh.clone(), None, 1.0f32.to_ne_bytes().as_slice())
                .unwrap(),
        );
        let second = ArrayReference::new(
            Array::from_host_buffer(&session, array_type.clone(), mesh.clone(), None, 1.0f32.to_ne_bytes().as_slice())
                .unwrap(),
        );
        let (lower_reference, higher_reference) =
            if first.id() < second.id() { (first, second) } else { (second, first) };
        let higher_first_update =
            Array::from_host_buffer(&session, array_type.clone(), mesh.clone(), None, 2.0f32.to_ne_bytes().as_slice())
                .unwrap();
        let lower_first_update =
            Array::from_host_buffer(&session, array_type, mesh, None, 2.0f32.to_ne_bytes().as_slice()).unwrap();

        // The two calls present the same holders in opposite input order and start together. Both must finish,
        // because internal identity ordering serializes their retained guard windows without creating a lock cycle.
        std::thread::scope(|scope| {
            let start = Arc::new(Barrier::new(3));
            let (finished, results) = mpsc::channel();
            for (first, second, update) in [
                (higher_reference.clone(), lower_reference.clone(), higher_first_update),
                (lower_reference.clone(), higher_reference.clone(), lower_first_update),
            ] {
                let start = Arc::clone(&start);
                let finished = finished.clone();
                let compiled = &compiled;
                let session = &session;
                scope.spawn(move || {
                    start.wait();
                    finished
                        .send(compiled.execute_statefully_and_wait(
                            session,
                            (
                                Value::Reference(Reference::new(first, session.clone())),
                                Value::Reference(Reference::new(second, session.clone())),
                                Value::Array(update),
                            ),
                        ))
                        .unwrap();
                });
            }
            drop(finished);
            start.wait();
            for _ in 0..2 {
                results.recv_timeout(Duration::from_secs(10)).unwrap().unwrap();
            }
        });
        assert_eq!(read_first_shard::<f32>(client, &lower_reference.read().unwrap()), vec![5.0]);
        assert_eq!(read_first_shard::<f32>(client, &higher_reference.read().unwrap()), vec![5.0]);
    }

    #[test]
    fn test_session_execute_statefully_failure_boundaries() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let array_type = replicated_scalar_type(&mesh, DataType::F32);
        let reference_type = Type::Reference(ReferenceType::new(array_type.clone()));
        let compiled = compile_statefully::<_, (Type, Type, Type, Type), Type>(
            |(first, second, read_only, update)| {
                let output = read_only.read()?;
                first.add_update(&update)?;
                second.add_update(&update)?;
                Ok(output)
            },
            (reference_type.clone(), reference_type.clone(), reference_type, Type::Array(array_type.clone())),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let reference_new = |value: f32| {
            ArrayReference::new(
                Array::from_host_buffer(
                    &session,
                    array_type.clone(),
                    mesh.clone(),
                    None,
                    value.to_ne_bytes().as_slice(),
                )
                .unwrap(),
            )
        };

        // Failures during holder validation before execution leave every holder Ready and unchanged.
        let pre_handoff_first = reference_new(1.0);
        let pre_handoff_second = reference_new(10.0);
        let pre_handoff_read_only = reference_new(20.0);
        let wrong_update_type = replicated_scalar_type(&mesh, DataType::F64);
        let wrong_update =
            Array::from_host_buffer(&session, wrong_update_type, mesh.clone(), None, 2.0f64.to_ne_bytes().as_slice())
                .unwrap();
        let declared_update_type = <&ArrayType>::try_from(&compiled.executable().input_types()[3]).unwrap();
        let expected_error = format!(
            "runtime input type `{}` does not refine declared type `{declared_update_type}`",
            wrong_update.r#type(),
        );
        assert!(matches!(
            compiled.execute_statefully_and_wait(
                &session,
                (
                    Value::Reference(Reference::new(pre_handoff_first.clone(), session.clone())),
                    Value::Reference(Reference::new(pre_handoff_second.clone(), session.clone())),
                    Value::Reference(Reference::new(pre_handoff_read_only.clone(), session.clone())),
                    Value::Array(wrong_update),
                ),
            ),
            Err(Error::Core(core_error)) if matches!(
                core_error.as_ref(),
                CoreError::Program(ProgramError::InvalidArgument { message })
                    if *message == expected_error,
            ),
        ));
        assert_eq!(read_first_shard::<f32>(client, &pre_handoff_first.read().unwrap()), vec![1.0]);
        assert_eq!(read_first_shard::<f32>(client, &pre_handoff_second.read().unwrap()), vec![10.0]);
        assert_eq!(read_first_shard::<f32>(client, &pre_handoff_read_only.read().unwrap()), vec![20.0]);

        // A fully prepared call that fails before PJRT submission publishes no lease or pending mutation.
        let pre_submission_first = reference_new(1.0);
        let pre_submission_second = reference_new(10.0);
        let pre_submission_read_only = reference_new(20.0);
        let update =
            Array::from_host_buffer(&session, array_type.clone(), mesh.clone(), None, 2.0f32.to_ne_bytes().as_slice())
                .unwrap();
        inject_stateful_failure(StatefulFailureInjection::BeforeSubmission);
        assert!(matches!(
            compiled.execute_statefully_and_wait(
                &session,
                (
                    Value::Reference(Reference::new(pre_submission_first.clone(), session.clone())),
                    Value::Reference(Reference::new(pre_submission_second.clone(), session.clone())),
                    Value::Reference(Reference::new(pre_submission_read_only.clone(), session.clone())),
                    Value::Array(update),
                ),
            ),
            Err(Error::Pjrt(ryft_pjrt::Error::Internal { message, .. }))
                if message == "injected failure before execution submission",
        ));
        assert_eq!(read_first_shard::<f32>(client, &pre_submission_first.read().unwrap()), vec![1.0]);
        assert_eq!(read_first_shard::<f32>(client, &pre_submission_second.read().unwrap()), vec![10.0]);
        assert_eq!(read_first_shard::<f32>(client, &pre_submission_read_only.read().unwrap()), vec![20.0]);

        // Once mutable buffers cross the execution handoff, every mutated holder is poisoned together while a
        // read-only peer remains Ready.
        let post_handoff_first = reference_new(1.0);
        let post_handoff_second = reference_new(10.0);
        let post_handoff_read_only = reference_new(20.0);
        let update =
            Array::from_host_buffer(&session, array_type.clone(), mesh.clone(), None, 2.0f32.to_ne_bytes().as_slice())
                .unwrap();
        inject_stateful_failure(StatefulFailureInjection::AfterHandoff);
        assert!(matches!(
            compiled.execute_statefully_and_wait(
                &session,
                (
                    Value::Reference(Reference::new(post_handoff_first.clone(), session.clone())),
                    Value::Reference(Reference::new(post_handoff_second.clone(), session.clone())),
                    Value::Reference(Reference::new(post_handoff_read_only.clone(), session.clone())),
                    Value::Array(update),
                ),
            ),
            Err(Error::Pjrt(ryft_pjrt::Error::Internal { message, .. }))
                if message == "injected failure after execution handoff",
        ));
        for reference in [&post_handoff_first, &post_handoff_second] {
            let Err(error) = reference.read() else { panic!("mutated holder must be poisoned after handoff") };
            assert_eq!(
                error.downcast_custom::<ReferenceError>(),
                Some(&ReferenceError::ExecutionPoisoned {
                    reason: "injected failure after execution handoff".to_string(),
                }),
            );
        }
        assert_eq!(read_first_shard::<f32>(client, &post_handoff_read_only.read().unwrap()), vec![20.0]);

        // Every ordinary error after publication but before the boundary that validates and then commits all holders
        // poisons the complete mutated batch with that exact error. The published read lease on a read-only peer
        // remains valid and releases normally when the submitted execution completes.
        let pre_commit_first = reference_new(1.0);
        let pre_commit_second = reference_new(10.0);
        let pre_commit_read_only = reference_new(20.0);
        let update =
            Array::from_host_buffer(&session, array_type.clone(), mesh.clone(), None, 2.0f32.to_ne_bytes().as_slice())
                .unwrap();
        inject_stateful_failure(StatefulFailureInjection::BeforeHiddenReplacementCommit);
        assert!(matches!(
            compiled.execute_statefully_and_wait(
                &session,
                (
                    Value::Reference(Reference::new(pre_commit_first.clone(), session.clone())),
                    Value::Reference(Reference::new(pre_commit_second.clone(), session.clone())),
                    Value::Reference(Reference::new(pre_commit_read_only.clone(), session.clone())),
                    Value::Array(update),
                ),
            ),
            Err(Error::Pjrt(ryft_pjrt::Error::Internal { message, .. }))
                if message == "injected failure before hidden state replacement commit",
        ));
        for reference in [&pre_commit_first, &pre_commit_second] {
            let Err(error) = reference.read() else { panic!("mutated reference must be poisoned before commit") };
            assert_eq!(
                error.downcast_custom::<ReferenceError>(),
                Some(&ReferenceError::ExecutionPoisoned {
                    reason: "injected failure before hidden state replacement commit".to_string(),
                }),
            );
        }
        assert_eq!(read_first_shard::<f32>(client, &pre_commit_read_only.read().unwrap()), vec![20.0]);

        // A failure confined to public reconstruction occurs only after every hidden final state replacement commits.
        let committed_first = reference_new(1.0);
        let committed_second = reference_new(10.0);
        let committed_read_only = reference_new(20.0);
        let update =
            Array::from_host_buffer(&session, array_type, mesh, None, 2.0f32.to_ne_bytes().as_slice()).unwrap();
        inject_stateful_failure(StatefulFailureInjection::BeforePublicReconstruction);
        assert!(matches!(
            compiled.execute_statefully_and_wait(
                &session,
                (
                    Value::Reference(Reference::new(committed_first.clone(), session.clone())),
                    Value::Reference(Reference::new(committed_second.clone(), session.clone())),
                    Value::Reference(Reference::new(committed_read_only.clone(), session.clone())),
                    Value::Array(update),
                ),
            ),
            Err(Error::Pjrt(ryft_pjrt::Error::Internal { message, .. }))
                if message == "injected failure before public output reconstruction",
        ));
        assert_eq!(read_first_shard::<f32>(client, &committed_first.read().unwrap()), vec![3.0]);
        assert_eq!(read_first_shard::<f32>(client, &committed_second.read().unwrap()), vec![12.0]);
        assert_eq!(read_first_shard::<f32>(client, &committed_read_only.read().unwrap()), vec![20.0]);
    }

    #[test]
    fn test_session_execute_statefully_validation_failure_leaves_peer_unchanged() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let array_type = replicated_scalar_type(&mesh, DataType::F32);
        let reference_type = Type::Reference(ReferenceType::new(array_type.clone()));
        let compiled = compile_statefully::<_, (Type, Type, Type), Type>(
            |(first, second, update)| {
                first.add_update(&update)?;
                second.add_update(&update)?;
                first.read().map_err(Into::into)
            },
            (reference_type.clone(), reference_type, Type::Array(array_type.clone())),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let first = ArrayReference::new(
            Array::from_host_buffer(&session, array_type.clone(), mesh.clone(), None, 1.0f32.to_ne_bytes().as_slice())
                .unwrap(),
        );
        let frozen = ArrayReference::new(
            Array::from_host_buffer(&session, array_type.clone(), mesh.clone(), None, 2.0f32.to_ne_bytes().as_slice())
                .unwrap(),
        );
        frozen.freeze().unwrap();
        let update =
            Array::from_host_buffer(&session, array_type, mesh, None, 3.0f32.to_ne_bytes().as_slice()).unwrap();
        assert!(matches!(
            compiled.execute_statefully_and_wait(
                &session,
                (
                    Value::Reference(Reference::new(first.clone(), session.clone())),
                    Value::Reference(Reference::new(frozen, session.clone())),
                    Value::Array(update),
                ),
            ),
            Err(Error::Core(core_error)) if matches!(
                core_error.as_ref(),
                CoreError::Reference(ReferenceError::Frozen),
            ),
        ));
        assert_eq!(read_first_shard::<f32>(client, &first.read().unwrap()), vec![1.0]);
    }

    #[test]
    fn test_session_execute_statefully_read_leases_overlap_and_block_mutation() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let array_type = replicated_scalar_type(&mesh, DataType::F32);
        let reference_type = Type::Reference(ReferenceType::new(array_type.clone()));
        let read = compile_statefully::<_, Type, Type>(
            |reference| reference.read().map_err(Into::into),
            reference_type.clone(),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let mutate = compile_statefully::<_, (Type, Type), ()>(
            |(reference, update)| reference.add_update(&update).map_err(Into::into),
            (reference_type, Type::Array(array_type.clone())),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let reference = ArrayReference::new(
            Array::from_host_buffer(&session, array_type.clone(), mesh.clone(), None, 1.0f32.to_ne_bytes().as_slice())
                .unwrap(),
        );
        // Both gates report into one labelled channel, so the assertions below pin which read lease the mutation
        // blocks on first instead of silently depending on the order the transaction awaits its leases.
        let (await_started, await_observed) = mpsc::channel();
        let first_gate = ControlledReferenceCompletion::with_await_notification("first read", await_started.clone());
        inject_stateful_completion(CoreReferenceCompletion::new(first_gate.clone()));
        let first_read =
            read.execute_statefully(&session, Value::Reference(Reference::new(reference.clone(), session.clone())));
        let second_gate = ControlledReferenceCompletion::with_await_notification("second read", await_started);
        inject_stateful_completion(CoreReferenceCompletion::new(second_gate.clone()));
        let second_read =
            read.execute_statefully(&session, Value::Reference(Reference::new(reference.clone(), session.clone())));

        std::thread::scope(|scope| {
            let (mutation_finished, mutation_result) = mpsc::channel();
            let mutation_reference = reference.clone();
            let session = &session;
            let mutate = &mutate;
            scope.spawn(move || {
                let update =
                    Array::from_host_buffer(session, array_type, mesh, None, 2.0f32.to_ne_bytes().as_slice()).unwrap();
                mutation_finished
                    .send(mutate.execute_statefully_and_wait(
                        session,
                        (Value::Reference(Reference::new(mutation_reference, session.clone())), Value::Array(update)),
                    ))
                    .unwrap();
            });

            assert_eq!(await_observed.recv_timeout(Duration::from_secs(5)).unwrap(), "first read");
            assert!(matches!(mutation_result.try_recv(), Err(mpsc::TryRecvError::Empty)));
            first_gate.complete(Ok(()));
            assert_eq!(await_observed.recv_timeout(Duration::from_secs(5)).unwrap(), "second read");
            assert!(matches!(mutation_result.try_recv(), Err(mpsc::TryRecvError::Empty)));
            second_gate.complete(Ok(()));
            mutation_result.recv_timeout(Duration::from_secs(5)).unwrap().unwrap();
        });
        first_read.r#await().unwrap();
        second_read.r#await().unwrap();
        assert_eq!(read_first_shard::<f32>(client, &reference.read().unwrap()), vec![3.0]);
    }

    #[test]
    fn test_session_execute_statefully_without_public_outputs_waits_for_commit() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let array_type = replicated_scalar_type(&mesh, DataType::F32);
        let compiled = compile_statefully::<_, (Type, Type), ()>(
            |(reference, update)| reference.add_update(&update).map_err(Into::into),
            (Type::Reference(ReferenceType::new(array_type.clone())), Type::Array(array_type.clone())),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let reference = ArrayReference::new(
            Array::from_host_buffer(&session, array_type.clone(), mesh.clone(), None, 1.0f32.to_ne_bytes().as_slice())
                .unwrap(),
        );
        let update =
            Array::from_host_buffer(&session, array_type, mesh, None, 2.0f32.to_ne_bytes().as_slice()).unwrap();
        compiled
            .execute_statefully(
                &session,
                (Value::Reference(Reference::new(reference.clone(), session.clone())), Value::Array(update)),
            )
            .r#await()
            .unwrap();
        assert_eq!(read_first_shard::<f32>(client, &reference.read().unwrap()), vec![3.0]);
    }

    #[test]
    fn test_session_execute_statefully_chains_unawaited_mutations_and_preserves_prior_failure() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let array_type = replicated_scalar_type(&mesh, DataType::F32);
        let compiled = compile_statefully::<_, (Type, Type), ()>(
            |(reference, update)| reference.add_update(&update).map_err(Into::into),
            (Type::Reference(ReferenceType::new(array_type.clone())), Type::Array(array_type.clone())),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let reference = ArrayReference::new(
            Array::from_host_buffer(&session, array_type.clone(), mesh.clone(), None, 1.0f32.to_ne_bytes().as_slice())
                .unwrap(),
        );
        let predecessor = ControlledReferenceCompletion::new();
        inject_stateful_completion(CoreReferenceCompletion::new(predecessor.clone()));
        let first_update =
            Array::from_host_buffer(&session, array_type.clone(), mesh.clone(), None, 2.0f32.to_ne_bytes().as_slice())
                .unwrap();
        let first = compiled.execute_statefully(
            &session,
            (Value::Reference(Reference::new(reference.clone(), session.clone())), Value::Array(first_update)),
        );
        let second_update =
            Array::from_host_buffer(&session, array_type, mesh, None, 2.0f32.to_ne_bytes().as_slice()).unwrap();
        let second = compiled.execute_statefully(
            &session,
            (Value::Reference(Reference::new(reference.clone(), session.clone())), Value::Array(second_update)),
        );

        predecessor.complete(Err(Arc::from("injected predecessor failure")));
        for execution in [first, second] {
            assert!(matches!(
                execution.r#await(),
                Err(Error::Execution(ExecutionError::AsynchronousFailure { reason }))
                    if reason.as_ref() == "injected predecessor failure",
            ));
        }
        let error = reference.read().unwrap_err();
        assert_eq!(
            error.downcast_custom::<ReferenceError>(),
            Some(&ReferenceError::ExecutionPoisoned { reason: "injected predecessor failure".to_string() }),
        );
    }

    #[test]
    fn test_session_execute_statefully_drop_reconciles_pending_holder_on_access() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let array_type = replicated_scalar_type(&mesh, DataType::F32);
        let compiled = compile_statefully::<_, (Type, Type), ()>(
            |(reference, update)| reference.add_update(&update).map_err(Into::into),
            (Type::Reference(ReferenceType::new(array_type.clone())), Type::Array(array_type.clone())),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let reference = ArrayReference::new(
            Array::from_host_buffer(&session, array_type.clone(), mesh.clone(), None, 1.0f32.to_ne_bytes().as_slice())
                .unwrap(),
        );
        let completion = ControlledReferenceCompletion::new();
        inject_stateful_completion(CoreReferenceCompletion::new(completion.clone()));
        let update =
            Array::from_host_buffer(&session, array_type, mesh, None, 2.0f32.to_ne_bytes().as_slice()).unwrap();
        drop(compiled.execute_statefully(
            &session,
            (Value::Reference(Reference::new(reference.clone(), session.clone())), Value::Array(update)),
        ));

        completion.complete(Ok(()));
        assert_eq!(read_first_shard::<f32>(client, &reference.read().unwrap()), vec![3.0]);
    }

    #[test]
    fn test_pad_row_major_bytes() {
        // The elements stay at the origin and zeros follow them along every padded axis.
        assert_eq!(pad_row_major_bytes(&[1, 2], 1, &[2], &[4]), vec![1, 2, 0, 0]);
        assert_eq!(pad_row_major_bytes(&[1, 2, 3, 4], 1, &[2, 2], &[3, 4]), vec![1, 2, 0, 0, 3, 4, 0, 0, 0, 0, 0, 0]);
        assert_eq!(pad_row_major_bytes(&[1, 2, 3, 4], 1, &[2, 2], &[3, 2]), vec![1, 2, 3, 4, 0, 0]);
        assert_eq!(pad_row_major_bytes(&[1, 2, 3, 4], 1, &[2, 2], &[2, 3]), vec![1, 2, 0, 3, 4, 0]);

        // Elements of several bytes move as a whole, also when only an axis in the middle is padded.
        assert_eq!(
            pad_row_major_bytes(&[1, 1, 2, 2, 3, 3, 4, 4], 2, &[2, 1, 2], &[2, 2, 2]),
            vec![1, 1, 2, 2, 0, 0, 0, 0, 3, 3, 4, 4, 0, 0, 0, 0],
        );

        // An array at its bound keeps its bytes, and an array without elements becomes all zeros.
        assert_eq!(pad_row_major_bytes(&[1, 2, 3, 4], 1, &[2, 2], &[2, 2]), vec![1, 2, 3, 4]);
        assert_eq!(pad_row_major_bytes(&[], 1, &[0, 2], &[2, 2]), vec![0, 0, 0, 0]);
    }
}
