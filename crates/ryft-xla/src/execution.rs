//! Execution of compiled XLA programs through PJRT.
//!
//! A [`CompiledProgram`] retains its input types and device assignment across calls. A [`Session`] checks the input
//! arrays against those types and prepares their buffers for the assigned devices. [`ExecutableFunction::execute`]
//! returns the output arrays, which may still have pending device work, and [`ExecutableFunction::execute_async`]
//! returns a handle for awaiting the whole call. Programs that read or update external array references run through
//! the same two functions of a [`StatefulCompiledFunction`], whose inputs can be references.
//!
//! For direct PJRT calls, [`ExecutionArguments`] groups input buffers by addressable device and records which buffers
//! the executable may reuse. [`ExecutionError`] describes failures specific to invoking a compiled program.
//!
//! [`ExecutableFunction::execute`]: crate::ExecutableFunction::execute
//! [`ExecutableFunction::execute_async`]: crate::ExecutableFunction::execute_async
//! [`StatefulCompiledFunction`]: crate::StatefulCompiledFunction

use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fmt::Debug;
use std::sync::Arc;

use ryft_core::macros::check_count;
use ryft_core::{
    ArrayReference, ArrayType, DataType, Device, DeviceId, DeviceMesh, Dimension, Execution, Layout, Memory, Pad,
    Placement, ProgramError, ReadyOrPendingReferenceGuard, ReferenceCompletion, ReferenceCompletionBackend,
    ReferenceError, ReferenceId, ReferenceReplacementPreparation, ReferenceType, Shape, Sharding, ShardingDimension,
    ShardingError, StaticShape, Type as CoreType, TypeRefinements, Typed, UnreducedKind, ValueProjection,
    validate_reference_boundary,
};
use ryft_pjrt::extensions::layouts::Layout as PjrtExecutableLayout;
use ryft_pjrt::{
    Buffer, BufferSpecification, BufferType, Client, Error as PjrtError, Execution as PjrtExecution,
    ExecutionDeviceInputs, ExecutionFence, ExecutionInput, LoadedExecutable,
};

use crate::arrays::metadata::OutputArrayMetadata;
use crate::compilation::programs::OutputDeviceAssignment;
use crate::devices::MemoryExtension;
use crate::sessions::effects::{EffectReservation, validate_effect_dispatch};
use crate::sessions::synchronization::WorkReservation;
use crate::types::DataTypeExtension;
use crate::{
    Array, ArrayError, ArrayShard, BoundaryMapping, BoundaryPosition, BoundarySide, ClientKernelExtension,
    CompilationError, CompiledProgram, Error, ExecutionResources, FromPjrt, InvocationMetadata, KernelCallError,
    Session, ToPjrt, Type, Value,
};

/// Represents errors produced while invoking a [`CompiledProgram`]. The failures of waiting for submitted work and of
/// recovering an effect scope are [`SessionError`](crate::SessionError)s.
///
/// The index of [`Self::CommittedInputDeviceMismatch`] counts the public inputs from zero, and the index of an input
/// array is its position among the arrays that an [`ExecutionArguments`] was created from. The other variants name an
/// input by its [`BoundaryPosition`], which tells a public input from a capture.
/// [`Self::MissingDeviceOrderedIo`] concerns only devices that each run the whole program, because a program that is
/// partitioned across its devices runs its ordered effects on the first of them. [`Self::AsynchronousFailure`] also
/// reports invocations that have no external reference state.
#[derive(Clone, Debug, PartialEq, Eq, Hash, thiserror::Error)]
pub enum ExecutionError {
    #[error("XLA executable belongs to a different PJRT client")]
    ExecutableClientMismatch,

    #[error("invalid donation flag count; expected {expected} but got {actual}")]
    DonationFlagCountMismatch { expected: usize, actual: usize },

    #[error("input {index} is committed to devices {actual:?}, but the executable requires {expected:?}")]
    CommittedInputDeviceMismatch { index: usize, expected: Vec<DeviceId>, actual: Vec<DeviceId> },

    #[error("{position} belongs to a different PJRT client than the execution")]
    InputClientMismatch { position: BoundaryPosition },

    #[error("input array #{index} belongs to a different PJRT client than the first input array")]
    InputArrayClientMismatch { index: usize },

    #[error(
        "{position} is unreduced along the mesh axes {axes:?}, which the executable cannot receive because a staged \
         type does not record a pending reduction over auto mesh axes; reduce it (e.g., with `Array::to_placement` \
         onto a sharding without unreduced axes), or place it over explicit mesh axes, before a compiled function \
         or an eager operation receives it"
    )]
    UnreducedAutoAxisInput { position: BoundaryPosition, axes: Vec<String> },

    #[error(
        "{position} is placed as `{actual}`, but the executable receives it as `{expected}`, whose pending reduction \
         differs, and a reshard cannot change a pending reduction; complete the reduction (e.g., with \
         `Array::to_placement` onto a sharding without unreduced axes) or pass the input with the pending reduction \
         that the executable declares"
    )]
    PendingReductionMismatch { position: BoundaryPosition, expected: Box<Sharding>, actual: Box<Sharding> },

    #[error("input array #{index} has no addressable shard for device {device_id}")]
    MissingInputShard { index: usize, device_id: DeviceId },

    #[error("input array #{index} has an unexpected addressable shard for device {device_id}")]
    UnexpectedInputShard { index: usize, device_id: DeviceId },

    #[error("external reference state requires an invocation that takes references")]
    StatefulInvocationRequired,

    #[error(
        "the executable of a module lowered for several platforms takes a platform index, but its program was not \
         given one"
    )]
    MissingPlatformIndex,

    #[error("ordered I/O requires a fixed fully addressable single-process device assignment")]
    UnsupportedOrderedIoDeviceAssignment,

    #[error("multi-device ordered I/O requires every ordered occurrence to declare `DeviceOrderedIo`")]
    MissingDeviceOrderedIo,

    #[error("asynchronous XLA execution failed: {reason}")]
    AsynchronousFailure { reason: Arc<str> },
}

/// Input buffers of one PJRT execution. Device groups follow [`Self::addressable_device_ids`], and buffers within
/// each group follow the order of the input arrays. For direct calls to [`LoadedExecutable::execute`], the caller is
/// responsible for observing the completion of the input arrays' producers. These arguments retain only the buffers,
/// and a producer's [`Array::execution_fence`] can report a failure even when its buffers are ready. Call
/// [`Array::block_until_ready`] before converting the arrays, or retain their fences and wait for them
/// before submitting effects or reporting successful completion.
pub struct ExecutionArguments {
    /// Addressable devices in the same order as [`Self::inputs_by_device`].
    addressable_device_ids: Arc<[DeviceId]>,

    /// Execution inputs grouped by addressable device.
    inputs_by_device: Vec<Vec<ExecutionInput<'static>>>,
}

impl ExecutionArguments {
    /// Creates execution arguments that pass `arrays` to [`LoadedExecutable::execute`] without donating any of them.
    /// Each entry in `addressable_device_ids` selects one device group, with one buffer per array in `arrays` order.
    /// The executable and all arrays must belong to the same PJRT client. Refer to [`ExecutionArguments`] for producer
    /// fences and [`Self::from_arrays_with_donation`] for the errors.
    #[inline]
    pub fn from_arrays(arrays: Vec<Array>, addressable_device_ids: &[DeviceId]) -> Result<Self, Error> {
        let donation_flags = vec![false; arrays.len()];
        Self::from_arrays_with_donation(arrays, addressable_device_ids.into(), donation_flags.as_slice())
    }

    /// Creates execution arguments from `arrays` like [`Self::from_arrays`], honoring `donation_flags` only for
    /// arrays that this function can take exclusive ownership of. A requested donation is silently downgraded to a
    /// non-donating input when the array has another clone or any of its shard buffers is shared (e.g., through a
    /// clone of the [`Arc`] that [`ArrayShard::buffer`] returns). Otherwise, every shard buffer of the array leaves the
    /// allocation that the array shared with any [`Weak`](std::sync::Weak) handle of it, so that no handle other than
    /// the result can reach a buffer that a donating execution invalidates. Donation is all or nothing per array,
    /// because PJRT requires the same donation flag for an input on every device. A clone of a donatable buffer that
    /// a caller takes from [`Self::inputs_by_device`] observes an invalid buffer once an execution has consumed it.
    /// Callers that need to observe the effective decision can inspect [`ExecutionInput::donatable`] on the result.
    /// Donation only permits PJRT to reuse the buffers of an input for the outputs, which it may not do.
    ///
    /// # Errors
    ///
    /// Returns [`ExecutionError::DonationFlagCountMismatch`] if `donation_flags` does not have one
    /// flag per array, [`ShardingError::DuplicateDeviceId`] if `addressable_device_ids` repeats a device,
    /// [`ExecutionError::InputArrayClientMismatch`] if an array belongs to another PJRT client than the first one,
    /// and [`ExecutionError::UnexpectedInputShard`] or [`ExecutionError::MissingInputShard`] if an array does not
    /// hold exactly one buffer on each of the addressable devices.
    pub fn from_arrays_with_donation(
        arrays: Vec<Array>,
        addressable_device_ids: Arc<[DeviceId]>,
        donation_flags: &[bool],
    ) -> Result<Self, Error> {
        if donation_flags.len() != arrays.len() {
            return Err(Error::Execution(ExecutionError::DonationFlagCountMismatch {
                expected: arrays.len(),
                actual: donation_flags.len(),
            }));
        }

        if !addressable_device_ids.is_sorted_by(|left, right| left < right) {
            let mut seen = BTreeSet::new();
            for &device_id in addressable_device_ids.iter() {
                if !seen.insert(device_id) {
                    return Err(ShardingError::DuplicateDeviceId { id: device_id }.into());
                }
            }
        }

        // Every array must have exactly one buffer on each addressable device and none elsewhere. Its shards are
        // looked up by device in constant time, and counting its buffers detects buffers on other devices.
        let client = arrays.first().map(Array::client);
        let mut inputs_by_device = (0..addressable_device_ids.len())
            .map(|_| Vec::with_capacity(arrays.len()))
            .collect::<Vec<Vec<ExecutionInput<'static>>>>();
        for (index, (array, &requested)) in arrays.into_iter().zip(donation_flags).enumerate() {
            if client.is_some_and(|client| !std::ptr::eq(array.client(), client)) {
                return Err(Error::Execution(ExecutionError::InputArrayClientMismatch { index }));
            }

            if array.shards().iter().filter(|shard| shard.buffer().is_some()).count() != addressable_device_ids.len()
                && let Some(device_id) = array
                    .shards()
                    .iter()
                    .filter(|shard| shard.buffer().is_some())
                    .map(|shard| shard.device().id())
                    .find(|device_id| !addressable_device_ids.contains(device_id))
            {
                return Err(Error::Execution(ExecutionError::UnexpectedInputShard { index, device_id }));
            }

            if requested && array.has_unique_shard_buffers() {
                // The array is consumed here, so the shard of each device is found before its buffers are taken.
                let shard_indices = addressable_device_ids
                    .iter()
                    .map(|&device_id| {
                        array
                            .device_shard(device_id)
                            .filter(|shard| shard.buffer().is_some())
                            .map(ArrayShard::index)
                            .ok_or(Error::Execution(ExecutionError::MissingInputShard { index, device_id }))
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
                        .ok_or(Error::Execution(ExecutionError::MissingInputShard { index, device_id }))?;
                    device_inputs.push(ExecutionInput { buffer: Arc::clone(buffer), donatable: false });
                }
            }
        }

        Ok(Self { addressable_device_ids, inputs_by_device })
    }

    /// Returns the addressable device IDs corresponding to [`Self::inputs_by_device`].
    #[inline]
    pub fn addressable_device_ids(&self) -> &[DeviceId] {
        &self.addressable_device_ids
    }

    /// Returns one group per device in [`Self::addressable_device_ids`] order. Each group's inputs follow the array
    /// order passed to [`Self::from_arrays`] or [`Self::from_arrays_with_donation`].
    #[inline]
    pub fn inputs_by_device(&self) -> &[Vec<ExecutionInput<'static>>] {
        self.inputs_by_device.as_slice()
    }

    /// Creates PJRT [`ExecutionDeviceInputs`] in the same device order as [`Self::addressable_device_ids`].
    #[inline]
    pub fn as_execution_device_inputs<'l>(&'l self) -> Vec<ExecutionDeviceInputs<'static, 'l>> {
        self.inputs_by_device.iter().map(|inputs| ExecutionDeviceInputs::from(inputs.as_slice())).collect()
    }

    /// Appends one non-donatable hidden input per addressable device (i.e., an ordered I/O token or the platform
    /// index), which never passes through array construction. The execution boundary validates the device assignment
    /// before calling this function.
    fn push_input_buffers(&mut self, buffers: Vec<Arc<Buffer<'static>>>) {
        assert_eq!(buffers.len(), self.inputs_by_device.len());
        for (inputs, buffer) in self.inputs_by_device.iter_mut().zip(buffers) {
            inputs.push(ExecutionInput::from(buffer));
        }
    }
}

impl Debug for ExecutionArguments {
    #[inline]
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
    /// Validates that this session's PJRT client owns `program`.
    pub(crate) fn validate_program_owner(&self, program: &CompiledProgram) -> Result<(), Error> {
        if program.executable().is_owned_by(self.client()) {
            Ok(())
        } else {
            Err(Error::Execution(ExecutionError::ExecutableClientMismatch))
        }
    }

    /// Validates that each array among `logical_inputs` belongs to this session's PJRT client. The first
    /// `capture_count` positions are captures, and [`None`] skips a position. Distinct clients can use the same
    /// device IDs, so both eager calls and executable invocations check client identity before passing buffers to PJRT.
    pub(crate) fn validate_input_clients<'o>(
        &self,
        logical_inputs: impl IntoIterator<Item = Option<&'o Array>>,
        capture_count: usize,
    ) -> Result<(), Error> {
        match logical_inputs
            .into_iter()
            .position(|input| input.is_some_and(|input| !std::ptr::eq(input.client(), self.client())))
        {
            Some(index) => Err(Error::Execution(ExecutionError::InputClientMismatch {
                position: BoundaryPosition::from_logical_input(index, capture_count),
            })),
            None => Ok(()),
        }
    }

    /// Places the logical inputs of a stateless program once. Keep producer fences and disable donation so that
    /// repeated submissions can read the same buffers, even when the compiler permits their reuse for outputs.
    pub(crate) fn prepare_bound_arguments(
        &self,
        program: &CompiledProgram,
        logical_inputs: Vec<Array>,
    ) -> Result<PreparedArguments, Error> {
        if program.requires_stateful_call() {
            return Err(ExecutionError::StatefulInvocationRequired.into());
        }

        let types = program.invocation().logical_input_types();

        check_count!("input", logical_inputs, types.len(), ProgramError);

        for (declared, input) in types.iter().zip(&logical_inputs) {
            validate_input_type(declared, &input.r#type())?;
        }

        // Admit the runtime before materializing any inputs. The resources themselves belong to one call and
        // cannot be shared with a later or concurrent submission.
        let _resources = self.prepare_execution_resources(program)?;

        let mut prepared = self.prepare_execution(program, logical_inputs, &[])?;
        prepared.executable_donation_flags.fill(false);
        prepared.into_prepared_arguments()
    }

    /// Submits arguments prepared for this session and program. Each invocation acquires fresh reservations and
    /// returns the whole execution fence, including when reconstruction of its outputs fails.
    pub(crate) fn submit_bound_arguments(
        &self,
        program: &CompiledProgram,
        arguments: &PreparedArguments,
    ) -> Execution<Vec<Array>, Error> {
        let (submission, _) = self.submit_with_profiler_using_arrays(
            program,
            ArrayInputs::Bound(arguments),
            None::<fn(&Session) -> Option<()>>,
            || {},
        );
        pending_execution(submission)
    }

    /// Enqueues a stateless `program` and returns its possibly still pending flat outputs together with the fence of
    /// the whole execution, which also reports a failure of the producer of an input. Programs with external reference
    /// state must flow through [`Self::execute_async_with_profiler`] instead, which owns the reference transaction and
    /// the hidden outputs that carry final reference states. The backend may execute inline or return pending arrays
    /// and a completion fence. This function adds no wait solely because public outputs are empty. Bounded dynamic
    /// boundaries can introduce additional waits. Inputs below their bounds are padded to those bounds before launch,
    /// and each dynamic output reads its hidden extent scalar before constructing the logical output type. Erased
    /// inputs of the zero data type await producer completion before launch because they have no physical buffer to
    /// carry that dependency. A failure to reconstruct the outputs waits for completion before returning an error,
    /// because only a successful return can carry the fence.
    pub(crate) fn execute_async_using_arrays(
        &self,
        program: &CompiledProgram,
        logical_inputs: Vec<Array>,
    ) -> Result<PjrtExecution<Vec<Array>>, Error> {
        self.execute_with_profiler_using_arrays(program, logical_inputs, None::<fn(&Session) -> Option<()>>, || {})
            .0
    }

    /// Executes a program with array inputs. Output arrays retain completion, while an execution without outputs or
    /// effects waits here so failures remain observable.
    pub(crate) fn execute_using_arrays(
        &self,
        program: &CompiledProgram,
        logical_inputs: Vec<Array>,
    ) -> Result<Vec<Array>, Error> {
        let execution = self.execute_async_using_arrays(program, logical_inputs)?;
        wait_for_unobservable_execution(program, &execution)?;
        Ok(execution.into_output())
    }

    /// Submits a stateless `program` as [`Self::execute_async_using_arrays`] does and, when `start_profiler` is given,
    /// starts a profiler right before the submission to PJRT. The profiled submission first waits for the producer
    /// execution fences, the addressable input shard buffers, and the ordered predecessor tokens of this process, so
    /// that the profiler observes only this execution. It does not wait for the send fences of outgoing arrays, which
    /// depend on other processes. `start_profiler` runs only when all of those inputs succeeded. The executable is
    /// submitted even when one failed, so the processes that take part in its collectives are never left waiting and
    /// the failure reaches the outputs as it does without a profiler. `after_submission` runs synchronously on this
    /// thread, exactly once, right after PJRT accepts the submission and before the outputs are reconstructed. It does
    /// not run for a call that fails before that, so it tells such a call from one that fails while it reconstructs the
    /// outputs of submitted work. Returns the submission together with whatever `start_profiler` returned, so that the
    /// caller can stop a started profiler on every path, including a submission that failed after the profiler started.
    #[inline]
    pub(crate) fn execute_with_profiler_using_arrays<P, F>(
        &self,
        program: &CompiledProgram,
        logical_inputs: Vec<Array>,
        start_profiler: Option<F>,
        after_submission: impl FnOnce(),
    ) -> (Result<PjrtExecution<Vec<Array>>, Error>, Option<P>)
    where
        F: FnOnce(&Session) -> Option<P>,
    {
        let (submission, profiler) = self.submit_with_profiler_using_arrays(
            program,
            ArrayInputs::Logical(logical_inputs),
            start_profiler,
            after_submission,
        );
        (drain_failed_submission(submission), profiler)
    }

    /// Submits a compiled program that binds no external reference on flat `inputs` and, when `start_profiler`
    /// is given, starts a profiler right before the submission to PJRT. A successful submission returns a
    /// [`PjrtExecution`] without allocating a separate completion, even for a program without outputs. If
    /// output reconstruction fails, this function waits for the execution before reporting the failure. Refer to
    /// [`Self::execute_with_profiler_using_arrays`] for when the profiler starts, for when `after_submission` runs,
    /// and for what this function returns.
    #[inline]
    pub(crate) fn execute_without_references_with_profiler<P, F>(
        &self,
        program: &CompiledProgram,
        inputs: Vec<Value>,
        start_profiler: Option<F>,
        after_submission: impl FnOnce(),
    ) -> (Result<PjrtExecution<Vec<Value>>, Error>, Option<P>)
    where
        F: FnOnce(&Session) -> Option<P>,
    {
        let (submission, profiler) =
            self.submit_without_references_with_profiler(program, inputs, start_profiler, after_submission);
        (drain_failed_submission(submission), profiler)
    }

    /// Submits `program` on flat `inputs` without profile-guidance dispatch and returns an [`Execution`] that carries
    /// the completion of the whole call. A program that binds external references runs as a reference transaction,
    /// and any other program runs through [`Self::submit_without_references_with_profiler`]. When `start_profiler`
    /// is given, a profiler starts right before the submission to PJRT. The profiled submission first waits, before
    /// it locks any reference, for the reference dependencies, the producer fences, the addressable shard buffers,
    /// and the ordered tokens of this process. `after_submission` runs as it does for
    /// [`Self::execute_with_profiler_using_arrays`], before any reference state is published. Returns the execution
    /// together with whatever `start_profiler` returned.
    pub(crate) fn execute_async_with_profiler<P, F>(
        &self,
        program: &CompiledProgram,
        inputs: Vec<Value>,
        mut start_profiler: Option<F>,
        after_submission: impl FnOnce(),
    ) -> (Execution<Vec<Value>, Error>, Option<P>)
    where
        F: FnOnce(&Session) -> Option<P>,
    {
        if let Err(error) = validate_effect_dispatch() {
            return (Execution::ready(Err(error)), None);
        }

        if program.invocation().reference_states().is_empty() {
            let (execution, profiler_state) =
                self.submit_without_references_with_profiler(program, inputs, start_profiler.take(), after_submission);

            return (pending_execution(execution), profiler_state);
        }

        let mut profiler_state = None;

        // The closure lets every step below return early with `?`, while this function still returns the state of
        // a profiler that was started before the failure, which the caller has to stop. An error that the closure
        // returns happened before any reference state was published, so it becomes an execution that is already
        // complete. A failure after that point is instead carried by a pending execution that the closure returns.
        let prepared = (|| -> Result<_, Error> {
            check_count!("input", inputs, program.invocation().logical_input_types().len(), ProgramError);
            let reference_state_input_indices = program
                .invocation()
                .reference_states()
                .iter()
                .map(|state| state.source().flat_input_index(program.invocation().capture_count()))
                .collect::<Result<Vec<_>, _>>()?;

            // Discharge retains each reference's position but replaces its type with the referent's array type. The
            // compiled binding table restores that distinction without a signature supplied by the caller. Its indices
            // are validated in increasing order during lowering and persistent executable restoration.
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

            let (captures, public_inputs) = inputs.split_at(program.invocation().capture_count());

            validate_reference_boundary(public_inputs.iter(), captures.iter()).map_err(ProgramError::from)?;

            let mut bindings = Vec::<(ReferenceId, ArrayReference<Array>)>::with_capacity(
                program.invocation().reference_states().len(),
            );
            for (state, &logical_input_index) in
                program.invocation().reference_states().iter().zip(&reference_state_input_indices)
            {
                let Value::Reference(reference) = &inputs[logical_input_index] else {
                    unreachable!("the kind of every input was validated above")
                };

                let reference = reference.handle();
                let position =
                    BoundaryPosition::from_logical_input(logical_input_index, program.invocation().capture_count());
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
                            "external state {} reference type `{}` does not refine effective compiled state type `{}`",
                            position,
                            actual_type.referent(),
                            effective_type,
                        ),
                    }));
                }

                // The hidden output of a mutation has the effective compiled state type. Its holder requires an
                // exact type match when storing the replacement, even for a layout that the input leaves open.
                if state.is_mutated() && &effective_type != actual_type.referent() {
                    return Err(ProgramError::InvalidArgument {
                        message: format!(
                            "mutated external state {} requires reference type `{}` for its replacement, but got `{}`",
                            position,
                            effective_type,
                            actual_type.referent(),
                        ),
                    }
                    .into());
                }

                if !reference.is_storage_root() {
                    return Err(Error::from(ProgramError::InvalidArgument {
                        message: format!(
                            "external state {position} must be a root reference handle that uses its allocation's \
                             stored type identities",
                        ),
                    }));
                }

                bindings.push((reference.id(), reference.clone()));
            }

            // Every path in this repository that locks multiple holders acquires their guards in ascending identity
            // order. This ordering is the invariant that prevents deadlocks between overlapping stateful calls, and
            // it must be preserved while guards remain held from submission through the commit of hidden state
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
            let mut resources = self.prepare_execution_resources(program)?;
            let donation_overrides =
                reference_state_input_indices.iter().map(|&index| (index, false)).collect::<Vec<_>>();

            // Keep reference lifecycle failures classified as reference errors at the execution boundary.
            let lock_bindings = || {
                bindings
                    .iter()
                    .map(|(_, reference)| {
                        reference.lock_storage().map_err(|error| match error.downcast_custom::<ReferenceError>() {
                            Some(reference_error) => Error::from(reference_error.clone()),
                            None => Error::from(error),
                        })
                    })
                    .collect::<Result<Vec<ReadyOrPendingReferenceGuard<'_, Array>>, Error>>()
            };

            // Each attempt derives its output commitment from its public inputs, including reference snapshots,
            // before it can be submitted.
            let mut output_commitment;
            let mut submission: Option<PreparedSubmission> = None;
            let (
                execution,
                input_refinements,
                publication,
                replacement_transactions,
                read_only_guards,
                prepared_replacements,
            ) = loop {
                let guards = lock_bindings()?;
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
                                "external state {} reference mesh does not match the compiled device mesh",
                                BoundaryPosition::from_logical_input(
                                    logical_input_index,
                                    program.invocation().capture_count(),
                                ),
                            ),
                        }));
                    }

                    execution_inputs[logical_input_index] = Value::Array(snapshot);
                }

                // The snapshots are taken, so the references are unlocked for the preparation and the waits below,
                // which can block. They are locked again further down, which would deadlock while these guards live.
                drop(guards);

                let arrays = execution_inputs
                    .into_iter()
                    .map(ValueProjection::<ArrayType>::into_projected)
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(ProgramError::from)?;
                let prepared_execution = self.prepare_execution(program, arrays, donation_overrides.as_slice())?;

                output_commitment = prepared_execution.output_commitment;

                let dependencies =
                    observations.iter().filter_map(|observation| observation.dependency().cloned()).collect::<Vec<_>>();
                let input_fences = prepared_execution.input_fences();
                match &mut submission {
                    Some(submission) => submission.prepare_dependencies(input_fences, &dependencies)?,
                    None => submission = Some(self.prepare_submission(program, input_fences, &dependencies)?),
                }

                let mut prior_work_failed = false;
                if start_profiler.is_some() {
                    // Wait unlocked for observed reference dependencies, producer fences, addressable shard buffers,
                    // and ordered tokens so prior device work does not overlap the profiler capture window. Wait
                    // failures do not abort early so failed producers follow normal reference poisoning and effect
                    // barrier reporting after `lock_bindings()`, while suppressing `start_profiler` so doomed inputs
                    // never start a profiler or consume `profile_attempts`.
                    for dependency in &dependencies {
                        if dependency.r#await().is_err() {
                            prior_work_failed = true;
                        }
                    }

                    if let Some(prepared_submission) = &submission {
                        for fence in &prepared_submission.input_fences {
                            if fence.block_until_ready().is_err() {
                                prior_work_failed = true;
                            }
                        }

                        if let Some(tokens) = &prepared_submission.ordered_tokens {
                            for token in tokens {
                                match token.ready().and_then(|ready| ready.r#await()) {
                                    Ok(()) => {}
                                    Err(_) => prior_work_failed = true,
                                }
                            }
                        }
                    }

                    for array in &prepared_execution.executable_inputs {
                        for shard in array.addressable_shards() {
                            if let Some(buffer) = shard.buffer()
                                && buffer.ready().and_then(|ready| ready.r#await()).is_err()
                            {
                                prior_work_failed = true;
                            }
                        }
                    }
                }

                let guards = lock_bindings()?;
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
                    // Both hold the locks of their references, and the readers that hold the leases may need those
                    // references to finish. They are released before the wait and locked again by the next attempt.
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

                // Observation validation under the ordered guards commits this attempt. Dropping the original logical
                // inputs here releases only retry ownership, allowing ordinary inputs to remain donatable.
                drop(inputs.take());

                // Nothing has been submitted or published yet, so a failed projection simply releases the guards.
                let (arguments, input_refinements) = prepared_execution.into_arguments()?;
                let read_only_guard_storage = RefCell::new(read_only_guards);
                let prepared_replacement_storage = RefCell::new(prepared_replacements);
                let publication: RefCell<Option<ReferenceCompletion>> = RefCell::new(None);
                let replacement_transactions = RefCell::new(Vec::with_capacity(mutated_outputs.len()));

                if !prior_work_failed {
                    profiler_state = start_profiler.take().and_then(|start| start(self));
                }

                let execution = self.submit(program, arguments, submission.take().unwrap(), &mut resources, |fence| {
                    after_submission();
                    let mut completions = dependencies;
                    completions.push(ReferenceCompletion::new(ExecutionCompletion { fence: fence.clone() }));

                    #[cfg(test)]
                    if let Some(injected) = tests::take_stateful_completion_injection() {
                        completions.push(injected);
                    }

                    let completion = ReferenceCompletion::joined(completions);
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
                });

                break (
                    execution,
                    input_refinements,
                    publication.into_inner(),
                    replacement_transactions.into_inner(),
                    read_only_guard_storage.into_inner(),
                    prepared_replacement_storage.into_inner(),
                );
            };

            let Some(completion) = publication else {
                let Err(error) = execution else {
                    unreachable!("successful PJRT submission must publish reference state")
                };
                return Err(error);
            };

            debug_assert!(prepared_replacements.is_empty());

            // A submission that failed after the handoff and a failed reconstruction of the hidden final states both
            // leave the replacements that the submission began without a value, so both poison them below.
            let submitted = execution.and_then(|execution| {
                let (executable_outputs, fence) = execution.into_parts();
                let mut executable_outputs = executable_outputs?.into_iter().map(Some).collect::<Vec<_>>();

                #[cfg(test)]
                tests::take_execution_failure_injection(
                    tests::ExecutionFailureInjection::BeforeHiddenReplacementCommit,
                )?;

                let hidden_outputs = self.reconstruct_outputs(
                    program,
                    &mut executable_outputs,
                    fence.clone(),
                    program.invocation().output_count()..program.logical_output_types().len(),
                    output_commitment,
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

                Ok((executable_outputs, fence, replacements))
            });

            let (mut executable_outputs, fence, replacements) = match submitted {
                Ok(submitted) => submitted,
                Err(error) => {
                    let reason = error.to_string();
                    for (_, transaction) in replacement_transactions {
                        transaction.poison(reason.clone());
                    }
                    return Ok(Execution::pending(Err(error), completion, |reason| {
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
                        return Ok(Execution::pending(Err(error.into()), completion, |reason| {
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

            // The reference states are committed at this point, so a failure below must not leave through the `?` of
            // the enclosing closure, which would report a call that submitted nothing. This closure collects such a
            // failure as the public result of the pending execution instead, which still carries the completion.
            let public_result = (|| -> Result<_, Error> {
                #[cfg(test)]
                tests::take_execution_failure_injection(tests::ExecutionFailureInjection::BeforePublicReconstruction)?;

                let public_outputs = self.reconstruct_outputs(
                    program,
                    &mut executable_outputs,
                    fence,
                    0..program.invocation().output_count(),
                    output_commitment,
                )?;

                program.validate_output_refinements(&input_refinements, program.output_types(), &public_outputs)?;

                if executable_outputs.iter().any(Option::is_some) {
                    return Err(
                        ProgramError::MalformedProgram("executable returned an unclaimed output".to_string()).into()
                    );
                }

                program.validate_output_types(&public_outputs)?;

                Ok(public_outputs.into_iter().map(Value::Array).collect())
            })();

            Ok(Execution::pending(public_result, completion, |reason| {
                Error::Execution(ExecutionError::AsynchronousFailure { reason })
            }))
        })();

        (prepared.unwrap_or_else(|error| Execution::ready(Err(error))), profiler_state)
    }

    /// Validates the program and prepares its runtime resources before input materialization and effect reservation.
    /// Everything that can reject the program from the program and this session alone is checked here, so that no
    /// input is observed, moved, or consumed for a program that cannot be submitted.
    ///
    /// # Errors
    ///
    /// Returns [`ExecutionError::MissingPlatformIndex`] if the executable takes a platform index that its program was
    /// not given, [`ExecutionError::UnsupportedOrderedIoDeviceAssignment`] if a program with ordered I/O does not run
    /// on a fully addressable mesh of one process, and [`ExecutionError::MissingDeviceOrderedIo`] if such a program
    /// runs a replica on each of several devices without declaring an order per device. The errors of the owner check,
    /// of the kernel participants, and of the runtime extensions are returned unchanged, and they come first.
    fn prepare_execution_resources(&self, program: &CompiledProgram) -> Result<ExecutionResources, Error> {
        validate_effect_dispatch()?;
        self.validate_program_owner(program)?;

        let invocation = program.invocation();
        if invocation.kernel_execution_key().is_some() {
            self.client().validate_kernel_participants(invocation.mesh())?;
        }

        // The kernel of a native peer call accesses the buffers of all devices directly.
        if invocation.has_native_peer_call()
            && !self.target()?.is_fully_addressable_single_process_mesh(invocation.mesh())
        {
            return Err(KernelCallError::Invalid {
                message: "native peer calls require the submitting process to address every mesh device".to_string(),
            }
            .into());
        }

        let resources = self.runtimes().prepare(
            invocation.runtime_requirements(),
            invocation.mesh(),
            invocation.kernel_runtimes(),
        )?;

        let boundary_mapping = invocation.boundary_mapping();
        let metadata = program.execution_metadata();
        if boundary_mapping.platform_index_input_index().is_some() && metadata.platform_index_buffers.is_none() {
            return Err(ExecutionError::MissingPlatformIndex.into());
        }

        if boundary_mapping.has_ordered_io() {
            if !self.target()?.is_fully_addressable_single_process_mesh(invocation.mesh()) {
                return Err(ExecutionError::UnsupportedOrderedIoDeviceAssignment.into());
            }

            // A program that is partitioned across its devices runs every `OrderedIo` effect on the first of them,
            // so one order spans the devices. Devices that each run a replica of the program provide an order only
            // per device.
            let is_partitioned = invocation
                .pjrt_compilation_options()
                .executable_build_options
                .as_ref()
                .is_some_and(|options| options.use_shardy_partitioner);
            if metadata.addressable_device_ids.len() > 1 && !is_partitioned && !boundary_mapping.has_device_ordered_io()
            {
                return Err(ExecutionError::MissingDeviceOrderedIo.into());
            }
        }

        Ok(resources)
    }

    /// Materializes and validates execution arguments without submitting the executable.
    fn prepare_execution(
        &self,
        program: &CompiledProgram,
        logical_inputs: Vec<Array>,
        donation_overrides: &[(usize, bool)],
    ) -> Result<PreparedExecution, Error> {
        let mesh = program.invocation().mesh();
        check_count!("input", logical_inputs, program.invocation().logical_input_types().len(), ProgramError);

        // An input that the executable never reads has no executable input, and the boundary mapping records it as
        // unread, so it is neither checked, nor required to hold buffers, nor waited for, whatever its data type.
        // An erased input of the zero data type that the executable reads is not unread, and its producer is still
        // observed below.
        let is_unread = |index: usize| program.invocation().boundary_mapping().is_unread_input(index);

        // Check every input, captures included, before anything observes, erases, converts, or donates it.
        // The session owns the program.
        let checked = logical_inputs.iter().enumerate().map(|(index, input)| (!is_unread(index)).then_some(input));
        self.validate_input_clients(checked, program.invocation().capture_count())?;

        // Outputs are committed when a public input is, which is decided here, once, for every execution path.
        // An input that the executable never reads commits nothing.
        let public_inputs = || {
            logical_inputs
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
        let static_inputs_match =
            metadata.static_inputs
                && program.invocation().logical_input_types().iter().zip(logical_inputs.iter()).all(
                    |(declared, input)| {
                        let actual = input.r#type();
                        declared.data_type() == actual.data_type()
                            && declared.shape() == actual.shape()
                            && declared.layout() == actual.layout()
                            && declared.memory() == actual.memory()
                    },
                );
        let input_refinements = if static_inputs_match {
            <ArrayType as CoreType>::Refinements::default()
        } else {
            let refinement_input_types = program
                .invocation()
                .logical_input_types()
                .iter()
                .zip(&logical_inputs)
                .map(|(declared, actual)| {
                    // Preserve every observed type component except the sharding, so that refinement still rejects
                    // a wrong data type, layout, memory space, rank, or extent.
                    actual.r#type().into_owned().with_sharding(declared.sharding().cloned()).map_err(Error::from)
                })
                .collect::<Result<Vec<_>, _>>()?;

            <ArrayType as CoreType>::Refinements::from_local_declarations(
                program.invocation().logical_input_types().iter(),
                refinement_input_types.iter(),
            )
            .map_err(ProgramError::from)?
        };

        // Validate the logical public inputs before padding, erasing, donating, or moving any buffers.
        // Captures, including hidden session constants, are placed on the executable's mesh.
        for (index, input) in logical_inputs.iter().skip(program.invocation().capture_count()).enumerate() {
            if !is_unread(program.invocation().capture_count() + index) {
                validate_committed_input_devices(input, index, mesh)?;
            }
        }

        // The runtime sharding of an input records a pending reduction over auto mesh axes, which its type omits, so
        // validation against the declared type cannot see it. Every execution path prepares its inputs here. Every
        // logical input that the executable reads is admitted, also one that has no executable input (i.e., a static
        // input of the zero data type, which is erased below), because the admission concerns the logical value and
        // not its buffers, and an eager call admits the same input alike. The executable receives such an input as
        // its declared type states. An input that the executable never reads is not admitted.
        for (index, (input, executable_index)) in
            logical_inputs.iter().zip(program.invocation().boundary_mapping().input_mapping()).enumerate()
        {
            match executable_index {
                Some(executable_index) => {
                    let expected = &program.invocation().executable_input_shardings()[*executable_index];
                    validate_input_reduction(input.sharding(), expected, index, program.invocation().capture_count())?;
                }
                None if input.sharding().unreduced_axes().is_empty() || is_unread(index) => {}
                None => {
                    let expected =
                        program.invocation().logical_input_types()[index].sharding().cloned().unwrap_or_else(|| {
                            Sharding::replicated(input.sharding().mesh().clone(), input.sharding().rank())
                        });
                    validate_input_reduction(input.sharding(), &expected, index, program.invocation().capture_count())?;
                }
            }
        }

        // Erased inputs of the zero data type have no buffers through which PJRT could order consumer work after their
        // producers. Observe completion before dropping those inputs, including before any consumer effects run.
        for (index, (input, executable_index)) in
            logical_inputs.iter().zip(program.invocation().boundary_mapping().input_mapping()).enumerate()
        {
            if executable_index.is_none() && !is_unread(index) {
                input.block_until_ready()?;
            }
        }

        // Without hidden extent scalars, executable inputs are a projection of the logical inputs, which is the
        // identity for most programs. Bounded dynamic inputs are padded to their bounds instead.
        let executable_inputs = if program.invocation().boundary_mapping().input_dimensions().is_empty() {
            if metadata.executable_input_logical_indices.iter().copied().eq(0..logical_inputs.len()) {
                logical_inputs
            } else {
                metadata
                    .executable_input_logical_indices
                    .iter()
                    .map(|&index| logical_inputs[index].clone())
                    .collect()
            }
        } else {
            // Place every input on the sharding with which the executable receives it before padding it, as an eager
            // call does, because padding an input that arrives split unevenly would compile that uneven split. Inputs
            // of the zero data type carry no payload to pad, and `Self::materialize_zero_space_carriers` builds their
            // carriers on the receiving placement. Placing first would also introduce a pending reduction that the
            // receiving sharding has and an input below its bound does not, which padding then refuses. Such an input
            // is rejected here, from global facts alone, so every process rejects it alike, before any input is placed.
            let capture_count = program.invocation().capture_count();
            for (logical_input_index, (input, executable_index)) in
                logical_inputs.iter().zip(program.invocation().boundary_mapping().input_mapping()).enumerate()
            {
                let Some(executable_index) = executable_index else {
                    continue;
                };

                let expected = &program.invocation().executable_input_shardings()[*executable_index];
                let actual_shape = input.r#type().static_shape();
                let bound_shape = metadata.executable_input_types[*executable_index].static_shape();

                if let (Some(actual_shape), Some(bound_shape)) = (actual_shape, bound_shape)
                    && actual_shape != bound_shape
                    && !input.data_type().is_zero()
                    && !expected.unreduced_axes().is_empty()
                    && input.sharding().unreduced_axes().is_empty()
                {
                    return Err(ProgramError::InvalidArgument {
                        message: format!(
                            "bounded dynamic {} has runtime shape {:?} below its bound {:?}, and the input sharding \
                             of the function introduces a pending reduction along the mesh axes {:?}, which padding \
                             does not support; pass it at its bound or declare the input without the pending \
                             reduction",
                            BoundaryPosition::from_logical_input(logical_input_index, capture_count),
                            actual_shape.as_slice(),
                            bound_shape.as_slice(),
                            expected.unreduced_axes(),
                        ),
                    }
                    .into());
                }
            }

            let logical_inputs = logical_inputs
                .into_iter()
                .zip(program.invocation().boundary_mapping().input_mapping())
                .map(|(input, executable_index)| match executable_index {
                    Some(executable_index) if !input.data_type().is_zero() => {
                        // Apply the executable's usual placement rules before padding. An input already on the
                        // expected mesh and sharding can still need missing buffers filled from local replicas.
                        let expected = &program.invocation().executable_input_shardings()[*executable_index];
                        self.prepare_input_shards(input, mesh, expected, self.client().process_index()?)
                    }
                    _ => Ok(input),
                })
                .collect::<Result<Vec<_>, Error>>()?;

            self.materialize_bounded_dynamic_inputs(
                mesh,
                program.invocation().boundary_mapping(),
                capture_count,
                metadata.executable_input_types.as_slice(),
                logical_inputs,
            )?
        };

        let executable_inputs = if metadata.zero_space_inputs {
            self.materialize_zero_space_carriers(mesh, metadata.executable_input_types.as_slice(), executable_inputs)?
        } else {
            executable_inputs
        };
        let mut executable_inputs =
            self.reshard_inputs_if_needed(mesh, program.invocation().executable_input_shardings(), executable_inputs)?;

        // A logical input without a layout constraint admits any physical representation. Match the compiled signature
        // before handing buffers to PJRT, which otherwise reads their storage in its expected order. A declared layout
        // that differs from the expected one always needs a conversion, and an input without a declared layout needs
        // one only when the buffer of one of its shards has another layout, which requires observing the buffers.
        for (input, physical_type) in executable_inputs.iter_mut().zip(&metadata.executable_input_types) {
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
                // Keep the mesh and sharding so placement only converts shard storage. This preserves splits over
                // auto mesh axes and contributions along unreduced axes, even when the input type omits them. The
                // resulting fence covers the producer and any background copies. Restore the input's commitment
                // and local assignment because placement normally commits the result to the target devices.
                let (committed, locally_assigned) = (input.is_committed(), input.is_locally_assigned());
                let target =
                    Placement::new(input.mesh().clone(), input.sharding().clone())?.with_layout(expected.clone());
                *input = input
                    .clone()
                    .place_within_client(self, &target, false)?
                    .with_committed(committed)
                    .with_locally_assigned(locally_assigned);
            }
        }

        // The native handler of a peer call looks up its own address of a buffer among the allocations of the program
        // and takes the address of the allocation with the same index on the peer. If two inputs share a buffer, the
        // lookup can return the index of either one, and another device can choose differently. The kernel then reads
        // the wrong input of its peer, or XLA aborts the process. This can happen even if only one of the two inputs
        // reaches the call, so give every input of the program its own buffers.
        //
        // No other value can share the address of an input. All devices run one executable, whose buffer assignment
        // decides which of its values share an allocation, and separate allocations have separate addresses. This loop
        // does not recognize separate buffers that an unsafe function of the PJRT client borrowed over the same memory.
        // A caller must not pass those to one program.
        if program.invocation().has_native_peer_call() {
            let mut seen = HashSet::new();
            for input in &mut executable_inputs {
                let buffers =
                    input.addressable_shards().filter_map(ArrayShard::buffer).map(Arc::as_ptr).collect::<Vec<_>>();
                if buffers.iter().any(|buffer| seen.contains(buffer)) {
                    *input = input.with_copied_shard_buffers(|buffer| seen.contains(&Arc::as_ptr(buffer)))?;
                }

                seen.extend(buffers);
            }
        }

        // The defaults already never donate a capture, a hidden extent scalar, or an input of the zero data type, whose
        // carrier is private. An override changes the request of one logical input that has an executable input.
        let mut executable_donation_flags = metadata.default_executable_donation_flags.clone();
        for &(logical_input_index, donation) in donation_overrides {
            let executable_index =
                program.invocation().boundary_mapping().input_mapping().get(logical_input_index).ok_or_else(|| {
                    Error::from(ProgramError::InvalidArgument {
                        message: format!("donation override input {logical_input_index} is out of range"),
                    })
                })?;
            if let Some(executable_index) = *executable_index {
                executable_donation_flags[executable_index] =
                    donation && !metadata.executable_input_types[executable_index].data_type().is_zero();
            }
        }

        Ok(PreparedExecution {
            executable_inputs,
            executable_donation_flags,
            input_refinements,
            output_commitment: OutputCommitment { committed, locally_assigned },
            addressable_device_ids: Arc::clone(&metadata.addressable_device_ids),
        })
    }

    /// Reserves this invocation in the session and its effect scope. An effectful invocation waits for input
    /// dependencies before preparing its ordered I/O tokens. A stateful caller retains the reservations and tokens
    /// across snapshot retries, so barriers and subsequent ordered calls track the whole invocation.
    fn prepare_submission(
        &self,
        program: &CompiledProgram,
        input_fences: Vec<ExecutionFence>,
        reference_dependencies: &[ReferenceCompletion],
    ) -> Result<PreparedSubmission, Error> {
        validate_effect_dispatch()?;

        let work = self.reserve_work();
        let boundary = program.invocation().boundary_mapping();
        let ordered = boundary.has_ordered_io();
        let device_ids = &program.execution_metadata().addressable_device_ids;
        let effects = if boundary.has_effects() {
            Some(self.reserve_effects(ordered.then_some(device_ids.as_ref()))?)
        } else {
            None
        };

        let mut submission = PreparedSubmission { work, effects, ordered_tokens: None, input_fences: Vec::new() };

        submission.prepare_dependencies(input_fences, reference_dependencies)?;

        if let Some(reservation) = &submission.effects
            && ordered
        {
            let predecessor_tokens = reservation
                .wait_for_predecessor_tokens()
                .map_err(|reason| Error::Execution(ExecutionError::AsynchronousFailure { reason }))?;
            submission.ordered_tokens = Some(match predecessor_tokens {
                Some(tokens) => tokens,
                None => {
                    let client = self.client();
                    let devices = client.addressable_devices()?;
                    let process_index = client.process_index()?;
                    let mut tokens = Vec::with_capacity(device_ids.len());
                    for &device_id in device_ids.iter() {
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
                        manager.transfer_data(0, Arc::new([]), 0, true)?.r#await()?;

                        tokens.push(Arc::new(token));
                    }
                    tokens
                }
            });
        }

        Ok(submission)
    }

    /// Like [`Self::execute_with_profiler_using_arrays`], preserving the fence on output errors so that
    /// [`Self::execute_async_with_profiler`] can return it without waiting.
    fn submit_with_profiler_using_arrays<P, F>(
        &self,
        program: &CompiledProgram,
        inputs: ArrayInputs<'_>,
        start_profiler: Option<F>,
        after_submission: impl FnOnce(),
    ) -> (Submission<Vec<Array>>, Option<P>)
    where
        F: FnOnce(&Session) -> Option<P>,
    {
        // Public call surfaces screen stateful programs out before reaching this entry point, because only the stateful
        // call path owns holder leases and pending generations. A stateful program arriving here must therefore already
        // carry state values as plain arrays (e.g., as ABI tests do), and its hidden outputs that carry final reference
        // states are returned verbatim.
        let mut profiler_state = None;

        // The closure lets the steps below return early with `?` while this function still returns the profiler state
        // on every path, so that the caller can stop a profiler that started before a failure.
        let result = (|| -> Submission<Vec<Array>> {
            let mut resources = self.prepare_execution_resources(program)?;

            let PreparedArguments { arguments, input_fences, input_refinements, output_commitment } = match inputs {
                ArrayInputs::Logical(inputs) => {
                    self.prepare_execution(program, inputs, &[])?.into_prepared_arguments()?
                }
                ArrayInputs::Bound(inputs) => inputs.for_resubmission(),
            };

            let submission = self.prepare_submission(program, input_fences, &[])?;

            if let Some(start_profiler) = start_profiler
                && wait_for_local_inputs(&submission.input_fences, &arguments, submission.ordered_tokens.as_deref())
            {
                profiler_state = start_profiler(self);
            }

            let execution = self.submit(program, arguments, submission, &mut resources, |_| after_submission())?;
            let (executable_outputs, fence) = execution.into_parts();
            let outputs = executable_outputs.and_then(|executable_outputs| {
                #[cfg(test)]
                tests::take_execution_failure_injection(tests::ExecutionFailureInjection::BeforePublicReconstruction)?;

                let mut executable_outputs = executable_outputs.into_iter().map(Some).collect::<Vec<_>>();

                let outputs = self.reconstruct_outputs(
                    program,
                    &mut executable_outputs,
                    fence.clone(),
                    0..program.logical_output_types().len(),
                    output_commitment,
                )?;

                // Static outputs cannot disagree with the input refinements, so only builds with debug assertions
                // re-validate them.
                if program.execution_metadata().logical_output_metadata.is_none() || cfg!(debug_assertions) {
                    program.validate_output_refinements(
                        &input_refinements,
                        program.logical_output_types(),
                        &outputs,
                    )?;
                }

                if executable_outputs.iter().any(Option::is_some) {
                    return Err(
                        ProgramError::MalformedProgram("executable returned an unclaimed output".to_string()).into()
                    );
                }

                Ok(outputs)
            });

            Ok(PjrtExecution::new(outputs, fence))
        })();

        (result, profiler_state)
    }

    /// Like [`Self::execute_without_references_with_profiler`], preserving the fence on output errors so that
    /// [`Self::execute_async_with_profiler`] can return it without waiting.
    fn submit_without_references_with_profiler<P, F>(
        &self,
        program: &CompiledProgram,
        inputs: Vec<Value>,
        start_profiler: Option<F>,
        after_submission: impl FnOnce(),
    ) -> (Submission<Vec<Value>>, Option<P>)
    where
        F: FnOnce(&Session) -> Option<P>,
    {
        let mut profiler_state = None;

        // The closure lets the steps below return early with `?` while this function still returns the profiler state
        // on every path, so that the caller can stop a profiler that started before a failure.
        let result = (|| -> Submission<Vec<Value>> {
            if program.requires_stateful_call() {
                return Err(Error::Execution(ExecutionError::StatefulInvocationRequired));
            }

            check_count!("input", inputs, program.invocation().logical_input_types().len(), ProgramError);

            for (declared, input) in program.invocation().logical_input_types().iter().zip(&inputs) {
                // Array inputs borrow their types, while the array IR type of other inputs is built
                // only to report them.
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

            let (execution_result, started) = self.submit_with_profiler_using_arrays(
                program,
                ArrayInputs::Logical(inputs),
                start_profiler,
                after_submission,
            );

            profiler_state = started;
            let (outputs, fence) = execution_result?.into_parts();

            let outputs = outputs.and_then(|outputs| {
                program.validate_output_types(&outputs)?;
                Ok(outputs.into_iter().map(Value::Array).collect())
            });

            Ok(PjrtExecution::new(outputs, fence))
        })();

        (result, profiler_state)
    }

    /// Submits at the common executable boundary and transposes array outputs, retaining hidden effect tokens in the
    /// active scope. No scope lock is held across PJRT, which may execute callbacks inline on this thread. Once
    /// `after_submission` runs, even malformed outputs return with the fence of the submitted execution.
    ///
    /// # Parameters
    ///
    ///   - `program`: Compiled program to execute.
    ///   - `arguments`: Executable array inputs grouped by device, to which this function appends the hidden effect
    ///     tokens of ordered programs and then the platform index of programs lowered for several platforms.
    ///   - `submission`: Work and effect reservations, ordered I/O tokens and pending input fences from
    ///     [`Self::prepare_submission`]. The returned fence joins any input fences with the executable's own
    ///     completion.
    ///   - `resources`: Resources that [`Self::prepare_execution_resources`] prepared for `program`, which has also
    ///     admitted its platform index and the device assignment of its ordered I/O. The caller owns these resources
    ///     until it releases its reference guards so their destructors can access the same references.
    ///   - `after_submission`: Callback that runs synchronously on this thread, exactly once, with the fence of the
    ///     whole execution right after PJRT accepts the submission and before the outputs are checked. It does not
    ///     run when submission fails.
    fn submit(
        &self,
        program: &CompiledProgram,
        mut arguments: ExecutionArguments,
        submission: PreparedSubmission,
        resources: &mut ExecutionResources,
        after_submission: impl FnOnce(&ExecutionFence),
    ) -> Submission<Vec<Vec<Buffer<'static>>>> {
        validate_effect_dispatch()?;

        let addressable_device_count = arguments.addressable_device_ids().len();

        // `Self::prepare_execution_resources`, which produced `resources`, has admitted the platform index and the
        // device assignment of ordered I/O.
        let platform_index_buffers = program
            .invocation()
            .boundary_mapping()
            .platform_index_input_index()
            .map(|_| program.execution_metadata().platform_index_buffers.as_ref().unwrap());

        let PreparedSubmission { mut work, effects, ordered_tokens, input_fences } = submission;

        if let Some(tokens) = ordered_tokens {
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
        tests::take_execution_failure_injection(tests::ExecutionFailureInjection::BeforeSubmission)?;

        // The custom options mark exactly the executions that carry a context, for native handlers to check.
        let (context, custom_options, retained_resources) = resources.take_for_submission();

        // A rejected launch destroys the context before returning. An accepted launch may already have consumed
        // donated inputs even if PJRT fails to convert the output handles. Publish it before checking those outputs.
        let (device_outputs, fence) = program
            .executable()
            .submit(arguments.as_execution_device_inputs(), Vec::new(), 0, context, None, None, None, &custom_options)?
            .into_parts();
        work.track_fence(fence.clone());

        // The fence releases the context before it reports readiness. Completed resources return to the caller,
        // whose scope outlives this work reservation and the locks held during stateful submission.
        self.runtimes().retain(&fence, retained_resources);
        let joined_fence = (!input_fences.is_empty())
            .then(|| ExecutionFence::join(std::iter::once(fence.clone()).chain(input_fences)));

        // Reference publication must happen after every successful handoff, including a subsequent marshalling error.
        after_submission(joined_fence.as_ref().unwrap_or(&fence));

        let executable_output_count = program.invocation().boundary_mapping().executable_output_count();

        let device_outputs = device_outputs.map_err(Error::from).and_then(|outputs| {
            #[cfg(test)]
            tests::take_execution_failure_injection(tests::ExecutionFailureInjection::AfterHandoff)?;

            if let Some(device) = outputs.iter().find(|device| device.outputs.len() != executable_output_count) {
                return Err(Error::Pjrt(PjrtError::invalid_argument(format!(
                    "expected {executable_output_count} output(s) per device, but got {}",
                    device.outputs.len(),
                ))));
            }
            Ok(outputs)
        });
        let mut device_outputs = match device_outputs {
            Ok(outputs) => outputs,
            Err(error) => {
                work.track_error(error.clone());
                if let Some(reservation) = effects {
                    reservation.publish(Err(Arc::from(error.to_string())), &fence);
                }
                return Ok(PjrtExecution::new(Err(error), joined_fence.unwrap_or(fence)));
            }
        };

        if let Some(reservation) = effects {
            let tokens = program.invocation().boundary_mapping().ordered_io_output_index().map(|index| {
                device_outputs.iter_mut().map(|outputs| Arc::new(outputs.outputs.remove(index))).collect()
            });
            reservation.publish(Ok(tokens), &fence);
        }

        let array_output_count = program.invocation().boundary_mapping().output_array_count();
        let mut executable_output_buffers =
            (0..array_output_count).map(|_| Vec::with_capacity(addressable_device_count)).collect::<Vec<_>>();
        for device_output in device_outputs {
            for (output_index, buffer) in device_output.outputs.into_iter().enumerate() {
                executable_output_buffers[output_index].push(buffer);
            }
        }

        Ok(PjrtExecution::new(Ok(executable_output_buffers), joined_fence.unwrap_or(fence)))
    }

    /// Places `inputs` on `mesh` according to `expected_shardings` at the call boundary. Inputs that already match
    /// skip the placement entirely, and the implicit placement is the cold path. An input matches only if it is also
    /// on `mesh`, because the same sharding assigns its shards to other devices on another device mesh (e.g., one that
    /// lists the same devices in another order). An executable reads the buffer of every device of this process, so a
    /// matching input that lacks some of them receives a copy of a local replica of the same contribution for each,
    /// also with a pending reduction or with manual variation, and a placement serves the missing buffers of the other
    /// inputs. A matching input with a missing contribution that no local replica holds is passed as it is and keeps
    /// the error of the executable.
    fn reshard_inputs_if_needed(
        &self,
        mesh: &DeviceMesh,
        expected_shardings: &[Sharding],
        inputs: Vec<Array>,
    ) -> Result<Vec<Array>, Error> {
        let process_index = self.client().process_index()?;

        if inputs.iter().zip(expected_shardings).all(|(input, expected)| {
            input.sharding() == expected && input.mesh() == mesh && !input.can_fill_missing_local_buffers(process_index)
        }) {
            return Ok(inputs);
        }

        inputs
            .into_iter()
            .zip(expected_shardings)
            .map(|(input, expected)| self.prepare_input_shards(input, mesh, expected, process_index))
            .collect()
    }

    /// Places one execution input on the receiving mesh and sharding. For a matching placement, fills missing buffers
    /// only when local replicas can supply every missing contribution with elements.
    fn prepare_input_shards(
        &self,
        input: Array,
        mesh: &DeviceMesh,
        expected: &Sharding,
        process_index: usize,
    ) -> Result<Array, Error> {
        if input.sharding() != expected || input.mesh() != mesh {
            return input.reshard_on_devices(self, mesh, expected, false);
        }

        if input.can_fill_missing_local_buffers(process_index) {
            return Ok(input.with_filled_local_buffers()?.unwrap_or(input));
        }

        Ok(input)
    }

    /// Pads `inputs` with zeros to the static extents that `input_types` declare for them. Calls of a function whose
    /// input extents are bucketed with [static shapes](crate::InputExtentBucketing::with_static_shapes) execute with
    /// the padded inputs. Each padded input keeps the devices and the commitment of the original one, and an input
    /// with the declared extents is left as it is.
    ///
    /// # Errors
    ///
    /// Returns [`ExecutionError::InputClientMismatch`] if an input belongs to another PJRT client, because padding
    /// would otherwise move it to the client of this session, and the errors of [`Self::pad_input`].
    pub(crate) fn pad_inputs_to_static_bounds(&self, inputs: &mut [Value], input_types: &[Type]) -> Result<(), Error> {
        let arrays = inputs.iter().map(|input| if let Value::Array(array) = input { Some(array) } else { None });
        self.validate_input_clients(arrays, 0)?;

        for (index, (input, input_type)) in inputs.iter_mut().zip(input_types).enumerate() {
            let (Value::Array(array), Type::Array(input_type)) = (input, input_type) else {
                continue;
            };

            // A dimension that was already dynamic at the call is padded when the program executes.
            let actual_shape = array.shape();
            let bound_extents = input_type
                .shape()
                .dimensions()
                .iter()
                .zip(actual_shape.as_slice())
                .map(|(dimension, actual)| dimension.value().unwrap_or(*actual))
                .collect::<Vec<_>>();

            if bound_extents != actual_shape.as_slice() {
                *array = self
                    .pad_input(array, &StaticShape::new(bound_extents), BoundaryPosition::Input(index))?
                    .with_committed(array.is_committed())
                    .with_locally_assigned(array.is_locally_assigned());
            }
        }

        Ok(())
    }

    /// Pads `input` with zeros after its last element along every axis up to `bound_shape`, keeping its mesh, memory
    /// and layout. The sharding is kept too, except that padding on the devices replicates an input that is split
    /// unevenly. The returned array may still be pending, and it reports a failure of the padding or of `input` to
    /// whatever consumes it.
    ///
    /// An input whose storage at the bound is at most the
    /// [limit of this session](crate::SessionBuilder::host_padding_byte_limit) is padded on the host, which compiles
    /// nothing. Its bytes are read back and uploaded again in the background, so the many shapes that such an input can
    /// take below one bound (e.g., token indices) cost no program each. Any other input is padded on its devices by
    /// applying [`Pad`] to it through this session, which caches the compiled program per input type and padding
    /// amounts. That is an input with more storage, an input of a plugin that hands out no buffers for background
    /// uploads, and an input whose value one host array cannot hold.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::InvalidArgument`] with the `position` of the input if it exceeds `bound_shape` or has
    /// another rank, has shards in other processes, or has a pending reduction. Errors of starting the padding are
    /// returned unchanged.
    fn pad_input(&self, input: &Array, bound_shape: &StaticShape, position: BoundaryPosition) -> Result<Array, Error> {
        if !input.shards().iter().all(ArrayShard::is_addressable) {
            // Padding below runs on the devices of this process alone. Reject an input with a shard in another process
            // explicitly instead of failing deep inside the execution of the padding.
            return Err(ProgramError::InvalidArgument {
                message: format!(
                    "{position} is below its bound but has non-addressable shards, so it cannot be padded on this \
                     process",
                ),
            }
            .into());
        }

        // Padding is an eager operation that would admit the input again and combine its pending reduction with that of
        // the padding value, so an input with a pending reduction must arrive at its bound. The rule reads only global
        // facts of the input, so every process rejects it alike, before it is padded.
        if !input.sharding().unreduced_axes().is_empty() {
            return Err(ProgramError::InvalidArgument {
                message: format!(
                    "{} has runtime shape {:?} below its bound {:?} and reaches padding with a pending reduction \
                     along the mesh axes {:?} (its own or one that the input sharding of the function introduces), \
                     which padding does not support; pass it at its bound, or complete its reduction and declare the \
                     input without one",
                    position,
                    input.shape().as_slice(),
                    bound_shape.as_slice(),
                    input.sharding().unreduced_axes(),
                ),
            }
            .into());
        }

        // The elements stay at the origin, so all padding follows the last element along every axis.
        let input_type = input.r#type();
        let actual_shape = input.shape();
        let actual_extents = actual_shape.as_slice();
        let bound_extents = bound_shape.as_slice();
        let padding = (actual_extents.len() == bound_extents.len())
            .then(|| {
                actual_extents
                    .iter()
                    .zip(bound_extents)
                    .map(|(actual, bound)| bound.checked_sub(*actual).and_then(|padding| i64::try_from(padding).ok()))
                    .collect::<Option<Vec<_>>>()
            })
            .flatten()
            .ok_or_else(|| ProgramError::InvalidArgument {
                message: format!(
                    "cannot pad runtime shape `{actual_extents:?}` into bounded physical shape `{bound_extents:?}`",
                ),
            })?;

        // An input with little storage at its bound is padded on the host, which compiles nothing. Its bytes are read
        // back and uploaded at the bound in the background, so this function does not wait for the input. The padded
        // array keeps the mesh, the sharding, the memory, and the declared layout of the input. A plugin without host
        // to device transfer managers hands out no target buffers, and an input whose value one host array cannot hold
        // cannot be read back, so both are padded on their devices below instead.
        let data_type = input.data_type();
        let element_size = data_type.size_in_bytes()?;
        let bound_byte_count = bound_extents.iter().try_fold(element_size, |count, extent| count.checked_mul(*extent));
        if let Some(bound_byte_count) = bound_byte_count.filter(|&count| count <= self.host_padding_byte_limit())
            && input.validate_host_readback().is_ok()
        {
            let source = input.clone();
            let (actual_extents, bound_extents) = (actual_extents.to_vec(), bound_extents.to_vec());
            let padded = Array::from_host_buffer_in_background(
                self,
                input_type.as_ref().clone().with_shape(bound_shape.clone()),
                input.mesh().clone(),
                input.sharding().clone(),
                input.host_readback_fence()?,
                move || {
                    let bytes = source.copy_to_host_bytes()?;
                    let mut padded = vec![0u8; bound_byte_count];
                    if bytes.is_empty() {
                        return Ok(padded);
                    }

                    // The last padded axis and every axis after it form one contiguous run of source elements.
                    let Some(last_padded_axis) =
                        actual_extents.iter().zip(&bound_extents).rposition(|(actual, bound)| actual != bound)
                    else {
                        padded.copy_from_slice(&bytes);
                        return Ok(padded);
                    };

                    let run = actual_extents[last_padded_axis..].iter().product::<usize>() * element_size;
                    let strides = (0..last_padded_axis)
                        .map(|axis| bound_extents[axis + 1..].iter().product::<usize>() * element_size)
                        .collect::<Vec<_>>();

                    let mut index = vec![0usize; last_padded_axis];
                    for source in bytes.chunks_exact(run) {
                        let offset = index.iter().zip(&strides).map(|(index, stride)| index * stride).sum::<usize>();
                        padded[offset..offset + run].copy_from_slice(source);
                        for axis in (0..last_padded_axis).rev() {
                            index[axis] += 1;
                            if index[axis] < actual_extents[axis] {
                                break;
                            }
                            index[axis] = 0;
                        }
                    }

                    Ok(padded)
                },
                Error::into_pjrt_error,
            )?;

            if let Some(padded) = padded {
                return Ok(padded);
            }
        }

        // The padding value lives in the memory of the input, as `Pad` requires, a scalar has no layout, and it carries
        // the completed reductions and the manual variation that the type of the input records, which `Pad` requires of
        // it.
        let rank = padding.len();
        let mut zero_sharding = Sharding::replicated(input.sharding().mesh().clone(), 0);
        if let Some(input_sharding) = input_type.sharding() {
            zero_sharding = zero_sharding
                .with_reduced_axes(input_sharding.reduced_axes().iter().cloned())?
                .with_varying_manual_axes(input_sharding.varying_manual_axes().iter().cloned())?;
        }

        let zero_type = ArrayType::scalar(data_type).with_memory(input_type.memory()).with_sharding(zero_sharding)?;
        let zero_bytes = vec![0u8; element_size];
        let zero = Array::from_host_buffer(self, zero_type, input.mesh().clone(), None, zero_bytes)?;

        // The operation runs in this session, which executes the program and is not necessarily the session of the
        // input. It cannot compile a type whose shards have different shapes, so an input that is split unevenly is
        // replicated first, and the execution that consumes the padded array splits it again.
        let mut input = input.clone().with_session(self)?;
        if input.shards().windows(2).any(|shards| shards[0].shape() != shards[1].shape()) {
            let mesh = input.mesh().clone();
            let replicated = Sharding::replicated(mesh.logical_mesh().clone(), rank);
            input = input.reshard_on_devices(self, &mesh, &replicated, false)?;
        }

        Ok(input.pad(&zero, vec![0i64; rank].as_slice(), padding.as_slice(), vec![0usize; rank].as_slice())?)
    }

    /// Pads bounded dynamic inputs to static executable storage and appends their logical extents. An executable
    /// compiled for bounded dynamic shapes takes every such input with its static bound shape, followed by a scalar
    /// input for each logical extent, and this function produces those executable inputs in that order. Each extent
    /// scalar is uploaded replicated over `mesh`, on which the executable receives it, and not on the devices of its
    /// input. An input of the zero data type is not placed before this point, and its devices may be ones that each
    /// process chose on its own, which an explicit upload would then name as if every process knew them.
    ///
    /// Every bounded input takes one of three paths:
    ///
    ///   - An input whose actual shape equals its bound is passed through as it is.
    ///   - A smaller input is padded to its bound. Refer to [`Self::pad_input`] for where the padding happens.
    ///   - An input of the zero data type below its bound is passed through as well, because
    ///     [`Self::materialize_zero_space_carriers`] synthesizes its carrier with the bound shape directly.
    ///
    /// A padded array is owned by the returned inputs alone. Nothing is retained on the source array, so the copy with
    /// the bound shape is released as soon as the execution that consumes it lets go of it.
    ///
    /// The padded arrays may still be pending when this function returns. The executable that takes them as inputs
    /// waits for them, and a failure of the padding, or of an input that is padded on the host, surfaces as a failure
    /// of that execution.
    ///
    /// # Parameters
    ///
    ///   - `mesh`: Device mesh on which the executable receives its inputs.
    ///   - `boundary_mapping`: Boundary mapping of the program.
    ///   - `capture_count`: Number of leading `logical_inputs` that are captures, used to identify them in diagnostics.
    ///   - `executable_input_types`: Physical types of the executable array inputs of the program.
    ///   - `logical_inputs`: Captures followed by public inputs, with their unpadded runtime shapes.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::InvalidArgument`] if a bounded input has no static bound shape or no static runtime
    /// shape, or has an extent that does not fit in an `i32`. The errors of [`Self::pad_input`] and of the uploads of
    /// the scalars are returned unchanged.
    fn materialize_bounded_dynamic_inputs(
        &self,
        mesh: &DeviceMesh,
        boundary_mapping: &BoundaryMapping,
        capture_count: usize,
        executable_input_types: &[ArrayType],
        logical_inputs: Vec<Array>,
    ) -> Result<Vec<Array>, Error> {
        assert_eq!(executable_input_types.len(), boundary_mapping.input_array_count());

        let mut executable_inputs = boundary_mapping.select_input_entries(logical_inputs.as_slice())?;
        for (logical_input_index, input) in logical_inputs.iter().enumerate() {
            if !boundary_mapping
                .input_dimensions()
                .iter()
                .any(|input_dimension| input_dimension.logical_input_index() == logical_input_index)
            {
                continue;
            }

            let position = BoundaryPosition::from_logical_input(logical_input_index, capture_count);
            let executable_input_index = boundary_mapping.input_mapping()[logical_input_index].unwrap();

            let physical_type = &executable_input_types[executable_input_index];
            let physical_shape = physical_type.static_shape().ok_or_else(|| ProgramError::InvalidArgument {
                message: format!("bounded dynamic {position} has no static upper shape"),
            })?;

            let input_type = input.r#type();
            let actual_shape = input_type.static_shape().ok_or_else(|| ProgramError::InvalidArgument {
                message: format!("runtime {position} must have a static shape"),
            })?;

            // An input of the zero data type below its bound carries no payload to pad. Its carrier, which is built
            // after this boundary, holds its false predicate with the bound shape directly instead.
            if actual_shape == physical_shape || physical_type.data_type().is_zero() {
                continue;
            }

            executable_inputs[executable_input_index] = self.pad_input(input, &physical_shape, position)?;
        }

        // Placement preserves the global shape, so the logical inputs still hold the extents before padding.
        for input_dimension in boundary_mapping.input_dimensions() {
            let input_type = logical_inputs[input_dimension.logical_input_index()].r#type();
            let extent = input_type.shape().dimensions()[input_dimension.axis()].value().unwrap();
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

    /// Materializes private carriers of false predicates for inputs of the zero data type that remain in the executable
    /// signature, currently because their declared type contains dynamic dimensions. Static inputs of the zero data
    /// type are erased before this point and never allocate a carrier. Each carrier is allocated at the _physical_ type
    /// of the input (i.e., its type padded to its bounds) from `executable_input_types`, not at the runtime type of the
    /// value. The compiled module declares the `i1` argument at the bounds and the hidden extent scalar transports the
    /// logical size, so an input of the zero data type that is smaller than its bounds must still hand PJRT a buffer of
    /// the bounded shape. Each carrier is built on `mesh`, on which the executable receives it, and not on the devices
    /// of the input, which may be elsewhere because an input of the zero data type is not placed before this point.
    /// The carrier is built only after the input completes.
    fn materialize_zero_space_carriers(
        &self,
        mesh: &DeviceMesh,
        executable_input_types: &[ArrayType],
        executable_inputs: Vec<Array>,
    ) -> Result<Vec<Array>, Error> {
        assert_eq!(executable_input_types.len(), executable_inputs.len());
        executable_input_types
            .iter()
            .zip(executable_inputs)
            .map(|(physical_type, input)| {
                if !physical_type.data_type().is_zero() {
                    return Ok(input);
                }

                input.block_until_ready()?;

                let carrier_type = physical_type.clone().with_data_type(DataType::Boolean);

                // A dimension without an upper bound has no hidden extent scalar, so nothing has rejected it yet.
                let element_count = carrier_type.element_count()?.ok_or_else(|| ProgramError::InvalidArgument {
                    message: format!(
                        "an input of the zero data type with physical type `{physical_type}` has no static shape \
                         for its carrier",
                    ),
                })?;

                Array::from_host_buffer(self, carrier_type, mesh.clone(), None, vec![0u8; element_count])
            })
            .collect()
    }

    /// Reconstructs selected logical outputs from one submitted execution's output buffers. The outputs are
    /// [committed](Array::is_committed) when `commitment` records a committed public input. The arrays that the program
    /// captures never commit them. The outputs that `InvocationMetadata::logical_committed_outputs` flags (e.g., the
    /// public outputs of a program that requests a placement explicitly or of a function compiled for a named mesh, or
    /// all of them when the program runs on more than one device) are committed in either case, which both the plain
    /// and the stateful execution paths rely on. Public outputs also retain whether the executable's devices were
    /// chosen by this process. Eager operations and compiled reshards set these properties for their own outputs.
    fn reconstruct_outputs(
        &self,
        program: &CompiledProgram,
        executable_outputs: &mut [Option<Vec<Buffer<'static>>>],
        fence: ExecutionFence,
        logical_indices: impl IntoIterator<Item = usize>,
        commitment: OutputCommitment,
    ) -> Result<Vec<Array>, Error> {
        let invocation = program.invocation();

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
                        .with_committed(commitment.committed || invocation.logical_committed_outputs()[logical_index])
                        .with_locally_assigned(
                            commitment.locally_assigned && logical_index < program.output_types().len(),
                        ))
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
                        "executable output {} for runtime extent of output {} axis {} is \
                         missing or was claimed twice",
                        executable_output_index,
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
                let output = match invocation.boundary_mapping().output_mapping()[logical_index] {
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
                        Array::from_canonical_addressable_buffers(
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
                    }
                    None => Array::zero(
                        self,
                        output_type.clone(),
                        Some(invocation.logical_output_shardings()[logical_index].clone()),
                        invocation.mesh().clone(),
                    )?,
                };

                Ok(output
                    .with_execution_fence(fence.clone())
                    .with_committed(commitment.committed || invocation.logical_committed_outputs()[logical_index])
                    .with_locally_assigned(commitment.locally_assigned && logical_index < program.output_types().len()))
            })
            .collect()
    }
}

/// Execution metadata of a [`CompiledProgram`] that does not depend on the values that it is called with. It is
/// computed once when the program is compiled or loaded, so that each execution only reads it instead of re-deriving
/// physical types, device assignments, donation requests, and output placements, and instead of querying PJRT.
pub(crate) struct ExecutionMetadata {
    /// Logical input index of each executable array input, excluding hidden extent scalars and tokens.
    executable_input_logical_indices: Vec<usize>,

    /// Physical types of the executable array inputs, including hidden extent scalars.
    executable_input_types: Vec<ArrayType>,

    /// Donation request of each executable array input when the caller overrides no donation.
    default_executable_donation_flags: Vec<bool>,

    /// Identifiers of the executable's addressable devices, in execution order.
    addressable_device_ids: Arc<[DeviceId]>,

    /// Whether every logical input type has a static shape. Refining such inputs reduces to comparing types.
    static_inputs: bool,

    /// Whether any executable array input has the zero data type (i.e., [`DataType::Zero`]) and thus needs a
    /// materialized carrier.
    zero_space_inputs: bool,

    /// Placement of every logical output, present when every output has a static type, the program runs on a single
    /// device or declares a sharding without `Unconstrained` dimensions for every output, which XLA must then honor,
    /// and [`Self::new`] verifies the memory kind of every executable array output against the declared one. The
    /// outputs of such programs are built directly from the returned buffers.
    logical_output_metadata: Option<Vec<OutputArrayMetadata>>,

    /// One scalar `i32` buffer per addressable device, in execution order, that holds the index of the target platform
    /// of an executable whose module was lowered for several platforms, or [`None`] when no index was provided.
    platform_index_buffers: Option<Vec<Arc<Buffer<'static>>>>,
}

impl ExecutionMetadata {
    /// Computes the execution metadata of a program loaded as `executable`. Returns its logical output types with
    /// the layouts selected by the compiler when at least one public output requests an automatic layout and has
    /// an executable output.
    pub(crate) fn new(
        executable: &LoadedExecutable<'_>,
        invocation: &InvocationMetadata,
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

        // A plugin without the layouts extension (e.g., MPS) can pass inputs with no layout request as they are.
        // An automatic input needs the layout for relayout, and a concrete input layout needs it for validation.
        let needs_executable_input_layouts =
            executable_input_types.iter().any(|array_type| array_type.layout().is_some())
                || invocation
                    .automatic_input_layouts()
                    .iter()
                    .zip(boundary_mapping.input_mapping().iter().skip(invocation.capture_count()))
                    .any(|(&automatic, executable_index)| automatic && executable_index.is_some());

        let executable_input_layouts = if executable_input_types.is_empty() {
            Some(Vec::new())
        } else {
            match compiled_executable.input_layouts() {
                Ok(layouts) => Some(layouts),
                Err(PjrtError::Unimplemented { .. } | PjrtError::MissingFunction { .. })
                    if !needs_executable_input_layouts =>
                {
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

        let needs_executable_output_layouts = automatic_outputs.peek().is_some()
            || executable_output_types.iter().any(|array_type| array_type.layout().is_some());
        let executable_output_layouts =
            if needs_executable_output_layouts { compiled_executable.output_layouts()? } else { Vec::new() };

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
        // impose no constraint, and tokens and the platform index are excluded from these lists of executable array
        // types.
        for (side, types, layouts) in [
            (
                BoundarySide::Input,
                executable_input_types.as_slice(),
                executable_input_layouts.as_deref().unwrap_or_default(),
            ),
            (BoundarySide::Output, executable_output_types.as_slice(), executable_output_layouts.as_slice()),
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
            let layout = read_layout(&executable_output_layouts, BoundarySide::Output, executable_index)?;

            // The ABI of bounded dynamic outputs uses `SliceToDynamic` and requires row-major dimension order.
            if output_type.static_shape().is_none()
                && !matches!(&layout, Layout::Tiled(tiled)
                if tiled.minor_to_major().iter().copied().eq((0..output_type.rank()).rev()))
            {
                return Err(CompilationError::IncompatibleExecutable {
                    reason: format!("bounded dynamic output {logical_index} uses non-row-major layout `{layout}`"),
                }
                .into());
            }

            resolved_logical_output_types.get_or_insert_with(|| logical_output_types.to_vec())[logical_index] =
                output_type.clone().with_layout(layout);
        }

        let logical_output_types = resolved_logical_output_types.as_deref().unwrap_or(logical_output_types);

        // The same compile options can override the MLIR memory attributes, so the memories of the compiled ABI are
        // validated like its layouts. A plugin that does not report them leaves the inputs to the execution itself
        // and the outputs to the validation of their returned buffers, which the output metadata below skips. Device
        // placement means the default memory of the plugin, whose kind depends on the platform.
        let devices = executable.addressable_devices()?;

        let executable_input_memory_kinds = if executable_input_types.is_empty() {
            Some(Vec::new())
        } else {
            match compiled_executable.input_memory_kinds() {
                Ok(memory_kinds) => Some(memory_kinds),
                Err(PjrtError::Unimplemented { .. } | PjrtError::MissingFunction { .. }) => None,
                Err(error) => return Err(error.into()),
            }
        };

        let executable_output_memory_kinds = if executable_output_types.is_empty() {
            Some(Vec::new())
        } else {
            match compiled_executable.output_memory_kinds() {
                Ok(memory_kinds) => Some(memory_kinds),
                Err(PjrtError::Unimplemented { .. } | PjrtError::MissingFunction { .. }) => None,
                Err(error) => return Err(error.into()),
            }
        };

        let memory_sides = [
            (BoundarySide::Input, executable_input_types.as_slice(), executable_input_memory_kinds.as_deref()),
            (BoundarySide::Output, executable_output_types.as_slice(), executable_output_memory_kinds.as_deref()),
        ];

        // The default memory is queried only when a reported kind must be compared with it, which is when a side that
        // reports its memory kinds holds an array in device memory. A plugin that cannot name its default memory
        // leaves those arrays unverified.
        let default_memory_kind = if memory_sides.iter().any(|(_, types, memory_kinds)| {
            memory_kinds.is_some() && types.iter().any(|array_type| array_type.memory() == Memory::Device)
        }) {
            match devices.first().map(|device| device.default_memory()?.kind().map(Cow::into_owned)).transpose() {
                Ok(kind) => kind,
                Err(PjrtError::Unimplemented { .. } | PjrtError::MissingFunction { .. }) => None,
                Err(error) => return Err(error.into()),
            }
        } else {
            None
        };

        // The output metadata below is planned only when the memory of every executable output is verified here.
        let mut verified_output_memories = executable_output_memory_kinds.is_some();
        for (side, types, memory_kinds) in memory_sides {
            let Some(memory_kinds) = memory_kinds else { continue };
            for (index, array_type) in types.iter().enumerate() {
                let actual = memory_kinds.get(index).ok_or_else(|| {
                    Error::Compilation(CompilationError::IncompatibleExecutable {
                        reason: format!("executable {side} {index} has no memory kind"),
                    })
                })?;

                let expected = match array_type.memory() {
                    Memory::Device => match default_memory_kind.as_deref() {
                        Some(kind) => kind,
                        None => {
                            // An unverified input is left to the execution itself, while an unverified output has to
                            // be checked when its buffers arrive.
                            if side == BoundarySide::Output {
                                verified_output_memories = false;
                            }
                            continue;
                        }
                    },
                    memory => memory.placement_kind(),
                };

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

        // These types describe the executable signature, including layouts chosen for unconstrained logical inputs.
        // Keep the logical declarations unchanged so they still admit other representations.
        if let Some(executable_input_layouts) = &executable_input_layouts {
            for (index, array_type) in executable_input_types.iter_mut().enumerate() {
                let layout = read_layout(executable_input_layouts, BoundarySide::Input, index)?;
                *array_type = array_type.clone().with_layout(layout);
            }
        }

        let logical_donation_flags = std::iter::repeat_n(false, invocation.capture_count())
            .chain(invocation.donation_flags().iter().copied())
            .collect::<Vec<_>>();

        let mut default_executable_donation_flags =
            boundary_mapping.select_input_entries(logical_donation_flags.as_slice())?;
        default_executable_donation_flags.extend(std::iter::repeat_n(false, boundary_mapping.input_dimensions().len()));
        for (donation, input_type) in default_executable_donation_flags.iter_mut().zip(executable_input_types.iter()) {
            if input_type.data_type().is_zero() {
                *donation = false;
            }
        }

        let addressable_device_ids =
            devices.iter().map(|device| device.id().map_err(Error::from)).collect::<Result<Arc<[_]>, _>>()?;
        let static_inputs = logical_input_types.iter().all(|input_type| input_type.static_shape().is_some());
        let zero_space_inputs = executable_input_types.iter().any(|input_type| input_type.data_type().is_zero());
        let static_outputs = boundary_mapping.output_dimensions().is_empty()
            && logical_output_types.iter().all(|output_type| output_type.static_shape().is_some());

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

        let logical_output_metadata = if static_outputs && declared_placement && verified_output_memories {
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
            default_executable_donation_flags,
            addressable_device_ids,
            static_inputs,
            zero_space_inputs,
            logical_output_metadata,
            platform_index_buffers: None,
        };

        Ok((metadata, resolved_logical_output_types.map(Arc::from)))
    }

    /// Returns this metadata with `platform_index` as the index of the target platform that executes the executable,
    /// which every execution passes after the ordered I/O token as one scalar `i32` buffer per addressable device.
    /// The buffers are uploaded once through `client`, which must own the executable, and they are never donated.
    pub(crate) fn with_platform_index(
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

/// Fully materialized executable inputs and logical refinements prepared before PJRT submission.
struct PreparedExecution {
    /// Fully materialized arrays in executable input order.
    executable_inputs: Vec<Array>,

    /// Effective donation request for every executable input.
    executable_donation_flags: Vec<bool>,

    /// Runtime refinements established from the unmaterialized logical inputs.
    input_refinements: <ArrayType as CoreType>::Refinements,

    /// Commitment and local assignment of the outputs, derived from the logical inputs before their buffers are
    /// prepared.
    output_commitment: OutputCommitment,

    /// Addressable devices in executable order.
    addressable_device_ids: Arc<[DeviceId]>,
}

impl PreparedExecution {
    /// Collects producer fences that can still fail, including work on which the input buffers do not depend.
    fn input_fences(&self) -> Vec<ExecutionFence> {
        self.executable_inputs
            .iter()
            .filter_map(Array::execution_fence)
            .filter(|fence| !matches!(fence.is_ready(), Ok(true)))
            .cloned()
            .collect()
    }

    /// Consumes the materialized arrays into PJRT arguments grouped by device, together with the input refinements.
    fn into_arguments(self) -> Result<(ExecutionArguments, <ArrayType as CoreType>::Refinements), Error> {
        let arguments = ExecutionArguments::from_arrays_with_donation(
            self.executable_inputs,
            self.addressable_device_ids,
            self.executable_donation_flags.as_slice(),
        )?;
        Ok((arguments, self.input_refinements))
    }

    /// Collects the producer fences before consuming the arrays into their per-device buffers.
    fn into_prepared_arguments(self) -> Result<PreparedArguments, Error> {
        let output_commitment = self.output_commitment;
        let input_fences = self.input_fences();
        let (arguments, input_refinements) = self.into_arguments()?;
        Ok(PreparedArguments { arguments, input_fences, input_refinements, output_commitment })
    }
}

/// Inputs to a stateless submission, before or after placement.
enum ArrayInputs<'o> {
    /// Arrays to place for this submission, with captures followed by public inputs.
    Logical(Vec<Array>),

    /// Arguments placed at bind time. Each submission reuses the input buffers without donating them.
    Bound(&'o PreparedArguments),
}

/// An array invocation after placement and before reserving any session or effect work.
pub(crate) struct PreparedArguments {
    /// Input buffers grouped in executable device order.
    arguments: ExecutionArguments,

    /// Producer fences that could still fail when these arguments were assembled.
    input_fences: Vec<ExecutionFence>,

    /// Runtime refinements used to validate dynamic outputs.
    input_refinements: <ArrayType as CoreType>::Refinements,

    /// Output placement decisions from the original logical arrays.
    output_commitment: OutputCommitment,
}

impl PreparedArguments {
    /// Share the buffers without donating them. The new lists can receive hidden arguments specific to the call.
    fn for_resubmission(&self) -> Self {
        let inputs_by_device = self
            .arguments
            .inputs_by_device
            .iter()
            .map(|inputs| inputs.iter().map(|input| ExecutionInput::from(Arc::clone(&input.buffer))).collect())
            .collect();
        Self {
            arguments: ExecutionArguments {
                addressable_device_ids: Arc::clone(&self.arguments.addressable_device_ids),
                inputs_by_device,
            },
            input_fences: self
                .input_fences
                .iter()
                .filter(|fence| !matches!(fence.is_ready(), Ok(true)))
                .cloned()
                .collect(),
            input_refinements: self.input_refinements.clone(),
            output_commitment: self.output_commitment,
        }
    }
}

/// Reservations and dependencies for one invocation of an executable.
struct PreparedSubmission {
    /// Tracks the execution for session synchronization.
    work: WorkReservation,

    /// Tracks effect completion and publishes ordered tokens for the next execution in this scope.
    effects: Option<EffectReservation>,

    /// Initial or predecessor tokens in addressable device order for a program with ordered I/O.
    ordered_tokens: Option<Vec<Arc<Buffer<'static>>>>,

    /// Producer fences to join with the outputs of a pure execution. Effectful calls await them before submission.
    input_fences: Vec<ExecutionFence>,
}

impl PreparedSubmission {
    /// Waits for the dependencies of an effectful invocation before its reference guards are reacquired. A producer
    /// can need one of those guards to finish. A dependency failure reaches the effect barrier before any effects run.
    /// Pure invocations carry the producer fences on their outputs and can submit immediately.
    fn prepare_dependencies(
        &mut self,
        input_fences: Vec<ExecutionFence>,
        reference_dependencies: &[ReferenceCompletion],
    ) -> Result<(), Error> {
        if self.effects.is_none() {
            self.input_fences = input_fences;
            return Ok(());
        }

        if !reference_dependencies.is_empty()
            && let Err(reason) = ReferenceCompletion::joined(reference_dependencies.iter().cloned()).r#await()
        {
            self.effects.take().unwrap().publish(Err(Arc::clone(&reason)), &ExecutionFence::new(Vec::new()));
            return Err(Error::Execution(ExecutionError::AsynchronousFailure { reason }));
        }

        if !input_fences.is_empty()
            && let Err(error) = ExecutionFence::join(input_fences).block_until_ready()
        {
            let error = Error::from(error);
            self.effects
                .take()
                .unwrap()
                .publish(Err(Arc::from(error.to_string())), &ExecutionFence::new(Vec::new()));
            return Err(error);
        }

        Ok(())
    }
}

/// Facts of the inputs of a prepared execution that decide whether its outputs are committed and whether they are
/// locally assigned.
#[derive(Copy, Clone)]
struct OutputCommitment {
    /// Whether a public input is committed, which commits every output of the execution.
    committed: bool,

    /// Whether this process chose the devices of this invocation independently.
    locally_assigned: bool,
}

/// Completion adapter for one submitted PJRT execution that implements the backend neutral
/// [`ReferenceCompletionBackend`].
struct ExecutionCompletion {
    /// Fence of the whole execution, which joins every addressable device event.
    fence: ExecutionFence,
}

impl ReferenceCompletionBackend for ExecutionCompletion {
    fn r#await(&self) -> Result<(), Arc<str>> {
        self.fence.block_until_ready().map_err(|error| Arc::from(error.to_string()))
    }

    fn is_ready(&self) -> Result<bool, Arc<str>> {
        self.fence.is_ready().map_err(|error| Arc::from(error.to_string()))
    }
}

/// A rejection has no fence. After PJRT accepts a submission, even a failed reconstruction of its outputs carries the
/// fence of the whole execution.
type Submission<T> = Result<PjrtExecution<Result<T, Error>>, Error>;

/// Preserves the fence of an accepted submission even if output reconstruction failed.
fn pending_execution<T>(submission: Submission<T>) -> Execution<T, Error> {
    match submission {
        Ok(execution) => {
            let (outputs, fence) = execution.into_parts();
            Execution::pending(outputs, ReferenceCompletion::new(ExecutionCompletion { fence }), |reason| {
                Error::Execution(ExecutionError::AsynchronousFailure { reason })
            })
        }
        Err(error) => Execution::ready(Err(error)),
    }
}

/// Returns the execution to a caller whose error cannot carry a fence. On a failure after submission, wait for all
/// producers and devices. As when awaiting an [`Execution`], a completion failure takes precedence.
fn drain_failed_submission<T>(submission: Submission<T>) -> Result<PjrtExecution<T>, Error> {
    let (outputs, fence) = submission?.into_parts();
    match outputs {
        Ok(outputs) => Ok(PjrtExecution::new(outputs, fence)),
        Err(error) => {
            fence.block_until_ready()?;
            Err(error)
        }
    }
}

/// Checks the commitment of a public input against the physical devices of a fixed call boundary. The order identifies
/// the device assigned to each partition. Logical mesh names and shardings can differ.
pub(crate) fn validate_committed_input_devices(input: &Array, index: usize, mesh: &DeviceMesh) -> Result<(), Error> {
    if input.is_committed() && input.mesh().devices() != mesh.devices() {
        return Err(Error::Execution(ExecutionError::CommittedInputDeviceMismatch {
            index,
            expected: mesh.devices().iter().map(Device::id).collect(),
            actual: input.mesh().devices().iter().map(Device::id).collect(),
        }));
    }
    Ok(())
}

/// Validates that an input whose runtime array is placed as `sharding`, the logical input at `logical_input_index` of
/// an executable whose first `capture_count` inputs are captures, can enter that executable at the `expected` sharding
/// of its executable input. A reshard moves shards but never completes a pending reduction, so the unreduced axes of a
/// `sharding` that has any, and their kind, must be those of `expected`. An input without a pending reduction, which is
/// the common case, costs one branch, and it is admitted whatever `expected` records, because a reshard can introduce
/// a pending reduction.
///
/// Types record a pending reduction over explicit and manual mesh axes. They omit one over auto mesh axes, so an
/// executable that was compiled for the type of such an input expects it reduced, and nothing could carry the reduction
/// across its boundary. An input whose pending reduction becomes that of `expected` once its auto mesh axes are dropped
/// is therefore rejected with [`ExecutionError::UnreducedAutoAxisInput`], which names those axes. Any other difference
/// is rejected with [`ExecutionError::PendingReductionMismatch`]. Type validation reports it first on the paths that
/// validate the types of their inputs.
///
/// Compilation applies the same rule to every array that a function captures (i.e., an explicit capture or the array
/// of a session constant). The executable receives a capture as it receives a public input without an input sharding
/// override, which drops a pending reduction over auto mesh axes, so such a capture is rejected whatever the mesh of
/// the function. Compilation applies the rule before it places a capture on the mesh of the function, because that
/// placement would otherwise complete the reduction silently, as an execution never does for a public input.
pub(crate) fn validate_input_reduction(
    sharding: &Sharding,
    expected: &Sharding,
    logical_input_index: usize,
    capture_count: usize,
) -> Result<(), Error> {
    if sharding.unreduced_axes().is_empty() {
        return Ok(());
    }

    let same_reduction = |left: &Sharding, right: &Sharding| {
        left.unreduced_axes() == right.unreduced_axes()
            && (left.unreduced_axes().is_empty() || left.unreduced_kind() == right.unreduced_kind())
    };

    if same_reduction(sharding, expected) {
        return Ok(());
    }

    let position = BoundaryPosition::from_logical_input(logical_input_index, capture_count);
    let without_auto_axes = sharding.without_auto_reduction_axes();

    if !same_reduction(&without_auto_axes, expected) {
        return Err(Error::Execution(ExecutionError::PendingReductionMismatch {
            position,
            expected: Box::new(expected.clone()),
            actual: Box::new(sharding.clone()),
        }));
    }

    let axes = sharding.unreduced_axes().difference(without_auto_axes.unreduced_axes()).cloned().collect();

    Err(Error::Execution(ExecutionError::UnreducedAutoAxisInput { position, axes }))
}

/// Validates runtime refinement of a declared logical input type, excluding the placement that a sharding describes,
/// because an execution reshards its inputs as its executable expects. A reshard cannot change a pending reduction
/// (i.e., the unreduced axes of a sharding and their kind), so the two types must agree on it. This is the rule by
/// which an executable accepts its inputs. The type rule of a `call` accepts the inputs of a call by a stricter
/// rule, because a call does not reshard its inputs.
pub(crate) fn validate_input_type(declared: &ArrayType, actual: &ArrayType) -> Result<(), Error> {
    /// Returns the mesh axes and reduction kind of any pending reduction recorded by the array type.
    fn pending_reduction(r#type: &ArrayType) -> Option<(&BTreeSet<String>, UnreducedKind)> {
        r#type
            .sharding()
            .filter(|sharding| !sharding.unreduced_axes().is_empty())
            .map(|sharding| (sharding.unreduced_axes(), sharding.unreduced_kind()))
    }

    // Calls of a specialization ordinarily pass inputs of exactly its declared types, which refine them trivially.
    if declared == actual {
        return Ok(());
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

/// Waits for the `input_fences`, the addressable device buffers of `arguments`,
/// and the `ordered_tokens` of this process, which a profiled submission does before it starts its
/// [`Profiler`](ryft_pjrt::extensions::profiler::Profiler). Returns whether all of them succeeded. The send fences of
/// outgoing arrays are left out, because they depend on other processes and waiting for them could deadlock a pipeline
/// that spans processes. A caller that gets `false` skips the profiler and still submits the executable, so that the
/// processes that take part in its collectives are never left waiting.
fn wait_for_local_inputs(
    input_fences: &[ExecutionFence],
    arguments: &ExecutionArguments,
    ordered_tokens: Option<&[Arc<Buffer<'static>>]>,
) -> bool {
    let mut succeeded = true;
    for fence in input_fences {
        if fence.block_until_ready().is_err() {
            succeeded = false;
        }
    }

    for device_inputs in arguments.inputs_by_device() {
        for input in device_inputs {
            if input.buffer.ready().and_then(|ready| ready.r#await()).is_err() {
                succeeded = false;
            }
        }
    }

    if let Some(tokens) = ordered_tokens {
        for token in tokens {
            if token.ready().and_then(|ready| ready.r#await()).is_err() {
                succeeded = false;
            }
        }
    }

    succeeded
}

/// Waits for `execution` if nothing else can report its failure, which is the case of an execution of `program` that
/// returns no output and has no effect. No output array then carries the execution fence out of a synchronous call,
/// and no effect scope tracks it, so an asynchronous failure would otherwise be unobservable.
pub(crate) fn wait_for_unobservable_execution<T>(
    program: &CompiledProgram,
    execution: &PjrtExecution<Vec<T>>,
) -> Result<(), Error> {
    if execution.output().is_empty() && !program.invocation().boundary_mapping().has_effects() {
        execution.fence().block_until_ready()?;
    }
    Ok(())
}

#[cfg(test)]
pub(crate) mod tests {
    use std::cell::Cell;
    use std::collections::HashMap;
    use std::sync::{Barrier, Condvar, Mutex, Weak, mpsc};
    use std::time::Duration;

    use indoc::formatdoc;
    use pretty_assertions::assert_eq;

    use ryft_core::{
        ArrayReferenceTransform, ArrayReferenceTransformIndex, CastOperation, CompilationDomain, CompiledFunction,
        Context, ConvertElementTypeOperation, DimensionBounds, DimensionFromScalarOperation, DimensionValue,
        DimensionVariable, DynamicBroadcastOperation, DynamicSliceOperation, Error as CoreError, FlatProgram,
        LogicalMesh, MeshAxis, MeshAxisType, Place, Placeholder, Print, PrintOperation, ProgramBuilder,
        ReduceOperation, ReductionKind, ReferenceAddUpdate, ReferenceAddUpdateOperation, ReferenceRead,
        ReferenceReadOperation, ShardMapBoundary, Sin, TiledLayout, TypeError,
    };
    use ryft_mlir::{Block, Context as MlirContext};
    use ryft_pjrt::Program;
    use ryft_pjrt::protos::Shape as ShapeProto;

    use crate::lowering::tests::static_sharded_array_type;
    use crate::sessions::tests::{
        boolean_vector, domain_mesh, f32_scalar, f32_vector, program_array, read_first_shard, read_sharded_f32_array,
        replicated_scalar_type, replicated_vector_type, session_work_snapshot, two_device_mesh,
    };
    use crate::tests::{
        cpu_client, execution_client, other_cpu_client, read_addressable_f32s, session_with_print_capture,
        session_with_remote_devices, shard_values, test_compilation_options, values_from_bytes, values_to_bytes,
    };
    use crate::{
        ArrayCompilationTracer, CompilationOptions, Constant, KernelExecutionFacts, LogicalMeshExtension,
        LoweredProgram, OpenDimensions, Operation, PRINT_CUSTOM_CALL_TARGET, Reference, RetainedArray, RuntimeError,
        RuntimeExtension, RuntimeExtensions, RuntimeProvider, RuntimeRequirement, SessionError, ShardingExtension,
        StatefulCompiledFunction, compile, compile_statefully, stage,
    };

    use super::*;

    /// Deterministic failure point before submission or while processing a submission's outputs.
    #[derive(Copy, Clone, Debug, PartialEq, Eq)]
    pub(crate) enum ExecutionFailureInjection {
        /// Fails immediately before PJRT submission, after input preparation but before publication.
        BeforeSubmission,

        /// Fails immediately after PJRT accepts the submission, before the outputs are checked.
        AfterHandoff,

        /// Fails after state publication but before the hidden replacements of final states are reconstructed and
        /// committed.
        BeforeHiddenReplacementCommit,

        /// Fails after the hidden replacements of final states are committed but before public outputs are
        /// reconstructed.
        BeforePublicReconstruction,
    }

    thread_local! {
        /// Failure injection, consumed once, scoped to the invoking test thread.
        static EXECUTION_FAILURE_INJECTION: Cell<Option<ExecutionFailureInjection>> = const {
            Cell::new(None)
        };

        /// Dependency, consumed once and independent of the backend, that the next execution that binds references on
        /// the current test thread joins.
        static STATEFUL_COMPLETION_INJECTION: RefCell<Option<ReferenceCompletion>> = const { RefCell::new(None) };
    }

    /// Consumes the pending failure and returns it as an error, only when execution reaches its selected injection
    /// point `expected`.
    pub(super) fn take_execution_failure_injection(expected: ExecutionFailureInjection) -> Result<(), Error> {
        EXECUTION_FAILURE_INJECTION.with(|injection| {
            if injection.get() != Some(expected) {
                return Ok(());
            }

            injection.set(None);
            let point = match expected {
                ExecutionFailureInjection::BeforeSubmission => "before execution submission",
                ExecutionFailureInjection::AfterHandoff => "after execution handoff",
                ExecutionFailureInjection::BeforeHiddenReplacementCommit => "before hidden state replacement commit",
                ExecutionFailureInjection::BeforePublicReconstruction => "before public output reconstruction",
            };

            Err(Error::Pjrt(PjrtError::internal(format!("injected failure {point}"))))
        })
    }

    /// Takes the dependency to join into the next execution that binds references on the current test thread.
    pub(super) fn take_stateful_completion_injection() -> Option<ReferenceCompletion> {
        STATEFUL_COMPLETION_INJECTION.with(|injection| injection.borrow_mut().take())
    }

    /// Injects one deterministic failure into the next call on the current test thread.
    pub(crate) fn inject_execution_failure(failure: ExecutionFailureInjection) {
        EXECUTION_FAILURE_INJECTION.with(|injection| injection.set(Some(failure)));
    }

    /// Joins one deterministic dependency into the next call that binds references on the current test thread.
    fn inject_stateful_completion(completion: ReferenceCompletion) {
        STATEFUL_COMPLETION_INJECTION.with(|injection| *injection.borrow_mut() = Some(completion));
    }

    /// Completion gate that a test completes explicitly, which the tests of `Session::execute_async` join into
    /// executions that bind references.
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
            let completion = Self::new();
            completion.state.0.lock().unwrap().await_started = Some((label, await_started));
            completion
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
            let (state, timeout) =
                ready.wait_timeout_while(state, Duration::from_secs(60), |state| state.result.is_none()).unwrap();
            if timeout.timed_out() {
                return Err(Arc::from("controlled completion was never completed"));
            }
            state.result.clone().unwrap()
        }

        fn is_ready(&self) -> Result<bool, Arc<str>> {
            let state = self.state.0.lock().unwrap();
            state.result.clone().map_or(Ok(false), |result| result.map(|_| true))
        }
    }

    /// Returns the type of an `f32` vector with the placement `sharding` whose extent is dynamic and at most eight.
    fn bounded_vector_type(sharding: Sharding) -> ArrayType {
        ArrayType::new(
            DataType::F32,
            Shape::new(vec![DimensionVariable::new("extent", DimensionBounds::non_negative(Some(9)).unwrap()).into()]),
        )
        .with_sharding(sharding)
        .unwrap()
    }

    /// Materializes `inputs` on `mesh` for the executable inputs of a boundary without captures whose inputs have
    /// `declared_types`.
    fn materialize_bounded_dynamic_inputs(
        session: &Session,
        mesh: &DeviceMesh,
        declared_types: &[ArrayType],
        inputs: Vec<Array>,
    ) -> Result<Vec<Array>, Error> {
        let boundary_mapping = BoundaryMapping::new(declared_types, &[]);
        let executable_input_types = boundary_mapping.executable_input_types(declared_types).unwrap();
        session.materialize_bounded_dynamic_inputs(mesh, &boundary_mapping, 0, &executable_input_types, inputs)
    }

    /// Stages, lowers, and compiles with `options` the function that doubles its input of type `input_type`.
    pub(crate) fn compile_doubling_function(
        session: &Session,
        input_type: ArrayType,
        options: CompilationOptions,
    ) -> CompiledFunction<Session, Type, Type> {
        stage::<ArrayType, ArrayType, _>(|input| input.clone() + input, input_type, options)
            .unwrap()
            .into_inner()
            .lower(session)
            .unwrap()
            .compile(session)
            .unwrap()
    }

    /// Returns the program that returns its only input, which has type `input_type`.
    fn identity_program(input_type: ArrayType) -> FlatProgram<Session> {
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(input_type.into());
        builder.build(vec![input], vec![Placeholder], vec![Placeholder]).unwrap()
    }

    /// Returns the program that adds its array input to the state of its reference input, whose state has the same
    /// type `value_type` as the array input. The program returns the updated state when `returns_state` is set and has
    /// no outputs otherwise.
    fn reference_add_update_program(value_type: ArrayType, returns_state: bool) -> FlatProgram<Session> {
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let reference = builder.add_input(Type::Reference(ReferenceType::new(value_type.clone())));
        let update = builder.add_input(Type::Array(value_type));
        builder
            .add_instruction(ReferenceAddUpdateOperation::new(), Vec::new(), vec![reference, update], None)
            .unwrap();
        let outputs = if returns_state {
            builder
                .add_instruction(ReferenceReadOperation::new(), Vec::new(), vec![reference], None)
                .unwrap()
                .to_vec()
        } else {
            Vec::new()
        };
        let output_count = outputs.len();
        builder.build(outputs, vec![Placeholder; 2], vec![Placeholder; output_count]).unwrap()
    }

    /// Returns `program` with the validated marker that executables with native kernels on `mesh` carry, which makes
    /// the admission of its submissions validate the kernel participants without compiling any kernel.
    fn with_kernel_execution_marker(session: &Session, mesh: &DeviceMesh, program: CompiledProgram) -> CompiledProgram {
        program.with_kernel_execution_key(Some(
            KernelExecutionFacts::from_target(session.target().unwrap(), mesh).unwrap().execution_key().unwrap(),
        ))
    }

    /// Uploads one buffer of `buffer_type` and `dimensions` in column-major order to each of the first two addressable
    /// devices of `client`, whose buffer on the `i`-th device holds `shard_bytes[i]`.
    fn column_major_buffers(
        client: &'static Client<'static>,
        buffer_type: BufferType,
        dimensions: [u64; 2],
        shard_bytes: [&[u8]; 2],
    ) -> Vec<Buffer<'static>> {
        let column_major = Layout::Tiled(TiledLayout::new(vec![0, 1], vec![])).to_pjrt().unwrap();
        client
            .addressable_devices()
            .unwrap()
            .into_iter()
            .zip(shard_bytes)
            .map(|(device, bytes)| {
                client.buffer(bytes, buffer_type, dimensions, None, device, Some(column_major.clone())).unwrap()
            })
            .collect()
    }

    /// Returns the program over a replicated `bool[4]` mask and a replicated `f32[4]` vector on `mesh` that counts the
    /// set elements of the mask on the device, turns that count into a bounded dimension, and slices that many
    /// leading values of the vector. It builds one such slice per distinct entry of `outputs` and returns, for each
    /// entry `i` of `outputs`, the `i`-th slice, so that equal entries return the same value and different entries
    /// return equal values built separately.
    fn masked_prefix_program(mesh: &DeviceMesh, outputs: &[usize]) -> FlatProgram<Session> {
        let sharding = Sharding::replicated(mesh.logical_mesh().clone(), 1);
        let mask_type = ArrayType::new_static(DataType::Boolean, [4]).with_sharding(sharding.clone()).unwrap();
        let values_type = ArrayType::new_static(DataType::F32, [4]).with_sharding(sharding).unwrap();
        let count_variable = DimensionVariable::new("count", DimensionBounds::new(0, Some(5)).unwrap());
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
        let slice_count = outputs.iter().max().map_or(0, |index| index + 1);
        let slices = (0..slice_count)
            .map(|_| {
                let operation = DynamicSliceOperation::<Type>::from_rank(1);
                builder.add_instruction(operation, Vec::new(), vec![values, start, count], None).unwrap()[0]
            })
            .collect::<Vec<_>>();
        let outputs = outputs.iter().map(|&index| slices[index]).collect::<Vec<_>>();
        let output_count = outputs.len();
        builder.build(outputs, vec![Placeholder; 2], vec![Placeholder; output_count]).unwrap()
    }

    /// Runs `submit` on a detached thread and returns its result, failing if it takes more than a minute.
    fn submit_on_thread<T: Send + 'static>(submit: impl FnOnce() -> T + Send + 'static) -> T {
        let (sender, receiver) = mpsc::channel();
        std::thread::spawn(move || sender.send(submit()).unwrap());
        receiver.recv_timeout(Duration::from_secs(60)).unwrap()
    }

    /// Submits `program` with `inputs` and returns its executable outputs, each of which can be claimed once, together
    /// with the fence of the execution.
    fn submit_for_reconstruction(
        session: &Session,
        program: &CompiledProgram,
        inputs: Vec<Array>,
    ) -> (Vec<Option<Vec<Buffer<'static>>>>, ExecutionFence) {
        let mut resources = session.prepare_execution_resources(program).unwrap();
        let prepared = session.prepare_execution(program, inputs, &[]).unwrap();
        let submission = session.prepare_submission(program, prepared.input_fences(), &[]).unwrap();
        let (arguments, _) = prepared.into_arguments().unwrap();
        let execution = session.submit(program, arguments, submission, &mut resources, |_| {}).unwrap();
        let (executable_outputs, fence) = execution.into_parts();
        (executable_outputs.unwrap().into_iter().map(Some).collect(), fence)
    }

    #[test]
    fn test_execution_error_display() {
        // A pending reduction over auto mesh axes names the position of the rejected array at the program boundary.
        let error = |position| ExecutionError::UnreducedAutoAxisInput { position, axes: vec!["x".to_string()] };
        assert_eq!(
            error(BoundaryPosition::Input(0)).to_string(),
            "input 0 is unreduced along the mesh axes [\"x\"], which the executable cannot receive because a staged \
             type does not record a pending reduction over auto mesh axes; reduce it (e.g., with `Array::to_placement` \
             onto a sharding without unreduced axes), or place it over explicit mesh axes, before a compiled function \
             or an eager operation receives it",
        );
        assert_eq!(
            error(BoundaryPosition::Capture(1)).to_string(),
            "capture 1 is unreduced along the mesh axes [\"x\"], which the executable cannot receive because a staged \
             type does not record a pending reduction over auto mesh axes; reduce it (e.g., with `Array::to_placement` \
             onto a sharding without unreduced axes), or place it over explicit mesh axes, before a compiled function \
             or an eager operation receives it",
        );

        // Fields render as decimal indices, device ID lists, and boundary positions.
        assert_eq!(
            ExecutionError::DonationFlagCountMismatch { expected: 2, actual: 1 }.to_string(),
            "invalid donation flag count; expected 2 but got 1",
        );
        assert_eq!(
            ExecutionError::CommittedInputDeviceMismatch { index: 0, expected: vec![0, 1], actual: vec![1] }
                .to_string(),
            "input 0 is committed to devices [1], but the executable requires [0, 1]",
        );
        assert_eq!(
            ExecutionError::InputClientMismatch { position: BoundaryPosition::Capture(0) }.to_string(),
            "capture 0 belongs to a different PJRT client than the execution",
        );
        assert_eq!(
            ExecutionError::MissingInputShard { index: 1, device_id: 3 }.to_string(),
            "input array #1 has no addressable shard for device 3",
        );
        assert_eq!(
            ExecutionError::AsynchronousFailure { reason: Arc::from("device lost") }.to_string(),
            "asynchronous XLA execution failed: device lost",
        );
    }

    #[test]
    fn test_execution_arguments_from_arrays() {
        let client = cpu_client(8);
        let session = Session::builder().client(client).build().unwrap();
        let client_devices = client.addressable_devices().unwrap();
        assert_eq!(client_devices.len(), 8);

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

        let left_array_type = ArrayType::new_static(DataType::F32, [8, 4]);
        let right_array_type = ArrayType::new_static(DataType::F32, [4, 2]);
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

        // The executable takes the Shardy annotations of the input arrays, which is what JIT compilation derives from
        // them.
        let context = MlirContext::new();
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
        let mlir_program = formatdoc! {r#"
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
        "#};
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
        let weak_buffers = |array: &Array| {
            execution_device_ids
                .iter()
                .map(|&device_id| Arc::downgrade(array.device_shard(device_id).unwrap().buffer().unwrap()))
                .collect::<Vec<_>>()
        };
        let left_weak_buffers = weak_buffers(&left_array);
        let right_weak_buffers = weak_buffers(&right_array);

        // The arguments group the buffers of the arrays by device in the requested device order, without donating
        // any of them, and keep the buffers in their allocations, which weak handles of the arrays still reach.
        let arguments =
            ExecutionArguments::from_arrays(vec![left_array, right_array], execution_device_ids.as_slice()).unwrap();
        assert_eq!(arguments.addressable_device_ids(), execution_device_ids.as_slice());
        assert_eq!(
            arguments
                .inputs_by_device()
                .iter()
                .map(|inputs| inputs.iter().map(|input| input.donatable).collect::<Vec<_>>())
                .collect::<Vec<_>>(),
            vec![vec![false, false]; 8],
        );
        for (inputs, (left, right)) in
            arguments.inputs_by_device().iter().zip(left_weak_buffers.iter().zip(&right_weak_buffers))
        {
            assert!(Arc::ptr_eq(&left.upgrade().unwrap(), &inputs[0].buffer));
            assert!(Arc::ptr_eq(&right.upgrade().unwrap(), &inputs[1].buffer));
        }
        let outputs = executable
            .execute(arguments.as_execution_device_inputs(), Vec::new(), 0, None, Some(file!()), None, None, &[])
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
            assert_eq!(values, [4.0 * row + 8.0, 4.0 * row + 4.0]);
        }
    }

    #[test]
    fn test_execution_arguments_from_arrays_with_manual_mesh_axes() {
        let client = cpu_client(4);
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

        let mlir_program = formatdoc! {r#"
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
        "#};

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

        let arguments = ExecutionArguments::from_arrays(vec![input_array], execution_device_ids.as_slice()).unwrap();
        let outputs = executable
            .execute(arguments.as_execution_device_inputs(), Vec::new(), 0, None, Some(file!()), None, None, &[])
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
    fn test_execution_arguments_from_arrays_rejects_arrays_of_another_client() {
        let client = cpu_client(1);
        let other_client = other_cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let other_session = Session::builder().client(other_client).build().unwrap();
        let local = f32_scalar(&session, &mesh, 1.0);
        let foreign = f32_scalar(&other_session, &domain_mesh(other_client, "x", 1), 2.0);

        // Execution arguments that PJRT consumes directly reject an array of another client than the first one.
        let device_ids = [mesh.devices()[0].id()];
        assert!(matches!(
            ExecutionArguments::from_arrays(vec![local, foreign], &device_ids),
            Err(Error::Execution(ExecutionError::InputArrayClientMismatch { index: 1 })),
        ));
    }

    #[test]
    fn test_execution_arguments_from_arrays_rejects_unexpected_shards() {
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let mesh = two_device_mesh(client, MeshAxisType::Explicit);
        let (first, second) = (mesh.devices()[0], mesh.devices()[1]);
        let first_mesh = DeviceMesh::new(LogicalMesh::single_device(), vec![first]).unwrap();
        let present = f32_scalar(&session, &first_mesh, 1.0);
        let replicated = f32_vector(&session, &mesh, &[2.0, 3.0]);
        assert!(matches!(
            ExecutionArguments::from_arrays(vec![present, replicated], &[first.id()]),
            Err(Error::Execution(ExecutionError::UnexpectedInputShard { index: 1, device_id }))
                if device_id == second.id(),
        ));
    }

    #[test]
    fn test_execution_arguments_from_arrays_rejects_missing_shards() {
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let mesh = two_device_mesh(client, MeshAxisType::Explicit);
        let (first, second) = (mesh.devices()[0], mesh.devices()[1]);
        let first_mesh = DeviceMesh::new(LogicalMesh::single_device(), vec![first]).unwrap();
        let second_mesh = DeviceMesh::new(LogicalMesh::single_device(), vec![second]).unwrap();
        let present = f32_scalar(&session, &first_mesh, 1.0);

        // An array whose only buffer lives on another device than the requested one has as many buffers as there are
        // requested devices, so it is reported as missing its shard.
        let absent = f32_scalar(&session, &second_mesh, 2.0);
        assert!(matches!(
            ExecutionArguments::from_arrays(vec![present, absent], &[first.id()]),
            Err(Error::Execution(ExecutionError::MissingInputShard { index: 1, device_id })) if device_id == first.id(),
        ));
    }

    #[test]
    fn test_execution_arguments_from_arrays_with_donation() {
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let mesh = two_device_mesh(client, MeshAxisType::Explicit);
        let device_ids = mesh.devices().iter().map(Device::id).collect::<Arc<[_]>>();
        let weak_buffers = |array: &Array| {
            array.shards().iter().map(|shard| Arc::downgrade(shard.buffer().unwrap())).collect::<Vec<_>>()
        };
        let donation_flags = |arguments: &ExecutionArguments| {
            arguments.inputs_by_device().iter().map(|inputs| inputs[0].donatable).collect::<Vec<_>>()
        };

        // A donated array hands its buffers over without sharing them, so a weak handle that a caller took before
        // the donation cannot reach a buffer that the execution may invalidate.
        let input = f32_vector(&session, &mesh, &[1.0, 2.0]);
        let weak = weak_buffers(&input);
        let arguments =
            ExecutionArguments::from_arrays_with_donation(vec![input], Arc::clone(&device_ids), &[true]).unwrap();
        assert_eq!(arguments.addressable_device_ids(), &*device_ids);
        assert_eq!(donation_flags(&arguments), vec![true, true]);
        assert!(weak[0].upgrade().is_none());
        assert!(weak[1].upgrade().is_none());

        // Donation is all or nothing per array, because PJRT requires the same donation flag for an input on every
        // device. One shared shard buffer keeps every shard of the array in its allocation, and a weak handle of
        // another shard still reaches its buffer.
        let input = f32_vector(&session, &mesh, &[3.0, 4.0]);
        let weak = weak_buffers(&input);
        let held = Arc::clone(input.shards()[1].buffer().unwrap());
        let arguments =
            ExecutionArguments::from_arrays_with_donation(vec![input], Arc::clone(&device_ids), &[true]).unwrap();
        assert_eq!(arguments.addressable_device_ids(), &*device_ids);
        assert_eq!(donation_flags(&arguments), vec![false, false]);
        assert!(Arc::ptr_eq(&weak[0].upgrade().unwrap(), &arguments.inputs_by_device()[0][0].buffer));
        assert!(Arc::ptr_eq(&held, &arguments.inputs_by_device()[1][0].buffer));

        // The donated buffers follow the requested device order, which differs here from the order of the shards.
        let input = f32_vector(&session, &mesh, &[5.0, 6.0]);
        let reversed = device_ids.iter().rev().copied().collect::<Arc<[_]>>();
        let arguments =
            ExecutionArguments::from_arrays_with_donation(vec![input], Arc::clone(&reversed), &[true]).unwrap();
        assert_eq!(donation_flags(&arguments), vec![true, true]);
        assert_eq!(
            arguments
                .inputs_by_device()
                .iter()
                .map(|inputs| Device::from_pjrt(&inputs[0].buffer.device().unwrap()).unwrap().id())
                .collect::<Vec<_>>(),
            reversed.to_vec(),
        );

        // Each array keeps its own flag.
        let first = f32_vector(&session, &mesh, &[1.0, 2.0]);
        let second = f32_vector(&session, &mesh, &[3.0, 4.0]);
        let arguments =
            ExecutionArguments::from_arrays_with_donation(vec![first, second], Arc::clone(&device_ids), &[false, true])
                .unwrap();
        assert_eq!(
            arguments
                .inputs_by_device()
                .iter()
                .map(|inputs| inputs.iter().map(|input| input.donatable).collect::<Vec<_>>())
                .collect::<Vec<_>>(),
            vec![vec![false, true]; 2],
        );
    }

    #[test]
    fn test_execution_arguments_from_arrays_with_donation_of_reference_snapshots() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let device_id = client.addressable_devices().unwrap()[0].id().unwrap();

        // A snapshot of the state of a reference shares its buffers with that state, so it is never donated. Only the
        // value taken out of the reference can be donated, and only when no other array retains its buffers.
        let unique = ArrayReference::new(f32_scalar(&session, &mesh, 1.0));
        let unique_guard = unique.lock_storage().unwrap();
        let snapshot = unique_guard.observe().unwrap().snapshot().clone();
        let arguments =
            ExecutionArguments::from_arrays_with_donation(vec![snapshot], [device_id].into(), &[true]).unwrap();
        assert!(!arguments.inputs_by_device()[0][0].donatable);
        drop(arguments);
        let (value, unique_taken) = unique_guard.wait_until_ready().unwrap().take().unwrap();
        let arguments =
            ExecutionArguments::from_arrays_with_donation(vec![value], [device_id].into(), &[true]).unwrap();
        assert!(arguments.inputs_by_device()[0][0].donatable);
        unique_taken.poison("test transaction consumed unique input");

        // A taken value whose buffers another array retains is passed without donation, as the buffer of that array.
        let shared_value = f32_scalar(&session, &mesh, 2.0);
        let retained = shared_value.clone();
        let shared = ArrayReference::new(shared_value);
        let shared_guard = shared.lock_storage().unwrap();
        let snapshot = shared_guard.observe().unwrap().snapshot().clone();
        let arguments =
            ExecutionArguments::from_arrays_with_donation(vec![snapshot], [device_id].into(), &[true]).unwrap();
        assert!(!arguments.inputs_by_device()[0][0].donatable);
        drop(arguments);
        let (value, shared_taken) = shared_guard.wait_until_ready().unwrap().take().unwrap();
        let arguments =
            ExecutionArguments::from_arrays_with_donation(vec![value], [device_id].into(), &[true]).unwrap();
        assert!(!arguments.inputs_by_device()[0][0].donatable);
        assert!(Arc::ptr_eq(retained.shards()[0].buffer().unwrap(), &arguments.inputs_by_device()[0][0].buffer));
        shared_taken.poison("test transaction consumed shared input");
    }

    #[test]
    fn test_execution_arguments_from_arrays_with_donation_rejects_missing_shards() {
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let mesh = two_device_mesh(client, MeshAxisType::Explicit);
        let (first, second) = (mesh.devices()[0], mesh.devices()[1]);
        let first_mesh = DeviceMesh::new(LogicalMesh::single_device(), vec![first]).unwrap();
        let second_mesh = DeviceMesh::new(LogicalMesh::single_device(), vec![second]).unwrap();
        let present = f32_scalar(&session, &first_mesh, 1.0);

        // A donated array whose only buffer lives on another device than the requested one is reported as missing its
        // shard before any of its buffers is taken.
        let absent = f32_scalar(&session, &second_mesh, 2.0);
        assert!(matches!(
            ExecutionArguments::from_arrays_with_donation(vec![present, absent], [first.id()].into(), &[false, true]),
            Err(Error::Execution(ExecutionError::MissingInputShard { index: 1, device_id })) if device_id == first.id(),
        ));
    }

    #[test]
    fn test_execution_arguments_from_arrays_with_donation_rejects_mismatched_flag_count() {
        assert!(matches!(
            ExecutionArguments::from_arrays_with_donation(Vec::new(), Arc::from([]), &[true]),
            Err(Error::Execution(ExecutionError::DonationFlagCountMismatch { expected: 0, actual: 1 })),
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
        assert!(matches!(
            ExecutionArguments::from_arrays_with_donation(Vec::new(), Arc::from([7, 3, 7, 3]), &[]),
            Err(Error::Core(core_error)) if matches!(
                core_error.as_ref(),
                CoreError::Sharding(ShardingError::DuplicateDeviceId { id: 7 }),
            ),
        ));
    }

    #[test]
    fn test_execution_arguments_addressable_device_ids() {
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let mesh = two_device_mesh(client, MeshAxisType::Explicit);
        let (first, second) = (mesh.devices()[0].id(), mesh.devices()[1].id());
        let input = f32_vector(&session, &mesh, &[1.0, 2.0]);

        // The device order is the requested one, which differs here from the order of the devices of the mesh.
        let arguments = ExecutionArguments::from_arrays(vec![input], &[second, first]).unwrap();
        assert_eq!(arguments.addressable_device_ids(), &[second, first]);

        // Arguments without arrays still record the requested devices.
        let arguments = ExecutionArguments::from_arrays(Vec::new(), &[first, second]).unwrap();
        assert_eq!(arguments.addressable_device_ids(), &[first, second]);
    }

    #[test]
    fn test_execution_arguments_inputs_by_device() {
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let mesh = two_device_mesh(client, MeshAxisType::Explicit);
        let (first, second) = (mesh.devices()[0].id(), mesh.devices()[1].id());
        let left = f32_vector(&session, &mesh, &[1.0, 2.0]);
        let right = f32_vector(&session, &mesh, &[3.0, 4.0]);
        let buffer = |array: &Array, device_id| Arc::clone(array.device_shard(device_id).unwrap().buffer().unwrap());

        // The inputs of each device follow the order of the arrays, and the devices follow the requested order.
        let arguments = ExecutionArguments::from_arrays(vec![left.clone(), right.clone()], &[second, first]).unwrap();
        let inputs_by_device = arguments.inputs_by_device();
        assert_eq!(inputs_by_device.len(), 2);
        assert_eq!(inputs_by_device[0].len(), 2);
        assert_eq!(inputs_by_device[1].len(), 2);
        assert!(Arc::ptr_eq(&inputs_by_device[0][0].buffer, &buffer(&left, second)));
        assert!(Arc::ptr_eq(&inputs_by_device[0][1].buffer, &buffer(&right, second)));
        assert!(Arc::ptr_eq(&inputs_by_device[1][0].buffer, &buffer(&left, first)));
        assert!(Arc::ptr_eq(&inputs_by_device[1][1].buffer, &buffer(&right, first)));

        // Arguments without arrays still have one empty group per requested device.
        let arguments = ExecutionArguments::from_arrays(Vec::new(), &[first, second]).unwrap();
        assert_eq!(arguments.inputs_by_device().iter().map(Vec::len).collect::<Vec<_>>(), vec![0, 0]);
    }

    #[test]
    fn test_execution_arguments_as_execution_device_inputs() {
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let mesh = two_device_mesh(client, MeshAxisType::Explicit);
        let device_ids = mesh.devices().iter().map(Device::id).collect::<Vec<_>>();
        let input = f32_vector(&session, &mesh, &[1.0, 2.0]);
        let arguments = ExecutionArguments::from_arrays(vec![input], &device_ids).unwrap();

        // Each device passes its own inputs, in the device order of the arguments, and no host callbacks.
        let device_inputs = arguments.as_execution_device_inputs();
        assert_eq!(device_inputs.len(), 2);
        assert!(std::ptr::eq(device_inputs[0].inputs, arguments.inputs_by_device()[0].as_slice()));
        assert!(std::ptr::eq(device_inputs[1].inputs, arguments.inputs_by_device()[1].as_slice()));
        assert!(device_inputs[0].send_callbacks.is_empty() && device_inputs[0].receive_callbacks.is_empty());
        assert!(device_inputs[1].send_callbacks.is_empty() && device_inputs[1].receive_callbacks.is_empty());
    }

    #[test]
    fn test_execution_arguments_debug() {
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let mesh = two_device_mesh(client, MeshAxisType::Explicit);
        let (first, second) = (mesh.devices()[0].id(), mesh.devices()[1].id());
        let input = f32_vector(&session, &mesh, &[1.0, 2.0]);
        let arguments = ExecutionArguments::from_arrays(vec![input.clone(), input], &[second, first]).unwrap();
        assert_eq!(
            format!("{arguments:?}"),
            format!(
                "ExecutionArguments {{ addressable_device_ids: [{second}, {first}], input_counts_per_device: \
                 [2, 2] }}",
            ),
        );
    }

    #[test]
    fn test_session_validate_program_owner() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let compiled =
            compile_doubling_function(&session, replicated_vector_type(&mesh, 2), CompilationOptions::new(mesh));
        assert_eq!(session.validate_program_owner(compiled.program()), Ok(()));
        let other_session = Session::builder().client(other_cpu_client(1)).build().unwrap();
        assert_eq!(
            other_session.validate_program_owner(compiled.program()),
            Err(Error::Execution(ExecutionError::ExecutableClientMismatch)),
        );
    }

    #[test]
    fn test_session_validate_input_clients() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let other_client = other_cpu_client(1);
        let other_session = Session::builder().client(other_client).build().unwrap();
        let own = f32_scalar(&session, &mesh, 1.0);
        let foreign = f32_scalar(&other_session, &domain_mesh(other_client, "x", 1), 2.0);

        // A position without an array is never foreign, and the first foreign array is named by its position among
        // the captures or among the public inputs that follow them.
        assert_eq!(session.validate_input_clients([Some(&own), None, Some(&own)], 1), Ok(()));
        assert_eq!(session.validate_input_clients([None, Some(&own)], 1), Ok(()));
        assert_eq!(
            session.validate_input_clients([Some(&own), None, Some(&foreign)], 1),
            Err(Error::Execution(ExecutionError::InputClientMismatch { position: BoundaryPosition::Input(1) })),
        );
        assert_eq!(
            session.validate_input_clients([Some(&foreign), Some(&foreign)], 1),
            Err(Error::Execution(ExecutionError::InputClientMismatch { position: BoundaryPosition::Capture(0) })),
        );
    }

    #[test]
    fn test_session_validate_input_clients_at_every_call_boundary() {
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
        let input_error = Error::from(ExecutionError::InputClientMismatch { position: BoundaryPosition::Input(0) });
        let capture_error = Error::from(ExecutionError::InputClientMismatch { position: BoundaryPosition::Capture(0) });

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

        // A public input of the other client.
        let inputs = vec![local.clone(), foreign.clone()];
        assert_eq!(session.prepare_execution(&compiled, inputs.clone(), &[]).err(), Some(input_error.clone()));
        assert_eq!(session.execute_async_using_arrays(&compiled, inputs.clone()).err(), Some(input_error.clone()));
        let values = inputs.into_iter().map(Value::Array).collect::<Vec<_>>();
        assert_eq!(session.execute_async(&compiled, values).r#await().err(), Some(input_error.clone()));

        // A capture of the other client.
        let inputs = vec![foreign.clone(), local.clone()];
        assert_eq!(session.prepare_execution(&compiled, inputs.clone(), &[]).err(), Some(capture_error.clone()));
        assert_eq!(session.execute_async_using_arrays(&compiled, inputs.clone()).err(), Some(capture_error.clone()));
        let values = inputs.into_iter().map(Value::Array).collect::<Vec<_>>();
        assert_eq!(session.execute_async(&compiled, values).r#await().err(), Some(capture_error));

        // Direct and asynchronous executions of a compiled function reject the input the same way. An eager call runs
        // in the session of its first input, so the input of the other client comes second, and the placement decision
        // of the call rejects it with the error of an execution before anything moves.
        let add = compile::<(ArrayType, ArrayType), ArrayType, _>(
            |(left, right)| left + right,
            (scalar_type.clone(), scalar_type.clone()),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let second_error = ExecutionError::InputClientMismatch { position: BoundaryPosition::Input(1) };
        assert_eq!(
            add.executable().execute(&session, (local.clone(), foreign.clone())).err(),
            Some(Error::from(second_error.clone())),
        );
        assert_eq!(
            add.executable().execute_async(&session, (local.clone(), foreign.clone())).r#await().err(),
            Some(Error::from(second_error.clone())),
        );
        assert_eq!(
            add.call((local.clone(), foreign.clone())).unwrap_err(),
            ProgramError::InvalidArgument { message: second_error.to_string() },
        );

        // A call of a program that binds references rejects a public input of the other client before it binds them,
        // so they keep their state.
        let program = reference_add_update_program(scalar_type, false);
        let lowered = session.lower_program(&program, 1, &CompilationOptions::new(mesh.clone())).unwrap();
        let compiled = session.compile_program(&lowered).unwrap();
        let holder = ArrayReference::new(f32_scalar(&session, &mesh, 1.0));
        let reference = Value::Reference(Reference::new(holder.clone(), session.clone()));
        assert_eq!(
            session.execute_async(&compiled, vec![reference, Value::Array(foreign)]).r#await().err(),
            Some(input_error),
        );
        assert_eq!(read_first_shard::<f32>(client, &holder.read().unwrap()), vec![1.0]);
    }

    #[test]
    fn test_session_prepare_bound_arguments() {
        let session = Session::builder().client(execution_client()).build().unwrap();
        let mesh = session.device_mesh_for(&[], None).unwrap();
        let input = f32_scalar(&session, &mesh, 7.0);
        let options = CompilationOptions::new(mesh).with_donation_flags(true);
        let compiled = compile_doubling_function(&session, input.r#type().into_owned(), options);

        let arguments = session.prepare_bound_arguments(compiled.program(), vec![input]).unwrap();
        assert!(!arguments.arguments.inputs_by_device()[0][0].donatable);
        assert!(!arguments.for_resubmission().arguments.inputs_by_device()[0][0].donatable);
    }

    #[test]
    fn test_session_execute_async_using_arrays() {
        let session = Session::builder().client(execution_client()).build().unwrap();
        let mesh = session.device_mesh_for(&[], None).unwrap();
        let input = f32_vector(&session, &mesh, &[1.0, 2.0, 3.0]);
        let compiled =
            compile_doubling_function(&session, input.r#type().into_owned(), CompilationOptions::new(mesh.clone()));

        // The outputs may still be pending when the call returns, and the fence of the execution completes with them.
        let execution = session.execute_async_using_arrays(compiled.program(), vec![input]).unwrap();
        execution.fence().block_until_ready().unwrap();
        let outputs = execution.into_output();
        assert_eq!(outputs.len(), 1);
        assert_eq!(outputs[0].mesh(), &mesh);
        assert_eq!(outputs[0].copy_to_host().unwrap().elements::<f32>().unwrap(), vec![2.0, 4.0, 6.0]);
    }

    #[test]
    fn test_session_execute_async_using_arrays_prepares_runtime_before_inputs() {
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
        // The session above compiles the program with the default print runtime, and a second session of the same
        // client, whose print runtime rejects every invocation, executes it.
        let extensions = RuntimeExtensions::new().with_replaced_provider(Arc::new(RejectingPrintRuntime)).unwrap();
        let session = Session::builder().client(client).runtime_extensions(extensions).build().unwrap();

        // The missing input makes the error distinguish preparation from input validation.
        assert!(matches!(
            session.execute_async_using_arrays(&compiled, vec![]),
            Err(Error::Runtime(RuntimeError::InvalidConfiguration { identifier, reason }))
                if identifier == PRINT_CUSTOM_CALL_TARGET && reason == "test runtime rejected the invocation",
        ));
    }

    #[test]
    fn test_session_execute_async_using_arrays_carries_failures_of_input_producers() {
        let client = cpu_client(2);
        let mesh = two_device_mesh(client, MeshAxisType::Auto);
        let session = Session::builder().client(client).build().unwrap();
        let sharding = Sharding::new(
            mesh.logical_mesh().clone(),
            vec![ShardingDimension::sharded(["x"]), ShardingDimension::replicated()],
        )
        .unwrap();
        let input_type = ArrayType::new_static(DataType::U8, [4, 4]);
        let program = identity_program(input_type.clone());
        let options = CompilationOptions::new(mesh.clone()).with_input_shardings(vec![sharding.clone()]);
        let lowered = session.lower_program(&program, 0, &options).unwrap();
        let compiled = session.compile_program(&lowered).unwrap();

        // As in `test_session_prepare_execution_converts_only_mismatching_shards_without_waiting`, the input
        // holds shards in another layout than the executable's, which preparation converts, and the fence of a
        // producer that fails after the execution was submitted, while every buffer of the input succeeds. Only the
        // fence carries that failure, so the outputs of the execution must carry it as well. Each submission runs on a
        // detached thread and its result is received with a bounded wait, so that a submission that waits for the
        // producer, which fails only after the submission returns, fails the test instead of hanging it.
        let rows = [(0..8).collect::<Vec<u8>>(), (8..16).collect::<Vec<u8>>()];
        let failing_input = || {
            let buffers = column_major_buffers(client, BufferType::U8, [2, 4], [&rows[0], &rows[1]]);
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

        // The synchronous path returns outputs whose readiness and readback report the failure.
        let (input, producer_promise) = failing_input();
        let (submitting_session, submitting_compiled) = (session.clone(), compiled.clone());
        let outputs =
            submit_on_thread(move || submitting_session.execute_using_arrays(&submitting_compiled, vec![input]))
                .unwrap();
        producer_promise.set(Some(PjrtError::aborted("producer failed"))).unwrap();
        assert!(matches!(
            outputs[0].block_until_ready(),
            Err(Error::Pjrt(PjrtError::Aborted { message, .. })) if message == "producer failed",
        ));
        assert!(matches!(
            outputs[0].copy_to_host(),
            Err(Error::Pjrt(PjrtError::Aborted { message, .. })) if message == "producer failed",
        ));

        // The asynchronous path returns a fence that reports it as well.
        let (input, producer_promise) = failing_input();
        let (submitting_session, submitting_compiled) = (session.clone(), compiled.clone());
        let execution =
            submit_on_thread(move || submitting_session.execute_async_using_arrays(&submitting_compiled, vec![input]))
                .unwrap();
        producer_promise.set(Some(PjrtError::aborted("producer failed"))).unwrap();
        assert!(matches!(
            execution.fence().block_until_ready().map_err(Error::from),
            Err(Error::Pjrt(PjrtError::Aborted { message, .. })) if message == "producer failed",
        ));
        assert!(matches!(
            execution.output()[0].block_until_ready(),
            Err(Error::Pjrt(PjrtError::Aborted { message, .. })) if message == "producer failed",
        ));
    }

    #[test]
    fn test_session_execute_async_using_arrays_drains_after_reconstruction_failure() {
        let client = execution_client();
        let session = Session::builder().client(client).build().unwrap();
        let mesh = session.device_mesh_for(&[], None).unwrap();
        let input = f32_scalar(&session, &mesh, 1.0);
        let compiled = compile_doubling_function(&session, input.r#type().into_owned(), CompilationOptions::new(mesh));

        // An error on the array path cannot carry a fence. The producer fails after submission, so its error can
        // take precedence only if the call waits for it before reporting the reconstruction failure.
        let (producer, promise) = client.event(()).unwrap();
        let input = input.with_execution_fence(ExecutionFence::new(vec![producer]));
        let (submitted, submission) = mpsc::channel();
        let (finished, result) = mpsc::channel();
        std::thread::spawn(move || {
            inject_execution_failure(ExecutionFailureInjection::BeforePublicReconstruction);
            let (execution, _) = session.execute_with_profiler_using_arrays(
                compiled.program(),
                vec![input],
                None::<fn(&Session) -> Option<()>>,
                || submitted.send(()).unwrap(),
            );
            finished.send(execution.err()).unwrap();
        });
        let accepted = submission.recv_timeout(Duration::from_secs(60));
        let pending = result.try_recv();
        promise.set(Some(PjrtError::aborted("producer failed"))).unwrap();
        assert_eq!(accepted, Ok(()));
        assert_eq!(pending, Err(mpsc::TryRecvError::Empty));
        assert!(matches!(
            result.recv_timeout(Duration::from_secs(5)).unwrap(),
            Some(Error::Pjrt(PjrtError::Aborted { message, .. })) if message == "producer failed",
        ));
    }

    #[test]
    fn test_session_execute_async_using_arrays_withholds_effects_from_failed_inputs() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let (session, prints) = session_with_print_capture(client).unwrap();
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(replicated_scalar_type(&mesh, DataType::F32).into());
        builder
            .add_instruction(PrintOperation::<ArrayType>::new("value"), Vec::new(), vec![input], None)
            .unwrap();
        let program = builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![input], vec![Placeholder], vec![Placeholder])
            .unwrap();
        let lowered = session.lower_program(&program, 0, &CompilationOptions::new(mesh.clone())).unwrap();
        let compiled = session.compile_program(&lowered).unwrap();

        // The input has healthy buffers and a failed fence, as an array whose value comparison across processes
        // failed has. No entry point prints it, each returns the failure, and the barrier of its effect scope reports
        // it.
        let failed_input = |session: &Session| {
            let (event, promise) = client.event(()).unwrap();
            promise.set(Some(PjrtError::failed_precondition("values differ"))).unwrap();
            f32_scalar(session, &mesh, 41.0).with_execution_fence(ExecutionFence::new(vec![event]))
        };
        let barrier_failure =
            Error::from(SessionError::EffectSubmissionFailures { failures: vec![(0, Arc::from("values differ"))] });

        // A synchronous execution.
        let scope = session.with_new_effect_scope();
        assert!(matches!(
            scope.execute_using_arrays(&compiled, vec![failed_input(&scope)]),
            Err(Error::Pjrt(PjrtError::FailedPrecondition { message, .. })) if message == "values differ",
        ));
        assert_eq!(scope.effects_barrier(), Err(barrier_failure.clone()));

        // An asynchronous execution.
        let scope = session.with_new_effect_scope();
        assert!(matches!(
            scope.execute_async_using_arrays(&compiled, vec![failed_input(&scope)]),
            Err(Error::Pjrt(PjrtError::FailedPrecondition { message, .. })) if message == "values differ",
        ));
        assert_eq!(scope.effects_barrier(), Err(barrier_failure));
        assert_eq!(prints.take_lines(), Vec::<String>::new());
    }

    #[test]
    fn test_session_execute_using_arrays() {
        let session = Session::builder().client(execution_client()).build().unwrap();
        let mesh = session.device_mesh_for(&[], None).unwrap();
        let input = f32_vector(&session, &mesh, &[1.0, 2.0]);
        let compiled =
            compile_doubling_function(&session, input.r#type().into_owned(), CompilationOptions::new(mesh.clone()));
        let outputs = session.execute_using_arrays(compiled.program(), vec![input]).unwrap();
        assert_eq!(outputs.len(), 1);
        assert_eq!(outputs[0].mesh(), &mesh);
        assert_eq!(outputs[0].copy_to_host().unwrap().elements::<f32>().unwrap(), vec![2.0, 4.0]);
    }

    #[test]
    fn test_session_execute_using_arrays_bounded_dynamic_inputs_on_multiple_cpu_devices() {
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
        let compiled = compile_doubling_function(&session, declared_type, CompilationOptions::new(mesh.clone()));
        assert!(compiled.program().execution_metadata().logical_output_metadata.is_none());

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
            let output = session.execute_using_arrays(compiled.program(), vec![input]).unwrap().pop().unwrap();
            output.block_until_ready().unwrap();

            assert_eq!(output.shape().as_slice(), shape.as_slice());
            assert_eq!(
                read_first_shard::<f32>(client, &output),
                values.iter().map(|value| value * 2.0).collect::<Vec<_>>(),
            );
        }

        // The session caches the compiled function alone. The input that is below its bound is padded on the host,
        // which compiles nothing.
        assert_eq!(session.cached_program_count(), 1);
    }

    #[test]
    fn test_session_execute_with_profiler_using_arrays() {
        let session = Session::builder().client(execution_client()).build().unwrap();
        let mesh = session.device_mesh_for(&[], None).unwrap();
        let input = f32_vector(&session, &mesh, &[1.0, 2.0, 3.0]);
        let compiled =
            compile_doubling_function(&session, input.r#type().into_owned(), CompilationOptions::new(mesh.clone()));

        // With ready inputs the profiler starts once, `after_submission` runs once, and the state that the profiler
        // returned comes back together with the submission.
        let (starts, submissions) = (Cell::new(0), Cell::new(0));
        let start_profiler = |_: &Session| {
            starts.set(starts.get() + 1);
            Some(7u32)
        };
        let count_submission = || submissions.set(submissions.get() + 1);
        let (execution, profiler_state) = session.execute_with_profiler_using_arrays(
            compiled.program(),
            vec![input],
            Some(start_profiler),
            count_submission,
        );
        assert_eq!((profiler_state, starts.get(), submissions.get()), (Some(7), 1, 1));
        let execution = execution.unwrap();
        execution.fence().block_until_ready().unwrap();
        let outputs = execution.into_output();
        assert_eq!(outputs.len(), 1);
        assert_eq!(outputs[0].copy_to_host().unwrap().elements::<f32>().unwrap(), vec![2.0, 4.0, 6.0]);
    }

    #[test]
    fn test_session_execute_with_profiler_using_arrays_skips_profiler_for_failed_inputs() {
        let client = execution_client();
        let session = Session::builder().client(client).build().unwrap();
        let mesh = session.device_mesh_for(&[], None).unwrap();
        let input = f32_vector(&session, &mesh, &[1.0, 2.0, 3.0]);
        let compiled =
            compile_doubling_function(&session, input.r#type().into_owned(), CompilationOptions::new(mesh.clone()));

        // An input whose producer failed starts no profiler. The executable is still submitted, so that the processes
        // that take part in its collectives are never left waiting, and its outputs carry the failure.
        let (producer, promise) = client.event(()).unwrap();
        promise.set(Some(PjrtError::aborted("producer failed"))).unwrap();
        let input = input.with_execution_fence(ExecutionFence::new(vec![producer]));
        let (starts, submissions) = (Cell::new(0), Cell::new(0));
        let start_profiler = |_: &Session| {
            starts.set(starts.get() + 1);
            Some(7u32)
        };
        let count_submission = || submissions.set(submissions.get() + 1);
        let (execution, profiler_state) = session.execute_with_profiler_using_arrays(
            compiled.program(),
            vec![input],
            Some(start_profiler),
            count_submission,
        );
        assert_eq!((profiler_state, starts.get(), submissions.get()), (None, 0, 1));
        let outputs = execution.unwrap().into_output();
        assert!(matches!(
            outputs[0].block_until_ready(),
            Err(Error::Pjrt(PjrtError::Aborted { message, .. })) if message == "producer failed",
        ));
    }

    #[test]
    fn test_session_execute_with_profiler_using_arrays_returns_profiler_state_after_submission_failures() {
        let session = Session::builder().client(execution_client()).build().unwrap();
        let mesh = session.device_mesh_for(&[], None).unwrap();
        let input = f32_vector(&session, &mesh, &[1.0, 2.0, 3.0]);
        let compiled =
            compile_doubling_function(&session, input.r#type().into_owned(), CompilationOptions::new(mesh.clone()));
        let (starts, submissions) = (Cell::new(0), Cell::new(0));
        let start_profiler = |_: &Session| {
            starts.set(starts.get() + 1);
            Some(7u32)
        };
        let count_submission = || submissions.set(submissions.get() + 1);

        // A submission that PJRT does not accept skips `after_submission`, and the state of the profiler that started
        // before it comes back together with the error, so that the caller can stop that profiler.
        inject_execution_failure(ExecutionFailureInjection::BeforeSubmission);
        let (execution, profiler_state) = session.execute_with_profiler_using_arrays(
            compiled.program(),
            vec![input.clone()],
            Some(start_profiler),
            count_submission,
        );
        assert!(matches!(
            execution,
            Err(Error::Pjrt(PjrtError::Internal { message, .. }))
                if message == "injected failure before execution submission",
        ));
        assert_eq!((profiler_state, starts.take(), submissions.take()), (Some(7), 1, 0));

        // A failure after PJRT accepted the submission follows `after_submission` and also returns the profiler state.
        inject_execution_failure(ExecutionFailureInjection::AfterHandoff);
        let (execution, profiler_state) = session.execute_with_profiler_using_arrays(
            compiled.program(),
            vec![input],
            Some(start_profiler),
            count_submission,
        );
        assert!(matches!(
            execution,
            Err(Error::Pjrt(PjrtError::Internal { message, .. }))
                if message == "injected failure after execution handoff",
        ));
        assert_eq!((profiler_state, starts.take(), submissions.take()), (Some(7), 1, 1));

        // Invalid inputs fail before the profiler starts.
        let (execution, profiler_state) = session.execute_with_profiler_using_arrays(
            compiled.program(),
            Vec::new(),
            Some(start_profiler),
            count_submission,
        );
        assert_eq!(execution.err(), Some(Error::from(ProgramError::InvalidInputCount { expected: 1, actual: 0 })));
        assert_eq!((profiler_state, starts.take(), submissions.take()), (None, 0, 0));
    }

    #[test]
    fn test_session_execute_without_references_with_profiler() {
        let session = Session::builder().client(execution_client()).build().unwrap();
        let mesh = session.device_mesh_for(&[], None).unwrap();
        let input = f32_vector(&session, &mesh, &[1.0, 2.0, 3.0]);
        let compiled =
            compile_doubling_function(&session, input.r#type().into_owned(), CompilationOptions::new(mesh.clone()));

        // The public outputs are returned as values together with the fence of the whole execution, and the profiler
        // and `after_submission` are handed through to the submission of the arrays.
        let submissions = Cell::new(0);
        let (execution, profiler_state) = session.execute_without_references_with_profiler(
            compiled.program(),
            vec![Value::Array(input)],
            Some(|_: &Session| Some(7u32)),
            || submissions.set(submissions.get() + 1),
        );
        assert_eq!((profiler_state, submissions.get()), (Some(7), 1));
        let execution = execution.unwrap();
        let outputs = execution.block_until_ready().unwrap();
        assert_eq!(outputs.len(), 1);
        let output = program_array(&outputs[0]);
        assert_eq!(output.mesh(), &mesh);
        assert_eq!(output.copy_to_host().unwrap().elements::<f32>().unwrap(), vec![2.0, 4.0, 6.0]);
    }

    #[test]
    fn test_session_execute_without_references_with_profiler_rejects_programs_that_bind_references() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let program = reference_add_update_program(replicated_scalar_type(&mesh, DataType::F32), false);
        let lowered = session.lower_program(&program, 1, &CompilationOptions::new(mesh.clone())).unwrap();
        let compiled = session.compile_program(&lowered).unwrap();
        let holder = ArrayReference::new(f32_scalar(&session, &mesh, 1.0));
        let reference = Value::Reference(Reference::new(holder.clone(), session.clone()));
        let update = Value::Array(f32_scalar(&session, &mesh, 2.0));

        // Only the reference transaction of `execute_async_with_profiler` binds references, so this function rejects
        // such a program before it starts a profiler or submits anything, and the reference keeps its state.
        let (starts, submissions) = (Cell::new(0), Cell::new(0));
        let start_profiler = |_: &Session| {
            starts.set(starts.get() + 1);
            Some(7u32)
        };
        let count_submission = || submissions.set(submissions.get() + 1);
        let (execution, profiler_state) = session.execute_without_references_with_profiler(
            &compiled,
            vec![reference, update],
            Some(start_profiler),
            count_submission,
        );
        assert!(matches!(execution, Err(Error::Execution(ExecutionError::StatefulInvocationRequired))));
        assert_eq!((profiler_state, starts.get(), submissions.get()), (None, 0, 0));
        assert_eq!(read_first_shard::<f32>(client, &holder.read().unwrap()), vec![1.0]);
    }

    #[test]
    fn test_session_execute() {
        let client = execution_client();
        let session = Session::builder().client(client).build().unwrap();
        let mesh = session.device_mesh_for(&[], None).unwrap();
        let input = f32_vector(&session, &mesh, &[1.0, 2.0, 3.0]);
        let compiled =
            compile_doubling_function(&session, input.r#type().into_owned(), CompilationOptions::new(mesh.clone()));
        let outputs = session.execute(compiled.program(), vec![Value::Array(input.clone())]).unwrap();
        assert_eq!(outputs.len(), 1);
        let output = program_array(&outputs[0]);
        assert_eq!(output.copy_to_host().unwrap().elements::<f32>().unwrap(), vec![2.0, 4.0, 6.0]);

        // The outputs of a program without references carry the fence of its execution, so the call returns without
        // waiting for it, and the outputs report the failure of an input producer that fails after the call returned.
        let (producer, promise) = client.event(()).unwrap();
        let input = Value::Array(input.with_execution_fence(ExecutionFence::new(vec![producer])));
        let (submitting_session, program) = (session.clone(), compiled.program().clone());
        let outputs = submit_on_thread(move || submitting_session.execute(&program, vec![input])).unwrap();
        promise.set(Some(PjrtError::aborted("producer failed"))).unwrap();
        assert!(matches!(
            program_array(&outputs[0]).block_until_ready(),
            Err(Error::Pjrt(PjrtError::Aborted { message, .. })) if message == "producer failed",
        ));
    }

    #[test]
    fn test_session_execute_waits_for_executions_without_outputs_or_effects() {
        let client = execution_client();
        let session = Session::builder().client(client).build().unwrap();
        let mesh = session.device_mesh_for(&[], None).unwrap();
        let input = f32_scalar(&session, &mesh, 1.0);
        let compiled = compile::<ArrayType, (), _>(
            |_| (),
            input.r#type().into_owned(),
            &session,
            CompilationOptions::new(mesh).with_keep_unused(true),
        )
        .unwrap()
        .into_executable();

        // With no outputs or effects, the synchronous call itself must report the input producer's failure.
        let (producer, promise) = client.event(()).unwrap();
        promise.set(Some(PjrtError::aborted("producer failed"))).unwrap();
        let input = input.with_execution_fence(ExecutionFence::new(vec![producer]));
        assert!(matches!(
            session.execute(compiled.compiled_program(), vec![Value::Array(input)]),
            Err(Error::Pjrt(PjrtError::Aborted { message, .. })) if message == "producer failed",
        ));
    }

    #[test]
    fn test_session_execute_with_zero_data_type_inputs_and_outputs() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap().with_device_mesh(mesh.clone());
        let value_type = replicated_vector_type(&mesh, 3);
        let zero_type = value_type.clone().with_data_type(DataType::Zero);
        let staged = stage::<(ArrayType, ArrayType), (ArrayType, ArrayType), _>(
            |(value, zero)| (zero, value),
            (value_type.clone(), zero_type.clone()),
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap()
        .into_inner();
        let compiled: CompiledFunction<Session, (Type, Type), (Type, Type)> =
            staged.lower(&session).unwrap().compile(&session).unwrap();
        let value = f32_vector(&session, &mesh, &[1.0, 2.0, 3.0]);
        let zero = Array::from_host_buffer(&session, zero_type.clone(), mesh, None, []).unwrap();

        // The input and the output of the zero data type have no executable slot, so the output of the zero data type
        // has no buffer, and the other output keeps the values of its input.
        let outputs = session.execute(compiled.program(), vec![Value::Array(value), Value::Array(zero)]).unwrap();
        assert_eq!(outputs.len(), 2);
        let (zero_output, value_output) = (program_array(&outputs[0]), program_array(&outputs[1]));
        assert_eq!(zero_output.r#type().as_ref(), &zero_type);
        assert!(zero_output.addressable_shards().next().unwrap().buffer().is_none());
        assert_eq!(value_output.r#type().as_ref(), &value_type);
        assert_eq!(value_output.copy_to_host().unwrap().elements::<f32>().unwrap(), vec![1.0, 2.0, 3.0]);
    }

    #[test]
    fn test_session_execute_with_zero_data_type_identity() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap().with_device_mesh(mesh.clone());
        let input_type = replicated_vector_type(&mesh, 3).with_data_type(DataType::Zero);
        let staged =
            stage::<ArrayType, ArrayType, _>(|input| input, input_type.clone(), CompilationOptions::new(mesh.clone()))
                .unwrap()
                .into_inner();
        let compiled: CompiledFunction<Session, Type, Type> =
            staged.lower(&session).unwrap().compile(&session).unwrap();
        assert_eq!(compiled.program().output_types(), std::slice::from_ref(&input_type));

        // The identity over the zero data type has an empty executable signature, so its output is rebuilt from its
        // type alone.
        let input = Array::from_host_buffer(&session, input_type.clone(), mesh, None, []).unwrap();
        let outputs = session.execute(compiled.program(), vec![Value::Array(input)]).unwrap();
        assert_eq!(outputs.len(), 1);
        let output = program_array(&outputs[0]);
        assert_eq!(output.r#type().as_ref(), &input_type);
        assert!(output.addressable_shards().next().unwrap().buffer().is_none());
    }

    #[test]
    fn test_session_execute_waits_for_reference_transactions() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let program = reference_add_update_program(replicated_scalar_type(&mesh, DataType::F32), false);
        let lowered = session.lower_program(&program, 1, &CompilationOptions::new(mesh.clone())).unwrap();
        let compiled = session.compile_program(&lowered).unwrap();
        let holder = ArrayReference::new(f32_scalar(&session, &mesh, 1.0));
        let update = f32_scalar(&session, &mesh, 2.0);

        // A call of a program that binds references returns only after its whole reference transaction completes,
        // and it reports a failure of that transaction. The transaction joins a gate that reports when the call
        // starts waiting for it. The injection applies to the current thread, so the thread that calls `execute`
        // injects the gate, and the test receives its result with a bounded wait.
        let execute_on_thread = |gate: &ControlledReferenceCompletion| {
            let (gate, session, compiled) = (gate.clone(), session.clone(), compiled.clone());
            let reference = Value::Reference(Reference::new(holder.clone(), session.clone()));
            let inputs = vec![reference, Value::Array(update.clone())];
            let (finished, result) = mpsc::channel();
            std::thread::spawn(move || {
                inject_stateful_completion(ReferenceCompletion::new(gate));
                finished.send(session.execute(&compiled, inputs)).unwrap();
            });
            result
        };

        let (await_started, await_observed) = mpsc::channel();
        let completion = ControlledReferenceCompletion::with_await_notification("execution", await_started);
        let result = execute_on_thread(&completion);
        assert_eq!(await_observed.recv_timeout(Duration::from_secs(5)), Ok("execution"));
        assert!(matches!(result.try_recv(), Err(mpsc::TryRecvError::Empty)));
        completion.complete(Ok(()));
        assert!(matches!(result.recv_timeout(Duration::from_secs(5)), Ok(Ok(outputs)) if outputs.is_empty()));
        assert_eq!(read_first_shard::<f32>(client, &holder.read().unwrap()), vec![3.0]);

        let completion = ControlledReferenceCompletion::new();
        let result = execute_on_thread(&completion);
        completion.complete(Err(Arc::from("transaction failed")));
        assert!(matches!(
            result.recv_timeout(Duration::from_secs(5)),
            Ok(Err(Error::Execution(ExecutionError::AsynchronousFailure { reason })))
                if &*reason == "transaction failed",
        ));
    }

    #[test]
    fn test_session_execute_rejects_input_counts() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let input = f32_vector(&session, &mesh, &[1.0, 2.0, 3.0]);
        let compiled = compile_doubling_function(&session, input.r#type().into_owned(), CompilationOptions::new(mesh));
        assert_eq!(
            session.execute(compiled.program(), vec![Value::Array(input.clone()), Value::Array(input)]).err(),
            Some(Error::from(ProgramError::InvalidInputCount { expected: 1, actual: 2 })),
        );
        assert_eq!(
            session.execute(compiled.program(), Vec::new()).err(),
            Some(Error::from(ProgramError::InvalidInputCount { expected: 1, actual: 0 })),
        );
    }

    #[test]
    fn test_session_execute_rejects_input_types() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let input = f32_vector(&session, &mesh, &[1.0, 2.0, 3.0]);
        let compiled =
            compile_doubling_function(&session, input.r#type().into_owned(), CompilationOptions::new(mesh.clone()));
        let declared_type = &compiled.program().invocation().logical_input_types()[0];
        let longer = f32_vector(&session, &mesh, &[1.0, 2.0, 3.0, 4.0]);
        let longer_type = longer.r#type().into_owned();
        assert_eq!(
            session.execute(compiled.program(), vec![Value::Array(longer)]).err(),
            Some(Error::from(ProgramError::InvalidArgument {
                message: format!("runtime input type `{longer_type}` does not refine declared type `{declared_type}`"),
            })),
        );
    }

    #[test]
    fn test_session_execute_async_with_profiler() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let program = reference_add_update_program(replicated_scalar_type(&mesh, DataType::F32), true);
        let lowered = session.lower_program(&program, 1, &CompilationOptions::new(mesh.clone())).unwrap();
        let compiled = session.compile_program(&lowered).unwrap();
        let holder = ArrayReference::new(f32_scalar(&session, &mesh, 1.0));
        let reference = Value::Reference(Reference::new(holder.clone(), session.clone()));
        let update = Value::Array(f32_scalar(&session, &mesh, 2.0));

        // The reference transaction starts the profiler once its inputs are ready, runs `after_submission` once, and
        // returns the state of the profiler together with the execution.
        let (starts, submissions) = (Cell::new(0), Cell::new(0));
        let start_profiler = |_: &Session| {
            starts.set(starts.get() + 1);
            Some(7u32)
        };
        let count_submission = || submissions.set(submissions.get() + 1);
        let (execution, profiler_state) = session.execute_async_with_profiler(
            &compiled,
            vec![reference, update],
            Some(start_profiler),
            count_submission,
        );
        assert_eq!((profiler_state, starts.get(), submissions.get()), (Some(7), 1, 1));
        let outputs = execution.r#await().unwrap();
        assert_eq!(outputs.len(), 1);
        assert_eq!(read_first_shard::<f32>(client, program_array(&outputs[0])), vec![3.0]);
        assert_eq!(read_first_shard::<f32>(client, &holder.read().unwrap()), vec![3.0]);
    }

    #[test]
    fn test_session_execute_async_with_profiler_skips_profiler_for_failed_inputs() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let program = reference_add_update_program(replicated_scalar_type(&mesh, DataType::F32), true);
        let lowered = session.lower_program(&program, 1, &CompilationOptions::new(mesh.clone())).unwrap();
        let compiled = session.compile_program(&lowered).unwrap();
        let holder = ArrayReference::new(f32_scalar(&session, &mesh, 1.0));
        let reference = Value::Reference(Reference::new(holder.clone(), session.clone()));

        // An update whose producer failed starts no profiler. The holder can still be locked, so the transaction is
        // submitted and reports the failure through its completion and the poisoned state of the reference.
        let (producer, promise) = client.event(()).unwrap();
        promise.set(Some(PjrtError::aborted("producer failed"))).unwrap();
        let update = f32_scalar(&session, &mesh, 2.0).with_execution_fence(ExecutionFence::new(vec![producer]));
        let (starts, submissions) = (Cell::new(0), Cell::new(0));
        let start_profiler = |_: &Session| {
            starts.set(starts.get() + 1);
            Some(7u32)
        };
        let count_submission = || submissions.set(submissions.get() + 1);
        let (execution, profiler_state) = session.execute_async_with_profiler(
            &compiled,
            vec![reference, Value::Array(update)],
            Some(start_profiler),
            count_submission,
        );
        assert_eq!((profiler_state, starts.get(), submissions.get()), (None, 0, 1));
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
    fn test_session_execute_async() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let program = reference_add_update_program(replicated_scalar_type(&mesh, DataType::F32), true);
        let lowered = session.lower_program(&program, 1, &CompilationOptions::new(mesh.clone())).unwrap();
        let compiled = session.compile_program(&lowered).unwrap();
        let bytes = compiled.serialize().unwrap().unwrap();
        let restored = session.restore_compiled_program(&lowered, &bytes).unwrap().unwrap();

        for program in [&compiled, &restored] {
            let holder = ArrayReference::new(f32_scalar(&session, &mesh, 1.0));
            let reference = Value::Reference(Reference::new(holder.clone(), session.clone()));
            let update = Value::Array(f32_scalar(&session, &mesh, 2.0));

            // Kind checks use the stored binding positions, including captures, before acquiring mutable state.
            let message = format!(
                "runtime input type `{}` does not match declared type `{}`",
                update.r#type(),
                reference.r#type(),
            );
            assert_eq!(
                session.execute_async(program, vec![update.clone(), update.clone()]).r#await().err(),
                Some(Error::from(ProgramError::InvalidArgument { message })),
            );
            let message = format!(
                "runtime input type `{}` does not match declared type `{}`",
                reference.r#type(),
                update.r#type(),
            );
            assert_eq!(
                session.execute_async(program, vec![reference.clone(), reference.clone()]).r#await().err(),
                Some(Error::from(ProgramError::InvalidArgument { message })),
            );
            assert_eq!(
                session.execute_async(program, Vec::new()).r#await().err(),
                Some(Error::from(ProgramError::InvalidInputCount { expected: 2, actual: 0 })),
            );
            assert_eq!(read_first_shard::<f32>(client, &holder.read().unwrap()), vec![1.0]);

            // Inputs of the stored kinds update the holder, and the program reads the updated value, also through the
            // restored executable.
            let outputs = session.execute_async(program, vec![reference, update]).r#await().unwrap();
            assert_eq!(read_first_shard::<f32>(client, program_array(&outputs[0])), vec![3.0]);
            assert_eq!(read_first_shard::<f32>(client, &holder.read().unwrap()), vec![3.0]);
        }
    }

    #[test]
    fn test_session_execute_async_preserves_completion_on_output_errors() {
        let client = execution_client();
        let session = Session::builder().client(client).build().unwrap();
        let mesh = session.device_mesh_for(&[], None).unwrap();
        let input = f32_scalar(&session, &mesh, 1.0);
        let compiled = compile_doubling_function(&session, input.r#type().into_owned(), CompilationOptions::new(mesh));

        // A rejected call never takes ownership of its input's pending work.
        let (producer, promise) = client.event(()).unwrap();
        let pending = input.clone().with_execution_fence(ExecutionFence::new(vec![producer]));
        let (submitting_session, program) = (session.clone(), compiled.program().clone());
        let rejected = submit_on_thread(move || {
            inject_execution_failure(ExecutionFailureInjection::BeforeSubmission);
            submitting_session.execute_async(&program, vec![Value::Array(pending)])
        });
        let ready = rejected.is_ready();
        promise.set(None).unwrap();
        assert_eq!(ready, Ok(true));
        assert!(matches!(
            rejected.r#await(),
            Err(Error::Pjrt(PjrtError::Internal { message, .. }))
                if message == "injected failure before execution submission",
        ));

        // An accepted call can fail even before the executable buffers have been grouped by output.
        let (producer, promise) = client.event(()).unwrap();
        let pending = input.clone().with_execution_fence(ExecutionFence::new(vec![producer]));
        let (submitting_session, program) = (session.clone(), compiled.program().clone());
        let submitted = submit_on_thread(move || {
            inject_execution_failure(ExecutionFailureInjection::AfterHandoff);
            submitting_session.execute_async(&program, vec![Value::Array(pending)])
        });
        let ready = submitted.is_ready();
        promise.set(None).unwrap();
        assert_eq!(ready, Ok(false));
        assert!(matches!(
            submitted.r#await(),
            Err(Error::Pjrt(PjrtError::Internal { message, .. }))
                if message == "injected failure after execution handoff",
        ));

        // A failure on one device cannot make the call terminal while another is pending. Once both finish,
        // the producer failure takes precedence over the public reconstruction failure.
        let (first, first_promise) = client.event(()).unwrap();
        let (second, second_promise) = client.event(()).unwrap();
        let pending = input.with_execution_fence(ExecutionFence::new(vec![first, second]));
        let submitted = submit_on_thread(move || {
            inject_execution_failure(ExecutionFailureInjection::BeforePublicReconstruction);
            session.execute_async(compiled.program(), vec![Value::Array(pending)])
        });
        first_promise.set(Some(PjrtError::aborted("producer failed"))).unwrap();
        let ready = submitted.is_ready();
        second_promise.set(None).unwrap();
        assert_eq!(ready, Ok(false));
        assert!(matches!(
            submitted.r#await(),
            Err(Error::Execution(ExecutionError::AsynchronousFailure { reason })) if &*reason == "producer failed",
        ));
    }

    #[test]
    fn test_session_execute_async_without_references_or_outputs() {
        let client = execution_client();
        let session = Session::builder().client(client).build().unwrap();
        let mesh = session.device_mesh_for(&[], None).unwrap();
        let input = f32_scalar(&session, &mesh, 1.0);
        let compiled = compile::<ArrayType, (), _>(
            |_| (),
            input.r#type().into_owned(),
            &session,
            CompilationOptions::new(mesh).with_keep_unused(true),
        )
        .unwrap()
        .into_executable();

        // Even without outputs to reconstruct, a failure after handoff retains the pending input's fence.
        let (producer, promise) = client.event(()).unwrap();
        let pending = input.clone().with_execution_fence(ExecutionFence::new(vec![producer]));
        let (submitting_session, program) = (session.clone(), compiled.compiled_program().clone());
        let submitted = submit_on_thread(move || {
            inject_execution_failure(ExecutionFailureInjection::AfterHandoff);
            submitting_session.execute_async(&program, vec![Value::Array(pending)])
        });
        let ready = submitted.is_ready();
        promise.set(None).unwrap();
        assert_eq!(ready, Ok(false));
        assert!(matches!(
            submitted.r#await(),
            Err(Error::Pjrt(PjrtError::Internal { message, .. }))
                if message == "injected failure after execution handoff",
        ));

        // The executable retains the input so its producer's fence reaches the call even though it returns nothing.
        // Fail the producer after receiving the handle to distinguish submission from completion.
        let (producer, promise) = client.event(()).unwrap();
        let input = Value::Array(input.with_execution_fence(ExecutionFence::new(vec![producer])));
        let execution = submit_on_thread(move || session.execute_async(compiled.compiled_program(), vec![input]));
        promise.set(Some(PjrtError::aborted("producer failed"))).unwrap();
        assert!(matches!(
            execution.r#await(),
            Err(Error::Execution(ExecutionError::AsynchronousFailure { reason })) if &*reason == "producer failed",
        ));
    }

    #[test]
    fn test_session_execute_async_carries_failures_of_input_producers() {
        let client = cpu_client(2);
        let mesh = two_device_mesh(client, MeshAxisType::Auto);
        let session = Session::builder().client(client).build().unwrap();
        let program = reference_add_update_program(replicated_scalar_type(&mesh, DataType::F32), true);
        let lowered = session.lower_program(&program, 1, &CompilationOptions::new(mesh.clone())).unwrap();
        let compiled = session.compile_program(&lowered).unwrap();
        let holder = ArrayReference::new(f32_scalar(&session, &mesh, 1.0));
        let reference = Value::Reference(Reference::new(holder.clone(), session.clone()));

        // The producer of the update fails only after the call returns. A call of a program that binds references
        // reports it through the completion of the call and the state of its references.
        let (producer, producer_promise) = client.event(()).unwrap();
        let update = f32_scalar(&session, &mesh, 2.0).with_execution_fence(ExecutionFence::new(vec![producer]));
        let submitting_session = session.clone();
        let execution = submit_on_thread(move || {
            submitting_session.execute_async(&compiled, vec![reference, Value::Array(update)])
        });
        producer_promise.set(Some(PjrtError::aborted("producer failed"))).unwrap();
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
    fn test_session_execute_async_rejects_input_types() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let program = reference_add_update_program(replicated_scalar_type(&mesh, DataType::F32), false);
        let lowered = session.lower_program(&program, 1, &CompilationOptions::new(mesh.clone())).unwrap();
        let compiled = session.compile_program(&lowered).unwrap();
        let declared_state_type = &compiled.invocation().logical_input_types()[0];
        let declared_update_type = &compiled.invocation().logical_input_types()[1];
        let f64_type = replicated_scalar_type(&mesh, DataType::F64);

        // A reference whose referent does not refine the declared state type is rejected before any holder is locked.
        let wrong_holder = ArrayReference::new(
            Array::from_host_buffer(&session, f64_type.clone(), mesh.clone(), None, 1.0f64.to_ne_bytes().as_slice())
                .unwrap(),
        );
        let wrong_state_type = wrong_holder.read().unwrap().r#type().into_owned();
        assert_eq!(
            session
                .execute_async(
                    &compiled,
                    vec![
                        Value::Reference(Reference::new(wrong_holder.clone(), session.clone())),
                        Value::Array(f32_scalar(&session, &mesh, 2.0)),
                    ],
                )
                .r#await()
                .err(),
            Some(Error::from(ProgramError::InvalidArgument {
                message: format!(
                    "runtime input type `{wrong_state_type}` does not refine declared type `{declared_state_type}`",
                ),
            })),
        );
        assert_eq!(read_first_shard::<f64>(client, &wrong_holder.read().unwrap()), vec![1.0]);

        // An array input that does not refine its declared type is rejected the same way and leaves the holder
        // unchanged.
        let holder = ArrayReference::new(f32_scalar(&session, &mesh, 1.0));
        let wrong_update =
            Array::from_host_buffer(&session, f64_type, mesh.clone(), None, 2.0f64.to_ne_bytes().as_slice()).unwrap();
        let wrong_update_type = wrong_update.r#type().into_owned();
        assert_eq!(
            session
                .execute_async(
                    &compiled,
                    vec![Value::Reference(Reference::new(holder.clone(), session.clone())), Value::Array(wrong_update)],
                )
                .r#await()
                .err(),
            Some(Error::from(ProgramError::InvalidArgument {
                message: format!(
                    "runtime input type `{wrong_update_type}` does not refine declared type `{declared_update_type}`",
                ),
            })),
        );
        assert_eq!(read_first_shard::<f32>(client, &holder.read().unwrap()), vec![1.0]);
    }

    #[test]
    fn test_session_execute_async_rejects_inputs_that_alias_captures() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let array_type = replicated_scalar_type(&mesh, DataType::F32);
        let reference_type = Type::Reference(ReferenceType::new(array_type.clone()));
        let reference = ArrayReference::new(f32_scalar(&session, &mesh, 1.0));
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
        assert!(matches!(
            compiled.execute(
                &session,
                Value::Reference(Reference::new(reference.clone(), session.clone())),
            ),
            Err(Error::Core(core_error)) if matches!(
                core_error.as_ref(),
                CoreError::Program(ProgramError::InvalidArgument { message })
                    if *message == "capture 0 and input 0 bind the same reference allocation",
            ),
        ));
        assert_eq!(read_first_shard::<f32>(client, &reference.read().unwrap()), vec![1.0]);
    }

    #[test]
    fn test_session_execute_async_rejects_inputs_that_alias_each_other() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let array_type = replicated_scalar_type(&mesh, DataType::F32);
        let reference_type = Type::Reference(ReferenceType::new(array_type.clone()));
        let compiled = compile_statefully::<(Type, Type, Type), Type, _>(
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
        let holder = ArrayReference::new(f32_scalar(&session, &mesh, 1.0));

        // Two public inputs that bind one holder are rejected before any holder is locked. The call runs on a detached
        // thread, so that a regression that locks the holder twice fails the test instead of hanging it.
        let inputs = (
            Value::Reference(Reference::new(holder.clone(), session.clone())),
            Value::Reference(Reference::new(holder.clone(), session.clone())),
            Value::Array(f32_scalar(&session, &mesh, 3.0)),
        );
        let submitting_session = session.clone();
        let result = submit_on_thread(move || compiled.execute(&submitting_session, inputs));
        assert!(matches!(
            result,
            Err(Error::Core(core_error)) if matches!(
                core_error.as_ref(),
                CoreError::Program(ProgramError::InvalidArgument { message })
                    if *message == "input 1 and input 0 bind the same reference allocation",
            ),
        ));
        assert_eq!(read_first_shard::<f32>(client, &holder.read().unwrap()), vec![1.0]);
    }

    #[test]
    fn test_session_execute_async_rejects_holders_that_do_not_refine_the_effective_state_type() {
        let client = execution_client();
        // Types record placement over explicit mesh axes only, so the alternate static sharding uses an explicit axis.
        let device = Device::from_pjrt(&client.addressable_devices().unwrap()[0]).unwrap();
        let mesh = DeviceMesh::new(
            LogicalMesh::new(vec![MeshAxis::new("x", 1, MeshAxisType::Explicit).unwrap()]).unwrap(),
            vec![device],
        )
        .unwrap();
        let session = Session::builder().client(client).build().unwrap();
        let replicated_type = replicated_vector_type(&mesh, 2);
        let alternate_type = ArrayType::new_static(DataType::F32, [2])
            .with_sharding(Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap())
            .unwrap();

        // A function compiled for the sharding of the holder reads it.
        let sharded = compile_statefully::<Type, Type, _>(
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
        let output = sharded
            .execute(&session, Value::Reference(Reference::new(reference.clone(), session.clone())))
            .unwrap();
        assert_eq!(read_first_shard::<f32>(client, program_array(&output)), vec![1.0, 2.0]);

        // A function compiled for the replicated sharding rejects the same holder, whose type does not refine its state
        // type, and leaves the holder unchanged.
        let compiled = compile_statefully::<(Type, Type), Type, _>(
            |(reference, update)| {
                reference.add_update(&update)?;
                reference.read().map_err(Into::into)
            },
            (Type::Reference(ReferenceType::new(replicated_type.clone())), Type::Array(replicated_type.clone())),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let update = f32_vector(&session, &mesh, &[3.0, 4.0]);
        assert!(matches!(
            compiled.execute(
                &session,
                (Value::Reference(Reference::new(reference.clone(), session.clone())), Value::Array(update)),
            ),
            Err(Error::Core(core_error)) if matches!(
                core_error.as_ref(),
                CoreError::Program(ProgramError::InvalidArgument { message })
                    if *message == format!(
                        "external state input 0 reference type `{alternate_type}` does not refine effective \
                         compiled state type `{replicated_type}`",
                    ),
            ),
        ));
        assert_eq!(read_first_shard::<f32>(client, &reference.read().unwrap()), vec![1.0, 2.0]);
    }

    #[test]
    fn test_session_execute_async_requires_exact_state_types_for_mutated_holders() {
        let client = execution_client();
        let session = Session::builder().client(client).build().unwrap();
        let mesh = session.device_mesh_for(&[], None).unwrap();
        let declared = replicated_vector_type(&mesh, 2);
        let reference_type = Type::Reference(ReferenceType::new(declared.clone()));
        let compiled = compile_statefully::<(Type, Type), (), _>(
            |(target, source)| target.add_update(&source.read()?).map_err(Into::into),
            (reference_type.clone(), reference_type),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let plain = ArrayReference::new(f32_vector(&session, &mesh, &[1.0, 2.0]));
        let concrete = declared.clone().with_layout(Layout::Tiled(TiledLayout::new(vec![0], vec![])));
        let placed = ArrayReference::new(
            Array::from_host_buffer(&session, concrete.clone(), mesh, None, values_to_bytes(&[3f32, 4.0])).unwrap(),
        );
        let plain_input = Value::Reference(Reference::new(plain.clone(), session.clone()));
        let placed_input = Value::Reference(Reference::new(placed.clone(), session.clone()));

        // A concrete layout refines the read-only input. The same layout on the mutation target requires a
        // replacement of that exact type, which this executable cannot return.
        assert_eq!(compiled.execute(&session, (plain_input.clone(), placed_input.clone())), Ok(()));
        assert!(matches!(
            compiled.execute(&session, (placed_input, plain_input)),
            Err(Error::Core(error)) if matches!(
                error.as_ref(),
                CoreError::Program(ProgramError::InvalidArgument { message })
                    if *message == format!(
                        "mutated external state input 0 requires reference type `{declared}` for its replacement, \
                         but got `{concrete}`",
                    ),
            ),
        ));
        assert_eq!(read_first_shard::<f32>(client, &plain.read().unwrap()), vec![4.0, 6.0]);
        let value = placed.read().unwrap();
        assert_eq!(value.r#type().as_ref(), &concrete);
        assert_eq!(read_first_shard::<f32>(client, &value), vec![3.0, 4.0]);
    }

    #[test]
    fn test_session_execute_async_rejects_non_root_views() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let scalar_type = replicated_scalar_type(&mesh, DataType::F32);
        let compiled = compile_statefully::<Type, Type, _>(
            |reference| reference.read().map_err(Into::into),
            Type::Reference(ReferenceType::new(scalar_type)),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let root = ArrayReference::new(f32_vector(&session, &mesh, &[4.0, 9.0]));
        let view = root
            .with_transform(ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Static(1) })
            .unwrap();
        assert!(matches!(
            compiled.execute(&session, Value::Reference(Reference::new(view, session.clone()))),
            Err(Error::Core(core_error)) if matches!(
                core_error.as_ref(),
                CoreError::Program(ProgramError::InvalidArgument { message })
                    if *message
                        == "external state input 0 must be a root reference handle that uses its allocation's stored \
                            type identities",
            ),
        ));
        assert_eq!(read_first_shard::<f32>(client, &root.read().unwrap()), vec![4.0, 9.0]);
    }

    #[test]
    fn test_session_execute_async_commits_references_presented_out_of_identity_order() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let array_type = replicated_scalar_type(&mesh, DataType::F32);
        let reference_type = Type::Reference(ReferenceType::new(array_type.clone()));
        let compiled = compile_statefully::<(Type, Type, Type), (Type, Type), _>(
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
        let first = ArrayReference::new(f32_scalar(&session, &mesh, 1.0));
        let second = ArrayReference::new(f32_scalar(&session, &mesh, 10.0));
        let first_is_lower = first.id() < second.id();
        let (lower_reference, higher_reference) = if first_is_lower { (&first, &second) } else { (&second, &first) };
        let update = f32_scalar(&session, &mesh, 2.0);

        // The holders are presented in descending identity order, and each one receives its own final state.
        let (higher_output, lower_output) = compiled
            .execute(
                &session,
                (
                    Value::Reference(Reference::new(higher_reference.clone(), session.clone())),
                    Value::Reference(Reference::new(lower_reference.clone(), session.clone())),
                    Value::Array(update),
                ),
            )
            .unwrap();
        let (first_output, second_output) =
            if first_is_lower { (lower_output, higher_output) } else { (higher_output, lower_output) };
        assert_eq!(read_first_shard::<f32>(client, program_array(&first_output)), vec![3.0]);
        assert_eq!(read_first_shard::<f32>(client, program_array(&second_output)), vec![12.0]);
        assert_eq!(read_first_shard::<f32>(client, &first.read().unwrap()), vec![3.0]);
        assert_eq!(read_first_shard::<f32>(client, &second.read().unwrap()), vec![12.0]);
    }

    #[test]
    fn test_session_execute_async_completes_overlapping_calls_on_shared_holders() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let array_type = replicated_scalar_type(&mesh, DataType::F32);
        let reference_type = Type::Reference(ReferenceType::new(array_type.clone()));
        let compiled = compile_statefully::<(Type, Type, Type), (), _>(
            |(first, second, update)| {
                first.add_update(&update)?;
                second.add_update(&update).map_err(Into::into)
            },
            (reference_type.clone(), reference_type, Type::Array(array_type.clone())),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let first = ArrayReference::new(f32_scalar(&session, &mesh, 1.0));
        let second = ArrayReference::new(f32_scalar(&session, &mesh, 10.0));

        // Two overlapping calls that present the same holders in opposite input orders both complete, and both updates
        // land. The calls run on detached threads and their results are received with bounded waits, so that a
        // deadlock fails the test instead of hanging it. The test cannot prove the order in which a call locks the
        // holders, because a wrong order deadlocks only when the two calls interleave between two lock acquisitions.
        let compiled = Arc::new(compiled);
        let start = Arc::new(Barrier::new(3));
        let (finished, results) = mpsc::channel();
        for (left, right) in [(first.clone(), second.clone()), (second.clone(), first.clone())] {
            let (compiled, session) = (Arc::clone(&compiled), session.clone());
            let (start, finished) = (Arc::clone(&start), finished.clone());
            let update = f32_scalar(&session, &mesh, 2.0);
            std::thread::spawn(move || {
                start.wait();
                let inputs = (
                    Value::Reference(Reference::new(left, session.clone())),
                    Value::Reference(Reference::new(right, session.clone())),
                    Value::Array(update),
                );
                finished.send(compiled.execute(&session, inputs)).unwrap();
            });
        }
        drop(finished);
        start.wait();
        for _ in 0..2 {
            assert_eq!(results.recv_timeout(Duration::from_secs(10)), Ok(Ok(())));
        }
        assert_eq!(read_first_shard::<f32>(client, &first.read().unwrap()), vec![5.0]);
        assert_eq!(read_first_shard::<f32>(client, &second.read().unwrap()), vec![14.0]);
    }

    #[test]
    fn test_session_execute_async_rejects_frozen_holders() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let array_type = replicated_scalar_type(&mesh, DataType::F32);
        let reference_type = Type::Reference(ReferenceType::new(array_type.clone()));
        let compiled = compile_statefully::<(Type, Type, Type), Type, _>(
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
        let first = ArrayReference::new(f32_scalar(&session, &mesh, 1.0));
        let frozen = ArrayReference::new(f32_scalar(&session, &mesh, 2.0));
        frozen.freeze().unwrap();
        let update = f32_scalar(&session, &mesh, 3.0);

        // Locking the frozen holder fails before anything is submitted, which leaves its peer unchanged and the frozen
        // holder frozen.
        assert!(matches!(
            compiled.execute(
                &session,
                (
                    Value::Reference(Reference::new(first.clone(), session.clone())),
                    Value::Reference(Reference::new(frozen.clone(), session.clone())),
                    Value::Array(update),
                ),
            ),
            Err(Error::Core(core_error)) if matches!(
                core_error.as_ref(),
                CoreError::Reference(ReferenceError::Frozen),
            ),
        ));
        assert_eq!(read_first_shard::<f32>(client, &first.read().unwrap()), vec![1.0]);
        assert_eq!(frozen.read().unwrap_err().downcast_custom::<ReferenceError>(), Some(&ReferenceError::Frozen));
    }

    #[test]
    fn test_session_execute_async_rejects_holders_on_reordered_meshes() {
        let client = cpu_client(2);
        // Types record placement over explicit mesh axes only, so the statically sharded state uses an explicit axis.
        let mesh = two_device_mesh(client, MeshAxisType::Explicit);
        let session = Session::builder().client(client).build().unwrap();
        let sharding = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let array_type = ArrayType::new_static(DataType::F32, [4]).with_sharding(sharding).unwrap();
        let compiled = compile_statefully::<(Type, Type), Type, _>(
            |(reference, update)| {
                reference.add_update(&update)?;
                reference.read().map_err(Into::into)
            },
            (Type::Reference(ReferenceType::new(array_type.clone())), Type::Array(array_type.clone())),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();

        // A holder whose type refines the state type but whose mesh orders the devices differently is rejected when
        // its snapshot is taken, and keeps its value.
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
            compiled.execute(
                &session,
                (
                    Value::Reference(Reference::new(reversed_reference.clone(), session.clone())),
                    Value::Array(update),
                ),
            ),
            Err(Error::Core(core_error)) if matches!(
                core_error.as_ref(),
                CoreError::Program(ProgramError::InvalidArgument { message })
                    if *message == "external state input 0 reference mesh does not match the compiled device mesh",
            ),
        ));
        assert_eq!(read_sharded_f32_array(&reversed_reference.read().unwrap()), vec![1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn test_session_execute_async_withholds_effects_from_failed_reference_updates() {
        let client = execution_client();
        let (session, prints) = session_with_print_capture(client).unwrap();
        let mesh = session.device_mesh_for(&[], None).unwrap();
        let array_type = replicated_scalar_type(&mesh, DataType::F32);
        let reference_type = Type::Reference(ReferenceType::new(array_type.clone()));
        let mutate = compile_statefully::<(Type, Type), (), _>(
            |(reference, update)| reference.add_update(&update).map_err(Into::into),
            (reference_type.clone(), Type::Array(array_type)),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let print = compile_statefully::<Type, Type, _>(
            |reference| reference.read()?.print("state").map_err(Into::into),
            reference_type,
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let holder = ArrayReference::new(f32_scalar(&session, &mesh, 1.0));
        let reference = Value::Reference(Reference::new(holder.clone(), session.clone()));

        // The update produces a healthy array, but its reference transaction has an independent failed dependency.
        // The next call must observe that failure before it prints the array.
        let dependency = ControlledReferenceCompletion::new();
        inject_stateful_completion(ReferenceCompletion::new(dependency.clone()));
        let update =
            mutate.execute_async(&session, (reference.clone(), Value::Array(f32_scalar(&session, &mesh, 2.0))));
        let reason = Arc::<str>::from("reference update failed");
        dependency.complete(Err(Arc::clone(&reason)));
        let failure = Error::Execution(ExecutionError::AsynchronousFailure { reason: Arc::clone(&reason) });
        assert_eq!(print.execute(&session, reference), Err(failure.clone()));
        assert_eq!(update.r#await(), Err(failure));
        assert_eq!(
            session.effects_barrier(),
            Err(Error::from(SessionError::EffectSubmissionFailures { failures: vec![(0, reason)] })),
        );
        assert_eq!(prints.take_lines(), Vec::<String>::new());
        assert_eq!(
            holder.read().unwrap_err().downcast_custom::<ReferenceError>(),
            Some(&ReferenceError::ExecutionPoisoned { reason: "reference update failed".to_string() }),
        );
    }

    #[test]
    fn test_session_execute_async_rechecks_the_holder_after_waiting_for_an_input_fence() {
        let client = execution_client();
        let (session, prints) = session_with_print_capture(client).unwrap();
        let mesh = session.device_mesh_for(&[], None).unwrap();
        let array_type = replicated_scalar_type(&mesh, DataType::F32);
        let compiled = compile_statefully::<(Type, Type), Type, _>(
            |(reference, update)| {
                reference.add_update(&update)?;
                reference.read()?.print("state").map_err(Into::into)
            },
            (Type::Reference(ReferenceType::new(array_type.clone())), Type::Array(array_type)),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let state = f32_scalar(&session, &mesh, 1.0);
        let holder = ArrayReference::new(state.clone());
        let (started, observed) = mpsc::channel();
        let predecessor = ControlledReferenceCompletion::with_await_notification("snapshot", started);
        let ReferenceReplacementPreparation::Prepared(replacement) =
            holder.lock_storage().unwrap().prepare_replacement().unwrap()
        else {
            panic!("a new holder has no read leases");
        };
        drop(replacement.begin(ReferenceCompletion::new(predecessor.clone())).validate(state).unwrap().commit());

        // The predecessor signals once the invocation has observed the old value. Even after that predecessor
        // completes, the separate array input keeps submission pending until its producer releases the fence.
        let (event, promise) = client.event(()).unwrap();
        let update = f32_scalar(&session, &mesh, 2.0).with_execution_fence(ExecutionFence::new(vec![event]));
        let new_state = f32_scalar(&session, &mesh, 10.0);
        let work_before = session_work_snapshot(&session);
        let (finished, result) = mpsc::channel();
        let submitting_session = session.clone();
        let reference = Value::Reference(Reference::new(holder.clone(), session.clone()));
        std::thread::spawn(move || {
            let output = compiled.execute(&submitting_session, (reference, Value::Array(update)));
            finished.send(output).unwrap();
        });
        let observed = observed.recv_timeout(Duration::from_secs(5));
        let work_during = session_work_snapshot(&session);
        // An ordered successor reserved during the first attempt must receive the token from this invocation.
        let successor = session.reserve_effects(Some(&[mesh.devices()[0].id()])).unwrap();
        let (tokens, predecessor_tokens) = mpsc::channel();
        std::thread::spawn(move || {
            let result = successor.wait_for_predecessor_tokens().map(|tokens| tokens.map(|tokens| tokens.len()));
            tokens.send(result).unwrap();
        });
        predecessor.complete(Ok(()));

        // The writer must finish before the producer of the array input can proceed. Release the producer even if
        // the writer blocks, so a regression cannot leave the two workers waiting for one another.
        let (written, write_result) = mpsc::channel();
        let writer = holder.clone();
        std::thread::spawn(move || {
            written.send(writer.write(new_state)).unwrap();
        });
        let write_result = write_result.recv_timeout(Duration::from_secs(5));
        promise.set(None).unwrap();
        let result = result.recv_timeout(Duration::from_secs(5));
        assert_eq!(observed, Ok("snapshot"));
        assert_eq!(write_result, Ok(Ok(())));
        let output = result.unwrap().unwrap();
        assert_eq!(predecessor_tokens.recv_timeout(Duration::from_secs(5)), Ok(Ok(Some(1))));
        // A synchronization snapshot taken during the first attempt also covers the retried execution.
        assert_eq!(work_during, work_before + 1);
        assert_eq!(session_work_snapshot(&session), work_during);
        assert_eq!(read_first_shard::<f32>(client, program_array(&output)), vec![12.0]);
        assert_eq!(prints.take_lines(), vec!["state: 12.0"]);
        assert_eq!(read_first_shard::<f32>(client, &holder.read().unwrap()), vec![12.0]);
    }

    #[test]
    fn test_session_execute_async_read_leases_overlap_and_block_mutation() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let array_type = replicated_scalar_type(&mesh, DataType::F32);
        let reference_type = Type::Reference(ReferenceType::new(array_type.clone()));
        let read = compile_statefully::<Type, Type, _>(
            |reference| reference.read().map_err(Into::into),
            reference_type.clone(),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let mutate = compile_statefully::<(Type, Type), (), _>(
            |(reference, update)| reference.add_update(&update).map_err(Into::into),
            (reference_type, Type::Array(array_type.clone())),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let reference = ArrayReference::new(f32_scalar(&session, &mesh, 1.0));
        // Both gates report into one labeled channel, so the assertions below pin which read lease the mutation
        // blocks on first instead of silently depending on the order the transaction awaits its leases.
        let (await_started, await_observed) = mpsc::channel();
        let first_gate = ControlledReferenceCompletion::with_await_notification("first read", await_started.clone());
        inject_stateful_completion(ReferenceCompletion::new(first_gate.clone()));
        let first_read =
            read.execute_async(&session, Value::Reference(Reference::new(reference.clone(), session.clone())));
        // The second read starts while the read lease of the first one is still published, without waiting for it.
        let second_gate = ControlledReferenceCompletion::with_await_notification("second read", await_started);
        inject_stateful_completion(ReferenceCompletion::new(second_gate.clone()));
        let second_read =
            read.execute_async(&session, Value::Reference(Reference::new(reference.clone(), session.clone())));

        // A detached worker lets the test report a timeout even if the mutation deadlocks. Release both gates before
        // checking the observations so a failed assertion cannot strand the worker on a test gate.
        let update = f32_scalar(&session, &mesh, 2.0);
        let (mutation_finished, mutation_result) = mpsc::channel();
        let mutation_reference = reference.clone();
        std::thread::spawn(move || {
            let inputs = (Value::Reference(Reference::new(mutation_reference, session.clone())), Value::Array(update));
            mutation_finished.send(mutate.execute(&session, inputs)).unwrap();
        });

        let first_awaited = await_observed.recv_timeout(Duration::from_secs(5));
        let pending_after_first_await = mutation_result.try_recv();
        first_gate.complete(Ok(()));
        let second_awaited = await_observed.recv_timeout(Duration::from_secs(5));
        let pending_after_second_await = mutation_result.try_recv();
        second_gate.complete(Ok(()));
        assert_eq!(first_awaited, Ok("first read"));
        assert_eq!(pending_after_first_await, Err(mpsc::TryRecvError::Empty));
        assert_eq!(second_awaited, Ok("second read"));
        assert_eq!(pending_after_second_await, Err(mpsc::TryRecvError::Empty));
        assert_eq!(mutation_result.recv_timeout(Duration::from_secs(5)), Ok(Ok(())));
        assert_eq!(read_first_shard::<f32>(client, program_array(&first_read.r#await().unwrap())), vec![1.0]);
        assert_eq!(read_first_shard::<f32>(client, program_array(&second_read.r#await().unwrap())), vec![1.0]);
        assert_eq!(read_first_shard::<f32>(client, &reference.read().unwrap()), vec![3.0]);
    }

    #[test]
    fn test_session_execute_async_updates_sharded_holders() {
        let client = cpu_client(2);
        // Types record placement over explicit mesh axes only, so the statically sharded state uses an explicit axis.
        let mesh = two_device_mesh(client, MeshAxisType::Explicit);
        let session = Session::builder().client(client).build().unwrap();
        let sharding = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let array_type = ArrayType::new_static(DataType::F32, [4]).with_sharding(sharding).unwrap();
        let compiled = compile_statefully::<(Type, Type), Type, _>(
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
            array_type,
            mesh,
            None,
            values_to_bytes::<f32>(&[10.0, 20.0, 30.0, 40.0]).as_slice(),
        )
        .unwrap();

        let output = compiled
            .execute(
                &session,
                (Value::Reference(Reference::new(reference.clone(), session.clone())), Value::Array(update)),
            )
            .unwrap();
        let expected = vec![11.0, 22.0, 33.0, 44.0];
        assert_eq!(read_sharded_f32_array(program_array(&output)), expected);
        assert_eq!(read_sharded_f32_array(&reference.read().unwrap()), expected);
    }

    #[test]
    fn test_session_execute_async_keeps_holders_consistent_at_every_failure_boundary() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let array_type = replicated_scalar_type(&mesh, DataType::F32);
        let reference_type = Type::Reference(ReferenceType::new(array_type.clone()));
        let compiled = compile_statefully::<(Type, Type, Type, Type), Type, _>(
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

        // A fully prepared call that fails before PJRT submission leaves every holder ready and unchanged.
        let pre_submission_first = ArrayReference::new(f32_scalar(&session, &mesh, 1.0));
        let pre_submission_second = ArrayReference::new(f32_scalar(&session, &mesh, 10.0));
        let pre_submission_read_only = ArrayReference::new(f32_scalar(&session, &mesh, 20.0));
        let update = f32_scalar(&session, &mesh, 2.0);
        inject_execution_failure(ExecutionFailureInjection::BeforeSubmission);
        assert!(matches!(
            compiled.execute(
                &session,
                (
                    Value::Reference(Reference::new(pre_submission_first.clone(), session.clone())),
                    Value::Reference(Reference::new(pre_submission_second.clone(), session.clone())),
                    Value::Reference(Reference::new(pre_submission_read_only.clone(), session.clone())),
                    Value::Array(update),
                ),
            ),
            Err(Error::Pjrt(PjrtError::Internal { message, .. }))
                if message == "injected failure before execution submission",
        ));
        assert_eq!(read_first_shard::<f32>(client, &pre_submission_first.read().unwrap()), vec![1.0]);
        assert_eq!(read_first_shard::<f32>(client, &pre_submission_second.read().unwrap()), vec![10.0]);
        assert_eq!(read_first_shard::<f32>(client, &pre_submission_read_only.read().unwrap()), vec![20.0]);

        // Once mutable buffers cross the execution handoff, every mutated holder is poisoned together while a
        // read-only peer remains ready.
        let post_handoff_first = ArrayReference::new(f32_scalar(&session, &mesh, 1.0));
        let post_handoff_second = ArrayReference::new(f32_scalar(&session, &mesh, 10.0));
        let post_handoff_read_only = ArrayReference::new(f32_scalar(&session, &mesh, 20.0));
        let update = f32_scalar(&session, &mesh, 2.0);
        inject_execution_failure(ExecutionFailureInjection::AfterHandoff);
        assert!(matches!(
            compiled.execute(
                &session,
                (
                    Value::Reference(Reference::new(post_handoff_first.clone(), session.clone())),
                    Value::Reference(Reference::new(post_handoff_second.clone(), session.clone())),
                    Value::Reference(Reference::new(post_handoff_read_only.clone(), session.clone())),
                    Value::Array(update),
                ),
            ),
            Err(Error::Pjrt(PjrtError::Internal { message, .. }))
                if message == "injected failure after execution handoff",
        ));
        let poisoned =
            ReferenceError::ExecutionPoisoned { reason: "injected failure after execution handoff".to_string() };
        assert_eq!(post_handoff_first.read().unwrap_err().downcast_custom::<ReferenceError>(), Some(&poisoned));
        assert_eq!(post_handoff_second.read().unwrap_err().downcast_custom::<ReferenceError>(), Some(&poisoned));
        assert_eq!(read_first_shard::<f32>(client, &post_handoff_read_only.read().unwrap()), vec![20.0]);

        // Every ordinary error after publication but before the boundary that validates and then commits all holders
        // poisons the complete mutated batch with that exact error. The published read lease on a read-only peer
        // remains valid and releases normally when the submitted execution completes.
        let pre_commit_first = ArrayReference::new(f32_scalar(&session, &mesh, 1.0));
        let pre_commit_second = ArrayReference::new(f32_scalar(&session, &mesh, 10.0));
        let pre_commit_read_only = ArrayReference::new(f32_scalar(&session, &mesh, 20.0));
        let update = f32_scalar(&session, &mesh, 2.0);
        inject_execution_failure(ExecutionFailureInjection::BeforeHiddenReplacementCommit);
        assert!(matches!(
            compiled.execute(
                &session,
                (
                    Value::Reference(Reference::new(pre_commit_first.clone(), session.clone())),
                    Value::Reference(Reference::new(pre_commit_second.clone(), session.clone())),
                    Value::Reference(Reference::new(pre_commit_read_only.clone(), session.clone())),
                    Value::Array(update),
                ),
            ),
            Err(Error::Pjrt(PjrtError::Internal { message, .. }))
                if message == "injected failure before hidden state replacement commit",
        ));
        let poisoned = ReferenceError::ExecutionPoisoned {
            reason: "injected failure before hidden state replacement commit".to_string(),
        };
        assert_eq!(pre_commit_first.read().unwrap_err().downcast_custom::<ReferenceError>(), Some(&poisoned));
        assert_eq!(pre_commit_second.read().unwrap_err().downcast_custom::<ReferenceError>(), Some(&poisoned));
        assert_eq!(read_first_shard::<f32>(client, &pre_commit_read_only.read().unwrap()), vec![20.0]);
        let output = compiled
            .execute(
                &session,
                (
                    Value::Reference(Reference::new(pre_commit_read_only.clone(), session.clone())),
                    Value::Reference(Reference::new(
                        ArrayReference::new(f32_scalar(&session, &mesh, 0.0)),
                        session.clone(),
                    )),
                    Value::Reference(Reference::new(
                        ArrayReference::new(f32_scalar(&session, &mesh, 0.0)),
                        session.clone(),
                    )),
                    Value::Array(f32_scalar(&session, &mesh, 2.0)),
                ),
            )
            .unwrap();
        assert_eq!(read_first_shard::<f32>(client, program_array(&output)), vec![0.0]);
        assert_eq!(read_first_shard::<f32>(client, &pre_commit_read_only.read().unwrap()), vec![22.0]);

        // A failure confined to public reconstruction occurs only after every hidden final state replacement commits.
        let committed_first = ArrayReference::new(f32_scalar(&session, &mesh, 1.0));
        let committed_second = ArrayReference::new(f32_scalar(&session, &mesh, 10.0));
        let committed_read_only = ArrayReference::new(f32_scalar(&session, &mesh, 20.0));
        let update = f32_scalar(&session, &mesh, 2.0);
        inject_execution_failure(ExecutionFailureInjection::BeforePublicReconstruction);
        assert!(matches!(
            compiled.execute(
                &session,
                (
                    Value::Reference(Reference::new(committed_first.clone(), session.clone())),
                    Value::Reference(Reference::new(committed_second.clone(), session.clone())),
                    Value::Reference(Reference::new(committed_read_only.clone(), session.clone())),
                    Value::Array(update),
                ),
            ),
            Err(Error::Pjrt(PjrtError::Internal { message, .. }))
                if message == "injected failure before public output reconstruction",
        ));
        assert_eq!(read_first_shard::<f32>(client, &committed_first.read().unwrap()), vec![3.0]);
        assert_eq!(read_first_shard::<f32>(client, &committed_second.read().unwrap()), vec![12.0]);
        assert_eq!(read_first_shard::<f32>(client, &committed_read_only.read().unwrap()), vec![20.0]);
    }

    #[test]
    fn test_session_execute_async_preserves_reference_completion_on_output_errors() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let program = reference_add_update_program(replicated_scalar_type(&mesh, DataType::F32), true);
        let lowered = session.lower_program(&program, 1, &CompilationOptions::new(mesh.clone())).unwrap();
        let compiled = session.compile_program(&lowered).unwrap();
        let update = Value::Array(f32_scalar(&session, &mesh, 2.0));

        // A missing hidden output poisons the replacement, but the submission still has to complete.
        let holder = ArrayReference::new(f32_scalar(&session, &mesh, 1.0));
        let reference = Value::Reference(Reference::new(holder.clone(), session.clone()));
        let gate = ControlledReferenceCompletion::new();
        inject_stateful_completion(ReferenceCompletion::new(gate.clone()));
        inject_execution_failure(ExecutionFailureInjection::BeforeHiddenReplacementCommit);
        let execution = session.execute_async(&compiled, vec![reference, update.clone()]);
        let ready = execution.is_ready();
        gate.complete(Err(Arc::from("late failure")));
        assert_eq!(ready, Ok(false));
        assert!(matches!(
            execution.r#await(),
            Err(Error::Execution(ExecutionError::AsynchronousFailure { reason })) if &*reason == "late failure",
        ));
        assert_eq!(
            holder.read().unwrap_err().downcast_custom::<ReferenceError>(),
            Some(&ReferenceError::ExecutionPoisoned {
                reason: "injected failure before hidden state replacement commit".to_string(),
            }),
        );

        // A missing public output leaves the replacement pending. Even if the caller drops the handle, reading
        // that holder still waits for the submission and observes a failure that arrives after the drop.
        let holder = ArrayReference::new(f32_scalar(&session, &mesh, 1.0));
        let reference = Value::Reference(Reference::new(holder.clone(), session.clone()));
        let (started, observed) = mpsc::channel();
        let gate = ControlledReferenceCompletion::with_await_notification("holder", started);
        inject_stateful_completion(ReferenceCompletion::new(gate.clone()));
        inject_execution_failure(ExecutionFailureInjection::BeforePublicReconstruction);
        let execution = session.execute_async(&compiled, vec![reference, update]);
        let ready = execution.is_ready();
        drop(execution);
        let (finished, result) = mpsc::channel();
        std::thread::spawn(move || finished.send(holder.read()).unwrap());
        let waiting = observed.recv_timeout(Duration::from_secs(5));
        gate.complete(Err(Arc::from("failed after drop")));
        assert_eq!(ready, Ok(false));
        assert_eq!(waiting, Ok("holder"));
        assert_eq!(
            result
                .recv_timeout(Duration::from_secs(5))
                .unwrap()
                .unwrap_err()
                .downcast_custom::<ReferenceError>(),
            Some(&ReferenceError::ExecutionPoisoned { reason: "failed after drop".to_string() }),
        );
    }

    #[test]
    fn test_session_execute_async_chains_unawaited_mutations_and_preserves_prior_failure() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let array_type = replicated_scalar_type(&mesh, DataType::F32);
        let compiled = compile_statefully::<(Type, Type), (), _>(
            |(reference, update)| reference.add_update(&update).map_err(Into::into),
            (Type::Reference(ReferenceType::new(array_type.clone())), Type::Array(array_type.clone())),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let reference = ArrayReference::new(f32_scalar(&session, &mesh, 1.0));
        let predecessor = ControlledReferenceCompletion::new();
        inject_stateful_completion(ReferenceCompletion::new(predecessor.clone()));
        let first_update = f32_scalar(&session, &mesh, 2.0);
        let first = compiled.execute_async(
            &session,
            (Value::Reference(Reference::new(reference.clone(), session.clone())), Value::Array(first_update)),
        );
        let second_update = f32_scalar(&session, &mesh, 2.0);
        let second = compiled.execute_async(
            &session,
            (Value::Reference(Reference::new(reference.clone(), session.clone())), Value::Array(second_update)),
        );

        predecessor.complete(Err(Arc::from("injected predecessor failure")));
        let failure = Err(Error::Execution(ExecutionError::AsynchronousFailure {
            reason: Arc::from("injected predecessor failure"),
        }));
        assert_eq!(first.r#await(), failure);
        assert_eq!(second.r#await(), failure);
        let error = reference.read().unwrap_err();
        assert_eq!(
            error.downcast_custom::<ReferenceError>(),
            Some(&ReferenceError::ExecutionPoisoned { reason: "injected predecessor failure".to_string() }),
        );
    }

    #[test]
    fn test_session_execute_async_without_public_outputs_awaits_the_reference_transaction() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let array_type = replicated_scalar_type(&mesh, DataType::F32);
        let compiled = compile_statefully::<(Type, Type), (), _>(
            |(reference, update)| reference.add_update(&update).map_err(Into::into),
            (Type::Reference(ReferenceType::new(array_type.clone())), Type::Array(array_type.clone())),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let reference = ArrayReference::new(f32_scalar(&session, &mesh, 1.0));
        let update = f32_scalar(&session, &mesh, 2.0);

        // Awaiting an execution without public outputs waits for the completion of the whole invocation, which joins
        // the gate below. A detached thread awaits the execution, so that a regression fails the bounded waits below
        // instead of hanging the test. The gate reports when that thread starts waiting for it.
        let (await_started, await_observed) = mpsc::channel();
        let completion = ControlledReferenceCompletion::with_await_notification("execution", await_started);
        inject_stateful_completion(ReferenceCompletion::new(completion.clone()));
        let execution = compiled.execute_async(
            &session,
            (Value::Reference(Reference::new(reference.clone(), session.clone())), Value::Array(update)),
        );
        let (execution_finished, execution_result) = mpsc::channel();
        std::thread::spawn(move || execution_finished.send(execution.r#await()).unwrap());
        let awaited = await_observed.recv_timeout(Duration::from_secs(5));
        let pending = execution_result.try_recv();
        completion.complete(Ok(()));
        assert_eq!(awaited, Ok("execution"));
        assert_eq!(pending, Err(mpsc::TryRecvError::Empty));
        assert_eq!(execution_result.recv_timeout(Duration::from_secs(5)), Ok(Ok(())));
        assert_eq!(read_first_shard::<f32>(client, &reference.read().unwrap()), vec![3.0]);
    }

    #[test]
    fn test_session_execute_async_commits_updates_of_dropped_executions() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let array_type = replicated_scalar_type(&mesh, DataType::F32);
        let compiled = compile_statefully::<(Type, Type), (), _>(
            |(reference, update)| reference.add_update(&update).map_err(Into::into),
            (Type::Reference(ReferenceType::new(array_type.clone())), Type::Array(array_type.clone())),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let reference = ArrayReference::new(f32_scalar(&session, &mesh, 1.0));
        let completion = ControlledReferenceCompletion::new();
        inject_stateful_completion(ReferenceCompletion::new(completion.clone()));
        let update = f32_scalar(&session, &mesh, 2.0);
        drop(compiled.execute_async(
            &session,
            (Value::Reference(Reference::new(reference.clone(), session.clone())), Value::Array(update)),
        ));

        completion.complete(Ok(()));
        assert_eq!(read_first_shard::<f32>(client, &reference.read().unwrap()), vec![3.0]);
    }

    #[test]
    fn test_session_prepare_execution_resources() {
        let client = execution_client();
        let mesh = domain_mesh(client, "device", 1);
        let session = Session::builder().client(client).build().unwrap();
        let input = f32_vector(&session, &mesh, &[2.0, 5.0]);
        let source = identity_program(input.r#type().into_owned());
        let lowered = session.lower_program(&source, 0, &CompilationOptions::new(mesh.clone())).unwrap();
        let program = session.compile_program(&lowered).unwrap();

        // A program without runtime requirements needs neither an execution context nor custom options.
        let mut resources = session.prepare_execution_resources(&program).unwrap();
        assert!(std::ptr::eq(resources.client(), client));
        let (context, custom_options, _) = resources.take_for_submission();
        assert!(context.is_none());
        assert!(custom_options.is_empty());

        // A program that carries the validated marker of executables with native kernels on a mesh of this process
        // is prepared and executes. The identity program isolates submission admission from any backend specific
        // kernel compiler or custom call handler.
        let program = with_kernel_execution_marker(&session, &mesh, program);
        session.prepare_execution_resources(&program).unwrap();
        let execution = session.execute_async_using_arrays(&program, vec![input]).unwrap();
        execution.fence().block_until_ready().unwrap();
        assert_eq!(read_first_shard::<f32>(client, &execution.output()[0]), vec![2.0, 5.0]);

        // A session of another client does not own the program.
        let other_session = Session::builder().client(other_cpu_client(1)).build().unwrap();
        assert!(matches!(
            other_session.prepare_execution_resources(&program),
            Err(Error::Execution(ExecutionError::ExecutableClientMismatch)),
        ));
    }

    #[test]
    fn test_session_prepare_execution_resources_rejects_kernel_participants_of_other_processes() {
        let client = execution_client();
        let mesh = domain_mesh(client, "device", 1);
        let session = Session::builder().client(client).build().unwrap();
        let input = f32_vector(&session, &mesh, &[2.0, 5.0]);
        let source = identity_program(input.r#type().into_owned());
        let lowered = session.lower_program(&source, 0, &CompilationOptions::new(mesh.clone())).unwrap();
        let program = session.compile_program(&lowered).unwrap();

        // A mesh whose only device belongs to another process fails the kernel participant check.
        let program = with_kernel_execution_marker(&session, &mesh, program).with_mesh(
            DeviceMesh::new(
                mesh.logical_mesh().clone(),
                vec![Device::new(mesh.devices()[0].id(), client.process_index().unwrap() + 1)],
            )
            .unwrap(),
        );
        let message = "kernel execution requires a mesh with a device of the submitting process";
        assert!(matches!(
            session.prepare_execution_resources(&program),
            Err(Error::KernelCall(KernelCallError::Invalid { message: actual })) if actual == message,
        ));

        // An execution on a mesh of another process is rejected before it reaches resharding, donation, or PJRT
        // execution.
        assert!(matches!(
            session.execute_async_using_arrays(&program, vec![input]),
            Err(Error::KernelCall(KernelCallError::Invalid { message: actual })) if actual == message,
        ));
    }

    #[test]
    fn test_session_prepare_execution_resources_kernels_on_several_processes() {
        let client = execution_client();
        let mesh = domain_mesh(client, "device", 1);
        let session = Session::builder().client(client).build().unwrap();
        let source = identity_program(replicated_scalar_type(&mesh, DataType::F32));
        let lowered = session.lower_program(&source, 0, &CompilationOptions::new(mesh.clone())).unwrap();
        let program = session.compile_program(&lowered).unwrap();
        let program = with_kernel_execution_marker(&session, &mesh, program);

        // Kernels only access the buffers on their own device, so the mesh can have devices of other processes.
        let axis = MeshAxis::new("device", 2, MeshAxisType::Auto).unwrap();
        let remote_device = Device::new(2048, client.process_index().unwrap() + 1);
        let devices = vec![mesh.devices()[0], remote_device];
        let shared_mesh = DeviceMesh::new(LogicalMesh::new(vec![axis]).unwrap(), devices).unwrap();
        assert!(session.prepare_execution_resources(&program.clone().with_mesh(shared_mesh.clone())).is_ok());

        // Native peer calls access the buffers of all devices, so this process must be able to address all of them.
        let program = program.with_native_peer_call(true);
        assert!(session.prepare_execution_resources(&program).is_ok());
        let message = "native peer calls require the submitting process to address every mesh device";
        assert!(matches!(
            session.prepare_execution_resources(&program.with_mesh(shared_mesh)),
            Err(Error::KernelCall(KernelCallError::Invalid { message: actual })) if actual == message,
        ));
    }

    #[test]
    fn test_session_prepare_execution_resources_rejects_missing_platform_index() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let staged = stage::<ArrayType, ArrayType, _>(
            |input| input.sin().unwrap(),
            ArrayType::new_static(DataType::F32, [4]),
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let platforms = ["cuda".to_string(), "cpu".to_string()];
        let lowered = session.lower_staged_program(staged.staged_program(), Some(&platforms)).unwrap();
        let compiled = session.compile_program(&lowered).unwrap();

        // The executable of a module lowered for several platforms takes a platform index, which the execution
        // metadata of this program does not hold, because no platform index was selected for it.
        assert_eq!(compiled.invocation().boundary_mapping().platform_index_input_index(), Some(1));
        assert!(matches!(
            session.prepare_execution_resources(&compiled),
            Err(Error::Execution(ExecutionError::MissingPlatformIndex)),
        ));
    }

    #[test]
    fn test_session_prepare_execution_resources_rejects_ordered_io_on_other_processes() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let value = builder.add_input(replicated_scalar_type(&mesh, DataType::F32).into());
        let value = builder
            .add_instruction(PrintOperation::<ArrayType>::new("value"), Vec::new(), vec![value], None)
            .unwrap()[0];
        let program = builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![value], vec![Placeholder], vec![Placeholder])
            .unwrap();
        let lowered = session.lower_program(&program, 0, &CompilationOptions::new(mesh.clone())).unwrap();
        let compiled = session.compile_program(&lowered).unwrap();
        assert!(compiled.invocation().boundary_mapping().has_ordered_io());

        // Ordered I/O runs only on a fully addressable mesh of one process, so a mesh whose only device belongs to
        // another process is rejected.
        let compiled = compiled.with_mesh(
            DeviceMesh::new(
                mesh.logical_mesh().clone(),
                vec![Device::new(mesh.devices()[0].id(), client.process_index().unwrap() + 1)],
            )
            .unwrap(),
        );
        assert!(matches!(
            session.prepare_execution_resources(&compiled),
            Err(Error::Execution(ExecutionError::UnsupportedOrderedIoDeviceAssignment)),
        ));
    }

    #[test]
    fn test_session_prepare_execution_resources_rejects_missing_device_ordered_io() {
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
        let compiled = session.compile_program(&lowered).unwrap();

        // Replicas cannot order a print across the devices, so only prints that are ordered per device may run.
        let size =
            Array::from_host_buffer(&session, size_type, mesh.clone(), None, 3i64.to_ne_bytes().as_slice()).unwrap();
        let value =
            Array::from_host_buffer(&session, value_type, mesh, None, values_to_bytes::<f32>(&[2.0]).as_slice())
                .unwrap();
        assert!(matches!(
            session.prepare_execution_resources(&compiled),
            Err(Error::Execution(ExecutionError::MissingDeviceOrderedIo)),
        ));
        assert!(matches!(
            session.execute_using_arrays(&compiled, vec![size, value]),
            Err(Error::Execution(ExecutionError::MissingDeviceOrderedIo)),
        ));
    }

    #[test]
    fn test_session_prepare_execution() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();

        // A program with one capture and one public input, which enter it as hidden and public inputs.
        let vector_type = replicated_vector_type(&mesh, 2);
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let capture = builder.add_input(vector_type.clone().into());
        let input = builder.add_input(vector_type.into());
        let program = builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![capture, input], vec![Placeholder; 2], vec![Placeholder; 2])
            .unwrap();
        let lowered = session.lower_program(&program, 1, &CompilationOptions::new(mesh.clone())).unwrap();
        let compiled = session.compile_program(&lowered).unwrap();

        // Inputs that already match the executable are passed as they are, in executable order, nothing is donated by
        // default, and the committed public input commits the outputs.
        let capture = f32_vector(&session, &mesh, &[1.0, 2.0]);
        let input = f32_vector(&session, &mesh, &[3.0, 4.0]);
        assert!(input.is_committed());
        let prepared = session.prepare_execution(&compiled, vec![capture.clone(), input.clone()], &[]).unwrap();
        assert_eq!(prepared.executable_inputs, vec![capture, input]);
        assert_eq!(&*prepared.addressable_device_ids, [mesh.devices()[0].id()].as_slice());
        assert_eq!(prepared.executable_donation_flags, vec![false, false]);
        assert!(prepared.output_commitment.committed);
        assert!(!prepared.output_commitment.locally_assigned);

        // Preparation rejects a wrong number of inputs and an input whose shape does not refine its declared type.
        let capture = f32_vector(&session, &mesh, &[1.0, 2.0]);
        assert_eq!(
            session.prepare_execution(&compiled, vec![capture.clone()], &[]).err(),
            Some(Error::from(ProgramError::InvalidInputCount { expected: 2, actual: 1 })),
        );
        let input = f32_vector(&session, &mesh, &[1.0, 2.0, 3.0]);
        assert_eq!(
            session.prepare_execution(&compiled, vec![capture, input], &[]).err(),
            Some(Error::from(ProgramError::Type(TypeError::invalid(
                "dimension 3 does not refine declared dimension 2"
            )))),
        );
    }

    #[test]
    fn test_session_prepare_execution_copies_repeated_inputs_of_native_peer_calls() {
        let client = cpu_client(2);
        let mesh = domain_mesh(client, "x", 2);
        let session = Session::builder().client(client).build().unwrap();
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let inputs = (0..3).map(|_| builder.add_input(replicated_vector_type(&mesh, 2).into())).collect::<Vec<_>>();
        let program = builder
            .build::<Vec<Constant>, Vec<Constant>>(inputs, vec![Placeholder; 3], vec![Placeholder; 3])
            .unwrap();

        let options = CompilationOptions::new(mesh.clone()).with_donation_flags(vec![true; 3]);
        let compiled = session.compile_program(&session.lower_program(&program, 0, &options).unwrap()).unwrap();
        let peers = compiled.clone().with_native_peer_call(true);

        let device_ids = mesh.devices().iter().map(Device::id).collect::<Vec<_>>();
        let buffer = |array: &Array, device: usize| {
            Arc::clone(array.device_shard(device_ids[device]).unwrap().buffer().unwrap())
        };

        let prepare = |program: &CompiledProgram, inputs: [&Array; 3]| {
            let inputs = inputs.into_iter().cloned().collect();
            session.prepare_execution(program, inputs, &[]).unwrap().executable_inputs
        };

        // Counts the distinct buffers of all inputs on both devices.
        let distinct = |inputs: &[Array]| {
            let buffers = inputs.iter().flat_map(|input| [0, 1].map(|device| Arc::as_ptr(&buffer(input, device))));
            buffers.collect::<HashSet<_>>().len()
        };

        // An uncommitted array on one device keeps its buffer there each time that it is placed on both devices.
        // Without a peer call, its inputs share that buffer.
        let r#type = ArrayType::new_static(DataType::F32, [2]);
        let repeated = Array::from_host_buffer(&session, r#type, None, None, values_to_bytes(&[1.0f32, 2.0])).unwrap();
        assert!(!repeated.is_committed());
        let other = f32_vector(&session, &mesh, &[3.0, 4.0]);
        assert_eq!(distinct(&prepare(&compiled, [&other, &repeated, &repeated])), 5);
        let inputs = prepare(&peers, [&other, &repeated, &repeated]);
        assert_eq!(distinct(&inputs), 6);
        assert!(Arc::ptr_eq(&buffer(&inputs[1], 0), &buffer(&repeated, 0)));
        for (input, values) in inputs.iter().zip([[3.0, 4.0], [1.0, 2.0], [1.0, 2.0]]) {
            assert_eq!(read_addressable_f32s(input), [values, values]);
        }

        // An input that repeats a buffer on one device only keeps its other buffer. Equal sharing on all devices is
        // copied as well.
        let another = f32_vector(&session, &mesh, &[5.0, 6.0]);
        let mixed = Array::from_shared_addressable_buffers(
            &session,
            other.r#type().into_owned(),
            mesh.clone(),
            None,
            vec![buffer(&other, 0), buffer(&another, 1)],
        )
        .unwrap();

        let inputs = prepare(&peers, [&other, &mixed, &other]);
        assert_eq!(distinct(&inputs), 6);
        assert!(Arc::ptr_eq(&buffer(&inputs[1], 1), &buffer(&another, 1)));
        for (input, values) in inputs.iter().zip([[[3.0, 4.0]; 2], [[3.0, 4.0], [5.0, 6.0]], [[3.0, 4.0]; 2]]) {
            assert_eq!(read_addressable_f32s(input), values);
        }

        // Inputs without a repeated buffer stay as they are.
        assert_eq!(prepare(&peers, [&other, &another, &other])[..2], [other.clone(), another.clone()]);

        // The copies belong to the call, so it can donate them. The first input still has the buffers of the caller.
        let donated = |inputs: Vec<Array>| {
            let arguments = session.prepare_execution(&peers, inputs, &[]).unwrap().into_arguments().unwrap().0;
            arguments.inputs_by_device()[0].iter().map(|input| input.donatable).collect::<Vec<_>>()
        };

        assert_eq!(donated(vec![other.clone(), other.clone(), another.clone()]), [false, true, false]);

        // If the caller gives up the array, the call can donate its buffers too.
        let last = f32_vector(&session, &mesh, &[7.0, 8.0]);
        assert_eq!(donated(vec![last.clone(), last, another]), [true, true, false]);
    }

    #[test]
    fn test_session_prepare_execution_with_donation_overrides() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();

        // The second input is of the zero data type, so it has no executable input.
        let zero_type = ArrayType::new_static(DataType::Zero, [2]);
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let value = builder.add_input(replicated_vector_type(&mesh, 2).into());
        let zero = builder.add_input(zero_type.clone().into());
        let program = builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![value, zero], vec![Placeholder; 2], vec![Placeholder; 2])
            .unwrap();
        let options = CompilationOptions::new(mesh.clone()).with_donation_flags((true, true));
        let compiled = session.compile_program(&session.lower_program(&program, 0, &options).unwrap()).unwrap();
        assert_eq!(compiled.invocation().boundary_mapping().input_mapping(), &[Some(0), None]);
        assert_eq!(compiled.execution_metadata().default_executable_donation_flags, vec![true]);
        let inputs = || {
            let zero = Array::from_host_buffer(&session, zero_type.clone(), mesh.clone(), None, []).unwrap();
            vec![f32_vector(&session, &mesh, &[1.0, 2.0]), zero]
        };

        // An override turns the default donation of the first input off, an override of the input without an
        // executable input is ignored, and the last override of an input wins.
        let prepared = session.prepare_execution(&compiled, inputs(), &[(0, false), (1, true)]).unwrap();
        assert_eq!(prepared.executable_donation_flags, vec![false]);
        let prepared = session.prepare_execution(&compiled, inputs(), &[(0, false), (0, true)]).unwrap();
        assert_eq!(prepared.executable_donation_flags, vec![true]);

        // An override of an input that the program does not have is rejected.
        assert_eq!(
            session.prepare_execution(&compiled, inputs(), &[(2, true)]).err(),
            Some(Error::from(ProgramError::InvalidArgument {
                message: "donation override input 2 is out of range".to_string(),
            })),
        );
    }

    #[test]
    fn test_session_prepare_execution_commits_outputs_of_committed_inputs() {
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let wide_mesh = two_device_mesh(client, MeshAxisType::Auto);
        // Every output of a function compiled for a named mesh is committed, so the function is compiled for the
        // anonymous mesh of one device, where the commitment of its inputs decides.
        let second_mesh = DeviceMesh::new(LogicalMesh::single_device(), vec![wide_mesh.devices()[1]]).unwrap();
        let scalar_type = replicated_scalar_type(&second_mesh, DataType::F32);
        let staged = stage::<(ArrayType, ArrayType), (ArrayType, ArrayType), _>(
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

        // Preparation commits the outputs when one of the public inputs is committed.
        let commits = |inputs: Vec<Array>| {
            session.prepare_execution(compiled.program(), inputs, &[]).unwrap().output_commitment.committed
        };
        assert!(commits(vec![committed.clone(), uncommitted.clone()]));
        assert!(!commits(vec![committed.clone().with_committed(false), uncommitted.clone()]));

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
    fn test_session_prepare_execution_ignores_the_commitment_of_captures() {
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
            let staged = stage::<ArrayType, ArrayType, _>(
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
        assert_eq!(session.cached_program_count(), 1);
        session.clear_cache();
        assert!(!execute(&committed, &uncommitted));
        assert!(!execute(&uncommitted, &committed));
        assert_eq!(session.cached_program_count(), 1);

        // A function that captures the uncommitted alias twice compiles another executable, whose outputs are
        // uncommitted as well.
        assert!(!execute(&uncommitted, &uncommitted));
        assert_eq!(session.cached_program_count(), 2);
    }

    #[test]
    fn test_session_prepare_execution_admits_inputs_without_executable_inputs() {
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
            let identity = compile::<ArrayType, ArrayType, _>(
                |input: ArrayCompilationTracer| input,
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
            let error = ExecutionError::UnreducedAutoAxisInput {
                position: BoundaryPosition::Input(0),
                axes: vec!["d".to_string()],
            };
            assert_eq!(
                session
                    .prepare_execution(identity.executable().compiled_program(), vec![pending.clone()], &[])
                    .err(),
                Some(Error::from(error.clone())),
            );
            assert_eq!(
                identity.executable().execute(&session, pending.clone()).err(),
                Some(Error::from(error.clone())),
            );
            assert_eq!(
                identity.call(pending).map(|_| ()),
                Err(ProgramError::InvalidArgument { message: error.to_string() }),
            );

            // A value without reduction state is admitted without an executable input and returned as the canonical
            // zero.
            let prepared = session
                .prepare_execution(identity.executable().compiled_program(), vec![input(&replicated)], &[])
                .unwrap();
            assert_eq!(prepared.executable_inputs, Vec::<Array>::new());
            let output = identity.executable().execute(&session, input(&replicated)).unwrap();
            assert_eq!(output.sharding(), &replicated);
            assert_eq!(output.data_type(), DataType::Zero);
        }
    }

    #[test]
    fn test_session_prepare_execution_reports_failed_producers_of_erased_inputs() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap().with_device_mesh(mesh.clone());
        let zero_type = ArrayType::new_static(DataType::Zero, [2]);
        let extent = DimensionVariable::new("extent", DimensionBounds::new(0, Some(5)).unwrap());
        // Static and bounded value types reach the wait for erased inputs, which precedes both the input projection
        // and the padding of bounded inputs. The failed producer belongs to an erased input of the zero data type, so
        // no input buffer can carry its failure.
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
            promise.set(Some(PjrtError::invalid_argument("erased producer failed"))).unwrap();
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
                session.prepare_execution(&compiled, vec![zero, value], &[]),
                Err(Error::Pjrt(PjrtError::InvalidArgument { message, .. }))
                    if message == "erased producer failed",
            ));
        }
    }

    #[test]
    fn test_session_prepare_execution_places_split_inputs_before_padding_them() {
        // A bounded identity compiled for replicated inputs receives its input split over two devices. The session
        // pads every input below its bound on its devices, where padding an input that is split unevenly is rejected,
        // whereas padding on the host reads the whole value back whatever its split. Every length below the bound is
        // placed on the replicated sharding before it is padded, as an eager call places it, so the uneven lengths
        // `1` and `3` also return their values through both entry points.
        let client = cpu_client(2);
        let session = Session::builder().client(client).host_padding_byte_limit(0).build().unwrap();
        for axis_type in [MeshAxisType::Auto, MeshAxisType::Explicit] {
            let logical_mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, axis_type).unwrap()]).unwrap();
            let mesh = DeviceMesh::new(logical_mesh.clone(), domain_mesh(client, "x", 2).devices().to_vec()).unwrap();
            let split = Sharding::new(logical_mesh, vec![ShardingDimension::sharded(["x"])]).unwrap();
            let extent = DimensionVariable::new("n", DimensionBounds::new(1, Some(5)).unwrap());
            let identity = compile::<ArrayType, ArrayType, _>(
                |input: ArrayCompilationTracer| input,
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
                let prepared = session
                    .prepare_execution(identity.executable().compiled_program(), vec![input.clone()], &[])
                    .unwrap();
                let padded = &prepared.executable_inputs[0];
                assert_eq!(
                    (padded.sharding(), padded.shape()),
                    (&Sharding::replicated(mesh.logical_mesh().clone(), 1), StaticShape::new(vec![4])),
                    "{axis_type:?} {length}",
                );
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
    fn test_session_prepare_execution_rejects_pending_reductions_introduced_below_bounds() {
        // A bounded identity whose input sharding has a pending sum over a singleton auto axis receives a replicated
        // input without one. At the bound both entry points return its values. Below it preparation, and with it direct
        // execution, rejects the input before placing it, with an error that names the input sharding of the function.
        // An eager call places the input on the input sharding before it executes, so the input arrives with the
        // pending sum and padding rejects it with the error of an input that has its own pending reduction.
        let client = cpu_client(1);
        let session = Session::builder().client(client).build().unwrap();
        let logical_mesh = LogicalMesh::new(vec![MeshAxis::new("x", 1, MeshAxisType::Auto).unwrap()]).unwrap();
        let mesh = DeviceMesh::new(logical_mesh.clone(), domain_mesh(client, "x", 1).devices().to_vec()).unwrap();
        let pending = Sharding::replicated(logical_mesh, 1).with_unreduced_axes(["x"]).unwrap();
        let extent = DimensionVariable::new("n", DimensionBounds::new(1, Some(5)).unwrap());
        let identity = compile::<ArrayType, ArrayType, _>(
            |input: ArrayCompilationTracer| input,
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
            let prepared =
                session.prepare_execution(identity.executable().compiled_program(), vec![input.clone()], &[]).err();
            let executed = identity
                .executable()
                .execute(&session, input.clone())
                .map(|output| output.copy_to_host().unwrap().elements::<f32>().unwrap());
            let called = identity.call(input).map(|output| output.copy_to_host().unwrap().elements::<f32>().unwrap());
            let expected = if length == 4 {
                (None, Ok(values.clone()), Ok(values))
            } else {
                let introduced = format!(
                    "bounded dynamic input 0 has runtime shape [{length}] below its bound [4], and the \
                     input sharding of the function introduces a pending reduction along the mesh axes {:?}, which \
                     padding does not support; pass it at its bound or declare the input without the pending \
                     reduction",
                    pending.unreduced_axes(),
                );
                let arrived = format!(
                    "input 0 has runtime shape [{length}] below its bound [4] and reaches \
                     padding with a pending reduction along the mesh axes {:?} (its own or one that the input sharding \
                     of the function introduces), which padding does not support; pass it at its bound, or complete \
                     its reduction and declare the input without one",
                    pending.unreduced_axes(),
                );
                let introduced = Error::from(ProgramError::InvalidArgument { message: introduced });
                (Some(introduced.clone()), Err(introduced), Err(ProgramError::InvalidArgument { message: arrived }))
            };
            assert_eq!((prepared, executed, called), expected, "{length}");
        }
    }

    #[test]
    fn test_session_prepare_execution_converts_layouts() {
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
                    vec![input_type.clone().into()],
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
        let column_major = BufferSpecification::with_layout(BufferType::F64, [2, 3], layout.to_pjrt().unwrap())
            .proto()
            .unwrap();
        let mut compilation_options = lowered.invocation().pjrt_compilation_options().clone();
        compilation_options.argument_layouts = vec![column_major.clone()];
        compilation_options.executable_build_options.as_mut().unwrap().result_shape = Some(column_major);
        let compiled = session.compile_program(&lowered.with_pjrt_compilation_options(compilation_options)).unwrap();

        // The executable takes its input in the column-major layout. An input that declares no layout and an input
        // that declares the row-major layout are both converted to it before submission, with unchanged values.
        let values = vec![1f64, 2., 3., 4., 5., 6.];
        let input = Array::from_host_buffer(&session, input_type.clone(), mesh.clone(), None, values_to_bytes(&values))
            .unwrap();
        let outputs = session.execute_using_arrays(&compiled, vec![input]).unwrap();
        assert_eq!(outputs[0].copy_to_host().unwrap().elements::<f64>().unwrap(), values);
        let row_major_type = input_type.clone().with_layout(Layout::Tiled(TiledLayout::new(vec![1, 0], vec![])));
        let input =
            Array::from_host_buffer(&session, row_major_type.clone(), mesh.clone(), None, values_to_bytes(&values))
                .unwrap();
        let outputs = session.execute_using_arrays(&compiled, vec![input]).unwrap();
        assert_eq!(outputs[0].copy_to_host().unwrap().elements::<f64>().unwrap(), values);

        // Preparing the input stores every addressable shard in the expected layout, with unchanged values, and keeps
        // the commitment and local assignment of the input.
        let input =
            Array::from_host_buffer(&session, row_major_type.clone(), mesh.clone(), None, values_to_bytes(&values))
                .unwrap()
                .with_committed(false)
                .with_locally_assigned(true);
        let prepared = session.prepare_execution(&compiled, vec![input], &[]).unwrap();
        let converted = &prepared.executable_inputs[0];
        assert!(!converted.is_committed());
        assert!(converted.is_locally_assigned());
        assert_eq!(converted.layout(), Some(&layout));
        assert_eq!(
            converted
                .addressable_shards()
                .map(|shard| shard.buffer().unwrap().specification().unwrap().layout)
                .collect::<Vec<_>>(),
            vec![layout.to_pjrt().unwrap()],
        );
        assert_eq!(converted.copy_to_host().unwrap().elements::<f64>().unwrap(), values);
        let input = Array::from_host_buffer(&session, row_major_type, mesh, None, values_to_bytes(&values))
            .unwrap()
            .with_committed(true)
            .with_locally_assigned(false);
        let prepared = session.prepare_execution(&compiled, vec![input], &[]).unwrap();
        let converted = &prepared.executable_inputs[0];
        assert!(converted.is_committed());
        assert!(!converted.is_locally_assigned());
    }

    #[test]
    fn test_session_prepare_execution_converts_layouts_preserving_unreduced_shards() {
        let client = cpu_client(2);
        let mesh = two_device_mesh(client, MeshAxisType::Explicit);
        let session = Session::builder().client(client).build().unwrap();
        let sharding = Sharding::replicated(mesh.logical_mesh().clone(), 2).with_unreduced_axes(["x"]).unwrap();
        let input_type = ArrayType::new_static(DataType::F32, [2, 2]).with_sharding(sharding.clone()).unwrap();
        let program = identity_program(input_type.clone());
        let lowered = session.lower_program(&program, 0, &CompilationOptions::new(mesh.clone())).unwrap();
        let compiled = session.compile_program(&lowered).unwrap();

        // Supply buffers in a different layout from the executable's, with no layout declared on the input type.
        let expected = compiled.execution_metadata().executable_input_types[0].layout().unwrap();
        assert_eq!(expected, &Layout::Tiled(TiledLayout::new(vec![1, 0], vec![])));
        let summands = [[1.0f32, 2.0, 3.0, 4.0], [10.0, 20.0, 30.0, 40.0]].map(|values| values_to_bytes(&values));
        let buffers = column_major_buffers(client, BufferType::F32, [2, 2], [&summands[0], &summands[1]]);
        let input = Array::from_addressable_buffers(&session, input_type, mesh, None, buffers).unwrap();
        let prepared = session.prepare_execution(&compiled, vec![input], &[]).unwrap();

        let input = &prepared.executable_inputs[0];
        assert_eq!(input.layout(), Some(expected));
        assert_eq!(input.sharding(), &sharding);
        assert_eq!(
            input.addressable_shards().map(|shard| shard.copy_to_host_bytes().unwrap()).collect::<Vec<_>>(),
            summands.to_vec(),
        );
    }

    #[test]
    fn test_session_prepare_execution_converts_layouts_preserving_auto_axis_shards() {
        let client = cpu_client(2);
        let mesh = two_device_mesh(client, MeshAxisType::Auto);
        let session = Session::builder().client(client).build().unwrap();
        let sharding = Sharding::new(
            mesh.logical_mesh().clone(),
            vec![ShardingDimension::sharded(["x"]), ShardingDimension::replicated()],
        )
        .unwrap();
        let input_type = ArrayType::new_static(DataType::U8, [4, 4]);
        let program = identity_program(input_type.clone());
        let options = CompilationOptions::new(mesh.clone()).with_input_shardings(vec![sharding.clone()]);
        let lowered = session.lower_program(&program, 0, &options).unwrap();
        let compiled = session.compile_program(&lowered).unwrap();

        // Supply row shards in column-major order, which differs from the executable's, with no layout declared on the
        // input type, whose sharding does not record the split along the auto axis `x`. Each shard is converted on its
        // own, so the input keeps the split instead of being uploaded again as replicated.
        let expected = compiled.execution_metadata().executable_input_types[0].layout().unwrap();
        assert_eq!(expected, &Layout::Tiled(TiledLayout::new(vec![1, 0], vec![])));
        let rows = [(0..8).collect::<Vec<u8>>(), (8..16).collect::<Vec<u8>>()];
        let buffers = column_major_buffers(client, BufferType::U8, [2, 4], [&rows[0], &rows[1]]);
        let input =
            Array::from_addressable_buffers(&session, input_type, mesh, Some(sharding.clone()), buffers).unwrap();
        let prepared = session.prepare_execution(&compiled, vec![input], &[]).unwrap();

        let input = &prepared.executable_inputs[0];
        input.block_until_ready().unwrap();
        assert_eq!(input.layout(), Some(expected));
        assert_eq!(input.sharding(), &sharding);
        assert_eq!(
            input.addressable_shards().map(|shard| shard.shape().to_string()).collect::<Vec<_>>(),
            vec!["[2, 4]", "[2, 4]"],
        );
        assert_eq!(
            input.addressable_shards().map(|shard| shard.copy_to_host_bytes().unwrap()).collect::<Vec<_>>(),
            rows.to_vec(),
        );
    }

    #[test]
    fn test_session_prepare_execution_converts_declared_layouts_with_pending_reductions() {
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let column_major = Layout::Tiled(TiledLayout::new(vec![0, 1], vec![]));
        let contributions = [(0..4).map(|value| value as f32).collect::<Vec<_>>(), vec![10.0, 20.0, 30.0, 40.0]];
        let sums = vec![10.0, 21.0, 32.0, 43.0];
        for axis_type in [MeshAxisType::Auto, MeshAxisType::Explicit] {
            let mesh = two_device_mesh(client, axis_type);
            let replicated = Sharding::replicated(mesh.logical_mesh().clone(), 2);
            let pending = replicated.clone().with_unreduced_axes(["x"]).unwrap();
            let matrix_type = ArrayType::new_static(DataType::F32, [2, 2]);
            let input_type = match axis_type {
                MeshAxisType::Explicit => matrix_type.clone().with_sharding(pending.clone()).unwrap(),
                _ => matrix_type.clone(),
            };

            // The input override states the pending sum with which the input arrives, which the executable admits, and
            // the input declares a layout that differs from the one that the executable expects.
            let program = identity_program(input_type);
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
                matrix_type.with_layout(column_major.clone()),
                mesh.clone(),
                Some(pending.clone()),
                shards,
            )
            .unwrap();

            // The storage of each shard is converted on its own, so the input keeps its contributions and the
            // executable completes the sum over the auto axis where the input enters and keeps it over the explicit
            // axis, whose type records it.
            let prepared = session.prepare_execution(&compiled, vec![input.clone()], &[]).unwrap();
            let converted = &prepared.executable_inputs[0];
            assert_eq!(converted.sharding(), &pending);
            assert_eq!(converted.layout(), compiled.execution_metadata().executable_input_types[0].layout());
            assert_eq!(
                converted.addressable_shards().map(|shard| shard.copy_to_host_bytes().unwrap()).collect::<Vec<_>>(),
                contributions.iter().map(|values| values_to_bytes(values.as_slice())).collect::<Vec<_>>(),
            );
            let output = session.execute_using_arrays(&compiled, vec![input]).unwrap().pop().unwrap();
            let expected_sharding = match axis_type {
                MeshAxisType::Explicit => &pending,
                _ => &replicated,
            };
            assert_eq!(output.sharding(), expected_sharding);
            assert_eq!(output.copy_to_host().unwrap().elements::<f32>().unwrap(), sums);
        }
    }

    #[test]
    fn test_session_prepare_execution_converts_only_mismatching_shards_without_waiting() {
        let client = cpu_client(2);
        let mesh = two_device_mesh(client, MeshAxisType::Auto);
        let session = Session::builder().client(client).build().unwrap();
        let sharding = Sharding::new(
            mesh.logical_mesh().clone(),
            vec![ShardingDimension::sharded(["x"]), ShardingDimension::replicated()],
        )
        .unwrap();
        let input_type = ArrayType::new_static(DataType::U8, [4, 4]);
        let program = identity_program(input_type.clone());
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
            let prepared = preparing_session.prepare_execution(&preparing_compiled, vec![input], &[]);
            sender
                .send(prepared.map(|prepared| prepared.executable_inputs.into_iter().next().unwrap()))
                .unwrap();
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
        producer_promise.set(Some(PjrtError::aborted("producer failed"))).unwrap();
        assert!(matches!(
            input.block_until_ready(),
            Err(Error::Pjrt(PjrtError::Aborted { message, .. })) if message == "producer failed",
        ));
    }

    #[test]
    fn test_session_prepare_submission() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();

        // A pure program reserves no effects and keeps the pending fences of its inputs without waiting for them, so
        // that its outputs carry them.
        let program = identity_program(replicated_vector_type(&mesh, 2));
        let lowered = session.lower_program(&program, 0, &CompilationOptions::new(mesh.clone())).unwrap();
        let compiled = session.compile_program(&lowered).unwrap();
        let (producer, producer_promise) = client.event(()).unwrap();
        let input = f32_vector(&session, &mesh, &[1.0, 2.0]).with_execution_fence(ExecutionFence::new(vec![producer]));
        let prepared = session.prepare_execution(&compiled, vec![input], &[]).unwrap();
        let submission = session.prepare_submission(&compiled, prepared.input_fences(), &[]).unwrap();
        assert!(submission.effects.is_none());
        assert!(submission.ordered_tokens.is_none());
        assert_eq!(submission.input_fences.iter().map(ExecutionFence::is_ready).collect::<Vec<_>>(), vec![Ok(false)]);
        producer_promise.set(None).unwrap();

        // A program with ordered I/O reserves its effects, waits for its input fences instead of keeping them, and
        // starts its order with one token per addressable device, in the order of those devices.
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let value = builder.add_input(replicated_scalar_type(&mesh, DataType::F32).into());
        let value = builder
            .add_instruction(PrintOperation::<ArrayType>::new("value"), Vec::new(), vec![value], None)
            .unwrap()[0];
        let program = builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![value], vec![Placeholder], vec![Placeholder])
            .unwrap();
        let lowered = session.lower_program(&program, 0, &CompilationOptions::new(mesh.clone())).unwrap();
        let compiled = session.compile_program(&lowered).unwrap();
        let (producer, producer_promise) = client.event(()).unwrap();
        producer_promise.set(None).unwrap();
        let submission = session.prepare_submission(&compiled, vec![ExecutionFence::new(vec![producer])], &[]).unwrap();
        assert!(submission.effects.is_some());
        assert!(submission.input_fences.is_empty());
        assert_eq!(
            submission
                .ordered_tokens
                .as_ref()
                .unwrap()
                .iter()
                .map(|token| Device::from_pjrt(&token.device().unwrap()).unwrap().id())
                .collect::<Vec<_>>(),
            vec![mesh.devices()[0].id()],
        );
    }

    #[test]
    fn test_session_submit() {
        let client = cpu_client(2);
        let mesh = two_device_mesh(client, MeshAxisType::Auto);
        let session = Session::builder().client(client).build().unwrap();
        let input = f32_vector(&session, &mesh, &[1.0, 2.0]);
        let staged = stage::<ArrayType, (ArrayType, ArrayType), _>(
            |input: ArrayCompilationTracer| (input.clone() + input.clone(), input),
            input.r#type().into_owned(),
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap()
        .into_inner();
        let compiled: CompiledFunction<Session, Type, (Type, Type)> =
            staged.lower(&session).unwrap().compile(&session).unwrap();
        let program = compiled.program();
        let mut resources = session.prepare_execution_resources(program).unwrap();
        let prepared = session.prepare_execution(program, vec![input], &[]).unwrap();
        let submission = session.prepare_submission(program, prepared.input_fences(), &[]).unwrap();
        let (arguments, _) = prepared.into_arguments().unwrap();
        let device_ids = arguments.addressable_device_ids().to_vec();
        assert_eq!(device_ids, mesh.devices().iter().map(Device::id).collect::<Vec<_>>());

        // The callback runs once after PJRT accepts the submission, and the buffers are returned per output and,
        // within each output, per device in the order of the arguments.
        let submissions = Cell::new(0);
        let execution = session
            .submit(program, arguments, submission, &mut resources, |_| submissions.set(submissions.get() + 1))
            .unwrap();
        assert_eq!(submissions.get(), 1);
        let outputs = execution.block_until_ready().unwrap().unwrap();
        let read = |buffer: &Buffer<'static>| {
            let device_id = Device::from_pjrt(&buffer.device().unwrap()).unwrap().id();
            let bytes = buffer.copy_to_host(None).unwrap().r#await().unwrap();
            (device_id, values_from_bytes::<f32>(bytes.as_slice()))
        };
        assert_eq!(
            outputs.iter().map(|buffers| buffers.iter().map(read).collect::<Vec<_>>()).collect::<Vec<_>>(),
            vec![
                vec![(device_ids[0], vec![2.0, 4.0]), (device_ids[1], vec![2.0, 4.0])],
                vec![(device_ids[0], vec![1.0, 2.0]), (device_ids[1], vec![1.0, 2.0])],
            ],
        );
    }

    #[test]
    fn test_session_submit_publishes_output_failure_after_caller_drop() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let (session, prints) = session_with_print_capture(client).unwrap();
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(replicated_scalar_type(&mesh, DataType::F32).into());
        builder
            .add_instruction(PrintOperation::<ArrayType>::new("value"), Vec::new(), vec![input], None)
            .unwrap();
        let program = builder.build::<Vec<Constant>, Vec<Constant>>(vec![], vec![Placeholder], vec![]).unwrap();
        let lowered = session.lower_program(&program, 0, &CompilationOptions::new(mesh.clone())).unwrap();
        let compiled = session.compile_program(&lowered).unwrap();
        let input = Value::Array(f32_scalar(&session, &mesh, 41.0));

        // An accepted launch can have performed an effect before the failure to recover its token. Both trackers
        // must observe that failure even if the caller discards its execution without inspecting the result.
        inject_execution_failure(ExecutionFailureInjection::AfterHandoff);
        drop(session.execute_async(&compiled, vec![input]));
        assert!(matches!(
            session.synchronize(),
            Err(Error::Session(SessionError::SynchronizationFailures { failures }))
                if matches!(&failures[..], [(_, Error::Pjrt(PjrtError::Internal { message, .. }))]
                    if message == "injected failure after execution handoff"),
        ));
        assert_eq!(session.synchronize(), Ok(()));
        assert_eq!(
            session.effects_barrier(),
            Err(Error::Session(SessionError::EffectSubmissionFailures {
                failures: vec![(0, Arc::from("injected failure after execution handoff"))],
            })),
        );
        assert_eq!(prints.take_lines(), vec!["value: 41.0"]);
    }

    #[test]
    fn test_session_submit_releases_resources_after_publishing_work() {
        /// An extension resource whose destructor waits for this session's outstanding submissions.
        struct SynchronizeOnDrop(Weak<Session>, mpsc::Sender<Result<(), Error>>);

        impl Drop for SynchronizeOnDrop {
            fn drop(&mut self) {
                self.1.send(self.0.upgrade().unwrap().synchronize()).unwrap();
            }
        }

        let client = execution_client();
        let session = Arc::new(Session::builder().client(client).build().unwrap());
        let mesh = session.device_mesh_for(&[], None).unwrap();
        let input = f32_vector(&session, &mesh, &[1.0, 2.0]);
        let source = identity_program(input.r#type().into_owned());
        let lowered = session.lower_program(&source, 0, &CompilationOptions::new(mesh)).unwrap();
        let program = session.compile_program(&lowered).unwrap();

        // Make a completed resource available for the next successful submission to collect.
        let (finished, completion) = mpsc::channel();
        let mut previous = session.prepare_execution_resources(&program).unwrap();
        previous.retain(SynchronizeOnDrop(Arc::downgrade(&session), finished.clone()));
        let (_, _, retained) = previous.take_for_submission();
        let (event, promise) = client.event(()).unwrap();
        let fence = ExecutionFence::new(vec![event]);
        session.runtimes().retain(&fence, retained);
        promise.set(None).unwrap();
        fence.block_until_ready().unwrap();
        drop(previous);

        let worker = std::thread::spawn(move || {
            let mut resources = session.prepare_execution_resources(&program).unwrap();
            resources.retain(());
            let prepared = session.prepare_execution(&program, vec![input.clone()], &[]).unwrap();
            let submission = session.prepare_submission(&program, prepared.input_fences(), &[]).unwrap();
            let (arguments, _) = prepared.into_arguments().unwrap();
            let execution = session.submit(&program, arguments, submission, &mut resources, |_| {}).unwrap();
            drop(resources);
            execution.block_until_ready().unwrap().unwrap();

            // PJRT rejects the device count after the context has been taken. This submission's own resources must
            // also be released after its work reservation has been canceled.
            let mut resources = session.prepare_execution_resources(&program).unwrap();
            resources.retain(SynchronizeOnDrop(Arc::downgrade(&session), finished));
            let prepared = session.prepare_execution(&program, vec![input], &[]).unwrap();
            let submission = session.prepare_submission(&program, prepared.input_fences(), &[]).unwrap();
            let arguments = ExecutionArguments::from_arrays(Vec::new(), &[]).unwrap();
            let result = session.submit(&program, arguments, submission, &mut resources, |_| {});
            assert!(matches!(
                result,
                Err(Error::Pjrt(PjrtError::InvalidArgument { message, .. }))
                    if message == "expected inputs for 1 device(s) but got inputs for 0 device(s)",
            ));
            drop(resources);
        });
        assert_eq!(completion.recv_timeout(Duration::from_secs(10)).unwrap(), Ok(()));
        assert_eq!(completion.recv_timeout(Duration::from_secs(10)).unwrap(), Ok(()));
        worker.join().unwrap();
    }

    #[test]
    fn test_session_reshard_inputs_if_needed() {
        let client = cpu_client(4);
        let mesh = domain_mesh(client, "x", 4);
        let session = Session::builder().client(client).build().unwrap().with_device_mesh(mesh.clone());
        let replicated = Sharding::replicated(mesh.logical_mesh().clone(), 1);
        let sharded = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();

        // An input that already has the expected sharding passes through.
        let input = f32_vector(&session, &mesh, &[1.0, 2.0, 3.0, 4.0]);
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
        let single_device_input = f32_vector(&session, &single_device_mesh, &[1.0, 2.0, 3.0, 4.0]);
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
        assert_eq!(shard_values(&inputs[1]), vec![vec![1.0, 2.0, 3.0, 4.0]; 4]);
        assert_eq!(session.cached_program_count(), 0);

        // An input whose shards have to be sliced goes through a compiled reshard.
        let inputs = session.reshard_inputs_if_needed(&mesh, std::slice::from_ref(&sharded), vec![input]).unwrap();
        assert_eq!(inputs[0].sharding(), &sharded);
        assert_eq!(shard_values(&inputs[0]), vec![vec![1.0], vec![2.0], vec![3.0], vec![4.0]]);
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
            values_to_bytes(&[1f32, 2.0, 3.0, 4.0]),
        )
        .unwrap();
        assert_eq!(reversed_input.sharding(), &sharded);
        let inputs = session
            .reshard_inputs_if_needed(&mesh, std::slice::from_ref(&sharded), vec![reversed_input])
            .unwrap();
        assert_eq!(inputs[0].mesh(), &mesh);
        assert_eq!(shard_values(&inputs[0]), vec![vec![1.0], vec![2.0], vec![3.0], vec![4.0]]);
        assert_eq!(session.cached_program_count(), 1);
    }

    #[test]
    fn test_session_reshard_inputs_if_needed_fills_missing_local_buffers() {
        // An executable reads the buffer of every device of this process, so an input that matches the mesh and the
        // sharding of the executable but lacks some of those buffers receives a copy of a local replica of the same
        // contribution for each. An `f32[4]` replicated over two devices and imported with the buffer of the first
        // device only receives a copy of that buffer on the second device, without compiling anything. A split input
        // whose second half has no buffer on this process has no replica to serve it, so it is passed as it is.
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let mesh = two_device_mesh(client, MeshAxisType::Auto);
        let devices = client.addressable_devices().unwrap();
        let vector_type = ArrayType::new_static(DataType::F32, [4]);
        let replicated = Sharding::replicated(mesh.logical_mesh().clone(), 1);
        let split = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let import = |sharding: &Sharding, values: &[f32]| {
            let bytes = values_to_bytes(values);
            let dimensions = [values.len() as u64];
            let buffer = client
                .buffer(bytes.as_slice(), BufferType::F32, dimensions, None, devices[0].clone(), None)
                .unwrap();
            let sharding = Some(sharding.clone());
            Array::from_addressable_buffers(&session, vector_type.clone(), mesh.clone(), sharding, vec![buffer])
                .unwrap()
        };
        let input = import(&replicated, &[1.0, 2.0, 3.0, 4.0]);
        let inputs = session.reshard_inputs_if_needed(&mesh, std::slice::from_ref(&replicated), vec![input]).unwrap();
        assert_eq!(inputs[0].sharding(), &replicated);
        assert_eq!(shard_values(&inputs[0]), vec![vec![1.0, 2.0, 3.0, 4.0]; 2]);
        let input = import(&split, &[1.0, 2.0]);
        let inputs =
            session.reshard_inputs_if_needed(&mesh, std::slice::from_ref(&split), vec![input.clone()]).unwrap();
        assert_eq!(inputs, vec![input]);
        assert_eq!(session.cached_program_count(), 0);
    }

    #[test]
    fn test_session_reshard_inputs_if_needed_fills_missing_local_buffers_with_pending_reductions() {
        // On a 2x2 mesh, an `f32[4]` with a pending sum along `x` that is imported with the buffers of the devices at
        // `y = 1` holds one local replica of every contribution, which serves the device at `y = 0` that holds the
        // same contribution, so the input keeps its contributions and its sum.
        let client = cpu_client(4);
        let session = Session::builder().client(client).build().unwrap();
        let devices = client.addressable_devices().unwrap();
        let vector_type = ArrayType::new_static(DataType::F32, [4]);
        let logical_mesh = LogicalMesh::new(vec![
            MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap(),
            MeshAxis::new("y", 2, MeshAxisType::Auto).unwrap(),
        ])
        .unwrap();
        let mesh = DeviceMesh::new(logical_mesh.clone(), domain_mesh(client, "x", 4).devices().to_vec()).unwrap();
        let sum = Sharding::replicated(logical_mesh, 1).with_unreduced_axes(["x"]).unwrap();
        let contributions = [vec![1f32, 2., 3., 4.], vec![5., 6., 7., 8.]];
        let buffers = [1, 3]
            .into_iter()
            .map(|index| {
                let bytes = values_to_bytes(&contributions[index / 2]);
                client.buffer(bytes.as_slice(), BufferType::F32, [4], None, devices[index].clone(), None).unwrap()
            })
            .collect();
        let input =
            Array::from_addressable_buffers(&session, vector_type, mesh.clone(), Some(sum.clone()), buffers).unwrap();
        let inputs = session.reshard_inputs_if_needed(&mesh, std::slice::from_ref(&sum), vec![input]).unwrap();
        assert_eq!(inputs[0].sharding(), &sum);
        assert_eq!(
            shard_values(&inputs[0]),
            vec![
                contributions[0].clone(),
                contributions[0].clone(),
                contributions[1].clone(),
                contributions[1].clone(),
            ],
        );
        assert_eq!(inputs[0].copy_to_host().unwrap().elements::<f32>().unwrap(), vec![6.0, 8.0, 10.0, 12.0]);
        assert_eq!(session.cached_program_count(), 0);
    }

    #[test]
    fn test_session_pad_inputs_to_static_bounds() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let vector_type = |data_type: DataType, extent: usize| {
            ArrayType::new_static(data_type, [extent])
                .with_sharding(Sharding::replicated(mesh.logical_mesh().clone(), 1))
                .unwrap()
        };
        let extent = DimensionVariable::new("n", DimensionBounds::new(1, Some(9)).unwrap());
        let input_types = [
            Type::from(vector_type(DataType::F32, 4)),
            Type::from(vector_type(DataType::F32, 4)),
            Type::from(vector_type(DataType::Zero, 4)),
            Type::from(ArrayType::new(DataType::F32, Shape::new(vec![extent.into()]))),
        ];
        let committed = f32_vector(&session, &mesh, &[1.0, 2.0, 3.0]);
        let uncommitted = f32_vector(&session, &mesh, &[5.0, 6.0]).with_committed(false);
        let zero = Array::from_host_buffer(&session, vector_type(DataType::Zero, 2), mesh.clone(), None, []).unwrap();
        let dynamic = f32_vector(&session, &mesh, &[7.0]);
        let mut inputs = [committed, uncommitted, zero, dynamic.clone()].map(Value::Array);
        session.pad_inputs_to_static_bounds(&mut inputs, &input_types).unwrap();
        let [Value::Array(first), Value::Array(second), Value::Array(third), Value::Array(fourth)] = &inputs else {
            panic!("padding must keep every array input");
        };

        // Padding follows the elements and preserves the commitment of each input.
        assert_eq!(first.copy_to_host().unwrap().elements::<f32>().unwrap(), vec![1.0, 2.0, 3.0, 0.0]);
        assert_eq!(second.copy_to_host().unwrap().elements::<f32>().unwrap(), vec![5.0, 6.0, 0.0, 0.0]);
        assert_eq!((first.is_committed(), second.is_committed()), (true, false));

        // An input without payload takes the shape at its bound, and a dynamic dimension waits for execution.
        assert_eq!(third.r#type().as_ref(), &vector_type(DataType::Zero, 4));
        assert_eq!(fourth, &dynamic);

        // An input of another client keeps its error instead of moving to the client of this session.
        let other_client = other_cpu_client(1);
        let other_session = Session::builder().client(other_client).build().unwrap();
        let foreign = f32_vector(&other_session, &domain_mesh(other_client, "x", 1), &[1.0]);
        assert_eq!(
            session.pad_inputs_to_static_bounds(&mut [Value::Array(foreign)], &input_types[..1]),
            Err(Error::Execution(ExecutionError::InputClientMismatch { position: BoundaryPosition::Input(0) })),
        );
    }

    #[test]
    fn test_session_materialize_bounded_dynamic_inputs() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let declared_types = [bounded_vector_type(Sharding::replicated(mesh.logical_mesh().clone(), 1))];

        // An input that is already at its bound is passed through with its storage, followed by its extent scalar.
        let exact = f32_vector(&session, &mesh, &[0.0; 8]);
        let at_bound =
            materialize_bounded_dynamic_inputs(&session, &mesh, &declared_types, vec![exact.clone()]).unwrap();
        assert_eq!(at_bound.len(), 2);
        assert_eq!(at_bound[0], exact);
        assert_eq!(at_bound[1].copy_to_host().unwrap().elements::<i32>().unwrap(), vec![8]);

        // A smaller input is padded with zeros after its elements up to the bound, and its extent scalar records its
        // actual extent.
        let smaller = f32_vector(&session, &mesh, &[1.0, 2.0, 3.0, 4.0]);
        let padded =
            materialize_bounded_dynamic_inputs(&session, &mesh, &declared_types, vec![smaller.clone()]).unwrap();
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
        let sharding = Sharding::replicated(mesh.logical_mesh().clone(), 1);
        let left = f32_vector(&session, &mesh, &[1.0, 2.0, 3.0, 4.0]);
        let right = f32_vector(&session, &mesh, &[5.0, 6.0]);
        let declared_types = [bounded_vector_type(sharding.clone()), bounded_vector_type(sharding)];

        // The padded inputs come first, in input order, followed by one extent scalar per bounded dimension.
        let padded = materialize_bounded_dynamic_inputs(&session, &mesh, &declared_types, vec![left, right]).unwrap();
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
        let input = Array::from_host_buffer(&session, actual_type, mesh.clone(), None, values.as_slice()).unwrap();

        // The elements stay at the origin and zeros follow them along every axis, with one extent scalar per axis.
        let padded = materialize_bounded_dynamic_inputs(&session, &mesh, &[declared_type], vec![input]).unwrap();
        assert_eq!(padded.len(), 3);
        assert_eq!(padded[0].shape(), StaticShape::new(vec![3, 4]));
        assert_eq!(
            padded[0].copy_to_host().unwrap().elements::<i32>().unwrap(),
            vec![1, 2, 0, 0, 3, 4, 0, 0, 0, 0, 0, 0],
        );
        assert_eq!(padded[1].copy_to_host().unwrap().elements::<i32>().unwrap(), vec![2]);
        assert_eq!(padded[2].copy_to_host().unwrap().elements::<i32>().unwrap(), vec![2]);
    }

    #[test]
    fn test_session_materialize_bounded_dynamic_inputs_pads_middle_axis_and_empty_inputs() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let sharding = Sharding::replicated(mesh.logical_mesh().clone(), 3);
        let rows = DimensionVariable::new("rows", DimensionBounds::new(0, Some(3)).unwrap());
        let shape = Shape::new(vec![Dimension::Static(2), rows.into(), Dimension::Static(2)]);
        let declared_types = [ArrayType::new(DataType::U16, shape).with_sharding(sharding.clone()).unwrap()];

        // Whole rows stay contiguous during the copy, and an empty input produces an array of zeros.
        let cases = [
            (1, [0x0101u16, 0x0202, 0x0303, 0x0404].as_slice(), [0x0101, 0x0202, 0, 0, 0x0303, 0x0404, 0, 0]),
            (0, &[], [0; 8]),
        ];
        for (rows, values, expected) in cases {
            let actual_type =
                ArrayType::new_static(DataType::U16, [2, rows, 2]).with_sharding(sharding.clone()).unwrap();
            let input =
                Array::from_host_buffer(&session, actual_type, mesh.clone(), None, values_to_bytes(values)).unwrap();
            let padded = materialize_bounded_dynamic_inputs(&session, &mesh, &declared_types, vec![input]).unwrap();
            assert_eq!(padded[0].shape().as_slice(), &[2, 2, 2]);
            assert_eq!(padded[0].copy_to_host().unwrap().elements::<u16>().unwrap(), expected);
        }
        assert_eq!(session.cached_program_count(), 0);
    }

    #[test]
    fn test_session_materialize_bounded_dynamic_inputs_pads_sharded_inputs() {
        let client = cpu_client(4);
        // Executable signatures record placement over explicit mesh axes only, so the sharded input uses one.
        let mesh = DeviceMesh::new(
            LogicalMesh::new(vec![MeshAxis::new("x", 4, MeshAxisType::Explicit).unwrap()]).unwrap(),
            domain_mesh(client, "x", 4).devices().to_vec(),
        )
        .unwrap();
        let sharding = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let declared_types = [bounded_vector_type(sharding.clone())];
        let actual_type = ArrayType::new_static(DataType::F32, [4]).with_sharding(sharding.clone()).unwrap();
        let source_values = values_to_bytes::<f32>(&[1.0, 2.0, 3.0, 4.0]);

        // The padded array keeps the sharding of the input over the four devices, whether it is padded on the host or
        // on its devices. The storage of the input at its bound, which is eight `f32` elements, is one byte above the
        // second limit, so a session with that limit pads it on the four devices as an eager operation, whose program
        // the session caches.
        for limit in [usize::MAX, 31] {
            let session = Session::builder().client(client).host_padding_byte_limit(limit).build().unwrap();
            let source =
                Array::from_host_buffer(&session, actual_type.clone(), mesh.clone(), None, source_values.as_slice())
                    .unwrap();
            let padded = materialize_bounded_dynamic_inputs(&session, &mesh, &declared_types, vec![source]).unwrap();
            assert_eq!(padded.len(), 2, "{limit}");
            assert_eq!(padded[0].sharding(), &sharding, "{limit}");
            assert_eq!(
                padded[0].copy_to_host().unwrap().elements::<f32>().unwrap(),
                vec![1.0, 2.0, 3.0, 4.0, 0.0, 0.0, 0.0, 0.0],
                "{limit}",
            );
            assert_eq!(padded[0].shards().len(), 4, "{limit}");
            assert_eq!(padded[0].shards()[0].shape(), StaticShape::new(vec![2]), "{limit}");
            assert_eq!(session.cached_program_count(), usize::from(limit == 31), "{limit}");
        }
    }

    #[test]
    fn test_session_materialize_bounded_dynamic_inputs_pads_inputs_in_host_memory() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let replicated = Sharding::replicated(mesh.logical_mesh().clone(), 1);

        // A session with the first limit pads the input on the host and one with the second limit on its device.
        let limits = [usize::MAX, 0];
        let memories = [Memory::Host { pinned: true }, Memory::Host { pinned: false }];
        let cases = limits.into_iter().flat_map(|limit| memories.map(|memory| (limit, memory)));
        for (limit, memory) in cases {
            let session = Session::builder().client(client).host_padding_byte_limit(limit).build().unwrap();
            let declared_type = bounded_vector_type(replicated.clone()).with_memory(memory);
            let identity = compile::<ArrayType, ArrayType, _>(
                |input: ArrayCompilationTracer| input,
                declared_type.clone(),
                &session,
                CompilationOptions::new(mesh.clone()),
            )
            .unwrap();
            let values = |extent: usize| (0..extent).map(|value| value as f32 + 1.0).collect::<Vec<_>>();
            let input = |extent: usize| f32_vector(&session, &mesh, &values(extent)).to_placement(&session, memory);

            // An input below its bound is padded into the memory that it is in, by an upload into that memory or by
            // a padding value that lives in it, as `Pad` requires, and an input at its bound is passed as it is. Only
            // the padding on the device compiles a program.
            for extent in [8, 3] {
                let input = input(extent).unwrap();
                let program_count = session.cached_program_count();
                let output = identity.executable().execute(&session, input).unwrap();
                assert_eq!(output.r#type().memory(), memory, "{limit} {memory:?} {extent}");
                assert_eq!(
                    output.copy_to_host().unwrap().elements::<f32>().unwrap(),
                    values(extent),
                    "{limit} {memory:?} {extent}",
                );
                let padding_program_count = usize::from(limit == 0 && extent < 8);
                assert_eq!(
                    session.cached_program_count() - program_count,
                    padding_program_count,
                    "{limit} {memory:?} {extent}",
                );
            }
        }
    }

    #[test]
    fn test_session_materialize_bounded_dynamic_inputs_pads_completed_reductions_and_manual_variation() {
        // An input with a completed reduction or with manual variation is padded below its bound, on the host by an
        // upload that carries the same markers and on its device with a padding value that carries them, which `Pad`
        // requires of it. A session with the first limit pads the input on the host and one with the second limit on
        // its device.
        let client = cpu_client(1);
        let limits = [usize::MAX, 0];
        let markers = [(MeshAxisType::Explicit, false), (MeshAxisType::Manual, false), (MeshAxisType::Manual, true)];
        for limit in limits {
            for (axis_type, varies) in markers {
                let session = Session::builder().client(client).host_padding_byte_limit(limit).build().unwrap();
                let logical_mesh = LogicalMesh::new(vec![MeshAxis::new("x", 1, axis_type).unwrap()]).unwrap();
                let mesh =
                    DeviceMesh::new(logical_mesh.clone(), domain_mesh(client, "x", 1).devices().to_vec()).unwrap();
                let replicated = Sharding::replicated(logical_mesh, 1);
                let marked = if varies {
                    replicated.with_varying_manual_axes(["x"]).unwrap()
                } else {
                    replicated.with_reduced_axes(["x"]).unwrap()
                };
                let extent = DimensionVariable::new("n", DimensionBounds::new(1, Some(5)).unwrap());
                let identity = compile::<ArrayType, ArrayType, _>(
                    |input: ArrayCompilationTracer| input,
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
    }

    #[test]
    fn test_session_materialize_bounded_dynamic_inputs_passes_zero_data_type_inputs_below_their_bounds() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let sharding = Sharding::replicated(mesh.logical_mesh().clone(), 1);
        let extent = DimensionVariable::new("extent", DimensionBounds::non_negative(Some(4)).unwrap());
        let declared_types = [ArrayType::new(DataType::Zero, Shape::new(vec![extent.into()]))
            .with_sharding(sharding.clone())
            .unwrap()];
        let zero_type = ArrayType::new_static(DataType::Zero, [2]).with_sharding(sharding).unwrap();
        let zero = Array::from_host_buffer(&session, zero_type, mesh.clone(), None, []).unwrap();

        // An input of the zero data type below its bounds bypasses the padding, because it has no payload, and relies
        // on the carrier materialization to synthesize its predicate input at its bounds. Its extent scalar carries
        // its runtime extent.
        let inputs = materialize_bounded_dynamic_inputs(&session, &mesh, &declared_types, vec![zero.clone()]).unwrap();
        assert_eq!(inputs.len(), 2);
        assert_eq!(inputs[0], zero);
        assert_eq!(inputs[1].copy_to_host().unwrap().elements::<i32>().unwrap(), vec![2]);
    }

    #[test]
    fn test_session_materialize_bounded_dynamic_inputs_uploads_extents_on_the_receiving_mesh() {
        // An uncommitted input of the zero data type on a device that this process chose on its own is not placed
        // before its extent scalar is uploaded. The scalar is uploaded on the receiving mesh, like the scalar of an
        // ordinary input that was placed there, and not on the devices of the input, which would name a device that
        // this process chose on its own as if every process knew it.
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
        let zero =
            Array::from_host_buffer(&session, ArrayType::new_static(DataType::Zero, [2]), None, None, []).unwrap();
        let value_type = ArrayType::new_static(DataType::F32, [3]).with_sharding(replicated.clone()).unwrap();
        let value_bytes = values_to_bytes::<f32>(&[1.0, 2.0, 3.0]);
        let value = Array::from_host_buffer(&session, value_type, mesh.clone(), None, value_bytes).unwrap();
        assert_eq!((zero.is_committed(), zero.is_locally_assigned()), (false, true));
        let inputs = materialize_bounded_dynamic_inputs(&session, &mesh, &declared_types, vec![zero, value]).unwrap();
        assert_eq!(inputs.len(), 4);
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
    fn test_session_materialize_bounded_dynamic_inputs_propagates_input_failures() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let declared_types = [bounded_vector_type(Sharding::replicated(mesh.logical_mesh().clone(), 1))];

        // The input has healthy buffers and a failed fence. Its padded copy is handed out before the input is read
        // back and reports the failure of the input to whatever waits for it.
        let (event, promise) = client.event(()).unwrap();
        promise.set(Some(PjrtError::failed_precondition("values differ"))).unwrap();
        let failed = f32_vector(&session, &mesh, &[1.0, 2.0]).with_execution_fence(ExecutionFence::new(vec![event]));
        let padded = materialize_bounded_dynamic_inputs(&session, &mesh, &declared_types, vec![failed]).unwrap();
        assert_eq!(padded[0].shape(), StaticShape::new(vec![8]));
        assert!(matches!(
            padded[0].block_until_ready(),
            Err(Error::Pjrt(PjrtError::FailedPrecondition { message, .. })) if message == "values differ",
        ));
    }

    #[test]
    fn test_session_materialize_bounded_dynamic_inputs_rejects_inputs_without_static_bounds() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let declared_types = [bounded_vector_type(Sharding::replicated(mesh.logical_mesh().clone(), 1))];
        let boundary_mapping = BoundaryMapping::new(&declared_types, &[]);

        // The physical type of a bounded input is its type at its bound, so an input whose physical type still has a
        // dynamic extent has no shape to pad it into.
        let mut executable_input_types = boundary_mapping.executable_input_types(&declared_types).unwrap();
        executable_input_types[0] = declared_types[0].clone();
        assert_eq!(
            session
                .materialize_bounded_dynamic_inputs(
                    &mesh,
                    &boundary_mapping,
                    0,
                    &executable_input_types,
                    vec![f32_vector(&session, &mesh, &[1.0, 2.0])],
                )
                .err(),
            Some(Error::from(ProgramError::InvalidArgument {
                message: "bounded dynamic input 0 has no static upper shape".to_string(),
            })),
        );
    }

    #[test]
    fn test_session_materialize_bounded_dynamic_inputs_rejects_non_addressable_shards() {
        let client = cpu_client(1);
        let local = Device::from_pjrt(&client.addressable_devices().unwrap()[0]).unwrap();
        let remote = Device::new(local.id() + 1, local.process_index() + 1);
        let session = session_with_remote_devices(client, [remote]);
        let logical_mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Auto).unwrap()]).unwrap();
        let mesh = DeviceMesh::new(logical_mesh, vec![local, remote]).unwrap();
        let declared_types = [bounded_vector_type(Sharding::replicated(mesh.logical_mesh().clone(), 1))];

        // Padding runs on the devices of this process alone, so an input below its bound with a shard in another
        // process is rejected.
        let buffer = client
            .buffer(
                values_to_bytes(&[1.0f32, 2.0]).as_slice(),
                BufferType::F32,
                [2],
                None,
                client.addressable_devices().unwrap()[0].clone(),
                None,
            )
            .unwrap();
        let input = Array::from_addressable_buffers(
            &session,
            replicated_vector_type(&mesh, 2),
            mesh.clone(),
            None,
            vec![buffer],
        )
        .unwrap();
        assert!(!input.shards()[1].is_addressable());
        assert_eq!(
            materialize_bounded_dynamic_inputs(&session, &mesh, &declared_types, vec![input]).err(),
            Some(Error::from(ProgramError::InvalidArgument {
                message: "input 0 is below its bound but has non-addressable shards, so it cannot be \
                          padded on this process"
                    .to_string(),
            })),
        );
    }

    #[test]
    fn test_session_materialize_bounded_dynamic_inputs_rejects_pending_reductions_below_their_bounds() {
        // An input with a pending sum is passed as it is at its bound and rejected below it, over an auto axis and
        // over an explicit one alike, with one error that names the bound.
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
            let identity = compile::<ArrayType, ArrayType, _>(
                |input: ArrayCompilationTracer| input,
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
            };
            let message = "input 0 has runtime shape [2] below its bound [4] and reaches padding with a pending \
                 reduction along the mesh axes {\"q\"} (its own or one that the input sharding of the function \
                 introduces), which padding does not support; pass it at its bound, or complete its reduction and \
                 declare the input without one"
                .to_string();
            assert_eq!(
                (execute(4), execute(2)),
                (Ok(vec![1.0, 2.0, 3.0, 4.0]), Err(Error::from(ProgramError::InvalidArgument { message }))),
                "{axis_type:?}",
            );
        }
    }

    #[test]
    fn test_session_materialize_bounded_dynamic_inputs_rejects_inputs_above_their_bounds() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let declared_types = [bounded_vector_type(Sharding::replicated(mesh.logical_mesh().clone(), 1))];

        // An input above its bound, or of another rank, has no padding that brings it to its bound.
        let above = f32_vector(&session, &mesh, &[0.0; 9]);
        assert_eq!(
            materialize_bounded_dynamic_inputs(&session, &mesh, &declared_types, vec![above]).err(),
            Some(Error::from(ProgramError::InvalidArgument {
                message: "cannot pad runtime shape `[9]` into bounded physical shape `[8]`".to_string(),
            })),
        );
        let matrix_type = ArrayType::new_static(DataType::F32, [2, 2]);
        let matrix =
            Array::from_host_buffer(&session, matrix_type, mesh.clone(), None, values_to_bytes(&[0f32; 4])).unwrap();
        assert_eq!(
            materialize_bounded_dynamic_inputs(&session, &mesh, &declared_types, vec![matrix]).err(),
            Some(Error::from(ProgramError::InvalidArgument {
                message: "cannot pad runtime shape `[2, 2]` into bounded physical shape `[8]`".to_string(),
            })),
        );
    }

    #[test]
    fn test_session_materialize_bounded_dynamic_inputs_rejects_extents_beyond_i32() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let extent = 1usize << 31;
        let bounds = DimensionBounds::non_negative(Some(extent + 1)).unwrap();
        let declared_types =
            [ArrayType::new(DataType::Zero, Shape::new(vec![DimensionVariable::new("extent", bounds).into()]))];

        // An input of the zero data type has no payload, so it can reach an extent that its extent scalar, which is a
        // StableHLO `i32`, cannot hold.
        let zero_type = ArrayType::new_static(DataType::Zero, [extent]);
        let zero = Array::from_host_buffer(&session, zero_type, mesh.clone(), None, []).unwrap();
        assert_eq!(
            materialize_bounded_dynamic_inputs(&session, &mesh, &declared_types, vec![zero]).err(),
            Some(Error::from(ProgramError::InvalidArgument {
                message: "runtime dimension extent 2147483648 does not fit in a StableHLO `i32` scalar".to_string(),
            })),
        );
    }

    #[test]
    fn test_session_materialize_zero_space_carriers() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let sharding = Sharding::replicated(mesh.logical_mesh().clone(), 1);
        // The compiled module declares the `[3]` argument at its bounds, so a `[2]` runtime value below those bounds
        // must still produce a `[3]` carrier. The hidden extent scalar transports the logical size, and it passes
        // through like every input of another data type.
        let physical_zero_type = ArrayType::new_static(DataType::Zero, [3]).with_sharding(sharding.clone()).unwrap();
        let runtime_zero_type = ArrayType::new_static(DataType::Zero, [2]).with_sharding(sharding.clone()).unwrap();
        let zero = Array::from_host_buffer(&session, runtime_zero_type, mesh.clone(), None, []).unwrap();
        let extent_type = replicated_scalar_type(&mesh, DataType::I32);
        let extent =
            Array::from_host_buffer(&session, extent_type.clone(), mesh.clone(), None, 2i32.to_ne_bytes().as_slice())
                .unwrap();

        let carriers = session
            .materialize_zero_space_carriers(
                &mesh,
                &[physical_zero_type, extent_type.clone()],
                vec![zero, extent.clone()],
            )
            .unwrap();
        assert_eq!(
            carriers.iter().map(|carrier| carrier.r#type().into_owned()).collect::<Vec<_>>(),
            vec![ArrayType::new_static(DataType::Boolean, [3]).with_sharding(sharding).unwrap(), extent_type],
        );
        assert_eq!(carriers[0].copy_to_host_bytes().unwrap(), vec![0, 0, 0]);
        assert_eq!(carriers[1], extent);
    }

    #[test]
    fn test_session_materialize_zero_space_carriers_builds_carriers_on_the_receiving_mesh() {
        // An uncommitted input of the zero data type on device 0 is passed to a bounded identity whose input
        // sharding replicates it on another mesh, which is either device 1 alone or device 1 followed by device 0.
        // Both entry points return the same committed zero there, at the bound and below it, because the carrier of
        // the input is built on the receiving mesh.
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
            let identity = compile::<ArrayType, ArrayType, _>(
                |input: ArrayCompilationTracer| input,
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
                    (executed, called),
                    (Ok(expected.clone()), Ok(expected)),
                    "{device_count} {axis_type:?} {length}",
                );
            }
        }
    }

    #[test]
    fn test_session_materialize_zero_space_carriers_propagates_input_failures() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let sharding = Sharding::replicated(mesh.logical_mesh().clone(), 1);
        let physical_zero_type = ArrayType::new_static(DataType::Zero, [3]).with_sharding(sharding.clone()).unwrap();
        let runtime_zero_type = ArrayType::new_static(DataType::Zero, [2]).with_sharding(sharding).unwrap();

        // The carrier is built only after the input completes, so the failure of its producer fails the carrier.
        let (event, promise) = client.event(()).unwrap();
        promise.set(Some(PjrtError::failed_precondition("values differ"))).unwrap();
        let zero = Array::from_host_buffer(&session, runtime_zero_type, mesh.clone(), None, [])
            .unwrap()
            .with_execution_fence(ExecutionFence::new(vec![event]));
        assert!(matches!(
            session.materialize_zero_space_carriers(&mesh, &[physical_zero_type], vec![zero]),
            Err(Error::Pjrt(PjrtError::FailedPrecondition { message, .. })) if message == "values differ",
        ));
    }

    #[test]
    fn test_session_materialize_zero_space_carriers_rejects_unbounded_physical_types() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let extent = DimensionVariable::new("extent", DimensionBounds::non_negative(None).unwrap());
        let physical_type = ArrayType::new(DataType::Zero, Shape::new(vec![extent.into()]));
        let zero =
            Array::from_host_buffer(&session, ArrayType::new_static(DataType::Zero, [2]), mesh.clone(), None, [])
                .unwrap();
        assert_eq!(
            session.materialize_zero_space_carriers(&mesh, std::slice::from_ref(&physical_type), vec![zero]),
            Err(Error::from(ProgramError::InvalidArgument {
                message: format!(
                    "an input of the zero data type with physical type `{physical_type}` has no static shape for its \
                     carrier",
                ),
            })),
        );
    }

    #[test]
    fn test_session_reconstruct_outputs() {
        let client = cpu_client(1);
        // Every output of a function compiled for a named mesh is committed, so the functions are compiled for the
        // anonymous mesh of one device, where the commitment that the call passes decides unless the program commits
        // its outputs itself.
        let mesh =
            DeviceMesh::new(LogicalMesh::single_device(), vec![domain_mesh(client, "x", 1).devices()[0]]).unwrap();
        let session = Session::builder().client(client).build().unwrap();
        let input = f32_scalar(&session, &mesh, 1.0);
        let submit = |program: &CompiledProgram| submit_for_reconstruction(&session, program, vec![input.clone()]);
        let observe = |output: &Array| {
            let values = output.copy_to_host().unwrap().elements::<f32>().unwrap();
            (output.mesh().clone(), output.is_committed(), output.is_locally_assigned(), values)
        };
        let doubling =
            compile_doubling_function(&session, input.r#type().into_owned(), CompilationOptions::new(mesh.clone()));
        let program = doubling.program();
        assert!(program.execution_metadata().logical_output_metadata.is_some());
        let (mut executable_outputs, fence) = submit(program);
        let commitment = OutputCommitment { committed: true, locally_assigned: false };

        // The output of a program with output metadata claims its executable output and takes its commitment and local
        // assignment from the call.
        let outputs = session
            .reconstruct_outputs(program, &mut executable_outputs, fence.clone(), 0..1, commitment)
            .unwrap();
        assert_eq!(outputs.iter().map(observe).collect::<Vec<_>>(), vec![(mesh.clone(), true, false, vec![2.0])]);
        assert!(matches!(executable_outputs.as_slice(), [None]));

        // A second claim of the same executable output is rejected.
        assert_eq!(
            session.reconstruct_outputs(program, &mut executable_outputs, fence, 0..1, commitment),
            Err(Error::from(ProgramError::MalformedProgram(
                "executable output 0 for logical output 0 is missing or was claimed twice".to_string(),
            ))),
        );

        // An output that the program does not commit is uncommitted when the call passes no commitment, while an
        // output that the program commits (here, because of an output override) is committed whatever the call
        // passes.
        let commitment = OutputCommitment { committed: false, locally_assigned: true };
        let (mut executable_outputs, fence) = submit(program);
        let outputs = session.reconstruct_outputs(program, &mut executable_outputs, fence, 0..1, commitment).unwrap();
        assert_eq!(outputs.iter().map(observe).collect::<Vec<_>>(), vec![(mesh.clone(), false, true, vec![2.0])]);
        let replicated = Sharding::replicated(mesh.logical_mesh().clone(), 0);
        let options = CompilationOptions::new(mesh.clone()).with_output_shardings(vec![replicated]);
        let overridden = compile_doubling_function(&session, input.r#type().into_owned(), options);
        let program = overridden.program();
        assert_eq!(program.invocation().logical_committed_outputs(), &[true]);
        let (mut executable_outputs, fence) = submit(program);
        let outputs = session.reconstruct_outputs(program, &mut executable_outputs, fence, 0..1, commitment).unwrap();
        assert_eq!(outputs.iter().map(observe).collect::<Vec<_>>(), vec![(mesh, true, true, vec![2.0])]);
    }

    #[test]
    fn test_session_reconstruct_outputs_with_dynamic_outputs() {
        let client = execution_client();
        // The program runs on the anonymous mesh of one device, so the commitment that the call passes decides.
        let mesh =
            DeviceMesh::new(LogicalMesh::single_device(), vec![domain_mesh(client, "x", 1).devices()[0]]).unwrap();
        let session = Session::builder().client(client).build().unwrap();
        let program = masked_prefix_program(&mesh, &[0]);
        let lowered = session.lower_program(&program, 0, &CompilationOptions::new(mesh.clone())).unwrap();
        let program = session.compile_program(&lowered).unwrap();
        assert!(program.execution_metadata().logical_output_metadata.is_none());
        let inputs = vec![
            boolean_vector(&session, &mesh, &[true, false, true, false]),
            f32_vector(&session, &mesh, &[10.0, 20.0, 30.0, 40.0]),
        ];
        let (mut executable_outputs, fence) = submit_for_reconstruction(&session, &program, inputs);
        let commitment = OutputCommitment { committed: true, locally_assigned: false };

        // A program without output metadata reads the runtime extent of the output from its own executable output and
        // then claims the executable output that holds the values, with the commitment and local assignment of the
        // call.
        let outputs = session
            .reconstruct_outputs(&program, &mut executable_outputs, fence.clone(), 0..1, commitment)
            .unwrap();
        let observe = |output: &Array| {
            let values = output.copy_to_host().unwrap().elements::<f32>().unwrap();
            (output.shape(), output.is_committed(), output.is_locally_assigned(), values)
        };
        assert_eq!(
            outputs.iter().map(observe).collect::<Vec<_>>(),
            vec![(StaticShape::new(vec![2]), true, false, vec![10.0, 20.0])],
        );
        assert!(executable_outputs.iter().all(Option::is_none));

        // A second claim is rejected at the executable output of the runtime extent, which is claimed first.
        let extent_index = program.invocation().boundary_mapping().output_dimensions()[0].executable_output_index();
        assert_eq!(
            session.reconstruct_outputs(&program, &mut executable_outputs, fence, 0..1, commitment),
            Err(Error::from(ProgramError::MalformedProgram(format!(
                "executable output {extent_index} for runtime extent of output 0 axis 0 is missing or was claimed \
                 twice",
            )))),
        );
    }

    #[test]
    fn test_session_reconstruct_outputs_with_final_reference_states() {
        let client = cpu_client(1);
        let mesh =
            DeviceMesh::new(LogicalMesh::single_device(), vec![domain_mesh(client, "x", 1).devices()[0]]).unwrap();
        let session = Session::builder().client(client).build().unwrap();
        let program = reference_add_update_program(replicated_scalar_type(&mesh, DataType::F32), true);
        let lowered = session.lower_program(&program, 1, &CompilationOptions::new(mesh.clone())).unwrap();
        let program = session.compile_program(&lowered).unwrap();
        let inputs = vec![f32_scalar(&session, &mesh, 1.0), f32_scalar(&session, &mesh, 2.0)];
        let (mut executable_outputs, fence) = submit_for_reconstruction(&session, &program, inputs);
        let commitment = OutputCommitment { committed: false, locally_assigned: true };

        // The public output comes first and the hidden final state of the reference follows it. The local assignment of
        // the call reaches only public outputs, so the final state is never locally assigned.
        let outputs = session.reconstruct_outputs(&program, &mut executable_outputs, fence, 0..2, commitment).unwrap();
        let observe = |output: &Array| {
            let values = output.copy_to_host().unwrap().elements::<f32>().unwrap();
            (output.is_locally_assigned(), values)
        };
        assert_eq!(outputs.iter().map(observe).collect::<Vec<_>>(), vec![(true, vec![3.0]), (false, vec![3.0])]);
    }

    #[test]
    fn test_session_reconstruct_outputs_reads_data_derived_extents() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap().with_device_mesh(mesh.clone());

        // The mask determines a count on the device, the checked gateway turns that count into a bounded dimension, and
        // the slice returns that many leading values without a host readback.
        let program = masked_prefix_program(&mesh, &[0]);
        let lowered = session.lower_program(&program, 0, &CompilationOptions::new(mesh.clone())).unwrap();
        let compiled = session.compile_program(&lowered).unwrap();
        let values = || f32_vector(&session, &mesh, &[10.0, 20.0, 30.0, 40.0]);
        let execute = |mask: &[bool]| {
            session
                .execute_using_arrays(&compiled, vec![boolean_vector(&session, &mesh, mask), values()])
                .unwrap()
        };

        let two = execute(&[true, false, true, false]);
        assert_eq!(two[0].shape(), StaticShape::new(vec![2]));
        assert_eq!(read_first_shard::<f32>(client, &two[0]), vec![10.0, 20.0]);
        let four = execute(&[true, true, true, true]);
        assert_eq!(four[0].shape(), StaticShape::new(vec![4]));
        assert_eq!(read_first_shard::<f32>(client, &four[0]), vec![10.0, 20.0, 30.0, 40.0]);
    }

    #[test]
    fn test_session_reconstruct_outputs_reads_extents_of_duplicate_and_equal_dynamic_outputs() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap().with_device_mesh(mesh.clone());

        // XLA merges bounded dynamic outputs that it proves equal and, on CPU, fills the duplicate output with a plain
        // copy that leaves its runtime size trailer at zero, while CUDA preserves the trailer. The program returns the
        // same prefix slice twice and then an equal slice built separately, which covers duplicate entry outputs and
        // outputs merged by the common subexpression elimination of XLA.
        let program = masked_prefix_program(&mesh, &[0, 0, 1]);
        let lowered = session.lower_program(&program, 0, &CompilationOptions::new(mesh.clone())).unwrap();
        let compiled = session.compile_program(&lowered).unwrap();
        let values = || f32_vector(&session, &mesh, &[10.0, 20.0, 30.0, 40.0]);
        let execute = |mask: &[bool]| {
            session
                .execute_using_arrays(&compiled, vec![boolean_vector(&session, &mesh, mask), values()])
                .unwrap()
        };

        let read = |outputs: &[Array]| {
            outputs
                .iter()
                .map(|output| (output.shape(), read_first_shard::<f32>(client, output)))
                .collect::<Vec<_>>()
        };
        let two = execute(&[true, false, true, false]);
        assert_eq!(two.len(), 3);
        assert_eq!(read(&two), vec![(StaticShape::new(vec![2]), vec![10.0, 20.0]); 3]);
        let four = execute(&[true, true, true, true]);
        assert_eq!(four.len(), 3);
        assert_eq!(read(&four), vec![(StaticShape::new(vec![4]), vec![10.0, 20.0, 30.0, 40.0]); 3]);
    }

    #[test]
    fn test_execution_metadata_new() {
        let client = cpu_client(4);
        let mesh = domain_mesh(client, "x", 4);
        let session = Session::builder().client(client).build().unwrap().with_device_mesh(mesh.clone());
        // Types record no placement over auto mesh axes, so the placements are input and output sharding overrides.
        let sharding = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let input_type = ArrayType::new_static(DataType::F32, [8]);
        let compiled = compile_doubling_function(
            &session,
            input_type.clone(),
            CompilationOptions::new(mesh.clone())
                .with_input_shardings(vec![sharding.clone()])
                .with_output_shardings(vec![sharding.clone()]),
        );
        assert_eq!(compiled.program().execution_metadata().logical_output_metadata.as_ref().map(Vec::len), Some(1));

        // The outputs are built from the output metadata of the program, which places every shard like the validating
        // constructors do, and the outputs of every execution get the same placement.
        let values = (0..8).map(|value| value as f32).collect::<Vec<_>>();
        let input = Array::from_host_buffer(
            &session,
            input_type,
            mesh.clone(),
            Some(sharding.clone()),
            values_to_bytes(&values),
        )
        .unwrap();
        let call = || {
            let output = compiled.executable().execute(&session, Value::Array(input.clone())).unwrap();
            program_array(&output).clone()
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
        assert_eq!(
            read_addressable_f32s(&output),
            vec![vec![0.0, 2.0], vec![4.0, 6.0], vec![8.0, 10.0], vec![12.0, 14.0]],
        );
    }

    #[test]
    fn test_execution_metadata_new_without_declared_output_placement() {
        let client = cpu_client(4);
        let mesh = domain_mesh(client, "x", 4);
        let session = Session::builder().client(client).build().unwrap().with_device_mesh(mesh.clone());
        let unconstrained_sharding =
            Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::unconstrained()]).unwrap();
        let unconstrained_type =
            ArrayType::new_static(DataType::F32, [8]).with_sharding(unconstrained_sharding.clone()).unwrap();
        assert_eq!(unconstrained_type.sharding(), Some(&unconstrained_sharding));
        let unsharded_type = ArrayType::new_static(DataType::F32, [8]);

        // Outputs with open (i.e., `Unconstrained`) dimensions and outputs without declared shardings have no output
        // metadata, so their programs validate the returned buffers instead.
        for input_type in [unconstrained_type, unsharded_type.clone()] {
            let compiled = compile_doubling_function(&session, input_type, CompilationOptions::new(mesh.clone()));
            assert_eq!(compiled.program().execution_metadata().logical_output_metadata.as_ref().map(Vec::len), None);

            // Without output metadata, the outputs are built from the returned buffers by the validating constructor.
            let values = (0..8).map(|value| value as f32).collect::<Vec<_>>();
            let input = f32_vector(&session, &mesh, values.as_slice());
            let output = compiled.executable().execute(&session, Value::Array(input)).unwrap();
            let output = program_array(&output);
            assert_eq!(output.mesh(), &mesh);
            assert_eq!(
                output.copy_to_host().unwrap().elements::<f32>().unwrap(),
                values.iter().map(|value| value * 2.0).collect::<Vec<_>>(),
            );
        }

        // Every placement on a single device holds the whole array, so the same output is planned there.
        let single_device_mesh = DeviceMesh::new(LogicalMesh::single_device(), vec![mesh.devices()[0]]).unwrap();
        let compiled = compile_doubling_function(&session, unsharded_type, CompilationOptions::new(single_device_mesh));
        assert_eq!(compiled.program().execution_metadata().logical_output_metadata.as_ref().map(Vec::len), Some(1));
    }

    #[test]
    fn test_execution_metadata_new_default_donation_flags() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let replicated = Sharding::replicated(mesh.logical_mesh().clone(), 1);
        let count = DimensionVariable::new("count", DimensionBounds::non_negative(Some(5)).unwrap());
        let zero_type = ArrayType::new(DataType::Zero, Shape::new(vec![count.into()]))
            .with_sharding(replicated.clone())
            .unwrap();
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let capture = builder.add_input(replicated_scalar_type(&mesh, DataType::F32).into());
        let vector = builder.add_input(bounded_vector_type(replicated).into());
        let zero = builder.add_input(zero_type.into());
        let program = builder
            .build::<Vec<Constant>, Vec<Constant>>(
                vec![capture, vector, zero],
                vec![Placeholder; 3],
                vec![Placeholder; 3],
            )
            .unwrap();
        let options = CompilationOptions::new(mesh.clone()).with_donation_flags((true, true));
        let compiled = session.compile_program(&session.lower_program(&program, 1, &options).unwrap()).unwrap();
        assert_eq!(compiled.invocation().boundary_mapping().input_mapping(), &[Some(0), Some(1), Some(2)]);

        // Both public inputs request donation, but only the vector is donated. A capture is never donated, the bounded
        // input of the zero data type keeps its slot for a carrier that is never donated, and the extent scalars that
        // follow the array inputs are never donated either.
        let metadata = compiled.execution_metadata();
        assert_eq!(metadata.default_executable_donation_flags, vec![false, true, false, false, false]);
        assert_eq!((metadata.static_inputs, metadata.zero_space_inputs), (false, true));
    }

    #[test]
    fn test_execution_metadata_new_rejects_compilation_options_with_conflicting_layouts() {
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
                    vec![input_type.clone().into()],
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
        compilation_options.executable_build_options.as_mut().unwrap().result_shape = Some(row_major.clone());
        let lowered = lowered.with_pjrt_compilation_options(compilation_options.clone());
        assert!(matches!(
            session.compile_program(&lowered),
            Err(Error::Compilation(CompilationError::IncompatibleExecutable { reason }))
                if reason == "executable output 0 uses layout `tiled{1,0}` but its type declares `tiled{0,1}`",
        ));

        // A result override that agrees with the declared layout is accepted, whatever the layout of the arguments.
        let column_major = BufferSpecification::with_layout(BufferType::F64, [2, 3], layout.to_pjrt().unwrap())
            .proto()
            .unwrap();
        compilation_options.executable_build_options.as_mut().unwrap().result_shape = Some(column_major.clone());
        let lowered = lowered.with_pjrt_compilation_options(compilation_options.clone());
        let output_layout = |lowered: &LoweredProgram| {
            session
                .compile_program(lowered)
                .map(|compiled| compiled.logical_output_types()[0].layout().cloned())
        };
        assert_eq!(output_layout(&lowered), Ok(Some(layout.clone())));
        compilation_options.argument_layouts = vec![column_major.clone()];
        let lowered = lowered.with_pjrt_compilation_options(compilation_options);
        assert_eq!(output_layout(&lowered), Ok(Some(layout.clone())));

        // A conflicting argument override is rejected in the same way when the input declares a layout.
        let program = identity_program(input_type.with_layout(layout));
        let lowered = session.lower_program(&program, 0, &CompilationOptions::new(mesh)).unwrap();
        let mut compilation_options = lowered.invocation().pjrt_compilation_options().clone();
        compilation_options.argument_layouts = vec![row_major];
        compilation_options.executable_build_options.as_mut().unwrap().result_shape = Some(column_major);
        assert!(matches!(
            session.compile_program(&lowered.with_pjrt_compilation_options(compilation_options)),
            Err(Error::Compilation(CompilationError::IncompatibleExecutable { reason }))
                if reason == "executable input 0 uses layout `tiled{1,0}` but its type declares `tiled{0,1}`",
        ));
    }

    #[test]
    fn test_execution_metadata_new_rejects_compilation_options_with_conflicting_memories() {
        // CPU compiles the conflicting memory overrides, so this exercises validation of the compiled ABI, whereas CUDA
        // can reject them during compilation.
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let device_type = ArrayType::new_static(DataType::F64, [2]);
        let host_type = device_type.clone().with_memory(Memory::Host { pinned: true });
        let lower = |r#type: &ArrayType| {
            let program = identity_program(r#type.clone());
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
            (&host_type, &device_shape, &host_shape, BoundarySide::Input, "pinned_host", "device"),
            (&device_type, &host_shape, &device_shape, BoundarySide::Input, "device", "pinned_host"),
            (&host_type, &host_shape, &device_shape, BoundarySide::Output, "pinned_host", "device"),
            (&device_type, &device_shape, &host_shape, BoundarySide::Output, "device", "pinned_host"),
        ] {
            assert_eq!(
                compile(r#type, argument_shape, result_shape).err(),
                Some(Error::Compilation(CompilationError::ExecutableMemoryKindMismatch {
                    side,
                    index: 0,
                    expected: expected.to_string(),
                    actual: actual.to_string(),
                })),
            );
        }

        // Overrides that agree with the declared memories are accepted, and the output occupies the declared memory.
        let compiled = compile(&host_type, &host_shape, &host_shape).unwrap();
        let values = [1f64, 2.];
        let input = Array::from_host_buffer(&session, host_type.clone(), mesh, None, values_to_bytes(&values)).unwrap();
        let outputs = session.execute_using_arrays(&compiled, vec![input]).unwrap();
        assert_eq!(outputs[0].r#type().memory(), Memory::Host { pinned: true });
        let buffer = outputs[0].addressable_shards().next().unwrap().buffer().unwrap();
        assert_eq!(buffer.memory().unwrap().kind().unwrap(), "pinned_host");
        assert_eq!(outputs[0].copy_to_host().unwrap().elements::<f64>().unwrap(), values);
    }

    #[test]
    fn test_execution_metadata_with_platform_index() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let vector_type = ArrayType::new_static(DataType::F32, [4]);
        let staged = stage::<(ArrayType, ArrayType), ArrayType, _>(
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

        // The executable of a module for several platforms takes the platform index after its array inputs.
        let compiled = session.compile_program(&lowered).unwrap();
        assert_eq!(compiled.invocation().boundary_mapping().platform_index_input_index(), Some(2));

        // A program that was given the index of its platform holds it in one scalar `i32` buffer per addressable
        // device, executes, and its index never reaches persistent caches.
        let compiled = compiled.with_platform_index(&session, 1).unwrap();
        let buffers = compiled.execution_metadata().platform_index_buffers.as_ref().unwrap();
        let read = |buffer: &Arc<Buffer<'static>>| {
            values_from_bytes::<i32>(buffer.copy_to_host(None).unwrap().r#await().unwrap().as_slice())
        };
        assert_eq!(buffers.iter().map(read).collect::<Vec<_>>(), vec![vec![1]]);
        let outputs = session.execute_using_arrays(&compiled, inputs.clone()).unwrap();
        assert_eq!(read_first_shard::<f32>(client, &outputs[0]), vec![3.0, 9.0, -7.0, 0.5]);
        let outputs = session.execute_using_arrays(&compiled, inputs).unwrap();
        assert_eq!(read_first_shard::<f32>(client, &outputs[0]), vec![3.0, 9.0, -7.0, 0.5]);
        assert!(matches!(compiled.serialize(), Ok(None)));
    }

    #[test]
    fn test_prepared_execution_input_fences() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let (ready, ready_promise) = client.event(()).unwrap();
        ready_promise.set(None).unwrap();
        let ready = ExecutionFence::new(vec![ready]);
        ready.block_until_ready().unwrap();
        let (pending, pending_promise) = client.event(()).unwrap();
        let (failed, failed_promise) = client.event(()).unwrap();
        failed_promise.set(Some(PjrtError::aborted("producer failed"))).unwrap();
        let unfenced = f32_scalar(&session, &mesh, 4.0);
        assert!(unfenced.execution_fence().is_none());
        let prepared = PreparedExecution {
            executable_inputs: vec![
                f32_scalar(&session, &mesh, 1.0).with_execution_fence(ready),
                f32_scalar(&session, &mesh, 2.0).with_execution_fence(ExecutionFence::new(vec![pending])),
                f32_scalar(&session, &mesh, 3.0).with_execution_fence(ExecutionFence::new(vec![failed])),
                unfenced,
            ],
            executable_donation_flags: vec![false; 4],
            input_refinements: Default::default(),
            output_commitment: OutputCommitment { committed: false, locally_assigned: false },
            addressable_device_ids: Arc::from([mesh.devices()[0].id()]),
        };

        // A completed fence is dropped, and the pending and the failed fences are kept in input order, because they
        // can still fail the execution.
        let fences = prepared.input_fences();
        assert_eq!(
            fences.iter().map(|fence| fence.is_ready().is_ok_and(|ready| !ready)).collect::<Vec<_>>(),
            vec![true, false],
        );
        assert!(matches!(
            fences[1].block_until_ready(),
            Err(PjrtError::Aborted { message, .. }) if message == "producer failed",
        ));
        pending_promise.set(None).unwrap();
    }

    #[test]
    fn test_execution_completion_is_ready() {
        let client = cpu_client(1);

        // A completion is pending until its execution fence completes, and is ready once it succeeds.
        let (event, promise) = client.event(()).unwrap();
        let pending = ExecutionCompletion { fence: ExecutionFence::new(vec![event]) };
        assert_eq!(pending.is_ready(), Ok(false));
        promise.set(None).unwrap();
        assert_eq!((pending.r#await(), pending.is_ready()), (Ok(()), Ok(true)));

        // A failed execution fence reports its failure as the reason of the completion.
        let (event, promise) = client.event(()).unwrap();
        promise.set(Some(PjrtError::aborted("producer failed"))).unwrap();
        let failed = ExecutionCompletion { fence: ExecutionFence::new(vec![event]) };
        assert_eq!(
            (failed.r#await(), failed.is_ready()),
            (Err(Arc::from("producer failed")), Err(Arc::from("producer failed"))),
        );
    }

    #[test]
    fn test_validate_committed_input_devices() {
        let client = cpu_client(2);
        let mesh = two_device_mesh(client, MeshAxisType::Auto);
        let session = Session::builder().client(client).build().unwrap();
        let renamed_axes = vec![MeshAxis::new("y", 2, MeshAxisType::Explicit).unwrap()];
        let renamed_mesh = DeviceMesh::new(LogicalMesh::new(renamed_axes).unwrap(), mesh.devices().to_vec()).unwrap();
        let reversed_mesh =
            DeviceMesh::new(mesh.logical_mesh().clone(), mesh.devices().iter().rev().cloned().collect()).unwrap();
        let committed = f32_scalar(&session, &mesh, 1.0);
        let uncommitted = committed.clone().with_committed(false);

        // Only the order of the devices matters, and only for a committed input.
        assert_eq!(validate_committed_input_devices(&committed, 3, &mesh), Ok(()));
        assert_eq!(validate_committed_input_devices(&committed, 3, &renamed_mesh), Ok(()));
        assert_eq!(validate_committed_input_devices(&uncommitted, 3, &reversed_mesh), Ok(()));
        assert_eq!(
            validate_committed_input_devices(&committed, 3, &reversed_mesh),
            Err(Error::Execution(ExecutionError::CommittedInputDeviceMismatch {
                index: 3,
                expected: reversed_mesh.devices().iter().map(Device::id).collect(),
                actual: mesh.devices().iter().map(Device::id).collect(),
            })),
        );
    }

    #[test]
    fn test_validate_input_reduction() {
        let logical_mesh = LogicalMesh::new(vec![
            MeshAxis::new("x", 1, MeshAxisType::Auto).unwrap(),
            MeshAxis::new("y", 1, MeshAxisType::Explicit).unwrap(),
        ])
        .unwrap();
        let replicated = Sharding::replicated(logical_mesh, 1);
        let auto_sum = replicated.clone().with_unreduced_axes(["x"]).unwrap();
        let explicit_sum = replicated.clone().with_unreduced_axes(["y"]).unwrap();
        let explicit_max = explicit_sum.clone().with_unreduced_kind(UnreducedKind::Max).unwrap();
        let both_sum = replicated.clone().with_unreduced_axes(["x", "y"]).unwrap();

        // An input without a pending reduction, or with the pending reduction that the executable expects, is admitted.
        assert_eq!(validate_input_reduction(&replicated, &auto_sum, 0, 0), Ok(()));
        assert_eq!(validate_input_reduction(&auto_sum, &auto_sum, 0, 0), Ok(()));
        assert_eq!(validate_input_reduction(&explicit_sum, &explicit_sum, 1, 1), Ok(()));

        // An input that differs only by pending reductions over auto axes is rejected with an error that names only
        // those axes, as a public input or as a capture.
        assert_eq!(
            validate_input_reduction(&auto_sum, &replicated, 2, 1),
            Err(Error::Execution(ExecutionError::UnreducedAutoAxisInput {
                position: BoundaryPosition::Input(1),
                axes: vec!["x".to_string()],
            })),
        );
        assert_eq!(
            validate_input_reduction(&auto_sum, &replicated, 0, 1),
            Err(Error::Execution(ExecutionError::UnreducedAutoAxisInput {
                position: BoundaryPosition::Capture(0),
                axes: vec!["x".to_string()],
            })),
        );
        assert_eq!(
            validate_input_reduction(&both_sum, &explicit_sum, 1, 0),
            Err(Error::Execution(ExecutionError::UnreducedAutoAxisInput {
                position: BoundaryPosition::Input(1),
                axes: vec!["x".to_string()],
            })),
        );

        // A pending reduction over auto axes alone is rejected for those axes whatever its kind, because no pending
        // reduction remains without them whose kind could differ from the expected one.
        let auto_max = auto_sum.clone().with_unreduced_kind(UnreducedKind::Max).unwrap();
        assert_eq!(
            validate_input_reduction(&auto_max, &replicated, 0, 0),
            Err(Error::Execution(ExecutionError::UnreducedAutoAxisInput {
                position: BoundaryPosition::Input(0),
                axes: vec!["x".to_string()],
            })),
        );

        // Any other difference of the pending reduction, over other axes or of another kind, is a mismatch.
        assert_eq!(
            validate_input_reduction(&explicit_sum, &replicated, 1, 0),
            Err(Error::Execution(ExecutionError::PendingReductionMismatch {
                position: BoundaryPosition::Input(1),
                expected: Box::new(replicated.clone()),
                actual: Box::new(explicit_sum.clone()),
            })),
        );
        assert_eq!(
            validate_input_reduction(&explicit_max, &explicit_sum, 0, 1),
            Err(Error::Execution(ExecutionError::PendingReductionMismatch {
                position: BoundaryPosition::Capture(0),
                expected: Box::new(explicit_sum),
                actual: Box::new(explicit_max),
            })),
        );
    }

    #[test]
    fn test_validate_input_reduction_at_every_call_boundary() {
        let client = cpu_client(2);
        let mesh = two_device_mesh(client, MeshAxisType::Auto);
        let session = Session::builder().client(client).build().unwrap();
        let scalar_type = ArrayType::scalar(DataType::F32);
        let replicated = Sharding::replicated(mesh.logical_mesh().clone(), 0);
        // The buffer on the `i`-th device holds `values[i]`, which is one contribution when `sharding` records a
        // pending reduction.
        let input = |sharding: &Sharding, values: [f32; 2]| {
            let shards = mesh
                .devices()
                .iter()
                .zip(values)
                .map(|(device, value)| (device.id(), Arc::<[u8]>::from(value.to_ne_bytes().as_slice())));
            Array::from_host_shards(&session, scalar_type.clone(), mesh.clone(), Some(sharding.clone()), shards)
                .unwrap()
        };
        let function = compile::<ArrayType, ArrayType, _>(
            |input: ArrayCompilationTracer| input.place(&None::<Placement>, None).unwrap(),
            scalar_type.clone(),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let program = reference_add_update_program(scalar_type.clone(), true);
        let lowered = session.lower_program(&program, 1, &CompilationOptions::new(mesh.clone())).unwrap();
        let program_with_references = session.compile_program(&lowered).unwrap();

        // A pending sum over the auto axis cannot cross the boundary of an executable compiled for the type of the
        // input, whichever path executes it, so it is rejected before any reshard is attempted.
        let unreduced = input(&replicated.clone().with_unreduced_axes(["x"]).unwrap(), [1.0, 2.0]);
        let error = ExecutionError::UnreducedAutoAxisInput {
            position: BoundaryPosition::Input(0),
            axes: vec!["x".to_string()],
        };
        let rejection = Error::from(error.clone());
        assert_eq!(
            session
                .prepare_execution(function.executable().compiled_program(), vec![unreduced.clone()], &[])
                .err(),
            Some(rejection.clone()),
        );
        assert_eq!(function.executable().execute(&session, unreduced.clone()).err(), Some(rejection.clone()));
        assert_eq!(
            function.executable().execute_async(&session, unreduced.clone()).r#await().err(),
            Some(rejection.clone()),
        );
        assert_eq!(
            function.call(unreduced.clone()).map(|_| ()),
            Err(ProgramError::InvalidArgument { message: error.to_string() }),
        );
        let holder = ArrayReference::new(f32_scalar(&session, &mesh, 1.0));
        let reference = Value::Reference(Reference::new(holder.clone(), session.clone()));
        let reference_inputs = vec![reference.clone(), Value::Array(unreduced)];
        assert_eq!(session.execute_async(&program_with_references, reference_inputs).r#await().err(), Some(rejection));
        assert_eq!(read_first_shard::<f32>(client, &holder.read().unwrap()), vec![1.0]);

        // A direct execution of a function compiled for a mesh of another topology (here, one device) checks the
        // committed devices of the input first, so it rejects the input for them.
        let single_device_mesh = DeviceMesh::new(LogicalMesh::single_device(), vec![mesh.devices()[0]]).unwrap();
        let other_topology = compile::<ArrayType, ArrayType, _>(
            |input: ArrayCompilationTracer| input.place(&None::<Placement>, None).unwrap(),
            scalar_type.clone(),
            &session,
            CompilationOptions::new(single_device_mesh),
        )
        .unwrap();
        let unreduced = input(&replicated.clone().with_unreduced_axes(["x"]).unwrap(), [1.0, 2.0]);
        assert_eq!(
            other_topology.executable().execute(&session, unreduced).err(),
            Some(Error::Execution(ExecutionError::CommittedInputDeviceMismatch {
                index: 0,
                actual: vec![0, 1],
                expected: vec![0],
            })),
        );

        // A value that is reduced along the auto axis is replicated along it, so its replicas hold equal values, which
        // is what the executable expects.
        let reduced = replicated.with_reduced_axes(["x"]).unwrap();
        let reduced = input(&reduced, [1.0, 1.0]);
        let output = function.executable().execute(&session, reduced.clone()).unwrap();
        assert_eq!(output.copy_to_host_bytes().unwrap(), 1f32.to_ne_bytes().to_vec());
        let outputs = session
            .execute_async(&program_with_references, vec![reference, Value::Array(reduced)])
            .r#await()
            .unwrap();
        assert_eq!(read_first_shard::<f32>(client, program_array(&outputs[0])), vec![2.0]);
    }

    #[test]
    fn test_validate_input_type() {
        let logical_mesh = LogicalMesh::new(vec![MeshAxis::new("x", 1, MeshAxisType::Explicit).unwrap()]).unwrap();
        let replicated = Sharding::replicated(logical_mesh.clone(), 1);
        let split = Sharding::new(logical_mesh, vec![ShardingDimension::sharded(["x"])]).unwrap();
        let unreduced = replicated.clone().with_unreduced_axes(["x"]).unwrap();
        let vector_type = |size: usize, sharding: &Sharding| {
            ArrayType::new_static(DataType::F32, [size]).with_sharding(sharding.clone()).unwrap()
        };

        // The placement is excluded, because an execution reshards its inputs, and a dynamic extent is refined by a
        // static one within its bounds.
        assert_eq!(validate_input_type(&vector_type(2, &replicated), &vector_type(2, &replicated)), Ok(()));
        assert_eq!(validate_input_type(&vector_type(2, &replicated), &vector_type(2, &split)), Ok(()));
        assert_eq!(validate_input_type(&bounded_vector_type(replicated.clone()), &vector_type(2, &replicated)), Ok(()));

        // A pending reduction cannot be changed by a reshard, so it must agree, and the shape must refine the declared
        // one.
        let rejection = |declared: &ArrayType, actual: &ArrayType| -> Result<(), Error> {
            Err(Error::from(ProgramError::InvalidArgument {
                message: format!("runtime input type `{actual}` does not refine declared type `{declared}`"),
            }))
        };
        let (declared, actual) = (vector_type(2, &replicated), vector_type(2, &unreduced));
        assert_eq!(validate_input_type(&declared, &actual), rejection(&declared, &actual));
        let (declared, actual) = (vector_type(2, &replicated), vector_type(3, &replicated));
        assert_eq!(validate_input_type(&declared, &actual), rejection(&declared, &actual));

        // Equal pending reductions are admitted in types that are otherwise only refined, and a pending reduction of
        // another kind over the same axes is rejected.
        let unreduced_max = unreduced.clone().with_unreduced_kind(UnreducedKind::Max).unwrap();
        assert_eq!(validate_input_type(&bounded_vector_type(unreduced.clone()), &vector_type(2, &unreduced)), Ok(()));
        let (declared, actual) = (vector_type(2, &unreduced), vector_type(2, &unreduced_max));
        assert_eq!(validate_input_type(&declared, &actual), rejection(&declared, &actual));

        // A static extent above the bound of a dynamic one does not refine it, whatever the declared memory.
        let (declared, actual) = (bounded_vector_type(replicated.clone()), vector_type(9, &replicated));
        assert_eq!(validate_input_type(&declared, &actual), rejection(&declared, &actual));
        let declared = bounded_vector_type(replicated.clone()).with_memory(Memory::Host { pinned: true });
        let actual = vector_type(9, &replicated).with_memory(Memory::Host { pinned: true });
        assert_eq!(validate_input_type(&declared, &actual), rejection(&declared, &actual));
    }

    #[test]
    fn test_wait_for_local_inputs() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let device_ids = [mesh.devices()[0].id()];
        let arguments = |input: Array| ExecutionArguments::from_arrays(vec![input], &device_ids).unwrap();
        let ready_arguments = arguments(f32_scalar(&session, &mesh, 1.0));
        let ready_tokens = [f32_scalar(&session, &mesh, 2.0).shards()[0].buffer().unwrap().clone()];
        let (succeeded, promise) = client.event(()).unwrap();
        promise.set(None).unwrap();
        let (failed, promise) = client.event(()).unwrap();
        promise.set(Some(PjrtError::aborted("producer failed"))).unwrap();

        // The buffers of a transfer whose upload fails are failed buffers, here one input buffer and one token.
        let device = client.addressable_devices().unwrap()[0].clone();
        let specifications = vec![BufferSpecification::new(BufferType::F32, Vec::<u64>::new()); 2];
        let manager = client.host_to_device_transfer_manager(specifications, device.default_memory().unwrap()).unwrap();
        let (failed_buffer, failed_token) = (manager.retrieve_buffer(0).unwrap(), manager.retrieve_buffer(1).unwrap());
        let scalar_type = replicated_scalar_type(&mesh, DataType::F32);
        let failed_input =
            Array::from_addressable_buffers(&session, scalar_type, mesh.clone(), None, vec![failed_buffer]).unwrap();
        let failed_arguments = arguments(failed_input);
        manager.set_error(0, PjrtError::internal("upload failed")).unwrap();
        manager.set_error(1, PjrtError::internal("upload failed")).unwrap();
        let failed_token = Arc::new(failed_token);

        // The inputs succeed only when every fence, every input buffer, and every ordered token succeeds.
        let (succeeded, failed) = (ExecutionFence::new(vec![succeeded]), ExecutionFence::new(vec![failed]));
        let ready_fences = std::slice::from_ref(&succeeded);
        assert!(wait_for_local_inputs(ready_fences, &ready_arguments, Some(&ready_tokens)));
        assert!(!wait_for_local_inputs(&[succeeded.clone(), failed], &ready_arguments, None));
        assert!(!wait_for_local_inputs(ready_fences, &failed_arguments, Some(&ready_tokens)));
        assert!(!wait_for_local_inputs(ready_fences, &ready_arguments, Some(&[failed_token])));
    }

    #[test]
    fn test_wait_for_unobservable_execution() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let input_type = replicated_scalar_type(&mesh, DataType::F32);
        let without_outputs = compile::<ArrayType, (), _>(
            |_| (),
            input_type.clone(),
            &session,
            CompilationOptions::new(mesh.clone()).with_keep_unused(true),
        )
        .unwrap()
        .into_executable();
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let value = builder.add_input(input_type.clone().into());
        builder
            .add_instruction(PrintOperation::<ArrayType>::new("value"), Vec::new(), vec![value], None)
            .unwrap();
        let program = builder.build::<Vec<Constant>, Vec<Constant>>(vec![], vec![Placeholder], vec![]).unwrap();
        let lowered = session.lower_program(&program, 0, &CompilationOptions::new(mesh.clone())).unwrap();
        let with_effects = session.compile_program(&lowered).unwrap();
        assert!(with_effects.invocation().boundary_mapping().has_effects());
        let with_outputs = compile_doubling_function(&session, input_type, CompilationOptions::new(mesh.clone()));

        // An execution without outputs and effects is waited for, so that its failure is reported.
        let (event, promise) = client.event(()).unwrap();
        promise.set(Some(PjrtError::aborted("producer failed"))).unwrap();
        let execution = PjrtExecution::new(Vec::<Array>::new(), ExecutionFence::new(vec![event]));
        assert!(matches!(
            wait_for_unobservable_execution(without_outputs.compiled_program(), &execution),
            Err(Error::Pjrt(PjrtError::Aborted { message, .. })) if message == "producer failed",
        ));

        // An execution with effects or with an output is not waited for, because its effect scope or its outputs
        // report its failure. Its fence is still pending, so a wait would not return.
        let (event, promise) = client.event(()).unwrap();
        let fence = ExecutionFence::new(vec![event]);
        let execution = PjrtExecution::new(Vec::<Array>::new(), fence.clone());
        assert_eq!(submit_on_thread(move || wait_for_unobservable_execution(&with_effects, &execution)), Ok(()));
        let program = with_outputs.program().clone();
        let execution = PjrtExecution::new(vec![f32_scalar(&session, &mesh, 1.0)], fence);
        assert_eq!(submit_on_thread(move || wait_for_unobservable_execution(&program, &execution)), Ok(()));
        promise.set(None).unwrap();
    }
}
