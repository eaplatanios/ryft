//! Coordinated multi-process execution of loaded kernels through explicit host transfers.
//!
//! [`DistributedKernel`] executes one [`LoadedKernel`] per round across every process of a [`DistributedRuntime`],
//! using the runtime's key-value store for preflight agreement, bounded input transfers, and terminal completion
//! barriers. Each participant invokes the same kernel in the same order and supplies its complete local input vector
//! together with a routing slice identifying which process provides each input.
//!
//! Each participant downloads each required local input once and publishes it only if a peer requested it. The
//! participant uploads locally sourced inputs into fresh device buffers without going through the store, so
//! functional read-write aliases never mutate the caller's inputs. [`DistributedKernel::execute_async`] returns an
//! [`Execution`] whose await returns the output arrays once every participant completes the collective readiness
//! barrier. [`DistributedKernelOptions`] bounds the byte budget, chunk size, coordination timeout, and round count for
//! each coordinator. [`validate_kernel_participants`] enforces single-process addressable participant placement before
//! native submission, and [`DistributedKernelError`] reports configuration, coordination, transfer, and execution
//! failures.

use std::collections::HashSet;
use std::fmt::{Debug, Formatter};
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, TryLockError};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::Error as JsonError;
use sha2::{Digest, Sha256};

use ryft_core::{
    ArrayAddressing, Device, DeviceMesh, Execution, ReferenceCompletion, ReferenceCompletionBackend, Typed,
};
use ryft_pjrt::{Client, Error as PjrtError, Execution as PjrtExecution, ExecutionFence, KeyValueStore, Layout};

use crate::execution::validate_input_type;
use crate::kernels::KernelCallError;
use crate::kernels::compilation::{CompiledKernelError, LoadedKernel};
use crate::kernels::staging::KernelExecutionFacts;
use crate::{Array, DistributedRuntime, Error, FromPjrt};

// TODO(eaplatanios): Review this module.

/// Represents errors produced while configuring or executing a [`DistributedKernel`]. The host drains submitted device
/// work before returning an execution error. Converting to [`Error`] unwraps [`Self::Xla`] and boxes the other variants
/// in [`Error::DistributedKernel`]. JSON errors compare by identity and are shared by clones of the error.
#[derive(Clone, Debug, thiserror::Error)]
pub enum DistributedKernelError {
    #[error("invalid distributed kernel call: {message}")]
    Invalid { message: String },

    #[error("distributed kernel call cancelled")]
    Cancelled,

    #[error("distributed kernel coordination deadline exceeded")]
    Deadline,

    #[error("distributed kernel participant {process} failed: {message}")]
    Participant { process: usize, message: String },

    #[error("distributed kernel failed ({failure}) and reporting the failure also failed ({reporting})")]
    Reporting { failure: String, reporting: PjrtError },

    #[error("distributed kernel completion failed: {message}")]
    Completion { message: Arc<str> },

    #[error(transparent)]
    Pjrt(#[from] PjrtError),

    #[error(transparent)]
    CompiledKernel(#[from] CompiledKernelError),

    #[error(transparent)]
    Xla(#[from] Error),

    #[error(transparent)]
    Serialization(Arc<JsonError>),

    #[error(transparent)]
    KernelCall(#[from] KernelCallError),
}

impl DistributedKernelError {
    /// Constructs an exact diagnostic for a contract owned by coordination.
    fn invalid(message: impl Into<String>) -> Self {
        Self::Invalid { message: message.into() }
    }
}

impl From<JsonError> for DistributedKernelError {
    fn from(error: JsonError) -> Self {
        Self::Serialization(Arc::new(error))
    }
}

impl From<DistributedKernelError> for Error {
    fn from(error: DistributedKernelError) -> Self {
        match error {
            DistributedKernelError::Xla(error) => error,
            error => Self::DistributedKernel(Box::new(error)),
        }
    }
}

impl PartialEq for DistributedKernelError {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Invalid { message: left }, Self::Invalid { message: right }) => left == right,
            (Self::Cancelled, Self::Cancelled) | (Self::Deadline, Self::Deadline) => true,
            (
                Self::Participant { process: left_process, message: left_message },
                Self::Participant { process: right_process, message: right_message },
            ) => left_process == right_process && left_message == right_message,
            (
                Self::Reporting { failure: left_failure, reporting: left_reporting },
                Self::Reporting { failure: right_failure, reporting: right_reporting },
            ) => left_failure == right_failure && left_reporting == right_reporting,
            (Self::Completion { message: left }, Self::Completion { message: right }) => left == right,
            (Self::Pjrt(left), Self::Pjrt(right)) => left == right,
            (Self::CompiledKernel(left), Self::CompiledKernel(right)) => left == right,
            (Self::Xla(left), Self::Xla(right)) => left == right,
            (Self::Serialization(left), Self::Serialization(right)) => Arc::ptr_eq(left, right),
            (Self::KernelCall(left), Self::KernelCall(right)) => left == right,
            _ => false,
        }
    }
}

impl Eq for DistributedKernelError {}

impl Hash for DistributedKernelError {
    fn hash<H: Hasher>(&self, state: &mut H) {
        std::mem::discriminant(self).hash(state);
        match self {
            Self::Invalid { message } => message.hash(state),
            Self::Cancelled | Self::Deadline => {}
            Self::Participant { process, message } => {
                process.hash(state);
                message.hash(state);
            }
            Self::Reporting { failure, reporting } => {
                failure.hash(state);
                reporting.hash(state);
            }
            Self::Completion { message } => message.hash(state),
            Self::Pjrt(error) => error.hash(state),
            Self::CompiledKernel(error) => error.hash(state),
            Self::Xla(error) => error.hash(state),
            Self::Serialization(error) => Arc::as_ptr(error).hash(state),
            Self::KernelCall(error) => error.hash(state),
        }
    }
}

/// Coordination protocol of [`DistributedKernel`], which starts the key of every record that a coordinator stores.
const COORDINATION_PROTOCOL: &str = "ryft/kernel-host/v1/";

/// Maximum encoded byte length of preflight records, agreements, and transfer manifests.
const MAXIMUM_METADATA_BYTES: usize = 512 * 1024;

/// Maximum encoded byte length of terminal status records published to the key-value store.
const MAXIMUM_TERMINAL_BYTES: usize = 16 * 1024;

/// Transport limits for explicit host transfers. Device copies use PJRT, and inter-process bytes use the runtime's
/// key-value store.
///
/// Deadlines and cancellation are cooperative between native operations. A native fence is always drained even when
/// that exceeds the coordination deadline. The coordinator retains published chunks until the distributed runtime shuts
/// down. The round limit bounds retention for this coordinator, and callers control the number of coordinators they
/// create.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(try_from = "RawDistributedKernelOptions")]
pub struct DistributedKernelOptions {
    /// Maximum total byte length of the input arrays of one participant, including locally routed inputs.
    maximum_transfer_bytes: usize,

    /// Maximum bytes in one key-value chunk before the store's hexadecimal transport encoding.
    chunk_bytes: usize,

    /// Coordination deadline, which is checked between native operations and cannot interrupt a native wait.
    timeout: Duration,

    /// Maximum rounds whose retained input chunks this coordinator can publish.
    maximum_rounds: u64,
}

impl DistributedKernelOptions {
    /// Creates bounded host transport options. The budget covers all inputs of each participant, including inputs
    /// that no peer requests. The default chunk size is the smaller of the budget and 1 MiB. The default round limit
    /// is 1024.
    ///
    /// # Errors
    ///
    /// Returns [`DistributedKernelError::Invalid`] if `maximum_transfer_bytes` is zero or exceeds 64 MiB, or if
    /// `timeout` is zero.
    pub fn new(maximum_transfer_bytes: usize, timeout: Duration) -> Result<Self, DistributedKernelError> {
        if maximum_transfer_bytes == 0 || maximum_transfer_bytes > 64 * 1024 * 1024 || timeout.is_zero() {
            return Err(DistributedKernelError::invalid("invalid host transport byte budget or timeout"));
        }
        Ok(Self {
            maximum_transfer_bytes,
            chunk_bytes: maximum_transfer_bytes.min(1024 * 1024),
            timeout,
            maximum_rounds: 1024,
        })
    }

    /// Sets a positive chunk size no larger than 1 MiB or the participant byte budget.
    ///
    /// # Errors
    ///
    /// Returns [`DistributedKernelError::Invalid`] if `bytes` is zero or exceeds the smaller of 1 MiB and
    /// [`Self::maximum_transfer_bytes`].
    pub fn with_chunk_bytes(mut self, bytes: usize) -> Result<Self, DistributedKernelError> {
        if bytes == 0 || bytes > self.maximum_transfer_bytes.min(1024 * 1024) {
            return Err(DistributedKernelError::invalid("invalid host transport chunk size"));
        }
        self.chunk_bytes = bytes;
        Ok(self)
    }

    /// Sets the positive round limit for each coordinator, bounding retained key-value payloads over its lifetime.
    ///
    /// # Errors
    ///
    /// Returns [`DistributedKernelError::Invalid`] if `rounds` is zero or exceeds 1024.
    pub fn with_maximum_rounds(mut self, rounds: u64) -> Result<Self, DistributedKernelError> {
        if rounds == 0 || rounds > 1024 {
            return Err(DistributedKernelError::invalid("round limit must be between one and 1024"));
        }
        self.maximum_rounds = rounds;
        Ok(self)
    }

    /// Returns the byte budget for each participant in one round.
    #[inline]
    pub fn maximum_transfer_bytes(&self) -> usize {
        self.maximum_transfer_bytes
    }

    /// Returns the maximum byte length of one key-value store chunk.
    #[inline]
    pub fn chunk_bytes(&self) -> usize {
        self.chunk_bytes
    }

    /// Returns the timeout for each round. The timeout never interrupts a native wait.
    #[inline]
    pub fn timeout(&self) -> Duration {
        self.timeout
    }

    /// Returns the maximum number of rounds this coordinator can execute.
    #[inline]
    pub fn maximum_rounds(&self) -> u64 {
        self.maximum_rounds
    }
}

/// Functional distributed execution through explicit host transfers, with one ordered call at a time.
///
/// Every participant constructs coordinators and calls them in the same order. For input `i`, `sources[i]` selects the
/// process supplying that input's value, and all processes supply their complete local input vector. Source rows may
/// differ, supporting local data parallel calls, rings, and broadcasts without an additional transfer graph. Every
/// participant uses the same semantic kernel and compiler configuration. Its actual local topology is independently
/// validated and included in the collectively acknowledged preflight manifest.
///
/// Setup blocks the host for PJRT downloads and uploads, and [`DistributedKernel::execute_async`] then returns a
/// pending [`Execution`]. Inputs are copied into fresh invocation buffers, including locally sourced inputs, so
/// functional read-write aliases cannot mutate the caller's inputs. External reference slots and observable I/O are
/// forbidden. Kernel assertions retain their native failure semantics. Native multi-process meshes and PJRT collective
/// support are not implied.
///
/// Awaiting a round returns its outputs only after every participant advertises a successful native fence. A network
/// failure after readiness may still prevent one process from receiving an output already visible elsewhere. After a
/// participant publishes readiness, it waits for the other participants until the deadline, even if cancelled. The
/// coordinator borrows the loaded kernel and shares ownership of the runtime with pending completions.
pub struct DistributedKernel<'o> {
    /// Loaded kernel whose client and session lifetime is retained by the caller.
    kernel: &'o LoadedKernel,

    /// Shared coordination ownership, also retained by pending native completions.
    coordination: Arc<KernelCoordination>,

    /// Checked next round within this reserved coordinator.
    round: u64,

    /// Canonical logical byte counts for each input.
    sizes: Vec<usize>,

    /// Previous pending call, whose completion later setup cannot overtake.
    previous: Option<ReferenceCompletion>,
}

impl<'o> DistributedKernel<'o> {
    /// Creates one coordinator over a loaded stateless kernel and a distributed runtime. Each participant supplies
    /// one addressable device and one to 64 non-empty, dense row-major arrays of static shape. Each complete input
    /// vector must fit the byte budget and require at most 4096 chunks.
    ///
    /// Every construction attempt reserves one coordination prefix ordinal on `runtime` before local validation, so a
    /// local validation failure on one participant never desynchronizes the prefix ordinal of subsequent coordinators
    /// across participants.
    ///
    /// # Errors
    ///
    /// Returns [`DistributedKernelError::Invalid`] if the kernel's device mesh, input shapes or storage, identity size,
    /// byte or chunk budgets, live execution facts, or runtime coordinates violate the transport contract. Also
    /// propagates [`DistributedKernelError::CompiledKernel`], [`DistributedKernelError::KernelCall`], and
    /// [`DistributedKernelError::Xla`] from effect, participant, and target checks.
    pub fn new(
        runtime: &DistributedRuntime,
        kernel: &'o LoadedKernel,
        options: DistributedKernelOptions,
    ) -> Result<Self, DistributedKernelError> {
        let prefix = runtime.reserve_key_prefix(COORDINATION_PROTOCOL);
        kernel.validate_distributed_effects()?;
        let (session, inputs, mesh, identity, execution) = kernel.distributed_parts();
        let client = session.client();
        validate_kernel_participants(client, mesh)?;
        if mesh.devices().len() != 1 || inputs.is_empty() || inputs.len() > 64 {
            return Err(DistributedKernelError::invalid(
                "host transport requires one local device and one to 64 array inputs",
            ));
        }
        if identity.len() > 64 * 1024 || execution.len() > 64 * 1024 {
            return Err(DistributedKernelError::invalid("kernel identity exceeds the coordination metadata budget"));
        }
        let actual = KernelExecutionFacts::from_target(session.target()?, mesh)?.configuration_key()?;
        if actual != execution {
            return Err(DistributedKernelError::invalid("loaded kernel live execution identity changed"));
        }
        let sizes = inputs
            .iter()
            .map(|r#type| {
                if r#type.static_shape().is_none() {
                    return Err(DistributedKernelError::invalid("host transport requires static input shapes"));
                }
                let addressing = ArrayAddressing::new(r#type.clone())
                    .map_err(|error| DistributedKernelError::invalid(error.to_string()))?;
                let bytes = addressing.logical_byte_len();
                if bytes == 0 || !addressing.is_dense_row_major() {
                    return Err(DistributedKernelError::invalid(
                        "host transport requires non-empty dense row-major input storage",
                    ));
                }
                Ok(bytes)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let total = sizes
            .iter()
            .try_fold(0usize, |total, size| total.checked_add(*size))
            .ok_or_else(|| DistributedKernelError::invalid("input byte count overflow"))?;
        if total > options.maximum_transfer_bytes {
            return Err(DistributedKernelError::invalid("inputs exceed the host transport byte budget"));
        }
        let chunks = sizes.iter().map(|size| size.div_ceil(options.chunk_bytes)).sum::<usize>();
        if chunks > 4096 {
            return Err(DistributedKernelError::invalid("input chunk count exceeds the host transport budget"));
        }
        let process = runtime.process_index();
        let processes = runtime.process_count();
        if processes == 0 || processes > 256 || process >= processes {
            return Err(DistributedKernelError::invalid("invalid distributed runtime participant coordinates"));
        }
        Ok(Self {
            kernel,
            coordination: Arc::new(KernelCoordination {
                runtime: runtime.clone(),
                prefix,
                process,
                processes,
                options,
            }),
            round: 0,
            sizes,
            previous: None,
        })
    }

    /// Returns the loaded kernel executed by this coordinator.
    #[inline]
    pub fn kernel(&self) -> &'o LoadedKernel {
        self.kernel
    }

    /// Returns the transport options configured for this coordinator.
    #[inline]
    pub fn options(&self) -> DistributedKernelOptions {
        self.coordination.options
    }

    /// Returns the local participant index of this coordinator.
    #[inline]
    pub fn process_index(&self) -> usize {
        self.coordination.process
    }

    /// Returns the total participant count of this coordinator.
    #[inline]
    pub fn process_count(&self) -> usize {
        self.coordination.processes
    }

    /// Returns the number of rounds started by this coordinator, including failed rounds.
    #[inline]
    pub fn round(&self) -> u64 {
        self.round
    }

    /// Submits a distributed call via [`Self::execute_async`] and waits for globally ready functional outputs.
    ///
    /// # Errors
    ///
    /// Returns any error produced by [`Self::execute_async`] or [`DistributedKernelError::Completion`] if awaiting
    /// the returned [`Execution`] fails.
    pub fn execute(
        &mut self,
        inputs: Vec<Array>,
        sources: &[usize],
        cancelled: Arc<AtomicBool>,
    ) -> Result<Vec<Array>, DistributedKernelError> {
        self.execute_async(inputs, sources, cancelled)?.r#await()
    }

    /// Starts a call after bounded host preflight and transfers, returning a pending [`Execution`]. Awaiting it returns
    /// the outputs only after all participants complete successfully. [`Execution::into_output`] and
    /// [`Execution::and_then`] hand out the local arrays without waiting, as they do for every execution, and those
    /// arrays carry only the native fence of this process, so only awaiting reports the failure of another participant.
    /// A later call first drains the previous pending round's native fence and collective barrier so rounds cannot
    /// overtake one another, without reporting a failure of that prior round again, because the [`Execution`] returned
    /// for it retains and reports that outcome. This keeps every participant aligned on the same round counter on
    /// retry, whether an earlier round failed before or after dispatch. Dropping the coordinator and all completion
    /// handles drains native work and reports abandonment, while dropping only the returned [`Execution`] does not
    /// cancel work retained by the coordinator.
    ///
    /// The timeout starts once the previous round has drained. Every attempt within the round limit consumes a
    /// round, even if local validation fails. The host always drains submitted work before abandoning its completion.
    ///
    /// # Parameters
    ///
    ///   - `inputs`: Complete local input vector in the order declared by the loaded kernel.
    ///   - `sources`: One process per input. This process consumes input `i` from process `sources[i]`.
    ///   - `cancelled`: Local cancellation request, observed until this process publishes readiness.
    ///
    /// # Errors
    ///
    /// Returns [`DistributedKernelError::Invalid`] if the round limit is reached, the deadline overflows, or the
    /// inputs, routing, or peer preflight records violate the kernel contract, [`DistributedKernelError::Cancelled`] or
    /// [`DistributedKernelError::Deadline`] if cooperative cancellation or the deadline triggers before dispatch,
    /// [`DistributedKernelError::Participant`] if another participant reported a failure,
    /// [`DistributedKernelError::Reporting`] if reporting a local failure to the key-value store also failed,
    /// [`DistributedKernelError::Pjrt`] if a PJRT device transfer or key-value store operation fails,
    /// [`DistributedKernelError::CompiledKernel`] if invoking the loaded kernel fails, [`DistributedKernelError::Xla`]
    /// if uploading or synchronizing input buffers fails, or [`DistributedKernelError::Serialization`] if encoding
    /// or decoding coordination metadata fails.
    pub fn execute_async(
        &mut self,
        inputs: Vec<Array>,
        sources: &[usize],
        cancelled: Arc<AtomicBool>,
    ) -> Result<Execution<Vec<Array>, DistributedKernelError>, DistributedKernelError> {
        if let Some(previous) = self.previous.take() {
            // Drain the prior round's native fence and collective barrier so this round cannot overtake it. The prior
            // round's failure is deliberately not reported here again, because the `Execution` returned for that round
            // caches and reports it. This keeps every participant on the same round counter on retry even when one
            // rank failed before dispatch and another failed after dispatch.
            drop(previous.r#await());
        }
        if self.round >= self.coordination.options.maximum_rounds {
            return Err(DistributedKernelError::invalid("distributed kernel round limit exceeded"));
        }
        let round = self.round;
        // The round limit is at most 1024. Reserve the round before any fallible setup so peers can observe a
        // failure on this round and retry together.
        self.round += 1;
        let Some(deadline) = Instant::now().checked_add(self.coordination.options.timeout) else {
            let error = DistributedKernelError::invalid("coordination deadline overflow");
            return Err(self.coordination.report_failure(round, error));
        };
        let execution = match self.run(round, inputs, sources, &cancelled, deadline) {
            Ok(execution) => execution,
            Err(error @ DistributedKernelError::Participant { .. }) => return Err(error),
            Err(error) => return Err(self.coordination.report_failure(round, error)),
        };
        let outputs = execution.output().clone();
        let completion = ReferenceCompletion::new(KernelCompletion {
            coordination: Arc::clone(&self.coordination),
            round,
            deadline,
            fence: execution.fence().clone(),
            cancelled,
            terminal: Mutex::new(None),
        });
        self.previous = Some(completion.clone());
        Ok(Execution::pending(Ok(outputs), completion, |message| DistributedKernelError::Completion { message }))
    }

    /// Performs ordered agreement, bounded host transfers, and the native invocation that carries the completion.
    fn run(
        &self,
        round: u64,
        inputs: Vec<Array>,
        sources: &[usize],
        cancelled: &AtomicBool,
        deadline: Instant,
    ) -> Result<PjrtExecution<Vec<Array>>, DistributedKernelError> {
        self.coordination.validate_progress(cancelled, deadline)?;
        let (session, types, mesh, identity, execution) = self.kernel.distributed_parts();
        if inputs.len() != types.len()
            || sources.len() != types.len()
            || sources.iter().any(|&source| source >= self.coordination.processes)
        {
            return Err(DistributedKernelError::invalid(
                "input count or source process routing differs from the kernel boundary",
            ));
        }
        for (input, r#type) in inputs.iter().zip(types) {
            if !std::ptr::eq(input.client(), session.client()) {
                return Err(DistributedKernelError::invalid("local input belongs to a different PJRT client"));
            }
            let actual_type = input.r#type();
            if validate_input_type(r#type, &actual_type).is_err()
                || actual_type.data_type() != r#type.data_type()
                || actual_type.shape() != r#type.shape()
                || input.mesh() != mesh
                || input.addressable_shards().count() != 1
                || !ArrayAddressing::new(actual_type.into_owned())
                    .map_err(|error| DistributedKernelError::invalid(error.to_string()))?
                    .is_dense_row_major()
            {
                return Err(DistributedKernelError::invalid(
                    "local input type or placement differs from the loaded kernel boundary",
                ));
            }
        }
        let encoded_identity = hex::encode(identity);
        let manifest = KernelPreflight {
            process: self.coordination.process,
            processes: self.coordination.processes,
            identity: encoded_identity.clone(),
            execution: hex::encode(execution),
            sizes: self.sizes.clone(),
            sources: sources.to_vec(),
            options: self.coordination.options,
        };
        self.coordination.validate_progress(cancelled, deadline)?;
        self.coordination.put_json(round, self.coordination.process, "preflight", &manifest)?;
        let mut agreement = Sha256::new();
        // Each process validates its own execution facts. Local topologies and routing rows may differ, but
        // participants must agree on the complete ordered set of records before any input is transferred.
        let mut needed_by_remote = vec![false; types.len()];
        for process in 0..self.coordination.processes {
            let bytes =
                self.coordination.wait(round, process, "preflight", MAXIMUM_METADATA_BYTES, cancelled, deadline)?;
            let peer: KernelPreflight = serde_json::from_slice(&bytes)?;
            if peer.process != process
                || peer.processes != self.coordination.processes
                || peer.identity != encoded_identity
                || peer.sizes != self.sizes
                || peer.options != self.coordination.options
                || peer.sources.len() != types.len()
                || peer.sources.iter().any(|&source| source >= self.coordination.processes)
                || peer.execution.is_empty()
                || peer.execution.len() > 128 * 1024
                || hex::decode(&peer.execution).is_err()
            {
                return Err(DistributedKernelError::invalid(
                    "participant kernel, options, or routing preflight mismatch",
                ));
            }
            if process != self.coordination.process {
                for (index, &source) in peer.sources.iter().enumerate() {
                    if source == self.coordination.process {
                        needed_by_remote[index] = true;
                    }
                }
            }
            agreement.update((bytes.len() as u64).to_le_bytes());
            agreement.update(bytes);
        }
        let agreement = agreement.finalize();
        self.coordination.validate_progress(cancelled, deadline)?;
        self.coordination
            .runtime
            .key_value_store()
            .put(&self.coordination.key(round, self.coordination.process, "agreement"), agreement.as_slice())?;
        for process in 0..self.coordination.processes {
            if self.coordination.wait(round, process, "agreement", MAXIMUM_METADATA_BYTES, cancelled, deadline)?
                != agreement.as_slice()
            {
                return Err(DistributedKernelError::invalid("participant topology agreement mismatch"));
            }
        }
        let mut local_bytes = vec![None; types.len()];
        for (index, input) in inputs.iter().enumerate() {
            let needed_locally = sources[index] == self.coordination.process;
            if !needed_by_remote[index] && !needed_locally {
                continue;
            }
            self.coordination.validate_progress(cancelled, deadline)?;
            input.block_until_ready()?;
            self.coordination.validate_progress(cancelled, deadline)?;
            let shard = input.addressable_shards().next().unwrap();
            let buffer =
                shard.buffer().ok_or_else(|| DistributedKernelError::invalid("input has no addressable buffer"))?;
            let mut work = session.reserve_work();
            let copy = buffer.copy_to_host(Some(Layout::dense_major_to_minor(types[index].rank())))?;
            let bytes = work.track_host_copy(copy).wait()?;
            // Release the session reservation before waiting for any other participant.
            drop(work);
            self.coordination.validate_progress(cancelled, deadline)?;
            if bytes.len() != self.sizes[index] {
                return Err(DistributedKernelError::invalid(
                    "downloaded input byte count differs from its canonical type",
                ));
            }
            if needed_by_remote[index] {
                for (chunk, chunk_bytes) in bytes.chunks(self.coordination.options.chunk_bytes).enumerate() {
                    self.coordination.validate_progress(cancelled, deadline)?;
                    self.coordination.runtime.key_value_store().put(
                        &self.coordination.key(round, self.coordination.process, &format!("input/{index}/{chunk}")),
                        chunk_bytes,
                    )?;
                }
                self.coordination.validate_progress(cancelled, deadline)?;
                self.coordination.put_json(
                    round,
                    self.coordination.process,
                    &format!("input/{index}/manifest"),
                    &KernelTransfer { size: bytes.len(), checksum: Sha256::digest(&bytes).into() },
                )?;
            }
            if needed_locally {
                local_bytes[index] = Some(bytes);
            }
        }
        let mut kernel_inputs = Vec::with_capacity(types.len());
        for (index, (&process, r#type)) in sources.iter().zip(types).enumerate() {
            let bytes = if process == self.coordination.process {
                local_bytes[index].take().unwrap()
            } else {
                self.coordination.receive_input(round, process, index, self.sizes[index], cancelled, deadline)?
            };
            self.coordination.validate_progress(cancelled, deadline)?;
            let value = Array::from_host_buffer(session, r#type.clone(), mesh.clone(), None, bytes)?;
            value.block_until_ready()?;
            kernel_inputs.push(value);
        }
        self.coordination.validate_progress(cancelled, deadline)?;
        Ok(self.kernel.execute_async(kernel_inputs)?)
    }
}

impl Debug for DistributedKernel<'_> {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("DistributedKernel")
            .field("process_index", &self.coordination.process)
            .field("process_count", &self.coordination.processes)
            .field("round", &self.round)
            .field("options", &self.coordination.options)
            .field("sizes", &self.sizes)
            .finish_non_exhaustive()
    }
}

/// Rejects participant sets without a qualified collective completion contract before any native submission.
///
/// # Errors
///
/// Returns [`KernelCallError::Invalid`] if `mesh` includes devices belonging to another process or devices that are not
/// addressable by `client`, or [`KernelCallError::Runtime`] if querying `client` fails.
pub fn validate_kernel_participants(client: &Client<'_>, mesh: &DeviceMesh) -> Result<(), KernelCallError> {
    let process = client.process_index()?;
    if mesh.devices().iter().any(|device| device.process_index() != process) {
        return Err(KernelCallError::Invalid {
            message: "cross-process kernel execution requires a qualified collective ordering and completion contract"
                .to_owned(),
        });
    }
    let addressable = client.addressable_devices()?.iter().map(Device::from_pjrt).collect::<Result<HashSet<_>, _>>()?;
    if mesh.devices().iter().any(|device| !addressable.contains(device)) {
        return Err(KernelCallError::Invalid {
            message: "kernel execution requires every mesh device to be addressable by the submitting client"
                .to_owned(),
        });
    }
    Ok(())
}

/// Unchecked serialized representation of [`DistributedKernelOptions`], validated via [`TryFrom`] on deserialization.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawDistributedKernelOptions {
    /// Maximum total byte length of the input arrays of one participant, including locally routed inputs.
    maximum_transfer_bytes: usize,

    /// Maximum bytes in one key-value chunk before the store's hexadecimal transport encoding.
    chunk_bytes: usize,

    /// Coordination deadline checked between native operations.
    timeout: Duration,

    /// Maximum rounds whose retained input chunks this coordinator can publish.
    maximum_rounds: u64,
}

impl TryFrom<RawDistributedKernelOptions> for DistributedKernelOptions {
    type Error = DistributedKernelError;

    fn try_from(raw: RawDistributedKernelOptions) -> Result<Self, Self::Error> {
        Self::new(raw.maximum_transfer_bytes, raw.timeout)?
            .with_chunk_bytes(raw.chunk_bytes)?
            .with_maximum_rounds(raw.maximum_rounds)
    }
}

/// Metadata and runtime ownership shared with pending completion. No worker or registry is created.
struct KernelCoordination {
    /// Runtime owner retained through pending completion.
    runtime: DistributedRuntime,

    /// Key prefix that [`DistributedRuntime::reserve_key_prefix`] reserved for this coordinator.
    prefix: Vec<u8>,

    /// Local participant index owned by runtime initialization.
    process: usize,

    /// Participant count owned by runtime initialization.
    processes: usize,

    /// Checked bounded transport policy.
    options: DistributedKernelOptions,
}

impl KernelCoordination {
    /// Publishes one failure before readiness, preserving the original error unless reporting itself fails.
    fn report_failure(&self, round: u64, error: DistributedKernelError) -> DistributedKernelError {
        let message = error.to_string().chars().take(2048).collect::<String>();
        let terminal = KernelTerminal { failure: Some(message) };
        match self.put_json(round, self.process, "terminal", &terminal) {
            Ok(()) => error,
            Err(DistributedKernelError::Pjrt(reporting)) => {
                DistributedKernelError::Reporting { failure: error.to_string(), reporting }
            }
            Err(reporting) => DistributedKernelError::invalid(format!(
                "distributed kernel failed ({error}) and reporting the failure also failed ({reporting})",
            )),
        }
    }

    /// Encodes a fixed rendezvous key scoped to the launch without a process-local registry.
    fn key(&self, round: u64, process: usize, suffix: &str) -> Vec<u8> {
        let mut key = self.prefix.clone();
        key.extend_from_slice(format!("/{round:016x}/{process:08x}/{suffix}").as_bytes());
        key
    }

    /// Publishes one bounded metadata record through the distributed key-value store.
    fn put_json(
        &self,
        round: u64,
        process: usize,
        suffix: &str,
        value: &impl Serialize,
    ) -> Result<(), DistributedKernelError> {
        let bytes = serde_json::to_vec(value)?;
        if bytes.len() > MAXIMUM_METADATA_BYTES {
            return Err(DistributedKernelError::invalid("coordination metadata exceeds its size budget"));
        }
        Ok(self.runtime.key_value_store().put(&self.key(round, process, suffix), &bytes)?)
    }

    /// Waits with bounded polling while observing every participant's published failure.
    fn wait(
        &self,
        round: u64,
        process: usize,
        suffix: &str,
        maximum_bytes: usize,
        cancelled: &AtomicBool,
        deadline: Instant,
    ) -> Result<Vec<u8>, DistributedKernelError> {
        loop {
            for participant in 0..self.processes {
                self.validate_progress(cancelled, deadline)?;
                self.terminal_ready(round, participant)?;
            }
            self.validate_progress(cancelled, deadline)?;
            match self.runtime.key_value_store().try_get(&self.key(round, process, suffix)) {
                Ok(bytes) => {
                    if bytes.len() > maximum_bytes {
                        return Err(DistributedKernelError::invalid(
                            "received coordination value exceeds its size budget",
                        ));
                    }
                    return Ok(bytes);
                }
                Err(PjrtError::NotFound { .. }) => {
                    let remaining = deadline.saturating_duration_since(Instant::now());
                    if !remaining.is_zero() {
                        std::thread::sleep(Duration::from_millis(2).min(remaining));
                    }
                }
                Err(error) => return Err(error.into()),
            }
        }
    }

    /// Receives an input in chunk order. Validate the advertised size against the local kernel before allocating
    /// storage, and validate every chunk and the complete checksum before uploading the input to the device.
    fn receive_input(
        &self,
        round: u64,
        process: usize,
        index: usize,
        size: usize,
        cancelled: &AtomicBool,
        deadline: Instant,
    ) -> Result<Vec<u8>, DistributedKernelError> {
        let manifest: KernelTransfer = serde_json::from_slice(&self.wait(
            round,
            process,
            &format!("input/{index}/manifest"),
            MAXIMUM_METADATA_BYTES,
            cancelled,
            deadline,
        )?)?;
        if manifest.size != size {
            return Err(DistributedKernelError::invalid("received input size differs from its canonical type"));
        }
        let mut bytes = Vec::with_capacity(manifest.size);
        for chunk in 0..manifest.size.div_ceil(self.options.chunk_bytes) {
            let value = self.wait(
                round,
                process,
                &format!("input/{index}/{chunk}"),
                self.options.chunk_bytes,
                cancelled,
                deadline,
            )?;
            let expected = (manifest.size - bytes.len()).min(self.options.chunk_bytes);
            if value.len() != expected {
                return Err(DistributedKernelError::invalid("received input chunk has the wrong length"));
            }
            bytes.extend_from_slice(&value);
        }
        if Sha256::digest(&bytes).as_slice() != manifest.checksum {
            return Err(DistributedKernelError::invalid("received input checksum mismatch"));
        }
        Ok(bytes)
    }

    /// Returns whether the participant has published a successful native fence. Both setup and completion must
    /// reject malformed records and propagate failures, even when another participant is still pending.
    fn terminal_ready(&self, round: u64, process: usize) -> Result<bool, DistributedKernelError> {
        let bytes = match self.runtime.key_value_store().try_get(&self.key(round, process, "terminal")) {
            Ok(bytes) => bytes,
            Err(PjrtError::NotFound { .. }) => return Ok(false),
            Err(error) => return Err(error.into()),
        };
        if bytes.len() > MAXIMUM_TERMINAL_BYTES {
            return Err(DistributedKernelError::invalid("terminal metadata exceeds its size budget"));
        }
        // Serde also accepts positional arrays for structs. Readiness requires a named `failure` field.
        if !bytes.trim_ascii_start().starts_with(b"{") {
            return Err(DistributedKernelError::invalid("terminal metadata must be a JSON object"));
        }
        let terminal: KernelTerminal = serde_json::from_slice(&bytes)?;
        if let Some(message) = terminal.failure {
            return Err(DistributedKernelError::Participant { process, message });
        }
        Ok(true)
    }

    /// Checks cooperative cancellation and the coordination deadline between native operations.
    fn validate_progress(&self, cancelled: &AtomicBool, deadline: Instant) -> Result<(), DistributedKernelError> {
        if cancelled.load(Ordering::Acquire) {
            return Err(DistributedKernelError::Cancelled);
        }
        if Instant::now() >= deadline {
            return Err(DistributedKernelError::Deadline);
        }
        Ok(())
    }
}

/// One participant's exact preflight record, constructed from its loaded executable and live local topology.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct KernelPreflight {
    /// Sender index owned by runtime initialization.
    process: usize,

    /// Declared runtime participant count.
    processes: usize,

    /// Hex-encoded canonical identity of the source and the compiler binding.
    identity: String,

    /// Hex-encoded locally validated plugin and canonical device topology identity.
    execution: String,

    /// Canonical logical byte counts in input order.
    sizes: Vec<usize>,

    /// Source process that owns each local input index.
    sources: Vec<usize>,

    /// Exact bounded transport and deadline policy.
    options: DistributedKernelOptions,
}

/// A completed input download and its bounded key-value chunk checksum.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct KernelTransfer {
    /// Exact canonical logical payload length.
    size: usize,

    /// SHA-256 of every ordered payload byte.
    checksum: [u8; 32],
}

/// A local native terminal state. A null failure means the full execution fence completed successfully.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct KernelTerminal {
    /// A successful fence publishes an explicit JSON `null`. Require the field on the wire so that an empty
    /// object cannot stand in for a participant's readiness.
    #[serde(deserialize_with = "Deserialize::deserialize")]
    failure: Option<String>,
}

/// Native completion plus owned host coordination, which awaiting the [`Execution`] of the round observes.
struct KernelCompletion {
    /// Coordination ownership retained independently of the public output handle.
    coordination: Arc<KernelCoordination>,

    /// Ordered call index within the coordinator.
    round: u64,

    /// Cooperative coordination deadline.
    deadline: Instant,

    /// Fence over the whole native execution, with its resource ownership.
    fence: ExecutionFence,

    /// Shared cooperative cancellation request.
    cancelled: Arc<AtomicBool>,

    /// Cached immutable outcome, serialized across completion observers.
    terminal: Mutex<Option<Result<(), Arc<str>>>>,
}

impl KernelCompletion {
    /// Drains the native fence, then publishes local readiness and observes the common terminal barrier.
    fn finish(&self) -> Result<(), DistributedKernelError> {
        if let Err(error) = self.fence.block_until_ready() {
            return Err(self.coordination.report_failure(self.round, error.into()));
        }
        if let Err(error) = self.coordination.validate_progress(&self.cancelled, self.deadline) {
            return Err(self.coordination.report_failure(self.round, error));
        }
        // A lost put acknowledgement is ambiguous, so after this attempt, never overwrite readiness with failure.
        self.coordination.put_json(
            self.round,
            self.coordination.process,
            "terminal",
            &KernelTerminal { failure: None },
        )?;
        let mut ready = vec![false; self.coordination.processes];
        ready[self.coordination.process] = true;
        let mut pending = self.coordination.processes - 1;
        while pending > 0 {
            for (process, is_ready) in ready.iter_mut().enumerate() {
                if *is_ready {
                    continue;
                }
                if Instant::now() >= self.deadline {
                    return Err(DistributedKernelError::Deadline);
                }
                if self.coordination.terminal_ready(self.round, process)? {
                    *is_ready = true;
                    pending -= 1;
                }
            }
            if pending > 0 {
                let remaining = self.deadline.saturating_duration_since(Instant::now());
                if !remaining.is_zero() {
                    std::thread::sleep(Duration::from_millis(2).min(remaining));
                }
            }
        }
        Ok(())
    }

    /// Ensures the cached terminal outcome is populated by running the native fence and collective barrier once.
    fn ensure_terminal(&self) -> MutexGuard<'_, Option<Result<(), Arc<str>>>> {
        let mut terminal = self.terminal.lock().expect("distributed completion mutex poisoned");
        if terminal.is_none() {
            let result = self.finish().map_err(|error| Arc::<str>::from(error.to_string()));
            *terminal = Some(result);
        }
        terminal
    }
}

impl ReferenceCompletionBackend for KernelCompletion {
    fn r#await(&self) -> Result<(), Arc<str>> {
        self.ensure_terminal().as_ref().unwrap().clone()
    }

    fn is_ready(&self) -> Result<bool, Arc<str>> {
        // Never make synchronous network requests from the nonblocking completion query.
        match self.terminal.try_lock() {
            Ok(terminal) => terminal.as_ref().map(|result| result.clone().map(|()| true)).unwrap_or(Ok(false)),
            Err(TryLockError::WouldBlock) => Ok(false),
            Err(TryLockError::Poisoned(_)) => panic!("distributed completion mutex poisoned"),
        }
    }
}

impl Drop for KernelCompletion {
    fn drop(&mut self) {
        if self.terminal.get_mut().unwrap_or_else(PoisonError::into_inner).is_none() {
            // Abandoning the last handle drains work and notifies peers, and native buffers are never released early.
            // Drop cannot propagate a reporting failure back to the caller.
            let error = match self.fence.block_until_ready() {
                Ok(()) => DistributedKernelError::Cancelled,
                Err(error) => error.into(),
            };
            self.coordination.report_failure(self.round, error);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use pretty_assertions::assert_eq;
    use serde_json::Value as JsonValue;

    use ryft_core::{
        ArrayType, DataType, Error as CoreError, LogicalMesh, Memory, MeshAxis, MeshAxisType, ProgramError,
        ReferenceRead, ReferenceWrite,
    };
    use ryft_kernels::{Grid, KernelCallOperation, KernelDefinition, KernelParameter, KernelParameterAccess};
    use ryft_pjrt::load_cpu_plugin;

    use crate::distributed::tests::{run_cpu_processes, test_process};
    use crate::kernels::compilation::tests::kernel_with_executable;
    use crate::kernels::tests::{binding, cpu_binding};
    use crate::tests::{
        ADD_ONE_CUSTOM_CALL_TARGET, cpu_client, ensure_add_one_handler_registered, execution_client, hash_of,
        loopback_address, other_cpu_client,
    };
    use crate::{CompilationOptions, Session};

    use super::*;

    /// Creates a session on the first addressable device of `client` for a local kernel invocation.
    fn single_device_session(client: &'static Client<'static>) -> Session {
        let device = Device::from_pjrt(client.addressable_devices().unwrap().remove(0)).unwrap();
        let mesh = DeviceMesh::new(LogicalMesh::new(vec![]).unwrap(), vec![device]).unwrap();
        Session::builder().client(client).build().unwrap().with_device_mesh(mesh)
    }

    /// Loads a compiled scalar identity on the CPU using the specified compiler configuration.
    fn loaded(session: &Session, mesh: &DeviceMesh, compiler_options: u32) -> LoadedKernel {
        let compiler = binding(compiler_options);
        let compiled = kernel_with_executable(session, mesh, DataType::I32, false, &compiler);
        session.load_kernel(&compiled, &compiler, mesh).unwrap()
    }

    /// Loads a scalar identity on the calling test's CPU client.
    fn local_kernel() -> LoadedKernel {
        let session = single_device_session(cpu_client(1));
        loaded(&session, session.device_mesh().unwrap(), 1)
    }

    /// Produces a loaded `u8[length]` kernel on the CPU through [`Session::compile_kernel`].
    fn loaded_byte_vector_kernel(session: &Session, mesh: &DeviceMesh, length: usize) -> LoadedKernel {
        ensure_add_one_handler_registered(session.client()).unwrap();
        let r#type = ArrayType::new_static(DataType::U8, [length]);
        let call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                KernelParameter::whole_array(r#type.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                KernelParameter::whole_array(r#type, KernelParameterAccess::WriteOnly).unwrap(),
            ],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let value = references[0].read()?;
            references[1].write(&value)
        })
        .unwrap();
        let compiler = cpu_binding(b"chunk-limit-compiler", ADD_ONE_CUSTOM_CALL_TARGET, 1);
        let options = CompilationOptions::new(mesh.clone()).with_kernel_compiler_binding(compiler.clone());
        let compiled = session.compile_kernel(&definition, options, 1).unwrap();
        session.load_kernel(&compiled, &compiler, mesh).unwrap()
    }

    /// Uploads a scalar to the default mesh of a single-device session.
    fn scalar_input(session: &Session, value: i32) -> Array {
        Array::from_host_buffer(session, ArrayType::scalar(DataType::I32), None, None, value.to_ne_bytes()).unwrap()
    }

    /// Downloads one completed scalar output for independent host assertions.
    fn scalar(array: &Array) -> i32 {
        array.block_until_ready().unwrap();
        let bytes = array
            .addressable_shards()
            .next()
            .unwrap()
            .buffer()
            .unwrap()
            .copy_to_host(None)
            .unwrap()
            .r#await()
            .unwrap();
        i32::from_ne_bytes(bytes.as_slice().try_into().unwrap())
    }

    /// Initializes a single-process distributed runtime for local coordinator validation tests.
    fn single_process_runtime() -> DistributedRuntime {
        DistributedRuntime::initialize(&load_cpu_plugin().unwrap(), &loopback_address(), 1, 0).unwrap()
    }

    /// Creates a single-participant coordinator with non-default chunk and round limits.
    fn local_coordinator(kernel: &LoadedKernel) -> DistributedKernel<'_> {
        let options = DistributedKernelOptions::new(16, Duration::from_secs(5))
            .unwrap()
            .with_chunk_bytes(2)
            .unwrap()
            .with_maximum_rounds(2)
            .unwrap();
        DistributedKernel::new(&single_process_runtime(), kernel, options).unwrap()
    }

    /// Runs `check` in each CPU process launched by [`run_cpu_processes`]. Each process loads a scalar identity
    /// kernel with its own compiler options and supplies `10 + process` as its input. Check that the input survives
    /// each scenario unchanged and keep both processes connected until both checks finish.
    fn run_as_kernel_process(
        compiler_options: [u32; 2],
        check: impl FnOnce(usize, &DistributedRuntime, &LoadedKernel, DistributedKernelOptions, &Array),
    ) {
        let Some((process, address)) = test_process() else {
            return;
        };
        let plugin = load_cpu_plugin().unwrap();
        let runtime = DistributedRuntime::initialize(&plugin, &address, 2, process).unwrap();
        let session = single_device_session(cpu_client(1));
        let kernel = loaded(&session, session.device_mesh().unwrap(), compiler_options[process]);
        let options = DistributedKernelOptions::new(16, Duration::from_secs(5)).unwrap().with_chunk_bytes(2).unwrap();
        let input = scalar_input(&session, 10 + process as i32);
        check(process, &runtime, &kernel, options, &input);
        assert_eq!(scalar(&input), 10 + process as i32);
        let finished = |process: usize| format!("test-kernel-finished-{process}");
        let store = runtime.key_value_store();
        store.put(finished(process).as_bytes(), b"done").unwrap();
        assert_eq!(store.get(finished(1 - process).as_bytes(), Duration::from_secs(10)).unwrap(), b"done");
    }

    /// Reserves a local coordination prefix for testing the records of a single participant without a device.
    fn local_coordination() -> KernelCoordination {
        let runtime = single_process_runtime();
        KernelCoordination {
            prefix: runtime.reserve_key_prefix(COORDINATION_PROTOCOL),
            runtime,
            process: 0,
            processes: 1,
            options: DistributedKernelOptions::new(16, Duration::from_secs(5)).unwrap().with_chunk_bytes(3).unwrap(),
        }
    }

    /// Holds the input fence until a store record proves the round reached the requested stage. Release the fence
    /// even if reading the marker fails, so a failed assertion cannot strand the submitting thread.
    fn cancel_before_dispatch(coordinator: &mut DistributedKernel<'_>, input: &Array, source: usize, marker: &[u8]) {
        let (event, promise) = input.client().event(()).unwrap();
        let held = input.clone().with_execution_fence(ExecutionFence::new(vec![event]));
        let cancelled = Arc::new(AtomicBool::new(false));
        let runtime = coordinator.coordination.runtime.clone();
        std::thread::scope(|scope| {
            scope.spawn(|| {
                let observed = runtime.key_value_store().get(marker, Duration::from_secs(5));
                cancelled.store(true, Ordering::Release);
                promise.set(None).unwrap();
                observed.unwrap();
            });
            assert!(matches!(
                coordinator.execute_async(vec![held], &[source], Arc::clone(&cancelled)),
                Err(DistributedKernelError::Cancelled),
            ));
        });
        assert!(coordinator.previous.is_none());
    }

    #[test]
    fn test_distributed_kernel_error() {
        let reporting_pjrt = PjrtError::unavailable("store down");
        let pjrt_error = PjrtError::invalid_argument("bad pjrt");
        let compiled_kernel_error = CompiledKernelError::Invalid { message: "checksum mismatch".to_owned() };
        let xla_error = Error::from(ProgramError::PoisonedValue);
        let json_error = serde_json::from_str::<u32>("invalid").unwrap_err();
        let json_message = json_error.to_string();
        let json_debug = format!("{json_error:?}");
        let serialization = DistributedKernelError::from(json_error);
        let kernel_call_error = KernelCallError::Invalid { message: "bad kernel".to_owned() };

        let variants = [
            (
                DistributedKernelError::Invalid { message: "bad call".to_owned() },
                "invalid distributed kernel call: bad call".to_owned(),
            ),
            (DistributedKernelError::Cancelled, "distributed kernel call cancelled".to_owned()),
            (DistributedKernelError::Deadline, "distributed kernel coordination deadline exceeded".to_owned()),
            (
                DistributedKernelError::Participant { process: 1, message: "peer failed".to_owned() },
                "distributed kernel participant 1 failed: peer failed".to_owned(),
            ),
            (
                DistributedKernelError::Reporting {
                    failure: "local failure".to_owned(),
                    reporting: reporting_pjrt.clone(),
                },
                format!(
                    "distributed kernel failed (local failure) and reporting the failure also failed \
                     ({reporting_pjrt})",
                ),
            ),
            (
                DistributedKernelError::Completion { message: Arc::from("completion failed") },
                "distributed kernel completion failed: completion failed".to_owned(),
            ),
            (DistributedKernelError::Pjrt(pjrt_error.clone()), pjrt_error.to_string()),
            (DistributedKernelError::CompiledKernel(compiled_kernel_error.clone()), compiled_kernel_error.to_string()),
            (DistributedKernelError::Xla(xla_error.clone()), xla_error.to_string()),
            (serialization.clone(), json_message),
            (DistributedKernelError::KernelCall(kernel_call_error.clone()), kernel_call_error.to_string()),
        ];

        let mut map = HashMap::new();
        for (index, (error, expected_display)) in variants.iter().enumerate() {
            assert_eq!(error.to_string(), *expected_display);
            assert_eq!(error, &error.clone());
            assert_eq!(hash_of(error), hash_of(&error.clone()));
            map.insert(error.clone(), index);
        }
        assert_eq!(map.len(), variants.len());
        for (index, (error, _)) in variants.iter().enumerate() {
            assert_eq!(map.get(error), Some(&index));
        }
        assert_eq!(format!("{serialization:?}"), format!("Serialization({json_debug})"));

        // Same-variant payloads with different contents or distinct JSON error allocations compare unequal.
        assert_ne!(
            DistributedKernelError::Invalid { message: "first".to_owned() },
            DistributedKernelError::Invalid { message: "second".to_owned() },
        );
        assert_ne!(
            DistributedKernelError::Participant { process: 0, message: "failed".to_owned() },
            DistributedKernelError::Participant { process: 1, message: "failed".to_owned() },
        );
        assert_ne!(
            DistributedKernelError::Reporting { failure: "first".to_owned(), reporting: reporting_pjrt.clone() },
            DistributedKernelError::Reporting { failure: "second".to_owned(), reporting: reporting_pjrt },
        );
        assert_ne!(
            DistributedKernelError::Completion { message: Arc::from("first") },
            DistributedKernelError::Completion { message: Arc::from("second") },
        );
        let distinct_json = DistributedKernelError::from(serde_json::from_str::<u32>("invalid").unwrap_err());
        assert_ne!(serialization, distinct_json);
        assert_eq!(map.get(&distinct_json), None);
    }

    #[test]
    fn test_distributed_kernel_error_roundtrip() {
        let core = Error::from(DistributedKernelError::from(Error::from(ProgramError::PoisonedValue)));
        assert!(matches!(
            core,
            Error::Core(core_error) if matches!(
                core_error.as_ref(),
                CoreError::Program(ProgramError::PoisonedValue),
            ),
        ));

        let pjrt = Error::from(DistributedKernelError::from(Error::from(PjrtError::invalid_argument(
            "invalid distributed runtime input",
        ))));
        assert!(matches!(
            pjrt,
            Error::Pjrt(PjrtError::InvalidArgument { ref message, .. })
                if message == "invalid distributed runtime input",
        ));

        let distributed = Error::from(DistributedKernelError::Cancelled);
        assert_eq!(distributed.to_string(), "distributed kernel call cancelled");
        let roundtrip = Error::from(DistributedKernelError::from(distributed.clone()));
        let roundtrip = Error::from(DistributedKernelError::from(roundtrip));
        assert_eq!(roundtrip, distributed);
        assert!(matches!(
            roundtrip,
            Error::DistributedKernel(error) if matches!(error.as_ref(), DistributedKernelError::Cancelled),
        ));
    }

    #[test]
    fn test_distributed_kernel_options_new() {
        let default_maximum = DistributedKernelOptions::new(64 * 1024 * 1024, Duration::from_secs(1)).unwrap();
        let options = DistributedKernelOptions::new(16, Duration::from_secs(2)).unwrap();
        assert_eq!(
            format!("{options:?}"),
            "DistributedKernelOptions { maximum_transfer_bytes: 16, chunk_bytes: 16, timeout: 2s, \
             maximum_rounds: 1024 }",
        );
        assert_ne!(options, default_maximum);
        let map = HashMap::from([(options, 1), (default_maximum, 2)]);
        assert_eq!(map.get(&options), Some(&1));
        assert_eq!(map.get(&default_maximum), Some(&2));

        assert!(matches!(
            DistributedKernelOptions::new(0, options.timeout()),
            Err(DistributedKernelError::Invalid { message })
                if message == "invalid host transport byte budget or timeout",
        ));
        assert!(matches!(
            DistributedKernelOptions::new(64 * 1024 * 1024 + 1, options.timeout()),
            Err(DistributedKernelError::Invalid { message })
                if message == "invalid host transport byte budget or timeout",
        ));
        assert!(matches!(
            DistributedKernelOptions::new(16, Duration::ZERO),
            Err(DistributedKernelError::Invalid { message })
                if message == "invalid host transport byte budget or timeout",
        ));
    }

    #[test]
    fn test_distributed_kernel_options_with_chunk_bytes() {
        let options = DistributedKernelOptions::new(16, Duration::from_secs(2)).unwrap();
        assert_eq!(options.with_chunk_bytes(2).unwrap().chunk_bytes(), 2);
        assert_eq!(options.with_chunk_bytes(16), Ok(options));
        assert!(matches!(
            options.with_chunk_bytes(0),
            Err(DistributedKernelError::Invalid { message }) if message == "invalid host transport chunk size",
        ));
        assert!(matches!(
            options.with_chunk_bytes(17),
            Err(DistributedKernelError::Invalid { message }) if message == "invalid host transport chunk size",
        ));
        assert!(matches!(
            DistributedKernelOptions::new(2 * 1024 * 1024, options.timeout())
                .unwrap()
                .with_chunk_bytes(1024 * 1024 + 1),
            Err(DistributedKernelError::Invalid { message }) if message == "invalid host transport chunk size",
        ));
    }

    #[test]
    fn test_distributed_kernel_options_with_maximum_rounds() {
        let options = DistributedKernelOptions::new(16, Duration::from_secs(2)).unwrap();
        assert_eq!(options.with_maximum_rounds(1).unwrap().maximum_rounds(), 1);
        assert_eq!(options.with_maximum_rounds(1024), Ok(options));
        assert!(matches!(
            options.with_maximum_rounds(0),
            Err(DistributedKernelError::Invalid { message }) if message == "round limit must be between one and 1024",
        ));
        assert!(matches!(
            options.with_maximum_rounds(1025),
            Err(DistributedKernelError::Invalid { message }) if message == "round limit must be between one and 1024",
        ));
    }

    #[test]
    fn test_distributed_kernel_options_maximum_transfer_bytes() {
        let options = DistributedKernelOptions::new(64 * 1024 * 1024, Duration::from_secs(1)).unwrap();
        assert_eq!(options.maximum_transfer_bytes(), 64 * 1024 * 1024);
    }

    #[test]
    fn test_distributed_kernel_options_chunk_bytes() {
        let small = DistributedKernelOptions::new(16, Duration::from_secs(1)).unwrap();
        let large = DistributedKernelOptions::new(64 * 1024 * 1024, Duration::from_secs(1)).unwrap();
        assert_eq!(small.chunk_bytes(), 16);
        assert_eq!(large.chunk_bytes(), 1024 * 1024);
    }

    #[test]
    fn test_distributed_kernel_options_timeout() {
        let options = DistributedKernelOptions::new(16, Duration::from_millis(1250)).unwrap();
        assert_eq!(options.timeout(), Duration::from_millis(1250));
    }

    #[test]
    fn test_distributed_kernel_options_maximum_rounds() {
        let options = DistributedKernelOptions::new(16, Duration::from_secs(2)).unwrap();
        assert_eq!(options.maximum_rounds(), 1024);
    }

    #[test]
    fn test_distributed_kernel_options_serialization() {
        let options = DistributedKernelOptions::new(16, Duration::from_secs(2))
            .unwrap()
            .with_chunk_bytes(2)
            .unwrap()
            .with_maximum_rounds(3)
            .unwrap();
        let mut encoded = serde_json::to_value(options).unwrap();
        assert_eq!(serde_json::from_value::<DistributedKernelOptions>(encoded.clone()).unwrap(), options);
        let budget = "invalid host transport byte budget or timeout";
        let chunk = "invalid host transport chunk size";
        let rounds = "round limit must be between one and 1024";
        for (field, value, expected) in [
            ("maximum_transfer_bytes", 0, budget),
            ("maximum_transfer_bytes", 64 * 1024 * 1024 + 1, budget),
            ("chunk_bytes", 0, chunk),
            ("chunk_bytes", 17, chunk),
            ("maximum_rounds", 0, rounds),
            ("maximum_rounds", 1025, rounds),
        ] {
            let mut invalid = encoded.clone();
            invalid[field] = JsonValue::from(value);
            let error = serde_json::from_value::<DistributedKernelOptions>(invalid).unwrap_err();
            assert_eq!(error.to_string(), format!("invalid distributed kernel call: {expected}"));
        }

        let mut expired = encoded.clone();
        expired["timeout"] = serde_json::to_value(Duration::ZERO).unwrap();
        let error = serde_json::from_value::<DistributedKernelOptions>(expired).unwrap_err();
        assert_eq!(error.to_string(), format!("invalid distributed kernel call: {budget}"));
        encoded["extra"] = JsonValue::Bool(true);
        assert!(serde_json::from_value::<DistributedKernelOptions>(encoded).unwrap_err().is_data());
    }

    #[test]
    fn test_distributed_kernel_new() {
        let kernel = local_kernel();
        let coordinator = local_coordinator(&kernel);
        let options = coordinator.options();
        assert_eq!(
            format!("{coordinator:?}"),
            format!(
                "DistributedKernel {{ process_index: 0, process_count: 1, round: 0, options: {options:?}, \
                 sizes: [4], .. }}"
            ),
        );
    }

    #[test]
    fn test_distributed_kernel_new_rejects_multiple_devices() {
        let runtime = single_process_runtime();
        let options = DistributedKernelOptions::new(16, Duration::from_secs(5)).unwrap();
        let two_device_client = cpu_client(2);
        let two_devices = two_device_client
            .addressable_devices()
            .unwrap()
            .iter()
            .map(Device::from_pjrt)
            .collect::<Result<Vec<_>, _>>()
            .unwrap();
        let two_device_mesh = DeviceMesh::new(
            LogicalMesh::new(vec![MeshAxis::new("device", 2, MeshAxisType::Auto).unwrap()]).unwrap(),
            two_devices,
        )
        .unwrap();
        let two_device_session = Session::builder()
            .client(two_device_client)
            .build()
            .unwrap()
            .with_device_mesh(two_device_mesh.clone());
        let two_device_kernel = loaded(&two_device_session, &two_device_mesh, 1);
        assert!(matches!(
            DistributedKernel::new(&runtime, &two_device_kernel, options),
            Err(DistributedKernelError::Invalid { message })
                if message == "host transport requires one local device and one to 64 array inputs",
        ));
    }

    #[test]
    fn test_distributed_kernel_new_transport_budgets() {
        let runtime = single_process_runtime();
        let session = single_device_session(cpu_client(1));
        let mesh = session.device_mesh().unwrap();
        let kernel = loaded(&session, mesh, 1);
        let options = DistributedKernelOptions::new(4, Duration::from_secs(5)).unwrap();
        assert_eq!(DistributedKernel::new(&runtime, &kernel, options).unwrap().sizes, vec![4]);

        // The budget includes every input, even when all routes are local.
        let tiny_options = DistributedKernelOptions::new(2, Duration::from_secs(5)).unwrap();
        assert!(matches!(
            DistributedKernel::new(&runtime, &kernel, tiny_options),
            Err(DistributedKernelError::Invalid { message })
                if message == "inputs exceed the host transport byte budget",
        ));

        // Oversized kernel identities exceeding the 64 KiB coordination metadata cap are rejected.
        let oversized_binding = cpu_binding(&vec![100u8; 64 * 1024], "ryft.test.oversized", 1);
        let compiled = kernel_with_executable(&session, mesh, DataType::I32, false, &oversized_binding);
        let oversized_kernel = session.load_kernel(&compiled, &oversized_binding, mesh).unwrap();
        assert!(matches!(
            DistributedKernel::new(&runtime, &oversized_kernel, options),
            Err(DistributedKernelError::Invalid { message })
                if message == "kernel identity exceeds the coordination metadata budget",
        ));

        // Inputs whose chunk count exceeds the 4096-chunk host transport budget are rejected.
        let chunk_kernel = loaded_byte_vector_kernel(&session, mesh, 4097);
        let chunk_options =
            DistributedKernelOptions::new(4097, Duration::from_secs(5)).unwrap().with_chunk_bytes(1).unwrap();
        assert!(matches!(
            DistributedKernel::new(&runtime, &chunk_kernel, chunk_options),
            Err(DistributedKernelError::Invalid { message })
                if message == "input chunk count exceeds the host transport budget",
        ));
    }

    #[test]
    #[ignore = "entry point of a process of a multi-process test"]
    fn test_distributed_kernel_new_failure_preserves_prefix_alignment_cpu_process_helper() {
        run_as_kernel_process([1, 1], |process, runtime, kernel, options, input| {
            if process == 0 {
                let undersized = DistributedKernelOptions::new(1, Duration::from_secs(5)).unwrap();
                assert!(matches!(
                    DistributedKernel::new(runtime, kernel, undersized),
                    Err(DistributedKernelError::Invalid { message })
                        if message == "inputs exceed the host transport byte budget",
                ));
            } else {
                let valid = DistributedKernel::new(runtime, kernel, options).unwrap();
                drop(valid);
            }
            let mut coordinator = DistributedKernel::new(runtime, kernel, options).unwrap();
            let cancelled = Arc::new(AtomicBool::new(false));
            let output = coordinator.execute(vec![input.clone()], &[1 - process], cancelled).unwrap();
            assert_eq!(scalar(&output[0]), 11 - process as i32);
        });
    }

    #[test]
    fn test_distributed_kernel_new_failure_preserves_prefix_alignment() {
        run_cpu_processes(
            concat!(
                "kernels::distributed::tests::",
                "test_distributed_kernel_new_failure_preserves_prefix_alignment_cpu_process_helper",
            ),
            2,
        );
    }

    #[test]
    fn test_distributed_kernel_kernel() {
        let kernel = local_kernel();
        assert!(std::ptr::eq(local_coordinator(&kernel).kernel(), &kernel));
    }

    #[test]
    fn test_distributed_kernel_options() {
        let kernel = local_kernel();
        let options = local_coordinator(&kernel).options();
        assert_eq!(options.maximum_transfer_bytes(), 16);
        assert_eq!(options.chunk_bytes(), 2);
        assert_eq!(options.timeout(), Duration::from_secs(5));
        assert_eq!(options.maximum_rounds(), 2);
    }

    #[test]
    fn test_distributed_kernel_process_index() {
        let kernel = local_kernel();
        assert_eq!(local_coordinator(&kernel).process_index(), 0);
    }

    #[test]
    fn test_distributed_kernel_process_count() {
        let kernel = local_kernel();
        assert_eq!(local_coordinator(&kernel).process_count(), 1);
    }

    #[test]
    fn test_distributed_kernel_round() {
        let kernel = local_kernel();
        let mut coordinator = local_coordinator(&kernel);
        assert_eq!(coordinator.round(), 0);
        assert_eq!(
            coordinator.execute(vec![], &[0], Arc::new(AtomicBool::new(false))).unwrap_err(),
            DistributedKernelError::invalid("input count or source process routing differs from the kernel boundary"),
        );
        assert_eq!(coordinator.round(), 1);
    }

    #[test]
    fn test_distributed_kernel_execute() {
        let runtime = single_process_runtime();
        let kernel = local_kernel();
        let options = DistributedKernelOptions::new(4, Duration::from_secs(5)).unwrap().with_maximum_rounds(1).unwrap();
        let mut coordinator = DistributedKernel::new(&runtime, &kernel, options).unwrap();
        let input = scalar_input(kernel.session(), 42);
        let cancelled = Arc::new(AtomicBool::new(false));
        let output = coordinator.execute(vec![input.clone()], &[0], Arc::clone(&cancelled)).unwrap();
        assert_eq!(output.len(), 1);
        assert_eq!(scalar(&output[0]), 42);
        assert_eq!(scalar(&input), 42);
        assert_eq!(coordinator.round(), 1);
        assert_eq!(coordinator.coordination.terminal_ready(0, 0), Ok(true));
        assert!(matches!(
            runtime.key_value_store().try_get(&coordinator.coordination.key(0, 0, "input/0/manifest")),
            Err(PjrtError::NotFound { .. }),
        ));
        assert_eq!(
            coordinator.execute(vec![input], &[0], cancelled).unwrap_err(),
            DistributedKernelError::invalid("distributed kernel round limit exceeded"),
        );
        assert_eq!(coordinator.round(), 1);
    }

    #[test]
    fn test_distributed_kernel_execute_rejects_invalid_inputs_before_preflight() {
        let runtime = single_process_runtime();
        let kernel = local_kernel();
        let options = DistributedKernelOptions::new(16, Duration::from_secs(5)).unwrap();
        let mut coordinator = DistributedKernel::new(&runtime, &kernel, options).unwrap();
        let cancelled = Arc::new(AtomicBool::new(false));
        let session = kernel.session();
        let wrong_type =
            Array::from_host_buffer(session, ArrayType::scalar(DataType::F32), None, None, 1f32.to_ne_bytes()).unwrap();
        let wrong_memory = Array::from_host_buffer(
            session,
            ArrayType::scalar(DataType::I32).with_memory(Memory::Host { pinned: true }),
            None,
            None,
            42i32.to_ne_bytes(),
        )
        .unwrap();
        let foreign = scalar_input(&single_device_session(other_cpu_client(1)), 42);
        let mismatch =
            DistributedKernelError::invalid("local input type or placement differs from the loaded kernel boundary");
        assert_eq!(coordinator.execute(vec![wrong_type], &[0], Arc::clone(&cancelled)).unwrap_err(), mismatch);
        assert_eq!(coordinator.execute(vec![wrong_memory], &[0], Arc::clone(&cancelled)).unwrap_err(), mismatch);
        assert_eq!(
            coordinator.execute(vec![foreign], &[0], Arc::clone(&cancelled)).unwrap_err(),
            DistributedKernelError::invalid("local input belongs to a different PJRT client"),
        );
        let routing =
            DistributedKernelError::invalid("input count or source process routing differs from the kernel boundary");
        assert_eq!(coordinator.execute(vec![], &[0], Arc::clone(&cancelled)).unwrap_err(), routing);
        assert_eq!(coordinator.execute(vec![scalar_input(session, 42)], &[], cancelled).unwrap_err(), routing);
        assert_eq!(coordinator.round(), 5);
        for round in 0..coordinator.round() {
            assert!(matches!(
                runtime.key_value_store().try_get(&coordinator.coordination.key(round, 0, "preflight")),
                Err(PjrtError::NotFound { .. }),
            ));
        }
    }

    #[test]
    fn test_distributed_kernel_execute_reports_deadline_overflow() {
        let runtime = single_process_runtime();
        let kernel = local_kernel();
        let options = DistributedKernelOptions::new(4, Duration::MAX).unwrap();
        let mut coordinator = DistributedKernel::new(&runtime, &kernel, options).unwrap();
        let input = scalar_input(kernel.session(), 42);
        let error = coordinator.execute(vec![input], &[0], Arc::new(AtomicBool::new(false))).unwrap_err();
        assert_eq!(error, DistributedKernelError::invalid("coordination deadline overflow"));
        assert_eq!(coordinator.round(), 1);
        assert_eq!(
            coordinator.coordination.terminal_ready(0, 0),
            Err(DistributedKernelError::Participant { process: 0, message: error.to_string() }),
        );
    }

    #[test]
    #[ignore = "entry point of a process of a multi-process test"]
    fn test_distributed_kernel_execute_cancellation_cpu_process_helper() {
        run_as_kernel_process([1, 1], |process, runtime, kernel, options, input| {
            let mut coordinator = DistributedKernel::new(runtime, kernel, options).unwrap();
            let cancelled = Arc::new(AtomicBool::new(false));
            if process == 0 {
                cancelled.store(true, Ordering::Release);
            }
            let result = coordinator.execute(vec![input.clone()], &[1 - process], Arc::clone(&cancelled));
            if process == 0 {
                assert!(matches!(result, Err(DistributedKernelError::Cancelled)));
            } else {
                assert!(matches!(
                    result,
                    Err(DistributedKernelError::Participant { process: 0, message })
                        if message == "distributed kernel call cancelled",
                ));
            }

            // Round 1 cancels rank 0 after agreement while its remotely needed input is held on its execution fence,
            // stopping before `copy_to_host` and before any chunk or manifest is written to the key-value store.
            if process == 0 {
                let peer_manifest = coordinator.coordination.key(1, 1, "input/0/manifest");
                cancel_before_dispatch(&mut coordinator, input, 1, &peer_manifest);
                assert!(matches!(
                    runtime.key_value_store().try_get(&coordinator.coordination.key(1, 0, "input/0/0")),
                    Err(PjrtError::NotFound { .. }),
                ));
                assert!(matches!(
                    runtime.key_value_store().try_get(&coordinator.coordination.key(1, 0, "input/0/manifest")),
                    Err(PjrtError::NotFound { .. }),
                ));
            } else {
                let result = coordinator.execute(vec![input.clone()], &[0], cancelled);
                assert!(matches!(
                    result,
                    Err(DistributedKernelError::Participant { process: 0, message })
                        if message == "distributed kernel call cancelled",
                ));
            }
        });
    }

    #[test]
    fn test_distributed_kernel_execute_cancellation() {
        run_cpu_processes(
            concat!("kernels::distributed::tests::", "test_distributed_kernel_execute_cancellation_cpu_process_helper"),
            2,
        );
    }

    #[test]
    fn test_distributed_kernel_execute_local_cancellation() {
        let runtime = single_process_runtime();
        let kernel = local_kernel();
        let options = DistributedKernelOptions::new(16, Duration::from_secs(5)).unwrap().with_chunk_bytes(2).unwrap();
        let mut coordinator = DistributedKernel::new(&runtime, &kernel, options).unwrap();
        let input = scalar_input(kernel.session(), 42);

        // Locally routed execution observes cancellation before uploading or dispatching and records failure.
        let cancelled = Arc::new(AtomicBool::new(true));
        assert!(matches!(
            coordinator.execute(vec![input.clone()], &[0], cancelled),
            Err(DistributedKernelError::Cancelled),
        ));
        assert!(coordinator.previous.is_none());
        assert!(matches!(
            runtime.key_value_store().try_get(&coordinator.coordination.key(0, 0, "preflight")),
            Err(PjrtError::NotFound { .. }),
        ));
        assert!(matches!(
            runtime.key_value_store().try_get(&coordinator.coordination.key(0, 0, "input/0/manifest")),
            Err(PjrtError::NotFound { .. }),
        ));
        let failure = Err(DistributedKernelError::Participant {
            process: 0,
            message: "distributed kernel call cancelled".to_owned(),
        });
        assert_eq!(coordinator.coordination.terminal_ready(0, 0), failure);

        // Cancellation triggered after agreement while waiting on a pending input stops before upload or dispatch.
        let agreement_key = coordinator.coordination.key(1, 0, "agreement");
        cancel_before_dispatch(&mut coordinator, &input, 0, &agreement_key);
        assert_eq!(coordinator.round(), 2);
        assert!(matches!(
            runtime.key_value_store().try_get(&coordinator.coordination.key(1, 0, "input/0/0")),
            Err(PjrtError::NotFound { .. }),
        ));
        assert!(matches!(
            runtime.key_value_store().try_get(&coordinator.coordination.key(1, 0, "input/0/manifest")),
            Err(PjrtError::NotFound { .. }),
        ));
        assert_eq!(coordinator.coordination.terminal_ready(1, 0), failure);

        // An already expired deadline also stops locally routed execution before uploading or dispatching.
        let active = Arc::new(AtomicBool::new(false));
        assert!(matches!(
            coordinator.run(2, vec![input.clone()], &[0], &active, Instant::now()),
            Err(DistributedKernelError::Deadline),
        ));

        // A clean retry on the same coordinator still succeeds after pre-dispatch cancellation and deadline errors.
        let output = coordinator.execute(vec![input], &[0], active).unwrap();
        assert_eq!(coordinator.round(), 3);
        assert_eq!(scalar(&output[0]), 42);
    }

    #[test]
    #[ignore = "entry point of a process of a multi-process test"]
    fn test_distributed_kernel_execute_configuration_mismatch_cpu_process_helper() {
        run_as_kernel_process([1, 2], |process, runtime, kernel, options, input| {
            let mut coordinator = DistributedKernel::new(runtime, kernel, options).unwrap();
            let cancelled = Arc::new(AtomicBool::new(false));
            let expected = "participant kernel, options, or routing preflight mismatch";
            let result = coordinator.execute(vec![input.clone()], &[1 - process], Arc::clone(&cancelled));
            match result {
                Err(DistributedKernelError::Invalid { message }) => assert_eq!(message, expected),
                Err(DistributedKernelError::Participant { process: participant, message }) => {
                    assert_eq!(participant, 1 - process);
                    assert_eq!(message, format!("invalid distributed kernel call: {expected}"));
                }
                result => panic!("unexpected configuration result: {result:?}"),
            }
            assert!(coordinator.previous.is_none());
            let mut identities = Vec::new();
            for participant in 0..2 {
                let preflight = runtime
                    .key_value_store()
                    .get(&coordinator.coordination.key(0, participant, "preflight"), Duration::from_secs(5))
                    .unwrap();
                let preflight: KernelPreflight = serde_json::from_slice(&preflight).unwrap();
                let identity = hex::decode(&preflight.identity).unwrap();
                identities.push(serde_json::from_slice::<JsonValue>(&identity).unwrap());
                assert!(matches!(
                    runtime.key_value_store().try_get(&coordinator.coordination.key(
                        0,
                        participant,
                        "input/0/manifest",
                    )),
                    Err(PjrtError::NotFound { .. }),
                ));
            }
            // The actual loaded source semantics agree, and only the validated compiler binding identities differ.
            assert_eq!(identities[0][0], identities[1][0]);
            assert_ne!(identities[0][1], identities[1][1]);
        });
    }

    #[test]
    fn test_distributed_kernel_execute_configuration_mismatch() {
        run_cpu_processes(
            concat!(
                "kernels::distributed::tests::",
                "test_distributed_kernel_execute_configuration_mismatch_cpu_process_helper"
            ),
            2,
        );
    }

    #[test]
    #[ignore = "entry point of a process of a multi-process test"]
    fn test_distributed_kernel_execute_invalid_routing_cpu_process_helper() {
        run_as_kernel_process([1, 1], |process, runtime, kernel, options, input| {
            let mut coordinator = DistributedKernel::new(runtime, kernel, options).unwrap();
            let cancelled = Arc::new(AtomicBool::new(false));
            let source = if process == 0 { 2 } else { 0 };
            let result = coordinator.execute(vec![input.clone()], &[source], Arc::clone(&cancelled));
            if process == 0 {
                assert!(matches!(
                    result,
                    Err(DistributedKernelError::Invalid { message })
                        if message == "input count or source process routing differs from the kernel boundary",
                ));
            } else {
                assert!(matches!(
                    result,
                    Err(DistributedKernelError::Participant { process: 0, message })
                        if message == "invalid distributed kernel call: \
                            input count or source process routing differs from the kernel boundary",
                ));
            }
        });
    }

    #[test]
    fn test_distributed_kernel_execute_invalid_routing() {
        run_cpu_processes(
            concat!(
                "kernels::distributed::tests::",
                "test_distributed_kernel_execute_invalid_routing_cpu_process_helper"
            ),
            2,
        );
    }

    #[test]
    #[ignore = "entry point of a process of a multi-process test"]
    fn test_distributed_kernel_execute_order_mismatch_cpu_process_helper() {
        run_as_kernel_process([1, 1], |process, runtime, kernel, options, input| {
            let cancelled = Arc::new(AtomicBool::new(false));
            if process == 0 {
                runtime.reserve_key_prefix(COORDINATION_PROTOCOL);
            }
            let mut next = DistributedKernel::new(runtime, kernel, options).unwrap();
            assert!(matches!(
                next.execute(vec![input.clone()], &[process], Arc::clone(&cancelled)),
                Err(DistributedKernelError::Deadline),
            ));
        });
    }

    #[test]
    fn test_distributed_kernel_execute_order_mismatch() {
        run_cpu_processes(
            concat!(
                "kernels::distributed::tests::",
                "test_distributed_kernel_execute_order_mismatch_cpu_process_helper"
            ),
            2,
        );
    }

    #[test]
    #[ignore = "entry point of a process of a multi-process test"]
    fn test_distributed_kernel_execute_async_cpu_process_helper() {
        run_as_kernel_process([1, 1], |process, runtime, kernel, options, input| {
            let mut coordinator = DistributedKernel::new(runtime, kernel, options).unwrap();
            assert!(std::ptr::eq(coordinator.kernel(), kernel));
            assert_eq!(coordinator.options(), options);
            assert_eq!(coordinator.process_index(), process);
            assert_eq!(coordinator.process_count(), 2);
            assert_eq!(coordinator.round(), 0);

            let cancelled = Arc::new(AtomicBool::new(false));

            // Round 0 routes from the remote peer, publishing the input manifest to the key-value store.
            let pending =
                coordinator.execute_async(vec![input.clone()], &[1 - process], Arc::clone(&cancelled)).unwrap();
            assert_eq!(coordinator.round(), 1);
            assert_eq!(pending.is_ready(), Ok(false));
            let output = pending.r#await().unwrap();
            assert_eq!(scalar(&output[0]), 11 - process as i32);
            assert_eq!(scalar(input), 10 + process as i32);
            let manifest = runtime
                .key_value_store()
                .try_get(&coordinator.coordination.key(0, process, "input/0/manifest"))
                .unwrap();
            let transfer: KernelTransfer = serde_json::from_slice(&manifest).unwrap();
            let bytes = (10 + process as i32).to_ne_bytes();
            assert_eq!(transfer.size, bytes.len());
            assert_eq!(transfer.checksum.as_slice(), Sha256::digest(bytes).as_slice());

            // Round 1 uses local-only routing and must not publish the input manifest to the key-value store.
            let output = coordinator.execute(vec![input.clone()], &[process], Arc::clone(&cancelled)).unwrap();
            assert_eq!(coordinator.round(), 2);
            assert_eq!(scalar(&output[0]), 10 + process as i32);
            assert!(matches!(
                runtime.key_value_store().try_get(&coordinator.coordination.key(1, process, "input/0/manifest")),
                Err(PjrtError::NotFound { .. }),
            ));

            // Sequential `execute_async` calls await the previous pending completion before starting the next round.
            let first = coordinator.execute_async(vec![input.clone()], &[1 - process], Arc::clone(&cancelled)).unwrap();
            let second = coordinator.execute_async(vec![input.clone()], &[process], Arc::clone(&cancelled)).unwrap();
            assert_eq!(coordinator.round(), 4);
            assert_eq!(first.is_ready(), Ok(true));
            assert_eq!(second.is_ready(), Ok(false));
            assert_eq!(scalar(&first.r#await().unwrap()[0]), 11 - process as i32);
            assert_eq!(scalar(&second.r#await().unwrap()[0]), 10 + process as i32);

            // Both participants consume the same input. Only its owner downloads and publishes the bytes.
            let broadcast = coordinator.execute(vec![input.clone()], &[0], Arc::clone(&cancelled)).unwrap();
            assert_eq!(scalar(&broadcast[0]), 10);
            assert!(matches!(
                runtime.key_value_store().try_get(&coordinator.coordination.key(4, 1, "input/0/manifest")),
                Err(PjrtError::NotFound { .. }),
            ));

            let mut recreated = DistributedKernel::new(runtime, kernel, options).unwrap();
            assert_ne!(recreated.coordination.prefix, coordinator.coordination.prefix);
            let output = recreated.execute(vec![input.clone()], &[1 - process], Arc::clone(&cancelled)).unwrap();
            assert_eq!(scalar(&output[0]), 11 - process as i32);
        });
    }

    #[test]
    fn test_distributed_kernel_execute_async() {
        run_cpu_processes(
            concat!("kernels::distributed::tests::", "test_distributed_kernel_execute_async_cpu_process_helper"),
            2,
        );
    }

    #[test]
    fn test_distributed_kernel_execute_async_drains_previous_round() {
        let runtime = single_process_runtime();
        let kernel = local_kernel();
        let options = DistributedKernelOptions::new(16, Duration::from_secs(5)).unwrap();
        let mut coordinator = DistributedKernel::new(&runtime, &kernel, options).unwrap();
        let input = scalar_input(kernel.session(), 42);
        let cancelled = Arc::new(AtomicBool::new(false));

        // A newly returned execution reports pending readiness.
        let first = coordinator.execute_async(vec![input.clone()], &[0], Arc::clone(&cancelled)).unwrap();
        assert_eq!(first.is_ready(), Ok(false));

        // Submitting the next round drives the previous completion, making `first` ready before `r#await()`.
        let second = coordinator.execute_async(vec![input.clone()], &[0], Arc::clone(&cancelled)).unwrap();
        assert_eq!(first.is_ready(), Ok(true));
        assert_eq!(scalar(&first.r#await().unwrap()[0]), 42);
        assert_eq!(second.is_ready(), Ok(false));

        // Cancelling after dispatch fails completion and withholds outputs from both `is_ready()` and `r#await()`.
        // Submitting the next round drains `second` without reporting the failure of `second` on the new round.
        cancelled.store(true, Ordering::Release);
        assert_eq!(second.is_ready(), Ok(false));
        let third = coordinator.execute_async(vec![input], &[0], Arc::new(AtomicBool::new(false))).unwrap();
        assert_eq!(coordinator.round(), 3);
        assert!(matches!(
            second.is_ready(),
            Err(DistributedKernelError::Completion { message })
                if message.as_ref() == "distributed kernel call cancelled",
        ));
        assert!(matches!(
            second.r#await(),
            Err(DistributedKernelError::Completion { message })
                if message.as_ref() == "distributed kernel call cancelled",
        ));
        assert_eq!(scalar(&third.r#await().unwrap()[0]), 42);
    }

    #[test]
    #[ignore = "entry point of a process of a multi-process test"]
    fn test_distributed_kernel_execute_async_cancellation_after_dispatch_cpu_process_helper() {
        run_as_kernel_process([1, 1], |process, runtime, kernel, options, input| {
            let mut coordinator = DistributedKernel::new(runtime, kernel, options).unwrap();
            let cancelled = Arc::new(AtomicBool::new(false));
            let pending =
                coordinator.execute_async(vec![input.clone()], &[1 - process], Arc::clone(&cancelled)).unwrap();
            runtime
                .key_value_store()
                .put(format!("test-dispatched-{process}").as_bytes(), b"submitted")
                .unwrap();
            assert_eq!(
                runtime
                    .key_value_store()
                    .get(format!("test-dispatched-{}", 1 - process).as_bytes(), Duration::from_secs(5))
                    .unwrap(),
                b"submitted",
            );
            // Both native calls have been submitted, but neither completion has published readiness.
            assert!(matches!(
                runtime.key_value_store().try_get(&coordinator.coordination.key(0, process, "terminal")),
                Err(PjrtError::NotFound { .. }),
            ));
            if process == 0 {
                cancelled.store(true, Ordering::Release);
                runtime.key_value_store().put(b"test-cancel-requested", b"cancelled").unwrap();
            }
            assert_eq!(
                runtime.key_value_store().get(b"test-cancel-requested", Duration::from_secs(5)).unwrap(),
                b"cancelled",
            );
            let expected = if process == 0 {
                "distributed kernel call cancelled"
            } else {
                "distributed kernel participant 0 failed: distributed kernel call cancelled"
            };
            assert!(matches!(
                pending.r#await(),
                Err(DistributedKernelError::Completion { message }) if message.as_ref() == expected,
            ));
            let terminal = runtime
                .key_value_store()
                .get(&coordinator.coordination.key(0, 0, "terminal"), Duration::from_secs(5))
                .unwrap();
            assert_eq!(
                serde_json::from_slice::<KernelTerminal>(&terminal).unwrap().failure.as_deref(),
                Some("distributed kernel call cancelled"),
            );
        });
    }

    #[test]
    fn test_distributed_kernel_execute_async_cancellation_after_dispatch() {
        run_cpu_processes(
            concat!(
                "kernels::distributed::tests::",
                "test_distributed_kernel_execute_async_cancellation_after_dispatch_cpu_process_helper",
            ),
            2,
        );
    }

    #[test]
    #[ignore = "entry point of a process of a multi-process test"]
    fn test_distributed_kernel_execute_async_retry_after_asymmetric_failure_cpu_process_helper() {
        run_as_kernel_process([1, 1], |process, runtime, kernel, options, input| {
            let mut coordinator = DistributedKernel::new(runtime, kernel, options).unwrap();
            let expected_peer_failure = "distributed kernel participant 1 failed: distributed kernel call cancelled";

            // In round 0, rank 0 dispatches while rank 1 is held on its input fence and cancels
            // before dispatch. Rank 0 retains a pending completion handle while rank 1 does not.
            let cancelled = Arc::new(AtomicBool::new(false));
            if process == 0 {
                let pending =
                    coordinator.execute_async(vec![input.clone()], &[process], Arc::clone(&cancelled)).unwrap();
                assert_eq!(coordinator.round(), 1);
                assert!(coordinator.previous.is_some());
                runtime.key_value_store().put(b"test-asymmetric-round0-rank0-dispatched", b"dispatched").unwrap();
                assert!(matches!(
                    pending.r#await(),
                    Err(DistributedKernelError::Completion { message }) if message.as_ref() == expected_peer_failure,
                ));
            } else {
                cancel_before_dispatch(&mut coordinator, input, process, b"test-asymmetric-round0-rank0-dispatched");
                assert_eq!(coordinator.round(), 1);
            }

            // Both participants retry with the same coordinators and exchange their values.
            let output =
                coordinator.execute(vec![input.clone()], &[1 - process], Arc::new(AtomicBool::new(false))).unwrap();
            assert_eq!(coordinator.round(), 2);
            assert_eq!(scalar(&output[0]), 11 - process as i32);

            // Repeat the failure without awaiting rank 0's handle. The next round drains the pending work, and
            // the handle must still report the error from round 2.
            let round2_cancelled = Arc::new(AtomicBool::new(false));
            let round2_pending = if process == 0 {
                let pending =
                    coordinator.execute_async(vec![input.clone()], &[process], Arc::clone(&round2_cancelled)).unwrap();
                assert_eq!(coordinator.round(), 3);
                assert!(coordinator.previous.is_some());
                runtime.key_value_store().put(b"test-asymmetric-round2-rank0-dispatched", b"dispatched").unwrap();
                Some(pending)
            } else {
                cancel_before_dispatch(&mut coordinator, input, process, b"test-asymmetric-round2-rank0-dispatched");
                assert_eq!(coordinator.round(), 3);
                None
            };

            let output =
                coordinator.execute(vec![input.clone()], &[1 - process], Arc::new(AtomicBool::new(false))).unwrap();
            assert_eq!(coordinator.round(), 4);
            assert_eq!(scalar(&output[0]), 11 - process as i32);
            if let Some(pending) = round2_pending {
                assert!(matches!(
                    pending.is_ready(),
                    Err(DistributedKernelError::Completion { message }) if message.as_ref() == expected_peer_failure,
                ));
                assert!(matches!(
                    pending.r#await(),
                    Err(DistributedKernelError::Completion { message }) if message.as_ref() == expected_peer_failure,
                ));
            }
        });
    }

    #[test]
    fn test_distributed_kernel_execute_async_retry_after_asymmetric_failure() {
        run_cpu_processes(
            concat!(
                "kernels::distributed::tests::",
                "test_distributed_kernel_execute_async_retry_after_asymmetric_failure_cpu_process_helper"
            ),
            2,
        );
    }

    #[test]
    #[ignore = "entry point of a process of a multi-process test"]
    fn test_distributed_kernel_execute_async_dropped_completion_cpu_process_helper() {
        run_as_kernel_process([1, 1], |process, runtime, kernel, options, input| {
            let mut coordinator = DistributedKernel::new(runtime, kernel, options).unwrap();
            let cancelled = Arc::new(AtomicBool::new(false));
            let pending =
                coordinator.execute_async(vec![input.clone()], &[1 - process], Arc::clone(&cancelled)).unwrap();
            runtime
                .key_value_store()
                .put(format!("test-dropped-dispatched-{process}").as_bytes(), b"submitted")
                .unwrap();
            assert_eq!(
                runtime
                    .key_value_store()
                    .get(format!("test-dropped-dispatched-{}", 1 - process).as_bytes(), Duration::from_secs(5))
                    .unwrap(),
                b"submitted",
            );
            if process == 0 {
                drop(pending);
                drop(coordinator);
            } else {
                assert!(matches!(
                    pending.r#await(),
                    Err(DistributedKernelError::Completion { message })
                        if message.as_ref()
                            == "distributed kernel participant 0 failed: distributed kernel call cancelled",
                ));
            }
        });
    }

    #[test]
    fn test_distributed_kernel_execute_async_dropped_completion() {
        run_cpu_processes(
            concat!(
                "kernels::distributed::tests::",
                "test_distributed_kernel_execute_async_dropped_completion_cpu_process_helper"
            ),
            2,
        );
    }

    #[test]
    #[ignore = "entry point of a process of a multi-process test"]
    fn test_distributed_kernel_execute_async_immutable_readiness_cpu_process_helper() {
        run_as_kernel_process([1, 1], |process, runtime, kernel, options, input| {
            let mut coordinator = DistributedKernel::new(runtime, kernel, options).unwrap();

            // A peer can still fail after this process has published readiness.
            let cancelled = Arc::new(AtomicBool::new(false));
            let pending =
                coordinator.execute_async(vec![input.clone()], &[1 - process], Arc::clone(&cancelled)).unwrap();
            if process == 1 {
                let ready = runtime
                    .key_value_store()
                    .get(&coordinator.coordination.key(0, 0, "terminal"), Duration::from_secs(5))
                    .unwrap();
                assert_eq!(ready, br#"{"failure":null}"#);
                cancelled.store(true, Ordering::Release);
            }
            let expected = if process == 0 {
                "distributed kernel participant 1 failed: distributed kernel call cancelled"
            } else {
                "distributed kernel call cancelled"
            };
            assert!(matches!(
                pending.r#await(),
                Err(DistributedKernelError::Completion { message }) if message.as_ref() == expected,
            ));
            let ready = runtime
                .key_value_store()
                .get(&coordinator.coordination.key(0, 0, "terminal"), Duration::from_secs(5))
                .unwrap();
            assert_eq!(ready, br#"{"failure":null}"#);

            // Once process 0 has published readiness, its own cancellation cannot revoke it. Hold process 1
            // at the barrier until the cancellation request so both processes must observe success.
            let cancelled = Arc::new(AtomicBool::new(false));
            let pending =
                coordinator.execute_async(vec![input.clone()], &[1 - process], Arc::clone(&cancelled)).unwrap();
            let terminal = coordinator.coordination.key(1, 0, "terminal");
            let marker = b"test-cancelled-after-readiness";
            std::thread::scope(|scope| {
                if process == 0 {
                    scope.spawn(|| {
                        let store = runtime.key_value_store();
                        assert_eq!(store.get(&terminal, options.timeout()).unwrap(), br#"{"failure":null}"#);
                        cancelled.store(true, Ordering::Release);
                        store.put(marker, b"done").unwrap();
                    });
                } else {
                    assert_eq!(runtime.key_value_store().get(marker, options.timeout()).unwrap(), b"done");
                }
                let outputs = pending.r#await().unwrap();
                assert_eq!(scalar(&outputs[0]), 10 + (1 - process) as i32);
            });
        });
    }

    #[test]
    fn test_distributed_kernel_execute_async_immutable_readiness() {
        run_cpu_processes(
            concat!(
                "kernels::distributed::tests::",
                "test_distributed_kernel_execute_async_immutable_readiness_cpu_process_helper"
            ),
            2,
        );
    }

    #[test]
    fn test_validate_kernel_participants() {
        let client = execution_client();
        let devices = client
            .addressable_devices()
            .unwrap()
            .iter()
            .map(Device::from_pjrt)
            .collect::<Result<Vec<_>, _>>()
            .unwrap();
        let mesh = DeviceMesh::new(
            LogicalMesh::new(vec![MeshAxis::new("device", devices.len(), MeshAxisType::Auto).unwrap()]).unwrap(),
            devices,
        )
        .unwrap();
        assert_eq!(validate_kernel_participants(client, &mesh), Ok(()));
    }

    #[test]
    fn test_validate_kernel_participants_multiple_local_devices() {
        let client = cpu_client(2);
        let devices = client
            .addressable_devices()
            .unwrap()
            .iter()
            .map(Device::from_pjrt)
            .collect::<Result<Vec<_>, _>>()
            .unwrap();
        assert_eq!(devices.len(), 2);
        let mesh = DeviceMesh::new(
            LogicalMesh::new(vec![MeshAxis::new("device", 2, MeshAxisType::Auto).unwrap()]).unwrap(),
            devices,
        )
        .unwrap();
        assert_eq!(validate_kernel_participants(client, &mesh), Ok(()));
    }

    #[test]
    fn test_validate_kernel_participants_remote_process() {
        let client = execution_client();
        let device = client.addressable_devices().unwrap().remove(0);
        let mesh = DeviceMesh::new(
            LogicalMesh::new(vec![]).unwrap(),
            vec![Device::new(device.id().unwrap(), client.process_index().unwrap() + 1)],
        )
        .unwrap();
        let expected =
            "cross-process kernel execution requires a qualified collective ordering and completion contract";
        assert!(matches!(
            validate_kernel_participants(client, &mesh),
            Err(KernelCallError::Invalid { message }) if message == expected,
        ));
    }

    #[test]
    fn test_validate_kernel_participants_nonaddressable_device() {
        let client = execution_client();
        let mesh = DeviceMesh::new(
            LogicalMesh::new(vec![]).unwrap(),
            vec![Device::new(usize::MAX, client.process_index().unwrap())],
        )
        .unwrap();
        let expected = "kernel execution requires every mesh device to be addressable by the submitting client";
        assert!(matches!(
            validate_kernel_participants(client, &mesh),
            Err(KernelCallError::Invalid { message }) if message == expected,
        ));
    }

    #[test]
    fn test_kernel_coordination_receive_input() {
        let coordination = local_coordination();
        let store = coordination.runtime.key_value_store();
        let cancelled = AtomicBool::new(false);
        let deadline = Instant::now() + coordination.options.timeout();
        let manifest = KernelTransfer { size: 4, checksum: Sha256::digest(b"abcd").into() };
        coordination.put_json(0, 0, "input/1/manifest", &manifest).unwrap();
        assert_eq!(
            coordination.receive_input(0, 0, 1, 5, &cancelled, deadline),
            Err(DistributedKernelError::invalid("received input size differs from its canonical type")),
        );
        store.put(&coordination.key(0, 0, "input/1/0"), b"abc").unwrap();
        store.put(&coordination.key(0, 0, "input/1/1"), b"d").unwrap();
        assert_eq!(coordination.receive_input(0, 0, 1, 4, &cancelled, deadline), Ok(b"abcd".to_vec()));

        // A short final chunk is valid only when it completes the declared transfer exactly.
        coordination.put_json(1, 0, "input/1/manifest", &manifest).unwrap();
        store.put(&coordination.key(1, 0, "input/1/0"), b"abc").unwrap();
        store.put(&coordination.key(1, 0, "input/1/1"), b"de").unwrap();
        assert_eq!(
            coordination.receive_input(1, 0, 1, 4, &cancelled, deadline),
            Err(DistributedKernelError::invalid("received input chunk has the wrong length")),
        );

        coordination.put_json(2, 0, "input/1/manifest", &manifest).unwrap();
        store.put(&coordination.key(2, 0, "input/1/0"), b"abc").unwrap();
        store.put(&coordination.key(2, 0, "input/1/1"), b"x").unwrap();
        assert_eq!(
            coordination.receive_input(2, 0, 1, 4, &cancelled, deadline),
            Err(DistributedKernelError::invalid("received input checksum mismatch")),
        );
    }

    #[test]
    fn test_kernel_coordination_terminal_ready() {
        let coordination = local_coordination();
        let store = coordination.runtime.key_value_store();
        assert_eq!(coordination.terminal_ready(0, 0), Ok(false));
        store.put(&coordination.key(0, 0, "terminal"), br#"{"failure":null}"#).unwrap();
        assert_eq!(coordination.terminal_ready(0, 0), Ok(true));
        store.put(&coordination.key(1, 0, "terminal"), br#"{"failure":"cancelled"}"#).unwrap();
        assert_eq!(
            coordination.terminal_ready(1, 0),
            Err(DistributedKernelError::Participant { process: 0, message: "cancelled".to_owned() }),
        );

        // A missing status must never count as a successful fence.
        store.put(&coordination.key(2, 0, "terminal"), b"{}").unwrap();
        assert!(matches!(
            coordination.terminal_ready(2, 0),
            Err(DistributedKernelError::Serialization(error)) if error.is_data(),
        ));
        store.put(&coordination.key(3, 0, "terminal"), &vec![0; MAXIMUM_TERMINAL_BYTES + 1]).unwrap();
        assert_eq!(
            coordination.terminal_ready(3, 0),
            Err(DistributedKernelError::invalid("terminal metadata exceeds its size budget")),
        );
        store.put(&coordination.key(4, 0, "terminal"), b"[null]").unwrap();
        assert_eq!(
            coordination.terminal_ready(4, 0),
            Err(DistributedKernelError::invalid("terminal metadata must be a JSON object")),
        );
    }

    #[test]
    fn test_kernel_preflight_metadata_budget() {
        // Identity and execution keys at their 64 KiB limits both fit in one encoded metadata record.
        let preflight = KernelPreflight {
            process: 255,
            processes: 256,
            identity: hex::encode(vec![0xffu8; 64 * 1024]),
            execution: hex::encode(vec![0xffu8; 64 * 1024]),
            sizes: vec![1024 * 1024; 64],
            sources: vec![255; 64],
            options: DistributedKernelOptions::new(64 * 1024 * 1024, Duration::from_secs(5)).unwrap(),
        };
        assert!(serde_json::to_vec(&preflight).unwrap().len() <= MAXIMUM_METADATA_BYTES);
    }
}
