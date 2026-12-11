//! Coordinated multi-process execution of ahead-of-time loaded kernels through explicit host transfers.
//!
//! [`DistributedKernel`] executes one [`LoadedKernel`] per round across every process of a [`DistributedRuntime`],
//! using the runtime's key-value store for preflight agreement, bounded input transfers, and terminal completion
//! barriers. Each participant invokes the same kernel in the same order and supplies its complete local input vector
//! together with a routing slice identifying which process provides each input.
//!
//! Only inputs selected by at least one remote participant are downloaded and published to the key-value store.
//! Locally sourced inputs are copied directly into fresh device buffers without round-tripping through the store, so
//! functional read-write aliases never mutate the caller's inputs. [`DistributedKernel::execute_async`] returns a
//! [`DistributedKernelExecution`] that withholds output arrays until every participant completes the collective
//! readiness barrier. [`DistributedKernelOptions`] bounds the byte budget, chunk size, coordination timeout, and round
//! count for each coordinator. [`validate_kernel_participants`] enforces single-process addressable participant
//! placement before native submission, and [`DistributedKernelError`] reports configuration, coordination, transfer,
//! and execution failures.

use std::collections::HashSet;
use std::fmt::{Debug, Formatter};
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, TryLockError};
use std::time::{Duration, Instant};

use ryft_core::{ArrayAddressing, Device, DeviceMesh, Typed};
use ryft_pjrt::{Client, Execution as PjrtExecution, ExecutionFence, KeyValueStore, Layout};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::execution::validate_input_type;
use crate::kernels::KernelCallError;
use crate::kernels::aot::{KernelAotError, LoadedKernel};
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
    Reporting { failure: String, reporting: ryft_pjrt::Error },

    #[error("distributed kernel completion failed: {message}")]
    Completion { message: Arc<str> },

    #[error(transparent)]
    Pjrt(#[from] ryft_pjrt::Error),

    #[error(transparent)]
    Aot(#[from] KernelAotError),

    #[error(transparent)]
    Xla(#[from] Error),

    #[error(transparent)]
    Serialization(Arc<serde_json::Error>),

    #[error(transparent)]
    KernelCall(#[from] KernelCallError),
}

impl DistributedKernelError {
    /// Constructs an exact diagnostic for a contract owned by coordination.
    fn invalid(message: impl Into<String>) -> Self {
        Self::Invalid { message: message.into() }
    }
}

impl From<serde_json::Error> for DistributedKernelError {
    fn from(error: serde_json::Error) -> Self {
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
            (Self::Aot(left), Self::Aot(right)) => left == right,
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
            Self::Aot(error) => error.hash(state),
            Self::Xla(error) => error.hash(state),
            Self::Serialization(error) => Arc::as_ptr(error).hash(state),
            Self::KernelCall(error) => error.hash(state),
        }
    }
}

/// Coordination protocol of [`DistributedKernel`], which starts the key of every record that a coordinator stores.
const COORDINATION_PROTOCOL: &str = "ryft/kernel-host/v1/";

/// Maximum encoded byte length of coordination metadata records (i.e., preflight, agreement, and transfer manifests).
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
    /// Maximum bytes published by each participant in one round.
    maximum_transfer_bytes: usize,

    /// Maximum bytes in one key-value chunk before the store's hexadecimal transport encoding.
    chunk_bytes: usize,

    /// Coordination deadline, which is checked between native operations and cannot interrupt a native wait.
    timeout: Duration,

    /// Maximum rounds whose retained input chunks this coordinator can publish.
    maximum_rounds: u64,
}

impl DistributedKernelOptions {
    /// Creates bounded host transport options. Byte budgets are positive and cannot exceed 64 MiB per participant.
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

    /// Returns the coordination deadline, which never interrupts a native wait.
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
/// pending [`DistributedKernelExecution`]. Inputs are copied into fresh invocation buffers, including locally sourced
/// inputs, so functional read-write aliases cannot mutate the caller's inputs. External reference slots and observable
/// I/O are forbidden. Kernel assertions retain their native failure semantics. Native multi-process meshes and PJRT
/// collective support are not implied.
///
/// Outputs remain private until every participant advertises a successful native fence. This proves completion, not
/// atomic delivery to every host, because a network failure after readiness may prevent one process from receiving an
/// output already visible elsewhere. Cancellation cannot revoke a returned immutable output or abort submitted device
/// work. The runtime, the loaded kernel, and their client and session resources must outlive this coordinator.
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
    previous: Option<Arc<KernelCompletion>>,
}

impl<'o> DistributedKernel<'o> {
    /// Creates one coordinator over a loaded stateless kernel and a distributed runtime. The initial transport supports
    /// one fully addressable device per participant and static array boundaries.
    ///
    /// Every construction attempt reserves one coordination prefix ordinal on `runtime` before local validation, so a
    /// local validation failure on one participant never desynchronizes the prefix ordinal of subsequent coordinators
    /// across participants.
    ///
    /// # Errors
    ///
    /// Returns [`DistributedKernelError::Invalid`] if the kernel's device mesh, input shapes or storage, identity size,
    /// byte or chunk budgets, live execution facts, or runtime coordinates violate the transport contract. Also
    /// propagates [`DistributedKernelError::Aot`], [`DistributedKernelError::KernelCall`], and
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

    /// Returns the number of rounds started by this coordinator so far.
    #[inline]
    pub fn round(&self) -> u64 {
        self.round
    }

    /// Submits a distributed call via [`Self::execute_async`] and waits for globally ready functional outputs.
    ///
    /// # Errors
    ///
    /// Returns any error produced by [`Self::execute_async`] or by awaiting the returned
    /// [`DistributedKernelExecution`].
    pub fn execute(
        &mut self,
        inputs: Vec<Array>,
        sources: &[usize],
        cancelled: Arc<AtomicBool>,
    ) -> Result<Vec<Array>, DistributedKernelError> {
        self.execute_async(inputs, sources, cancelled)?.r#await()
    }

    /// Starts a call after bounded host preflight and transfers, returning a pending [`DistributedKernelExecution`].
    /// Outputs remain private inside the returned handle until all participants complete successfully and the caller
    /// awaits it. A later call first drains the previous pending round's native fence and collective barrier so rounds
    /// cannot overtake one another, without re-reporting a failure from that prior round (its own
    /// [`DistributedKernelExecution`] handle retains and reports that outcome). This keeps every participant aligned on
    /// the same round counter on retry, whether an earlier round failed before or after dispatch. Dropping the
    /// coordinator and all completion handles drains native work and reports abandonment, while dropping only the
    /// returned handle does not cancel work retained by the coordinator.
    ///
    /// # Errors
    ///
    /// Returns [`DistributedKernelError::Invalid`] if the round limit is reached or the inputs, routing, or peer
    /// preflight records violate the kernel contract, [`DistributedKernelError::Cancelled`] or
    /// [`DistributedKernelError::Deadline`] if cooperative cancellation or the deadline triggers before dispatch,
    /// [`DistributedKernelError::Participant`] if another participant reported a failure,
    /// [`DistributedKernelError::Reporting`] if reporting a local failure to the key-value store also failed,
    /// [`DistributedKernelError::Pjrt`] if a PJRT device transfer or key-value store operation fails,
    /// [`DistributedKernelError::Aot`] if invoking the loaded kernel fails, [`DistributedKernelError::Xla`] if
    /// uploading or synchronizing input buffers fails, or [`DistributedKernelError::Serialization`] if encoding or
    /// decoding coordination metadata fails.
    pub fn execute_async(
        &mut self,
        inputs: Vec<Array>,
        sources: &[usize],
        cancelled: Arc<AtomicBool>,
    ) -> Result<DistributedKernelExecution, DistributedKernelError> {
        if let Some(previous) = self.previous.take() {
            // Drain the prior round's native fence and collective barrier so this round cannot overtake it, without
            // re-reporting the prior round's failure here (its own `DistributedKernelExecution` handle retains and
            // reports that outcome). This keeps every participant on the same round counter on retry even when one
            // rank failed before dispatch and another failed after dispatch.
            previous.drain();
        }
        if self.round >= self.coordination.options.maximum_rounds {
            return Err(DistributedKernelError::invalid("distributed kernel round limit exceeded"));
        }
        let round = self.round;
        let next_round = round
            .checked_add(1)
            .ok_or_else(|| DistributedKernelError::invalid("kernel round counter overflow"))?;
        let deadline = Instant::now()
            .checked_add(self.coordination.options.timeout)
            .ok_or_else(|| DistributedKernelError::invalid("coordination deadline overflow"))?;
        self.round = next_round;
        let execution = match self.run(round, inputs, sources, &cancelled, deadline) {
            Ok(execution) => execution,
            Err(error @ DistributedKernelError::Participant { .. }) => return Err(error),
            Err(error) => return Err(self.coordination.report_failure(round, error)),
        };
        let outputs = execution.output().clone();
        let completion = Arc::new(KernelCompletion {
            coordination: Arc::clone(&self.coordination),
            round,
            deadline,
            fence: execution.fence().clone(),
            cancelled,
            terminal: Mutex::new(None),
        });
        self.previous = Some(Arc::clone(&completion));
        Ok(DistributedKernelExecution { outputs, completion })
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
        self.coordination.put_json(round, self.coordination.process, "preflight", &manifest)?;
        let mut agreement = Sha256::new();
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
            // Publish the local copy before exchanging bytes with the other ranks.
            drop(work);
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
                    #[cfg(test)]
                    tests::notify_input_chunk_published(index, chunk);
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
                let manifest: KernelTransfer = serde_json::from_slice(&self.coordination.wait(
                    round,
                    process,
                    &format!("input/{index}/manifest"),
                    MAXIMUM_METADATA_BYTES,
                    cancelled,
                    deadline,
                )?)?;
                if manifest.size != self.sizes[index] {
                    return Err(DistributedKernelError::invalid("received input size differs from its canonical type"));
                }
                let mut bytes = Vec::with_capacity(manifest.size);
                for chunk in 0..manifest.size.div_ceil(self.coordination.options.chunk_bytes) {
                    let value = self.coordination.wait(
                        round,
                        process,
                        &format!("input/{index}/{chunk}"),
                        self.coordination.options.chunk_bytes,
                        cancelled,
                        deadline,
                    )?;
                    let expected = (manifest.size - bytes.len()).min(self.coordination.options.chunk_bytes);
                    if value.len() != expected {
                        return Err(DistributedKernelError::invalid("received input chunk has the wrong length"));
                    }
                    bytes.extend_from_slice(&value);
                }
                if Sha256::digest(&bytes).as_slice() != manifest.checksum {
                    return Err(DistributedKernelError::invalid("received input checksum mismatch"));
                }
                bytes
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

/// Pending handle for one submitted [`DistributedKernel`] round.
///
/// The local output arrays remain inaccessible until [`Self::r#await`](Self::await) observes the collective readiness
/// barrier across every participant. Starting a later round on the owning [`DistributedKernel`] drains this round's
/// native fence and collective barrier and caches its terminal outcome on this handle without re-reporting a prior
/// failure on the new call, so [`Self::is_ready`] and [`Self::r#await`](Self::await) still report this round's
/// outcome. Dropping this handle alone does not cancel work that the owning [`DistributedKernel`] still retains, while
/// dropping both this handle and the coordinator drains the native fence and reports abandonment to peers.
#[must_use = "distributed kernel completion and outputs are observed by awaiting this execution"]
pub struct DistributedKernelExecution {
    /// Local output arrays withheld until every participant advertises successful native completion.
    outputs: Vec<Array>,

    /// Collective readiness completion shared with the submitting coordinator.
    completion: Arc<KernelCompletion>,
}

impl DistributedKernelExecution {
    /// Checks whether the collective completion barrier has already recorded a terminal result, without blocking or
    /// issuing synchronous network requests. Returns `Ok(false)` while completion is still pending, `Ok(true)` once
    /// the collective barrier has succeeded, or the cached failure.
    ///
    /// # Errors
    ///
    /// Returns [`DistributedKernelError::Completion`] if the collective completion barrier has already failed.
    #[inline]
    pub fn is_ready(&self) -> Result<bool, DistributedKernelError> {
        self.completion.is_ready().map_err(|message| DistributedKernelError::Completion { message })
    }

    /// Waits for the local native fence and the collective readiness barrier across every participant, releasing the
    /// output arrays only after the whole round succeeds.
    ///
    /// # Errors
    ///
    /// Returns [`DistributedKernelError::Completion`] if local execution fails, cooperative cancellation or the
    /// coordination deadline triggers before local readiness is published, another participant reports a failure, or
    /// reading or publishing terminal coordination metadata fails.
    #[inline]
    pub fn r#await(self) -> Result<Vec<Array>, DistributedKernelError> {
        self.completion.r#await().map_err(|message| DistributedKernelError::Completion { message })?;
        Ok(self.outputs)
    }
}

impl Debug for DistributedKernelExecution {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("DistributedKernelExecution")
            .field("output_count", &self.outputs.len())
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
    /// Maximum bytes published by each participant in one round.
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
            self.validate_progress(cancelled, deadline)?;
            for participant in 0..self.processes {
                match self.runtime.key_value_store().try_get(&self.key(round, participant, "terminal")) {
                    Ok(bytes) => {
                        if bytes.len() > MAXIMUM_TERMINAL_BYTES {
                            return Err(DistributedKernelError::invalid("terminal metadata exceeds its size budget"));
                        }
                        let terminal: KernelTerminal = serde_json::from_slice(&bytes)?;
                        if let Some(message) = terminal.failure {
                            return Err(DistributedKernelError::Participant { process: participant, message });
                        }
                    }
                    Err(ryft_pjrt::Error::NotFound { .. }) => (),
                    Err(error) => return Err(error.into()),
                }
            }
            match self.runtime.key_value_store().try_get(&self.key(round, process, suffix)) {
                Ok(bytes) => {
                    if bytes.len() > maximum_bytes {
                        return Err(DistributedKernelError::invalid(
                            "received coordination value exceeds its size budget",
                        ));
                    }
                    return Ok(bytes);
                }
                Err(ryft_pjrt::Error::NotFound { .. }) => {
                    let remaining = deadline.saturating_duration_since(Instant::now());
                    if !remaining.is_zero() {
                        std::thread::sleep(Duration::from_millis(2).min(remaining));
                    }
                }
                Err(error) => return Err(error.into()),
            }
        }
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

/// A local native terminal state. An absent error means the full execution fence completed successfully.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct KernelTerminal {
    /// Absent only after the whole execution completed successfully.
    failure: Option<String>,
}

/// Native completion plus owned host coordination. Outputs remain private in [`DistributedKernelExecution`].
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
            if Instant::now() >= self.deadline {
                return Err(DistributedKernelError::Deadline);
            }
            for (process, is_ready) in ready.iter_mut().enumerate() {
                if *is_ready {
                    continue;
                }
                match self
                    .coordination
                    .runtime
                    .key_value_store()
                    .try_get(&self.coordination.key(self.round, process, "terminal"))
                {
                    Ok(bytes) => {
                        if bytes.len() > MAXIMUM_TERMINAL_BYTES {
                            return Err(DistributedKernelError::invalid("terminal metadata exceeds its size budget"));
                        }
                        let terminal: KernelTerminal = serde_json::from_slice(&bytes)?;
                        if let Some(message) = terminal.failure {
                            return Err(DistributedKernelError::Participant { process, message });
                        }
                        *is_ready = true;
                        pending -= 1;
                    }
                    Err(ryft_pjrt::Error::NotFound { .. }) => (),
                    Err(error) => return Err(error.into()),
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

    /// Waits for the native fence and collective barrier, returning the cached terminal outcome.
    fn r#await(&self) -> Result<(), Arc<str>> {
        self.ensure_terminal().as_ref().expect("distributed completion terminal populated").clone()
    }

    /// Drains the native fence and collective barrier, caching the terminal outcome without returning it.
    fn drain(&self) {
        drop(self.ensure_terminal());
    }

    /// Returns the cached terminal status without blocking or issuing synchronous network requests.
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
    use std::cell::RefCell;
    use std::collections::HashMap;
    use std::io;

    use pretty_assertions::assert_eq;
    use ryft_core::{
        ArrayType, CustomCallOperation, DataType, Error as CoreError, LogicalMesh, Memory, MeshAxis, MeshAxisType,
        ProgramError, ReferenceRead, ReferenceWrite,
    };
    use ryft_kernels::{
        Grid, KernelCallOperation, KernelCompilationError, KernelCompiler, KernelDefinition, KernelParameterAccess,
        KernelSchedule, NoKernelExtension, VerifiedKernel, whole_array_parameter,
    };
    use ryft_pjrt::{ClientOptions, CpuClientOptions, load_cpu_plugin};

    use crate::distributed::tests::{run_cpu_processes, test_process};
    use crate::kernels::KernelCustomCallAdapter;
    use crate::kernels::aot::KernelAotBundle;
    use crate::kernels::aot::tests::executable_bundle;
    use crate::kernels::staging::{KernelCompilerBinding, KernelTarget};
    use crate::kernels::tests::binding;
    use crate::tests::{
        ADD_ONE_CUSTOM_CALL_TARGET, cpu_client, ensure_add_one_handler_registered, execution_client, hash_of,
        loopback_address, other_cpu_client,
    };
    use crate::{CompilationOptions, Platform, Session};

    use super::*;

    type InputChunkPublishHook = Box<dyn FnMut(usize, usize)>;

    thread_local! {
        /// Optional test-only callback invoked synchronously immediately after an input chunk is written to the
        /// coordination key-value store, allowing deterministic cancellation tests between consecutive chunks.
        static ON_INPUT_CHUNK_PUBLISHED: RefCell<Option<InputChunkPublishHook>> = RefCell::new(None);
    }

    /// Invokes the thread-local input-chunk publication test hook, if installed.
    pub(super) fn notify_input_chunk_published(input_index: usize, chunk_index: usize) {
        ON_INPUT_CHUNK_PUBLISHED.with(|hook| {
            if let Some(callback) = hook.borrow_mut().as_mut() {
                callback(input_index, chunk_index);
            }
        });
    }

    /// Scoped guard that installs a thread-local input-chunk publication test hook and clears it on drop.
    struct InputChunkPublishHookGuard;

    impl InputChunkPublishHookGuard {
        fn install(callback: impl FnMut(usize, usize) + 'static) -> Self {
            ON_INPUT_CHUNK_PUBLISHED.with(|hook| {
                *hook.borrow_mut() = Some(Box::new(callback));
            });
            Self
        }
    }

    impl Drop for InputChunkPublishHookGuard {
        fn drop(&mut self) {
            ON_INPUT_CHUNK_PUBLISHED.with(|hook| {
                *hook.borrow_mut() = None;
            });
        }
    }

    /// Inert test target accepting every execution fact.
    struct TestTarget;

    /// Inert test compiler emitting a caller-supplied configuration key.
    struct TestCompiler(Vec<u8>);

    /// Inert test adapter emitting a custom call for a caller-supplied target name.
    struct TestAdapter(&'static str);

    impl KernelTarget for TestTarget {
        fn admit_execution(&self, facts: &KernelExecutionFacts) -> Result<(), KernelCallError> {
            let _ = facts;
            Ok(())
        }
    }

    impl KernelCompiler<NoKernelExtension> for TestCompiler {
        type Target = TestTarget;
        type Options = ();
        type Output = ();
        type Error = io::Error;

        fn admit(
            &self,
            kernel: &VerifiedKernel<'_, NoKernelExtension>,
            target: &Self::Target,
            options: &Self::Options,
            schedule: &KernelSchedule,
        ) -> Result<(), KernelCompilationError<Self::Error>> {
            let _ = (kernel, target, options, schedule);
            Ok(())
        }

        fn configuration_key(
            &self,
            target: &Self::Target,
            options: &Self::Options,
            schedule: &KernelSchedule,
        ) -> Result<Vec<u8>, KernelCompilationError<Self::Error>> {
            let _ = (target, options, schedule);
            Ok(self.0.clone())
        }

        fn compile(
            &self,
            kernel: &VerifiedKernel<'_, NoKernelExtension>,
            target: &Self::Target,
            options: &Self::Options,
            schedule: &KernelSchedule,
        ) -> Result<Self::Output, KernelCompilationError<Self::Error>> {
            let _ = (kernel, target, options, schedule);
            Ok(())
        }
    }

    impl KernelCustomCallAdapter<(), NoKernelExtension> for TestAdapter {
        fn configuration_key(&self) -> Result<Vec<u8>, KernelCallError> {
            Ok(self.0.as_bytes().to_vec())
        }

        fn custom_call(
            &self,
            kernel: &VerifiedKernel<'_, NoKernelExtension>,
            output: &(),
        ) -> Result<CustomCallOperation, KernelCallError> {
            let _ = output;
            let outputs = kernel
                .definition()
                .operation()
                .output_types()
                .into_iter()
                .map(|r#type| <&ArrayType>::try_from(&r#type).cloned())
                .collect::<Result<Vec<_>, _>>()?;
            Ok(CustomCallOperation::new(self.0, outputs))
        }
    }

    /// Produces a real scalar identity loaded on the CPU through the AOT persistence fixture.
    fn loaded(session: &Session, mesh: &DeviceMesh, compiler_options: u32) -> LoadedKernel {
        let compiler = binding(compiler_options);
        executable_bundle(session, mesh, DataType::I32, false, &compiler)
            .load(session, &compiler, mesh)
            .unwrap()
    }

    /// Produces a loaded `u8[length]` kernel on the CPU through [`KernelAotBundle::compile`].
    fn loaded_byte_vector_kernel(
        session: &Session,
        mesh: &DeviceMesh,
        length: usize,
        compiler_key: &[u8],
    ) -> LoadedKernel {
        ensure_add_one_handler_registered(session.client()).unwrap();
        let r#type = ArrayType::new_static(DataType::U8, [length]);
        let call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                whole_array_parameter(r#type.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                whole_array_parameter(r#type, KernelParameterAccess::WriteOnly).unwrap(),
            ],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let value = references[0].read()?;
            references[1].write(&value)
        })
        .unwrap();
        let compiler = KernelCompilerBinding::new(
            TestCompiler(compiler_key.to_vec()),
            TestTarget,
            (),
            KernelSchedule::default(),
            TestAdapter(ADD_ONE_CUSTOM_CALL_TARGET),
            1,
        )
        .unwrap();
        KernelAotBundle::compile(
            &definition,
            session,
            CompilationOptions::new(mesh.clone()).with_kernel_compiler_binding(compiler.clone()),
            1,
        )
        .unwrap()
        .load(session, &compiler, mesh)
        .unwrap()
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

    /// Runs `check` in one of the two CPU processes of a distributed kernel test (refer to [`run_cpu_processes`]), and
    /// returns immediately in a process that no launcher started. `check` receives the index of its process, the
    /// runtime of the job, a scalar identity kernel that is loaded with the compiler options of its process in
    /// `compiler_options`, the options of its coordinators, and a scalar input that holds `10 + process`. Both
    /// processes stay connected until each of them has finished its check, and the input must still hold its value
    /// then.
    fn run_as_kernel_process(
        compiler_options: [u32; 2],
        check: impl FnOnce(usize, &DistributedRuntime, &LoadedKernel, DistributedKernelOptions, &Array),
    ) {
        let Some((process, address)) = test_process() else {
            return;
        };
        let plugin = load_cpu_plugin().unwrap();
        let runtime = DistributedRuntime::initialize(&plugin, &address, 2, process).unwrap();
        let client = Platform::Cpu
            .client(Some(ClientOptions::CPU(CpuClientOptions { device_count: Some(1), ..Default::default() })))
            .unwrap();
        let mesh = DeviceMesh::new(
            LogicalMesh::new(vec![]).unwrap(),
            vec![Device::from_pjrt(client.addressable_devices().unwrap().remove(0)).unwrap()],
        )
        .unwrap();
        let session = Session::builder().client(client).build().unwrap().with_device_mesh(mesh.clone());
        let kernel = loaded(&session, &mesh, compiler_options[process]);
        let options = DistributedKernelOptions::new(16, Duration::from_secs(5)).unwrap().with_chunk_bytes(2).unwrap();
        let input = Array::from_host_buffer(
            &session,
            ArrayType::scalar(DataType::I32),
            mesh.clone(),
            None,
            (10 + process as i32).to_ne_bytes(),
        )
        .unwrap();
        check(process, &runtime, &kernel, options, &input);
        assert_eq!(scalar(&input), 10 + process as i32);
        let finished = |process: usize| format!("test-kernel-finished-{process}");
        let store = runtime.key_value_store();
        store.put(finished(process).as_bytes(), b"done").unwrap();
        assert_eq!(store.get(finished(1 - process).as_bytes(), Duration::from_secs(10)).unwrap(), b"done");
    }

    #[test]
    fn test_distributed_kernel_error() {
        let reporting_pjrt = ryft_pjrt::Error::unavailable("store down");
        let pjrt_error = ryft_pjrt::Error::invalid_argument("bad pjrt");
        let aot_error = KernelAotError::Invalid { message: "bad bundle".to_owned() };
        let xla_error = Error::from(ProgramError::PoisonedValue);
        let json_error = serde_json::from_str::<u32>("invalid").unwrap_err();
        let json_message = json_error.to_string();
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
            (DistributedKernelError::Aot(aot_error.clone()), aot_error.to_string()),
            (DistributedKernelError::Xla(xla_error.clone()), xla_error.to_string()),
            (DistributedKernelError::from(json_error), json_message),
            (DistributedKernelError::KernelCall(kernel_call_error.clone()), kernel_call_error.to_string()),
        ];

        let mut map = HashMap::new();
        for (index, (error, expected_display)) in variants.iter().enumerate() {
            assert_eq!(error.to_string(), *expected_display);
            assert!(!format!("{error:?}").is_empty());
            assert_eq!(error, &error.clone());
            assert_eq!(hash_of(error), hash_of(&error.clone()));
            map.insert(error.clone(), index);
        }
        assert_eq!(map.len(), variants.len());
        for (index, (error, _)) in variants.iter().enumerate() {
            assert_eq!(map.get(error), Some(&index));
            for (other_index, (other, _)) in variants.iter().enumerate() {
                if index != other_index {
                    assert_ne!(error, other);
                }
            }
        }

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
        assert_ne!(variants[9].0, distinct_json);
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

        let pjrt = Error::from(DistributedKernelError::from(Error::from(ryft_pjrt::Error::invalid_argument(
            "invalid distributed runtime input",
        ))));
        assert!(matches!(
            pjrt,
            Error::Pjrt(ryft_pjrt::Error::InvalidArgument { ref message, .. })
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
        assert_eq!(default_maximum.maximum_transfer_bytes(), 64 * 1024 * 1024);
        assert_eq!(default_maximum.chunk_bytes(), 1024 * 1024);
        assert_eq!(default_maximum.timeout(), Duration::from_secs(1));
        assert_eq!(default_maximum.maximum_rounds(), 1024);

        let options = DistributedKernelOptions::new(16, Duration::from_secs(2))
            .unwrap()
            .with_chunk_bytes(2)
            .unwrap()
            .with_maximum_rounds(3)
            .unwrap();
        let copied = options;
        assert_eq!(copied, options);
        assert_eq!(hash_of(&copied), hash_of(&options));
        assert_ne!(options, default_maximum);
        assert!(!format!("{options:?}").is_empty());
        assert_eq!(options.maximum_transfer_bytes(), 16);
        assert_eq!(options.chunk_bytes(), 2);
        assert_eq!(options.timeout(), Duration::from_secs(2));
        assert_eq!(options.maximum_rounds(), 3);

        // Bounds checks on byte budget, timeout, chunk size, and round limit.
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
        assert!(matches!(
            options.with_maximum_rounds(0),
            Err(DistributedKernelError::Invalid { message }) if message == "round limit must be between one and 1024",
        ));
        assert!(matches!(
            options.with_maximum_rounds(1025),
            Err(DistributedKernelError::Invalid { message }) if message == "round limit must be between one and 1024",
        ));

        // Serialization roundtrips valid options and deserialization rejects every invalid configuration.
        let encoded = serde_json::to_string(&options).unwrap();
        assert_eq!(serde_json::from_str::<DistributedKernelOptions>(&encoded).unwrap(), options);
        for invalid in [
            r#"{"maximum_transfer_bytes":0,"chunk_bytes":1,"timeout":{"secs":1,"nanos":0},"maximum_rounds":1}"#,
            r#"{"maximum_transfer_bytes":67108865,"chunk_bytes":1,"timeout":{"secs":1,"nanos":0},"maximum_rounds":1}"#,
            r#"{"maximum_transfer_bytes":16,"chunk_bytes":0,"timeout":{"secs":1,"nanos":0},"maximum_rounds":1}"#,
            r#"{"maximum_transfer_bytes":16,"chunk_bytes":17,"timeout":{"secs":1,"nanos":0},"maximum_rounds":1}"#,
            r#"{"maximum_transfer_bytes":16,"chunk_bytes":2,"timeout":{"secs":0,"nanos":0},"maximum_rounds":1}"#,
            r#"{"maximum_transfer_bytes":16,"chunk_bytes":2,"timeout":{"secs":1,"nanos":0},"maximum_rounds":0}"#,
            r#"{"maximum_transfer_bytes":16,"chunk_bytes":2,"timeout":{"secs":1,"nanos":0},"maximum_rounds":1025}"#,
            concat!(
                r#"{"maximum_transfer_bytes":16,"chunk_bytes":2,"#,
                r#""timeout":{"secs":1,"nanos":0},"maximum_rounds":1,"extra":true}"#,
            ),
        ] {
            assert!(serde_json::from_str::<DistributedKernelOptions>(invalid).is_err());
        }
    }

    #[test]
    fn test_distributed_kernel_new() {
        let runtime = single_process_runtime();
        let client = cpu_client(1);
        let mesh = DeviceMesh::new(
            LogicalMesh::new(vec![]).unwrap(),
            vec![Device::from_pjrt(client.addressable_devices().unwrap().remove(0)).unwrap()],
        )
        .unwrap();
        let session = Session::builder().client(client).build().unwrap().with_device_mesh(mesh.clone());
        let kernel = loaded(&session, &mesh, 1);
        let options = DistributedKernelOptions::new(16, Duration::from_secs(5))
            .unwrap()
            .with_chunk_bytes(2)
            .unwrap()
            .with_maximum_rounds(2)
            .unwrap();

        // Valid single-process construction exposes metadata accessors and `Debug`.
        let mut coordinator = DistributedKernel::new(&runtime, &kernel, options).unwrap();
        assert!(std::ptr::eq(coordinator.kernel(), &kernel));
        assert_eq!(coordinator.options(), options);
        assert_eq!(coordinator.process_index(), 0);
        assert_eq!(coordinator.process_count(), 1);
        assert_eq!(coordinator.round(), 0);
        assert!(format!("{coordinator:?}").contains("DistributedKernel"));

        // Maximum-size 64 KiB identity and execution metadata fit well within the 512 KiB JSON preflight budget.
        let maximum_preflight = KernelPreflight {
            process: 0,
            processes: 1,
            identity: hex::encode(vec![0xffu8; 64 * 1024]),
            execution: hex::encode(vec![0xffu8; 64 * 1024]),
            sizes: vec![4; 64],
            sources: vec![0; 64],
            options,
        };
        assert!(serde_json::to_vec(&maximum_preflight).unwrap().len() <= MAXIMUM_METADATA_BYTES);

        // Multi-device meshes are rejected because host transport supports one local device per participant.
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

        // Byte budgets smaller than the kernel's inputs are rejected.
        let tiny_options = DistributedKernelOptions::new(2, Duration::from_secs(5)).unwrap();
        assert!(matches!(
            DistributedKernel::new(&runtime, &kernel, tiny_options),
            Err(DistributedKernelError::Invalid { message })
                if message == "inputs exceed the host transport byte budget",
        ));

        // Oversized kernel identities exceeding the 64 KiB coordination metadata cap are rejected.
        let oversized_binding = KernelCompilerBinding::new(
            TestCompiler(vec![100u8; 64 * 1024]),
            TestTarget,
            (),
            KernelSchedule::default(),
            TestAdapter("ryft.test.oversized"),
            1,
        )
        .unwrap();
        let oversized_kernel = executable_bundle(&session, &mesh, DataType::I32, false, &oversized_binding)
            .load(&session, &oversized_binding, &mesh)
            .unwrap();
        assert!(matches!(
            DistributedKernel::new(&runtime, &oversized_kernel, options),
            Err(DistributedKernelError::Invalid { message })
                if message == "kernel identity exceeds the coordination metadata budget",
        ));

        // Inputs whose chunk count exceeds the 4096-chunk host transport budget are rejected.
        let chunk_kernel = loaded_byte_vector_kernel(&session, &mesh, 4097, b"chunk-limit-compiler");
        let chunk_options =
            DistributedKernelOptions::new(4097, Duration::from_secs(5)).unwrap().with_chunk_bytes(1).unwrap();
        assert!(matches!(
            DistributedKernel::new(&runtime, &chunk_kernel, chunk_options),
            Err(DistributedKernelError::Invalid { message })
                if message == "input chunk count exceeds the host transport budget",
        ));

        // Local-only execution skips key-value chunk publication, sequential `execute_async` awaits the prior call,
        // and round-limit exhaustion leaves `round()` unchanged.
        let cancelled = Arc::new(AtomicBool::new(false));
        let input = Array::from_host_buffer(
            &session,
            ArrayType::scalar(DataType::I32),
            mesh.clone(),
            None,
            42i32.to_ne_bytes(),
        )
        .unwrap();
        let first = coordinator.execute_async(vec![input.clone()], &[0], Arc::clone(&cancelled)).unwrap();
        assert_eq!(coordinator.round(), 1);
        let second = coordinator.execute_async(vec![input.clone()], &[0], Arc::clone(&cancelled)).unwrap();
        assert_eq!(coordinator.round(), 2);
        assert_eq!(scalar(&first.r#await().unwrap()[0]), 42);
        assert_eq!(scalar(&second.r#await().unwrap()[0]), 42);
        assert!(matches!(
            runtime.key_value_store().try_get(&coordinator.coordination.key(0, 0, "input/0/manifest")),
            Err(ryft_pjrt::Error::NotFound { .. }),
        ));
        assert!(matches!(
            coordinator.execute(vec![input.clone()], &[0], Arc::clone(&cancelled)),
            Err(DistributedKernelError::Invalid { message }) if message == "distributed kernel round limit exceeded",
        ));
        assert_eq!(coordinator.round(), 2);

        // Local input data type and memory mismatches are rejected before preflight publication.
        let mut type_coordinator = DistributedKernel::new(&runtime, &kernel, options).unwrap();
        let wrong_data_type = Array::from_host_buffer(
            &session,
            ArrayType::scalar(DataType::F32),
            mesh.clone(),
            None,
            1.0f32.to_ne_bytes(),
        )
        .unwrap();
        assert!(matches!(
            type_coordinator.execute(vec![wrong_data_type], &[0], Arc::clone(&cancelled)),
            Err(DistributedKernelError::Invalid { message })
                if message == "local input type or placement differs from the loaded kernel boundary",
        ));
        let wrong_memory = Array::from_host_buffer(
            &session,
            ArrayType::scalar(DataType::I32).with_memory(Memory::Host { pinned: true }),
            mesh,
            None,
            42i32.to_ne_bytes(),
        )
        .unwrap();
        assert!(matches!(
            type_coordinator.execute(vec![wrong_memory], &[0], Arc::clone(&cancelled)),
            Err(DistributedKernelError::Invalid { message })
                if message == "local input type or placement differs from the loaded kernel boundary",
        ));

        // Local inputs allocated on a different PJRT client are rejected before preflight publication.
        let other_client = other_cpu_client(1);
        let other_mesh = DeviceMesh::new(
            LogicalMesh::new(vec![]).unwrap(),
            vec![Device::from_pjrt(other_client.addressable_devices().unwrap().remove(0)).unwrap()],
        )
        .unwrap();
        let other_session =
            Session::builder().client(other_client).build().unwrap().with_device_mesh(other_mesh.clone());
        let foreign_input = Array::from_host_buffer(
            &other_session,
            ArrayType::scalar(DataType::I32),
            other_mesh,
            None,
            42i32.to_ne_bytes(),
        )
        .unwrap();
        let mut foreign_coordinator = DistributedKernel::new(&runtime, &kernel, options).unwrap();
        assert!(matches!(
            foreign_coordinator.execute(vec![foreign_input], &[0], cancelled),
            Err(DistributedKernelError::Invalid { message })
                if message == "local input belongs to a different PJRT client",
        ));
    }

    // Worker of `test_distributed_kernel_constructor_failure_preserves_prefix_alignment`, which returns immediately
    // unless that test launched it as one of its two processes.
    #[test]
    #[ignore = "entry point of a process of a multi-process test"]
    fn test_distributed_kernel_constructor_failure_preserves_prefix_alignment_cpu_process_helper() {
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
    fn test_distributed_kernel_constructor_failure_preserves_prefix_alignment() {
        run_cpu_processes(
            concat!(
                "kernels::distributed::tests::",
                "test_distributed_kernel_constructor_failure_preserves_prefix_alignment_cpu_process_helper",
            ),
            2,
        );
    }

    // Worker of `test_distributed_kernel_execute_async`, which returns immediately unless that test launched it as one
    // of its two processes.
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
            assert!(format!("{coordinator:?}").contains("DistributedKernel"));

            let cancelled = Arc::new(AtomicBool::new(false));
            // Round 0 routes from the remote peer, publishing the input manifest to the key-value store.
            let pending =
                coordinator.execute_async(vec![input.clone()], &[1 - process], Arc::clone(&cancelled)).unwrap();
            assert_eq!(coordinator.round(), 1);
            assert!(!pending.is_ready().unwrap());
            assert!(format!("{pending:?}").contains("DistributedKernelExecution"));
            let output = pending.r#await().unwrap();
            assert_eq!(scalar(&output[0]), 11 - process as i32);
            assert_eq!(scalar(input), 10 + process as i32);
            assert!(
                runtime
                    .key_value_store()
                    .try_get(&coordinator.coordination.key(0, process, "input/0/manifest"))
                    .is_ok(),
            );

            // Round 1 uses local-only routing and must not publish the input manifest to the key-value store.
            let output = coordinator.execute(vec![input.clone()], &[process], Arc::clone(&cancelled)).unwrap();
            assert_eq!(coordinator.round(), 2);
            assert_eq!(scalar(&output[0]), 10 + process as i32);
            assert!(matches!(
                runtime.key_value_store().try_get(&coordinator.coordination.key(1, process, "input/0/manifest")),
                Err(ryft_pjrt::Error::NotFound { .. }),
            ));

            // Sequential `execute_async` calls await the previous pending completion before starting the next round.
            let first = coordinator.execute_async(vec![input.clone()], &[1 - process], Arc::clone(&cancelled)).unwrap();
            let second = coordinator.execute_async(vec![input.clone()], &[process], Arc::clone(&cancelled)).unwrap();
            assert_eq!(coordinator.round(), 4);
            assert!(first.is_ready().unwrap());
            assert!(!second.is_ready().unwrap());
            assert_eq!(scalar(&first.r#await().unwrap()[0]), 11 - process as i32);
            assert_eq!(scalar(&second.r#await().unwrap()[0]), 10 + process as i32);

            let mut recreated = DistributedKernel::new(runtime, kernel, options).unwrap();
            assert_ne!(recreated.coordination.prefix, coordinator.coordination.prefix);
            let output = recreated.execute(vec![input.clone()], &[1 - process], Arc::clone(&cancelled)).unwrap();
            assert_eq!(scalar(&output[0]), 11 - process as i32);
        });
    }

    #[test]
    fn test_distributed_kernel_execute_async() {
        run_cpu_processes("kernels::distributed::tests::test_distributed_kernel_execute_async_cpu_process_helper", 2);
    }

    // Worker of `test_distributed_kernel_execute_cancellation`, which returns immediately unless that test launched it
    // as one of its two processes.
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
            let chunk_cancelled = Arc::new(AtomicBool::new(false));
            if process == 0 {
                let (pending_event, pending_promise) = input.client().event(()).unwrap();
                let held_input = input.clone().with_execution_fence(ExecutionFence::new(vec![pending_event]));
                let peer_manifest = coordinator.coordination.key(1, 1, "input/0/manifest");
                let result = std::thread::scope(|scope| {
                    let cancel_flag = Arc::clone(&chunk_cancelled);
                    let releaser = scope.spawn(move || {
                        let marker = runtime.key_value_store().get(&peer_manifest, Duration::from_secs(5));
                        cancel_flag.store(true, Ordering::Release);
                        let release = pending_promise.set(None);
                        marker.unwrap();
                        release.unwrap();
                    });
                    let result = coordinator.execute(vec![held_input], &[1], Arc::clone(&chunk_cancelled));
                    releaser.join().unwrap();
                    result
                });
                assert!(matches!(result, Err(DistributedKernelError::Cancelled)));
                assert!(matches!(
                    runtime.key_value_store().try_get(&coordinator.coordination.key(1, 0, "input/0/0")),
                    Err(ryft_pjrt::Error::NotFound { .. }),
                ));
                assert!(matches!(
                    runtime.key_value_store().try_get(&coordinator.coordination.key(1, 0, "input/0/manifest")),
                    Err(ryft_pjrt::Error::NotFound { .. }),
                ));
            } else {
                let result = coordinator.execute(vec![input.clone()], &[0], Arc::clone(&chunk_cancelled));
                assert!(matches!(
                    result,
                    Err(DistributedKernelError::Participant { process: 0, message })
                        if message == "distributed kernel call cancelled",
                ));
            }

            // Cancelling deterministically right after chunk 0 is written stops before chunk 1 and the manifest are
            // written to the key-value store, and reports the cancellation to the peer waiting for the manifest.
            let session = kernel.session();
            let mesh = kernel.mesh();
            let chunked_kernel = loaded_byte_vector_kernel(session, mesh, 2, b"chunk-cancel-compiler");
            let chunked_options =
                DistributedKernelOptions::new(2, Duration::from_secs(5)).unwrap().with_chunk_bytes(1).unwrap();
            let mut chunked_coordinator = DistributedKernel::new(runtime, &chunked_kernel, chunked_options).unwrap();
            let chunked_input = Array::from_host_buffer(
                session,
                ArrayType::new_static(DataType::U8, [2]),
                mesh.clone(),
                None,
                vec![(10 + process) as u8; 2],
            )
            .unwrap();
            let mid_chunk_cancelled = Arc::new(AtomicBool::new(false));
            if process == 0 {
                let cancel_flag = Arc::clone(&mid_chunk_cancelled);
                let _hook = InputChunkPublishHookGuard::install(move |input_index, chunk_index| {
                    if input_index == 0 && chunk_index == 0 {
                        cancel_flag.store(true, Ordering::Release);
                    }
                });
                let result = chunked_coordinator.execute(vec![chunked_input], &[0], Arc::clone(&mid_chunk_cancelled));
                assert!(matches!(result, Err(DistributedKernelError::Cancelled)));
                let chunk_0 = runtime
                    .key_value_store()
                    .try_get(&chunked_coordinator.coordination.key(0, 0, "input/0/0"))
                    .unwrap();
                assert_eq!(chunk_0, vec![10u8]);
                assert!(matches!(
                    runtime.key_value_store().try_get(&chunked_coordinator.coordination.key(0, 0, "input/0/1")),
                    Err(ryft_pjrt::Error::NotFound { .. }),
                ));
                assert!(matches!(
                    runtime.key_value_store().try_get(&chunked_coordinator.coordination.key(0, 0, "input/0/manifest")),
                    Err(ryft_pjrt::Error::NotFound { .. }),
                ));
            } else {
                let result = chunked_coordinator.execute(vec![chunked_input], &[0], Arc::clone(&mid_chunk_cancelled));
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
            "kernels::distributed::tests::test_distributed_kernel_execute_cancellation_cpu_process_helper",
            2,
        );
    }

    // Worker of `test_distributed_kernel_execute_cancellation_after_dispatch`, which returns immediately unless that
    // test launched it as one of its two processes.
    #[test]
    #[ignore = "entry point of a process of a multi-process test"]
    fn test_distributed_kernel_execute_cancellation_after_dispatch_cpu_process_helper() {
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
                Err(ryft_pjrt::Error::NotFound { .. }),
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
    fn test_distributed_kernel_execute_cancellation_after_dispatch() {
        run_cpu_processes(
            concat!(
                "kernels::distributed::tests::",
                "test_distributed_kernel_execute_cancellation_after_dispatch_cpu_process_helper",
            ),
            2,
        );
    }

    // Worker of `test_distributed_kernel_retry_after_asymmetric_failure`, which returns immediately unless that test
    // launched it as one of its two processes.
    #[test]
    #[ignore = "entry point of a process of a multi-process test"]
    fn test_distributed_kernel_retry_after_asymmetric_failure_cpu_process_helper() {
        run_as_kernel_process([1, 1], |process, runtime, kernel, options, input| {
            let mut coordinator = DistributedKernel::new(runtime, kernel, options).unwrap();
            let expected_peer_failure = "distributed kernel participant 1 failed: distributed kernel call cancelled";

            // Round 0 fails asymmetrically: rank 0 dispatches while rank 1 is held on its input fence and cancels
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
                let (pending_event, pending_promise) = input.client().event(()).unwrap();
                let held_input = input.clone().with_execution_fence(ExecutionFence::new(vec![pending_event]));
                let result = std::thread::scope(|scope| {
                    let cancel_flag = Arc::clone(&cancelled);
                    let releaser = scope.spawn(move || {
                        let marker = runtime
                            .key_value_store()
                            .get(b"test-asymmetric-round0-rank0-dispatched", Duration::from_secs(5));
                        cancel_flag.store(true, Ordering::Release);
                        let release = pending_promise.set(None);
                        assert_eq!(marker.unwrap(), b"dispatched");
                        release.unwrap();
                    });
                    let result = coordinator.execute_async(vec![held_input], &[process], Arc::clone(&cancelled));
                    releaser.join().unwrap();
                    result
                });
                assert!(matches!(result, Err(DistributedKernelError::Cancelled)));
                assert_eq!(coordinator.round(), 1);
                assert!(coordinator.previous.is_none());
            }

            // Round 1 retries on the same coordinators; both participants advance to round 2 and swap values cleanly.
            let output =
                coordinator.execute(vec![input.clone()], &[1 - process], Arc::new(AtomicBool::new(false))).unwrap();
            assert_eq!(coordinator.round(), 2);
            assert_eq!(scalar(&output[0]), 11 - process as i32);

            // Round 2 repeats the asymmetric failure without awaiting rank 0's pending handle before round 3; round 3
            // still drains round 2 cleanly and succeeds while rank 0's prior handle preserves round 2's error.
            let round2_cancelled = Arc::new(AtomicBool::new(false));
            let round2_pending = if process == 0 {
                let pending =
                    coordinator.execute_async(vec![input.clone()], &[process], Arc::clone(&round2_cancelled)).unwrap();
                assert_eq!(coordinator.round(), 3);
                assert!(coordinator.previous.is_some());
                runtime.key_value_store().put(b"test-asymmetric-round2-rank0-dispatched", b"dispatched").unwrap();
                Some(pending)
            } else {
                let (pending_event, pending_promise) = input.client().event(()).unwrap();
                let held_input = input.clone().with_execution_fence(ExecutionFence::new(vec![pending_event]));
                let result = std::thread::scope(|scope| {
                    let cancel_flag = Arc::clone(&round2_cancelled);
                    let releaser = scope.spawn(move || {
                        let marker = runtime
                            .key_value_store()
                            .get(b"test-asymmetric-round2-rank0-dispatched", Duration::from_secs(5));
                        cancel_flag.store(true, Ordering::Release);
                        let release = pending_promise.set(None);
                        assert_eq!(marker.unwrap(), b"dispatched");
                        release.unwrap();
                    });
                    let result = coordinator.execute_async(vec![held_input], &[process], Arc::clone(&round2_cancelled));
                    releaser.join().unwrap();
                    result
                });
                assert!(matches!(result, Err(DistributedKernelError::Cancelled)));
                assert_eq!(coordinator.round(), 3);
                assert!(coordinator.previous.is_none());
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
    fn test_distributed_kernel_retry_after_asymmetric_failure() {
        run_cpu_processes(
            "kernels::distributed::tests::test_distributed_kernel_retry_after_asymmetric_failure_cpu_process_helper",
            2,
        );
    }

    #[test]
    fn test_distributed_kernel_execute_local_cancellation() {
        let runtime = single_process_runtime();
        let client = cpu_client(1);
        let mesh = DeviceMesh::new(
            LogicalMesh::new(vec![]).unwrap(),
            vec![Device::from_pjrt(client.addressable_devices().unwrap().remove(0)).unwrap()],
        )
        .unwrap();
        let session = Session::builder().client(client).build().unwrap().with_device_mesh(mesh.clone());
        let kernel = loaded(&session, &mesh, 1);
        let options = DistributedKernelOptions::new(16, Duration::from_secs(5)).unwrap().with_chunk_bytes(2).unwrap();
        let mut coordinator = DistributedKernel::new(&runtime, &kernel, options).unwrap();
        let input =
            Array::from_host_buffer(&session, ArrayType::scalar(DataType::I32), mesh, None, 42i32.to_ne_bytes())
                .unwrap();

        // Locally routed execution observes cancellation before uploading or dispatching and records failure.
        let cancelled = Arc::new(AtomicBool::new(true));
        assert!(matches!(
            coordinator.execute(vec![input.clone()], &[0], cancelled),
            Err(DistributedKernelError::Cancelled),
        ));
        assert!(coordinator.previous.is_none());
        assert!(matches!(
            runtime.key_value_store().try_get(&coordinator.coordination.key(0, 0, "preflight")),
            Err(ryft_pjrt::Error::NotFound { .. }),
        ));
        assert!(matches!(
            runtime.key_value_store().try_get(&coordinator.coordination.key(0, 0, "input/0/manifest")),
            Err(ryft_pjrt::Error::NotFound { .. }),
        ));
        let terminal = runtime
            .key_value_store()
            .get(&coordinator.coordination.key(0, 0, "terminal"), Duration::from_secs(5))
            .unwrap();
        assert_eq!(
            serde_json::from_slice::<KernelTerminal>(&terminal).unwrap().failure.as_deref(),
            Some("distributed kernel call cancelled"),
        );

        // Cancellation triggered after agreement while waiting on a pending input stops before upload or dispatch.
        let (pending_event, pending_promise) = client.event(()).unwrap();
        let held_input = input.clone().with_execution_fence(ExecutionFence::new(vec![pending_event]));
        let mid_cancelled = Arc::new(AtomicBool::new(false));
        let agreement_key = coordinator.coordination.key(1, 0, "agreement");
        let mid_result = std::thread::scope(|scope| {
            let cancel_flag = Arc::clone(&mid_cancelled);
            let runtime_ref = &runtime;
            let releaser = scope.spawn(move || {
                let marker = runtime_ref.key_value_store().get(&agreement_key, Duration::from_secs(5));
                cancel_flag.store(true, Ordering::Release);
                let release = pending_promise.set(None);
                marker.unwrap();
                release.unwrap();
            });
            let result = coordinator.execute(vec![held_input], &[0], Arc::clone(&mid_cancelled));
            releaser.join().unwrap();
            result
        });
        assert!(matches!(mid_result, Err(DistributedKernelError::Cancelled)));
        assert_eq!(coordinator.round(), 2);
        assert!(coordinator.previous.is_none());
        assert!(matches!(
            runtime.key_value_store().try_get(&coordinator.coordination.key(1, 0, "input/0/0")),
            Err(ryft_pjrt::Error::NotFound { .. }),
        ));
        assert!(matches!(
            runtime.key_value_store().try_get(&coordinator.coordination.key(1, 0, "input/0/manifest")),
            Err(ryft_pjrt::Error::NotFound { .. }),
        ));
        let terminal = runtime
            .key_value_store()
            .get(&coordinator.coordination.key(1, 0, "terminal"), Duration::from_secs(5))
            .unwrap();
        assert_eq!(
            serde_json::from_slice::<KernelTerminal>(&terminal).unwrap().failure.as_deref(),
            Some("distributed kernel call cancelled"),
        );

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

    // Worker of `test_distributed_kernel_execute_configuration_mismatch`, which returns immediately unless that test
    // launched it as one of its two processes.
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
                identities.push(serde_json::from_slice::<serde_json::Value>(&identity).unwrap());
                assert!(matches!(
                    runtime.key_value_store().try_get(&coordinator.coordination.key(
                        0,
                        participant,
                        "input/0/manifest",
                    )),
                    Err(ryft_pjrt::Error::NotFound { .. }),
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
            "kernels::distributed::tests::test_distributed_kernel_execute_configuration_mismatch_cpu_process_helper",
            2,
        );
    }

    // Worker of `test_distributed_kernel_execute_invalid_routing`, which returns immediately unless that test launched
    // it as one of its two processes.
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
            "kernels::distributed::tests::test_distributed_kernel_execute_invalid_routing_cpu_process_helper",
            2,
        );
    }

    // Worker of `test_distributed_kernel_execute_order_mismatch`, which returns immediately unless that test launched
    // it as one of its two processes.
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
            "kernels::distributed::tests::test_distributed_kernel_execute_order_mismatch_cpu_process_helper",
            2,
        );
    }

    // Worker of `test_distributed_kernel_execute_dropped_completion`, which returns immediately unless that test
    // launched it as one of its two processes.
    #[test]
    #[ignore = "entry point of a process of a multi-process test"]
    fn test_distributed_kernel_execute_dropped_completion_cpu_process_helper() {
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
    fn test_distributed_kernel_execute_dropped_completion() {
        run_cpu_processes(
            "kernels::distributed::tests::test_distributed_kernel_execute_dropped_completion_cpu_process_helper",
            2,
        );
    }

    // Worker of `test_distributed_kernel_completion_readiness_is_immutable`, which returns immediately unless that
    // test launched it as one of its two processes.
    #[test]
    #[ignore = "entry point of a process of a multi-process test"]
    fn test_distributed_kernel_completion_readiness_is_immutable_cpu_process_helper() {
        run_as_kernel_process([1, 1], |process, runtime, kernel, options, input| {
            let mut coordinator = DistributedKernel::new(runtime, kernel, options).unwrap();
            let cancelled = Arc::new(AtomicBool::new(false));
            let pending =
                coordinator.execute_async(vec![input.clone()], &[1 - process], Arc::clone(&cancelled)).unwrap();
            if process == 1 {
                let ready = runtime
                    .key_value_store()
                    .get(&coordinator.coordination.key(0, 0, "terminal"), Duration::from_secs(5))
                    .unwrap();
                assert!(serde_json::from_slice::<KernelTerminal>(&ready).unwrap().failure.is_none());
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
            assert!(serde_json::from_slice::<KernelTerminal>(&ready).unwrap().failure.is_none());
        });
    }

    #[test]
    fn test_distributed_kernel_completion_readiness_is_immutable() {
        run_cpu_processes(
            "kernels::distributed::tests::test_distributed_kernel_completion_readiness_is_immutable_cpu_process_helper",
            2,
        );
    }

    #[test]
    fn test_distributed_kernel_execution() {
        let runtime = single_process_runtime();
        let client = cpu_client(1);
        let mesh = DeviceMesh::new(
            LogicalMesh::new(vec![]).unwrap(),
            vec![Device::from_pjrt(client.addressable_devices().unwrap().remove(0)).unwrap()],
        )
        .unwrap();
        let session = Session::builder().client(client).build().unwrap().with_device_mesh(mesh.clone());
        let kernel = loaded(&session, &mesh, 1);
        let options = DistributedKernelOptions::new(16, Duration::from_secs(5)).unwrap();
        let mut coordinator = DistributedKernel::new(&runtime, &kernel, options).unwrap();
        let input =
            Array::from_host_buffer(&session, ArrayType::scalar(DataType::I32), mesh, None, 42i32.to_ne_bytes())
                .unwrap();
        let cancelled = Arc::new(AtomicBool::new(false));

        // A newly returned handle reports pending readiness and exposes only non-exhaustive debug metadata.
        let first = coordinator.execute_async(vec![input.clone()], &[0], Arc::clone(&cancelled)).unwrap();
        assert!(!first.is_ready().unwrap());
        let debug = format!("{first:?}");
        assert!(debug.contains("DistributedKernelExecution"));
        assert!(debug.contains("output_count: 1"));

        // Submitting the next round drives the previous completion, making `first` ready before `r#await()`.
        let second = coordinator.execute_async(vec![input.clone()], &[0], Arc::clone(&cancelled)).unwrap();
        assert!(first.is_ready().unwrap());
        assert_eq!(scalar(&first.r#await().unwrap()[0]), 42);
        assert!(!second.is_ready().unwrap());

        // Cancelling after dispatch fails completion and withholds outputs from both `is_ready()` and `r#await()`.
        // Submitting the next round drains `second` without re-reporting `second`'s failure on the new round.
        cancelled.store(true, Ordering::Release);
        assert!(!second.is_ready().unwrap());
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
        validate_kernel_participants(client, &mesh).unwrap();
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
        validate_kernel_participants(client, &mesh).unwrap();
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
}
