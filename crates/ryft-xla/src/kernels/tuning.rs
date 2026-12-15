//! Measures kernel schedules on XLA and caches the results for reuse with the same workload.
//!
//! [`KernelTuningBudget`] defines explicit limits on candidate count, warmups, measured repeats, total samples, and
//! total cooperative wall time. [`KernelTuningRequest`] fingerprints a verified kernel definition, compiler, target,
//! custom call adapter, [`KernelExecutionFacts`], workload environment, and finite candidate [`KernelSchedule`]s using
//! pure configuration queries without invoking compiler processes or allocating device buffers.
//!
//! [`KernelTuningRunner`] separates schedule preparation from asynchronous trial submission.
//! [`SessionKernelTuningRunner`] implements the single process [`Session`] workflow by staging the kernel once as a
//! [`FlatProgram`], materializing and awaiting undonated seed [`Array`] inputs lazily inside the cooperative budget,
//! verifying each candidate's [`KernelCompilerBinding`] configuration against the fingerprinted request, compiling
//! candidates uncached, and wrapping each trial's [`ExecutionFence`] in [`Execution`].
//!
//! [`KernelTuner`] serializes measurements per shared tuner instance through a non-blocking gate, enforces cooperative
//! cancellation and deadlines, ranks candidates by lowest upper median with ties broken in candidate order, and
//! optionally persists validated [`KernelTuningResult`]s in a [`DiskCache`]. Share one [`KernelTuner`] per device to
//! serialize measurements across callers in the same process. [`KernelTuner::for_session`] creates a tuner sharing the
//! auxiliary disk cache of a session's compilation cache when configured. Errors are reported through
//! [`KernelTuningError`].

use std::collections::HashSet;
use std::fmt::{self, Debug, Formatter};
use std::hash::{Hash, Hasher};
use std::io;
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, TryLockError};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::Error as JsonError;
use sha2::{Digest, Sha256};

use ryft_core::programs::serialization::SerializationEncoder;
use ryft_core::{
    ArrayType, DiskCache, DotInputPrecision, Error as CoreError, Execution, FlatProgram, ProgramError,
    ReferenceCompletion, ReferenceCompletionBackend, Typed, Zero,
};
use ryft_kernels::{
    DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS, KernelCompilationError, KernelCompiler, KernelCompilerConfiguration,
    KernelCompilerReport, KernelExtension as PortableKernelExtension, KernelSchedule, VerifiedKernel,
};
use ryft_pjrt::ExecutionFence;

use crate::compilation::options::PjrtCompilationOptionsExtension;
use crate::execution::validate_input_type;
use crate::kernels::staging::{
    KernelCompilerBinding, KernelExecutionFacts, KernelExtension, KernelTarget, kernel_program,
};
use crate::kernels::{
    KernelCallError, KernelCustomCallAdapter, validate_kernel_effects, validate_kernel_input_placements,
};
use crate::{
    Array, CompilationOptions, CompiledProgram, Error, ExtentBucketing, FeedbackDirectedProfile,
    RaggedDotLoweringStrategy, Session, Type, Value, with_input_shardings,
};

/// Reports failures while preparing a [`KernelTuningRequest`], measuring schedules with a [`KernelTuner`],
/// or persisting and loading measurements. Converting to [`Error`] preserves the concrete error in
/// [`Error::KernelTuning`]. Storage and JSON sources compare by identity and are shared by clones of the error.
#[derive(Clone, Debug, thiserror::Error)]
pub enum KernelTuningError {
    #[error("invalid kernel tuning request: {message}")]
    Invalid { message: String },

    #[error("kernel tuner is busy")]
    Busy,

    #[error("kernel tuning was cancelled")]
    Cancelled,

    #[error("kernel tuning time budget expired")]
    Timeout,

    #[error("kernel tuning compilation failed: {message}")]
    Compiler { message: String },

    #[error("kernel tuning execution failed: {message}")]
    Execution { message: String },

    #[error(transparent)]
    KernelCall(#[from] KernelCallError),

    #[error(transparent)]
    Storage(Arc<io::Error>),

    #[error(transparent)]
    Payload(Arc<JsonError>),
}

impl KernelTuningError {
    /// Preserves the [`KernelCallError`] from lowering or candidate compilation. Other failures at this stage are
    /// reported as [`Self::Compiler`].
    #[inline]
    pub(super) fn from_compilation_error(error: Error) -> Self {
        match error.kernel_call_error() {
            Some(error) => Self::KernelCall(error.clone()),
            None => Self::Compiler { message: error.to_string() },
        }
    }

    /// Classifies failures during target queries, seed preparation and trial execution. A compiler error reported
    /// at this stage counts as an execution failure. Other kernel call errors retain their identity.
    #[inline]
    pub(super) fn from_execution_error(error: Error) -> Self {
        match error.kernel_call_error() {
            Some(KernelCallError::Compiler(_)) | None => Self::Execution { message: error.to_string() },
            Some(error) => Self::KernelCall(error.clone()),
        }
    }
}

impl From<io::Error> for KernelTuningError {
    #[inline]
    fn from(error: io::Error) -> Self {
        Self::Storage(Arc::new(error))
    }
}

impl From<JsonError> for KernelTuningError {
    #[inline]
    fn from(error: JsonError) -> Self {
        Self::Payload(Arc::new(error))
    }
}

impl PartialEq for KernelTuningError {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Invalid { message: left }, Self::Invalid { message: right })
            | (Self::Compiler { message: left }, Self::Compiler { message: right })
            | (Self::Execution { message: left }, Self::Execution { message: right }) => left == right,
            (Self::Busy, Self::Busy) | (Self::Cancelled, Self::Cancelled) | (Self::Timeout, Self::Timeout) => true,
            (Self::KernelCall(left), Self::KernelCall(right)) => left == right,
            (Self::Storage(left), Self::Storage(right)) => Arc::ptr_eq(left, right),
            (Self::Payload(left), Self::Payload(right)) => Arc::ptr_eq(left, right),
            _ => false,
        }
    }
}

impl Eq for KernelTuningError {}

impl Hash for KernelTuningError {
    fn hash<H: Hasher>(&self, state: &mut H) {
        std::mem::discriminant(self).hash(state);
        match self {
            Self::Invalid { message } | Self::Compiler { message } | Self::Execution { message } => message.hash(state),
            Self::Busy | Self::Cancelled | Self::Timeout => {}
            Self::KernelCall(error) => error.hash(state),
            Self::Storage(error) => Arc::as_ptr(error).hash(state),
            Self::Payload(error) => Arc::as_ptr(error).hash(state),
        }
    }
}

impl Error {
    /// Returns the [`KernelCallError`] carried directly by [`Self::KernelCall`] or wrapped in [`Self::Custom`]
    /// or [`CoreError::Program`]. Both wrappers can also carry another XLA [`Error`].
    fn kernel_call_error(&self) -> Option<&KernelCallError> {
        match self {
            Self::KernelCall(error) => Some(error),
            Self::Core(error) => match error.as_ref() {
                CoreError::Program(error) => error
                    .downcast_custom::<KernelCallError>()
                    .or_else(|| error.downcast_custom::<Self>().and_then(Self::kernel_call_error)),
                _ => None,
            },
            Self::Custom(_) => self
                .downcast_custom::<KernelCallError>()
                .or_else(|| self.downcast_custom::<Self>().and_then(Self::kernel_call_error)),
            _ => None,
        }
    }
}

/// Maximum decoded measurement payload size in bytes, before JSON allocation. [`DiskCache`] separately bounds
/// decompression.
pub(super) const MAXIMUM_RECORD_BYTES: usize = 8 * 1024 * 1024;

/// Maximum total measured samples (i.e., `maximum_candidates * repeats`) allowed in one [`KernelTuningBudget`].
/// Each serialized [`Duration`] sample requires fewer than 64 bytes of JSON, so capping total samples at 100,000
/// ensures that every valid budget's measurement record fits within [`MAXIMUM_RECORD_BYTES`].
pub(super) const MAXIMUM_TOTAL_SAMPLES: usize = 100_000;

/// Maximum encoded [`KernelTuningRequest`] identity size in bytes. Persisted measurement records store the 64-character
/// SHA-256 hexadecimal digest of the request identity rather than the raw identity bytes, while this bound keeps
/// environment payloads and auxiliary cache keys bounded in memory and on disk.
pub(super) const MAXIMUM_IDENTITY_BYTES: usize = 1024 * 1024;

/// Explicit limits shared by admission, execution, and validation of persisted results.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize)]
pub struct KernelTuningBudget {
    /// Maximum number of candidate schedules, in `1..=256`.
    maximum_candidates: usize,

    /// Completed unmeasured invocations per candidate, capped at 1000.
    warmups: usize,

    /// Completed measured invocations per candidate, in `1..=1000`.
    repeats: usize,

    /// Cooperative total wall time budget, including candidate preparation.
    maximum_time: Duration,
}

impl KernelTuningBudget {
    /// Validates explicit count and time limits. Zero warmups are allowed, total measured samples (i.e.,
    /// `maximum_candidates * repeats`) are capped at 100,000 so every valid record fits within the persistence size
    /// limit, and zero time is rejected.
    ///
    /// # Errors
    ///
    /// Returns [`KernelTuningError::Invalid`] if `maximum_candidates` is outside `1..=256`, `warmups` exceeds 1000,
    /// `repeats` is outside `1..=1000`, `maximum_candidates * repeats` exceeds 100,000, or `maximum_time` is zero.
    pub fn new(
        maximum_candidates: usize,
        warmups: usize,
        repeats: usize,
        maximum_time: Duration,
    ) -> Result<Self, KernelTuningError> {
        if !(1..=256).contains(&maximum_candidates)
            || warmups > 1000
            || !(1..=1000).contains(&repeats)
            || maximum_candidates.checked_mul(repeats).is_none_or(|total| total > MAXIMUM_TOTAL_SAMPLES)
            || maximum_time.is_zero()
        {
            return Err(KernelTuningError::Invalid {
                message: "invalid candidate, warmup, repeat, or time limit".into(),
            });
        }
        Ok(Self { maximum_candidates, warmups, repeats, maximum_time })
    }

    /// Returns the maximum number of candidate schedules permitted by this budget.
    #[inline]
    pub fn maximum_candidates(&self) -> usize {
        self.maximum_candidates
    }

    /// Returns the number of completed unmeasured warmup invocations per candidate.
    #[inline]
    pub fn warmups(&self) -> usize {
        self.warmups
    }

    /// Returns the number of completed measured invocations per candidate.
    #[inline]
    pub fn repeats(&self) -> usize {
        self.repeats
    }

    /// Returns the cooperative total wall time budget, including candidate preparation and warmups.
    #[inline]
    pub fn maximum_time(&self) -> Duration {
        self.maximum_time
    }

    /// Times a prepared schedule or region. The invocation returns only after all submitted work drains.
    /// Restart the seed sequence for measurement so the warmup count cannot shift the measured workload.
    pub(super) fn measure(
        &self,
        started: Instant,
        cancelled: &AtomicBool,
        mut invoke: impl FnMut(usize) -> Result<(), KernelTuningError>,
    ) -> Result<Vec<Duration>, KernelTuningError> {
        for index in 0..self.warmups {
            self.validate_progress(cancelled, started)?;
            invoke(index)?;
        }
        let mut samples = Vec::with_capacity(self.repeats);
        for index in 0..self.repeats {
            self.validate_progress(cancelled, started)?;
            let submitted = Instant::now();
            invoke(index)?;
            samples.push(submitted.elapsed());
        }
        self.validate_progress(cancelled, started)?;
        Ok(samples)
    }

    /// Returns [`KernelTuningError::Cancelled`] if `cancelled` is set. Otherwise, returns
    /// [`KernelTuningError::Timeout`] if [`Self::maximum_time`] has elapsed since `started`.
    pub(super) fn validate_progress(&self, cancelled: &AtomicBool, started: Instant) -> Result<(), KernelTuningError> {
        if cancelled.load(Ordering::Acquire) {
            Err(KernelTuningError::Cancelled)
        } else if started.elapsed() >= self.maximum_time {
            Err(KernelTuningError::Timeout)
        } else {
            Ok(())
        }
    }
}

/// Immutable, fingerprinted search request with exact semantic, compiler, adapter, device, and workload identity.
#[derive(Clone, Debug)]
pub struct KernelTuningRequest {
    /// First representative of each effective schedule in caller order.
    candidates: Vec<KernelSchedule>,

    /// Compiler configuration key of each retained candidate, in candidate order, captured in [`Self::new`]. Together
    /// with `adapter_configuration`, it determines the exact [`KernelCompilerBinding::configuration`] that a binding
    /// for the candidate must have.
    compiler_configurations: Vec<Vec<u8>>,

    /// Custom call adapter configuration key, which every candidate shares, so the request stores it only once.
    adapter_configuration: Vec<u8>,

    /// Validated limits, also included in persistent identity.
    budget: KernelTuningBudget,

    /// Canonical versioned request encoding, including every candidate's compiler key.
    identity: Vec<u8>,

    /// Optional translation for a single read-only lookup after a miss. It is independent of measurement identity.
    tuning_key_fallback: Option<fn(&[u8]) -> Option<Vec<u8>>>,
}

impl PartialEq for KernelTuningRequest {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.identity == other.identity
    }
}

impl Eq for KernelTuningRequest {}

impl KernelTuningRequest {
    /// Fingerprints a verified definition and finite schedules using pure configuration queries. Compiler admission
    /// is deliberately deferred to the runner's budgeted preparation, because it may invoke external tools. Target
    /// validation must inspect only the supplied immutable execution facts, and configuration queries must not launch
    /// compiler processes. Existing adapter configuration queries satisfy this contract.
    ///
    /// The search keeps the first schedule for each [tuning key](KernelCompilerReport::tuning_key). Each request counts
    /// against the budget before deduplication. Different scratch limits require independent admission. Rejected or
    /// unreported choices have no tuning key and remain separate.
    ///
    /// # Parameters
    ///
    ///   - `kernel`: verified kernel whose semantic key is included in the request identity.
    ///   - `compiler`: kernel compiler queried for each candidate schedule's configuration key.
    ///   - `target`: execution target validated against `facts`.
    ///   - `options`: compiler options folded into each candidate's configuration key.
    ///   - `adapter`: custom call adapter queried for its configuration key.
    ///   - `facts`: immutable execution facts describing the target runtime and device topology.
    ///   - `environment`: non-empty caller-supplied bytes identifying workload inputs, driver or runtime settings not
    ///     covered by `facts`, contention policy, and any preparation behavior that can affect measurements. Reuse is
    ///     valid only for identical workloads and environments.
    ///   - `candidates`: non-empty list of unique [`KernelSchedule`]s in evaluation and tie-breaking order.
    ///   - `budget`: validated [`KernelTuningBudget`] governing candidate count, warmups, repeats, and wall time.
    ///
    /// # Errors
    ///
    /// Returns [`KernelTuningError::Invalid`] if `candidates` is empty, exceeds `budget.maximum_candidates()`, or
    /// contains duplicate schedules, if `environment` is empty, if the kernel semantic key cannot be encoded, or if
    /// the encoded request identity or sample budget exceeds the size limit. Returns [`KernelTuningError::KernelCall`]
    /// if `target`, `adapter`, or `facts` fail validation or a candidate's compiler configuration query fails.
    /// [`KernelCallError::Compiler`] retains the original compiler error and its source chain. JSON serialization
    /// failures return [`KernelTuningError::Payload`].
    #[allow(clippy::too_many_arguments)]
    pub fn new<Extension, Compiler, Adapter>(
        kernel: &VerifiedKernel<'_, Extension>,
        compiler: &Compiler,
        target: &Compiler::Target,
        options: &Compiler::Options,
        adapter: &Adapter,
        facts: &KernelExecutionFacts,
        environment: &[u8],
        candidates: Vec<KernelSchedule>,
        budget: KernelTuningBudget,
    ) -> Result<Self, KernelTuningError>
    where
        Extension: PortableKernelExtension,
        Compiler: KernelCompiler<Extension, Error: 'static + Send + Sync>,
        Compiler::Target: KernelTarget,
        Adapter: KernelCustomCallAdapter<Compiler::Output, Extension>,
    {
        if candidates.is_empty() || candidates.len() > budget.maximum_candidates || environment.is_empty() {
            return Err(KernelTuningError::Invalid {
                message: "empty search, excessive candidates, or empty environment".into(),
            });
        }

        if environment.len() > MAXIMUM_IDENTITY_BYTES {
            return Err(KernelTuningError::Invalid {
                message: "request identity or sample budget exceeds size limit".into(),
            });
        }

        target.admit_execution(facts)?;

        let adapter_configuration = adapter.configuration_key()?;
        let requested = candidates;
        let mut candidates = Vec::with_capacity(requested.len());
        let mut compiler_configurations = Vec::with_capacity(requested.len());
        let mut seen = HashSet::new();
        for (index, schedule) in requested.iter().enumerate() {
            if requested[..index].contains(schedule) {
                return Err(KernelTuningError::Invalid { message: "duplicate candidate schedule".into() });
            }

            let configuration = compiler
                .configuration_key(target, options, schedule)
                .map_err(|error| KernelCallError::Compiler(Arc::new(error)))?;

            if requested.len() > 1 {
                let report = compiler.report(kernel, target, options, schedule);
                let key = compiler
                    .code_generation_key(target, options, &report)
                    .map_err(|error| KernelCallError::Compiler(Arc::new(error)))?;
                if let Some(key) = report.tuning_key(key)
                    && !seen.insert(key)
                {
                    continue;
                }
            }

            candidates.push(*schedule);
            compiler_configurations.push(configuration);
        }

        let semantic = kernel
            .definition()
            .semantic_key()
            .map_err(|error| KernelTuningError::Invalid { message: error.to_string() })?;

        let identity = serde_json::to_vec(&(
            1,
            "host-submit-completion-upper-median-v1",
            semantic,
            &adapter_configuration,
            facts.execution_key()?,
            environment,
            &budget,
            Self::candidate_keys(&candidates, &compiler_configurations),
        ))?;

        let request = Self {
            candidates,
            compiler_configurations,
            adapter_configuration,
            budget,
            identity,
            tuning_key_fallback: adapter.tuning_key_fallback(),
        };
        request.validate_identity_size()?;
        Ok(request)
    }

    /// Returns candidates in the exact order used for warmup, measurement, and breaking ties between equal medians.
    #[inline]
    pub fn candidates(&self) -> &[KernelSchedule] {
        &self.candidates
    }

    /// Returns the validated [`KernelTuningBudget`] captured by this request.
    #[inline]
    pub fn budget(&self) -> KernelTuningBudget {
        self.budget
    }

    /// Encodes the requested schedule hints and compiler key for each retained candidate in order.
    fn candidate_keys(candidates: &[KernelSchedule], configurations: &[Vec<u8>]) -> impl Serialize {
        candidates
            .iter()
            .zip(configurations)
            .map(|(schedule, key)| {
                (
                    schedule.pipeline_stages().map(NonZeroUsize::get),
                    schedule.buffering_depth().map(NonZeroUsize::get),
                    schedule.maximum_scratch_bytes(),
                    key,
                )
            })
            .collect::<Vec<_>>()
    }

    /// Rebuilds only the final field of the versioned JSON tuple. The first NUL, if present, begins the binary
    /// seed identity appended by [`SessionKernelTuningRunner::with_seed_inputs`]. Preserve that suffix verbatim.
    fn fallback(&self) -> Result<Option<Self>, KernelTuningError> {
        let Some(translate) = self.tuning_key_fallback else {
            return Ok(None);
        };

        let Some(configurations) =
            self.compiler_configurations.iter().map(|key| translate(key)).collect::<Option<Vec<_>>>()
        else {
            return Ok(None);
        };

        if configurations == self.compiler_configurations {
            return Ok(None);
        }

        let end = self.identity.iter().position(|&byte| byte == 0).unwrap_or(self.identity.len());
        let (base, seeds) = self.identity.split_at(end);
        let keys = serde_json::to_vec(&Self::candidate_keys(&self.candidates, &self.compiler_configurations))?;
        let Some(prefix) = base.strip_suffix(b"]").and_then(|bytes| bytes.strip_suffix(keys.as_slice())) else {
            return Ok(None);
        };

        let translated = serde_json::to_vec(&Self::candidate_keys(&self.candidates, &configurations))?;
        if prefix.len() + translated.len() + 1 + seeds.len() > MAXIMUM_IDENTITY_BYTES {
            return Ok(None);
        }

        let identity = [prefix, &translated, b"]", seeds].concat();

        Ok(Some(Self {
            candidates: self.candidates.clone(),
            compiler_configurations: configurations,
            adapter_configuration: self.adapter_configuration.clone(),
            budget: self.budget,
            identity,
            tuning_key_fallback: None,
        }))
    }

    /// Returns the lowercase SHA-256 hexadecimal digest of this request's canonical identity.
    fn identity_digest(&self) -> String {
        hex::encode(Sha256::digest(&self.identity))
    }

    /// Rejects a request whose encoded identity or complete bounded measurement record could exceed the configured
    /// size limits, before any workload runs.
    fn validate_identity_size(&self) -> Result<(), KernelTuningError> {
        // Each serialized `Duration` sample needs fewer than 64 bytes of JSON, and the fixed record envelope
        // (including the 64-character SHA-256 identity digest) needs well under 4,096 bytes.
        let maximum_record = self
            .candidates
            .len()
            .checked_mul(self.budget.repeats)
            .and_then(|samples| samples.checked_mul(64))
            .and_then(|size| size.checked_add(4096));
        if self.identity.len() > MAXIMUM_IDENTITY_BYTES || maximum_record.is_none_or(|size| size > MAXIMUM_RECORD_BYTES)
        {
            return Err(KernelTuningError::Invalid {
                message: "request identity or sample budget exceeds size limit".into(),
            });
        }
        Ok(())
    }
}

/// Execution integration for one fixed workload. Preparation must select the supplied fingerprinted schedule. Each
/// invocation must use equivalent inputs. Mutable workloads must include deterministic reset in `execute` and its
/// measured completion, while functional workloads can reuse immutable inputs. `prepare` must run normal compiler
/// admission through [`VerifiedKernel::compile`] or the XLA compiler binding before artifact reuse or execution. It
/// may compile and allocate, but must finish asynchronous setup before returning. `execute` must return the existing
/// completion of the whole invocation, retaining all needed buffers until it completes. The tuner always awaits it,
/// so returning a wrapper that is already ready for merely submitted device work violates this contract. Compilation
/// that can be cancelled should use the same cancellation signal supplied to [`KernelTuner::run`].
pub trait KernelTuningRunner {
    /// Prepares one candidate outside sample timing, including deterministic input initialization.
    ///
    /// # Errors
    ///
    /// Returns the failure of admission, compilation, or input initialization for this schedule.
    fn prepare(&mut self, schedule: &KernelSchedule) -> Result<(), KernelTuningError>;

    /// Submits one equivalent invocation with its actual completion and error chain.
    fn execute(&mut self) -> Execution<(), KernelTuningError>;
}

/// Complete measurements in candidate order. Loading validates the complete private persistence record.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KernelTuningResult {
    /// Measured samples and ranking, validated against the request.
    record: MeasurementRecord,
}

impl KernelTuningResult {
    /// Returns completed wall time samples in candidate order. No warmup or compilation times are included.
    #[inline]
    pub fn samples(&self) -> &[Vec<Duration>] {
        &self.record.samples
    }

    /// Returns the winning index into the original request's candidate sequence.
    #[inline]
    pub fn best_candidate(&self) -> usize {
        self.record.best_candidate
    }

    /// Returns the measured wall time samples of the winning candidate.
    #[inline]
    pub fn best_samples(&self) -> &[Duration] {
        &self.record.samples[self.record.best_candidate]
    }

    /// Returns the winning [`KernelSchedule`] from `request`, or [`None`] if `request` does not match this result.
    #[inline]
    pub fn best_schedule<'o>(&self, request: &'o KernelTuningRequest) -> Option<&'o KernelSchedule> {
        if self.record.identity_digest != request.identity_digest() {
            return None;
        }
        request.candidates.get(self.record.best_candidate)
    }

    /// Returns the upper median wall time sample of the winning candidate.
    #[inline]
    pub fn best_median_duration(&self) -> Duration {
        upper_median(self.best_samples())
    }

    /// Returns the upper median wall time sample for `candidate`, or [`None`] if `candidate` is out of bounds.
    #[inline]
    pub fn median_duration(&self, candidate: usize) -> Option<Duration> {
        self.record
            .samples
            .get(candidate)
            .filter(|samples| !samples.is_empty())
            .map(|samples| upper_median(samples))
    }

    /// Checks exact compatibility and all bounded record invariants before exposing persisted measurements.
    fn validate(&self, request: &KernelTuningRequest) -> Result<(), KernelTuningError> {
        if self.record.version != 1
            || self.record.identity_digest != request.identity_digest()
            || self.record.samples.len() != request.candidates.len()
            || self.record.samples.iter().any(|samples| samples.len() != request.budget.repeats)
            // The experiment expires as soon as its deadline is reached. Even without the time spent preparing
            // candidates and warming them up, the samples alone must fit strictly inside the budget.
            || self
                .record
                .samples
                .iter()
                .flatten()
                .try_fold(Duration::ZERO, |total, sample| total.checked_add(*sample))
                .is_none_or(|total| total >= request.budget.maximum_time)
            || self.record.best_candidate != Self::winner(&self.record.samples)
        {
            return Err(KernelTuningError::Invalid { message: "stale or inconsistent measurement record".into() });
        }
        Ok(())
    }

    /// Selects the lowest upper median, retaining candidate order for ties.
    fn winner(samples: &[Vec<Duration>]) -> usize {
        samples
            .iter()
            .enumerate()
            .min_by_key(|(_, samples)| upper_median(samples))
            .map(|(index, _)| index)
            .unwrap()
    }
}

/// Serialized measurements per shared tuner instance with optional atomic, checksummed auxiliary persistence. A busy
/// tuner rejects immediately rather than waiting outside the caller's deadline. Share one [`KernelTuner`] per device
/// to serialize measurements across callers in the same process, because each [`KernelTuner::new`] or
/// [`KernelTuner::for_session`] call creates its own gate. Separate processes may atomically replace complete records,
/// but they must coordinate device exclusivity themselves for meaningful timings.
pub struct KernelTuner {
    /// Exclusive measurement gate, which never protects partially published results.
    gate: Mutex<()>,

    /// Existing persistent storage, using a distinct namespace and metadata entries instead of executables.
    cache: Option<Arc<DiskCache>>,
}

impl KernelTuner {
    /// Creates a measurement owner. `None` disables persistence without changing measurement semantics.
    #[inline]
    pub fn new(cache: Option<Arc<DiskCache>>) -> Self {
        Self { gate: Mutex::new(()), cache }
    }

    /// Creates a measurement owner with its own gate that shares the auxiliary [`DiskCache`] of `session`'s
    /// compilation cache, if configured. Share one tuner per device to serialize measurements across callers.
    #[inline]
    pub fn for_session(session: &Session) -> Self {
        Self::new(session.compilation_cache().shared_disk_cache())
    }

    /// Shares the same atomic auxiliary store with whole-family measurements under a separate namespace.
    #[inline]
    pub(super) fn cache(&self) -> Option<&DiskCache> {
        self.cache.as_deref()
    }

    /// Loads only a complete compatible measurement record. On a miss, an adapter may supply one
    /// [earlier compiler key](KernelCustomCallAdapter::tuning_key_fallback) per candidate. Measurements validated
    /// under that identity are returned for `request` without rewriting the cache. Corruption remains an explicit
    /// error for either lookup.
    ///
    /// # Errors
    ///
    /// Returns [`KernelTuningError::Storage`] if reading from the disk cache fails, [`KernelTuningError::Payload`] if
    /// the stored JSON cannot be decoded, and [`KernelTuningError::Invalid`] if the record exceeds the size limit or
    /// fails compatibility validation against `request`.
    pub fn load(&self, request: &KernelTuningRequest) -> Result<Option<KernelTuningResult>, KernelTuningError> {
        let Some(cache) = &self.cache else {
            return Ok(None);
        };

        if let Some(result) = Self::load_exact(cache, request)? {
            return Ok(Some(result));
        }

        let Some(fallback) = request.fallback()? else {
            return Ok(None);
        };

        let Some(mut result) = Self::load_exact(cache, &fallback)? else {
            return Ok(None);
        };

        // Only a fully validated record may be associated with the caller's request for `best_schedule`.
        result.record.identity_digest = request.identity_digest();
        Ok(Some(result))
    }

    /// Measures every candidate and publishes only after all invocations complete within the budget.
    ///
    /// This function deliberately does not consult the cache, because callers explicitly choose [`KernelTuner::load`]
    /// or a new experiment. Cancellation and timeout never interrupt submitted work. They reject its measurement after
    /// awaiting completion. Invocation failures abort the entire experiment, and no partial record replaces an earlier
    /// successful result.
    ///
    /// # Errors
    ///
    /// Returns [`KernelTuningError::Busy`] if another measurement already holds this tuner's gate,
    /// [`KernelTuningError::Cancelled`] if `cancelled` is set, [`KernelTuningError::Timeout`] if the cooperative wall
    /// time budget expires, any error returned by `runner`, [`KernelTuningError::Invalid`] if validation or size
    /// limits fail, [`KernelTuningError::Payload`] if serialization fails, or [`KernelTuningError::Storage`] if
    /// persisting to the disk cache fails.
    #[inline]
    pub fn run(
        &self,
        request: &KernelTuningRequest,
        runner: &mut impl KernelTuningRunner,
        cancelled: &AtomicBool,
    ) -> Result<KernelTuningResult, KernelTuningError> {
        self.run_from(Instant::now(), request, runner, cancelled)
    }

    /// Reads and validates one record against the same request used to address it.
    fn load_exact(
        cache: &DiskCache,
        request: &KernelTuningRequest,
    ) -> Result<Option<KernelTuningResult>, KernelTuningError> {
        let Some(bytes) = cache.get_auxiliary("kernel-tuning-v1", &request.identity)? else {
            return Ok(None);
        };

        if bytes.len() > MAXIMUM_RECORD_BYTES {
            return Err(KernelTuningError::Invalid { message: "measurement record exceeds size limit".into() });
        }

        let result = KernelTuningResult { record: serde_json::from_slice(&bytes)? };
        result.validate(request)?;
        Ok(Some(result))
    }

    /// Shares a single non-blocking device gate between schedule tuning and whole-family selection.
    pub(super) fn enter(&self) -> Result<MutexGuard<'_, ()>, KernelTuningError> {
        // The gate mutex protects no shared mutable state. It only enforces exclusive device measurement access while
        // held, so recovering from a poisoned lock left by an earlier panicking runner is safe.
        match self.gate.try_lock() {
            Ok(guard) => Ok(guard),
            Err(TryLockError::WouldBlock) => Err(KernelTuningError::Busy),
            Err(TryLockError::Poisoned(error)) => Ok(error.into_inner()),
        }
    }

    /// Measures every candidate using `started` as the single cooperative wall time origin shared with the runner.
    fn run_from(
        &self,
        started: Instant,
        request: &KernelTuningRequest,
        runner: &mut impl KernelTuningRunner,
        cancelled: &AtomicBool,
    ) -> Result<KernelTuningResult, KernelTuningError> {
        request.budget.validate_progress(cancelled, started)?;

        let _guard = self.enter()?;
        let mut samples = Vec::with_capacity(request.candidates.len());

        for schedule in &request.candidates {
            request.budget.validate_progress(cancelled, started)?;
            runner.prepare(schedule)?;
            request.budget.validate_progress(cancelled, started)?;

            samples.push(request.budget.measure(started, cancelled, |_| runner.execute().r#await())?);
        }

        let result = KernelTuningResult {
            record: MeasurementRecord {
                version: 1,
                identity_digest: request.identity_digest(),
                best_candidate: KernelTuningResult::winner(&samples),
                samples,
            },
        };

        result.validate(request)?;
        request.budget.validate_progress(cancelled, started)?;

        if let Some(cache) = &self.cache {
            let bytes = serde_json::to_vec(&result.record)?;
            if bytes.len() > MAXIMUM_RECORD_BYTES {
                return Err(KernelTuningError::Invalid { message: "measurement record exceeds size limit".into() });
            }
            request.budget.validate_progress(cancelled, started)?;
            cache.put_auxiliary("kernel-tuning-v1", &request.identity, &bytes)?;
        }

        Ok(result)
    }
}

impl Debug for KernelTuner {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("KernelTuner")
            .field("has_cache", &self.cache.is_some())
            .finish_non_exhaustive()
    }
}

/// Request-owning single process [`Session`] kernel tuning runner that stages, compiles, and times candidate
/// [`KernelSchedule`]s against one [`VerifiedKernel`].
///
/// [`Self::new`] validates single process mesh addressability and builds its [`KernelTuningRequest`] from a single set
/// of compiler and adapter configuration queries without allocating device buffers or invoking external compiler
/// tools. During [`Self::tune`], the runner materializes and awaits the undonated seed [`Array`]s when preparing
/// the first candidate. As in [`KernelTuner::run`], the tuner holds the measurement gate, checks for cancellation
/// before and after preparation, and counts preparation toward the [time budget](KernelTuningBudget::maximum_time).
///
/// Before compilation, the runner checks each candidate's [`KernelCompilerBinding::configuration`] against the
/// fingerprinted request. It submits trials asynchronously through the [`Session`] and wraps the entire invocation's
/// [`ExecutionFence`] in [`Execution`].
///
/// [`Self::new`] rejects kernels that write no parameter and have no effects beyond the local reference state
/// discharged by [`KernelCustomCall`](crate::kernels::KernelCustomCall). Lowering or XLA would remove the unused
/// custom call, so no trial would run the kernel.
pub struct SessionKernelTuningRunner {
    /// Fingerprinted tuning request paired with this runner.
    request: KernelTuningRequest,

    /// Canonical request identity produced by [`Self::new`] for the default zero seed inputs, retained so
    /// [`Self::with_seed_inputs`] can rebuild [`Self::request`]'s identity cleanly for replacement seed workloads.
    base_identity: Vec<u8>,

    /// Runtime resources, compilation configuration, and mutable trial state used during tuning.
    state: SessionKernelTuningRunnerState,
}

impl SessionKernelTuningRunner {
    /// Constructs a [`SessionKernelTuningRunner`] and its paired [`KernelTuningRequest`] for a single process
    /// [`Session`] workload without allocating device buffers or invoking compiler admission.
    ///
    /// # Parameters
    ///
    ///   - `session`: [`Session`] owning the PJRT client, runtime providers, and default compilation options.
    ///   - `compilation_options`: [`CompilationOptions`] defining the target mesh, sharding overrides, and compiler
    ///     settings for each candidate trial.
    ///   - `kernel`: verified kernel whose schedules are tuned.
    ///   - `compiler`: kernel compiler invoked for each candidate schedule during [`Self::tune`].
    ///   - `target`: execution target validated against the session's execution facts.
    ///   - `options`: compiler options shared across candidates.
    ///   - `adapter`: custom call adapter translating compiler outputs into XLA custom calls.
    ///   - `environment`: non-empty caller-supplied workload environment bytes folded into the request identity.
    ///   - `candidates`: non-empty list of unique candidate [`KernelSchedule`]s.
    ///   - `budget`: validated [`KernelTuningBudget`] governing the tuning experiment.
    ///
    /// # Errors
    ///
    /// Returns [`KernelTuningError::Invalid`] if `environment` is empty, `compilation_options` enables profile-guided
    /// optimization, the kernel writes no elements and has no observable effect, the mesh is not a fully addressable
    /// single process mesh, the outer parameters are not arrays, or the encoded environment exceeds the identity
    /// size limit. Returns [`KernelTuningError::KernelCall`] if the kernel declares unsupported external effects or
    /// any input sharding violates local shard requirements, and [`KernelTuningError::Execution`] if querying the
    /// session target fails. Propagates the errors of [`KernelTuningRequest::new`], including failures to query a
    /// compiler configuration key or serialize the request identity.
    #[allow(clippy::too_many_arguments)]
    pub fn new<Extension, Compiler, Adapter>(
        session: &Session,
        compilation_options: CompilationOptions,
        kernel: &VerifiedKernel<'_, Extension>,
        compiler: Compiler,
        target: Compiler::Target,
        options: Compiler::Options,
        adapter: Adapter,
        environment: &[u8],
        candidates: Vec<KernelSchedule>,
        budget: KernelTuningBudget,
    ) -> Result<Self, KernelTuningError>
    where
        Extension: 'static
            + Send
            + Sync
            + PortableKernelExtension
            + Into<KernelExtension>
            + TryFrom<KernelExtension, Error = ProgramError>,
        Compiler: 'static + Send + Sync + KernelCompiler<Extension, Error: 'static + Send + Sync>,
        Compiler::Target: 'static + Send + Sync + KernelTarget,
        Compiler::Options: 'static + Send + Sync,
        Adapter: 'static + Send + Sync + KernelCustomCallAdapter<Compiler::Output, Extension>,
    {
        if environment.is_empty() {
            return Err(KernelTuningError::Invalid {
                message: "empty search, excessive candidates, or empty environment".into(),
            });
        }

        if compilation_options.profile_guided_optimization().is_some() {
            return Err(KernelTuningError::Invalid {
                message: "session kernel tuning options cannot enable profile-guided optimization".into(),
            });
        }

        let required_effect = validate_kernel_effects(kernel.effects())?;

        // `KernelCustomCall` discharges the local reference state of a kernel, so a kernel that writes no element of
        // a parameter and has no other effect becomes a custom call that nothing uses. That includes a kernel without
        // results as well as one whose results are all empty arrays, which XLA computes without the call. Lowering or
        // XLA then removes the call, and the trials would measure an empty program.
        let writes_elements = kernel
            .definition()
            .operation()
            .parameter_output_types()
            .any(|r#type| !matches!(r#type.element_count(), Ok(Some(0))));
        if !writes_elements && required_effect.is_none() {
            return Err(KernelTuningError::Invalid {
                message: "kernel writes no element of a parameter and has no observable effect, so its schedules \
                          cannot be measured"
                    .into(),
            });
        }

        let target_snapshot = session.target().map_err(KernelTuningError::from_execution_error)?;
        if !target_snapshot.is_fully_addressable_single_process_mesh(compilation_options.mesh()) {
            return Err(KernelTuningError::Invalid {
                message: "session kernel tuning requires a fully addressable single-process mesh".into(),
            });
        }

        let facts = KernelExecutionFacts::from_target(target_snapshot, compilation_options.mesh())?;

        let raw_input_types = kernel.definition().operation().input_types();
        let sharded_input_types = with_input_shardings(raw_input_types, compilation_options.input_shardings())
            .map_err(|error| KernelTuningError::Invalid { message: error.to_string() })?;

        let mut input_types = Vec::with_capacity(sharded_input_types.len());
        for input_type in &sharded_input_types {
            let Type::Array(array_type) = input_type else {
                return Err(KernelTuningError::Invalid {
                    message: "session kernel tuning requires array outer parameters".into(),
                });
            };
            input_types.push(array_type.clone());
        }
        validate_kernel_input_placements(&input_types, &compilation_options)?;

        let staged_program = kernel_program(kernel.definition(), sharded_input_types)
            .map_err(|error| KernelTuningError::Invalid { message: error.to_string() })?;

        let effective_environment =
            session.compute_kernel_tuning_environment(&compilation_options, &input_types, environment)?;
        let request = KernelTuningRequest::new(
            kernel,
            &compiler,
            &target,
            &options,
            &adapter,
            &facts,
            &effective_environment,
            candidates,
            budget,
        )?;
        let base_identity = request.identity.clone();

        let compiler = Arc::new(compiler);
        let target = Arc::new(target);
        let options = Arc::new(options);
        let adapter = Arc::new(adapter);
        let binding_factory: BindingFactory = Box::new(move |schedule, maximum_programs| {
            KernelCompilerBinding::new_with_extensions::<_, _, Extension>(
                SharedKernelCompiler(Arc::clone(&compiler)),
                Arc::clone(&target),
                Arc::clone(&options),
                *schedule,
                Arc::clone(&adapter),
                maximum_programs,
            )
        });

        Ok(Self {
            request,
            base_identity,
            state: SessionKernelTuningRunnerState {
                session: session.clone(),
                compilation_options,
                staged_program,
                input_types,
                maximum_programs: DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS,
                binding_factory,
                seed_generator: None,
                seed_inputs: None,
                prepared_program: None,
            },
        })
    }

    /// Overrides the budget passed to
    /// [`KernelDefinition::verify_with_limit`](ryft_kernels::KernelDefinition::verify_with_limit) during candidate
    /// selection. This limit affects verification only, so it leaves the request identity unchanged.
    #[inline]
    pub fn with_maximum_programs(mut self, maximum_programs: usize) -> Self {
        self.state.maximum_programs = maximum_programs;
        self
    }

    /// Replaces the default zero seed inputs with a lazy generator for the outer [`Array`] inputs (i.e., the `ReadOnly`
    /// and `ReadWrite` parameters), which is evaluated and awaited on the first candidate preparation inside
    /// [`KernelTuner::run`]'s gate and time budget. The generator receives a [`Session`] handle configured with this
    /// runner's compilation [`DeviceMesh`](ryft_core::DeviceMesh), matching the default zero seed generator.
    ///
    /// A closure cannot be fingerprinted, so `seed_identity` must identify the workload that `seed_inputs` produces
    /// (e.g., its data distribution and random seed). It replaces the default seed workload in the persisted
    /// [`KernelTuningRequest`] identity, so a record measured on one seed workload is never loaded for another.
    /// Calling this function again replaces both the generator and its identity, and discards previously
    /// materialized seed arrays.
    ///
    /// # Errors
    ///
    /// Returns [`KernelTuningError::Invalid`] when `seed_identity` is empty or the resulting request identity exceeds
    /// its size limit.
    pub fn with_seed_inputs<F>(mut self, seed_identity: &[u8], seed_inputs: F) -> Result<Self, KernelTuningError>
    where
        F: 'static + Send + FnMut(&Session) -> Result<Vec<Array>, Error>,
    {
        if seed_identity.is_empty() {
            return Err(KernelTuningError::Invalid { message: "empty seed input identity".into() });
        }

        let Some(identity_length) = self
            .base_identity
            .len()
            .checked_add(1 + size_of::<u64>())
            .and_then(|size| size.checked_add(seed_identity.len()))
            .filter(|&size| size <= MAXIMUM_IDENTITY_BYTES)
        else {
            return Err(KernelTuningError::Invalid {
                message: "request identity or sample budget exceeds size limit".into(),
            });
        };

        // `base_identity` is JSON text, which never contains a NUL byte, so the separator keeps every identity with
        // replaced seeds distinct from the default zero seeds and from any other replacement seed workload.
        let mut identity = Vec::with_capacity(identity_length);
        identity.extend_from_slice(&self.base_identity);
        identity.push(0);
        identity.extend_from_slice(&(seed_identity.len() as u64).to_le_bytes());
        identity.extend_from_slice(seed_identity);
        self.request.identity = identity;
        self.request.validate_identity_size()?;
        self.state.seed_generator = Some(Box::new(seed_inputs));
        self.state.seed_inputs = None;

        Ok(self)
    }

    /// Returns the fingerprinted [`KernelTuningRequest`] owned by this runner.
    #[inline]
    pub fn request(&self) -> &KernelTuningRequest {
        &self.request
    }

    /// Runs bounded schedule tuning through `tuner` using `cancelled` as the cooperative cancellation signal.
    ///
    /// # Errors
    ///
    /// Returns any [`KernelTuningError`] produced by [`KernelTuner::run`], seed materialization, candidate lowering
    /// or compilation, configuration drift detection, or asynchronous trial execution.
    pub fn tune(
        &mut self,
        tuner: &KernelTuner,
        cancelled: &AtomicBool,
    ) -> Result<KernelTuningResult, KernelTuningError> {
        let started = Instant::now();
        let request = &self.request;
        let mut adapter = SessionKernelTuningRunnerAdapter { request, state: &mut self.state, started, cancelled };
        let result = tuner.run_from(started, request, &mut adapter, cancelled);

        // Every submitted trial has completed. A later experiment compiles its own candidates, so only the seed arrays
        // need to survive this run, including when a trial failed or the caller canceled it.
        self.state.prepared_program = None;

        result
    }
}

impl Debug for SessionKernelTuningRunner {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SessionKernelTuningRunner")
            .field("request", &self.request)
            .field("input_types", &self.state.input_types)
            .field("maximum_programs", &self.state.maximum_programs)
            .field("has_seed_generator", &self.state.seed_generator.is_some())
            .field("has_seed_inputs", &self.state.seed_inputs.is_some())
            .field("has_prepared_program", &self.state.prepared_program.is_some())
            .finish_non_exhaustive()
    }
}

impl Session {
    /// Combines this session's defaults with `compilation_options` and encodes the effective options and
    /// `sharded_input_types` alongside `environment`. Changes to XLA flags, sharding overrides, layout directives,
    /// default F32 dot precision, ragged dot lowering strategy, or a feedback directed profile change the persistent
    /// [`KernelTuningRequest`] identity.
    ///
    /// The encoding uses serialized wire representations, JSON, and length-prefixed fields fed to SHA-256.
    /// Using [`std::hash::Hash`] could silently invalidate persisted measurements across compiler versions.
    pub(super) fn compute_kernel_tuning_environment(
        &self,
        compilation_options: &CompilationOptions,
        sharded_input_types: &[ArrayType],
        environment: &[u8],
    ) -> Result<Vec<u8>, KernelTuningError> {
        let merged_session = self.compilation_options().merge(compilation_options.session_compilation_options());
        let pjrt_bytes = merged_session.pjrt_compilation_options_with_overrides().encode_persistent(false);

        let mesh = compilation_options.mesh();
        let mut encoder = SerializationEncoder::new();
        let input_types = sharded_input_types
            .iter()
            .map(|input_type| input_type.encode(&mut encoder))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|error| KernelTuningError::Invalid { message: error.to_string() })?;
        let extent_bucketing = |bucketing: &ExtentBucketing| match bucketing {
            ExtentBucketing::PowerOfTwo => serde_json::json!(["power_of_two"]),
            ExtentBucketing::MultipleOf(multiple) => serde_json::json!(["multiple_of", multiple.get()]),
            ExtentBucketing::Boundaries(boundaries) => serde_json::json!(["boundaries", boundaries.as_ref()]),
        };

        let options = serde_json::to_vec(&(
            mesh.logical_mesh(),
            mesh.devices().iter().map(|device| (device.id(), device.process_index())).collect::<Vec<_>>(),
            input_types,
            compilation_options.input_shardings(),
            compilation_options.output_shardings(),
            compilation_options.automatic_input_layouts(),
            compilation_options.automatic_output_layouts(),
            compilation_options.keep_unused(),
            compilation_options.unread_inputs(),
            compilation_options.input_extent_bucketing().map(|bucketing| {
                (
                    bucketing.default_bucketing().map(extent_bucketing),
                    bucketing
                        .dimensions()
                        .iter()
                        .map(|(axes, bucketing)| (axes, extent_bucketing(bucketing)))
                        .collect::<Vec<_>>(),
                )
            }),
            compilation_options.feedback_directed_profile().map(FeedbackDirectedProfile::version),
            merged_session.ragged_dot_lowering_strategy().map(|strategy| match strategy {
                RaggedDotLoweringStrategy::Decomposition => "decomposition",
                RaggedDotLoweringStrategy::Instruction => "instruction",
            }),
        ))?;

        let profile = compilation_options.feedback_directed_profile().map_or(&[][..], FeedbackDirectedProfile::bytes);

        let mut hasher = Sha256::new();
        for field in [options.as_slice(), profile] {
            hasher.update((field.len() as u64).to_le_bytes());
            hasher.update(field);
        }

        // Preserve existing measurements for the backend default, including explicit resets of a session override.
        let precision = merged_session.default_f32_dot_precision().unwrap_or_default();
        if precision != DotInputPrecision::Default {
            let field = serde_json::to_vec(&("default_f32_dot_precision", precision))?;
            hasher.update((field.len() as u64).to_le_bytes());
            hasher.update(field);
        }

        let options_digest: [u8; 32] = hasher.finalize().into();

        let prefix = b"RYFT-SESSION-TUNING-ENV\0";
        let fixed_length = prefix.len() + 2 * size_of::<u64>() + options_digest.len();
        let Some(encoded_length) = fixed_length
            .checked_add(environment.len())
            .and_then(|length| length.checked_add(pjrt_bytes.len()))
            .filter(|&length| length <= MAXIMUM_IDENTITY_BYTES)
        else {
            return Err(KernelTuningError::Invalid {
                message: "request identity or sample budget exceeds size limit".into(),
            });
        };

        let mut encoded = Vec::with_capacity(encoded_length);
        encoded.extend_from_slice(prefix);
        encoded.extend_from_slice(&(environment.len() as u64).to_le_bytes());
        encoded.extend_from_slice(environment);
        encoded.extend_from_slice(&(pjrt_bytes.len() as u64).to_le_bytes());
        encoded.extend_from_slice(&pjrt_bytes);
        encoded.extend_from_slice(&options_digest);
        Ok(encoded)
    }
}

/// Private persistence record, decoded only through validation against the request.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct MeasurementRecord {
    /// Measurement encoding version.
    version: u32,

    /// Lowercase SHA-256 hexadecimal digest of the fingerprinted request identity, including methodology and limits.
    identity_digest: String,

    /// Samples from submission through completion, ordered by candidate then repetition.
    samples: Vec<Vec<Duration>>,

    /// Lowest upper median, with ties resolved by the first candidate.
    best_candidate: usize,
}

/// Type-erased factory constructing a [`KernelCompilerBinding`] for one candidate [`KernelSchedule`].
type BindingFactory = Box<dyn Fn(&KernelSchedule, usize) -> Result<KernelCompilerBinding, KernelCallError> + Send>;

/// Lazy seed input generator evaluated during candidate preparation, and retried until seeds materialize cleanly.
type SeedGenerator = Box<dyn FnMut(&Session) -> Result<Vec<Array>, Error> + Send>;

/// Runtime resources, compilation configuration, and mutable trial state owned by [`SessionKernelTuningRunner`].
struct SessionKernelTuningRunnerState {
    /// Session owning native runtime resources and compilation caches.
    session: Session,

    /// Base compilation options (e.g., mesh, XLA flags, and sharding), with donation disabled per candidate.
    compilation_options: CompilationOptions,

    /// Unselected kernel call staged as a [`FlatProgram`] over `input_types`.
    staged_program: FlatProgram<Session>,

    /// Declared outer [`ArrayType`]s for `ReadOnly` and `ReadWrite` parameters (empty for `WriteOnly`-only kernels).
    input_types: Vec<ArrayType>,

    /// Qualification budget forwarded to [`KernelCompilerBinding::new_with_extensions`].
    maximum_programs: usize,

    /// Creates a [`KernelCompilerBinding`] for each candidate using the configured compiler and custom call adapter.
    binding_factory: BindingFactory,

    /// Optional lazy seed generator evaluated once on the first candidate preparation.
    seed_generator: Option<SeedGenerator>,

    /// Materialized undonated outer seed [`Array`]s retained across all trials.
    seed_inputs: Option<Vec<Array>>,

    /// Compiled executable for the currently prepared candidate schedule.
    prepared_program: Option<CompiledProgram>,
}

impl SessionKernelTuningRunnerState {
    /// Materializes and awaits undonated outer seed [`Array`]s on the first `prepare` call, retaining `seed_generator`
    /// across failed attempts so retries never fall back to the default zero seed inputs.
    fn ensure_seed_inputs(&mut self) -> Result<(), KernelTuningError> {
        if self.seed_inputs.is_some() {
            return Ok(());
        }

        let placed = self.session.with_device_mesh(self.compilation_options.mesh().clone());

        let seeds = match self.seed_generator.as_mut() {
            Some(generator) => generator(&placed).map_err(KernelTuningError::from_execution_error)?,
            None => {
                let mut defaults = Vec::with_capacity(self.input_types.len());
                for input_type in &self.input_types {
                    let Value::Array(seed) = placed
                        .zero(&Type::Array(input_type.clone()))
                        .map_err(|error| KernelTuningError::from_execution_error(error.into()))?
                    else {
                        unreachable!("zero on an array type produces an array value");
                    };
                    defaults.push(seed);
                }
                defaults
            }
        };

        if seeds.len() != self.input_types.len() {
            return Err(KernelTuningError::Invalid {
                message: format!("expected {} seed input array(s), got {}", self.input_types.len(), seeds.len()),
            });
        }

        for (declared, actual) in self.input_types.iter().zip(&seeds) {
            if !std::ptr::eq(actual.client(), self.session.client()) {
                return Err(KernelTuningError::Invalid {
                    message: "seed input array belongs to a different PJRT client than the tuning session".into(),
                });
            }

            if actual.mesh() != self.compilation_options.mesh() {
                return Err(KernelTuningError::Invalid {
                    message: "seed input array mesh differs from the tuning compilation options mesh".into(),
                });
            }

            validate_input_type(declared, &actual.r#type())
                .map_err(|error| KernelTuningError::Invalid { message: error.to_string() })?;

            actual.block_until_ready().map_err(KernelTuningError::from_execution_error)?;
        }

        self.seed_inputs = Some(seeds);

        Ok(())
    }

    /// Prepares `schedule` by releasing any prior candidate executable, materializing seeds within the cooperative
    /// budget, verifying configuration stability via [`KernelCompilerBinding::matches_configuration_components`], and
    /// compiling the candidate uncached so discarded trial executables do not pollute session or persistent caches.
    /// Cancellation and the deadline are checked again after lowering, which compiles the kernel, so that neither
    /// starts PJRT compilation.
    fn prepare_candidate(
        &mut self,
        request: &KernelTuningRequest,
        schedule: &KernelSchedule,
        started: Instant,
        cancelled: &AtomicBool,
    ) -> Result<(), KernelTuningError> {
        self.prepared_program = None;

        let Some(candidate_index) = request.candidates.iter().position(|candidate| candidate == schedule) else {
            return Err(KernelTuningError::Invalid { message: "schedule is not part of this tuning request".into() });
        };

        self.ensure_seed_inputs()?;
        request.budget.validate_progress(cancelled, started)?;

        let binding = (self.binding_factory)(schedule, self.maximum_programs)?;
        if !binding.matches_configuration_components(
            &request.compiler_configurations[candidate_index],
            &request.adapter_configuration,
        ) {
            return Err(KernelCallError::Invalid {
                message:
                    "selected kernel compiler or custom call adapter configuration changed after request construction"
                        .to_owned(),
            }
            .into());
        }

        // Constructing the binding queries the compiler and adapter again. Check the budget before starting lowering,
        // which can invoke external compiler processes.
        request.budget.validate_progress(cancelled, started)?;

        let candidate_options = self
            .compilation_options
            .clone()
            .with_donation_flags(vec![false; self.input_types.len()])
            .with_kernel_compiler_binding(binding);
        let lowered = self
            .session
            .lower_program(&self.staged_program, 0, &candidate_options)
            .map_err(KernelTuningError::from_compilation_error)?;
        request.budget.validate_progress(cancelled, started)?;
        self.prepared_program =
            Some(self.session.compile_program(&lowered).map_err(KernelTuningError::from_compilation_error)?);

        Ok(())
    }

    /// Submits one asynchronous trial of the currently prepared candidate, retaining input and output buffers
    /// until the whole invocation [`ExecutionFence`] completes.
    fn execute_candidate(&mut self) -> Execution<(), KernelTuningError> {
        let Some(program) = self.prepared_program.as_ref() else {
            return Execution::ready(Err(KernelTuningError::Invalid {
                message: "no candidate executable has been prepared".into(),
            }));
        };

        let Some(seeds) = self.seed_inputs.as_ref() else {
            return Execution::ready(Err(KernelTuningError::Invalid {
                message: "seed input arrays have not been initialized".into(),
            }));
        };

        match self.session.execute_async_using_arrays(program, seeds.clone()) {
            Ok(execution) => {
                let (outputs, fence) = execution.into_parts();
                Execution::pending(
                    Ok(()),
                    ReferenceCompletion::new(TrialCompletion { fence, _outputs: outputs }),
                    |message| KernelTuningError::Execution { message: message.to_string() },
                )
            }
            Err(error) => Execution::ready(Err(KernelTuningError::from_execution_error(error))),
        }
    }
}

/// Private [`KernelTuningRunner`] adapter delegating to [`SessionKernelTuningRunnerState`] without exposing raw runner
/// hooks that could pair a runner with a mismatched [`KernelTuningRequest`].
struct SessionKernelTuningRunnerAdapter<'o> {
    /// Fingerprinted tuning request owned by the enclosing [`SessionKernelTuningRunner`].
    request: &'o KernelTuningRequest,

    /// Mutable runtime state of the enclosing [`SessionKernelTuningRunner`].
    state: &'o mut SessionKernelTuningRunnerState,

    /// Experiment start instant shared with [`KernelTuner::run_from`] to enforce the deadline after seed preparation
    /// and after kernel compilation.
    started: Instant,

    /// Cooperative cancellation flag supplied to [`SessionKernelTuningRunner::tune`].
    cancelled: &'o AtomicBool,
}

impl KernelTuningRunner for SessionKernelTuningRunnerAdapter<'_> {
    #[inline]
    fn prepare(&mut self, schedule: &KernelSchedule) -> Result<(), KernelTuningError> {
        self.state.prepare_candidate(self.request, schedule, self.started, self.cancelled)
    }

    #[inline]
    fn execute(&mut self) -> Execution<(), KernelTuningError> {
        self.state.execute_candidate()
    }
}

/// Completion handle wrapping one trial's [`ExecutionFence`] and retaining its output [`Array`]s until completion.
struct TrialCompletion {
    /// Whole invocation PJRT execution fence.
    fence: ExecutionFence,

    /// Output arrays retained until the execution fence completes.
    _outputs: Vec<Array>,
}

impl ReferenceCompletionBackend for TrialCompletion {
    #[inline]
    fn r#await(&self) -> Result<(), Arc<str>> {
        self.fence.block_until_ready().map_err(|error| Arc::from(error.to_string()))
    }

    #[inline]
    fn is_ready(&self) -> Result<bool, Arc<str>> {
        self.fence.is_ready().map_err(|error| Arc::from(error.to_string()))
    }
}

/// Shares a compiler, its target and its options across candidate bindings without requiring `Clone`. Forwards both
/// [configuration keys](KernelCompilerConfiguration) so tuning preserves the compiler's treatment of ignored settings.
struct SharedKernelCompiler<Compiler>(Arc<Compiler>);

impl<Compiler: KernelCompilerConfiguration> KernelCompilerConfiguration for SharedKernelCompiler<Compiler> {
    type Target = Arc<Compiler::Target>;
    type Options = Arc<Compiler::Options>;
    type Error = Compiler::Error;

    #[inline]
    fn configuration_key(
        &self,
        target: &Self::Target,
        options: &Self::Options,
        schedule: &KernelSchedule,
    ) -> Result<Vec<u8>, KernelCompilationError<Self::Error>> {
        self.0.configuration_key(target, options, schedule)
    }

    #[inline]
    fn code_generation_key(
        &self,
        target: &Self::Target,
        options: &Self::Options,
        report: &KernelCompilerReport,
    ) -> Result<Vec<u8>, KernelCompilationError<Self::Error>> {
        self.0.code_generation_key(target, options, report)
    }
}

impl<Extension, Compiler> KernelCompiler<Extension> for SharedKernelCompiler<Compiler>
where
    Extension: PortableKernelExtension,
    Compiler: KernelCompiler<Extension>,
{
    type Output = Compiler::Output;

    #[inline]
    fn report(
        &self,
        kernel: &VerifiedKernel<'_, Extension>,
        target: &Self::Target,
        options: &Self::Options,
        schedule: &KernelSchedule,
    ) -> KernelCompilerReport {
        self.0.report(kernel, target, options, schedule)
    }

    #[inline]
    fn admit(
        &self,
        kernel: &VerifiedKernel<'_, Extension>,
        target: &Self::Target,
        options: &Self::Options,
        schedule: &KernelSchedule,
    ) -> Result<(), KernelCompilationError<Self::Error>> {
        self.0.admit(kernel, target, options, schedule)
    }

    #[inline]
    fn compile(
        &self,
        kernel: &VerifiedKernel<'_, Extension>,
        target: &Self::Target,
        options: &Self::Options,
        schedule: &KernelSchedule,
    ) -> Result<Self::Output, KernelCompilationError<Self::Error>> {
        self.0.compile(kernel, target, options, schedule)
    }
}

/// Returns the upper median of a non-empty wall time sample slice.
pub(super) fn upper_median(samples: &[Duration]) -> Duration {
    let mut sorted = samples.to_vec();
    sorted.sort_unstable();
    sorted[sorted.len() / 2]
}

#[cfg(test)]
pub(super) mod tests {
    use std::collections::HashMap;
    use std::convert::Infallible;
    use std::error::Error as StandardError;
    use std::sync::atomic::{AtomicU8, AtomicUsize};
    use std::sync::{OnceLock, mpsc};
    use std::thread;

    use pretty_assertions::assert_eq;

    use ryft_core::{
        Array as CoreArray, ArrayIrValue, ArrayOperation, CustomCallOperation, DataType, Device, DeviceMesh,
        EffectClass, LogicalMesh, MeshAxis, MeshAxisType, Placeholder, ProgramBuilder as CoreProgramBuilder,
        ReferenceRead, ReferenceWrite, Sharding, ShardingDimension, TypeError,
    };
    use ryft_kernels::{
        Grid, KernelCallOperation, KernelDefinition, KernelOperation as PortableKernelOperation, KernelParameter,
        KernelParameterAccess, KernelSetting,
    };
    use ryft_pjrt::extensions::ffi::{
        FfiCallFrame, FfiHandler, FfiHandlerTraits, FfiTypeId, XLA_FFI_CallFrame, XLA_FFI_Error, XLA_FFI_Handler,
    };
    use ryft_pjrt::protos::OptionValue;
    use ryft_pjrt::{Client, Error as PjrtError, Version};

    use crate::kernels::tests::FixtureAdapter;
    use crate::kernels::unbound_kernel_axis_message;
    use crate::sessions::tests::domain_mesh;
    use crate::tests::{cpu_client, hash_of, other_cpu_client, session_with_remote_devices};
    use crate::{InputExtentBucketing, ProfileGuidedOptimizationOptions, SessionCompilationOptions};

    use super::*;

    /// Supplies the same configuration key for every schedule so each schedule must contribute its own identity.
    #[derive(Default)]
    struct Compiler {
        /// Optional failure when computing the configuration key.
        configuration_error: Option<&'static str>,
    }

    impl KernelCompilerConfiguration for Compiler {
        type Target = Target;
        type Options = u8;
        type Error = io::Error;

        fn configuration_key(
            &self,
            target: &Target,
            options: &u8,
            schedule: &KernelSchedule,
        ) -> Result<Vec<u8>, KernelCompilationError<Self::Error>> {
            let _ = (target, schedule);
            if let Some(message) = self.configuration_error {
                return Err(KernelCompilationError::Compiler(io::Error::other(message)));
            }
            Ok(vec![*options])
        }
    }

    impl KernelCompiler for Compiler {
        type Output = ();

        fn admit(
            &self,
            kernel: &VerifiedKernel<'_>,
            target: &Target,
            options: &u8,
            schedule: &KernelSchedule,
        ) -> Result<(), KernelCompilationError<Self::Error>> {
            let _ = (kernel, target, options, schedule);
            panic!("constructing or loading measurements must not invoke compiler admission")
        }

        fn compile(
            &self,
            kernel: &VerifiedKernel<'_>,
            target: &Target,
            options: &u8,
            schedule: &KernelSchedule,
        ) -> Result<(), KernelCompilationError<Self::Error>> {
            let _ = (kernel, target, options, schedule);
            panic!("constructing or loading measurements must not invoke compilation")
        }
    }

    /// Controls admission of the execution facts independently of compiler configuration.
    enum Target {
        Accepted,
        Rejected,
    }

    impl KernelTarget for Target {
        fn admit_execution(&self, facts: &KernelExecutionFacts) -> Result<(), KernelCallError> {
            let _ = facts;
            match self {
                Self::Accepted => Ok(()),
                Self::Rejected => Err(KernelCallError::Invalid { message: "target rejected execution facts".into() }),
            }
        }
    }

    /// Fixture adapter with a distinct ABI identity.
    struct Adapter(u8);

    impl KernelCustomCallAdapter<()> for Adapter {
        fn configuration_key(&self) -> Result<Vec<u8>, KernelCallError> {
            Ok(vec![self.0])
        }

        fn custom_call(
            &self,
            kernel: &VerifiedKernel<'_>,
            output: &(),
        ) -> Result<CustomCallOperation, KernelCallError> {
            let _ = (kernel, output);
            Ok(CustomCallOperation::new("fixture", vec![]))
        }
    }

    /// Counts actual completion observation separately from submission.
    struct Completion(Arc<AtomicUsize>);

    impl ReferenceCompletionBackend for Completion {
        fn r#await(&self) -> Result<(), Arc<str>> {
            self.0.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }

        fn is_ready(&self) -> Result<bool, Arc<str>> {
            Ok(false)
        }
    }

    /// Executes completed CPU work through the canonical completion wrapper without supplying fabricated timings.
    #[derive(Default)]
    struct Runner {
        /// Schedule preparation order.
        schedules: Vec<KernelSchedule>,

        /// Independently observed completions.
        completed: Arc<AtomicUsize>,
    }

    impl KernelTuningRunner for Runner {
        fn prepare(&mut self, schedule: &KernelSchedule) -> Result<(), KernelTuningError> {
            self.schedules.push(*schedule);
            Ok(())
        }

        fn execute(&mut self) -> Execution<(), KernelTuningError> {
            Execution::pending(Ok(()), ReferenceCompletion::new(Completion(self.completed.clone())), |message| {
                KernelTuningError::Invalid { message: message.to_string() }
            })
        }
    }

    /// Supplies unsorted samples with a unique winner for deterministic ranking and cache validation tests.
    fn measurements(request: &KernelTuningRequest) -> KernelTuningResult {
        let result = KernelTuningResult {
            record: MeasurementRecord {
                version: 1,
                identity_digest: request.identity_digest(),
                samples: vec![
                    vec![Duration::from_nanos(3), Duration::from_nanos(1)],
                    vec![Duration::from_nanos(1), Duration::from_nanos(2)],
                ],
                best_candidate: 1,
            },
        };
        result.validate(request).unwrap();
        result
    }

    /// Constructs a fingerprinted empty kernel workload without external state or device dependencies.
    fn request() -> KernelTuningRequest {
        request_with_budget(
            1,
            2,
            "1",
            b"empty-workload",
            vec![KernelSchedule::default(), KernelSchedule::default().with_maximum_scratch_bytes(0)],
            KernelTuningBudget::new(2, 1, 2, Duration::from_secs(10)).unwrap(),
        )
        .unwrap()
    }

    /// Varies independently owned identity components while retaining one semantic workload and default budget.
    fn request_with(
        options: u8,
        adapter: u8,
        platform_version: &str,
        environment: &[u8],
        candidates: Vec<KernelSchedule>,
    ) -> Result<KernelTuningRequest, KernelTuningError> {
        request_with_budget(
            options,
            adapter,
            platform_version,
            environment,
            candidates,
            KernelTuningBudget::new(2, 1, 2, Duration::from_secs(10)).unwrap(),
        )
    }

    /// Varies independently owned identity components and explicit budget while retaining one semantic workload.
    fn request_with_budget(
        options: u8,
        adapter: u8,
        platform_version: &str,
        environment: &[u8],
        candidates: Vec<KernelSchedule>,
        budget: KernelTuningBudget,
    ) -> Result<KernelTuningRequest, KernelTuningError> {
        let definition: KernelDefinition =
            KernelDefinition::trace(KernelCallOperation::new(Grid::new(vec![]).unwrap(), vec![]).unwrap(), |_| Ok(()))
                .unwrap();
        let kernel = definition.verify().unwrap();
        KernelTuningRequest::new(
            &kernel,
            &Compiler::default(),
            &Target::Accepted,
            &options,
            &Adapter(adapter),
            &KernelExecutionFacts::new(
                "fixture",
                platform_version,
                Version { major: 0, minor: 115 },
                false,
                Default::default(),
                vec![],
            ),
            environment,
            candidates,
            budget,
        )
    }

    /// Name of the FFI target that [`register_noop_handler`] registers and [`DynamicAdapter`] calls.
    const NOOP_TARGET_NAME: &str = "ryft.tests.session_kernel_tuning_noop";

    /// Registers, once per process, a CPU FFI handler for [`NOOP_TARGET_NAME`] that leaves its outputs untouched.
    fn register_noop_handler(client: &Client<'_>) {
        static REGISTRATION: OnceLock<()> = OnceLock::new();

        /// Registers metadata when XLA requests it and reports success without touching the input or output buffers.
        ///
        /// # Safety
        ///
        /// XLA must supply a valid call frame for the duration of this callback.
        unsafe extern "C" fn noop_handler(call_frame: *mut XLA_FFI_CallFrame) -> *mut XLA_FFI_Error {
            if let Ok(frame) = unsafe { FfiCallFrame::from_c_api(call_frame) } {
                let _ = frame.register_metadata(FfiTypeId::default());
            }
            std::ptr::null_mut()
        }

        REGISTRATION.get_or_init(|| {
            client
                .register_ffi_handler(
                    NOOP_TARGET_NAME,
                    client.platform_name().unwrap(),
                    FfiHandler::from(noop_handler as XLA_FFI_Handler),
                    FfiHandlerTraits::NONE,
                )
                .unwrap();
        });
    }

    /// Records the schedules that it compiles, with a configuration key that `dynamic_tag` can change after a request
    /// was built.
    #[derive(Default)]
    struct CountingCompiler {
        /// Number of calls to [`KernelCompiler::report`] while inspecting and preparing candidates.
        reports: Arc<AtomicUsize>,

        /// Schedules compiled through the binding, in compilation order.
        compiled_schedules: Arc<Mutex<Vec<KernelSchedule>>>,

        /// Interior mutable component of the configuration key.
        dynamic_tag: Arc<AtomicU8>,
    }

    impl KernelCompilerConfiguration for CountingCompiler {
        type Target = Target;
        type Options = u8;
        type Error = io::Error;

        fn configuration_key(
            &self,
            target: &Target,
            options: &u8,
            schedule: &KernelSchedule,
        ) -> Result<Vec<u8>, KernelCompilationError<Self::Error>> {
            let _ = target;
            Ok(vec![
                *options,
                self.dynamic_tag.load(Ordering::SeqCst),
                schedule.pipeline_stages().map_or(0, |stages| stages.get() as u8),
            ])
        }
    }

    impl KernelCompiler for CountingCompiler {
        type Output = ();

        fn report(
            &self,
            _kernel: &VerifiedKernel<'_>,
            _target: &Target,
            _options: &u8,
            schedule: &KernelSchedule,
        ) -> KernelCompilerReport {
            self.reports.fetch_add(1, Ordering::Relaxed);
            // The fixture needs no scratch. An explicit limit still constrains admission even when the compiler
            // omits it from both the effective schedule and its code generation key.
            let effective = schedule.without_buffering_depth().without_maximum_scratch_bytes();
            let report = KernelCompilerReport::new(*schedule, effective);
            if let Some(depth) = schedule.buffering_depth()
                && depth.get() > 8
            {
                return report.with_setting(
                    "buffering_depth",
                    KernelSetting::Rejected { requested: depth.to_string(), reason: "fixture depth limit".into() },
                );
            }
            report
        }

        fn admit(
            &self,
            kernel: &VerifiedKernel<'_>,
            target: &Target,
            options: &u8,
            schedule: &KernelSchedule,
        ) -> Result<(), KernelCompilationError<Self::Error>> {
            let _ = (kernel, target, options, schedule);
            Ok(())
        }

        fn compile(
            &self,
            kernel: &VerifiedKernel<'_>,
            target: &Target,
            options: &u8,
            schedule: &KernelSchedule,
        ) -> Result<(), KernelCompilationError<Self::Error>> {
            let _ = (kernel, target, options);
            self.compiled_schedules.lock().unwrap().push(*schedule);
            Ok(())
        }
    }

    /// Uses the schedule tuner's compiler decisions with a registered CPU handler in region selection tests.
    pub(in crate::kernels) fn schedule_binding(
        schedule: KernelSchedule,
        handler: &'static str,
        reports: Arc<AtomicUsize>,
    ) -> KernelCompilerBinding {
        let compiler = CountingCompiler { reports, dynamic_tag: Arc::new(AtomicU8::new(1)), ..Default::default() };
        KernelCompilerBinding::new(compiler, Target::Accepted, 1, schedule, FixtureAdapter::new(handler), 1024).unwrap()
    }

    /// Builds a kernel custom call to [`NOOP_TARGET_NAME`], with a configuration key that `tag` can change after a
    /// request was built.
    struct DynamicAdapter {
        /// Interior mutable configuration key.
        tag: Arc<AtomicU8>,
    }

    impl KernelCustomCallAdapter<()> for DynamicAdapter {
        fn configuration_key(&self) -> Result<Vec<u8>, KernelCallError> {
            Ok(vec![self.tag.load(Ordering::SeqCst)])
        }

        fn custom_call(
            &self,
            kernel: &VerifiedKernel<'_>,
            output: &(),
        ) -> Result<CustomCallOperation, KernelCallError> {
            let _ = output;
            let operation = kernel.definition().operation();
            let output_types = operation.parameter_output_types().cloned().collect::<Vec<_>>();
            let mut custom_call = CustomCallOperation::new(NOOP_TARGET_NAME, output_types);
            for (output_index, input_index) in operation.aliases() {
                custom_call = custom_call.with_input_output_alias(input_index, output_index)?;
            }
            Ok(custom_call)
        }
    }

    /// Returns a kernel with scalar `f32` `ReadOnly`, `ReadWrite`, and `WriteOnly` parameters, in that order.
    fn mixed_kernel_definition() -> KernelDefinition {
        let scalar = ArrayType::scalar(DataType::F32);
        let call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                KernelParameter::whole_array(scalar.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                KernelParameter::whole_array(scalar.clone(), KernelParameterAccess::ReadWrite).unwrap(),
                KernelParameter::whole_array(scalar, KernelParameterAccess::WriteOnly).unwrap(),
            ],
        )
        .unwrap();
        KernelDefinition::trace(call, |(references, _)| {
            let loaded = references[0].read()?;
            let current = references[1].read()?;
            references[1].write(&(loaded + current))?;
            let zero = references[2].context().zero(&ArrayType::scalar(DataType::F32).into())?;
            references[2].write(&zero)?;
            Ok(())
        })
        .unwrap()
    }

    /// Returns two candidate schedules that differ in their number of pipeline stages.
    fn session_candidates() -> Vec<KernelSchedule> {
        vec![
            KernelSchedule::default().with_pipeline_stages(NonZeroUsize::new(1).unwrap()),
            KernelSchedule::default().with_pipeline_stages(NonZeroUsize::new(2).unwrap()),
        ]
    }

    /// Constructs a [`SessionKernelTuningRunner`] with options `7`, a [`CountingCompiler`] that records its compiled
    /// schedules in `compiled_schedules`, and a [`DynamicAdapter`].
    fn session_runner(
        session: &Session,
        compilation_options: CompilationOptions,
        kernel: &VerifiedKernel<'_>,
        environment: &[u8],
        candidates: Vec<KernelSchedule>,
        budget: KernelTuningBudget,
        compiled_schedules: Arc<Mutex<Vec<KernelSchedule>>>,
    ) -> Result<SessionKernelTuningRunner, KernelTuningError> {
        SessionKernelTuningRunner::new(
            session,
            compilation_options,
            kernel,
            CountingCompiler { compiled_schedules, dynamic_tag: Arc::new(AtomicU8::new(1)), ..Default::default() },
            Target::Accepted,
            7,
            DynamicAdapter { tag: Arc::new(AtomicU8::new(9)) },
            environment,
            candidates,
            budget,
        )
    }

    /// Returns a seed input generator for the two scalar `f32` outer inputs of [`mixed_kernel_definition`].
    fn scalar_seed_inputs(
        mesh: DeviceMesh,
        values: [f32; 2],
    ) -> impl 'static + Send + FnMut(&Session) -> Result<Vec<Array>, Error> {
        move |session| {
            let mut inputs = Vec::with_capacity(values.len());
            for value in values {
                inputs.push(Array::from_host_buffer(
                    session,
                    ArrayType::scalar(DataType::F32),
                    mesh.clone(),
                    None,
                    value.to_ne_bytes(),
                )?);
            }
            Ok(inputs)
        }
    }

    /// Checks that each wrapper of a kernel call error preserves the same classification and error identity.
    fn check_kernel_call_errors(
        map: fn(Error) -> KernelTuningError,
        expected_compiler_error: fn(KernelCallError) -> KernelTuningError,
    ) {
        let runtime = KernelCallError::from(PjrtError::internal("runtime failure"));
        let platform = KernelCallError::Platform(Arc::new(io::Error::other("platform failure")));
        let payload = KernelCallError::from(serde_json::from_str::<u8>("x").unwrap_err());
        let r#type = KernelCallError::from(TypeError::invalid("type mismatch"));
        let invalid = KernelCallError::Invalid { message: "invalid launch payload".into() };
        let unsupported = KernelCallError::UnsupportedEffect { effect: EffectClass::OrderedIo };
        let compiler = KernelCallError::Compiler(Arc::new(io::Error::other("compiler failure")));
        let wrappers: [fn(KernelCallError) -> Error; 4] = [
            Error::from,
            Error::custom,
            |error| Error::from(ProgramError::custom(error)),
            |error| Error::from(ProgramError::from(Error::from(error))),
        ];
        for wrap in wrappers {
            for preserved in [&runtime, &platform, &payload, &r#type, &invalid, &unsupported] {
                assert_eq!(map(wrap(preserved.clone())), KernelTuningError::KernelCall(preserved.clone()));
            }
            assert_eq!(map(wrap(compiler.clone())), expected_compiler_error(compiler.clone()));
        }
    }

    #[test]
    fn test_kernel_tuning_error() {
        let invalid = KernelTuningError::Invalid { message: "bad budget".into() };
        let busy = KernelTuningError::Busy;
        let cancelled = KernelTuningError::Cancelled;
        let timeout = KernelTuningError::Timeout;
        let compiler = KernelTuningError::Compiler { message: "compile failed".into() };
        let execution = KernelTuningError::Execution { message: "launch failed".into() };
        let kernel_call = KernelTuningError::from(KernelCallError::Invalid { message: "bad call".into() });
        let storage = KernelTuningError::from(io::Error::other("disk full"));
        let source = serde_json::from_str::<u8>("x").unwrap_err();
        let expected_payload = source.to_string();
        let payload = KernelTuningError::from(source);

        assert_eq!(invalid.to_string(), "invalid kernel tuning request: bad budget");
        assert_eq!(busy.to_string(), "kernel tuner is busy");
        assert_eq!(cancelled.to_string(), "kernel tuning was cancelled");
        assert_eq!(timeout.to_string(), "kernel tuning time budget expired");
        assert_eq!(compiler.to_string(), "kernel tuning compilation failed: compile failed");
        assert_eq!(execution.to_string(), "kernel tuning execution failed: launch failed");
        assert_eq!(kernel_call.to_string(), "invalid kernel custom call: bad call");
        assert_eq!(storage.to_string(), "disk full");
        assert_eq!(payload.to_string(), expected_payload);
        assert_eq!(format!("{busy:?}"), "Busy");
        assert_eq!(format!("{storage:?}"), format!("Storage({:?})", io::Error::other("disk full")));

        let variants = [
            invalid.clone(),
            busy.clone(),
            cancelled.clone(),
            timeout.clone(),
            compiler.clone(),
            execution.clone(),
            kernel_call.clone(),
            storage.clone(),
            payload.clone(),
        ];
        let mut map = HashMap::new();
        for (index, variant) in variants.iter().enumerate() {
            assert_eq!(variant, &variant.clone());
            assert_eq!(hash_of(variant), hash_of(&variant.clone()));
            map.insert(variant.clone(), index);
        }
        assert_eq!(map.len(), variants.len());
        for (index, variant) in variants.iter().enumerate() {
            assert_eq!(map.get(variant), Some(&index));
        }

        // Value-equal variants compare equal across fresh instances, while `Storage` and `Payload` compare by `Arc`
        // identity.
        assert_eq!(invalid, KernelTuningError::Invalid { message: "bad budget".into() });
        assert_ne!(invalid, KernelTuningError::Invalid { message: "other".into() });
        assert_ne!(storage, KernelTuningError::from(io::Error::other("disk full")));
        assert_ne!(payload, KernelTuningError::from(serde_json::from_str::<u8>("x").unwrap_err()));
    }

    #[test]
    fn test_kernel_tuning_error_from_compilation_error() {
        check_kernel_call_errors(KernelTuningError::from_compilation_error, KernelTuningError::KernelCall);
        assert_eq!(
            KernelTuningError::from_compilation_error(Error::custom(io::Error::other("extension failure"))),
            KernelTuningError::Compiler { message: "extension failure".into() },
        );
    }

    #[test]
    fn test_kernel_tuning_error_from_execution_error() {
        check_kernel_call_errors(KernelTuningError::from_execution_error, |_| KernelTuningError::Execution {
            message: "kernel compilation failed: compiler failure".into(),
        });
        assert_eq!(
            KernelTuningError::from_execution_error(Error::custom(io::Error::other("extension failure"))),
            KernelTuningError::Execution { message: "extension failure".into() },
        );
    }

    #[test]
    fn test_error_from_kernel_tuning_error() {
        let error = Error::from(KernelTuningError::Busy);
        assert_eq!(error.to_string(), "kernel tuner is busy");
        assert!(matches!(&error, Error::KernelTuning(KernelTuningError::Busy)));
        assert!(StandardError::source(&error).is_none());

        let with_source = Error::from(KernelTuningError::KernelCall(KernelCallError::Compiler(Arc::new(
            io::Error::other("compiler failure"),
        ))));
        assert_eq!(with_source.to_string(), "kernel compilation failed: compiler failure");
        assert_eq!(StandardError::source(&with_source).unwrap().to_string(), "compiler failure");
    }

    #[test]
    fn test_error_kernel_call_error() {
        let cause = KernelCallError::Invalid { message: "invalid launch payload".into() };
        let error = Error::custom(Error::from(ProgramError::custom(Error::from(cause.clone()))));
        assert_eq!(error.kernel_call_error(), Some(&cause));
        assert_eq!(Error::custom(io::Error::other("extension failure")).kernel_call_error(), None);
    }

    #[test]
    fn test_kernel_tuning_budget_new() {
        let budget = KernelTuningBudget::new(2, 0, 3, Duration::from_secs(1)).unwrap();
        let budgets = HashMap::from([(budget, "small")]);
        assert_eq!(budgets.get(&budget), Some(&"small"));
        let copied = budget;
        assert_eq!(budget, copied);
        assert_eq!(hash_of(&budget), hash_of(&copied));
        assert_ne!(budget, KernelTuningBudget::new(3, 0, 3, Duration::from_secs(1)).unwrap());

        // Exact maximum total sample boundary succeeds, while exceeding `MAXIMUM_TOTAL_SAMPLES` fails.
        assert_eq!(
            KernelTuningBudget::new(100, 0, 1000, Duration::from_secs(1)),
            Ok(KernelTuningBudget {
                maximum_candidates: 100,
                warmups: 0,
                repeats: 1000,
                maximum_time: Duration::from_secs(1),
            }),
        );
        for (candidates, warmups, repeats, time) in [
            (0, 0, 1, 1),
            (257, 0, 1, 1),
            (1, 1001, 1, 1),
            (1, 0, 0, 1),
            (1, 0, 1001, 1),
            (101, 0, 1000, 1),
            (256, 0, 1000, 1),
            (1, 0, 1, 0),
        ] {
            assert!(matches!(
                KernelTuningBudget::new(candidates, warmups, repeats, Duration::from_secs(time)),
                Err(KernelTuningError::Invalid { message })
                    if message == "invalid candidate, warmup, repeat, or time limit",
            ));
        }
    }

    #[test]
    fn test_kernel_tuning_budget_maximum_candidates() {
        let budget = KernelTuningBudget::new(256, 0, 1, Duration::from_secs(1)).unwrap();
        assert_eq!(budget.maximum_candidates(), 256);
    }

    #[test]
    fn test_kernel_tuning_budget_warmups() {
        for warmups in [0, 1000] {
            let budget = KernelTuningBudget::new(1, warmups, 1, Duration::from_secs(1)).unwrap();
            assert_eq!(budget.warmups(), warmups);
        }
    }

    #[test]
    fn test_kernel_tuning_budget_repeats() {
        let budget = KernelTuningBudget::new(1, 0, 1000, Duration::from_secs(1)).unwrap();
        assert_eq!(budget.repeats(), 1000);
    }

    #[test]
    fn test_kernel_tuning_budget_maximum_time() {
        let budget = KernelTuningBudget::new(1, 0, 1, Duration::from_nanos(1)).unwrap();
        assert_eq!(budget.maximum_time(), Duration::from_nanos(1));
    }

    #[test]
    fn test_kernel_tuning_request_new() {
        let first = request();
        let second = request();
        assert_eq!(first, second);
        assert!(first.identity.len() < MAXIMUM_IDENTITY_BYTES);

        // Even with identical compiler keys, candidate order and the measurement budget affect cache identity.
        let mut reversed = first.candidates.clone();
        reversed.reverse();
        let reordered = request_with(1, 2, "1", b"empty-workload", reversed).unwrap();
        assert_ne!(first.identity, reordered.identity);
        let longer = request_with_budget(
            1,
            2,
            "1",
            b"empty-workload",
            first.candidates.clone(),
            KernelTuningBudget::new(2, 1, 2, Duration::from_secs(11)).unwrap(),
        )
        .unwrap();
        assert_ne!(first.identity, longer.identity);
    }

    #[test]
    fn test_kernel_tuning_request_new_tuning_keys() {
        let definition: KernelDefinition =
            KernelDefinition::trace(KernelCallOperation::new(Grid::empty(), vec![]).unwrap(), |_| Ok(())).unwrap();
        let compiler = CountingCompiler { dynamic_tag: Arc::new(AtomicU8::new(1)), ..Default::default() };
        let facts = KernelExecutionFacts::new(
            "fixture",
            "1",
            Version { major: 0, minor: 115 },
            false,
            Default::default(),
            vec![],
        );
        let [first, second]: [KernelSchedule; 2] = session_candidates().try_into().unwrap();
        let alias = first.with_buffering_depth(NonZeroUsize::MIN);
        let rejected = first.with_buffering_depth(NonZeroUsize::new(9).unwrap());
        let limited = first.with_maximum_scratch_bytes(0);
        let request = KernelTuningRequest::new(
            &definition.verify().unwrap(),
            &compiler,
            &Target::Accepted,
            &1,
            &Adapter(2),
            &facts,
            b"workload",
            vec![alias, first, rejected, second, limited],
            KernelTuningBudget::new(5, 1, 2, Duration::from_secs(10)).unwrap(),
        )
        .unwrap();
        assert_eq!(compiler.reports.load(Ordering::Relaxed), 5);
        assert_eq!(request.candidates(), &[alias, rejected, second, limited]);
        assert_eq!(request.compiler_configurations.len(), 4);
        assert!(compiler.compiled_schedules.lock().unwrap().is_empty());
        // A compiler that does not report its treatment of this hint cannot authorize deduplication.
        let unknown = request_with(1, 2, "1", b"workload", vec![alias, first]).unwrap();
        assert_eq!(unknown.candidates(), &[alias, first]);
    }

    #[test]
    fn test_kernel_tuning_request_new_identity() {
        let baseline = request();
        let identity: serde_json::Value = serde_json::from_slice(&baseline.identity).unwrap();
        let execution = br#"[1,"fixture","1",0,115,false,[],[]]"#;
        assert_eq!(identity[4], serde_json::json!(execution.as_slice()));

        for (options, adapter, platform, environment) in [
            (3, 2, "1", b"empty-workload".as_slice()),
            (1, 3, "1", b"empty-workload".as_slice()),
            (1, 2, "2", b"empty-workload".as_slice()),
            (1, 2, "1", b"different-workload".as_slice()),
        ] {
            let changed = request_with(options, adapter, platform, environment, baseline.candidates.clone()).unwrap();
            assert_ne!(baseline, changed);
            assert_ne!(baseline.identity, changed.identity);
        }
    }

    #[test]
    fn test_kernel_tuning_request_new_search_validation() {
        assert!(matches!(
            request_with(1, 2, "1", b"workload", vec![]),
            Err(KernelTuningError::Invalid { message })
                if message == "empty search, excessive candidates, or empty environment",
        ));
        assert!(matches!(
            request_with(1, 2, "1", b"", vec![KernelSchedule::default()]),
            Err(KernelTuningError::Invalid { message })
                if message == "empty search, excessive candidates, or empty environment",
        ));
        assert!(matches!(
            request_with_budget(
                1,
                2,
                "1",
                b"workload",
                vec![
                    KernelSchedule::default(),
                    KernelSchedule::default().with_maximum_scratch_bytes(0),
                    KernelSchedule::default().with_maximum_scratch_bytes(1),
                ],
                KernelTuningBudget::new(2, 1, 2, Duration::from_secs(10)).unwrap(),
            ),
            Err(KernelTuningError::Invalid { message })
                if message == "empty search, excessive candidates, or empty environment",
        ));
        assert!(matches!(
            request_with(1, 2, "1", b"workload", vec![KernelSchedule::default(); 2]),
            Err(KernelTuningError::Invalid { message })
                if message == "duplicate candidate schedule",
        ));

        let definition: KernelDefinition =
            KernelDefinition::trace(KernelCallOperation::new(Grid::new(vec![]).unwrap(), vec![]).unwrap(), |_| Ok(()))
                .unwrap();
        let kernel = definition.verify().unwrap();
        let facts = KernelExecutionFacts::new(
            "fixture",
            "1",
            Version { major: 0, minor: 115 },
            false,
            Default::default(),
            vec![],
        );
        let budget = KernelTuningBudget::new(2, 1, 2, Duration::from_secs(10)).unwrap();
        assert!(matches!(
            KernelTuningRequest::new(
                &kernel,
                &Compiler::default(),
                &Target::Rejected,
                &1,
                &Adapter(2),
                &facts,
                b"workload",
                vec![KernelSchedule::default()],
                budget,
            ),
            Err(KernelTuningError::KernelCall(KernelCallError::Invalid { message }))
                if message == "target rejected execution facts",
        ));
        assert!(matches!(
            KernelTuningRequest::new(
                &kernel,
                &Compiler { configuration_error: Some("broken compiler key") },
                &Target::Accepted,
                &1,
                &Adapter(2),
                &facts,
                b"workload",
                vec![KernelSchedule::default()],
                budget,
            ),
            Err(KernelTuningError::KernelCall(KernelCallError::Compiler(error)))
                if matches!(error.downcast_ref::<KernelCompilationError<io::Error>>(),
                    Some(KernelCompilationError::Compiler(source)) if source.to_string() == "broken compiler key"),
        ));
    }

    #[test]
    fn test_kernel_tuning_request_new_rejects_oversized_identity() {
        // Exercises both the raw environment-length guard (`> MAXIMUM_IDENTITY_BYTES`) and the post-JSON-encoding
        // guard inside `validate_identity_size` (512 KiB of `0xff` bytes expands to ~2 MiB in JSON).
        for length in [MAXIMUM_IDENTITY_BYTES + 1, MAXIMUM_IDENTITY_BYTES / 2] {
            let environment = vec![u8::MAX; length];
            assert!(matches!(
                request_with(1, 2, "1", &environment, vec![KernelSchedule::default()]),
                Err(KernelTuningError::Invalid { message })
                    if message == "request identity or sample budget exceeds size limit",
            ));
        }
    }

    #[test]
    fn test_kernel_tuning_request_candidates() {
        assert_eq!(
            request().candidates(),
            &[KernelSchedule::default(), KernelSchedule::default().with_maximum_scratch_bytes(0)],
        );
    }

    #[test]
    fn test_kernel_tuning_request_budget() {
        let budget = KernelTuningBudget::new(2, 1, 2, Duration::from_secs(10)).unwrap();
        assert_eq!(request().budget(), budget);
    }

    #[test]
    fn test_kernel_tuning_request_fallback() {
        let mut current = request();
        assert_eq!(current.fallback().unwrap(), None);
        current.tuning_key_fallback = Some(|key| Some(key.to_vec()));
        assert_eq!(current.fallback().unwrap(), None);

        // Both candidates must translate. The longer encoded keys must still fit the request size limit.
        current.tuning_key_fallback = Some(|key| (key == [1]).then(|| vec![255]));
        let mut historical = request_with(255, 2, "1", b"empty-workload", current.candidates.clone()).unwrap();
        assert_eq!(current.fallback().unwrap(), Some(historical.clone()));

        // A custom seed can contain both the JSON encoding of the old key and embedded NUL bytes.
        let seeds = b"\0\x04\0\0\0\0\0\0\0[1]\0";
        current.identity.extend_from_slice(seeds);
        historical.identity.extend_from_slice(seeds);
        assert_eq!(current.fallback().unwrap(), Some(historical));
        current.identity.resize(MAXIMUM_IDENTITY_BYTES, 0);
        assert_eq!(current.fallback().unwrap(), None);
    }

    #[test]
    fn test_kernel_tuning_result_samples() {
        assert_eq!(
            measurements(&request()).samples(),
            &[
                vec![Duration::from_nanos(3), Duration::from_nanos(1)],
                vec![Duration::from_nanos(1), Duration::from_nanos(2)],
            ],
        );
    }

    #[test]
    fn test_kernel_tuning_result_best_candidate() {
        assert_eq!(measurements(&request()).best_candidate(), 1);
        // Equal upper medians retain caller order even if the second candidate has a smaller minimum.
        let samples =
            [vec![Duration::from_nanos(2), Duration::from_nanos(2)], vec![Duration::ZERO, Duration::from_nanos(2)]];
        assert_eq!(KernelTuningResult::winner(&samples), 0);
    }

    #[test]
    fn test_kernel_tuning_result_best_samples() {
        assert_eq!(measurements(&request()).best_samples(), &[Duration::from_nanos(1), Duration::from_nanos(2)]);
    }

    #[test]
    fn test_kernel_tuning_result_best_schedule() {
        let request = request();
        let result = measurements(&request);
        let other = request_with(3, 2, "1", b"empty-workload", request.candidates().to_vec()).unwrap();
        assert_eq!(result.best_schedule(&request), Some(&request.candidates()[1]));
        assert_eq!(result.best_schedule(&other), None);
    }

    #[test]
    fn test_kernel_tuning_result_median_duration() {
        let result = measurements(&request());
        assert_eq!(result.median_duration(0), Some(Duration::from_nanos(3)));
        assert_eq!(result.median_duration(1), Some(Duration::from_nanos(2)));
        assert_eq!(result.median_duration(2), None);
    }

    #[test]
    fn test_kernel_tuning_result_best_median_duration() {
        assert_eq!(measurements(&request()).best_median_duration(), Duration::from_nanos(2));
    }

    #[test]
    fn test_kernel_tuner_new() {
        let tuner = KernelTuner::new(None);
        assert!(tuner.cache.is_none());
        assert!(tuner.gate.try_lock().is_ok());
        assert_eq!(format!("{tuner:?}"), "KernelTuner { has_cache: false, .. }");

        let directory = tempfile::tempdir().unwrap();
        let cached = KernelTuner::new(Some(Arc::new(DiskCache::open(directory.path()).unwrap())));
        assert_eq!(format!("{cached:?}"), "KernelTuner { has_cache: true, .. }");
    }

    #[test]
    fn test_kernel_tuner_for_session() {
        let client = cpu_client(1);
        let uncached_session = Session::builder().client(client).build().unwrap();
        assert!(KernelTuner::for_session(&uncached_session).cache.is_none());

        let directory = tempfile::tempdir().unwrap();
        let first_session = Session::builder()
            .client(client)
            .disk_cache(DiskCache::open(directory.path()).unwrap())
            .build()
            .unwrap();
        let first_tuner = KernelTuner::for_session(&first_session);
        let request = request();
        let result = first_tuner.run(&request, &mut Runner::default(), &AtomicBool::new(false)).unwrap();

        let second_session = Session::builder()
            .client(client)
            .disk_cache(DiskCache::open(directory.path()).unwrap())
            .build()
            .unwrap();
        let second_tuner = KernelTuner::for_session(&second_session);
        assert_eq!(second_tuner.load(&request).unwrap(), Some(result));
    }

    #[test]
    fn test_kernel_tuner_load() {
        let request = request();
        assert_eq!(KernelTuner::new(None).load(&request).unwrap(), None);

        let directory = tempfile::tempdir().unwrap();
        let cache = Arc::new(DiskCache::open(directory.path()).unwrap());
        let tuner = KernelTuner::new(Some(cache.clone()));
        assert_eq!(tuner.load(&request).unwrap(), None);
        let result = tuner.run(&request, &mut Runner::default(), &AtomicBool::new(false)).unwrap();
        assert_eq!(tuner.load(&request), Ok(Some(result)));

        // All of these payloads have a valid checksum. Loading still checks identity, sample counts, timing,
        // and the recorded winner before returning any measurements.
        let reject = |record: MeasurementRecord| {
            cache
                .put_auxiliary("kernel-tuning-v1", &request.identity, &serde_json::to_vec(&record).unwrap())
                .unwrap();
            assert_eq!(
                tuner.load(&request),
                Err(KernelTuningError::Invalid { message: "stale or inconsistent measurement record".into() }),
            );
        };
        let valid = measurements(&request).record;
        reject(MeasurementRecord { version: 2, ..valid.clone() });
        reject(MeasurementRecord { identity_digest: "0".repeat(64), ..valid.clone() });
        reject(MeasurementRecord { best_candidate: 0, ..valid.clone() });
        reject(MeasurementRecord { best_candidate: usize::MAX, ..valid.clone() });
        reject(MeasurementRecord { samples: Vec::new(), ..valid.clone() });
        reject(MeasurementRecord { samples: vec![Vec::new(), Vec::new()], ..valid.clone() });

        // The submission through completion times alone exhaust the deadline exactly. Each sample is shorter
        // than the deadline, and the winner is correct for this tie.
        let sample = request.budget.maximum_time / 4;
        reject(MeasurementRecord { samples: vec![vec![sample; 2]; 2], best_candidate: 0, ..valid.clone() });
        reject(MeasurementRecord { samples: vec![vec![Duration::MAX; 2]; 2], best_candidate: 0, ..valid });

        cache.put_auxiliary("kernel-tuning-v1", &request.identity, b"corrupt").unwrap();
        assert!(matches!(tuner.load(&request), Err(KernelTuningError::Payload(error)) if error.is_syntax()));
        cache
            .put_auxiliary("kernel-tuning-v1", &request.identity, &vec![b' '; MAXIMUM_RECORD_BYTES + 1])
            .unwrap();
        assert!(matches!(
            tuner.load(&request),
            Err(KernelTuningError::Invalid { message }) if message == "measurement record exceeds size limit",
        ));
    }

    #[test]
    fn test_kernel_tuner_load_fallback() {
        let directory = tempfile::tempdir().unwrap();
        let cache = Arc::new(DiskCache::open(directory.path()).unwrap());
        let tuner = KernelTuner::new(Some(cache.clone()));
        let mut current = request();
        let historical = request_with(255, 2, "1", b"empty-workload", current.candidates.clone()).unwrap();
        current.tuning_key_fallback = Some(|key| (key == [1]).then(|| vec![255]));

        // Validate the original identity before associating the measurements with the current request.
        let payload = serde_json::to_vec(&measurements(&current).record).unwrap();
        cache.put_auxiliary("kernel-tuning-v1", &historical.identity, &payload).unwrap();
        assert_eq!(
            tuner.load(&current),
            Err(KernelTuningError::Invalid { message: "stale or inconsistent measurement record".into() }),
        );
        let previous = serde_json::to_vec(&measurements(&historical).record).unwrap();
        cache.put_auxiliary("kernel-tuning-v1", &historical.identity, &previous).unwrap();
        let recovered = tuner.load(&current).unwrap().unwrap();
        assert_eq!(recovered, measurements(&current));
        assert_eq!(recovered.best_schedule(&current), Some(&current.candidates[1]));
        assert_eq!(cache.get_auxiliary("kernel-tuning-v1", &current.identity).unwrap(), None);
        assert_eq!(cache.get_auxiliary("kernel-tuning-v1", &historical.identity).unwrap(), Some(previous));

        // Disabled persistence, a current hit and a corrupt current record must all bypass the translation.
        current.tuning_key_fallback = Some(|_| panic!("unexpected fallback"));
        assert_eq!(KernelTuner::new(None).load(&current).unwrap(), None);
        cache.put_auxiliary("kernel-tuning-v1", &current.identity, &payload).unwrap();
        assert_eq!(tuner.load(&current), Ok(Some(recovered)));
        cache.put_auxiliary("kernel-tuning-v1", &current.identity, b"corrupt").unwrap();
        assert!(matches!(tuner.load(&current), Err(KernelTuningError::Payload(error)) if error.is_syntax()));
    }

    #[test]
    fn test_kernel_tuner_run() {
        let request = request();
        let mut runner = Runner::default();
        let result = KernelTuner::new(None).run(&request, &mut runner, &AtomicBool::new(false)).unwrap();
        assert_eq!(runner.schedules, request.candidates);
        assert_eq!(runner.completed.load(Ordering::SeqCst), 6);
        assert_eq!(result.samples().iter().map(Vec::len).collect::<Vec<_>>(), vec![2, 2]);
        result.validate(&request).unwrap();
    }

    #[test]
    fn test_kernel_tuner_run_cancelled() {
        let tuner = KernelTuner::new(None);
        let request = request();
        let mut runner = Runner::default();
        assert!(matches!(tuner.run(&request, &mut runner, &AtomicBool::new(true)), Err(KernelTuningError::Cancelled)));
        assert_eq!(runner.completed.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn test_kernel_tuner_run_busy() {
        let tuner = KernelTuner::new(None);
        let request = request();
        let mut runner = Runner::default();
        let guard = tuner.gate.lock().unwrap();
        assert!(matches!(tuner.run(&request, &mut runner, &AtomicBool::new(false)), Err(KernelTuningError::Busy)));
        drop(guard);
        assert_eq!(runner.completed.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn test_kernel_tuner_run_timeout() {
        let tuner = KernelTuner::new(None);
        let request = request_with_budget(
            1,
            2,
            "1",
            b"expired-workload",
            vec![KernelSchedule::default()],
            KernelTuningBudget::new(1, 0, 1, Duration::from_millis(1)).unwrap(),
        )
        .unwrap();
        let mut runner = Runner::default();
        let started = Instant::now() - request.budget.maximum_time;
        assert!(matches!(
            tuner.run_from(started, &request, &mut runner, &AtomicBool::new(false)),
            Err(KernelTuningError::Timeout),
        ));
        assert_eq!(runner.completed.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn test_kernel_tuner_run_preparation_deadline() {
        /// Preparation exceeds its explicit deadline without submitting work.
        struct SlowPreparation;

        impl KernelTuningRunner for SlowPreparation {
            fn prepare(&mut self, schedule: &KernelSchedule) -> Result<(), KernelTuningError> {
                let _ = schedule;
                thread::sleep(Duration::from_millis(20));
                Ok(())
            }

            fn execute(&mut self) -> Execution<(), KernelTuningError> {
                panic!("expired preparation must not submit work")
            }
        }
        let request = request_with_budget(
            1,
            2,
            "1",
            b"slow-preparation",
            vec![KernelSchedule::default(), KernelSchedule::default().with_maximum_scratch_bytes(0)],
            KernelTuningBudget::new(2, 1, 2, Duration::from_millis(10)).unwrap(),
        )
        .unwrap();
        assert!(matches!(
            KernelTuner::new(None).run(&request, &mut SlowPreparation, &AtomicBool::new(false)),
            Err(KernelTuningError::Timeout),
        ));
    }

    #[test]
    fn test_kernel_tuner_run_failure_preserves_completed_record() {
        /// Fails during completion, after submission has succeeded.
        struct FailedRunner;

        impl KernelTuningRunner for FailedRunner {
            fn prepare(&mut self, schedule: &KernelSchedule) -> Result<(), KernelTuningError> {
                let _ = schedule;
                Ok(())
            }

            fn execute(&mut self) -> Execution<(), KernelTuningError> {
                Execution::pending(Ok(()), ReferenceCompletion::ready(Err("execution failed".into())), |message| {
                    KernelTuningError::Execution { message: message.to_string() }
                })
            }
        }
        let directory = tempfile::tempdir().unwrap();
        let tuner = KernelTuner::new(Some(Arc::new(DiskCache::open(directory.path()).unwrap())));
        let request = request();
        let previous = tuner.run(&request, &mut Runner::default(), &AtomicBool::new(false)).unwrap();
        assert_eq!(
            tuner.run(&request, &mut FailedRunner, &AtomicBool::new(false)),
            Err(KernelTuningError::Execution { message: "execution failed".into() }),
        );
        assert_eq!(tuner.load(&request).unwrap(), Some(previous));
    }

    #[test]
    fn test_kernel_tuner_run_cancellation_awaits_submitted_work() {
        /// Cancels during submission while returning a completion that still must be observed.
        struct CancellingRunner<'o> {
            /// Shared cooperative cancellation signal.
            cancelled: &'o AtomicBool,

            /// Completion counter independent of cancellation.
            completed: Arc<AtomicUsize>,
        }

        impl KernelTuningRunner for CancellingRunner<'_> {
            fn prepare(&mut self, schedule: &KernelSchedule) -> Result<(), KernelTuningError> {
                let _ = schedule;
                Ok(())
            }

            fn execute(&mut self) -> Execution<(), KernelTuningError> {
                self.cancelled.store(true, Ordering::Release);
                Execution::pending(Ok(()), ReferenceCompletion::new(Completion(self.completed.clone())), |message| {
                    KernelTuningError::Invalid { message: message.to_string() }
                })
            }
        }
        let cancelled = AtomicBool::new(false);
        let mut runner = CancellingRunner { cancelled: &cancelled, completed: Arc::new(AtomicUsize::new(0)) };
        let tuner = KernelTuner::new(None);
        assert!(matches!(tuner.run(&request(), &mut runner, &cancelled), Err(KernelTuningError::Cancelled)));
        assert_eq!(runner.completed.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn test_kernel_tuner_run_concurrent_measurements() {
        /// Holds preparation until the competing caller has checked the device gate.
        struct BlockingRunner {
            /// Announces that preparation owns the gate.
            entered: mpsc::Sender<()>,

            /// Explicit release, avoiding sleeps that depend on timing.
            release: mpsc::Receiver<()>,
        }

        impl KernelTuningRunner for BlockingRunner {
            fn prepare(&mut self, schedule: &KernelSchedule) -> Result<(), KernelTuningError> {
                let _ = schedule;
                self.entered.send(()).unwrap();
                self.release.recv_timeout(Duration::from_secs(10)).unwrap();
                Ok(())
            }

            fn execute(&mut self) -> Execution<(), KernelTuningError> {
                Execution::ready(Ok(()))
            }
        }
        let tuner = KernelTuner::new(None);
        let request = request_with(1, 2, "1", b"workload", vec![KernelSchedule::default()]).unwrap();
        let (entered_sender, entered_receiver) = mpsc::channel();
        let (release_sender, release_receiver) = mpsc::channel();
        thread::scope(|scope| {
            let tuner = &tuner;
            let request = &request;
            let worker = scope.spawn(move || {
                tuner.run(
                    request,
                    &mut BlockingRunner { entered: entered_sender, release: release_receiver },
                    &AtomicBool::new(false),
                )
            });
            entered_receiver.recv_timeout(request.budget.maximum_time()).unwrap();
            assert!(matches!(
                tuner.run(request, &mut Runner::default(), &AtomicBool::new(false)),
                Err(KernelTuningError::Busy),
            ));
            release_sender.send(()).unwrap();
            worker.join().unwrap().unwrap();
        });
    }

    #[test]
    fn test_session_kernel_tuning_runner_new() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let definition = mixed_kernel_definition();
        let kernel = definition.verify().unwrap();
        let compiled_schedules = Arc::new(Mutex::new(Vec::new()));
        let runner = session_runner(
            &session,
            CompilationOptions::new(mesh),
            &kernel,
            b"mixed-signature-workload",
            session_candidates(),
            KernelTuningBudget::new(4, 1, 2, Duration::from_secs(10)).unwrap(),
            Arc::clone(&compiled_schedules),
        )
        .unwrap();

        // Construction neither compiles the kernel nor materializes seed inputs.
        assert!(compiled_schedules.lock().unwrap().is_empty());
        assert!(runner.state.seed_inputs.is_none());
        assert!(runner.state.prepared_program.is_none());
        assert_eq!(runner.state.input_types, vec![ArrayType::scalar(DataType::F32); 2]);
        assert_eq!(runner.base_identity, runner.request().identity);
        assert_eq!(
            format!("{runner:?}"),
            format!(
                "SessionKernelTuningRunner {{ request: {:?}, input_types: {:?}, maximum_programs: {}, \
                 has_seed_generator: false, has_seed_inputs: false, has_prepared_program: false, .. }}",
                runner.request(),
                runner.state.input_types,
                DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS,
            ),
        );
    }

    #[test]
    fn test_session_kernel_tuning_runner_new_validation() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let definition = mixed_kernel_definition();
        let kernel = definition.verify().unwrap();
        let candidates = vec![session_candidates()[0]];
        let budget = KernelTuningBudget::new(4, 1, 2, Duration::from_secs(10)).unwrap();
        let runner =
            |session: &Session, options: CompilationOptions, kernel: &VerifiedKernel<'_>, environment: &[u8]| {
                session_runner(
                    session,
                    options,
                    kernel,
                    environment,
                    candidates.clone(),
                    budget,
                    Arc::new(Mutex::new(Vec::new())),
                )
            };

        // The mesh spans a device that the session declares as owned by another process.
        let remote_device = Device::new(1, 1);
        let remote_session = session_with_remote_devices(client, [remote_device]);
        let multi_process_mesh = DeviceMesh::new(
            LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Auto).unwrap()]).unwrap(),
            vec![Device::new(0, 0), remote_device],
        )
        .unwrap();
        assert!(matches!(
            runner(&remote_session, CompilationOptions::new(multi_process_mesh), &kernel, b"multi-process"),
            Err(KernelTuningError::Invalid { message })
                if message == "session kernel tuning requires a fully addressable single-process mesh",
        ));
        assert!(matches!(
            runner(&session, CompilationOptions::new(mesh.clone()), &kernel, b""),
            Err(KernelTuningError::Invalid { message })
                if message == "empty search, excessive candidates, or empty environment",
        ));
        assert!(matches!(
            runner(
                &session,
                CompilationOptions::new(mesh.clone())
                    .with_profile_guided_optimization(ProfileGuidedOptimizationOptions::default()),
                &kernel,
                b"profile-guided-options",
            ),
            Err(KernelTuningError::Invalid { message })
                if message == "session kernel tuning options cannot enable profile-guided optimization",
        ));

        // External effects that `KernelCustomCall` does not support (e.g., `OrderedIo` and explicit `OrderedState`)
        // are rejected eagerly during runner construction.
        for effect in [EffectClass::OrderedIo, EffectClass::OrderedState] {
            let logical = KernelCallOperation::new(
                Grid::new(vec![]).unwrap(),
                vec![
                    KernelParameter::whole_array(ArrayType::scalar(DataType::F32), KernelParameterAccess::ReadWrite)
                        .unwrap(),
                ],
            )
            .unwrap();
            let mut builder = CoreProgramBuilder::<ArrayIrValue<CoreArray>, PortableKernelOperation>::new();
            builder.add_input(logical.parameters()[0].body_type());
            builder
                .add_instruction(
                    ArrayOperation::<CoreArray>::CustomCall(
                        CustomCallOperation::new("test.external", vec![]).with_effect_class(effect),
                    ),
                    vec![],
                    vec![],
                    None,
                )
                .unwrap();
            let body = builder.build(vec![], vec![Placeholder], vec![]).unwrap();
            let effectful_definition = KernelDefinition::new(logical, body).unwrap();
            let effectful_kernel = effectful_definition.verify().unwrap();
            assert!(matches!(
                runner(&session, CompilationOptions::new(mesh.clone()), &effectful_kernel, b"unsupported-effect"),
                Err(KernelTuningError::KernelCall(KernelCallError::UnsupportedEffect { effect: actual }))
                    if actual == effect,
            ));
        }

        // Partitioned, unconstrained, and pending-reduction input shardings are rejected across `Auto`, `Explicit`,
        // and `Manual` mesh axes, while replicated input shardings over `Auto` and `Explicit` axes tune cleanly.
        let two_device_client = cpu_client(2);
        let two_device_session = Session::builder().client(two_device_client).build().unwrap();
        let vector_type = ArrayType::new_static(DataType::F32, [2]);
        let vector_call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![KernelParameter::whole_array(vector_type, KernelParameterAccess::ReadWrite).unwrap()],
        )
        .unwrap();
        let vector_definition: KernelDefinition = KernelDefinition::trace(vector_call, |(references, _)| {
            let current = references[0].read()?;
            references[0].write(&current)?;
            Ok(())
        })
        .unwrap();
        let vector_kernel = vector_definition.verify().unwrap();
        register_noop_handler(two_device_client);
        for axis_type in [MeshAxisType::Auto, MeshAxisType::Explicit, MeshAxisType::Manual] {
            let two_device_mesh = DeviceMesh::new(
                LogicalMesh::new(vec![MeshAxis::new("x", 2, axis_type).unwrap()]).unwrap(),
                two_device_session.addressable_devices().unwrap(),
            )
            .unwrap();
            let logical_mesh = two_device_mesh.logical_mesh().clone();
            let partitioned = Sharding::new(logical_mesh.clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
            let options = CompilationOptions::new(two_device_mesh.clone());
            let placement = options.clone().with_input_placements(vec![Some(partitioned.clone())].into());
            for options in [options.with_input_shardings(vec![partitioned]), placement.clone()] {
                assert!(matches!(
                    runner(&two_device_session, options, &vector_kernel, b"partitioned-input"),
                    Err(KernelTuningError::KernelCall(KernelCallError::Invalid { message }))
                        if message == unbound_kernel_axis_message(0, "x"),
                ));
            }
            let unconstrained = Sharding::new(logical_mesh.clone(), vec![ShardingDimension::Unconstrained]).unwrap();
            assert!(matches!(
                runner(
                    &two_device_session,
                    CompilationOptions::new(two_device_mesh.clone()).with_input_shardings(vec![unconstrained]),
                    &vector_kernel,
                    b"unconstrained-input",
                ),
                Err(KernelTuningError::KernelCall(KernelCallError::Invalid { message }))
                    if message == "kernel input 0 has an unconstrained dimension placement, so it is not known to be \
                                   a local shard",
            ));
            for pending in [
                Sharding::replicated(logical_mesh.clone(), 1).with_unreduced_axes(["x"]).unwrap(),
                Sharding::replicated(logical_mesh.clone(), 1).with_reduced_axes(["x"]).unwrap(),
            ] {
                assert!(matches!(
                    runner(
                        &two_device_session,
                        CompilationOptions::new(two_device_mesh.clone()).with_input_shardings(vec![pending]),
                        &vector_kernel,
                        b"pending-reduction-input",
                    ),
                    Err(KernelTuningError::KernelCall(KernelCallError::Invalid { message }))
                        if message == "kernel input 0 carries a pending reduction, which a kernel cannot complete",
                ));
            }
            if axis_type == MeshAxisType::Manual {
                let varying = Sharding::replicated(logical_mesh.clone(), 1).with_varying_manual_axes(["x"]).unwrap();
                assert!(matches!(
                    runner(
                        &two_device_session,
                        CompilationOptions::new(two_device_mesh.clone()).with_input_shardings(vec![varying]),
                        &vector_kernel,
                        b"varying-manual-input",
                    ),
                    Err(KernelTuningError::KernelCall(KernelCallError::Invalid { message }))
                        if message == unbound_kernel_axis_message(0, "x"),
                ));
            } else {
                // Explicit replication supersedes the placement inherited from specialization.
                let replicated = Sharding::replicated(logical_mesh, 1);
                let mut replicated_runner = runner(
                    &two_device_session,
                    placement.with_input_shardings(vec![replicated]),
                    &vector_kernel,
                    b"replicated-input",
                )
                .unwrap();
                let result = replicated_runner.tune(&KernelTuner::new(None), &AtomicBool::new(false)).unwrap();
                assert_eq!(result.best_schedule(replicated_runner.request()), Some(&candidates[0]));
            }
        }
    }

    #[test]
    fn test_session_kernel_tuning_runner_new_rejects_unobservable_calls() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();

        // Lowering removes an unused pure call. A read keeps the call through lowering, but discharging the
        // reference leaves a pure custom call with no outputs, which XLA can remove.
        let read_only = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                KernelParameter::whole_array(ArrayType::scalar(DataType::F32), KernelParameterAccess::ReadOnly)
                    .unwrap(),
            ],
        )
        .unwrap();
        let unused: KernelDefinition = KernelDefinition::trace(read_only.clone(), |_| Ok(())).unwrap();
        let discharged = KernelDefinition::trace(read_only, |(references, _)| {
            references[0].read()?;
            Ok(())
        })
        .unwrap();

        // XLA also computes empty results without running the kernel.
        let empty = ArrayType::new_static(DataType::F32, [0]);
        let write_only = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![KernelParameter::whole_array(empty.clone(), KernelParameterAccess::WriteOnly).unwrap()],
        )
        .unwrap();
        let empty_result = KernelDefinition::trace(write_only, |(references, _)| {
            let zero = references[0].context().zero(&empty.clone().into())?;
            references[0].write(&zero)
        })
        .unwrap();

        for definition in [unused, discharged, empty_result] {
            let kernel = definition.verify().unwrap();
            assert!(matches!(
                session_runner(
                    &session,
                    CompilationOptions::new(mesh.clone()),
                    &kernel,
                    b"unobservable-kernel-call",
                    session_candidates(),
                    KernelTuningBudget::new(4, 1, 2, Duration::from_secs(10)).unwrap(),
                    Arc::new(Mutex::new(Vec::new())),
                ),
                Err(KernelTuningError::Invalid { message })
                    if message == "kernel writes no element of a parameter and has no observable effect, so its \
                                   schedules cannot be measured",
            ));
        }
    }

    #[test]
    fn test_session_kernel_tuning_runner_new_identity() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let definition = mixed_kernel_definition();
        let kernel = definition.verify().unwrap();
        let identity = |options: CompilationOptions| {
            session_runner(
                &session,
                options,
                &kernel,
                b"option-identity",
                vec![session_candidates()[0]],
                KernelTuningBudget::new(4, 1, 2, Duration::from_secs(10)).unwrap(),
                Arc::new(Mutex::new(Vec::new())),
            )
            .unwrap()
            .request()
            .identity
            .clone()
        };

        // The identity is deterministic, and each of `CompilationOptions` and `SessionCompilationOptions` changes it.
        let baseline = identity(CompilationOptions::new(mesh.clone()));
        assert_eq!(baseline, identity(CompilationOptions::new(mesh.clone())));

        // A different ordinary reference precision can change qualification even for the same kernel.
        assert_ne!(
            baseline,
            identity(CompilationOptions::new(mesh.clone()).with_default_f32_dot_precision(DotInputPrecision::Highest)),
        );
        assert_eq!(
            baseline,
            identity(CompilationOptions::new(mesh.clone()).with_default_f32_dot_precision(DotInputPrecision::Default)),
        );

        assert_ne!(
            baseline,
            identity(CompilationOptions::new(mesh.clone()).with_automatic_input_layouts(vec![true, false])),
        );
        assert_ne!(
            baseline,
            identity(
                CompilationOptions::new(mesh.clone())
                    .with_feedback_directed_profile(FeedbackDirectedProfile::new(vec![1, 2, 3]).with_version(2)),
            ),
        );
        assert_ne!(
            identity(
                CompilationOptions::new(mesh.clone())
                    .with_feedback_directed_profile(FeedbackDirectedProfile::new(vec![1, 2, 3]).with_version(2)),
            ),
            identity(
                CompilationOptions::new(mesh.clone())
                    .with_feedback_directed_profile(FeedbackDirectedProfile::new(vec![1, 2, 4]).with_version(2)),
            ),
        );
        assert_ne!(
            baseline,
            identity(
                CompilationOptions::new(mesh.clone())
                    .with_input_extent_bucketing(InputExtentBucketing::every_axis(ExtentBucketing::PowerOfTwo)),
            ),
        );
        assert_ne!(
            baseline,
            identity(
                CompilationOptions::new(mesh.clone()).with_session_compilation_options(
                    SessionCompilationOptions::new()
                        .with_ragged_dot_lowering_strategy(RaggedDotLoweringStrategy::Instruction),
                ),
            ),
        );
        assert_ne!(
            baseline,
            identity(
                CompilationOptions::new(mesh).with_session_compilation_options(
                    SessionCompilationOptions::new().with_pjrt_compilation_option_override(
                        "xla_cpu_enable_fast_math",
                        OptionValue::BoolField(true),
                    ),
                ),
            ),
        );
    }

    #[test]
    fn test_session_kernel_tuning_runner_with_maximum_programs() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let definition = mixed_kernel_definition();
        let kernel = definition.verify().unwrap();
        let runner = session_runner(
            &session,
            CompilationOptions::new(mesh),
            &kernel,
            b"maximum-programs",
            session_candidates(),
            KernelTuningBudget::new(4, 1, 2, Duration::from_secs(10)).unwrap(),
            Arc::new(Mutex::new(Vec::new())),
        )
        .unwrap();
        assert_eq!(runner.state.maximum_programs, DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS);
        let request = runner.request().clone();
        let runner = runner.with_maximum_programs(3);
        assert_eq!(runner.state.maximum_programs, 3);
        assert_eq!(runner.request(), &request);
    }

    #[test]
    fn test_session_kernel_tuning_runner_with_seed_inputs() {
        let client = cpu_client(1);
        register_noop_handler(client);
        let mesh = domain_mesh(client, "x", 1);
        let directory = tempfile::tempdir().unwrap();
        let session = Session::builder()
            .client(client)
            .disk_cache(DiskCache::open(directory.path()).unwrap())
            .build()
            .unwrap();
        let tuner = KernelTuner::for_session(&session);
        let definition = mixed_kernel_definition();
        let kernel = definition.verify().unwrap();
        let runner = || {
            session_runner(
                &session,
                CompilationOptions::new(mesh.clone()).with_donation_flags(vec![true, true]),
                &kernel,
                b"seed-workload",
                vec![session_candidates()[0]],
                KernelTuningBudget::new(4, 0, 1, Duration::from_secs(10)).unwrap(),
                Arc::new(Mutex::new(Vec::new())),
            )
            .unwrap()
        };

        // Each seed workload has its own identity, so a record measured on one workload is never loaded for another.
        let default_runner = runner();
        let mut first_runner =
            runner().with_seed_inputs(b"ones-and-twos", scalar_seed_inputs(mesh.clone(), [1.0, 2.0])).unwrap();
        let second_runner =
            runner().with_seed_inputs(b"fives-and-sixes", scalar_seed_inputs(mesh.clone(), [5.0, 6.0])).unwrap();
        assert_ne!(default_runner.request().identity, first_runner.request().identity);
        assert_ne!(default_runner.request().identity, second_runner.request().identity);
        assert_ne!(first_runner.request().identity, second_runner.request().identity);
        let result = first_runner.tune(&tuner, &AtomicBool::new(false)).unwrap();
        assert_eq!(tuner.load(first_runner.request()).unwrap(), Some(result));
        assert_eq!(tuner.load(second_runner.request()).unwrap(), None);
        assert_eq!(tuner.load(default_runner.request()).unwrap(), None);

        // Both inputs remain readable even though the caller's compilation options requested donation.
        let seeds = first_runner.state.seed_inputs.as_ref().unwrap();
        assert_eq!(seeds.len(), 2);
        assert_eq!(seeds[0].copy_to_host().unwrap().elements::<f32>().unwrap(), vec![1.0f32]);
        assert_eq!(seeds[1].copy_to_host().unwrap().elements::<f32>().unwrap(), vec![2.0f32]);

        // Replacing the generator replaces its identity and discards the previous seed arrays.
        let replaced_runner = first_runner
            .with_seed_inputs(b"fives-and-sixes", scalar_seed_inputs(mesh.clone(), [5.0, 6.0]))
            .unwrap();
        assert_eq!(replaced_runner.request().identity, second_runner.request().identity);
        assert!(replaced_runner.state.seed_inputs.is_none());

        assert!(matches!(
            runner().with_seed_inputs(b"", scalar_seed_inputs(mesh.clone(), [1.0, 2.0])),
            Err(KernelTuningError::Invalid { message }) if message == "empty seed input identity",
        ));
        assert!(matches!(
            runner().with_seed_inputs(&vec![0; MAXIMUM_IDENTITY_BYTES], scalar_seed_inputs(mesh, [1.0, 2.0])),
            Err(KernelTuningError::Invalid { message })
                if message == "request identity or sample budget exceeds size limit",
        ));
    }

    #[test]
    fn test_session_kernel_tuning_runner_request() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let definition = mixed_kernel_definition();
        let kernel = definition.verify().unwrap();
        let runner = session_runner(
            &session,
            CompilationOptions::new(mesh),
            &kernel,
            b"request",
            session_candidates(),
            KernelTuningBudget::new(4, 1, 2, Duration::from_secs(10)).unwrap(),
            Arc::new(Mutex::new(Vec::new())),
        )
        .unwrap();
        assert_eq!(runner.request().candidates(), session_candidates().as_slice());
        assert_eq!(runner.request().compiler_configurations, vec![vec![7, 1, 1], vec![7, 1, 2]]);
        assert_eq!(runner.request().adapter_configuration, vec![9]);
    }

    #[test]
    fn test_session_kernel_tuning_runner_tune() {
        let client = cpu_client(1);
        register_noop_handler(client);
        let mesh = domain_mesh(client, "x", 1);
        let directory = tempfile::tempdir().unwrap();
        let session = Session::builder()
            .client(client)
            .disk_cache(DiskCache::open(directory.path()).unwrap())
            .build()
            .unwrap();
        let tuner = KernelTuner::for_session(&session);
        let budget = KernelTuningBudget::new(4, 1, 2, Duration::from_secs(10)).unwrap();

        // A kernel with `ReadOnly`, `ReadWrite`, and `WriteOnly` parameters compiles every candidate schedule once,
        // reuses its undonated default seed inputs across trials, and persists the result.
        let mixed_definition = mixed_kernel_definition();
        let mixed_kernel = mixed_definition.verify().unwrap();
        let compiled_schedules = Arc::new(Mutex::new(Vec::new()));
        let mut mixed_runner = session_runner(
            &session,
            CompilationOptions::new(mesh.clone()),
            &mixed_kernel,
            b"mixed-signature-workload",
            session_candidates(),
            budget,
            Arc::clone(&compiled_schedules),
        )
        .unwrap();
        let result = mixed_runner.tune(&tuner, &AtomicBool::new(false)).unwrap();
        assert_eq!(*compiled_schedules.lock().unwrap(), session_candidates());
        assert_eq!(result.samples().iter().map(Vec::len).collect::<Vec<_>>(), vec![2, 2]);
        assert_eq!(tuner.load(mixed_runner.request()), Ok(Some(result)));
        assert!(mixed_runner.state.prepared_program.is_none());
        assert_eq!(
            mixed_runner.state.execute_candidate().r#await(),
            Err(KernelTuningError::Invalid { message: "no candidate executable has been prepared".into() }),
        );

        // A kernel with only a `WriteOnly` parameter has no outer inputs and tunes cleanly.
        let write_only_call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                KernelParameter::whole_array(ArrayType::scalar(DataType::F32), KernelParameterAccess::WriteOnly)
                    .unwrap(),
            ],
        )
        .unwrap();
        let write_only_definition: KernelDefinition = KernelDefinition::trace(write_only_call, |(references, _)| {
            let zero = references[0].context().zero(&ArrayType::scalar(DataType::F32).into())?;
            references[0].write(&zero)?;
            Ok(())
        })
        .unwrap();
        let write_only_kernel = write_only_definition.verify().unwrap();
        let mut write_only_runner = session_runner(
            &session,
            CompilationOptions::new(mesh),
            &write_only_kernel,
            b"write-only-workload",
            vec![session_candidates()[0]],
            budget,
            Arc::new(Mutex::new(Vec::new())),
        )
        .unwrap();
        let result = write_only_runner.tune(&tuner, &AtomicBool::new(false)).unwrap();
        assert_eq!(result.best_samples().len(), budget.repeats());
        assert_eq!(write_only_runner.state.seed_inputs.as_ref().unwrap().len(), 0);
    }

    #[test]
    fn test_session_kernel_tuning_runner_tune_compiles_each_candidate_once() {
        /// Checks that uncached compilation admits each candidate as part of `compile`.
        struct SinglePassCompiler {
            /// Number of `compile` calls.
            calls: Arc<AtomicUsize>,
        }

        impl KernelCompilerConfiguration for SinglePassCompiler {
            type Target = Target;
            type Options = u8;
            type Error = io::Error;

            fn configuration_key(
                &self,
                target: &Target,
                options: &u8,
                schedule: &KernelSchedule,
            ) -> Result<Vec<u8>, KernelCompilationError<Self::Error>> {
                let _ = target;
                Ok(vec![*options, schedule.pipeline_stages().map_or(0, |stages| stages.get() as u8)])
            }
        }

        impl KernelCompiler for SinglePassCompiler {
            type Output = ();

            fn admit(
                &self,
                kernel: &VerifiedKernel<'_>,
                target: &Target,
                options: &u8,
                schedule: &KernelSchedule,
            ) -> Result<(), KernelCompilationError<Self::Error>> {
                let _ = (kernel, target, options, schedule);
                panic!("uncached compilation must not call `admit` separately")
            }

            fn compile(
                &self,
                kernel: &VerifiedKernel<'_>,
                target: &Target,
                options: &u8,
                schedule: &KernelSchedule,
            ) -> Result<(), KernelCompilationError<Self::Error>> {
                let _ = (kernel, target, options, schedule);
                self.calls.fetch_add(1, Ordering::SeqCst);
                Ok(())
            }
        }

        let client = cpu_client(1);
        register_noop_handler(client);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let definition = mixed_kernel_definition();
        let kernel = definition.verify().unwrap();
        let calls = Arc::new(AtomicUsize::new(0));
        let mut runner = SessionKernelTuningRunner::new(
            &session,
            CompilationOptions::new(mesh.clone()),
            &kernel,
            SinglePassCompiler { calls: Arc::clone(&calls) },
            Target::Accepted,
            7,
            DynamicAdapter { tag: Arc::new(AtomicU8::new(9)) },
            b"uncached-compilation",
            session_candidates(),
            KernelTuningBudget::new(4, 1, 2, Duration::from_secs(10)).unwrap(),
        )
        .unwrap()
        .with_seed_inputs(b"ones-and-twos", scalar_seed_inputs(mesh, [1.0, 2.0]))
        .unwrap();
        let result = runner.tune(&KernelTuner::new(None), &AtomicBool::new(false)).unwrap();
        assert_eq!(result.samples().len(), session_candidates().len());
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        // Trial executables bypass the compilation cache of the session.
        assert_eq!(session.compilation_cache().statistics().compilations, 0);
    }

    #[test]
    fn test_session_kernel_tuning_runner_tune_rejects_configuration_drift() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let tuner = KernelTuner::new(None);
        let definition = mixed_kernel_definition();
        let kernel = definition.verify().unwrap();

        // Interior mutable compiler and adapter configurations that change after request construction are caught by
        // comparing the binding configuration with the request, before anything is compiled.
        for (compiler_tag, adapter_tag) in [(2, 9), (1, 10)] {
            let compiler_drift = Arc::new(AtomicU8::new(1));
            let adapter_drift = Arc::new(AtomicU8::new(9));
            let compiled_schedules = Arc::new(Mutex::new(Vec::new()));
            let mut runner = SessionKernelTuningRunner::new(
                &session,
                CompilationOptions::new(mesh.clone()),
                &kernel,
                CountingCompiler {
                    compiled_schedules: Arc::clone(&compiled_schedules),
                    dynamic_tag: Arc::clone(&compiler_drift),
                    ..Default::default()
                },
                Target::Accepted,
                7,
                DynamicAdapter { tag: Arc::clone(&adapter_drift) },
                b"configuration-drift",
                vec![session_candidates()[0]],
                KernelTuningBudget::new(4, 1, 2, Duration::from_secs(10)).unwrap(),
            )
            .unwrap();
            compiler_drift.store(compiler_tag, Ordering::SeqCst);
            adapter_drift.store(adapter_tag, Ordering::SeqCst);
            assert!(matches!(
                runner.tune(&tuner, &AtomicBool::new(false)),
                Err(KernelTuningError::KernelCall(KernelCallError::Invalid { message }))
                    if message
                        == "selected kernel compiler or custom call adapter configuration changed after request \
                            construction",
            ));
            assert!(compiled_schedules.lock().unwrap().is_empty());
        }
    }

    #[test]
    fn test_session_kernel_tuning_runner_tune_cancelled_during_binding() {
        let client = cpu_client(1);
        let session = Session::builder().client(client).build().unwrap();
        let definition = mixed_kernel_definition();
        let kernel = definition.verify().unwrap();
        let compiled_schedules = Arc::new(Mutex::new(Vec::new()));
        let mut runner = session_runner(
            &session,
            CompilationOptions::new(domain_mesh(client, "x", 1)),
            &kernel,
            b"cancelled-during-binding",
            session_candidates(),
            KernelTuningBudget::new(2, 0, 1, Duration::from_secs(10)).unwrap(),
            Arc::clone(&compiled_schedules),
        )
        .unwrap();

        // Cancellation during configuration queries must prevent lowering from invoking the compiler.
        let cancelled = Arc::new(AtomicBool::new(false));
        let signal = Arc::clone(&cancelled);
        let binding_factory = runner.state.binding_factory;
        runner.state.binding_factory = Box::new(move |schedule, maximum_programs| {
            let binding = binding_factory(schedule, maximum_programs)?;
            signal.store(true, Ordering::Release);
            Ok(binding)
        });
        assert_eq!(runner.tune(&KernelTuner::new(None), &cancelled), Err(KernelTuningError::Cancelled));
        assert!(compiled_schedules.lock().unwrap().is_empty());
        assert!(runner.state.prepared_program.is_none());
    }

    #[test]
    fn test_session_kernel_tuning_runner_tune_cancelled_during_kernel_compilation() {
        /// Cancels the experiment while it compiles the kernel.
        struct CancellingCompiler {
            /// Cancellation flag that the experiment observes.
            cancelled: Arc<AtomicBool>,
        }

        impl KernelCompilerConfiguration for CancellingCompiler {
            type Target = Target;
            type Options = u8;
            type Error = io::Error;

            fn configuration_key(
                &self,
                target: &Target,
                options: &u8,
                schedule: &KernelSchedule,
            ) -> Result<Vec<u8>, KernelCompilationError<Self::Error>> {
                let _ = (target, schedule);
                Ok(vec![*options])
            }
        }

        impl KernelCompiler for CancellingCompiler {
            type Output = ();

            fn admit(
                &self,
                kernel: &VerifiedKernel<'_>,
                target: &Target,
                options: &u8,
                schedule: &KernelSchedule,
            ) -> Result<(), KernelCompilationError<Self::Error>> {
                let _ = (kernel, target, options, schedule);
                Ok(())
            }

            fn compile(
                &self,
                kernel: &VerifiedKernel<'_>,
                target: &Target,
                options: &u8,
                schedule: &KernelSchedule,
            ) -> Result<(), KernelCompilationError<Self::Error>> {
                let _ = (kernel, target, options, schedule);
                self.cancelled.store(true, Ordering::SeqCst);
                Ok(())
            }
        }

        let client = cpu_client(1);
        register_noop_handler(client);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let definition = mixed_kernel_definition();
        let kernel = definition.verify().unwrap();
        let cancelled = Arc::new(AtomicBool::new(false));

        // PJRT rejects the unknown compilation option, so a cancellation instead of a compilation failure shows that
        // PJRT compilation never started after the kernel compiler returned.
        let compilation_options = CompilationOptions::new(mesh).with_session_compilation_options(
            SessionCompilationOptions::new()
                .with_pjrt_compilation_option_override("ryft_tests_unknown_option", OptionValue::BoolField(true)),
        );
        let mut runner = SessionKernelTuningRunner::new(
            &session,
            compilation_options,
            &kernel,
            CancellingCompiler { cancelled: Arc::clone(&cancelled) },
            Target::Accepted,
            7,
            DynamicAdapter { tag: Arc::new(AtomicU8::new(9)) },
            b"cancelled-kernel-compilation",
            vec![session_candidates()[0]],
            KernelTuningBudget::new(4, 1, 2, Duration::from_secs(10)).unwrap(),
        )
        .unwrap();
        let result = runner.tune(&KernelTuner::new(None), &cancelled);
        assert!(matches!(result, Err(KernelTuningError::Cancelled)), "{result:?}");
        assert!(runner.state.prepared_program.is_none());
    }

    #[test]
    fn test_session_kernel_tuning_runner_tune_clears_prepared_program_on_failure() {
        /// Succeeds for the first schedule and fails compilation for subsequent schedules.
        struct SecondCandidateFailingCompiler;

        impl KernelCompilerConfiguration for SecondCandidateFailingCompiler {
            type Target = Target;
            type Options = u8;
            type Error = io::Error;

            fn configuration_key(
                &self,
                target: &Target,
                options: &u8,
                schedule: &KernelSchedule,
            ) -> Result<Vec<u8>, KernelCompilationError<Self::Error>> {
                let _ = target;
                Ok(vec![*options, schedule.pipeline_stages().map_or(0, |stages| stages.get() as u8)])
            }
        }

        impl KernelCompiler for SecondCandidateFailingCompiler {
            type Output = ();

            fn admit(
                &self,
                kernel: &VerifiedKernel<'_>,
                target: &Target,
                options: &u8,
                schedule: &KernelSchedule,
            ) -> Result<(), KernelCompilationError<Self::Error>> {
                let _ = (kernel, target, options, schedule);
                Ok(())
            }

            fn compile(
                &self,
                kernel: &VerifiedKernel<'_>,
                target: &Target,
                options: &u8,
                schedule: &KernelSchedule,
            ) -> Result<(), KernelCompilationError<Self::Error>> {
                let _ = (kernel, target, options);
                if schedule.pipeline_stages().map(NonZeroUsize::get) == Some(2) {
                    return Err(KernelCompilationError::Compiler(io::Error::other("second candidate failed")));
                }
                Ok(())
            }
        }

        let client = cpu_client(1);
        register_noop_handler(client);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let definition = mixed_kernel_definition();
        let kernel = definition.verify().unwrap();
        let mut runner = SessionKernelTuningRunner::new(
            &session,
            CompilationOptions::new(mesh),
            &kernel,
            SecondCandidateFailingCompiler,
            Target::Accepted,
            7,
            DynamicAdapter { tag: Arc::new(AtomicU8::new(9)) },
            b"clear-prepared-program",
            session_candidates(),
            KernelTuningBudget::new(4, 0, 1, Duration::from_secs(10)).unwrap(),
        )
        .unwrap();
        assert!(matches!(
            runner.tune(&KernelTuner::new(None), &AtomicBool::new(false)),
            Err(KernelTuningError::KernelCall(KernelCallError::Compiler(error)))
                if matches!(error.downcast_ref::<KernelCompilationError<io::Error>>(),
                    Some(KernelCompilationError::Compiler(source)) if source.to_string() == "second candidate failed"),
        ));
        assert!(runner.state.prepared_program.is_none());
    }

    #[test]
    fn test_session_kernel_tuning_runner_tune_seed_preparation() {
        let client = cpu_client(1);
        register_noop_handler(client);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let tuner = KernelTuner::new(None);
        let definition = mixed_kernel_definition();
        let kernel = definition.verify().unwrap();
        let runner = |session: &Session, environment: &[u8]| {
            session_runner(
                session,
                CompilationOptions::new(mesh.clone()),
                &kernel,
                environment,
                vec![session_candidates()[0]],
                KernelTuningBudget::new(2, 0, 1, Duration::from_secs(5)).unwrap(),
                Arc::new(Mutex::new(Vec::new())),
            )
            .unwrap()
        };

        // A custom seed generator receives a session configured with the runner's compilation mesh, even when the
        // outer session has no mesh or carries a differently named mesh on the same device.
        let different_session = session.with_device_mesh(domain_mesh(client, "y", 1));
        for base_session in [&session, &different_session] {
            let mut placed_seed_runner = runner(base_session, b"placed-seed-session")
                .with_seed_inputs(b"session-mesh-seeds", |seed_session| {
                    let mut inputs = Vec::with_capacity(2);
                    for value in [1.0f32, 2.0] {
                        inputs.push(Array::from_host_buffer(
                            seed_session,
                            ArrayType::scalar(DataType::F32),
                            None,
                            None,
                            value.to_ne_bytes(),
                        )?);
                    }
                    Ok(inputs)
                })
                .unwrap();
            placed_seed_runner.tune(&tuner, &AtomicBool::new(false)).unwrap();
            for seed in placed_seed_runner.state.seed_inputs.as_ref().unwrap() {
                assert_eq!(seed.mesh(), &mesh);
            }
        }

        // Seed generation runs inside the cancellation check of `KernelTuner::run` rather than during construction.
        let cancelled_invocations = Arc::new(AtomicUsize::new(0));
        let cancelled_generator_invocations = Arc::clone(&cancelled_invocations);
        let mut cancelled_runner = runner(&session, b"cancelled-seed")
            .with_seed_inputs(b"empty", move |_| {
                cancelled_generator_invocations.fetch_add(1, Ordering::SeqCst);
                Ok(Vec::new())
            })
            .unwrap();
        assert!(matches!(cancelled_runner.tune(&tuner, &AtomicBool::new(true)), Err(KernelTuningError::Cancelled)));
        assert_eq!(cancelled_invocations.load(Ordering::SeqCst), 0);

        // Wrong seed count, mismatched array type, foreign PJRT client, and mismatched mesh are rejected as invalid
        // tuning requests.
        let wrong_count_mesh = mesh.clone();
        let mut wrong_count_runner = runner(&session, b"wrong-count")
            .with_seed_inputs(b"one-seed", move |session| {
                Ok(vec![Array::from_host_buffer(
                    session,
                    ArrayType::scalar(DataType::F32),
                    wrong_count_mesh.clone(),
                    None,
                    1.0f32.to_ne_bytes(),
                )?])
            })
            .unwrap();
        assert!(matches!(
            wrong_count_runner.tune(&tuner, &AtomicBool::new(false)),
            Err(KernelTuningError::Invalid { message }) if message == "expected 2 seed input array(s), got 1",
        ));

        let wrong_type_mesh = mesh.clone();
        let expected_wrong_type = ArrayType::scalar(DataType::I32)
            .with_sharding(Sharding::replicated(mesh.logical_mesh().clone(), 0))
            .unwrap();
        let expected_wrong_type_message = format!(
            "runtime input type `{expected_wrong_type}` does not refine declared type `{}`",
            ArrayType::scalar(DataType::F32),
        );
        let mut wrong_type_runner = runner(&session, b"wrong-type")
            .with_seed_inputs(b"i32-seeds", move |session| {
                Ok(vec![
                    Array::from_host_buffer(
                        session,
                        ArrayType::scalar(DataType::I32),
                        wrong_type_mesh.clone(),
                        None,
                        1i32.to_ne_bytes(),
                    )?,
                    Array::from_host_buffer(
                        session,
                        ArrayType::scalar(DataType::F32),
                        wrong_type_mesh.clone(),
                        None,
                        2.0f32.to_ne_bytes(),
                    )?,
                ])
            })
            .unwrap();
        assert!(matches!(
            wrong_type_runner.tune(&tuner, &AtomicBool::new(false)),
            Err(KernelTuningError::Invalid { message }) if message == expected_wrong_type_message,
        ));

        let foreign_client = other_cpu_client(1);
        let foreign_mesh = domain_mesh(foreign_client, "x", 1);
        let foreign_session = Session::builder().client(foreign_client).build().unwrap();
        let mut foreign_seed_inputs = scalar_seed_inputs(foreign_mesh, [1.0, 2.0]);
        let mut wrong_client_runner = runner(&session, b"wrong-client")
            .with_seed_inputs(b"foreign-client", move |_| foreign_seed_inputs(&foreign_session))
            .unwrap();
        assert!(matches!(
            wrong_client_runner.tune(&tuner, &AtomicBool::new(false)),
            Err(KernelTuningError::Invalid { message })
                if message == "seed input array belongs to a different PJRT client than the tuning session",
        ));

        let different_mesh = domain_mesh(client, "other", 1);
        let mut wrong_mesh_runner = runner(&session, b"wrong-mesh")
            .with_seed_inputs(b"other-mesh", scalar_seed_inputs(different_mesh, [1.0, 2.0]))
            .unwrap();
        assert!(matches!(
            wrong_mesh_runner.tune(&tuner, &AtomicBool::new(false)),
            Err(KernelTuningError::Invalid { message })
                if message == "seed input array mesh differs from the tuning compilation options mesh",
        ));
    }

    #[test]
    fn test_session_kernel_tuning_runner_tune_retries_failed_seed_generation() {
        let client = cpu_client(1);
        register_noop_handler(client);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let tuner = KernelTuner::new(None);
        let definition = mixed_kernel_definition();
        let kernel = definition.verify().unwrap();

        // A failed generator remains installed so the next tuning run retries the same seed workload.
        let retry_attempts = Arc::new(AtomicUsize::new(0));
        let retry_generator_attempts = Arc::clone(&retry_attempts);
        let mut retry_seed_inputs = scalar_seed_inputs(mesh.clone(), [3.0, 4.0]);
        let mut retry_runner = session_runner(
            &session,
            CompilationOptions::new(mesh),
            &kernel,
            b"retryable-seed",
            vec![session_candidates()[0]],
            KernelTuningBudget::new(2, 0, 1, Duration::from_secs(5)).unwrap(),
            Arc::new(Mutex::new(Vec::new())),
        )
        .unwrap()
        .with_seed_inputs(b"threes-and-fours", move |session| {
            if retry_generator_attempts.fetch_add(1, Ordering::SeqCst) == 0 {
                return Err(Error::from(ProgramError::InvalidArgument {
                    message: "transient seed upload failure".into(),
                }));
            }
            retry_seed_inputs(session)
        })
        .unwrap();
        assert!(matches!(
            retry_runner.tune(&tuner, &AtomicBool::new(false)),
            Err(KernelTuningError::Execution { message }) if message == "transient seed upload failure",
        ));
        assert_eq!(retry_attempts.load(Ordering::SeqCst), 1);
        retry_runner.tune(&tuner, &AtomicBool::new(false)).unwrap();
        assert_eq!(retry_attempts.load(Ordering::SeqCst), 2);
        // Subsequent experiments reuse the successfully materialized seeds.
        retry_runner.tune(&tuner, &AtomicBool::new(false)).unwrap();
        assert_eq!(retry_attempts.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn test_session_kernel_tuning_runner_tune_seed_preparation_timeout() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let tuner = KernelTuner::new(None);
        let definition = mixed_kernel_definition();
        let kernel = definition.verify().unwrap();

        // Seed generation uses the entire time budget, so no candidate can start compilation.
        let entered = Arc::new(AtomicBool::new(false));
        let generator_entered = Arc::clone(&entered);
        let mut slow_seed_inputs = scalar_seed_inputs(mesh.clone(), [1.0, 2.0]);
        let compiled_schedules = Arc::new(Mutex::new(Vec::new()));
        let mut timed_out_runner = session_runner(
            &session,
            CompilationOptions::new(mesh),
            &kernel,
            b"slow-seed",
            vec![session_candidates()[0]],
            KernelTuningBudget::new(2, 0, 1, Duration::from_millis(120)).unwrap(),
            Arc::clone(&compiled_schedules),
        )
        .unwrap()
        .with_seed_inputs(b"slow-ones-and-twos", move |session| {
            generator_entered.store(true, Ordering::SeqCst);
            thread::sleep(Duration::from_millis(160));
            slow_seed_inputs(session)
        })
        .unwrap();
        assert!(matches!(timed_out_runner.tune(&tuner, &AtomicBool::new(false)), Err(KernelTuningError::Timeout)));
        assert!(entered.load(Ordering::SeqCst));
        assert!(compiled_schedules.lock().unwrap().is_empty());
    }

    #[test]
    fn test_session_compute_kernel_tuning_environment_size_limit() {
        let client = cpu_client(1);
        let session = Session::builder().client(client).build().unwrap();
        let options = CompilationOptions::new(domain_mesh(client, "x", 1));

        // The encoded environment must also accommodate the session options and framing before it is copied.
        let overhead = session.compute_kernel_tuning_environment(&options, &[], &[]).unwrap().len();
        let mut environment = vec![0; MAXIMUM_IDENTITY_BYTES - overhead];
        assert_eq!(
            session.compute_kernel_tuning_environment(&options, &[], &environment).unwrap().len(),
            MAXIMUM_IDENTITY_BYTES,
        );
        environment.push(0);
        assert_eq!(
            session.compute_kernel_tuning_environment(&options, &[], &environment),
            Err(KernelTuningError::Invalid { message: "request identity or sample budget exceeds size limit".into() }),
        );
    }

    #[test]
    fn test_trial_completion_is_ready() {
        // Successful CPU submissions may already have completed when the fence is constructed.
        let completion = TrialCompletion { fence: ExecutionFence::new(vec![]), _outputs: vec![] };
        assert_eq!(completion.is_ready(), Ok(true));
        assert_eq!(completion.r#await(), Ok(()));
        assert_eq!(completion.is_ready(), Ok(true));
    }

    #[test]
    fn test_shared_kernel_compiler_code_generation_key() {
        /// Ignores the stage count for code generation without implementing [`KernelCompiler`] for any extension.
        struct Configuration;

        impl KernelCompilerConfiguration for Configuration {
            type Target = u8;
            type Options = u8;
            type Error = Infallible;

            fn configuration_key(
                &self,
                target: &u8,
                options: &u8,
                schedule: &KernelSchedule,
            ) -> Result<Vec<u8>, KernelCompilationError<Self::Error>> {
                Ok(vec![*target, *options, u8::from(schedule.pipeline_stages().is_some())])
            }

            fn code_generation_key(
                &self,
                target: &u8,
                options: &u8,
                report: &KernelCompilerReport,
            ) -> Result<Vec<u8>, KernelCompilationError<Self::Error>> {
                self.configuration_key(target, options, &report.effective_schedule())
            }
        }

        let compiler = SharedKernelCompiler(Arc::new(Configuration));
        let target = Arc::new(1);
        let options = Arc::new(2);
        let requested = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::MIN);
        let report = KernelCompilerReport::new(requested, KernelSchedule::new());
        assert_eq!(compiler.configuration_key(&target, &options, &requested), Ok(vec![1, 2, 1]));
        assert_eq!(compiler.code_generation_key(&target, &options, &report), Ok(vec![1, 2, 0]));
    }
}
