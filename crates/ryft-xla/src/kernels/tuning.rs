use std::collections::BTreeMap;
use std::hash::{Hash, Hasher};
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, TryLockError};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;

use ryft_core::programs::serialization::SerializationEncoder;
use ryft_core::{
    ArrayType, DiskCache, EffectClass, Execution, FlatProgram, ProgramError, ReferenceCompletion,
    ReferenceCompletionBackend, Sharding, ShardingDimension, Typed, Zero,
};
use ryft_kernels::{
    DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_PROGRAMS, KernelCompilationError, KernelCompiler,
    KernelExtension as PortableKernelExtension, KernelSchedule, VerifiedKernel,
};
use ryft_pjrt::ExecutionFence;

use crate::compilation::options::PjrtCompilationOptionsExtension;
use crate::execution::validate_input_type;
use crate::kernels::staging::{
    KernelCompilerBinding, KernelExecutionFacts, KernelExtension, KernelTarget, kernel_program,
};
use crate::kernels::{
    KernelCustomCallAdapter, KernelCustomCallError, unbound_kernel_axis_message, validate_kernel_sharding,
};
use crate::{
    Array, CompilationOptions, CompiledProgram, Error, ExtentBucketing, FeedbackDirectedProfile,
    RaggedDotLoweringStrategy, Session, Type, with_input_shardings,
};

// TODO(eaplatanios): Review this module.

/// Represents errors produced while preparing a [`KernelTuningRequest`], measuring schedules with a [`KernelTuner`],
/// or persisting and loading measurements.
///
/// Converting to [`crate::Error`] preserves the concrete error in [`crate::Error::KernelTuning`].
/// Storage and JSON sources compare by identity and are shared by clones of the error.
#[derive(Clone, Debug, Error)]
pub enum KernelTuningError {
    /// Input or persisted metadata violates the bounded measurement contract.
    #[error("invalid kernel tuning request: {message}")]
    Invalid {
        /// Exact invalid request or measurement condition.
        message: String,
    },

    /// Another measurement owns this tuner's device gate.
    #[error("kernel tuner is busy")]
    Busy,

    /// The caller cancelled before a complete result could be published.
    #[error("kernel tuning was cancelled")]
    Cancelled,

    /// The total preparation, warmup, and execution deadline expired.
    #[error("kernel tuning time budget expired")]
    Timeout,

    /// Adapter admission or preparation failed.
    #[error("kernel tuning compilation failed: {message}")]
    Compiler {
        /// Concrete compiler or preparation diagnostic.
        message: String,
    },

    #[error("kernel tuning execution failed: {message}")]
    Execution { message: String },

    /// Kernel custom call construction or validation failed.
    #[error(transparent)]
    CustomCall(#[from] KernelCustomCallError),

    /// Persistent storage failed checksum, envelope, or filesystem validation.
    #[error(transparent)]
    Storage(Arc<std::io::Error>),

    /// Versioned measurement metadata could not be decoded.
    #[error(transparent)]
    Payload(Arc<serde_json::Error>),
}

impl From<std::io::Error> for KernelTuningError {
    fn from(error: std::io::Error) -> Self {
        Self::Storage(Arc::new(error))
    }
}

impl From<serde_json::Error> for KernelTuningError {
    fn from(error: serde_json::Error) -> Self {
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
            (Self::CustomCall(left), Self::CustomCall(right)) => left == right,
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
            Self::CustomCall(error) => error.hash(state),
            Self::Storage(error) => Arc::as_ptr(error).hash(state),
            Self::Payload(error) => Arc::as_ptr(error).hash(state),
        }
    }
}

/// Explicit limits shared by admission, execution, and validation of persisted results.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct KernelTuningBudget {
    /// Maximum number of candidate schedules, capped at 256.
    maximum_candidates: usize,

    /// Completed unmeasured invocations per candidate, capped at 1000.
    warmups: usize,

    /// Completed measured invocations per candidate, in `1..=1000`.
    repeats: usize,

    /// Cooperative total wall time budget, including candidate preparation.
    maximum_time: Duration,
}

impl KernelTuningBudget {
    /// Validates explicit count and time limits. Zero warmup is allowed, but zero time is rejected.
    pub fn new(
        maximum_candidates: usize,
        warmups: usize,
        repeats: usize,
        maximum_time: Duration,
    ) -> Result<Self, KernelTuningError> {
        if !(1..=256).contains(&maximum_candidates)
            || warmups > 1000
            || !(1..=1000).contains(&repeats)
            || maximum_time.is_zero()
        {
            return Err(KernelTuningError::Invalid {
                message: "invalid candidate, warmup, repeat, or time limit".into(),
            });
        }
        Ok(Self { maximum_candidates, warmups, repeats, maximum_time })
    }
}

/// Immutable, fingerprinted search request with exact semantic, compiler, adapter, device, and workload identity.
#[derive(Clone, Debug)]
pub struct KernelTuningRequest {
    /// Finite schedules in stable caller order, with duplicates rejected.
    candidates: Vec<KernelSchedule>,

    /// Compiler configuration key of each candidate, in candidate order, captured from the single set of queries in
    /// [`Self::new`]. Together with `adapter_configuration`, it determines the exact
    /// [`KernelCompilerBinding::configuration`] that a binding for the candidate must have.
    compiler_configurations: Vec<Vec<u8>>,

    /// Custom call adapter configuration key, which every candidate shares, so the request stores it only once.
    adapter_configuration: Vec<u8>,

    /// Validated limits, also included in persistent identity.
    budget: KernelTuningBudget,

    /// Canonical versioned request encoding, including every candidate's compiler key.
    identity: Vec<u8>,
}

impl KernelTuningRequest {
    /// Fingerprints a verified definition and finite schedules using side-effect-free configuration queries.
    /// Compiler admission is deliberately deferred to the runner's budgeted preparation, because it may invoke tools.
    /// Target validation must inspect only the supplied immutable execution facts, and configuration queries must not
    /// launch compiler processes. Existing adapter configuration queries satisfy this contract.
    ///
    /// `environment` must identify workload inputs, driver or runtime settings not covered by `facts`, contention
    /// policy, and any preparation behavior that can affect measurements. Reuse is valid only for identical workloads
    /// and environments. The compiler and adapter supply their existing complete configuration identities.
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
        Compiler: KernelCompiler<Extension>,
        Compiler::Target: KernelTarget,
        Adapter: KernelCustomCallAdapter<Compiler::Output, Extension>,
    {
        if candidates.is_empty() || candidates.len() > budget.maximum_candidates || environment.is_empty() {
            return Err(KernelTuningError::Invalid {
                message: "empty search, excessive candidates, or empty environment".into(),
            });
        }
        target.admit_execution(facts)?;
        let adapter_configuration = adapter.configuration_key()?;
        let mut compiler_configurations = Vec::with_capacity(candidates.len());
        for (index, schedule) in candidates.iter().enumerate() {
            if candidates[..index].contains(schedule) {
                return Err(KernelTuningError::Invalid { message: "duplicate candidate schedule".into() });
            }
            compiler_configurations.push(
                compiler
                    .configuration_key(target, options, schedule)
                    .map_err(|error| KernelTuningError::Compiler { message: error.to_string() })?,
            );
        }
        let keys = candidates
            .iter()
            .zip(&compiler_configurations)
            .map(|(schedule, key)| {
                (
                    schedule.pipeline_stages().map(NonZeroUsize::get),
                    schedule.buffering_depth().map(NonZeroUsize::get),
                    schedule.maximum_scratch_bytes(),
                    key,
                )
            })
            .collect::<Vec<_>>();
        let semantic = kernel
            .definition()
            .semantic_key()
            .map_err(|error| KernelTuningError::Invalid { message: error.to_string() })?;
        let identity = serde_json::to_vec(&(
            1,
            "host-submit-completion-upper-median-v1",
            semantic,
            &adapter_configuration,
            facts.configuration_key()?,
            environment,
            &budget,
            keys,
        ))?;
        let request = Self { candidates, compiler_configurations, adapter_configuration, budget, identity };
        request.validate_identity_size()?;
        Ok(request)
    }

    /// Returns candidates in the exact order used for warmup, measurement, and breaking ties between equal medians.
    pub fn candidates(&self) -> &[KernelSchedule] {
        &self.candidates
    }

    /// Rejects a request whose complete bounded measurement record could exceed [`MAXIMUM_RECORD_BYTES`], before any
    /// workload runs.
    fn validate_identity_size(&self) -> Result<(), KernelTuningError> {
        // A JSON byte needs at most four bytes, and a Duration sample needs fewer than 64.
        let maximum_record = self
            .identity
            .len()
            .checked_mul(4)
            .and_then(|size| size.checked_add(self.candidates.len() * self.budget.repeats * 64 + 4096));
        if maximum_record.is_none_or(|size| size > MAXIMUM_RECORD_BYTES) {
            return Err(KernelTuningError::Invalid {
                message: "request identity or sample budget exceeds size limit".into(),
            });
        }
        Ok(())
    }
}

/// Execution integration for one fixed workload. Preparation must select the supplied fingerprinted schedule.
///
/// Each invocation must use equivalent inputs. Mutable workloads must include deterministic reset in `execute` and
/// its measured completion, while functional workloads can reuse immutable inputs. `prepare` must run normal compiler
/// admission through [`VerifiedKernel::compile`] or the XLA compiler binding before artifact reuse or execution. It
/// may compile and allocate, but must finish asynchronous setup before returning. `execute` must return the existing
/// completion of the whole invocation, retaining all needed buffers until it completes. The tuner always awaits it,
/// so returning a wrapper that is already ready for merely submitted device work violates this contract. Compilation
/// that can be cancelled should use the same cancellation signal supplied to [`KernelTuner::run`].
pub trait KernelTuningRunner {
    /// Prepares one candidate outside sample timing, including deterministic input initialization.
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
    /// Returns completed wall time samples. No warmup or compilation times are included.
    pub fn samples(&self) -> &[Vec<Duration>] {
        &self.record.samples
    }

    /// Returns the winning index into the original request's candidate sequence.
    pub fn best_candidate(&self) -> usize {
        self.record.best_candidate
    }

    /// Checks exact compatibility and all bounded record invariants before exposing persisted measurements.
    fn validate(&self, request: &KernelTuningRequest) -> Result<(), KernelTuningError> {
        if self.record.version != 1
            || self.record.identity != request.identity
            || self.record.samples.len() != request.candidates.len()
            || self.record.samples.iter().any(|samples| {
                samples.len() != request.budget.repeats
                    || samples.iter().any(|sample| *sample > request.budget.maximum_time)
            })
            || self
                .record
                .samples
                .iter()
                .flatten()
                .try_fold(Duration::ZERO, |total, sample| total.checked_add(*sample))
                .is_none_or(|total| total > request.budget.maximum_time)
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
            .min_by_key(|(_, samples)| {
                let mut sorted = (*samples).clone();
                sorted.sort_unstable();
                sorted[sorted.len() / 2]
            })
            .map(|(index, _)| index)
            .unwrap()
    }
}

/// Serialized per-device measurements with optional atomic, checksummed auxiliary persistence.
///
/// A busy tuner rejects immediately rather than waiting outside the caller's deadline. Separate processes may
/// atomically replace complete records, but they must coordinate device exclusivity themselves for meaningful timings.
pub struct KernelTuner {
    /// Exclusive measurement gate, which never protects partially published results.
    gate: Mutex<()>,

    /// Existing persistent storage, using a distinct namespace and metadata entries instead of executables.
    cache: Option<Arc<DiskCache>>,
}

impl KernelTuner {
    /// Creates a measurement owner. `None` disables persistence without changing measurement semantics.
    pub fn new(cache: Option<Arc<DiskCache>>) -> Self {
        Self { gate: Mutex::new(()), cache }
    }

    /// Creates a measurement owner sharing the auxiliary [`DiskCache`] of `session`'s compilation cache, if
    /// configured.
    pub fn for_session(session: &Session) -> Self {
        Self::new(session.compilation_cache().shared_disk_cache())
    }

    /// Loads only a complete compatible measurement record. Corruption remains an explicit error.
    pub fn load(&self, request: &KernelTuningRequest) -> Result<Option<KernelTuningResult>, KernelTuningError> {
        let Some(cache) = &self.cache else {
            return Ok(None);
        };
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

    /// Measures every candidate and publishes only after all invocations complete within the budget.
    ///
    /// This function deliberately does not consult the cache, because callers explicitly choose
    /// [`KernelTuner::load`] or a new experiment. Cancellation and timeout never interrupt submitted work. They reject
    /// its measurement after awaiting completion.
    /// Invocation failures abort the entire experiment. No partial record replaces an earlier successful result.
    pub fn run(
        &self,
        request: &KernelTuningRequest,
        runner: &mut impl KernelTuningRunner,
        cancelled: &AtomicBool,
    ) -> Result<KernelTuningResult, KernelTuningError> {
        let started = Instant::now();
        let maximum_time = request.budget.maximum_time;
        validate_tuning_progress(cancelled, started, maximum_time)?;
        let _guard = match self.gate.try_lock() {
            Ok(guard) => guard,
            Err(TryLockError::WouldBlock) => return Err(KernelTuningError::Busy),
            Err(TryLockError::Poisoned(error)) => error.into_inner(),
        };
        let mut samples = Vec::with_capacity(request.candidates.len());
        for schedule in &request.candidates {
            validate_tuning_progress(cancelled, started, maximum_time)?;
            runner.prepare(schedule)?;
            validate_tuning_progress(cancelled, started, maximum_time)?;
            for _ in 0..request.budget.warmups {
                runner.execute().r#await()?;
                validate_tuning_progress(cancelled, started, maximum_time)?;
            }
            let mut candidate = Vec::with_capacity(request.budget.repeats);
            for _ in 0..request.budget.repeats {
                validate_tuning_progress(cancelled, started, maximum_time)?;
                let submitted = Instant::now();
                runner.execute().r#await()?;
                let elapsed = submitted.elapsed();
                validate_tuning_progress(cancelled, started, maximum_time)?;
                candidate.push(elapsed);
            }
            samples.push(candidate);
        }
        let result = KernelTuningResult {
            record: MeasurementRecord {
                version: 1,
                identity: request.identity.clone(),
                best_candidate: KernelTuningResult::winner(&samples),
                samples,
            },
        };
        result.validate(request)?;
        let bytes = serde_json::to_vec(&result.record)?;
        if bytes.len() > MAXIMUM_RECORD_BYTES {
            return Err(KernelTuningError::Invalid { message: "measurement record exceeds size limit".into() });
        }
        validate_tuning_progress(cancelled, started, maximum_time)?;
        if let Some(cache) = &self.cache {
            cache.put_auxiliary("kernel-tuning-v1", &request.identity, &bytes)?;
        }
        Ok(result)
    }
}

/// Request-owning single-process [`Session`] kernel tuning runner that stages, compiles, and times candidate
/// [`KernelSchedule`]s against one [`VerifiedKernel`].
///
/// [`Self::new`] validates single-process mesh addressability and builds its [`KernelTuningRequest`] from a single set
/// of compiler and adapter configuration queries without allocating device buffers or invoking external compiler
/// tools. During [`Self::tune`], undonated outer seed [`Array`]s are materialized and awaited lazily on the first
/// candidate preparation (inside [`KernelTuner::run`]'s gate, cooperative cancellation check, and `maximum_time`
/// budget), each candidate's [`KernelCompilerBinding::configuration`] is verified against the fingerprinted request
/// before compilation, and trials submit asynchronously via [`Session`] wrapping the whole-invocation
/// [`ExecutionFence`] in [`Execution`]. [`Self::new`] rejects a kernel that writes no parameter and has no
/// effect other than the local reference state that `CompiledKernel` discharges, because nothing would then use the
/// custom call, so lowering or XLA removes it, and no trial would run the kernel.
pub struct SessionKernelTuningRunner {
    /// Session owning native runtime resources and compilation caches.
    session: Session,

    /// Base compilation options (e.g., mesh, XLA flags, and sharding), with donation disabled per candidate.
    compilation_options: CompilationOptions,

    /// Fingerprinted tuning request paired with this runner, shared so that [`Self::tune`] does not copy it.
    request: Arc<KernelTuningRequest>,

    /// Length of the request identity that [`Self::new`] built for the default zero seed inputs, which
    /// [`Self::with_seed_inputs`] extends with the identity of a replacement seed workload.
    default_identity_length: usize,

    /// Unselected kernel call staged as a `FlatProgram<Session>` over `input_types`.
    staged_program: FlatProgram<Session>,

    /// Declared outer `ArrayType`s for `ReadOnly` and `ReadWrite` parameters (empty for `WriteOnly`-only kernels).
    input_types: Vec<ArrayType>,

    /// Qualification budget forwarded to [`KernelCompilerBinding::new`].
    maximum_programs: usize,

    /// Creates a [`KernelCompilerBinding`] for each candidate using the configured compiler and custom call adapter.
    binding_factory: BindingFactory,

    /// Optional lazy seed generator evaluated once on the first candidate preparation.
    seed_generator: Option<SeedGenerator>,

    /// Materialized undonated outer seed [`Array`]s retained across all trials.
    seed_inputs: Option<Vec<Array>>,

    /// Compiled executable for the currently prepared candidate schedule.
    prepared_program: Option<Arc<CompiledProgram>>,
}

impl SessionKernelTuningRunner {
    /// Constructs a [`SessionKernelTuningRunner`] and its paired [`KernelTuningRequest`] for a single-process
    /// [`Session`] workload without allocating device buffers or invoking compiler admission.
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
        // `CompiledKernel` discharges the local reference state of a kernel, so a kernel that writes no element of a
        // parameter and has no other effect becomes an custom call that nothing uses. That is a kernel without
        // results as well as one whose results are all empty arrays, which XLA computes without the call. Lowering or
        // XLA then removes the call, and the trials would measure an empty program.
        let effects = kernel.effects();
        let writes_elements = kernel
            .definition()
            .operation()
            .output_types()
            .iter()
            .any(|r#type| !matches!(r#type, Type::Array(r#type) if matches!(r#type.element_count(), Ok(Some(0)))));
        if !writes_elements
            && !effects.has_explicit_ordered_state()
            && effects.classes().into_iter().all(|effect| effect == EffectClass::OrderedState)
        {
            return Err(KernelTuningError::Invalid {
                message: "kernel writes no element of a parameter and has no observable effect, so its schedules \
                          cannot be measured"
                    .into(),
            });
        }
        let target_snapshot =
            session.target().map_err(|error| KernelTuningError::Invalid { message: error.to_string() })?;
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
        validate_kernel_sharding(&input_types, &BTreeMap::new())?;
        if let Some(shardings) = compilation_options.input_shardings() {
            validate_kernel_sharding_overrides(shardings)?;
        }
        let staged_program = kernel_program(kernel.definition(), sharded_input_types)
            .map_err(|error| KernelTuningError::Invalid { message: error.to_string() })?;

        let effective_environment =
            compute_session_tuning_environment(session, &compilation_options, &input_types, environment)?;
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

        let compiler = Arc::new(compiler);
        let target = Arc::new(target);
        let options = Arc::new(options);
        let adapter = Arc::new(adapter);
        let binding_factory: BindingFactory = Box::new(move |schedule, maximum_programs| {
            KernelCompilerBinding::new_with_extensions::<_, _, Extension>(
                SharedKernelCompiler(Arc::clone(&compiler)),
                SharedKernelTarget(Arc::clone(&target)),
                Arc::clone(&options),
                schedule.clone(),
                SharedKernelCustomCallAdapter(Arc::clone(&adapter)),
                maximum_programs,
            )
        });

        Ok(Self {
            session: session.clone(),
            compilation_options,
            default_identity_length: request.identity.len(),
            request: Arc::new(request),
            staged_program,
            input_types,
            maximum_programs: DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_PROGRAMS,
            binding_factory,
            seed_generator: None,
            seed_inputs: None,
            prepared_program: None,
        })
    }

    /// Overrides the qualification budget forwarded to [`VerifiedKernel::new`] during per-candidate selection.
    #[inline]
    pub fn with_maximum_programs(mut self, maximum_programs: usize) -> Self {
        self.maximum_programs = maximum_programs;
        self
    }

    /// Replaces the default zero seed inputs with a lazy generator for the outer [`Array`] inputs (i.e., the
    /// `ReadOnly` and `ReadWrite` parameters), which is evaluated and awaited on the first candidate preparation inside
    /// [`KernelTuner::run`]'s gate and time budget.
    ///
    /// A closure cannot be fingerprinted, so `seed_identity` must identify the workload that `seed_inputs` produces
    /// (e.g., its data distribution and random seed). It replaces the default seed workload in the persisted
    /// [`KernelTuningRequest`] identity, so a record measured on one seed workload is never loaded for another. Calling
    /// this function again replaces both the generator and its identity, and discards previously materialized seed
    /// arrays.
    ///
    /// # Errors
    ///
    /// Returns [`KernelTuningError::Invalid`] when `seed_identity` is empty or makes the request identity exceed the
    /// size limit of a measurement record.
    pub fn with_seed_inputs<F>(mut self, seed_identity: &[u8], seed_inputs: F) -> Result<Self, KernelTuningError>
    where
        F: 'static + Send + FnMut(&Session) -> Result<Vec<Array>, Error>,
    {
        if seed_identity.is_empty() {
            return Err(KernelTuningError::Invalid { message: "empty seed input identity".into() });
        }
        // The default identity is JSON text, which never contains a NUL byte, so the separator keeps every identity
        // with replaced seeds distinct from every identity with default seeds.
        let request = Arc::make_mut(&mut self.request);
        request.identity.truncate(self.default_identity_length);
        request.identity.push(0);
        request.identity.extend_from_slice(&(seed_identity.len() as u64).to_le_bytes());
        request.identity.extend_from_slice(seed_identity);
        request.validate_identity_size()?;
        self.seed_generator = Some(Box::new(seed_inputs));
        self.seed_inputs = None;
        Ok(self)
    }

    /// Returns the fingerprinted [`KernelTuningRequest`] owned by this runner.
    #[inline]
    pub fn request(&self) -> &KernelTuningRequest {
        &self.request
    }

    /// Runs bounded schedule tuning through `tuner` using `cancelled` as the cooperative cancellation signal.
    pub fn tune(
        &mut self,
        tuner: &KernelTuner,
        cancelled: &AtomicBool,
    ) -> Result<KernelTuningResult, KernelTuningError> {
        let request = Arc::clone(&self.request);
        let started = Instant::now();
        let maximum_time = request.budget.maximum_time;
        let mut adapter = SessionKernelTuningRunnerAdapter { runner: self, started, maximum_time, cancelled };
        tuner.run(&request, &mut adapter, cancelled)
    }

    /// Materializes and awaits undonated outer seed [`Array`]s on the first `prepare` call, retaining `seed_generator`
    /// across failed attempts so retries never fall back to the default zero seed inputs.
    fn ensure_seed_inputs(&mut self) -> Result<(), KernelTuningError> {
        if self.seed_inputs.is_some() {
            return Ok(());
        }
        let seeds = match self.seed_generator.as_mut() {
            Some(generator) => generator(&self.session).map_err(map_execution_error)?,
            None => {
                let mesh = self.compilation_options.mesh().clone();
                let placed = self.session.with_device_mesh(mesh);
                let mut defaults = Vec::with_capacity(self.input_types.len());
                for input_type in &self.input_types {
                    let crate::Value::Array(seed) = placed
                        .zero(&Type::Array(input_type.clone()))
                        .map_err(|error| KernelTuningError::Invalid { message: error.to_string() })?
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
            validate_input_type(declared, &actual.r#type())
                .map_err(|error| KernelTuningError::Invalid { message: error.to_string() })?;
            actual.block_until_ready().map_err(map_execution_error)?;
        }
        self.seed_inputs = Some(seeds);
        Ok(())
    }

    /// Prepares `schedule` by materializing seeds within the cooperative budget, verifying configuration stability via
    /// [`KernelCompilerBinding::configuration`], and compiling the candidate uncached so discarded trial executables do
    /// not pollute session or persistent caches. Cancellation and the deadline are checked again after lowering, which
    /// compiles the kernel, so that neither starts PJRT compilation.
    fn prepare_candidate(
        &mut self,
        schedule: &KernelSchedule,
        started: Instant,
        maximum_time: Duration,
        cancelled: &AtomicBool,
    ) -> Result<(), KernelTuningError> {
        let Some(candidate_index) = self.request.candidates.iter().position(|candidate| candidate == schedule) else {
            return Err(KernelTuningError::Invalid { message: "schedule is not part of this tuning request".into() });
        };
        self.ensure_seed_inputs()?;
        validate_tuning_progress(cancelled, started, maximum_time)?;
        let binding = (self.binding_factory)(schedule, self.maximum_programs)?;

        // The configuration of a binding frames each of the compiler and adapter configurations with its length as a
        // little endian `u64`.
        let mut remaining = binding.configuration();
        let unchanged = [&self.request.compiler_configurations[candidate_index], &self.request.adapter_configuration]
            .into_iter()
            .all(|component| {
                let Some((length, rest)) = remaining.split_first_chunk::<{ size_of::<u64>() }>() else {
                    return false;
                };
                if u64::from_le_bytes(*length) != component.len() as u64 || !rest.starts_with(component) {
                    return false;
                }
                remaining = &rest[component.len()..];
                true
            });
        if !unchanged || !remaining.is_empty() {
            return Err(KernelCustomCallError::Invalid {
                message:
                    "selected kernel compiler or custom call adapter configuration changed after request construction"
                        .to_owned(),
            }
            .into());
        }
        let candidate_options = self
            .compilation_options
            .clone()
            .with_donation_flags(vec![false; self.input_types.len()])
            .with_kernel_compiler_binding(binding);
        let lowered = self.session.lower_program(&self.staged_program, 0, &candidate_options).map_err(map_xla_error)?;
        validate_tuning_progress(cancelled, started, maximum_time)?;
        let compiled = Arc::new(self.session.compile_program(&lowered).map_err(map_xla_error)?);
        self.prepared_program = Some(compiled);
        Ok(())
    }

    /// Submits one asynchronous trial of the currently prepared candidate, retaining input and output buffers until the
    /// whole-invocation [`ExecutionFence`] completes.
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
            Err(error) => Execution::ready(Err(map_execution_error(error))),
        }
    }
}

/// Type-erased factory constructing a [`KernelCompilerBinding`] for one candidate [`KernelSchedule`].
type BindingFactory =
    Box<dyn Fn(&KernelSchedule, usize) -> Result<KernelCompilerBinding, KernelCustomCallError> + Send>;

/// Lazy seed input generator evaluated during candidate preparation, and retried until seeds materialize cleanly.
type SeedGenerator = Box<dyn FnMut(&Session) -> Result<Vec<Array>, Error> + Send>;

/// Private [`KernelTuningRunner`] adapter delegating to [`SessionKernelTuningRunner`] without exposing raw runner hooks
/// that could pair a runner with a mismatched [`KernelTuningRequest`].
struct SessionKernelTuningRunnerAdapter<'o> {
    /// Underlying session tuning runner.
    runner: &'o mut SessionKernelTuningRunner,

    /// Experiment start instant, which enforces the deadline after seed preparation and after kernel compilation.
    started: Instant,

    /// Cooperative wall time budget of the owning [`KernelTuningRequest`].
    maximum_time: Duration,

    /// Cooperative cancellation flag supplied to [`SessionKernelTuningRunner::tune`].
    cancelled: &'o AtomicBool,
}

impl KernelTuningRunner for SessionKernelTuningRunnerAdapter<'_> {
    fn prepare(&mut self, schedule: &KernelSchedule) -> Result<(), KernelTuningError> {
        self.runner.prepare_candidate(schedule, self.started, self.maximum_time, self.cancelled)
    }

    fn execute(&mut self) -> Execution<(), KernelTuningError> {
        self.runner.execute_candidate()
    }
}

/// Completion handle wrapping one trial's [`ExecutionFence`] and retaining its output [`Array`]s until completion.
struct TrialCompletion {
    /// Whole-invocation PJRT execution fence.
    fence: ExecutionFence,

    /// Output arrays retained until the execution fence completes.
    _outputs: Vec<Array>,
}

impl ReferenceCompletionBackend for TrialCompletion {
    fn r#await(&self) -> Result<(), Arc<str>> {
        self.fence.block_until_ready().map_err(|error| Arc::from(error.to_string()))
    }

    fn is_ready(&self) -> Result<bool, Arc<str>> {
        self.fence.is_ready().map_err(|error| Arc::from(error.to_string()))
    }
}

/// Shared [`Arc`] wrapper forwarding [`KernelCompiler`] across multiple candidate bindings without requiring `Clone`.
struct SharedKernelCompiler<C>(Arc<C>);

impl<Extension, C> KernelCompiler<Extension> for SharedKernelCompiler<C>
where
    Extension: PortableKernelExtension,
    C: KernelCompiler<Extension>,
    C::Target: 'static + Send + Sync + KernelTarget,
{
    type Target = SharedKernelTarget<C::Target>;
    type Options = Arc<C::Options>;
    type Output = C::Output;
    type Error = C::Error;

    fn admit(
        &self,
        kernel: &VerifiedKernel<'_, Extension>,
        target: &Self::Target,
        options: &Self::Options,
        schedule: &KernelSchedule,
    ) -> Result<(), KernelCompilationError<Self::Error>> {
        self.0.admit(kernel, &target.0, options, schedule)
    }

    fn configuration_key(
        &self,
        target: &Self::Target,
        options: &Self::Options,
        schedule: &KernelSchedule,
    ) -> Result<Vec<u8>, KernelCompilationError<Self::Error>> {
        self.0.configuration_key(&target.0, options, schedule)
    }

    fn compile(
        &self,
        kernel: &VerifiedKernel<'_, Extension>,
        target: &Self::Target,
        options: &Self::Options,
        schedule: &KernelSchedule,
    ) -> Result<Self::Output, KernelCompilationError<Self::Error>> {
        self.0.compile(kernel, &target.0, options, schedule)
    }

    fn admit_and_compile(
        &self,
        kernel: &VerifiedKernel<'_, Extension>,
        target: &Self::Target,
        options: &Self::Options,
        schedule: &KernelSchedule,
    ) -> Result<Self::Output, KernelCompilationError<Self::Error>> {
        self.0.admit_and_compile(kernel, &target.0, options, schedule)
    }
}

/// Shared [`Arc`] wrapper forwarding [`KernelTarget`] across multiple candidate bindings without requiring `Clone`.
struct SharedKernelTarget<T>(Arc<T>);

impl<T: KernelTarget> KernelTarget for SharedKernelTarget<T> {
    fn admit_execution(&self, facts: &KernelExecutionFacts) -> Result<(), KernelCustomCallError> {
        self.0.admit_execution(facts)
    }
}

/// Shared [`Arc`] wrapper forwarding [`KernelCustomCallAdapter`] across multiple candidate bindings without requiring
/// `Clone`.
struct SharedKernelCustomCallAdapter<E>(Arc<E>);

impl<Output, Extension, E> KernelCustomCallAdapter<Output, Extension> for SharedKernelCustomCallAdapter<E>
where
    Extension: PortableKernelExtension,
    E: KernelCustomCallAdapter<Output, Extension>,
{
    fn configuration_key(&self) -> Result<Vec<u8>, KernelCustomCallError> {
        self.0.configuration_key()
    }

    fn custom_call(
        &self,
        kernel: &VerifiedKernel<'_, Extension>,
        output: &Output,
    ) -> Result<ryft_core::CustomCallOperation, KernelCustomCallError> {
        self.0.custom_call(kernel, output)
    }
}

/// Maximum decoded measurement payload, before JSON allocation. [`DiskCache`] separately bounds decompression.
const MAXIMUM_RECORD_BYTES: usize = 8 * 1024 * 1024;

/// Private persistence record, decoded only through validation against the request.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct MeasurementRecord {
    /// Measurement encoding version.
    version: u32,

    /// Exact fingerprinted request, including methodology and limits.
    identity: Vec<u8>,

    /// Samples from submission through completion, ordered by candidate then repetition.
    samples: Vec<Vec<Duration>>,

    /// Lowest upper median, with ties resolved by the first candidate.
    best_candidate: usize,
}

/// Returns [`KernelTuningError::Cancelled`] once `cancelled` is set, and [`KernelTuningError::Timeout`] once
/// `maximum_time` has elapsed since `started`.
fn validate_tuning_progress(
    cancelled: &AtomicBool,
    started: Instant,
    maximum_time: Duration,
) -> Result<(), KernelTuningError> {
    if cancelled.load(Ordering::Acquire) {
        Err(KernelTuningError::Cancelled)
    } else if started.elapsed() >= maximum_time {
        Err(KernelTuningError::Timeout)
    } else {
        Ok(())
    }
}

/// Validates explicit [`CompilationOptions::input_shardings`] before auto-axis stripping so top-level kernel tuning
/// rejects partitioned, unconstrained, or unreduced overrides across `Auto`, `Explicit`, and `Manual` mesh axes alike.
fn validate_kernel_sharding_overrides(shardings: &[Sharding]) -> Result<(), KernelCustomCallError> {
    for (index, sharding) in shardings.iter().enumerate() {
        if !sharding.unreduced_axes().is_empty() || !sharding.reduced_axes().is_empty() {
            return Err(KernelCustomCallError::Invalid {
                message: format!("kernel input {index} carries a pending reduction, which a kernel cannot complete"),
            });
        }
        let mut axes = sharding.varying_manual_axes().clone();
        for dimension in sharding.dimensions() {
            match dimension {
                ShardingDimension::Replicated => {}
                ShardingDimension::Sharded(names) => axes.extend(names.iter().cloned()),
                ShardingDimension::Unconstrained => {
                    return Err(KernelCustomCallError::Invalid {
                        message: format!(
                            "kernel input {index} has an unconstrained dimension placement, so it is not known to be \
                             a local shard",
                        ),
                    });
                }
            }
        }
        if let Some(axis) = axes.iter().next() {
            return Err(KernelCustomCallError::Invalid { message: unbound_kernel_axis_message(index, axis) });
        }
    }
    Ok(())
}

/// Folds `session` and `compilation_options` into `environment` so changing XLA flags, sharding overrides, layout
/// directives, the ragged dot lowering strategy, or an attached feedback directed profile changes the persistent
/// [`KernelTuningRequest`] identity.
///
/// Every option is encoded explicitly (i.e., with serialized wire representations, JSON, and length prefixed fields
/// fed to SHA-256) rather than through [`std::hash::Hash`], whose output may change across compiler versions and would
/// then silently invalidate persisted measurements.
fn compute_session_tuning_environment(
    session: &Session,
    compilation_options: &CompilationOptions,
    sharded_input_types: &[ArrayType],
    environment: &[u8],
) -> Result<Vec<u8>, KernelTuningError> {
    let merged_session = session.compilation_options().merge(compilation_options.session_compilation_options());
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
    let options_digest: [u8; 32] = hasher.finalize().into();

    let mut encoded = Vec::with_capacity(
        b"RYFT-SESSION-TUNING-ENV\0".len() + 2 * size_of::<u64>() + environment.len() + pjrt_bytes.len() + 32,
    );
    encoded.extend_from_slice(b"RYFT-SESSION-TUNING-ENV\0");
    encoded.extend_from_slice(&(environment.len() as u64).to_le_bytes());
    encoded.extend_from_slice(environment);
    encoded.extend_from_slice(&(pjrt_bytes.len() as u64).to_le_bytes());
    encoded.extend_from_slice(&pjrt_bytes);
    encoded.extend_from_slice(&options_digest);
    Ok(encoded)
}

/// Returns the [`KernelCustomCallError`] that `error` carries, which is either the payload of [`Error::KernelCall`] or
/// a payload that a callback wrapped with [`Error::custom`].
fn kernel_call_error(error: &Error) -> Option<&KernelCustomCallError> {
    match error {
        Error::KernelCall(error) => Some(error),
        error => error.downcast_custom(),
    }
}

/// Maps an XLA [`Error`] from lowering or candidate compilation into [`KernelTuningError`].
fn map_xla_error(error: Error) -> KernelTuningError {
    match kernel_call_error(&error) {
        Some(KernelCustomCallError::Compiler(inner)) => KernelTuningError::Compiler { message: inner.to_string() },
        Some(
            error @ (KernelCustomCallError::Definition(_)
            | KernelCustomCallError::Verification(_)
            | KernelCustomCallError::Invalid { .. }
            | KernelCustomCallError::UnsupportedEffect { .. }),
        ) => KernelTuningError::CustomCall(error.clone()),
        _ => KernelTuningError::Compiler { message: error.to_string() },
    }
}

/// Maps an XLA [`Error`] from seed preparation or trial execution into [`KernelTuningError`], classifying runtime
/// failures as [`KernelTuningError::Execution`] rather than as compiler failures or invalid requests.
fn map_execution_error(error: Error) -> KernelTuningError {
    match kernel_call_error(&error) {
        Some(
            error @ (KernelCustomCallError::Definition(_)
            | KernelCustomCallError::Verification(_)
            | KernelCustomCallError::Invalid { .. }
            | KernelCustomCallError::UnsupportedEffect { .. }),
        ) => KernelTuningError::CustomCall(error.clone()),
        _ => KernelTuningError::Execution { message: error.to_string() },
    }
}

#[cfg(test)]
mod tests {
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicU8, AtomicUsize};

    use pretty_assertions::assert_eq;
    use ryft_core::{
        CustomCallOperation, DataType, Device, DeviceMesh, LogicalMesh, MeshAxis, MeshAxisType, ReferenceCompletion,
        ReferenceCompletionBackend, ReferenceRead, ReferenceWrite, Zero,
    };
    use ryft_kernels::{
        Grid, KernelCallOperation, KernelCompilationError, KernelDefinition, KernelParameterAccess,
        whole_array_parameter,
    };
    use ryft_pjrt::Client;
    use ryft_pjrt::extensions::ffi::{
        FfiCallFrame, FfiHandler, FfiHandlerTraits, FfiTypeId, XLA_FFI_CallFrame, XLA_FFI_Error, XLA_FFI_Handler,
    };
    use ryft_pjrt::protos::OptionValue;

    use crate::sessions::tests::domain_mesh;
    use crate::tests::{cpu_client, session_with_remote_devices};
    use crate::{InputExtentBucketing, ProfileGuidedOptimizationOptions, SessionCompilationOptions};

    use super::*;

    /// Minimal compiler whose options and schedules have independent exact identities.
    struct Compiler;

    impl KernelCompiler for Compiler {
        type Target = Target;
        type Options = u8;
        type Output = ();
        type Error = std::io::Error;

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

        fn configuration_key(
            &self,
            target: &Target,
            options: &u8,
            schedule: &KernelSchedule,
        ) -> Result<Vec<u8>, KernelCompilationError<Self::Error>> {
            let _ = (target, schedule);
            Ok(vec![*options])
        }

        fn compile(
            &self,
            kernel: &VerifiedKernel<'_>,
            target: &Target,
            options: &u8,
            schedule: &KernelSchedule,
        ) -> Result<(), KernelCompilationError<Self::Error>> {
            let _ = (kernel, target, options, schedule);
            Ok(())
        }
    }

    /// Explicit local fixture execution target.
    struct Target;

    impl KernelTarget for Target {
        fn admit_execution(&self, facts: &KernelExecutionFacts) -> Result<(), KernelCustomCallError> {
            let _ = facts;
            Ok(())
        }
    }

    /// Fixture adapter with a distinct ABI identity.
    struct Adapter(u8);

    impl KernelCustomCallAdapter<()> for Adapter {
        fn configuration_key(&self) -> Result<Vec<u8>, KernelCustomCallError> {
            Ok(vec![self.0])
        }

        fn custom_call(
            &self,
            kernel: &VerifiedKernel<'_>,
            output: &(),
        ) -> Result<CustomCallOperation, KernelCustomCallError> {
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
            self.schedules.push(schedule.clone());
            Ok(())
        }

        fn execute(&mut self) -> Execution<(), KernelTuningError> {
            Execution::pending(Ok(()), ReferenceCompletion::new(Completion(self.completed.clone())), |message| {
                KernelTuningError::Invalid { message: message.to_string() }
            })
        }
    }

    /// Constructs a fingerprinted empty kernel workload without external state or device dependencies.
    fn request() -> KernelTuningRequest {
        request_with(
            1,
            2,
            "1",
            b"empty-workload",
            vec![KernelSchedule::default(), KernelSchedule::default().with_maximum_scratch_bytes(0)],
        )
        .unwrap()
    }

    /// Varies independently owned identity components while retaining one semantic workload.
    fn request_with(
        options: u8,
        adapter: u8,
        platform_version: &str,
        environment: &[u8],
        candidates: Vec<KernelSchedule>,
    ) -> Result<KernelTuningRequest, KernelTuningError> {
        let definition: KernelDefinition =
            KernelDefinition::trace(KernelCallOperation::new(Grid::new(vec![]).unwrap(), vec![]).unwrap(), |_| Ok(()))
                .unwrap();
        let kernel = VerifiedKernel::new(&definition, 1).unwrap();
        KernelTuningRequest::new(
            &kernel,
            &Compiler,
            &Target,
            &options,
            &Adapter(adapter),
            &KernelExecutionFacts::new(
                "fixture",
                platform_version,
                ryft_pjrt::Version { major: 0, minor: 115 },
                false,
                Default::default(),
                vec![],
            ),
            environment,
            candidates,
            KernelTuningBudget::new(2, 1, 2, Duration::from_secs(10)).unwrap(),
        )
    }

    /// Name of the FFI target that [`register_noop_handler`] registers and [`DynamicAdapter`] calls.
    const NOOP_TARGET_NAME: &str = "ryft.tests.session_kernel_tuning_noop";

    /// Registers, once per process, a CPU FFI handler for [`NOOP_TARGET_NAME`] that leaves its outputs untouched.
    fn register_noop_handler(client: &Client<'_>) {
        static REGISTRATION: OnceLock<()> = OnceLock::new();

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
                    &client.platform_name().unwrap(),
                    FfiHandler::from(noop_handler as XLA_FFI_Handler),
                    FfiHandlerTraits::NONE,
                )
                .unwrap();
        });
    }

    /// Records the schedules that it compiles, with a configuration key that `dynamic_tag` can change after a request
    /// was built.
    struct CountingCompiler {
        /// Schedules compiled through the binding, in compilation order.
        compiled_schedules: Arc<Mutex<Vec<KernelSchedule>>>,

        /// Interior mutable component of the configuration key.
        dynamic_tag: Arc<AtomicU8>,
    }

    impl KernelCompiler for CountingCompiler {
        type Target = Target;
        type Options = u8;
        type Output = ();
        type Error = std::io::Error;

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

        fn compile(
            &self,
            kernel: &VerifiedKernel<'_>,
            target: &Target,
            options: &u8,
            schedule: &KernelSchedule,
        ) -> Result<(), KernelCompilationError<Self::Error>> {
            let _ = (kernel, target, options);
            self.compiled_schedules.lock().unwrap().push(schedule.clone());
            Ok(())
        }
    }

    /// Builds a kernel custom call to [`NOOP_TARGET_NAME`], with a configuration key that `tag` can change after a
    /// request was built.
    struct DynamicAdapter {
        /// Interior mutable configuration key.
        tag: Arc<AtomicU8>,
    }

    impl KernelCustomCallAdapter<()> for DynamicAdapter {
        fn configuration_key(&self) -> Result<Vec<u8>, KernelCustomCallError> {
            Ok(vec![self.tag.load(Ordering::SeqCst)])
        }

        fn custom_call(
            &self,
            kernel: &VerifiedKernel<'_>,
            output: &(),
        ) -> Result<CustomCallOperation, KernelCustomCallError> {
            let _ = output;
            let operation = kernel.definition().operation();
            let output_types = operation
                .output_types()
                .into_iter()
                .map(|r#type| match r#type {
                    Type::Array(array_type) => array_type,
                    _ => unreachable!(),
                })
                .collect::<Vec<_>>();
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
                whole_array_parameter(scalar.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                whole_array_parameter(scalar.clone(), KernelParameterAccess::ReadWrite).unwrap(),
                whole_array_parameter(scalar, KernelParameterAccess::WriteOnly).unwrap(),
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
            CountingCompiler { compiled_schedules, dynamic_tag: Arc::new(AtomicU8::new(1)) },
            Target,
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

    #[test]
    fn test_error_from_kernel_tuning_error() {
        let error = crate::Error::from(KernelTuningError::Busy);
        assert_eq!(error.to_string(), "kernel tuner is busy");
        let crate::Error::KernelTuning(tuning) = &error else { unreachable!() };
        assert!(matches!(tuning, KernelTuningError::Busy));
        assert_eq!(std::error::Error::source(&error).unwrap().to_string(), "kernel tuner is busy");
    }

    #[test]
    fn test_map_xla_error() {
        // A kernel custom call error is classified the same way whether it arrives in its own variant or as the
        // payload of a custom error.
        let invalid = KernelCustomCallError::Invalid { message: "invalid launch payload".into() };
        let unsupported = KernelCustomCallError::UnsupportedEffect { effect: EffectClass::OrderedIo };
        let compiler = KernelCustomCallError::Compiler(Arc::new(std::io::Error::other("compiler failure")));
        let payload = KernelCustomCallError::from(serde_json::from_str::<u8>("x").unwrap_err());
        for wrap in [Error::from as fn(KernelCustomCallError) -> Error, Error::custom] {
            assert_eq!(map_xla_error(wrap(invalid.clone())), KernelTuningError::CustomCall(invalid.clone()));
            assert_eq!(map_xla_error(wrap(unsupported.clone())), KernelTuningError::CustomCall(unsupported.clone()));
            assert_eq!(
                map_xla_error(wrap(compiler.clone())),
                KernelTuningError::Compiler { message: "compiler failure".into() },
            );
            assert_eq!(
                map_xla_error(wrap(payload.clone())),
                KernelTuningError::Compiler { message: payload.to_string() },
            );
        }

        assert_eq!(
            map_xla_error(Error::custom(std::io::Error::other("extension failure"))),
            KernelTuningError::Compiler { message: "extension failure".into() },
        );
    }

    #[test]
    fn test_map_execution_error() {
        let invalid = KernelCustomCallError::Invalid { message: "invalid launch payload".into() };
        let unsupported = KernelCustomCallError::UnsupportedEffect { effect: EffectClass::OrderedIo };
        let compiler = KernelCustomCallError::Compiler(Arc::new(std::io::Error::other("compiler failure")));
        for wrap in [Error::from as fn(KernelCustomCallError) -> Error, Error::custom] {
            assert_eq!(map_execution_error(wrap(invalid.clone())), KernelTuningError::CustomCall(invalid.clone()));
            assert_eq!(
                map_execution_error(wrap(unsupported.clone())),
                KernelTuningError::CustomCall(unsupported.clone()),
            );
            assert_eq!(
                map_execution_error(wrap(compiler.clone())),
                KernelTuningError::Execution { message: "kernel compilation failed: compiler failure".into() },
            );
        }

        assert_eq!(
            map_execution_error(Error::custom(std::io::Error::other("extension failure"))),
            KernelTuningError::Execution { message: "extension failure".into() },
        );
    }

    #[test]
    fn test_kernel_tuning_budget_new() {
        let budget = KernelTuningBudget::new(2, 0, 3, Duration::from_secs(1)).unwrap();
        assert_eq!((budget.maximum_candidates, budget.warmups, budget.repeats), (2, 0, 3));
        for (candidates, warmups, repeats, time) in
            [(0, 0, 1, 1), (257, 0, 1, 1), (1, 1001, 1, 1), (1, 0, 0, 1), (1, 0, 1001, 1), (1, 0, 1, 0)]
        {
            assert!(matches!(
                KernelTuningBudget::new(candidates, warmups, repeats, Duration::from_secs(time)),
                Err(KernelTuningError::Invalid { message })
                    if message == "invalid candidate, warmup, repeat, or time limit",
            ));
        }
    }

    #[test]
    fn test_kernel_tuning_request_new() {
        let first = request();
        let second = request();
        assert_eq!(first.identity, second.identity);
        assert_eq!(first.candidates, second.candidates);
        assert!(first.identity.len() < MAXIMUM_RECORD_BYTES / 2);
    }

    #[test]
    fn test_kernel_tuning_request_new_identity_and_search_validation() {
        let baseline = request();
        for (options, adapter, platform, environment) in [
            (3, 2, "1", b"empty-workload".as_slice()),
            (1, 3, "1", b"empty-workload".as_slice()),
            (1, 2, "2", b"empty-workload".as_slice()),
            (1, 2, "1", b"different-workload".as_slice()),
        ] {
            let changed = request_with(options, adapter, platform, environment, baseline.candidates.clone()).unwrap();
            assert_ne!(baseline.identity, changed.identity);
        }
        assert!(matches!(
            request_with(1, 2, "1", b"workload", vec![]),
            Err(KernelTuningError::Invalid { message })
                if message == "empty search, excessive candidates, or empty environment",
        ));
        assert!(matches!(
            request_with(1, 2, "1", b"workload", vec![KernelSchedule::default(); 2]),
            Err(KernelTuningError::Invalid { message })
                if message == "duplicate candidate schedule",
        ));
    }

    #[test]
    fn test_kernel_tuning_request_new_rejects_oversized_identity() {
        let environment = vec![u8::MAX; MAXIMUM_RECORD_BYTES / 4];
        assert!(matches!(
            request_with(1, 2, "1", &environment, vec![KernelSchedule::default()]),
            Err(KernelTuningError::Invalid { message })
                if message == "request identity or sample budget exceeds size limit",
        ));
    }

    #[test]
    fn test_kernel_tuning_request_candidates() {
        assert_eq!(
            request().candidates(),
            &[KernelSchedule::default(), KernelSchedule::default().with_maximum_scratch_bytes(0)]
        );
    }

    #[test]
    fn test_kernel_tuning_result_samples() {
        let request = request();
        let result = KernelTuner::new(None).run(&request, &mut Runner::default(), &AtomicBool::new(false)).unwrap();
        assert_eq!(result.samples().iter().map(Vec::len).collect::<Vec<_>>(), vec![2, 2]);
    }

    #[test]
    fn test_kernel_tuning_result_best_candidate() {
        let request = request();
        // Persisted data written by hand tests ranking only, and these values are never presented as measured
        // execution.
        let result = KernelTuningResult {
            record: MeasurementRecord {
                version: 1,
                identity: request.identity.clone(),
                samples: vec![
                    vec![Duration::from_nanos(1), Duration::from_nanos(3)],
                    vec![Duration::from_nanos(2), Duration::from_nanos(2)],
                ],
                best_candidate: 1,
            },
        };
        result.validate(&request).unwrap();
        assert_eq!(result.best_candidate(), 1);
        assert_eq!(KernelTuningResult::winner(&[vec![Duration::ZERO], vec![Duration::ZERO]]), 0);
    }

    #[test]
    fn test_kernel_tuner_new() {
        let tuner = KernelTuner::new(None);
        assert!(tuner.cache.is_none());
        assert!(tuner.gate.try_lock().is_ok());
    }

    #[test]
    fn test_kernel_tuner_load() {
        let directory = tempfile::tempdir().unwrap();
        let cache = Arc::new(DiskCache::open(directory.path()).unwrap());
        let tuner = KernelTuner::new(Some(cache.clone()));
        let request = request();
        assert_eq!(tuner.load(&request).unwrap(), None);
        let result = tuner.run(&request, &mut Runner::default(), &AtomicBool::new(false)).unwrap();
        assert_eq!(tuner.load(&request).unwrap(), Some(result.clone()));
        let mut stale = result;
        stale.record.version = 2;
        cache
            .put_auxiliary("kernel-tuning-v1", &request.identity, &serde_json::to_vec(&stale.record).unwrap())
            .unwrap();
        assert!(matches!(
            tuner.load(&request),
            Err(KernelTuningError::Invalid { message })
                if message == "stale or inconsistent measurement record",
        ));
        stale.record.version = 1;
        stale.record.samples =
            vec![vec![request.budget.maximum_time; request.budget.repeats]; request.candidates.len()];
        stale.record.best_candidate = 0;
        cache
            .put_auxiliary("kernel-tuning-v1", &request.identity, &serde_json::to_vec(&stale.record).unwrap())
            .unwrap();
        assert!(matches!(
            tuner.load(&request),
            Err(KernelTuningError::Invalid { message })
                if message == "stale or inconsistent measurement record",
        ));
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
    fn test_kernel_tuner_run() {
        let request = request();
        let mut runner = Runner::default();
        let result = KernelTuner::new(None).run(&request, &mut runner, &AtomicBool::new(false)).unwrap();
        assert_eq!(runner.schedules, request.candidates);
        assert_eq!(runner.completed.load(Ordering::SeqCst), 6);
        result.validate(&request).unwrap();
    }

    #[test]
    fn test_kernel_tuner_run_cancelled_timeout_and_busy() {
        let tuner = KernelTuner::new(None);
        let mut request = request();
        let mut runner = Runner::default();
        assert!(matches!(tuner.run(&request, &mut runner, &AtomicBool::new(true)), Err(KernelTuningError::Cancelled)));
        let guard = tuner.gate.lock().unwrap();
        assert!(matches!(tuner.run(&request, &mut runner, &AtomicBool::new(false)), Err(KernelTuningError::Busy)));
        drop(guard);
        request.budget.maximum_time = Duration::ZERO;
        assert!(matches!(tuner.run(&request, &mut runner, &AtomicBool::new(false)), Err(KernelTuningError::Timeout)));
        assert_eq!(runner.completed.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn test_kernel_tuner_run_preparation_deadline() {
        /// Preparation exceeds its explicit deadline without submitting work.
        struct SlowPreparation;

        impl KernelTuningRunner for SlowPreparation {
            fn prepare(&mut self, schedule: &KernelSchedule) -> Result<(), KernelTuningError> {
                let _ = schedule;
                std::thread::sleep(Duration::from_millis(20));
                Ok(())
            }

            fn execute(&mut self) -> Execution<(), KernelTuningError> {
                panic!("expired preparation must not submit work")
            }
        }
        let mut request = request();
        request.budget = KernelTuningBudget::new(2, 1, 2, Duration::from_millis(10)).unwrap();
        assert!(matches!(
            KernelTuner::new(None).run(&request, &mut SlowPreparation, &AtomicBool::new(false)),
            Err(KernelTuningError::Timeout)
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
                    KernelTuningError::Invalid { message: message.to_string() }
                })
            }
        }
        let directory = tempfile::tempdir().unwrap();
        let tuner = KernelTuner::new(Some(Arc::new(DiskCache::open(directory.path()).unwrap())));
        let request = request();
        let previous = tuner.run(&request, &mut Runner::default(), &AtomicBool::new(false)).unwrap();
        assert!(matches!(
            tuner.run(&request, &mut FailedRunner, &AtomicBool::new(false)),
            Err(KernelTuningError::Invalid { message })
                if message == "execution failed",
        ));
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
            entered: std::sync::mpsc::Sender<()>,

            /// Explicit release, avoiding sleeps that depend on timing.
            release: std::sync::mpsc::Receiver<()>,
        }

        impl KernelTuningRunner for BlockingRunner {
            fn prepare(&mut self, schedule: &KernelSchedule) -> Result<(), KernelTuningError> {
                let _ = schedule;
                self.entered.send(()).unwrap();
                self.release.recv().unwrap();
                Ok(())
            }

            fn execute(&mut self) -> Execution<(), KernelTuningError> {
                Execution::ready(Ok(()))
            }
        }
        let tuner = KernelTuner::new(None);
        let request = request_with(1, 2, "1", b"workload", vec![KernelSchedule::default()]).unwrap();
        let (entered_sender, entered_receiver) = std::sync::mpsc::channel();
        let (release_sender, release_receiver) = std::sync::mpsc::channel();
        std::thread::scope(|scope| {
            let tuner = &tuner;
            let request = &request;
            let worker = scope.spawn(move || {
                tuner.run(
                    request,
                    &mut BlockingRunner { entered: entered_sender, release: release_receiver },
                    &AtomicBool::new(false),
                )
            });
            entered_receiver.recv().unwrap();
            assert!(matches!(
                tuner.run(request, &mut Runner::default(), &AtomicBool::new(false)),
                Err(KernelTuningError::Busy)
            ));
            release_sender.send(()).unwrap();
            worker.join().unwrap().unwrap();
        });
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
    fn test_session_kernel_tuning_runner_new() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let definition = mixed_kernel_definition();
        let kernel = VerifiedKernel::new(&definition, 16).unwrap();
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
        assert!(runner.seed_inputs.is_none());
        assert!(runner.prepared_program.is_none());
        assert_eq!(runner.input_types, vec![ArrayType::scalar(DataType::F32); 2]);
        assert_eq!(runner.default_identity_length, runner.request().identity.len());
    }

    #[test]
    fn test_session_kernel_tuning_runner_new_validation() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let definition = mixed_kernel_definition();
        let kernel = VerifiedKernel::new(&definition, 16).unwrap();
        let candidates = vec![session_candidates()[0].clone()];
        let budget = KernelTuningBudget::new(4, 1, 2, Duration::from_secs(10)).unwrap();
        let runner =
            |session: &Session, options: CompilationOptions, kernel: &VerifiedKernel<'_>, environment: &[u8]| {
                session_runner(
                    session,
                    options,
                    kernel,
                    environment,
                    candidates.clone(),
                    budget.clone(),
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
                CompilationOptions::new(mesh)
                    .with_profile_guided_optimization(ProfileGuidedOptimizationOptions::default()),
                &kernel,
                b"profile-guided-options",
            ),
            Err(KernelTuningError::Invalid { message })
                if message == "session kernel tuning options cannot enable profile-guided optimization",
        ));

        // Partitioned input shardings are rejected over both `Auto` and `Explicit` mesh axes, while replicated input
        // shardings are accepted and tune cleanly.
        let two_device_client = cpu_client(2);
        let two_device_session = Session::builder().client(two_device_client).build().unwrap();
        let vector_type = ArrayType::new_static(DataType::F32, [2]);
        let vector_call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![whole_array_parameter(vector_type, KernelParameterAccess::ReadWrite).unwrap()],
        )
        .unwrap();
        let vector_definition: KernelDefinition = KernelDefinition::trace(vector_call, |(references, _)| {
            let current = references[0].read()?;
            references[0].write(&current)?;
            Ok(())
        })
        .unwrap();
        let vector_kernel = VerifiedKernel::new(&vector_definition, 16).unwrap();
        register_noop_handler(two_device_client);
        for axis_type in [MeshAxisType::Auto, MeshAxisType::Explicit] {
            let two_device_mesh = DeviceMesh::new(
                LogicalMesh::new(vec![MeshAxis::new("x", 2, axis_type).unwrap()]).unwrap(),
                two_device_session.addressable_devices().unwrap(),
            )
            .unwrap();
            let partitioned =
                Sharding::new(two_device_mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
            assert!(matches!(
                runner(
                    &two_device_session,
                    CompilationOptions::new(two_device_mesh.clone()).with_input_shardings(vec![partitioned]),
                    &vector_kernel,
                    b"partitioned-input",
                ),
                Err(KernelTuningError::CustomCall(KernelCustomCallError::Invalid { message }))
                    if message == unbound_kernel_axis_message(0, "x"),
            ));
            let replicated = Sharding::replicated(two_device_mesh.logical_mesh().clone(), 1);
            let mut replicated_runner = runner(
                &two_device_session,
                CompilationOptions::new(two_device_mesh).with_input_shardings(vec![replicated]),
                &vector_kernel,
                b"replicated-input",
            )
            .unwrap();
            assert!(replicated_runner.tune(&KernelTuner::new(None), &AtomicBool::new(false)).is_ok());
        }
    }

    #[test]
    fn test_session_kernel_tuning_runner_new_rejects_removed_kernel_call() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();

        // A kernel whose only parameter is `ReadOnly` and whose body is empty has no outputs or effects, so lowering
        // removes its pure, unused call before kernel selection, and no trial would run the kernel.
        let call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![whole_array_parameter(ArrayType::scalar(DataType::F32), KernelParameterAccess::ReadOnly).unwrap()],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |_| Ok(())).unwrap();
        let kernel = VerifiedKernel::new(&definition, 16).unwrap();
        assert!(matches!(
            session_runner(
                &session,
                CompilationOptions::new(mesh),
                &kernel,
                b"removed-kernel-call",
                session_candidates(),
                KernelTuningBudget::new(4, 1, 2, Duration::from_secs(10)).unwrap(),
                Arc::new(Mutex::new(Vec::new())),
            ),
            Err(KernelTuningError::Invalid { message })
                if message == "kernel writes no element of a parameter and has no observable effect, so its \
                               schedules cannot be measured",
        ));
    }

    #[test]
    fn test_session_kernel_tuning_runner_new_rejects_discharged_kernel_call() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();

        // A kernel that only reads its `ReadOnly` parameter keeps its call through lowering, because the read is a
        // reference effect. `CompiledKernel` discharges it, leaving a custom call without outputs or effects that XLA
        // removes, so no trial would run the kernel.
        let call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![whole_array_parameter(ArrayType::scalar(DataType::F32), KernelParameterAccess::ReadOnly).unwrap()],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            references[0].read()?;
            Ok(())
        })
        .unwrap();
        let kernel = VerifiedKernel::new(&definition, 16).unwrap();
        assert!(matches!(
            session_runner(
                &session,
                CompilationOptions::new(mesh),
                &kernel,
                b"discharged-kernel-call",
                session_candidates(),
                KernelTuningBudget::new(4, 1, 2, Duration::from_secs(10)).unwrap(),
                Arc::new(Mutex::new(Vec::new())),
            ),
            Err(KernelTuningError::Invalid { message })
                if message == "kernel writes no element of a parameter and has no observable effect, so its \
                               schedules cannot be measured",
        ));
    }

    #[test]
    fn test_session_kernel_tuning_runner_new_rejects_empty_result_kernel_call() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();

        // A kernel whose only result is an empty array writes no element. XLA computes an empty result without the
        // custom call and removes it, so no trial would run the kernel.
        let empty = ArrayType::new_static(DataType::F32, [0]);
        let call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![whole_array_parameter(empty.clone(), KernelParameterAccess::WriteOnly).unwrap()],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let zero = references[0].context().zero(&empty.clone().into())?;
            references[0].write(&zero)?;
            Ok(())
        })
        .unwrap();
        let kernel = VerifiedKernel::new(&definition, 16).unwrap();
        assert!(matches!(
            session_runner(
                &session,
                CompilationOptions::new(mesh),
                &kernel,
                b"empty-result-kernel-call",
                session_candidates(),
                KernelTuningBudget::new(4, 1, 2, Duration::from_secs(10)).unwrap(),
                Arc::new(Mutex::new(Vec::new())),
            ),
            Err(KernelTuningError::Invalid { message })
                if message == "kernel writes no element of a parameter and has no observable effect, so its \
                               schedules cannot be measured",
        ));
    }

    #[test]
    fn test_session_kernel_tuning_runner_new_identity() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let definition = mixed_kernel_definition();
        let kernel = VerifiedKernel::new(&definition, 16).unwrap();
        let identity = |options: CompilationOptions| {
            session_runner(
                &session,
                options,
                &kernel,
                b"option-identity",
                vec![session_candidates()[0].clone()],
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
                    .with_input_extent_bucketing(InputExtentBucketing::every_axis(ExtentBucketing::PowerOfTwo),)
            ),
        );
        assert_ne!(
            baseline,
            identity(
                CompilationOptions::new(mesh.clone()).with_session_compilation_options(
                    SessionCompilationOptions::new()
                        .with_ragged_dot_lowering_strategy(RaggedDotLoweringStrategy::Instruction),
                )
            ),
        );
        assert_ne!(
            baseline,
            identity(
                CompilationOptions::new(mesh).with_session_compilation_options(
                    SessionCompilationOptions::new().with_pjrt_compilation_option_override(
                        "xla_cpu_enable_fast_math",
                        OptionValue::BoolField(true)
                    ),
                )
            ),
        );
    }

    #[test]
    fn test_session_kernel_tuning_runner_with_maximum_programs() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let definition = mixed_kernel_definition();
        let kernel = VerifiedKernel::new(&definition, 16).unwrap();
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
        assert_eq!(runner.maximum_programs, DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_PROGRAMS);
        assert_eq!(runner.with_maximum_programs(3).maximum_programs, 3);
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
        let kernel = VerifiedKernel::new(&definition, 16).unwrap();
        let runner = || {
            session_runner(
                &session,
                CompilationOptions::new(mesh.clone()),
                &kernel,
                b"seed-workload",
                vec![session_candidates()[0].clone()],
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

        // Replacing the generator replaces its identity rather than extending it, and discards materialized seeds.
        assert!(first_runner.seed_inputs.is_some());
        let replaced_runner = first_runner
            .with_seed_inputs(b"fives-and-sixes", scalar_seed_inputs(mesh.clone(), [5.0, 6.0]))
            .unwrap();
        assert_eq!(replaced_runner.request().identity, second_runner.request().identity);
        assert!(replaced_runner.seed_inputs.is_none());

        assert!(matches!(
            runner().with_seed_inputs(b"", scalar_seed_inputs(mesh.clone(), [1.0, 2.0])),
            Err(KernelTuningError::Invalid { message }) if message == "empty seed input identity",
        ));
        assert!(matches!(
            runner().with_seed_inputs(&vec![0; MAXIMUM_RECORD_BYTES / 4], scalar_seed_inputs(mesh.clone(), [1.0, 2.0])),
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
        let kernel = VerifiedKernel::new(&definition, 16).unwrap();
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
        let mixed_kernel = VerifiedKernel::new(&mixed_definition, 16).unwrap();
        let compiled_schedules = Arc::new(Mutex::new(Vec::new()));
        let mut mixed_runner = session_runner(
            &session,
            CompilationOptions::new(mesh.clone()),
            &mixed_kernel,
            b"mixed-signature-workload",
            session_candidates(),
            budget.clone(),
            Arc::clone(&compiled_schedules),
        )
        .unwrap();
        let result = mixed_runner.tune(&tuner, &AtomicBool::new(false)).unwrap();
        assert_eq!(*compiled_schedules.lock().unwrap(), session_candidates());
        assert_eq!(result.samples().iter().map(Vec::len).collect::<Vec<_>>(), vec![2, 2]);
        assert_eq!(tuner.load(mixed_runner.request()).unwrap(), Some(result));

        // A kernel with only a `WriteOnly` parameter has no outer inputs and tunes cleanly.
        let write_only_call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![whole_array_parameter(ArrayType::scalar(DataType::F32), KernelParameterAccess::WriteOnly).unwrap()],
        )
        .unwrap();
        let write_only_definition: KernelDefinition = KernelDefinition::trace(write_only_call, |(references, _)| {
            let zero = references[0].context().zero(&ArrayType::scalar(DataType::F32).into())?;
            references[0].write(&zero)?;
            Ok(())
        })
        .unwrap();
        let write_only_kernel = VerifiedKernel::new(&write_only_definition, 16).unwrap();
        let mut write_only_runner = session_runner(
            &session,
            CompilationOptions::new(mesh),
            &write_only_kernel,
            b"write-only-workload",
            vec![session_candidates()[0].clone()],
            budget,
            Arc::new(Mutex::new(Vec::new())),
        )
        .unwrap();
        assert!(write_only_runner.tune(&tuner, &AtomicBool::new(false)).is_ok());
    }

    #[test]
    fn test_session_kernel_tuning_runner_tune_forwards_admit_and_compile_uncached() {
        /// Implements only the single shot `admit_and_compile`, which the binding must forward.
        struct AdmitAndCompileCompiler {
            /// Number of `admit_and_compile` calls.
            calls: Arc<AtomicUsize>,
        }

        impl KernelCompiler for AdmitAndCompileCompiler {
            type Target = Target;
            type Options = u8;
            type Output = ();
            type Error = std::io::Error;

            fn admit(
                &self,
                kernel: &VerifiedKernel<'_>,
                target: &Target,
                options: &u8,
                schedule: &KernelSchedule,
            ) -> Result<(), KernelCompilationError<Self::Error>> {
                let _ = (kernel, target, options, schedule);
                panic!("custom `admit_and_compile` must be forwarded without calling `admit` separately")
            }

            fn configuration_key(
                &self,
                target: &Target,
                options: &u8,
                schedule: &KernelSchedule,
            ) -> Result<Vec<u8>, KernelCompilationError<Self::Error>> {
                let _ = target;
                Ok(vec![*options, schedule.pipeline_stages().map_or(0, |stages| stages.get() as u8)])
            }

            fn compile(
                &self,
                kernel: &VerifiedKernel<'_>,
                target: &Target,
                options: &u8,
                schedule: &KernelSchedule,
            ) -> Result<(), KernelCompilationError<Self::Error>> {
                let _ = (kernel, target, options, schedule);
                panic!("custom `admit_and_compile` must be forwarded without calling `compile` separately")
            }

            fn admit_and_compile(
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
        let kernel = VerifiedKernel::new(&definition, 16).unwrap();
        let calls = Arc::new(AtomicUsize::new(0));
        let mut runner = SessionKernelTuningRunner::new(
            &session,
            CompilationOptions::new(mesh.clone()),
            &kernel,
            AdmitAndCompileCompiler { calls: Arc::clone(&calls) },
            Target,
            7,
            DynamicAdapter { tag: Arc::new(AtomicU8::new(9)) },
            b"admit-and-compile-uncached",
            session_candidates(),
            KernelTuningBudget::new(4, 1, 2, Duration::from_secs(10)).unwrap(),
        )
        .unwrap()
        .with_seed_inputs(b"ones-and-twos", scalar_seed_inputs(mesh, [1.0, 2.0]))
        .unwrap();
        assert!(runner.tune(&KernelTuner::new(None), &AtomicBool::new(false)).is_ok());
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
        let kernel = VerifiedKernel::new(&definition, 16).unwrap();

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
                },
                Target,
                7,
                DynamicAdapter { tag: Arc::clone(&adapter_drift) },
                b"configuration-drift",
                vec![session_candidates()[0].clone()],
                KernelTuningBudget::new(4, 1, 2, Duration::from_secs(10)).unwrap(),
            )
            .unwrap();
            compiler_drift.store(compiler_tag, Ordering::SeqCst);
            adapter_drift.store(adapter_tag, Ordering::SeqCst);
            assert!(matches!(
                runner.tune(&tuner, &AtomicBool::new(false)),
                Err(KernelTuningError::CustomCall(KernelCustomCallError::Invalid { message }))
                    if message
                        == "selected kernel compiler or custom call adapter configuration changed after request construction",
            ));
            assert!(compiled_schedules.lock().unwrap().is_empty());
        }
    }

    #[test]
    fn test_session_kernel_tuning_runner_tune_cancelled_during_kernel_compilation() {
        /// Cancels the experiment while it compiles the kernel.
        struct CancellingCompiler {
            /// Cancellation flag that the experiment observes.
            cancelled: Arc<AtomicBool>,
        }

        impl KernelCompiler for CancellingCompiler {
            type Target = Target;
            type Options = u8;
            type Output = ();
            type Error = std::io::Error;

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

            fn configuration_key(
                &self,
                target: &Target,
                options: &u8,
                schedule: &KernelSchedule,
            ) -> Result<Vec<u8>, KernelCompilationError<Self::Error>> {
                let _ = (target, schedule);
                Ok(vec![*options])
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
        let kernel = VerifiedKernel::new(&definition, 16).unwrap();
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
            Target,
            7,
            DynamicAdapter { tag: Arc::new(AtomicU8::new(9)) },
            b"cancelled-kernel-compilation",
            vec![session_candidates()[0].clone()],
            KernelTuningBudget::new(4, 1, 2, Duration::from_secs(10)).unwrap(),
        )
        .unwrap();
        let result = runner.tune(&KernelTuner::new(None), &cancelled);
        assert!(matches!(result, Err(KernelTuningError::Cancelled)), "{result:?}");
        assert!(runner.prepared_program.is_none());
    }

    #[test]
    fn test_session_kernel_tuning_runner_tune_seed_preparation() {
        let client = cpu_client(1);
        register_noop_handler(client);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let tuner = KernelTuner::new(None);
        let definition = mixed_kernel_definition();
        let kernel = VerifiedKernel::new(&definition, 16).unwrap();
        let runner = |environment: &[u8], maximum_time, compiled_schedules| {
            session_runner(
                &session,
                CompilationOptions::new(mesh.clone()),
                &kernel,
                environment,
                vec![session_candidates()[0].clone()],
                KernelTuningBudget::new(2, 0, 1, maximum_time).unwrap(),
                compiled_schedules,
            )
            .unwrap()
        };

        // Seed generation runs inside the cancellation check of `KernelTuner::run` rather than during construction.
        let cancelled_invocations = Arc::new(AtomicUsize::new(0));
        let cancelled_generator_invocations = Arc::clone(&cancelled_invocations);
        let mut cancelled_runner = runner(b"cancelled-seed", Duration::from_secs(5), Arc::new(Mutex::new(Vec::new())))
            .with_seed_inputs(b"empty", move |_| {
                cancelled_generator_invocations.fetch_add(1, Ordering::SeqCst);
                Ok(Vec::new())
            })
            .unwrap();
        assert!(matches!(cancelled_runner.tune(&tuner, &AtomicBool::new(true)), Err(KernelTuningError::Cancelled)));
        assert_eq!(cancelled_invocations.load(Ordering::SeqCst), 0);

        // A failed seed generator call is an execution failure, and the generator is retained so that the next `tune`
        // call retries it instead of falling back to the default zero seed inputs.
        let retry_attempts = Arc::new(AtomicUsize::new(0));
        let retry_generator_attempts = Arc::clone(&retry_attempts);
        let mut retry_seed_inputs = scalar_seed_inputs(mesh.clone(), [3.0, 4.0]);
        let mut retry_runner = runner(b"retryable-seed", Duration::from_secs(5), Arc::new(Mutex::new(Vec::new())))
            .with_seed_inputs(b"threes-and-fours", move |session| {
                if retry_generator_attempts.fetch_add(1, Ordering::SeqCst) == 0 {
                    return Err(
                        ProgramError::InvalidArgument { message: "transient seed upload failure".into() }.into()
                    );
                }
                retry_seed_inputs(session)
            })
            .unwrap();
        assert!(matches!(
            retry_runner.tune(&tuner, &AtomicBool::new(false)),
            Err(KernelTuningError::Execution { message }) if message == "transient seed upload failure",
        ));
        assert_eq!(retry_attempts.load(Ordering::SeqCst), 1);
        assert!(retry_runner.tune(&tuner, &AtomicBool::new(false)).is_ok());
        assert_eq!(retry_attempts.load(Ordering::SeqCst), 2);

        // Seed generation counts toward `maximum_time`. The generator sleeps for longer than the whole budget, so the
        // deadline always expires during seed preparation, and no candidate is compiled.
        let entered = Arc::new(AtomicBool::new(false));
        let generator_entered = Arc::clone(&entered);
        let mut slow_seed_inputs = scalar_seed_inputs(mesh.clone(), [1.0, 2.0]);
        let compiled_schedules = Arc::new(Mutex::new(Vec::new()));
        let mut timed_out_runner = runner(b"slow-seed", Duration::from_millis(120), Arc::clone(&compiled_schedules))
            .with_seed_inputs(b"slow-ones-and-twos", move |session| {
                generator_entered.store(true, Ordering::SeqCst);
                std::thread::sleep(Duration::from_millis(160));
                slow_seed_inputs(session)
            })
            .unwrap();
        assert!(matches!(timed_out_runner.tune(&tuner, &AtomicBool::new(false)), Err(KernelTuningError::Timeout)));
        assert!(entered.load(Ordering::SeqCst));
        assert!(compiled_schedules.lock().unwrap().is_empty());
    }
}
