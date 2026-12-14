//! Runtime profile-guided optimization and cross-process executable switch agreement. Functions compiled with
//! [`CompilationOptions::with_profile_guided_optimization`](crate::CompilationOptions::with_profile_guided_optimization),
//! [`ExecutableFunction`](crate::ExecutableFunction)s returned by
//! [`CompiledFunction::profile_guided`](crate::CompiledFunction::profile_guided), and specializations of
//! [`jit`](crate::jit) and [`jit_statefully`](crate::jit_statefully) dispatchers in sessions configured with
//! [`SessionBuilder::profile_guided_optimization`](crate::SessionBuilder::profile_guided_optimization) execute
//! a profile-guided [`CompiledProgram`]. Its synchronous executions collect bounded runtime
//! [`XSpace`](ryft_pjrt::protos::XSpace) traces on CUDA and ROCm, aggregate per-instruction costs through OpenXLA,
//! recompile once with the resulting [`FeedbackDirectedProfile`], and switch subsequent calls to the validated
//! replacement executable.
//!
//! A profile-guided [`CompiledProgram`] retains the [`Session`] that created it and the [`CompilationArtifactExchange`]
//! that the session bound at that time, and it shares its profiling or agreement state with the other profile-guided
//! [`CompiledProgram`]s of the same program. That shared state holds no session, runtime, or exchange, so it forms no
//! reference cycle. The [`Session`] registers the state of a program on one process, and the
//! [`DistributedRuntime`](crate::DistributedRuntime) registers the agreement of a program whose mesh spans several
//! processes. A session without a runtime registers its agreements with the artifact exchange object that it binds.
//! Callers own collective call ordering across processes when a program's mesh spans several processes, and every
//! process agrees at checkpoints on the exact call at which all processes switch from the baseline executable to the
//! optimized executable. An agreement admits one state per process. A process that attaches a second state to the
//! records of an unsettled agreement (e.g., through another exchange object over the same transport) stops that
//! agreement, and all processes keep their baseline executable. The processes agree by counting the calls that they
//! submit, so the same holds for a process that reaches a checkpoint at which it exchanges records while an earlier
//! call of it passed its checkpoint and PJRT has not accepted the submission of that call, whether the call failed
//! before its submission or is still preparing it on another thread.

use std::cell::Cell;
use std::collections::HashMap;
use std::fmt::Display;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard, OnceLock, Weak};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use sha2::{Digest, Sha256};

use ryft_core::{
    CompilationArtifactExchange, CompilationArtifactExchangeError, CompilationArtifactExchangeRequirementError,
    CompilationCacheDomain, Device, DeviceMesh, Error as CoreError, Execution, ProgramError,
};
use ryft_pjrt::extensions::profiler::{FeedbackDirectedProfile as PjrtFeedbackDirectedProfile, Profiler};
use ryft_pjrt::protos::{ProfileDeviceType, ProfileOptions};
use ryft_pjrt::{Client, Error as PjrtError};

use crate::compilation::CompilationError;
use crate::compilation::keys::CompilationKey;
use crate::compilation::options::FeedbackDirectedProfile;
use crate::compilation::programs::{CompiledProgram, LoweredProgram};
use crate::execution::wait_for_unobservable_execution;
use crate::sessions::effects::validate_effect_dispatch;
use crate::{Error, Session, Value};

#[cfg(not(test))]
use self::start_gpu_profiler as start_profile_capture;
#[cfg(test)]
use self::tests::start_gpu_profiler_with_injection as start_profile_capture;

/// Namespace of the auxiliary disk cache entries that persist aggregated profiles.
const PROFILE_CACHE_NAMESPACE: &str = "xla-aggregated-profile-v1";

/// Prefix of the persistent keys under which aggregated profiles are stored in the disk cache.
const PROFILE_KEY_PREFIX: &[u8] = b"RYFT-AGGREGATED-PROFILE\0";

/// Prefix of the artifact exchange keys of the records of the agreement among the processes of a program, followed by
/// the mesh-qualified agreement key and record suffix.
const PROFILE_EXCHANGE_KEY_PREFIX: &[u8] = b"RYFT-AGGREGATED-PROFILE-EXCHANGE\0";

/// Prefix of the hashed keys of a [`ProfileGuidedOptimizationSingleProcessRegistry`].
const SINGLE_PROCESS_STATE_KEY_PREFIX: &[u8] = b"RYFT-SINGLE-PROCESS-PROFILE-GUIDED-OPTIMIZATION\0";

/// Smallest number of slots at which a [`ProfileGuidedOptimizationSingleProcessRegistry`] sweeps its expired slots.
const INITIAL_SINGLE_PROCESS_SWEEP_THRESHOLD: usize = 2;

/// Maximum number of consecutive profiling attempts that are deferred because another profiler session is active
/// (i.e., [`PjrtError::Unavailable`]) before further contended attempts count against `maximum_profile_attempts`.
pub(super) const MAXIMUM_CONSECUTIVE_PROFILE_DEFERRALS: usize = 8;

/// Maximum number of compilations with one profile that fail transiently before a program on one process stops
/// repeating them and keeps its baseline.
const MAXIMUM_RECOMPILATION_ATTEMPTS: usize = 3;

/// Default value for [`ProfileGuidedOptimizationOptions::agreement_timeout`].
const DEFAULT_AGREEMENT_TIMEOUT: Duration = Duration::from_secs(20 * 60);

/// Shared diagnostic prefix for calls that cannot dispatch until they know the collective decision.
const UNREADABLE_DECISION_MESSAGE: &str = "profile-guided optimization executed nothing, because this process \
    cannot read the decision of the processes of the program";

/// Policy of the profiling and recompilation lifecycle of an [`ExecutableFunction`](crate::ExecutableFunction)
/// returned by [`CompiledFunction::profile_guided`](crate::CompiledFunction::profile_guided), of a
/// [`CompiledFunction`](crate::CompiledFunction) whose options have a policy, or of every executable
/// specialization of a [`jit`](crate::jit) dispatcher whose options or session have a policy.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct ProfileGuidedOptimizationOptions {
    /// Number of synchronous unprofiled baseline executions to complete before runtime profiling begins.
    warmup_executions: usize,

    /// Number of successful profiles to collect before recompiling.
    profile_count: usize,

    /// Maximum number of profiling attempts, including failed ones.
    maximum_profile_attempts: usize,

    /// Percentile in `0..=100` at which OpenXLA aggregates the instruction costs of the collected profiles.
    aggregation_percentile: u8,

    /// Maximum time that a process of a program that spans several processes waits for a record of another process in
    /// the agreement among them.
    agreement_timeout: Duration,

    /// Profile version forwarded in the PJRT compilation options of the recompilation.
    profile_version: i64,
}

impl ProfileGuidedOptimizationOptions {
    /// Creates a policy that completes `1` unprofiled warmup execution and collects `profile_count` successful profiles
    /// in at most `maximum_profile_attempts` profiling attempts, with an aggregation percentile of `90`, an agreement
    /// timeout of 20 minutes, and a profile version of `0`.
    ///
    /// # Errors
    ///
    /// Returns an error when `profile_count` is zero or when `maximum_profile_attempts` is smaller than
    /// `profile_count`.
    pub fn new(profile_count: usize, maximum_profile_attempts: usize) -> Result<Self, Error> {
        if profile_count == 0 {
            return Err(Error::Compilation(CompilationError::InvalidOptions {
                reason: "`profile_count` must be greater than zero".to_string(),
            }));
        }

        if maximum_profile_attempts < profile_count {
            return Err(Error::Compilation(CompilationError::InvalidOptions {
                reason: "`maximum_profile_attempts` must be at least `profile_count`".to_string(),
            }));
        }

        Ok(Self {
            warmup_executions: 1,
            profile_count,
            maximum_profile_attempts,
            aggregation_percentile: 90,
            agreement_timeout: DEFAULT_AGREEMENT_TIMEOUT,
            profile_version: 0,
        })
    }

    /// Sets the number of synchronous unprofiled baseline executions to complete before runtime profiling begins, so
    /// cold module loading, allocator growth, and collective communicator setup do not skew measured instruction costs.
    #[inline]
    pub const fn with_warmup_executions(mut self, count: usize) -> Self {
        self.warmup_executions = count;
        self
    }

    /// Sets the `percentile` at which OpenXLA aggregates instruction costs.
    ///
    /// # Errors
    ///
    /// Returns an error when `percentile` is greater than `100`.
    pub fn with_aggregation_percentile(mut self, percentile: u8) -> Result<Self, Error> {
        if percentile > 100 {
            return Err(Error::Compilation(CompilationError::InvalidOptions {
                reason: "`percentile` must be in `0..=100`".to_string(),
            }));
        }
        self.aggregation_percentile = percentile;
        Ok(self)
    }

    /// Sets the maximum time that a process of a program that spans several processes waits for a record of another
    /// process in the agreement among them. The timeout does not change the aggregated profile, so it is not part of
    /// the key under which that profile is persisted.
    #[inline]
    pub const fn with_agreement_timeout(mut self, timeout: Duration) -> Self {
        self.agreement_timeout = timeout;
        self
    }

    /// Sets the profile version forwarded in PJRT compilation options.
    #[inline]
    pub const fn with_profile_version(mut self, version: i64) -> Self {
        self.profile_version = version;
        self
    }

    /// Returns the number of synchronous unprofiled baseline executions completed before runtime profiling begins.
    #[inline]
    pub const fn warmup_executions(&self) -> usize {
        self.warmup_executions
    }

    /// Returns the required number of successful profiles.
    #[inline]
    pub const fn profile_count(&self) -> usize {
        self.profile_count
    }

    /// Returns the maximum number of profiling attempts, including failed ones.
    #[inline]
    pub const fn maximum_profile_attempts(&self) -> usize {
        self.maximum_profile_attempts
    }

    /// Returns the OpenXLA aggregation percentile.
    #[inline]
    pub const fn aggregation_percentile(&self) -> u8 {
        self.aggregation_percentile
    }

    /// Returns the maximum time that a process of a program that spans several processes waits for a record of another
    /// process in the agreement among them.
    #[inline]
    pub const fn agreement_timeout(&self) -> Duration {
        self.agreement_timeout
    }

    /// Returns the XLA profile version forwarded at recompilation.
    #[inline]
    pub const fn profile_version(&self) -> i64 {
        self.profile_version
    }
}

impl Default for ProfileGuidedOptimizationOptions {
    #[inline]
    fn default() -> Self {
        Self::new(3, 5).unwrap()
    }
}

/// Observable phase of an [`ExecutableFunction`](crate::ExecutableFunction) returned by
/// [`CompiledFunction::profile_guided`](crate::CompiledFunction::profile_guided), of a
/// [`CompiledFunction`](crate::CompiledFunction) whose options have a policy, or of an executable specialization of a
/// dispatcher that follows a policy. For a program whose mesh spans several processes, every process collects its own
/// profiles and reports its own counts. Handles that share the profiling state of one program, or the agreement of
/// its processes, report the phase of that shared state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProfileGuidedOptimizationPhase {
    /// The baseline remains active while successful profiles are collected.
    Profiling {
        /// Number of successful profiles collected so far.
        profiles_collected: usize,

        /// Number of profiling attempts resolved so far, including failed ones.
        profile_attempts: usize,

        /// Whether a call currently owns a profiling attempt.
        profile_in_flight: bool,

        /// Reason of the most recent failed profiling attempt or persisted profile restoration, if any.
        last_failure: Option<String>,
    },

    /// The required profiles were collected and one caller is compiling an optimized executable while the baseline
    /// remains active. For a program that spans processes, this phase lasts from the moment that a process holds its
    /// aggregated profile as its contribution, or a restored candidate, until the processes decide whether to switch
    /// to the executable compiled with the profile that they agreed on.
    Compiling {
        /// Number of successful profiles collected.
        profiles_collected: usize,

        /// Number of profiling attempts resolved.
        profile_attempts: usize,
    },

    /// The compatible optimized executable is active.
    Optimized {
        /// Number of successful profiles collected, which is zero when a persisted profile was restored.
        profiles_collected: usize,

        /// Number of profiling attempts resolved, which is zero when a persisted profile was restored.
        profile_attempts: usize,
    },

    /// Profiling, recompilation, or the agreement among processes stopped permanently, and the baseline executable
    /// remains active.
    Failed {
        /// Number of successful profiles collected.
        profiles_collected: usize,

        /// Number of profiling attempts resolved.
        profile_attempts: usize,

        /// Reason why profiling, recompilation, or the agreement stopped.
        reason: String,
    },
}

impl ProfileGuidedOptimizationPhase {
    /// Returns the number of successful profiles collected and the number of profiling attempts resolved.
    fn counts(&self) -> (usize, usize) {
        match *self {
            Self::Profiling { profiles_collected, profile_attempts, .. }
            | Self::Compiling { profiles_collected, profile_attempts }
            | Self::Optimized { profiles_collected, profile_attempts }
            | Self::Failed { profiles_collected, profile_attempts, .. } => (profiles_collected, profile_attempts),
        }
    }
}

/// Snapshot of the activity counters of an [`ExecutableFunction`](crate::ExecutableFunction)
/// returned by [`CompiledFunction::profile_guided`](crate::CompiledFunction::profile_guided), of a
/// [`CompiledFunction`](crate::CompiledFunction) whose options have a policy, or of an executable specialization of a
/// dispatcher that follows a policy, which are read without taking a lock. Handles that share the profiling state of
/// one program, or the agreement of its processes, report the statistics of that shared state. For a program whose mesh
/// spans several processes, each process profiles and counts its own activity, and only the leader of the agreement
/// among them persists the merged profile.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct ProfileGuidedOptimizationStatistics {
    /// Total executions of the function or specialization through its lifecycle, including calls that executed nothing
    /// because the decision of the processes could not be read.
    executions: u64,

    /// Calls dispatched to the baseline, including warmup executions and calls that owned a profiling attempt.
    baseline_executions: u64,

    /// Synchronous unprofiled baseline warmup executions that completed before runtime profiling began.
    warmup_executions: u64,

    /// Profiling attempts that resolved, successfully or not. An attempt whose execution failed or that was deferred
    /// due to profiler contention is released without resolving.
    profile_attempts: u64,

    /// Profiling attempts deferred without consuming [`Self::profile_attempts`] because another PJRT [`Profiler`]
    /// session was active.
    deferred_profile_attempts: u64,

    /// Calls dispatched after an optimized executable was installed.
    optimized_executions: u64,

    /// Profiling attempts that failed to yield a usable OpenXLA profile.
    profiling_failures: u64,

    /// Compilations with an aggregated profile, which for a program that spans processes is the merged profile that
    /// the leader proposes. This is one, unless a compilation that failed transiently is repeated or another handle of
    /// the program compiles the committed profile for itself.
    recompilations: u64,

    /// Terminal failures other than an exhausted profiling budget, which are failed aggregations, failed
    /// recompilations, and aborted agreements among processes. This is at most one.
    recompilation_failures: u64,

    /// Compatible optimized executable installations. This is at most one.
    executable_replacements: u64,

    /// Persisted aggregated profiles restored and compiled without new profiling. A process that profiles on its own
    /// installs the result right away, and the leader of an agreement among processes proposes it instead.
    profile_restoration_hits: u64,

    /// Persisted profile lookups that found no profile.
    profile_restoration_misses: u64,

    /// Persisted profile read or compilation failures that fell back to profiling.
    profile_restoration_failures: u64,

    /// Aggregated profiles persisted after a successful replacement.
    persisted_profiles: u64,

    /// Aggregated profile writes that failed after a successful replacement.
    profile_persistence_failures: u64,
}

impl ProfileGuidedOptimizationStatistics {
    /// Returns the total executions of the function or specialization through its lifecycle, including calls that
    /// executed nothing because the decision of the processes could not be read.
    #[inline]
    pub fn executions(&self) -> u64 {
        self.executions
    }

    /// Returns the calls dispatched to the baseline, including warmup executions and calls that owned a profiling
    /// attempt.
    #[inline]
    pub const fn baseline_executions(&self) -> u64 {
        self.baseline_executions
    }

    /// Returns the synchronous unprofiled baseline warmup executions completed before runtime profiling began.
    #[inline]
    pub const fn warmup_executions(&self) -> u64 {
        self.warmup_executions
    }

    /// Returns the profiling attempts that resolved, successfully or not.
    #[inline]
    pub const fn profile_attempts(&self) -> u64 {
        self.profile_attempts
    }

    /// Returns the profiling attempts deferred without consuming [`Self::profile_attempts`] because another PJRT
    /// [`Profiler`] session was active.
    #[inline]
    pub const fn deferred_profile_attempts(&self) -> u64 {
        self.deferred_profile_attempts
    }

    /// Returns the calls dispatched after an optimized executable was installed.
    #[inline]
    pub fn optimized_executions(&self) -> u64 {
        self.optimized_executions
    }

    /// Returns the profiling attempts that failed to yield a usable OpenXLA profile.
    #[inline]
    pub fn profiling_failures(&self) -> u64 {
        self.profiling_failures
    }

    /// Returns the compilations with an aggregated profile, which for a program that spans processes is the merged
    /// profile that the leader of the agreement among them proposes. This is at most one.
    #[inline]
    pub fn recompilations(&self) -> u64 {
        self.recompilations
    }

    /// Returns the terminal failures other than an exhausted profiling budget, which are failed aggregations, failed
    /// recompilations, and aborted agreements among processes. This is at most one.
    #[inline]
    pub fn recompilation_failures(&self) -> u64 {
        self.recompilation_failures
    }

    /// Returns the compatible optimized executable installations. This is at most one.
    #[inline]
    pub fn executable_replacements(&self) -> u64 {
        self.executable_replacements
    }

    /// Returns the persisted aggregated profiles restored and compiled without new profiling. A process that profiles
    /// on its own installs the result right away, and the leader of an agreement among processes proposes it instead.
    /// The other processes of an agreement never look up their persisted profiles.
    #[inline]
    pub fn profile_restoration_hits(&self) -> u64 {
        self.profile_restoration_hits
    }

    /// Returns the persisted profile lookups that found no profile.
    #[inline]
    pub fn profile_restoration_misses(&self) -> u64 {
        self.profile_restoration_misses
    }

    /// Returns the persisted profile read or compilation failures that fell back to profiling.
    #[inline]
    pub fn profile_restoration_failures(&self) -> u64 {
        self.profile_restoration_failures
    }

    /// Returns the aggregated profiles persisted after a successful replacement. Among the processes of an agreement,
    /// only the leader persists the merged profile.
    #[inline]
    pub fn persisted_profiles(&self) -> u64 {
        self.persisted_profiles
    }

    /// Returns the aggregated profile writes that failed after a successful replacement.
    #[inline]
    pub fn profile_persistence_failures(&self) -> u64 {
        self.profile_persistence_failures
    }
}

/// Registry of the [`ProfileGuidedOptimizationSingleProcessState`]s of one [`Session`], which lets the handles of
/// programs with the same compilation key and policy share one state. The registry holds each state weakly, so a state
/// lives only as long as a handle uses it.
pub(crate) struct ProfileGuidedOptimizationSingleProcessRegistry {
    /// Slots of the registered states and the slot count at which the next sweep runs.
    entries: Mutex<ProfileGuidedOptimizationSingleProcessEntries>,
}

impl ProfileGuidedOptimizationSingleProcessRegistry {
    /// Returns the live state registered for `key`, registering the one that `initialize` creates when there is none.
    /// Concurrent calls for one `key` run `initialize` once, and calls for other keys do not wait for it.
    fn get_or_init(
        &self,
        key: [u8; 32],
        initialize: impl FnOnce() -> Arc<ProfileGuidedOptimizationSingleProcessState>,
    ) -> Arc<ProfileGuidedOptimizationSingleProcessState> {
        let slot = {
            let mut entries = self.entries.lock().expect("profile-guided registry mutex should not be poisoned");
            match entries.slots.get(&key) {
                Some(slot) => Arc::clone(slot),
                None => {
                    let slot = Arc::new(Mutex::new(Weak::new()));
                    entries.slots.insert(key, Arc::clone(&slot));
                    if entries.slots.len() >= entries.sweep_threshold {
                        // A slot is expired when no call is initializing it and its state has been dropped.
                        entries.slots.retain(|current_key, candidate| {
                            *current_key == key
                                || Arc::strong_count(candidate) > 1
                                || candidate
                                    .lock()
                                    .expect("profile-guided registry slot mutex should not be poisoned")
                                    .strong_count()
                                    > 0
                        });
                        entries.sweep_threshold = entries
                            .slots
                            .len()
                            .saturating_add(1)
                            .checked_next_power_of_two()
                            .unwrap_or(usize::MAX)
                            .max(INITIAL_SINGLE_PROCESS_SWEEP_THRESHOLD);
                    }
                    slot
                }
            }
        };

        let mut registered = slot.lock().expect("profile-guided registry slot mutex should not be poisoned");
        if let Some(state) = registered.upgrade() {
            return state;
        }

        let state = initialize();
        *registered = Arc::downgrade(&state);
        state
    }
}

impl Default for ProfileGuidedOptimizationSingleProcessRegistry {
    #[inline]
    fn default() -> Self {
        Self {
            entries: Mutex::new(ProfileGuidedOptimizationSingleProcessEntries {
                slots: HashMap::new(),
                sweep_threshold: INITIAL_SINGLE_PROCESS_SWEEP_THRESHOLD,
            }),
        }
    }
}

/// Entries of a [`ProfileGuidedOptimizationSingleProcessRegistry`].
struct ProfileGuidedOptimizationSingleProcessEntries {
    /// Weakly held states, keyed by the hash of their compilation key and policy.
    slots: HashMap<[u8; 32], Arc<Mutex<Weak<ProfileGuidedOptimizationSingleProcessState>>>>,

    /// Slot count at or above which an insertion sweeps the expired slots. It is a power of two.
    sweep_threshold: usize,
}

/// Registry of the [`ProfileGuidedOptimizationAgreementState`]s of the programs that share one transport, which is a
/// [`DistributedRuntime`](crate::DistributedRuntime) or, for sessions without one, an artifact exchange object. The
/// registry keeps every state for as long as the transport lives, because the records of an agreement are written once
/// and a later handle of the same program must find what they decided.
#[derive(Default)]
pub(crate) struct ProfileGuidedOptimizationAgreementRegistry {
    /// Agreement states keyed by their agreement key.
    entries: Mutex<HashMap<[u8; 32], Arc<OnceLock<Arc<ProfileGuidedOptimizationAgreementState>>>>>,
}

impl ProfileGuidedOptimizationAgreementRegistry {
    /// Returns the registry of `exchange`, for a session that has no [`DistributedRuntime`](crate::DistributedRuntime)
    /// to hold one. The registries of such exchanges are kept in a table of this process that is keyed by the address
    /// of each exchange object, so two sessions agree through one registry only when they bind the same object. The
    /// table holds the exchanges weakly, and it drops the registries of the exchanges that were dropped whenever a
    /// new exchange registers.
    fn of_exchange(exchange: &Arc<dyn CompilationArtifactExchange>) -> Arc<Self> {
        type Entry = (Weak<dyn CompilationArtifactExchange>, Arc<ProfileGuidedOptimizationAgreementRegistry>);

        static REGISTRIES: LazyLock<Mutex<HashMap<usize, Entry>>> = LazyLock::new(|| Mutex::new(HashMap::new()));

        let address = Arc::as_ptr(exchange) as *const () as usize;
        let mut registries = REGISTRIES.lock().expect("profile-guided exchange registry mutex should not be poisoned");
        match registries.get(&address) {
            Some((registered, registry))
                if registered.upgrade().is_some_and(|registered| Arc::ptr_eq(&registered, exchange)) =>
            {
                // A dropped exchange can leave its address to a new one, so the entry must still hold this exchange.
                Arc::clone(registry)
            }
            _ => {
                registries.retain(|_, (registered, _)| registered.strong_count() > 0);
                let registry = Arc::new(Self::default());
                registries.insert(address, (Arc::downgrade(exchange), Arc::clone(&registry)));
                registry
            }
        }
    }

    /// Returns the state registered for `agreement_key`, registering the one that `initialize` creates when there is
    /// none. Concurrent calls for one key run `initialize` once.
    fn get_or_init(
        &self,
        agreement_key: [u8; 32],
        initialize: impl FnOnce() -> Arc<ProfileGuidedOptimizationAgreementState>,
    ) -> Arc<ProfileGuidedOptimizationAgreementState> {
        let slot = {
            let mut entries = self.entries.lock().expect("profile-guided registry mutex should not be poisoned");
            Arc::clone(entries.entry(agreement_key).or_insert_with(|| Arc::new(OnceLock::new())))
        };
        Arc::clone(slot.get_or_init(initialize))
    }
}

/// Profiling and recompilation handle of one compiled program over flat values, independent of structured
/// input and output parameter trees. It backs [`ExecutableFunction`](crate::ExecutableFunction)s returned
/// by [`CompiledFunction::profile_guided`](crate::CompiledFunction::profile_guided),
/// [`CompiledFunction`](crate::CompiledFunction)s whose options carry a policy, and
/// specializations of [`jit`](crate::jit) dispatchers configured with a policy.
///
/// [`CompilationDomain::execute`](ryft_core::CompilationDomain::execute) dispatches the active executable through the
/// invoking [`Session`] after validating ownership. The handle retains the session that created it and the exchange
/// that it bound at creation, which provide the caches, the client resources, and the transport of the agreement. No
/// session or runtime registry stores a handle, so retaining them forms no reference cycle. Callers own collective call
/// ordering across processes when a program spans several processes.
#[derive(Clone)]
pub(crate) struct ProfileGuidedProgram {
    /// State of this handle, which its clones share.
    state: Arc<ProfileGuidedProgramState>,
}

impl ProfileGuidedProgram {
    /// Creates a handle for `baseline` and its `lowered_program`, which joins the profiling or agreement state that
    /// `creation_session` already holds for the same program and `options`, or registers a new one. A new state of a
    /// program on one process restores a persisted profile and compiles with it right away. For a program that spans
    /// processes only the leader reads the persisted profile here, without compiling, so that all processes propose,
    /// compile, and switch together at call `0`. Sessions without a [`DistributedRuntime`](crate::DistributedRuntime)
    /// share an agreement state only when they bind the same exchange object, so exchange objects that were constructed
    /// independently keep separate states. Only one state of each process joins the agreement of a program, so a
    /// program that a process reaches through two such objects keeps its baseline unless its processes already
    /// committed to a candidate. A handle that cannot adopt the optimized executable that its shared state
    /// already holds keeps its baseline and reports the reason through [`Self::phase`].
    ///
    /// # Errors
    ///
    /// Returns an error when `lowered_program` spans processes that no exchange of `creation_session` covers, when the
    /// agreement that this handle joins was created with another `maximum_profile_attempts` or `agreement_timeout`, or
    /// when the compilation key or the persistent key of `lowered_program` cannot be derived.
    pub(crate) fn new(
        creation_session: Session,
        baseline: Arc<CompiledProgram>,
        lowered_program: LoweredProgram,
        options: ProfileGuidedOptimizationOptions,
    ) -> Result<Self, Error> {
        let mut processes =
            lowered_program.invocation().mesh().devices().iter().map(Device::process_index).collect::<Vec<_>>();
        processes.sort_unstable();
        processes.dedup();

        let spans_processes = processes.len() > 1;
        let cache = creation_session.compilation_cache();

        // The exchange of the distributed runtime comes first, so every process of a job with a runtime agrees through
        // the same transport whatever its compilation cache shares. The exchange of the cache serves sessions that
        // have no runtime.
        let exchange = if spans_processes {
            let selected = match creation_session.distributed_runtime() {
                Some(runtime) => Some(runtime.new_compilation_artifact_exchange()),
                None => cache.shared_artifact_exchange(),
            };
            if !selected.as_deref().is_some_and(|exchange| is_valid_profile_guided_exchange(exchange, &processes)) {
                return Err(Error::Compilation(CompilationError::InvalidOptions {
                    reason: "profile-guided optimization of a program that spans processes requires an artifact \
                             exchange of those processes, either through the distributed runtime of the session or in \
                             its compilation cache"
                        .to_string(),
                }));
            }
            selected
        } else {
            None
        };

        let profile_key = if spans_processes || cache.disk_cache().is_some() {
            let baseline_key = lowered_program.persistent_compilation_key()?;
            let mut key = Vec::with_capacity(
                PROFILE_KEY_PREFIX.len() + 3 * size_of::<u64>() + baseline_key.len() + 1 + size_of::<i64>(),
            );
            key.extend_from_slice(PROFILE_KEY_PREFIX);
            key.extend_from_slice(&(baseline_key.len() as u64).to_le_bytes());
            key.extend_from_slice(baseline_key.as_slice());
            key.extend_from_slice(&(options.profile_count as u64).to_le_bytes());
            key.push(options.aggregation_percentile);
            key.extend_from_slice(&options.profile_version.to_le_bytes());
            key.extend_from_slice(&(options.warmup_executions as u64).to_le_bytes());
            Some(key)
        } else {
            None
        };

        let optimized = OnceLock::new();
        let shared = if let Some(exchange) = &exchange {
            let profile_key = profile_key.unwrap();
            let agreement_key = compute_agreement_key(&profile_key, lowered_program.invocation().mesh());
            let leader = creation_session.artifact_exchange_leader(&lowered_program);
            let is_leader = exchange.process_index() == leader;
            let initialize = || {
                let agreement_state = Arc::new(ProfileGuidedOptimizationAgreementState::new(
                    leader,
                    &processes,
                    profile_key,
                    agreement_key,
                    options,
                ));
                if is_leader && let Some(disk_cache) = cache.disk_cache() {
                    match disk_cache.get_auxiliary(PROFILE_CACHE_NAMESPACE, &agreement_state.profile_key) {
                        Ok(Some(profile)) if !profile.is_empty() => {
                            agreement_state.record_restored_profile(profile);
                        }
                        Ok(Some(_)) => {
                            agreement_state.record_restoration_failure(
                                "invalid compilation options: feedback-directed optimization profile cannot be empty"
                                    .to_string(),
                            );
                        }
                        Ok(None) => {
                            agreement_state.statistics.profile_restoration_misses.fetch_add(1, Ordering::Relaxed);
                        }
                        Err(error) => {
                            agreement_state.record_restoration_failure(error.to_string());
                        }
                    }
                }
                agreement_state
            };
            let agreement_state = match creation_session.distributed_runtime() {
                Some(runtime) => {
                    runtime.profile_guided_optimization_agreements().get_or_init(agreement_key, initialize)
                }
                None => ProfileGuidedOptimizationAgreementRegistry::of_exchange(exchange)
                    .get_or_init(agreement_key, initialize),
            };
            agreement_state.validate_compatible_options(options)?;
            ProfileGuidedOptimizationState::MultiProcess(agreement_state)
        } else {
            let state_key = compute_single_process_state_key(&lowered_program.compilation_key()?, options);
            let single_process_state =
                creation_session.profile_guided_optimization_states().get_or_init(state_key, || {
                    let single_process_state =
                        Arc::new(ProfileGuidedOptimizationSingleProcessState::new(options, profile_key));
                    if let (Some(key), Some(disk_cache)) =
                        (single_process_state.profile_key.as_deref(), cache.disk_cache())
                    {
                        let restored = match disk_cache.get_auxiliary(PROFILE_CACHE_NAMESPACE, key) {
                            Ok(Some(profile)) => Some(
                                compile_replacement(
                                    &creation_session,
                                    &lowered_program,
                                    &baseline,
                                    options.profile_version,
                                    &profile,
                                )
                                .map_err(|error| error.to_string()),
                            ),
                            Ok(None) => None,
                            Err(error) => Some(Err(error.to_string())),
                        };

                        let statistics = &single_process_state.statistics;
                        match restored {
                            Some(Ok((shared_optimized, rebound))) => {
                                single_process_state.lifecycle().profile_restored(Some(shared_optimized));
                                statistics.profile_restoration_hits.fetch_add(1, Ordering::Relaxed);
                                statistics.executable_replacements.fetch_add(1, Ordering::Relaxed);
                                optimized.get_or_init(|| rebound);
                            }
                            Some(Err(reason)) => {
                                statistics.profile_restoration_failures.fetch_add(1, Ordering::Relaxed);
                                single_process_state.lifecycle().profile_restoration_failed(reason);
                            }
                            None => {
                                statistics.profile_restoration_misses.fetch_add(1, Ordering::Relaxed);
                            }
                        }
                    }
                    single_process_state
                });
            ProfileGuidedOptimizationState::SingleProcess(single_process_state)
        };

        let program = Self {
            state: Arc::new(ProfileGuidedProgramState {
                creation_session,
                exchange,
                lowered_program,
                baseline,
                optimized,
                replacement_failure: OnceLock::new(),
                pending_candidate: Mutex::new(None),
                shared,
            }),
        };

        // A handle that joins a state that another handle already optimized adopts the shared executable now,
        // so its first call takes the path that reads no lock.
        if let ProfileGuidedOptimizationState::SingleProcess(single_process_state) = &program.state.shared
            && let Some(shared_optimized) = single_process_state.active_optimized()
        {
            program.adopt_shared_optimized(shared_optimized);
        }

        Ok(program)
    }

    /// Returns the immutable profiling and aggregation policy of this program.
    #[inline]
    pub(crate) fn options(&self) -> ProfileGuidedOptimizationOptions {
        self.state.shared.options()
    }

    /// Returns a snapshot of the current [`ProfileGuidedOptimizationPhase`]. Handles that share one state report its
    /// phase, except that a handle which cannot adopt the optimized executable of that state reports
    /// [`ProfileGuidedOptimizationPhase::Failed`] with the reason.
    pub(crate) fn phase(&self) -> ProfileGuidedOptimizationPhase {
        match (self.state.shared.phase(), self.state.replacement_failure.get()) {
            (ProfileGuidedOptimizationPhase::Optimized { profiles_collected, profile_attempts }, Some(error)) => {
                ProfileGuidedOptimizationPhase::Failed {
                    profiles_collected,
                    profile_attempts,
                    reason: error.to_string(),
                }
            }
            (phase, _) => phase,
        }
    }

    /// Returns a snapshot of the [`ProfileGuidedOptimizationStatistics`], which takes no lock.
    #[inline]
    pub(crate) fn statistics(&self) -> ProfileGuidedOptimizationStatistics {
        self.state.shared.statistics().snapshot()
    }

    /// Executes the active program through `session` and returns its public outputs. The flat `inputs` start with the
    /// captures, as [`CompilationDomain::execute`](ryft_core::CompilationDomain::execute) specifies. A call that claims
    /// a profiling attempt executes the baseline under the profiler and, if it collects the last required profile,
    /// recompiles before returning. For a program that spans several processes, a checkpoint first agrees with the
    /// other processes on which executable to run. A call of a program that binds external references waits for the
    /// completion of its whole reference transaction on every path.
    ///
    /// # Errors
    ///
    /// Rejects reentrant dispatch from a managed callback and returns
    /// [`ExecutionError::ExecutableClientMismatch`](crate::ExecutionError::ExecutableClientMismatch) for a foreign client.
    /// Both checks precede any profiling or cross-process agreement. Execution errors propagate to the caller.
    /// A process that cannot read a pending collective decision or recover a committed profile returns an error
    /// before execution and retries on its next call unless local replacement compilation failed
    /// deterministically. A call of a program that spans several processes which passes its checkpoint and then fails
    /// before PJRT accepts its submission (e.g., on inputs that the program rejects) stops the agreement, so all
    /// processes keep their baseline executable. A call that fails after that (e.g., while its outputs are
    /// reconstructed) does not. Profiling, aggregation, recompilation, and other agreement failures are
    /// recorded in [`Self::phase`] and [`Self::statistics`].
    pub(crate) fn execute(&self, session: &Session, inputs: Vec<Value>) -> Result<Vec<Value>, Error> {
        validate_effect_dispatch()?;
        session.validate_program_owner(&self.state.baseline)?;

        // No output reports what a call does to the references that it binds, so such a call always waits for the
        // completion of its whole reference transaction. Any other call returns outputs that may still be pending.
        let binds_references = self.state.baseline.requires_stateful_call();
        let (dispatch, executable, call) = self.claim_execution_dispatch(true)?;
        let (unprofiled, submitted) = (None::<fn(&Session) -> Option<()>>, || call.submitted());
        match dispatch {
            ProfileGuidedProgramDispatch::WarmupBaseline => {
                let mut attempt_guard = ProfileAttemptGuard::warmup(self);
                let outputs = if binds_references {
                    session.execute_async_with_profiler(&executable, inputs, unprofiled, submitted).0.r#await()?
                } else {
                    let (execution, _) =
                        session.execute_without_references_with_profiler(&executable, inputs, unprofiled, submitted);
                    let execution = execution?;
                    execution.fence().block_until_ready()?;
                    execution.into_output()
                };
                attempt_guard.warmup_succeeded();
                Ok(outputs)
            }
            ProfileGuidedProgramDispatch::ProfiledBaseline if binds_references => {
                let mut attempt_guard = ProfileAttemptGuard::profile(self);
                let (execution, profiler) = session.execute_async_with_profiler(
                    &executable,
                    inputs,
                    Some(|session: &Session| self.start_profiler(session, &mut attempt_guard)),
                    submitted,
                );
                let Some(profiler) = profiler else {
                    return execution.r#await();
                };

                match execution.r#await() {
                    Ok(outputs) => {
                        self.finish_profile_collection(&mut attempt_guard, profiler);
                        Ok(outputs)
                    }
                    Err(error) => {
                        attempt_guard.stop_after_failure(profiler, &error);
                        Err(error)
                    }
                }
            }
            ProfileGuidedProgramDispatch::ProfiledBaseline => {
                self.execute_with_profiling(session, &executable, inputs, &call)
            }
            ProfileGuidedProgramDispatch::Baseline | ProfileGuidedProgramDispatch::Optimized if binds_references => {
                session.execute_async_with_profiler(&executable, inputs, unprofiled, submitted).0.r#await()
            }
            ProfileGuidedProgramDispatch::Baseline | ProfileGuidedProgramDispatch::Optimized => {
                let (execution, _) =
                    session.execute_without_references_with_profiler(&executable, inputs, unprofiled, submitted);
                let execution = execution?;
                wait_for_unobservable_execution(&executable, &execution)?;
                Ok(execution.into_output())
            }
        }
    }

    /// Submits the active executable through `session` and returns its public outputs together with the completion of
    /// the whole call, without blocking for device completion and without claiming a warmup or a profiling attempt.
    /// The flat `inputs` start with the captures, as in [`Self::execute`]. A program that spans several processes
    /// still runs its checkpoint, so all processes select the same executable.
    pub(crate) fn execute_async(&self, session: &Session, inputs: Vec<Value>) -> Execution<Vec<Value>, Error> {
        if let Err(error) = validate_effect_dispatch() {
            return Execution::ready(Err(error));
        }

        if let Err(error) = session.validate_program_owner(&self.state.baseline) {
            return Execution::ready(Err(error));
        }

        let (executable, call) = match self.claim_execution_dispatch(false) {
            Ok((_, executable, call)) => (executable, call),
            Err(error) => return Execution::ready(Err(error)),
        };

        let (unprofiled, submitted) = (None::<fn(&Session) -> Option<()>>, || call.submitted());

        session.execute_async_with_profiler(&executable, inputs, unprofiled, submitted).0
    }

    /// Claims the dispatch and the executable of one call. While the agreement of a program that spans processes is
    /// unsettled, its checkpoint and this claim run under one lock, so concurrent calls of this process take their
    /// checkpoints in the order in which they claim. Such an agreement also counts the call as unsubmitted until the
    /// returned [`ProfileGuidedProgramCall`] reports that PJRT accepted its submission, which the caller does right
    /// when that happens. A settled agreement takes no lock and counts no call.
    fn claim_execution_dispatch(
        &self,
        allow_profiling: bool,
    ) -> Result<(ProfileGuidedProgramDispatch, Arc<CompiledProgram>, ProfileGuidedProgramCall<'_>), Error> {
        let statistics = self.state.shared.statistics();
        statistics.executions.fetch_add(1, Ordering::Relaxed);

        let uncounted = |(dispatch, executable)| (dispatch, executable, ProfileGuidedProgramCall::default());

        match &self.state.shared {
            ProfileGuidedOptimizationState::SingleProcess(single_process_state) => {
                if let Some(optimized) = self.state.optimized.get() {
                    statistics.optimized_executions.fetch_add(1, Ordering::Relaxed);
                    return Ok(uncounted((ProfileGuidedProgramDispatch::Optimized, Arc::clone(optimized))));
                }

                // Only a synchronous call repeats a recompilation that failed transiently, so asynchronous
                // submissions never wait for the compiler.
                if allow_profiling {
                    let pending = single_process_state.lifecycle().pending_aggregated_profile.take();
                    if let Some(profile) = pending {
                        self.recompile_single_process(single_process_state, profile);
                    }
                }

                let (dispatch, shared_optimized) = {
                    let mut lifecycle = single_process_state.lifecycle();
                    if allow_profiling {
                        lifecycle.claim_dispatch(single_process_state.options)
                    } else {
                        lifecycle.claim_unprofiled_dispatch()
                    }
                };

                let optimized = match dispatch {
                    ProfileGuidedProgramDispatch::Optimized => self.adopt_shared_optimized(shared_optimized.unwrap()),
                    ProfileGuidedProgramDispatch::WarmupBaseline
                    | ProfileGuidedProgramDispatch::ProfiledBaseline
                    | ProfileGuidedProgramDispatch::Baseline => None,
                };
                match optimized {
                    Some(optimized) => {
                        statistics.optimized_executions.fetch_add(1, Ordering::Relaxed);
                        Ok(uncounted((ProfileGuidedProgramDispatch::Optimized, optimized)))
                    }
                    None => {
                        // A handle that cannot adopt the shared optimized executable keeps executing its baseline.
                        let dispatch = match dispatch {
                            ProfileGuidedProgramDispatch::Optimized => ProfileGuidedProgramDispatch::Baseline,
                            dispatch => dispatch,
                        };
                        statistics.baseline_executions.fetch_add(1, Ordering::Relaxed);
                        Ok(uncounted((dispatch, Arc::clone(&self.state.baseline))))
                    }
                }
            }
            ProfileGuidedOptimizationState::MultiProcess(agreement_state) => {
                if agreement_state.is_settled() {
                    return self.claim_settled_agreement_dispatch(agreement_state).map(uncounted);
                }

                let mut next_call =
                    agreement_state.checkpoint.lock().expect("profile-guided checkpoint mutex should not be poisoned");

                if !agreement_state.is_settled() {
                    self.advance_agreement(agreement_state, &mut next_call)?;
                }

                if agreement_state.is_settled() {
                    drop(next_call);
                    return self.claim_settled_agreement_dispatch(agreement_state).map(uncounted);
                }

                let dispatch = {
                    let mut lifecycle = agreement_state.lifecycle();
                    let dispatch = if allow_profiling {
                        lifecycle.local.claim_dispatch(agreement_state.options).0
                    } else {
                        lifecycle.local.claim_unprofiled_dispatch().0
                    };

                    // A call that finds a warmup or a capture in flight says nothing about whether this process
                    // can still profile, however long that attempt takes, so only the calls between attempts count.
                    if dispatch == ProfileGuidedProgramDispatch::Baseline
                        && !lifecycle.local.warmup_in_flight
                        && matches!(
                            lifecycle.local.phase,
                            ProfileGuidedOptimizationPhase::Profiling { profile_in_flight: false, .. },
                        )
                    {
                        lifecycle.unclaimed_calls += 1;
                    }

                    // The checkpoint lock is still held, so the checkpoint of a later call already counts this one.
                    lifecycle.unsubmitted_calls += 1;
                    dispatch
                };

                statistics.baseline_executions.fetch_add(1, Ordering::Relaxed);
                let call = ProfileGuidedProgramCall { unsubmitted_in: Cell::new(Some(agreement_state.as_ref())) };
                Ok((dispatch, Arc::clone(&self.state.baseline), call))
            }
        }
    }

    /// Returns the optimized executable of this handle, which is `shared_optimized` rebound to the lowering of this
    /// handle and validated against its baseline. Returns [`None`] when that validation fails. The failure is recorded
    /// once, so later calls neither repeat the validation nor leave the baseline.
    fn adopt_shared_optimized(&self, shared_optimized: Arc<CompiledProgram>) -> Option<Arc<CompiledProgram>> {
        if let Some(optimized) = self.state.optimized.get() {
            return Some(Arc::clone(optimized));
        }

        if self.state.replacement_failure.get().is_some() {
            return None;
        }

        match validate_rebound_replacement(
            &self.state.creation_session,
            &self.state.lowered_program,
            &self.state.baseline,
            shared_optimized,
        ) {
            Ok(rebound) => Some(Arc::clone(self.state.optimized.get_or_init(|| rebound))),
            Err(error) => {
                self.state.replacement_failure.get_or_init(|| error);
                None
            }
        }
    }

    /// Claims the dispatch of one call on a settled agreement, which takes no checkpoint lock. A handle that has not
    /// installed the committed executable yet recovers it first.
    fn claim_settled_agreement_dispatch(
        &self,
        agreement_state: &ProfileGuidedOptimizationAgreementState,
    ) -> Result<(ProfileGuidedProgramDispatch, Arc<CompiledProgram>), Error> {
        if let Some(optimized) = self.state.optimized.get() {
            agreement_state.statistics.optimized_executions.fetch_add(1, Ordering::Relaxed);
            return Ok((ProfileGuidedProgramDispatch::Optimized, Arc::clone(optimized)));
        }

        if let Some(suffix) = agreement_state.committed_record_suffix() {
            let optimized = self.recover_committed_program(agreement_state, &suffix)?;
            agreement_state.statistics.optimized_executions.fetch_add(1, Ordering::Relaxed);
            return Ok((ProfileGuidedProgramDispatch::Optimized, optimized));
        }

        agreement_state.statistics.baseline_executions.fetch_add(1, Ordering::Relaxed);

        Ok((ProfileGuidedProgramDispatch::Baseline, Arc::clone(&self.state.baseline)))
    }

    /// Installs the executable of the candidate that the processes committed to, which the record under
    /// `committed_record_suffix` holds, for a handle that did not compile it during the agreement. The other processes
    /// already execute the optimized executable, so this handle never falls back to its baseline. A transient failure
    /// to read the record fails the call, and the next call tries again, as it does after a compilation failure that
    /// may be transient, however many calls that takes, because the executable can still become available. A record
    /// that is not a candidate or that can never be read, any other compilation failure, and a replacement that the
    /// baseline rejects are recorded once, and every later call of this handle fails with that error without
    /// compiling again.
    fn recover_committed_program(
        &self,
        agreement_state: &ProfileGuidedOptimizationAgreementState,
        committed_record_suffix: &str,
    ) -> Result<Arc<CompiledProgram>, Error> {
        if let Some(optimized) = self.state.optimized.get() {
            return Ok(Arc::clone(optimized));
        }

        if let Some(error) = self.state.replacement_failure.get() {
            return Err(error.clone());
        }

        let agreement = self.agreement().unwrap();
        let profile = match agreement.receive(committed_record_suffix, agreement.timeout) {
            Ok(Some(ProfileGuidedOptimizationRecord::Candidate { profile })) => profile,
            Ok(Some(_)) => {
                let error = Error::Compilation(CompilationError::IncompatibleExecutable {
                    reason: format!(
                        "committed profile-guided optimization record `{committed_record_suffix}` is not a candidate",
                    ),
                });
                return Err(self.state.replacement_failure.get_or_init(|| error).clone());
            }
            Ok(None) => {
                return Err(ProgramError::InvalidArgument {
                    message: format!(
                        "profile-guided optimization executed nothing, because committed candidate record \
                         `{}` could not be read within {:?}",
                        committed_record_suffix, agreement.timeout,
                    ),
                }
                .into());
            }
            Err(error) if !error.is_transient() => {
                let permanent = Error::Compilation(CompilationError::IncompatibleExecutable {
                    reason: format!(
                        "committed profile-guided optimization record `{committed_record_suffix}` cannot be read: \
                         {error}",
                    ),
                });
                return Err(self.state.replacement_failure.get_or_init(|| permanent).clone());
            }
            Err(_) => {
                return Err(ProgramError::InvalidArgument {
                    message: format!(
                        "profile-guided optimization executed nothing, because reading committed candidate record \
                         `{committed_record_suffix}` failed transiently",
                    ),
                }
                .into());
            }
        };

        let cached_candidate = self
            .pending_candidate()
            .take()
            .filter(|(cached_suffix, cached_profile, _)| {
                cached_suffix == committed_record_suffix && cached_profile == &profile
            })
            .map(|(_, _, rebound)| rebound);

        let rebound = match cached_candidate {
            Some(rebound) => rebound,
            None => {
                agreement_state.statistics.recompilations.fetch_add(1, Ordering::Relaxed);
                match self.compile_with_profile(&profile) {
                    Ok(rebound) => rebound,
                    Err(error) => {
                        self.record_replacement_failure(&error);
                        return Err(error);
                    }
                }
            }
        };

        Ok(Arc::clone(self.state.optimized.get_or_init(|| rebound)))
    }

    /// Runs the checkpoint of the call `*next_call` of an unsettled agreement, whose `checkpoint` lock the caller
    /// holds, and advances `*next_call` once that call may dispatch. An error leaves `*next_call` in place, so the
    /// next call repeats the step that failed.
    ///
    /// The records of an agreement can be ahead of this state. Handles of one program that use different exchange
    /// objects over one transport share the records but not the state, and a session without a runtime that recreates
    /// its exchange object attaches a new state to records that outlive the one that wrote them. Every call therefore
    /// first follows a terminal decision that the records already hold, which settles the agreement right away. That
    /// includes a call that repeats a step of the initial record, because the processes may have decided since that
    /// step failed. The processes commit only after every one of them voted at the call of the proposal, so processes
    /// that call their handles in the same order find the decision at the same call. At every call, a vote of this
    /// process on a runtime proposal also makes its decision pending, because the leader can still count that vote and
    /// commit, so this process resolves the decision before it can dispatch its baseline. An agreement admits one
    /// state per process, so a state that the initial record leaves unsettled joins the agreement before call `0`
    /// dispatches, and a second state of a process resolves a terminal decision instead, as
    /// [`Self::join_agreement`] describes.
    fn advance_agreement(
        &self,
        agreement_state: &ProfileGuidedOptimizationAgreementState,
        next_call: &mut usize,
    ) -> Result<(), Error> {
        let agreement = self.agreement().unwrap();
        let process = agreement.exchange.process_index();

        // A pending runtime decision is resolved against the same record below, where a leader that commits also
        // persists the profile, so only that step skips these lookups. A vote that the records hold for this process
        // may come from another handle of the program, whatever call or pending step this handle is at.
        let pending = agreement_state.lifecycle().pending_record.clone();
        if !matches!(pending, Some(ProfileGuidedOptimizationPendingRecord::RuntimeDecision { .. })) {
            let decision = agreement
                .receive("/decision", Duration::ZERO)
                .and_then(|decision| decision.map(ProfileGuidedOptimizationRecord::into_decision).transpose())
                .map_err(|error| ProgramError::InvalidArgument {
                    message: format!("{UNREADABLE_DECISION_MESSAGE}: {error}"),
                })?;
            if let Some(decision) = decision {
                match decision {
                    Ok(committed_suffix) => agreement_state.commit(committed_suffix),
                    Err(reason) => {
                        self.pending_candidate().take();
                        agreement_state.abort(reason);
                    }
                }
                *next_call += 1;
                return Ok(());
            }

            if !agreement.is_leader() {
                let vote = agreement.receive(&format!("/vote/{process}"), Duration::ZERO).map_err(|error| {
                    ProgramError::InvalidArgument { message: format!("{UNREADABLE_DECISION_MESSAGE}: {error}") }
                })?;
                if vote.is_some() {
                    agreement_state.lifecycle().pending_record =
                        Some(ProfileGuidedOptimizationPendingRecord::RuntimeDecision { decision: None });
                }
            }
        }

        // An initial record that cannot be had is answered with an abort, which the processes that do read the initial
        // record then follow. The abort stays pending while it cannot be published and read back.
        let publish_initial_abort = |reason: String| {
            agreement.publish("/init", &ProfileGuidedOptimizationRecord::Abort { reason }).map_err(|error| {
                agreement_state.lifecycle().pending_record =
                    Some(ProfileGuidedOptimizationPendingRecord::InitialRecord);
                ProgramError::InvalidArgument { message: format!("{UNREADABLE_DECISION_MESSAGE}: {error}") }
            })
        };

        let pending = agreement_state.lifecycle().pending_record.clone();
        match pending {
            Some(ProfileGuidedOptimizationPendingRecord::InitialRecord) => {
                let winning = publish_initial_abort(format!(
                    "process {} published no initial record within {:?}",
                    agreement.leader, agreement.timeout,
                ))?;
                agreement_state.lifecycle().pending_record = None;
                return self.handle_initial_record(agreement_state, &agreement, winning, false, next_call);
            }
            Some(ProfileGuidedOptimizationPendingRecord::InitialDecision { decision }) => {
                match agreement.resolve_decision("/init/decision", decision)? {
                    Ok(committed_suffix) => agreement_state.commit(committed_suffix),
                    Err(reason) => {
                        self.pending_candidate().take();
                        agreement_state.fall_back_from_initial_abort(reason, agreement.is_leader());
                        return self.join_agreement(agreement_state, &agreement, next_call);
                    }
                }
                *next_call += 1;
                return Ok(());
            }
            Some(ProfileGuidedOptimizationPendingRecord::RuntimeDecision { decision }) => {
                return self.resolve_runtime_decision(agreement_state, &agreement, decision, next_call);
            }
            Some(ProfileGuidedOptimizationPendingRecord::Join) => {
                return self.join_agreement(agreement_state, &agreement, next_call);
            }
            None => {}
        }

        let call = *next_call;
        if call == 0 {
            let (winning, own_restoration) = if agreement.is_leader() {
                let record = match agreement_state.lifecycle().restored_profile.take() {
                    Some(profile) => ProfileGuidedOptimizationRecord::Candidate { profile },
                    None => ProfileGuidedOptimizationRecord::Continue,
                };
                let winning = match agreement.publish("/init", &record) {
                    Ok(winning) => winning,
                    Err(error) => publish_initial_abort(format!("publishing the initial record failed: {error}"))?,
                };
                let own_restoration =
                    matches!(record, ProfileGuidedOptimizationRecord::Candidate { .. }) && winning == record;
                (winning, own_restoration)
            } else {
                let winning = match agreement.receive("/init", agreement.timeout) {
                    Ok(Some(record)) => record,
                    Ok(None) => publish_initial_abort(format!(
                        "process {} published no initial record within {:?}",
                        agreement.leader, agreement.timeout,
                    ))?,
                    Err(error) => publish_initial_abort(format!("receiving the initial record failed: {error}"))?,
                };
                (winning, false)
            };
            return self.handle_initial_record(agreement_state, &agreement, winning, own_restoration, next_call);
        }

        let options = agreement_state.options;
        if call < options.warmup_executions.saturating_add(options.profile_count) {
            *next_call += 1;
            return Ok(());
        }

        // A process whose synchronous calls are serialized claims a warmup or a profiling attempt with every call until
        // its profiling resolves, and an attempt is deferred at most `MAXIMUM_CONSECUTIVE_PROFILE_DEFERRALS` times
        // before it resolves. A process that let as many calls pass without a claim as such a caller needs to resolve
        // its profiling, while no attempt was in flight, executes asynchronously, and it stops the agreement so that
        // the processes do not exchange records at every later call. A call whose execution fails after its submission
        // still claims, so it does not count toward this bound, and a call that submits nothing stops the agreement on
        // its own below. Calls that pass while an attempt is in flight do not count, so a slow capture can finish. The
        // bound applies only while this process still needs a profile, so a process whose profiling completed
        // contributes it however many calls passed.
        let maximum_unclaimed_calls = options
            .warmup_executions
            .saturating_add(options.maximum_profile_attempts.saturating_mul(MAXIMUM_CONSECUTIVE_PROFILE_DEFERRALS + 1));

        // The processes exchange the records of this call under the number of checkpoints that each of them passed, and
        // those numbers name the same call on all of them only while every process submits the calls that pass its
        // checkpoint, in that order. A process with an earlier call that PJRT has not accepted cannot tell whether that
        // call will be submitted. The call may have failed before its submission, or it may still prepare it on
        // another thread and fail later, and it may have failed before the checkpoint of another process. Such a
        // process therefore stops the agreement here, before a vote of it could commit the processes at different
        // calls.
        let suffix = format!("/proposal/{call}");
        let (contribution, failure) = {
            let lifecycle = agreement_state.lifecycle();
            let failure = match &lifecycle.local.phase {
                _ if lifecycle.unsubmitted_calls > 0 => Some(format!(
                    "{} earlier call(s) passed their checkpoint and were not submitted before the checkpoint of call \
                     {call}",
                    lifecycle.unsubmitted_calls,
                )),
                ProfileGuidedOptimizationPhase::Failed { reason, .. } => Some(reason.clone()),
                ProfileGuidedOptimizationPhase::Profiling { .. }
                    if lifecycle.unclaimed_calls >= maximum_unclaimed_calls =>
                {
                    Some(format!(
                        "profiling did not complete, because {} call(s) claimed no profiling attempt",
                        lifecycle.unclaimed_calls,
                    ))
                }
                _ => None,
            };
            (lifecycle.contribution.clone(), failure)
        };

        let proposal = if agreement.is_leader() {
            let proposal = match failure {
                Some(reason) => ProfileGuidedOptimizationRecord::Abort { reason },
                None => agreement.collect_contributions(call, contribution.as_deref(), options.aggregation_percentile),
            };
            agreement
                .publish(&suffix, &proposal)
                .map_err(|error| format!("publishing the proposal for call {call} failed: {error}"))
        } else {
            let contribution = match (failure, contribution) {
                (Some(reason), _) => ProfileGuidedOptimizationRecord::Abort { reason },
                (None, Some(profile)) => ProfileGuidedOptimizationRecord::Candidate { profile },
                (None, None) => ProfileGuidedOptimizationRecord::Continue,
            };

            // The record that the exchange holds is the contribution of this process, which another handle of the
            // program may have published first. Only an abort that the exchange holds stops the agreement, and the
            // processes may already have decided, so this process follows their decision instead of its own abort.
            match agreement.publish(&format!("/profile/{call}/{process}"), &contribution) {
                Ok(ProfileGuidedOptimizationRecord::Abort { reason }) => {
                    let decision = ProfileGuidedOptimizationRecord::Abort {
                        reason: format!("process {process} stopped: {reason}"),
                    };
                    return self.resolve_runtime_decision(agreement_state, &agreement, Some(decision), next_call);
                }
                Ok(_) => {
                    let timeout = agreement.timeout.saturating_mul(2);
                    match agreement.receive(&suffix, timeout) {
                        Ok(Some(proposal)) => Ok(proposal),
                        Ok(None) => Err(format!(
                            "process {} published no proposal for call {} within {:?}",
                            agreement.leader, call, timeout,
                        )),
                        Err(error) => Err(format!("receiving the proposal for call {call} failed: {error}")),
                    }
                }
                Err(error) => Err(format!("publishing the profile for call {call} failed: {error}")),
            }
        };

        // A proposal that stops the agreement is also published as the decision, so that a process which missed the
        // proposal does not wait for one. This process then follows the decision that the records hold, which is a
        // commit when the processes had already committed to a candidate.
        let reason = match proposal {
            Ok(ProfileGuidedOptimizationRecord::Continue) => {
                *next_call += 1;
                return Ok(());
            }
            Ok(ProfileGuidedOptimizationRecord::Candidate { profile }) => {
                return self.compile_vote_and_decide(
                    agreement_state,
                    &agreement,
                    profile,
                    Some(call),
                    false,
                    next_call,
                );
            }
            Ok(ProfileGuidedOptimizationRecord::Commit | ProfileGuidedOptimizationRecord::CommitCandidate { .. }) => {
                format!("the proposal for call {call} is a commit, which only votes and decisions can be")
            }
            Ok(ProfileGuidedOptimizationRecord::Abort { reason }) | Err(reason) => reason,
        };
        let decision = ProfileGuidedOptimizationRecord::Abort { reason };
        self.resolve_runtime_decision(agreement_state, &agreement, Some(decision), next_call)
    }

    /// Resolves the decision of the processes on a runtime proposal and settles the agreement on it, which lets the
    /// call `*next_call` dispatch. `decision` is the decision that this process proposes, or [`None`] when it waits
    /// to read the one of the leader. The agreement follows the decision that the records hold, whatever this process
    /// proposes, and a leader that finds a commit persists the committed profile. The decision stays pending while it
    /// can be neither published nor read, so the next call resolves it again before it dispatches.
    fn resolve_runtime_decision(
        &self,
        agreement_state: &ProfileGuidedOptimizationAgreementState,
        agreement: &ProfileGuidedOptimizationAgreement<'_>,
        decision: Option<ProfileGuidedOptimizationRecord>,
        next_call: &mut usize,
    ) -> Result<(), Error> {
        agreement_state.lifecycle().pending_record =
            Some(ProfileGuidedOptimizationPendingRecord::RuntimeDecision { decision: decision.clone() });
        match agreement.resolve_decision("/decision", decision)? {
            Ok(committed_suffix) => {
                if agreement.is_leader() {
                    let cached_profile = self
                        .pending_candidate()
                        .as_ref()
                        .filter(|(cached_suffix, _, _)| cached_suffix == &committed_suffix)
                        .map(|(_, profile, _)| profile.clone());
                    let profile =
                        cached_profile.or_else(|| match agreement.receive(&committed_suffix, agreement.timeout) {
                            Ok(Some(ProfileGuidedOptimizationRecord::Candidate { profile })) => Some(profile),
                            _ => None,
                        });
                    if let Some(profile) = profile {
                        self.persist_profile(&profile);
                    }
                }
                agreement_state.commit(committed_suffix);
            }
            Err(reason) => {
                self.pending_candidate().take();
                agreement_state.abort(reason);
            }
        }
        *next_call += 1;
        Ok(())
    }

    /// Joins the agreement with the state of this handle after its initial record left it unsettled, which lets call
    /// `0` dispatch its baseline. The processes exchange the records of a runtime proposal under the call index of
    /// their states, so the states of an agreement must count the same calls. A state that starts while another state
    /// of its process already joined (e.g., after a session recreated its exchange object) starts at call `0`, while
    /// the states of the other processes may be deciding a proposal that the other state of this process votes on.
    /// Such a state therefore does not join. It proposes an abort as the decision instead and follows the decision
    /// that the records hold, which is a commit when the processes had already committed to a candidate. The join
    /// stays pending while its record can be neither published nor read, so the next call joins again before it
    /// dispatches.
    fn join_agreement(
        &self,
        agreement_state: &ProfileGuidedOptimizationAgreementState,
        agreement: &ProfileGuidedOptimizationAgreement<'_>,
        next_call: &mut usize,
    ) -> Result<(), Error> {
        agreement_state.lifecycle().pending_record = Some(ProfileGuidedOptimizationPendingRecord::Join);

        if agreement.join(&agreement_state.identity).map_err(|error| ProgramError::InvalidArgument {
            message: format!("{UNREADABLE_DECISION_MESSAGE}: {error}"),
        })? {
            agreement_state.lifecycle().pending_record = None;
            *next_call += 1;
            return Ok(());
        }

        let process = agreement.exchange.process_index();

        let decision = ProfileGuidedOptimizationRecord::Abort {
            reason: format!("process {process} joined the agreement with a second state"),
        };

        self.resolve_runtime_decision(agreement_state, agreement, Some(decision), next_call)
    }

    /// Follows the initial `record` that won at call `0`. `own_restoration` says that the record is the persisted
    /// profile that this process restored and proposed.
    fn handle_initial_record(
        &self,
        agreement_state: &ProfileGuidedOptimizationAgreementState,
        agreement: &ProfileGuidedOptimizationAgreement<'_>,
        record: ProfileGuidedOptimizationRecord,
        own_restoration: bool,
        next_call: &mut usize,
    ) -> Result<(), Error> {
        match record {
            ProfileGuidedOptimizationRecord::Continue => {
                agreement_state.lifecycle().ensure_profiling();
                return self.join_agreement(agreement_state, agreement, next_call);
            }
            ProfileGuidedOptimizationRecord::Candidate { profile } => {
                return self.compile_vote_and_decide(
                    agreement_state,
                    agreement,
                    profile,
                    None,
                    own_restoration,
                    next_call,
                );
            }
            ProfileGuidedOptimizationRecord::Commit | ProfileGuidedOptimizationRecord::CommitCandidate { .. } => {
                agreement_state
                    .abort("the initial record is a commit, which only votes and decisions can be".to_string());
            }
            ProfileGuidedOptimizationRecord::Abort { reason } => agreement_state.abort(reason),
        }
        *next_call += 1;
        Ok(())
    }

    /// Compiles the candidate `profile` that the leader proposed, votes on it, and resolves the decision of the
    /// processes. `proposal_call` is the call of a runtime proposal, or [`None`] for the candidate of the initial
    /// record. A runtime proposal that the processes reject stops the agreement, while a rejected initial candidate
    /// falls back to profiling. `own_restoration` says that the candidate is the persisted profile that this process
    /// restored, whose compilation the statistics count as a restoration.
    fn compile_vote_and_decide(
        &self,
        agreement_state: &ProfileGuidedOptimizationAgreementState,
        agreement: &ProfileGuidedOptimizationAgreement<'_>,
        profile: Vec<u8>,
        proposal_call: Option<usize>,
        own_restoration: bool,
        next_call: &mut usize,
    ) -> Result<(), Error> {
        let (candidate_suffix, vote_prefix, decision_suffix) = match proposal_call {
            Some(call) => (format!("/proposal/{call}"), "/vote", "/decision"),
            None => ("/init".to_string(), "/init/vote", "/init/decision"),
        };

        agreement_state.lifecycle().enter_compiling();

        if !own_restoration {
            agreement_state.statistics.recompilations.fetch_add(1, Ordering::Relaxed);
        }

        let compiled = self.compile_with_profile(&profile);

        let decision = if agreement.is_leader() {
            let votes = match &compiled {
                Ok(_) => agreement.collect_votes(vote_prefix),
                Err(error) => Err(format!("compiling the proposed candidate failed: {error}")),
            };
            Some(match votes {
                Ok(()) => ProfileGuidedOptimizationRecord::CommitCandidate { suffix: candidate_suffix.clone() },
                Err(reason) => ProfileGuidedOptimizationRecord::Abort { reason },
            })
        } else {
            let process = agreement.exchange.process_index();
            let vote = match &compiled {
                Ok(_) => ProfileGuidedOptimizationRecord::Commit,
                Err(error) => ProfileGuidedOptimizationRecord::Abort {
                    reason: format!("compiling the proposed candidate failed: {error}"),
                },
            };
            let rejection = match (agreement.publish(&format!("{vote_prefix}/{process}"), &vote), &compiled) {
                (Ok(ProfileGuidedOptimizationRecord::Commit), _) => None,
                (Ok(ProfileGuidedOptimizationRecord::Abort { reason }), _) => Some(reason),
                (Ok(_), _) => Some(format!("the vote of process {process} is neither a commit nor an abort")),
                (Err(_), Ok(_)) => None,
                (Err(_), Err(error)) => Some(format!("compiling the proposed candidate failed: {error}")),
            };

            // A follower that rejects the candidate proposes an abort as the decision, so that the other processes
            // do not wait for its vote. It then follows the decision that the records hold like every other process,
            // which is a commit when the processes had already committed to the candidate.
            rejection.map(|reason| ProfileGuidedOptimizationRecord::Abort { reason })
        };

        // The candidate and the decision that this process proposes stay with the state until the decision is resolved,
        // so a call that cannot publish or read the decision is repeated without compiling or deciding again.
        if let Ok(rebound) = &compiled {
            *self.pending_candidate() = Some((candidate_suffix.clone(), profile.clone(), Arc::clone(rebound)));
        }

        agreement_state.lifecycle().pending_record = Some(match proposal_call {
            Some(_) => ProfileGuidedOptimizationPendingRecord::RuntimeDecision { decision: decision.clone() },
            None => ProfileGuidedOptimizationPendingRecord::InitialDecision { decision: decision.clone() },
        });

        match agreement.resolve_decision(decision_suffix, decision)? {
            Ok(committed_suffix) => {
                self.pending_candidate().take();
                let committed_candidate = committed_suffix == candidate_suffix;
                agreement_state.commit(committed_suffix);
                if committed_candidate {
                    if proposal_call.is_some() && agreement.is_leader() {
                        self.persist_profile(&profile);
                    }

                    match compiled {
                        Ok(rebound) => {
                            self.state.optimized.get_or_init(|| rebound);
                        }
                        Err(error) => {
                            self.record_replacement_failure(&error);
                            *next_call += 1;
                            return Err(error);
                        }
                    }
                }
            }
            Err(reason) => {
                self.pending_candidate().take();
                match proposal_call {
                    Some(_) => agreement_state.abort(reason),
                    None => {
                        agreement_state.fall_back_from_initial_abort(reason, agreement.is_leader());
                        return self.join_agreement(agreement_state, agreement, next_call);
                    }
                }
            }
        }

        *next_call += 1;

        Ok(())
    }

    /// Executes the baseline `executable` through `session` under the profiler after local inputs are ready and records
    /// the resulting profile. `call` is the call that claimed the profiling attempt, whose submission this function
    /// reports. Note that PJRT's [`Profiler`] captures device-wide [`XSpace`](ryft_pjrt::protos::XSpace) planes on a
    /// best-effort basis. Only one profiler session is active in a process at a time, so an attempt that finds another
    /// session active is deferred, up to [`MAXIMUM_CONSECUTIVE_PROFILE_DEFERRALS`] times in a row. Launches of other
    /// threads or sessions on the same devices are not filtered out of the trace.
    fn execute_with_profiling(
        &self,
        session: &Session,
        executable: &CompiledProgram,
        inputs: Vec<Value>,
        call: &ProfileGuidedProgramCall<'_>,
    ) -> Result<Vec<Value>, Error> {
        let mut attempt_guard = ProfileAttemptGuard::profile(self);
        let (execution, profiler) = session.execute_without_references_with_profiler(
            executable,
            inputs,
            Some(|session: &Session| self.start_profiler(session, &mut attempt_guard)),
            || call.submitted(),
        );

        let execution = match (execution, profiler) {
            (Ok(execution), Some(profiler)) => {
                return match execution.block_until_ready() {
                    Ok(outputs) => {
                        self.finish_profile_collection(&mut attempt_guard, profiler);
                        Ok(outputs)
                    }
                    Err(error) => {
                        attempt_guard.stop_after_failure(profiler, &error);
                        Err(error.into())
                    }
                };
            }
            (Ok(execution), None) => execution,
            (Err(error), profiler) => {
                if let Some(profiler) = profiler {
                    attempt_guard.stop_after_failure(profiler, &error);
                }
                return Err(error);
            }
        };

        wait_for_unobservable_execution(executable, &execution)?;
        Ok(execution.into_output())
    }

    /// Creates and starts a [`Profiler`] right before the submission to PJRT. A profiler that cannot start resolves
    /// `attempt_guard`, as a deferral when another profiler session is active and as a failed attempt otherwise, and
    /// the baseline execution proceeds without it.
    fn start_profiler(&self, session: &Session, attempt_guard: &mut ProfileAttemptGuard<'_>) -> Option<Profiler> {
        match start_profile_capture(session.client()) {
            Ok(profiler) => Some(profiler),
            Err(error @ PjrtError::Unavailable { .. }) => {
                attempt_guard.defer_unavailable(error.to_string());
                None
            }
            Err(error) => {
                attempt_guard.fail(error.to_string());
                None
            }
        }
    }

    /// Stops `profiler` and resolves `attempt_guard` with the instruction costs from its trace or the collection
    /// failure. The profile that completes the required count is aggregated with the others, and a program on one
    /// process then recompiles right away, while a process of a program that spans several keeps the aggregate as its
    /// contribution to the next checkpoint.
    fn finish_profile_collection(&self, attempt_guard: &mut ProfileAttemptGuard<'_>, profiler: Profiler) {
        let trace = profiler.stop().and_then(|()| profiler.results());

        // Release the profiler lease before converting the trace and possibly recompiling.
        drop(profiler);

        let options = self.options();

        let profiles = match trace.and_then(|trace| PjrtFeedbackDirectedProfile::from_x_space(&trace)) {
            Ok(profile) if !profile.bytes().is_empty() => attempt_guard.succeed(profile, options),
            Ok(_) => {
                attempt_guard.fail("profiler trace contains no instruction costs".to_string());
                return;
            }
            Err(error) => {
                attempt_guard.fail(error.to_string());
                return;
            }
        };

        let Some(profiles) = profiles else {
            return;
        };

        let aggregated = PjrtFeedbackDirectedProfile::aggregated(profiles.as_slice(), options.aggregation_percentile)
            .map(|profile| profile.bytes().to_vec())
            .map_err(|error| error.to_string());

        match (&self.state.shared, aggregated) {
            (ProfileGuidedOptimizationState::SingleProcess(single_process_state), Ok(profile)) => {
                self.recompile_single_process(single_process_state, profile);
            }
            (ProfileGuidedOptimizationState::SingleProcess(single_process_state), Err(reason)) => {
                single_process_state.statistics.recompilation_failures.fetch_add(1, Ordering::Relaxed);
                single_process_state.lifecycle().compilation_failed(reason);
            }
            (ProfileGuidedOptimizationState::MultiProcess(agreement_state), Ok(profile)) => {
                agreement_state.lifecycle().contribution_aggregated(profile);
            }
            (ProfileGuidedOptimizationState::MultiProcess(agreement_state), Err(reason)) => {
                agreement_state.statistics.recompilation_failures.fetch_add(1, Ordering::Relaxed);
                agreement_state.lifecycle().local.compilation_failed(reason);
            }
        }
    }

    /// Compiles the program of this handle with the aggregated `profile` and installs the result in
    /// `single_process_state`. A compilation that fails transiently keeps `profile` for a later synchronous call,
    /// up to [`MAXIMUM_RECOMPILATION_ATTEMPTS`] attempts, and any other failure stops recompilation permanently.
    fn recompile_single_process(
        &self,
        single_process_state: &ProfileGuidedOptimizationSingleProcessState,
        profile: Vec<u8>,
    ) {
        let statistics = &single_process_state.statistics;
        statistics.recompilations.fetch_add(1, Ordering::Relaxed);
        match compile_replacement(
            &self.state.creation_session,
            &self.state.lowered_program,
            &self.state.baseline,
            single_process_state.options.profile_version,
            &profile,
        ) {
            Ok((shared_optimized, rebound)) => {
                self.state.optimized.get_or_init(|| rebound);
                single_process_state.lifecycle().compilation_succeeded(Some(shared_optimized));
                statistics.executable_replacements.fetch_add(1, Ordering::Relaxed);
                self.persist_profile(&profile);
            }
            Err(error) => {
                let retry = error.is_transient_recompilation_error()
                    && single_process_state.lifecycle().compilation_deferred(profile);
                if !retry {
                    statistics.recompilation_failures.fetch_add(1, Ordering::Relaxed);
                    single_process_state.lifecycle().compilation_failed(error.to_string());
                }
            }
        }
    }

    /// Releases an in-flight warmup slot without counting a warmup execution.
    fn release_warmup_attempt(&self) {
        match &self.state.shared {
            ProfileGuidedOptimizationState::SingleProcess(state) => state.lifecycle().release_warmup_attempt(),
            ProfileGuidedOptimizationState::MultiProcess(state) => state.lifecycle().local.release_warmup_attempt(),
        }
    }

    /// Records a completed synchronous warmup execution.
    fn record_warmup_succeeded(&self) {
        self.state.shared.statistics().warmup_executions.fetch_add(1, Ordering::Relaxed);
        match &self.state.shared {
            ProfileGuidedOptimizationState::SingleProcess(state) => state.lifecycle().warmup_succeeded(),
            ProfileGuidedOptimizationState::MultiProcess(state) => state.lifecycle().local.warmup_succeeded(),
        }
    }

    /// Releases an in-flight profiling attempt without counting it against the budget.
    fn release_profiling_attempt(&self) {
        match &self.state.shared {
            ProfileGuidedOptimizationState::SingleProcess(state) => state.lifecycle().release_profiling_attempt(),
            ProfileGuidedOptimizationState::MultiProcess(state) => state.lifecycle().local.release_profiling_attempt(),
        }
    }

    /// Records a profiling attempt that found another profiler session active. The attempt is deferred, unless
    /// [`MAXIMUM_CONSECUTIVE_PROFILE_DEFERRALS`] attempts in a row were already deferred, in which case it counts
    /// as a failed attempt.
    fn record_profiler_unavailable(&self, reason: String) {
        let options = self.options();
        let deferred = match &self.state.shared {
            ProfileGuidedOptimizationState::SingleProcess(state) => {
                state.lifecycle().defer_profiling_attempt(reason, options)
            }
            ProfileGuidedOptimizationState::MultiProcess(state) => {
                state.lifecycle().local.defer_profiling_attempt(reason, options)
            }
        };

        let statistics = self.state.shared.statistics();
        if deferred {
            statistics.deferred_profile_attempts.fetch_add(1, Ordering::Relaxed);
        } else {
            statistics.profile_attempts.fetch_add(1, Ordering::Relaxed);
            statistics.profiling_failures.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Records a successful `profile` and returns all collected profiles once their count reaches the required one.
    fn record_profiling_success(
        &self,
        profile: PjrtFeedbackDirectedProfile,
        options: ProfileGuidedOptimizationOptions,
    ) -> Option<Vec<PjrtFeedbackDirectedProfile>> {
        self.state.shared.statistics().profile_attempts.fetch_add(1, Ordering::Relaxed);
        match &self.state.shared {
            ProfileGuidedOptimizationState::SingleProcess(state) => {
                state.lifecycle().profiling_succeeded(profile, options)
            }
            ProfileGuidedOptimizationState::MultiProcess(state) => {
                state.lifecycle().local.profiling_succeeded(profile, options)
            }
        }
    }

    /// Records one failed profiling attempt.
    fn record_profiling_failure(&self, reason: String) {
        let options = self.options();
        let statistics = self.state.shared.statistics();
        statistics.profile_attempts.fetch_add(1, Ordering::Relaxed);
        statistics.profiling_failures.fetch_add(1, Ordering::Relaxed);
        match &self.state.shared {
            ProfileGuidedOptimizationState::SingleProcess(state) => state.lifecycle().profiling_failed(reason, options),
            ProfileGuidedOptimizationState::MultiProcess(state) => {
                state.lifecycle().local.profiling_failed(reason, options)
            }
        }
    }

    /// Compiles the lowering of this handle with `profile` through the compilation cache of its session, and returns
    /// the result rebound to this handle and validated against its baseline. The cache applies its artifact exchange
    /// policy, so a process that must share artifacts never compiles the profile on its own.
    fn compile_with_profile(&self, profile: &[u8]) -> Result<Arc<CompiledProgram>, Error> {
        compile_replacement(
            &self.state.creation_session,
            &self.state.lowered_program,
            &self.state.baseline,
            self.options().profile_version,
            profile,
        )
        .map(|(_, rebound)| rebound)
    }

    /// Records that compiling the candidate that the processes committed to failed with `error`. A failure that may
    /// be transient is left for every later call to repeat, because the other processes execute the candidate and
    /// this handle can only join them once its compilation succeeds. Any other failure is recorded for good, so
    /// later calls fail with it without compiling again.
    fn record_replacement_failure(&self, error: &Error) {
        if !error.is_transient_recompilation_error() {
            self.state.replacement_failure.get_or_init(|| error.clone());
        }
    }

    /// Persists the aggregated `profile` in the disk cache of the creation session. A failure is counted in the
    /// statistics and not returned, because the optimized executable is already active.
    fn persist_profile(&self, profile: &[u8]) {
        let Some(key) = self.state.shared.profile_key() else {
            return;
        };

        let Some(disk_cache) = self.state.creation_session.compilation_cache().disk_cache() else {
            return;
        };

        let statistics = self.state.shared.statistics();
        match disk_cache.put_auxiliary(PROFILE_CACHE_NAMESPACE, key, profile) {
            Ok(()) => {
                statistics.persisted_profiles.fetch_add(1, Ordering::Relaxed);
            }
            Err(_) => {
                statistics.profile_persistence_failures.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    /// Returns the view of the agreement of this program over the exchange that this handle bound at creation,
    /// or [`None`] for a program on one process.
    fn agreement(&self) -> Option<ProfileGuidedOptimizationAgreement<'_>> {
        let ProfileGuidedOptimizationState::MultiProcess(agreement_state) = &self.state.shared else {
            return None;
        };

        Some(ProfileGuidedOptimizationAgreement::new(
            self.state.exchange.as_deref()?,
            agreement_state.options.agreement_timeout,
            &agreement_state.agreement_key,
            agreement_state.leader,
            &agreement_state.followers,
        ))
    }

    /// Locks and returns the candidate that this handle compiled and whose decision is still pending.
    fn pending_candidate(&self) -> MutexGuard<'_, Option<(String, Vec<u8>, Arc<CompiledProgram>)>> {
        self.state.pending_candidate.lock().expect("pending candidate mutex should not be poisoned")
    }
}

/// State of a [`ProfileGuidedProgram`] handle. No session, runtime, compilation cache, or eager dispatch cache stores
/// it, so the session and the exchange that it retains form no reference cycle.
struct ProfileGuidedProgramState {
    /// [`Session`] that created this handle, whose caches and client compile and validate the replacement.
    creation_session: Session,

    /// Artifact exchange bound at creation for a program that spans processes, or [`None`] for a program on one
    /// process.
    exchange: Option<Arc<dyn CompilationArtifactExchange>>,

    /// Lowering of the baseline of this handle, which is recompiled with a profile and to which replacements are
    /// rebound.
    lowered_program: LoweredProgram,

    /// Baseline executable of this handle, which defines its invocation and what may replace it.
    baseline: Arc<CompiledProgram>,

    /// Optimized executable of this handle, rebound to [`Self::lowered_program`] and validated against
    /// [`Self::baseline`]. It is set at most once.
    optimized: OnceLock<Arc<CompiledProgram>>,

    /// Permanent failure of this handle to install the optimized executable of its shared state, set at most once. A
    /// handle of a program on one process then keeps its baseline. A handle of a program that spans processes fails
    /// every later call with this error, because the other processes execute the optimized executable.
    replacement_failure: OnceLock<Error>,

    /// Candidate that this handle compiled and whose decision is pending, as the suffix of its record, its profile,
    /// and its rebound executable.
    pending_candidate: Mutex<Option<(String, Vec<u8>, Arc<CompiledProgram>)>>,

    /// Profiling or agreement state that this handle shares with the other handles of its program.
    shared: ProfileGuidedOptimizationState,
}

/// Counters behind [`ProfileGuidedOptimizationStatistics`], updated with relaxed atomic operations so that recording
/// activity never takes a lock.
#[derive(Default)]
struct ProfileGuidedOptimizationStatisticsAccumulator {
    /// Counter of [`ProfileGuidedOptimizationStatistics::executions`].
    executions: AtomicU64,

    /// Counter of [`ProfileGuidedOptimizationStatistics::baseline_executions`].
    baseline_executions: AtomicU64,

    /// Counter of [`ProfileGuidedOptimizationStatistics::warmup_executions`].
    warmup_executions: AtomicU64,

    /// Counter of [`ProfileGuidedOptimizationStatistics::profile_attempts`].
    profile_attempts: AtomicU64,

    /// Counter of [`ProfileGuidedOptimizationStatistics::deferred_profile_attempts`].
    deferred_profile_attempts: AtomicU64,

    /// Counter of [`ProfileGuidedOptimizationStatistics::optimized_executions`].
    optimized_executions: AtomicU64,

    /// Counter of [`ProfileGuidedOptimizationStatistics::profiling_failures`].
    profiling_failures: AtomicU64,

    /// Counter of [`ProfileGuidedOptimizationStatistics::recompilations`].
    recompilations: AtomicU64,

    /// Counter of [`ProfileGuidedOptimizationStatistics::recompilation_failures`].
    recompilation_failures: AtomicU64,

    /// Counter of [`ProfileGuidedOptimizationStatistics::executable_replacements`].
    executable_replacements: AtomicU64,

    /// Counter of [`ProfileGuidedOptimizationStatistics::profile_restoration_hits`].
    profile_restoration_hits: AtomicU64,

    /// Counter of [`ProfileGuidedOptimizationStatistics::profile_restoration_misses`].
    profile_restoration_misses: AtomicU64,

    /// Counter of [`ProfileGuidedOptimizationStatistics::profile_restoration_failures`].
    profile_restoration_failures: AtomicU64,

    /// Counter of [`ProfileGuidedOptimizationStatistics::persisted_profiles`].
    persisted_profiles: AtomicU64,

    /// Counter of [`ProfileGuidedOptimizationStatistics::profile_persistence_failures`].
    profile_persistence_failures: AtomicU64,
}

impl ProfileGuidedOptimizationStatisticsAccumulator {
    /// Returns a snapshot of all counters. Counters are read independently, so the snapshot need not be consistent
    /// across counters that concurrent calls update.
    fn snapshot(&self) -> ProfileGuidedOptimizationStatistics {
        ProfileGuidedOptimizationStatistics {
            executions: self.executions.load(Ordering::Relaxed),
            baseline_executions: self.baseline_executions.load(Ordering::Relaxed),
            warmup_executions: self.warmup_executions.load(Ordering::Relaxed),
            profile_attempts: self.profile_attempts.load(Ordering::Relaxed),
            deferred_profile_attempts: self.deferred_profile_attempts.load(Ordering::Relaxed),
            optimized_executions: self.optimized_executions.load(Ordering::Relaxed),
            profiling_failures: self.profiling_failures.load(Ordering::Relaxed),
            recompilations: self.recompilations.load(Ordering::Relaxed),
            recompilation_failures: self.recompilation_failures.load(Ordering::Relaxed),
            executable_replacements: self.executable_replacements.load(Ordering::Relaxed),
            profile_restoration_hits: self.profile_restoration_hits.load(Ordering::Relaxed),
            profile_restoration_misses: self.profile_restoration_misses.load(Ordering::Relaxed),
            profile_restoration_failures: self.profile_restoration_failures.load(Ordering::Relaxed),
            persisted_profiles: self.persisted_profiles.load(Ordering::Relaxed),
            profile_persistence_failures: self.profile_persistence_failures.load(Ordering::Relaxed),
        }
    }
}

/// Profiling and recompilation state that the [`ProfileGuidedProgram`] handles of one program share. It holds no
/// session, runtime, or exchange, so the registries that keep it form no reference cycle.
enum ProfileGuidedOptimizationState {
    /// State of a program on one process, which its [`Session`] registers weakly.
    SingleProcess(Arc<ProfileGuidedOptimizationSingleProcessState>),

    /// State of the agreement of a program that spans several processes, which is registered with the
    /// [`DistributedRuntime`](crate::DistributedRuntime) or with the exchange object of a session without one.
    MultiProcess(Arc<ProfileGuidedOptimizationAgreementState>),
}

impl ProfileGuidedOptimizationState {
    /// Returns the policy that the state was created with.
    fn options(&self) -> ProfileGuidedOptimizationOptions {
        match self {
            Self::SingleProcess(state) => state.options,
            Self::MultiProcess(state) => state.options,
        }
    }

    /// Returns a snapshot of the phase of the state.
    fn phase(&self) -> ProfileGuidedOptimizationPhase {
        match self {
            Self::SingleProcess(state) => state.lifecycle().phase.clone(),
            Self::MultiProcess(state) => state.lifecycle().local.phase.clone(),
        }
    }

    /// Returns the key under which the aggregated profile is persisted, if it is persisted.
    fn profile_key(&self) -> Option<&[u8]> {
        match self {
            Self::SingleProcess(state) => state.profile_key.as_deref(),
            Self::MultiProcess(state) => Some(state.profile_key.as_slice()),
        }
    }

    /// Returns the activity counters of the state.
    fn statistics(&self) -> &ProfileGuidedOptimizationStatisticsAccumulator {
        match self {
            Self::SingleProcess(state) => &state.statistics,
            Self::MultiProcess(state) => &state.statistics,
        }
    }
}

/// Profiling and recompilation state of a program on one process, shared by the handles that a
/// [`ProfileGuidedOptimizationSingleProcessRegistry`] gives the same key.
pub(crate) struct ProfileGuidedOptimizationSingleProcessState {
    /// Profiling and aggregation policy.
    options: ProfileGuidedOptimizationOptions,

    /// Key under which the aggregated profile is persisted, or [`None`] without a disk cache.
    profile_key: Option<Vec<u8>>,

    /// Phase, collected profiles, and the optimized executable as the compilation cache returned it. Each handle
    /// rebinds that executable to its own lowering.
    lifecycle: Mutex<ProfileGuidedOptimizationLifecycle<Option<Arc<CompiledProgram>>>>,

    /// Activity counters, which are updated without a lock.
    statistics: ProfileGuidedOptimizationStatisticsAccumulator,
}

impl ProfileGuidedOptimizationSingleProcessState {
    /// Creates a state in the profiling phase.
    fn new(options: ProfileGuidedOptimizationOptions, profile_key: Option<Vec<u8>>) -> Self {
        Self {
            options,
            profile_key,
            lifecycle: Mutex::new(ProfileGuidedOptimizationLifecycle::new(None)),
            statistics: ProfileGuidedOptimizationStatisticsAccumulator::default(),
        }
    }

    /// Locks and returns the lifecycle of this state.
    fn lifecycle(&self) -> MutexGuard<'_, ProfileGuidedOptimizationLifecycle<Option<Arc<CompiledProgram>>>> {
        self.lifecycle.lock().expect("profile-guided lifecycle mutex should not be poisoned")
    }

    /// Returns the optimized executable of this state, as the compilation cache returned it, once the state is in the
    /// optimized phase.
    fn active_optimized(&self) -> Option<Arc<CompiledProgram>> {
        let lifecycle = self.lifecycle();
        match lifecycle.phase {
            ProfileGuidedOptimizationPhase::Optimized { .. } => lifecycle.active.clone(),
            _ => None,
        }
    }
}

/// State of the agreement of the processes of one program, shared by the handles that a
/// [`ProfileGuidedOptimizationAgreementRegistry`] gives the same agreement key. It holds no
/// session, runtime, or exchange, so runtimes and sessions drop and shut down cleanly.
pub(crate) struct ProfileGuidedOptimizationAgreementState {
    /// Index of the leader, which is the lowest process that owns a device of the mesh.
    leader: usize,

    /// Sorted indices of the other processes of the mesh.
    followers: Vec<usize>,

    /// Key under which the leader persists the profile that the processes commit to.
    profile_key: Vec<u8>,

    /// Hash of the profile key and the mesh, which identifies this agreement in registries and exchange records.
    agreement_key: [u8; 32],

    /// Identity of this state, which no other state of any process shares and which this state publishes to join the
    /// agreement. It is the SHA-256 hash of the process identifier, the creation time, and the number of states that
    /// this process created before.
    identity: [u8; 32],

    /// Policy that the first handle of this agreement was created with.
    options: ProfileGuidedOptimizationOptions,

    /// Index of the next call. While the agreement is unsettled, a call holds this lock across its checkpoint and its
    /// claim of a dispatch.
    checkpoint: Mutex<usize>,

    /// Whether the processes committed to a candidate or stopped permanently, which is read without a lock.
    settled: AtomicBool,

    /// Phase, collected profiles, pending record, and the suffix of the committed candidate record.
    lifecycle: Mutex<ProfileGuidedOptimizationAgreementLifecycle>,

    /// Activity counters, which are updated without a lock.
    statistics: ProfileGuidedOptimizationStatisticsAccumulator,
}

impl ProfileGuidedOptimizationAgreementState {
    /// Creates an unsettled state in the profiling phase for the sorted `processes` of a mesh.
    fn new(
        leader: usize,
        processes: &[usize],
        profile_key: Vec<u8>,
        agreement_key: [u8; 32],
        options: ProfileGuidedOptimizationOptions,
    ) -> Self {
        static CREATED_STATE_COUNT: AtomicU64 = AtomicU64::new(0);

        let mut identity = Sha256::new();
        identity.update(std::process::id().to_le_bytes());
        identity.update(SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_nanos().to_le_bytes());
        identity.update(CREATED_STATE_COUNT.fetch_add(1, Ordering::Relaxed).to_le_bytes());
        Self {
            leader,
            followers: processes.iter().copied().filter(|&process| process != leader).collect(),
            profile_key,
            agreement_key,
            identity: identity.finalize().into(),
            options,
            checkpoint: Mutex::new(0),
            settled: AtomicBool::new(false),
            lifecycle: Mutex::new(ProfileGuidedOptimizationAgreementLifecycle::new()),
            statistics: ProfileGuidedOptimizationStatisticsAccumulator::default(),
        }
    }

    /// Returns whether the processes committed to a candidate or stopped permanently, without taking a lock.
    fn is_settled(&self) -> bool {
        self.settled.load(Ordering::Acquire)
    }

    /// Locks and returns the lifecycle of this agreement.
    fn lifecycle(&self) -> MutexGuard<'_, ProfileGuidedOptimizationAgreementLifecycle> {
        self.lifecycle.lock().expect("profile-guided lifecycle mutex should not be poisoned")
    }

    /// Returns the suffix of the record that holds the committed candidate (i.e., `/init` or `/proposal/{call}`), once
    /// the processes committed to one.
    fn committed_record_suffix(&self) -> Option<String> {
        self.lifecycle().committed_record_suffix.clone()
    }

    /// Validates that the `options` of a handle that joins this agreement match the ones that it was created with in
    /// `maximum_profile_attempts` and `agreement_timeout`, which the agreement key does not cover.
    fn validate_compatible_options(&self, options: ProfileGuidedOptimizationOptions) -> Result<(), Error> {
        if self.options.maximum_profile_attempts != options.maximum_profile_attempts
            || self.options.agreement_timeout != options.agreement_timeout
        {
            return Err(Error::Compilation(CompilationError::InvalidOptions {
                reason: "conflicting profile-guided optimization options (`maximum_profile_attempts` or \
                         `agreement_timeout`) for an active multi-process agreement"
                    .to_string(),
            }));
        }
        Ok(())
    }

    /// Keeps the persisted `profile` that the leader read when this state was created, which the leader proposes at
    /// call `0` and compiles only then.
    fn record_restored_profile(&self, profile: Vec<u8>) {
        let mut lifecycle = self.lifecycle();
        if !self.is_settled() {
            lifecycle.local.phase =
                ProfileGuidedOptimizationPhase::Compiling { profiles_collected: 0, profile_attempts: 0 };
            lifecycle.restored_profile = Some(profile);
            self.statistics.profile_restoration_hits.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Records that the leader could not read the persisted profile when this state was created, which leaves the
    /// state in the profiling phase.
    fn record_restoration_failure(&self, reason: String) {
        self.statistics.profile_restoration_failures.fetch_add(1, Ordering::Relaxed);
        self.lifecycle().local.profile_restoration_failed(reason);
    }

    /// Settles this agreement on the candidate that the record under `record_suffix` holds.
    fn commit(&self, record_suffix: String) {
        let mut lifecycle = self.lifecycle();
        let (profiles_collected, profile_attempts) = lifecycle.local.phase.counts();
        lifecycle.local.profiles.clear();
        lifecycle.restored_profile = None;
        lifecycle.contribution = None;
        lifecycle.pending_record = None;
        lifecycle.committed_record_suffix = Some(record_suffix);
        lifecycle.local.phase = ProfileGuidedOptimizationPhase::Optimized { profiles_collected, profile_attempts };
        self.settled.store(true, Ordering::Release);

        // Release the lifecycle mutex before updating the atomic statistic, which needs no lock.
        drop(lifecycle);

        self.statistics.executable_replacements.fetch_add(1, Ordering::Relaxed);
    }

    /// Returns to profiling after the processes rejected the candidate of the initial record, which does not settle
    /// the agreement.
    fn fall_back_from_initial_abort(&self, reason: String, is_leader: bool) {
        if is_leader {
            self.statistics.profile_restoration_failures.fetch_add(1, Ordering::Relaxed);
        }
        let mut lifecycle = self.lifecycle();
        lifecycle.local.profiles.clear();
        lifecycle.restored_profile = None;
        lifecycle.contribution = None;
        lifecycle.pending_record = None;
        lifecycle.local.phase = ProfileGuidedOptimizationPhase::Profiling {
            profiles_collected: 0,
            profile_attempts: 0,
            profile_in_flight: false,
            last_failure: Some(format!("persisted profile restoration failed: {reason}")),
        };
    }

    /// Settles this agreement on the baseline executable for `reason`.
    fn abort(&self, reason: String) {
        let transitioned = {
            let mut lifecycle = self.lifecycle();
            let transitioned = lifecycle.aborted(reason);
            self.settled.store(true, Ordering::Release);
            transitioned
        };
        if transitioned {
            self.statistics.recompilation_failures.fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// Record of an agreement that a process must publish or read before it dispatches another call. A checkpoint that
/// cannot complete an exchange leaves it for the next call.
#[derive(Clone, Debug, PartialEq, Eq)]
enum ProfileGuidedOptimizationPendingRecord {
    /// The abort that answers an initial record which could not be published or received, and which could itself not
    /// be published and read back.
    InitialRecord,

    /// The decision on the candidate of the initial record. `decision` is the decision that this process proposes
    /// and is yet to publish, which is the decision of the leader or the abort of a follower that rejects the
    /// candidate, and [`None`] on a process that waits to read the decision.
    InitialDecision { decision: Option<ProfileGuidedOptimizationRecord> },

    /// The decision on a runtime proposal, with `decision` as for [`Self::InitialDecision`].
    RuntimeDecision { decision: Option<ProfileGuidedOptimizationRecord> },

    /// The join record of this process, which this state could not publish and read back after its initial record
    /// left it unsettled.
    Join,
}

/// Kind of the baseline slot that a [`ProfileAttemptGuard`] holds.
enum ProfileAttemptKind {
    /// Slot of a synchronous warmup execution without the profiler.
    Warmup,

    /// Slot of a synchronous execution under the profiler.
    Profile,
}

/// Guard of the warmup or profiling slot that a call claimed. Dropping it releases the slot without counting it,
/// unless one of its functions resolved the slot before.
struct ProfileAttemptGuard<'o> {
    /// Program whose shared state owns the claimed slot.
    program: &'o ProfileGuidedProgram,

    /// Kind of the slot, or [`None`] once it is resolved.
    kind: Option<ProfileAttemptKind>,
}

impl<'o> ProfileAttemptGuard<'o> {
    /// Guards the warmup slot that a call of `program` claimed.
    fn warmup(program: &'o ProfileGuidedProgram) -> Self {
        Self { program, kind: Some(ProfileAttemptKind::Warmup) }
    }

    /// Guards the profiling slot that a call of `program` claimed.
    fn profile(program: &'o ProfileGuidedProgram) -> Self {
        Self { program, kind: Some(ProfileAttemptKind::Profile) }
    }

    /// Resolves a warmup slot as a completed warmup execution.
    fn warmup_succeeded(&mut self) {
        if matches!(self.kind.take(), Some(ProfileAttemptKind::Warmup)) {
            self.program.record_warmup_succeeded();
        }
    }

    /// Resolves a profiling slot whose profiler found another session active, which defers the attempt up to
    /// [`MAXIMUM_CONSECUTIVE_PROFILE_DEFERRALS`] times in a row before it counts as failed.
    fn defer_unavailable(&mut self, reason: String) {
        if matches!(self.kind.take(), Some(ProfileAttemptKind::Profile)) {
            self.program.record_profiler_unavailable(reason);
        }
    }

    /// Resolves a profiling slot with a successful `profile` and returns all collected profiles once their count
    /// reaches the required one.
    fn succeed(
        &mut self,
        profile: PjrtFeedbackDirectedProfile,
        options: ProfileGuidedOptimizationOptions,
    ) -> Option<Vec<PjrtFeedbackDirectedProfile>> {
        if matches!(self.kind.take(), Some(ProfileAttemptKind::Profile)) {
            self.program.record_profiling_success(profile, options)
        } else {
            None
        }
    }

    /// Resolves a profiling slot as a failed attempt, which counts against the attempt budget.
    fn fail(&mut self, reason: String) {
        if matches!(self.kind.take(), Some(ProfileAttemptKind::Profile)) {
            self.program.record_profiling_failure(reason);
        }
    }

    /// Stops `profiler` after the execution that it observed failed with `error`. The slot is then released without
    /// counting, unless the profiler fails to stop as well, which resolves the slot as a failed attempt.
    fn stop_after_failure(&mut self, profiler: Profiler, error: &dyn Display) {
        if let Err(stop_error) = profiler.stop() {
            self.fail(format!("{error}; profiler stop also failed: {stop_error}"));
        }
    }
}

impl Drop for ProfileAttemptGuard<'_> {
    fn drop(&mut self) {
        match self.kind.take() {
            Some(ProfileAttemptKind::Warmup) => self.program.release_warmup_attempt(),
            Some(ProfileAttemptKind::Profile) => self.program.release_profiling_attempt(),
            None => {}
        }
    }
}

/// Mutable part of a [`ProfileGuidedOptimizationAgreementState`], which holds no executable, session, or exchange.
struct ProfileGuidedOptimizationAgreementLifecycle {
    /// Warmup and profiling of this process.
    local: ProfileGuidedOptimizationLifecycle<()>,

    /// Persisted profile that the leader read when the state was created and proposes at call `0`.
    restored_profile: Option<Vec<u8>>,

    /// Aggregated profile of this process, which it contributes at the next runtime checkpoint.
    contribution: Option<Vec<u8>>,

    /// Record that an earlier checkpoint could not publish or read.
    pending_record: Option<ProfileGuidedOptimizationPendingRecord>,

    /// Number of calls that claimed neither a warmup nor a profiling attempt while this process was still profiling
    /// and had no attempt in flight, which are its asynchronous calls between attempts.
    unclaimed_calls: usize,

    /// Number of calls that passed their checkpoint while the agreement was unsettled and whose submission PJRT has
    /// not accepted. They are the calls that still prepare their submission and the ones that failed before it, which
    /// stay counted.
    unsubmitted_calls: usize,

    /// Suffix of the record that holds the committed candidate (i.e., `/init` or `/proposal/{call}`), once the
    /// processes committed to one.
    committed_record_suffix: Option<String>,
}

impl ProfileGuidedOptimizationAgreementLifecycle {
    /// Creates a lifecycle in the profiling phase.
    fn new() -> Self {
        Self {
            local: ProfileGuidedOptimizationLifecycle::new(()),
            restored_profile: None,
            contribution: None,
            pending_record: None,
            unclaimed_calls: 0,
            unsubmitted_calls: 0,
            committed_record_suffix: None,
        }
    }

    /// Returns to the profiling phase when the initial record proposes no candidate, which undoes the compiling phase
    /// that a restored profile of this process entered.
    fn ensure_profiling(&mut self) {
        if matches!(self.local.phase, ProfileGuidedOptimizationPhase::Compiling { .. }) {
            self.local.phase = ProfileGuidedOptimizationPhase::Profiling {
                profiles_collected: 0,
                profile_attempts: 0,
                profile_in_flight: false,
                last_failure: None,
            };
        }
    }

    /// Enters the compiling phase for a proposed candidate, which supersedes the profiles and the contribution of this
    /// process.
    fn enter_compiling(&mut self) {
        let (profiles_collected, profile_attempts) = self.local.phase.counts();
        self.local.phase = ProfileGuidedOptimizationPhase::Compiling { profiles_collected, profile_attempts };
        self.local.profiles.clear();
        self.restored_profile = None;
        self.contribution = None;
    }

    /// Keeps the aggregated `profile` of this process as its contribution to the next runtime checkpoint.
    fn contribution_aggregated(&mut self, profile: Vec<u8>) {
        if self.committed_record_suffix.is_none()
            && matches!(self.local.phase, ProfileGuidedOptimizationPhase::Compiling { .. })
        {
            self.contribution = Some(profile);
        }
    }

    /// Stops permanently for `reason`. Returns whether this call entered the failed phase, which is `false` when the
    /// lifecycle had already failed.
    fn aborted(&mut self, reason: String) -> bool {
        self.local.profiles.clear();
        self.restored_profile = None;
        self.contribution = None;
        self.pending_record = None;

        if matches!(self.local.phase, ProfileGuidedOptimizationPhase::Failed { .. }) {
            return false;
        }

        let (profiles_collected, profile_attempts) = self.local.phase.counts();
        self.local.phase = ProfileGuidedOptimizationPhase::Failed { profiles_collected, profile_attempts, reason };

        true
    }
}

/// Call of a [`ProfileGuidedProgram`] between the claim of its dispatch and its submission. An unsettled agreement
/// counts a call that passed its checkpoint as unsubmitted until [`Self::submitted`] reports that PJRT accepted the
/// submission of the call. A call that fails before that never reports it and stays counted, which stops the
/// agreement at the next checkpoint at which its process exchanges records.
#[derive(Default)]
struct ProfileGuidedProgramCall<'o> {
    /// State of the agreement that counts this call as unsubmitted, or [`None`] for a call that no agreement counts
    /// and for one that reported its submission.
    unsubmitted_in: Cell<Option<&'o ProfileGuidedOptimizationAgreementState>>,
}

impl ProfileGuidedProgramCall<'_> {
    /// Reports that PJRT accepted the submission of this call. Whatever fails afterwards (e.g., the reconstruction of
    /// the outputs or the submitted work itself) leaves the call submitted.
    fn submitted(&self) {
        if let Some(agreement_state) = self.unsubmitted_in.take() {
            agreement_state.lifecycle().unsubmitted_calls -= 1;
        }
    }
}

/// Executable that one call of a [`ProfileGuidedProgram`] is dispatched to.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum ProfileGuidedProgramDispatch {
    /// The baseline executable, executed synchronously without profiling to warm up device caches and communicators.
    WarmupBaseline,

    /// The baseline executable, executed under the profiler because this call owns a profiling attempt.
    ProfiledBaseline,

    /// The baseline executable, executed without profiling.
    Baseline,

    /// The optimized executable.
    Optimized,
}

/// Warmup, profiling, and recompilation of one process, parameterized over the `Executable` that is active. A
/// [`ProfileGuidedOptimizationSingleProcessState`] keeps its optimized executable there, and the processes of an
/// agreement keep none, because they switch executables through the agreement.
struct ProfileGuidedOptimizationLifecycle<Executable> {
    /// Observable phase.
    phase: ProfileGuidedOptimizationPhase,

    /// Number of synchronous warmup executions completed so far.
    warmups_completed: usize,

    /// Whether a synchronous warmup execution is currently in flight.
    warmup_in_flight: bool,

    /// Number of profiling attempts in a row that were deferred because another profiler session was active.
    consecutive_deferrals: usize,

    /// Successful profiles collected while profiling, handed to aggregation or cleared once profiling stops.
    profiles: Vec<PjrtFeedbackDirectedProfile>,

    /// Aggregated profile that a later call recompiles with, after a recompilation with it failed transiently.
    pending_aggregated_profile: Option<Vec<u8>>,

    /// Number of recompilations that failed transiently.
    failed_recompilations: usize,

    /// Executable that is active.
    active: Executable,
}

impl<Executable: Clone> ProfileGuidedOptimizationLifecycle<Executable> {
    /// Creates a lifecycle that is profiling `baseline` and has collected no profiles.
    fn new(baseline: Executable) -> Self {
        Self {
            phase: ProfileGuidedOptimizationPhase::Profiling {
                profiles_collected: 0,
                profile_attempts: 0,
                profile_in_flight: false,
                last_failure: None,
            },
            warmups_completed: 0,
            warmup_in_flight: false,
            consecutive_deferrals: 0,
            profiles: Vec::new(),
            pending_aggregated_profile: None,
            failed_recompilations: 0,
            active: baseline,
        }
    }

    /// Selects the dispatch of one call and returns it together with the active executable.
    fn claim_dispatch(
        &mut self,
        options: ProfileGuidedOptimizationOptions,
    ) -> (ProfileGuidedProgramDispatch, Executable) {
        let dispatch = match &mut self.phase {
            ProfileGuidedOptimizationPhase::Profiling { profile_in_flight, .. }
                if !self.warmup_in_flight
                    && !*profile_in_flight
                    && self.warmups_completed < options.warmup_executions =>
            {
                self.warmup_in_flight = true;
                ProfileGuidedProgramDispatch::WarmupBaseline
            }
            ProfileGuidedOptimizationPhase::Profiling { profile_attempts, profile_in_flight, .. }
                if !self.warmup_in_flight
                    && !*profile_in_flight
                    && *profile_attempts < options.maximum_profile_attempts =>
            {
                *profile_in_flight = true;
                ProfileGuidedProgramDispatch::ProfiledBaseline
            }
            ProfileGuidedOptimizationPhase::Optimized { .. } => ProfileGuidedProgramDispatch::Optimized,
            ProfileGuidedOptimizationPhase::Profiling { .. }
            | ProfileGuidedOptimizationPhase::Compiling { .. }
            | ProfileGuidedOptimizationPhase::Failed { .. } => ProfileGuidedProgramDispatch::Baseline,
        };
        (dispatch, self.active.clone())
    }

    /// Selects a non-blocking dispatch (`Baseline` or `Optimized`) without claiming a profiling slot.
    fn claim_unprofiled_dispatch(&self) -> (ProfileGuidedProgramDispatch, Executable) {
        let dispatch = match self.phase {
            ProfileGuidedOptimizationPhase::Optimized { .. } => ProfileGuidedProgramDispatch::Optimized,
            ProfileGuidedOptimizationPhase::Profiling { .. }
            | ProfileGuidedOptimizationPhase::Compiling { .. }
            | ProfileGuidedOptimizationPhase::Failed { .. } => ProfileGuidedProgramDispatch::Baseline,
        };
        (dispatch, self.active.clone())
    }

    /// Releases an in-flight warmup slot without incrementing `warmups_completed`.
    fn release_warmup_attempt(&mut self) {
        self.warmup_in_flight = false;
    }

    /// Marks an in-flight warmup execution complete.
    fn warmup_succeeded(&mut self) {
        if self.warmup_in_flight {
            self.warmup_in_flight = false;
            self.warmups_completed += 1;
        }
    }

    /// Releases the in-flight profiling attempt without counting it.
    fn release_profiling_attempt(&mut self) {
        if let ProfileGuidedOptimizationPhase::Profiling { profile_in_flight, .. } = &mut self.phase {
            *profile_in_flight = false;
        }
    }

    /// Defers the in-flight profiling attempt, whose profiler found another session active. Returns `false`, and
    /// counts a failed attempt for `reason` instead, once [`MAXIMUM_CONSECUTIVE_PROFILE_DEFERRALS`] attempts in a row
    /// were deferred.
    fn defer_profiling_attempt(&mut self, reason: String, options: ProfileGuidedOptimizationOptions) -> bool {
        if self.consecutive_deferrals < MAXIMUM_CONSECUTIVE_PROFILE_DEFERRALS {
            self.consecutive_deferrals += 1;
            self.release_profiling_attempt();
            true
        } else {
            self.profiling_failed(reason, options);
            self.consecutive_deferrals = MAXIMUM_CONSECUTIVE_PROFILE_DEFERRALS;
            false
        }
    }

    /// Records a successful profile of the in-flight attempt.
    fn profiling_succeeded(
        &mut self,
        profile: PjrtFeedbackDirectedProfile,
        options: ProfileGuidedOptimizationOptions,
    ) -> Option<Vec<PjrtFeedbackDirectedProfile>> {
        let ProfileGuidedOptimizationPhase::Profiling { profile_attempts, .. } = self.phase else {
            return None;
        };

        self.consecutive_deferrals = 0;
        let profile_attempts = profile_attempts + 1;
        self.profiles.push(profile);

        let profiles_collected = self.profiles.len();
        if profiles_collected >= options.profile_count {
            self.phase = ProfileGuidedOptimizationPhase::Compiling { profiles_collected, profile_attempts };
            return Some(std::mem::take(&mut self.profiles));
        }

        if profile_attempts >= options.maximum_profile_attempts {
            self.phase = ProfileGuidedOptimizationPhase::Failed {
                profiles_collected,
                profile_attempts,
                reason: format!(
                    "collected {} successful profile(s), fewer than the required {} after exhausting {} attempt(s)",
                    profiles_collected, options.profile_count, profile_attempts,
                ),
            };
            self.profiles.clear();
            return None;
        }

        self.phase = ProfileGuidedOptimizationPhase::Profiling {
            profiles_collected,
            profile_attempts,
            profile_in_flight: false,
            last_failure: None,
        };

        None
    }

    /// Records a failed profiling attempt, stopping permanently once the attempt budget of `options` is exhausted.
    fn profiling_failed(&mut self, reason: String, options: ProfileGuidedOptimizationOptions) {
        let ProfileGuidedOptimizationPhase::Profiling { profile_attempts, .. } = self.phase else {
            return;
        };

        self.consecutive_deferrals = 0;
        let profile_attempts = profile_attempts + 1;
        let profiles_collected = self.profiles.len();
        if profile_attempts >= options.maximum_profile_attempts {
            self.phase = ProfileGuidedOptimizationPhase::Failed { profiles_collected, profile_attempts, reason };
            self.profiles.clear();
        } else {
            self.phase = ProfileGuidedOptimizationPhase::Profiling {
                profiles_collected,
                profile_attempts,
                profile_in_flight: false,
                last_failure: Some(reason),
            };
        }
    }

    /// Installs the `optimized` executable that recompilation produced.
    fn compilation_succeeded(&mut self, optimized: Executable) {
        let ProfileGuidedOptimizationPhase::Compiling { profiles_collected, profile_attempts } = self.phase else {
            return;
        };

        self.phase = ProfileGuidedOptimizationPhase::Optimized { profiles_collected, profile_attempts };
        self.active = optimized;
    }

    /// Keeps the aggregated `profile` for a later call after a recompilation with it failed transiently. Returns
    /// `false`, without keeping it, once [`MAXIMUM_RECOMPILATION_ATTEMPTS`] recompilations have failed.
    fn compilation_deferred(&mut self, profile: Vec<u8>) -> bool {
        self.failed_recompilations += 1;
        if self.failed_recompilations < MAXIMUM_RECOMPILATION_ATTEMPTS {
            self.pending_aggregated_profile = Some(profile);
            true
        } else {
            false
        }
    }

    /// Records that aggregation or recompilation failed, stopping recompilation permanently.
    fn compilation_failed(&mut self, reason: String) {
        let ProfileGuidedOptimizationPhase::Compiling { profiles_collected, profile_attempts } = self.phase else {
            return;
        };

        self.phase = ProfileGuidedOptimizationPhase::Failed { profiles_collected, profile_attempts, reason };
    }

    /// Installs the `optimized` executable compiled with a persisted profile, without profiling.
    fn profile_restored(&mut self, optimized: Executable) {
        self.phase = ProfileGuidedOptimizationPhase::Optimized { profiles_collected: 0, profile_attempts: 0 };
        self.profiles.clear();
        self.active = optimized;
    }

    /// Records that restoring a persisted profile failed while profiling continues as a fallback.
    fn profile_restoration_failed(&mut self, reason: String) {
        if let ProfileGuidedOptimizationPhase::Profiling { last_failure, .. } = &mut self.phase {
            *last_failure = Some(format!("persisted profile restoration failed: {reason}"));
        }
    }
}

/// Record of the agreement among the processes of a program, encoded as one tag byte followed by its payload.
#[derive(Clone, Debug, PartialEq, Eq)]
enum ProfileGuidedOptimizationRecord {
    /// Proposal to keep executing the baseline for the call of the proposal.
    Continue,

    /// Proposal to switch to the executable compiled with `profile`.
    Candidate { profile: Vec<u8> },

    /// Vote to switch to the proposed candidate.
    Commit,

    /// Decision that commits all processes to the candidate that the record under `suffix` holds (i.e., `/init` or
    /// `/proposal/{call}`).
    CommitCandidate { suffix: String },

    /// Proposal, vote, or decision to stop and keep executing the baseline, for `reason`.
    Abort { reason: String },
}

impl ProfileGuidedOptimizationRecord {
    /// Decodes a record from `bytes`.
    ///
    /// # Errors
    ///
    /// Returns [`CompilationArtifactExchangeError::Incompatible`] when `bytes` do not encode a record.
    fn from_bytes(bytes: &[u8]) -> Result<Self, CompilationArtifactExchangeError> {
        // Tag values are part of the wire protocol.
        match bytes {
            [0] => Some(Self::Continue),
            [1, profile @ ..] => Some(Self::Candidate { profile: profile.to_vec() }),
            [2] => Some(Self::Commit),
            [4, suffix @ ..] if !suffix.is_empty() => {
                std::str::from_utf8(suffix).ok().map(|suffix| Self::CommitCandidate { suffix: suffix.to_string() })
            }
            [3, reason @ ..] => {
                std::str::from_utf8(reason).ok().map(|reason| Self::Abort { reason: reason.to_string() })
            }
            _ => None,
        }
        .ok_or_else(|| CompilationArtifactExchangeError::Incompatible {
            message: "malformed profile-guided optimization record".to_string(),
        })
    }

    /// Encodes this record as its tag byte followed by its payload.
    fn to_bytes(&self) -> Vec<u8> {
        match self {
            Self::Continue => vec![0],
            Self::Candidate { profile } => [&[1], profile.as_slice()].concat(),
            Self::Commit => vec![2],
            Self::CommitCandidate { suffix } => [&[4], suffix.as_bytes()].concat(),
            Self::Abort { reason } => [&[3], reason.as_bytes()].concat(),
        }
    }

    /// Interprets this record as a decision. Returns the suffix of the committed candidate record, or the reason of an
    /// abort.
    ///
    /// # Errors
    ///
    /// Returns [`CompilationArtifactExchangeError::Incompatible`] for any other record, including a bare commit, which
    /// is a vote and names no candidate.
    fn into_decision(self) -> Result<Result<String, String>, CompilationArtifactExchangeError> {
        match self {
            Self::CommitCandidate { suffix } => Ok(Ok(suffix)),
            Self::Abort { reason } => Ok(Err(reason)),
            Self::Continue | Self::Candidate { .. } | Self::Commit => {
                Err(CompilationArtifactExchangeError::Incompatible {
                    message: "the decision is neither a commit of a candidate nor an abort".to_string(),
                })
            }
        }
    }
}

/// View of the agreement of the processes of one program over the `exchange` of a handle.
struct ProfileGuidedOptimizationAgreement<'o> {
    /// Artifact exchange through which the processes share records.
    exchange: &'o dyn CompilationArtifactExchange,

    /// Prefix of the keys of all records of this agreement, which is [`PROFILE_EXCHANGE_KEY_PREFIX`] followed by the
    /// agreement key.
    key: Vec<u8>,

    /// Index of the leader process.
    leader: usize,

    /// Indices of the follower processes.
    followers: Vec<usize>,

    /// Maximum time to wait for one record of another process.
    timeout: Duration,
}

impl<'o> ProfileGuidedOptimizationAgreement<'o> {
    /// Creates a view of the agreement that `agreement_key` identifies among `processes`, which may include `leader`.
    fn new(
        exchange: &'o dyn CompilationArtifactExchange,
        timeout: Duration,
        agreement_key: &[u8],
        leader: usize,
        processes: &[usize],
    ) -> Self {
        let key = [PROFILE_EXCHANGE_KEY_PREFIX, agreement_key].concat();
        let followers = processes.iter().copied().filter(|&process| process != leader).collect();
        Self { exchange, key, leader, followers, timeout }
    }

    /// Returns whether this process leads the agreement.
    fn is_leader(&self) -> bool {
        self.exchange.process_index() == self.leader
    }

    /// Publishes `record` under `suffix` and returns the record that the exchange holds under it afterwards, which is
    /// the first one that any process published. A publication that fails still returns a record that the exchange
    /// already holds, because that record counts whether or not this process can write, and it returns its failure
    /// only when the exchange holds none.
    fn publish(
        &self,
        suffix: &str,
        record: &ProfileGuidedOptimizationRecord,
    ) -> Result<ProfileGuidedOptimizationRecord, CompilationArtifactExchangeError> {
        let record = self.publish_bytes(suffix, &record.to_bytes())?;
        ProfileGuidedOptimizationRecord::from_bytes(&record)
    }

    /// Publishes the encoded `record` under `suffix` and returns the bytes that the exchange holds under it
    /// afterwards, as [`Self::publish`] does for a decoded record.
    fn publish_bytes(&self, suffix: &str, record: &[u8]) -> Result<Vec<u8>, CompilationArtifactExchangeError> {
        let key = [self.key.as_slice(), suffix.as_bytes()].concat();

        if let Err(error) = self.exchange.publish(&key, record) {
            return match self.exchange.receive(&key, Duration::ZERO) {
                Ok(Some(record)) => Ok(record),
                Ok(None) | Err(_) => Err(error),
            };
        }

        self.exchange.receive(&key, self.timeout)?.ok_or(CompilationArtifactExchangeError::TimedOut)
    }

    /// Publishes the `identity` of an agreement state as the join record of this process (i.e., `/join/{process}`).
    /// Returns whether that state joined the agreement, which only the first state of this process to publish its
    /// identity does.
    fn join(&self, identity: &[u8]) -> Result<bool, CompilationArtifactExchangeError> {
        let process = self.exchange.process_index();
        Ok(self.publish_bytes(&format!("/join/{process}"), identity)? == identity)
    }

    /// Waits up to `timeout` for the record under `suffix` and returns [`None`] when none arrives in time. A zero
    /// `timeout` looks the record up without waiting.
    fn receive(
        &self,
        suffix: &str,
        timeout: Duration,
    ) -> Result<Option<ProfileGuidedOptimizationRecord>, CompilationArtifactExchangeError> {
        let key = [self.key.as_slice(), suffix.as_bytes()].concat();
        self.exchange
            .receive(&key, timeout)?
            .map(|record| ProfileGuidedOptimizationRecord::from_bytes(&record))
            .transpose()
    }

    /// Collects the contribution of every follower for `call` within one timeout and returns the proposal of the
    /// leader, whose own contribution is `own`. The proposal is the merge of all contributions at `percentile` when
    /// every process contributed a profile, and otherwise it continues or stops the agreement.
    fn collect_contributions(
        &self,
        call: usize,
        own: Option<&[u8]>,
        percentile: u8,
    ) -> ProfileGuidedOptimizationRecord {
        let start = Instant::now();
        let mut profiles = own.map(|profile| vec![PjrtFeedbackDirectedProfile::from_bytes(profile.to_vec())]);

        for follower in &self.followers {
            let timeout = self.timeout.saturating_sub(start.elapsed());
            match self.receive(&format!("/profile/{call}/{follower}"), timeout) {
                Ok(Some(ProfileGuidedOptimizationRecord::Continue)) => profiles = None,
                Ok(Some(ProfileGuidedOptimizationRecord::Candidate { profile })) => {
                    if let Some(profiles) = &mut profiles {
                        profiles.push(PjrtFeedbackDirectedProfile::from_bytes(profile));
                    }
                }
                Ok(Some(
                    ProfileGuidedOptimizationRecord::Commit | ProfileGuidedOptimizationRecord::CommitCandidate { .. },
                )) => {
                    return ProfileGuidedOptimizationRecord::Abort {
                        reason: format!("the profile of process {follower} for call {call} is a commit"),
                    };
                }
                Ok(Some(ProfileGuidedOptimizationRecord::Abort { reason })) => {
                    return ProfileGuidedOptimizationRecord::Abort {
                        reason: format!("process {follower} stopped: {reason}"),
                    };
                }
                Ok(None) => {
                    return ProfileGuidedOptimizationRecord::Abort {
                        reason: format!(
                            "process {} published no profile for call {} within {:?}",
                            follower, call, self.timeout,
                        ),
                    };
                }
                Err(error) => {
                    return ProfileGuidedOptimizationRecord::Abort {
                        reason: format!("receiving the profile of process {follower} for call {call} failed: {error}"),
                    };
                }
            }
        }

        match profiles {
            None => ProfileGuidedOptimizationRecord::Continue,
            Some(profiles) => match PjrtFeedbackDirectedProfile::aggregated(profiles.as_slice(), percentile) {
                Ok(profile) => ProfileGuidedOptimizationRecord::Candidate { profile: profile.bytes().to_vec() },
                Err(error) => ProfileGuidedOptimizationRecord::Abort {
                    reason: format!("merging the profiles of the processes failed: {error}"),
                },
            },
        }
    }

    /// Waits for the vote of every follower under `vote_prefix` (i.e., `/vote` or `/init/vote`) within one timeout.
    /// Returns the reason why the candidate is rejected unless every follower voted to commit.
    fn collect_votes(&self, vote_prefix: &str) -> Result<(), String> {
        let start = Instant::now();
        for follower in &self.followers {
            let timeout = self.timeout.saturating_sub(start.elapsed());
            match self.receive(&format!("{vote_prefix}/{follower}"), timeout) {
                Ok(Some(ProfileGuidedOptimizationRecord::Commit)) => {}
                Ok(Some(ProfileGuidedOptimizationRecord::Abort { reason })) => {
                    return Err(format!("process {follower} voted to abort: {reason}"));
                }
                Ok(Some(
                    ProfileGuidedOptimizationRecord::Continue
                    | ProfileGuidedOptimizationRecord::Candidate { .. }
                    | ProfileGuidedOptimizationRecord::CommitCandidate { .. },
                )) => {
                    return Err(format!("the vote of process {follower} is neither a commit nor an abort"));
                }
                Ok(None) => return Err(format!("process {} published no vote within {:?}", follower, self.timeout)),
                Err(error) => return Err(format!("receiving the vote of process {follower} failed: {error}")),
            }
        }
        Ok(())
    }

    /// Resolves the decision under `decision_suffix` (i.e., `/decision` or `/init/decision`). A process that holds a
    /// `decision` publishes it, and a process that holds [`None`] waits for one and, when none arrives, publishes an
    /// abort. Either way the decision that the exchange holds afterwards is the one that counts. Returns the suffix of
    /// the committed candidate record, or the reason of an abort.
    ///
    /// # Errors
    ///
    /// Returns an error when the decision can be neither published nor read, or when it is not a decision. The caller
    /// must then not dispatch, because it cannot know what the other processes execute.
    fn resolve_decision(
        &self,
        decision_suffix: &str,
        decision: Option<ProfileGuidedOptimizationRecord>,
    ) -> Result<Result<String, String>, Error> {
        let timeout = self.timeout.saturating_mul(2);

        let decided = match decision {
            Some(decision) => self.publish(decision_suffix, &decision),
            None => match self.receive(decision_suffix, timeout) {
                Ok(Some(decision)) => Ok(decision),
                Ok(None) => {
                    let reason = format!("process {} published no decision within {:?}", self.leader, timeout);
                    self.publish(decision_suffix, &ProfileGuidedOptimizationRecord::Abort { reason })
                }
                Err(error) => {
                    let reason = format!("receiving the decision failed: {error}");
                    self.publish(decision_suffix, &ProfileGuidedOptimizationRecord::Abort { reason })
                }
            },
        };

        decided.and_then(ProfileGuidedOptimizationRecord::into_decision).map_err(|error| {
            ProgramError::InvalidArgument { message: format!("{UNREADABLE_DECISION_MESSAGE}: {error}") }.into()
        })
    }
}

impl Error {
    /// Returns whether profile-guided recompilation may succeed when a later call repeats it. A compilation cache
    /// that must share artifacts indicates this when its exchange did not supply one. A timeout or transport failure
    /// can go away, while an incompatible artifact and a failure that the leader published cannot.
    fn is_transient_recompilation_error(&self) -> bool {
        match self {
            Self::Core(error) => matches!(
                error.as_ref(),
                CoreError::Program(error) if error
                    .downcast_custom::<CompilationArtifactExchangeRequirementError>()
                    .is_some_and(|requirement| requirement.is_transient),
            ),
            Self::Pjrt(
                PjrtError::Unavailable { .. }
                | PjrtError::ResourceExhausted { .. }
                | PjrtError::DeadlineExceeded { .. }
                | PjrtError::Aborted { .. },
            )
            | Self::Io(_) => true,
            _ => false,
        }
    }
}

/// Returns the default PJRT [`ProfileOptions`] for capturing GPU instruction costs with HLO metadata.
pub(crate) fn default_gpu_profile_options() -> ProfileOptions {
    ProfileOptions {
        version: 1,
        device_type: ProfileDeviceType::Gpu as i32,
        host_tracing_level: 0,
        device_tracing_level: 1,
        python_tracing_level: 0,
        enable_hlo_proto: true,
        raise_error_on_start_failure: true,
        ..ProfileOptions::default()
    }
}

/// Creates and starts the GPU profiler for `client`.
fn start_gpu_profiler(client: &Client<'_>) -> Result<Profiler, PjrtError> {
    let profiler = client.profiler(&default_gpu_profile_options())?;
    profiler.start()?;
    Ok(profiler)
}

/// Validates that `client` can collect the profiles that profile-guided optimization recompiles with, which requires
/// a CUDA or ROCm platform and the PJRT profiler extension.
pub(crate) fn validate_profile_guided_client(client: &Client<'_>) -> Result<(), Error> {
    let platform_name = client.platform_name()?;
    if !platform_name.eq_ignore_ascii_case("cuda") && !platform_name.eq_ignore_ascii_case("rocm") {
        return Err(Error::Compilation(CompilationError::InvalidOptions {
            reason: format!(
                "profile-guided optimization requires a CUDA or ROCm PJRT platform, but found `{platform_name}`",
            ),
        }));
    }
    client.profiler_extension()?;
    Ok(())
}

/// Computes the key of the state of a program on one process in a [`ProfileGuidedOptimizationSingleProcessRegistry`],
/// which is the SHA-256 hash of `compilation_key` and `options`.
fn compute_single_process_state_key(
    compilation_key: &CompilationKey,
    options: ProfileGuidedOptimizationOptions,
) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(SINGLE_PROCESS_STATE_KEY_PREFIX);
    hasher.update((compilation_key.bytes().len() as u64).to_le_bytes());
    hasher.update(compilation_key.bytes());
    hasher.update((options.warmup_executions as u64).to_le_bytes());
    hasher.update((options.profile_count as u64).to_le_bytes());
    hasher.update((options.maximum_profile_attempts as u64).to_le_bytes());
    hasher.update([options.aggregation_percentile]);
    hasher.update(options.agreement_timeout.as_secs().to_le_bytes());
    hasher.update(options.agreement_timeout.subsec_nanos().to_le_bytes());
    hasher.update(options.profile_version.to_le_bytes());
    hasher.finalize().into()
}

/// Computes the key of the agreement of the processes of a program, which is the SHA-256 hash of `profile_key` and of
/// the identifier and the process index of every device of `mesh`. Meshes over different devices therefore never share
/// an agreement state or exchange records.
fn compute_agreement_key(profile_key: &[u8], mesh: &DeviceMesh) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update((profile_key.len() as u64).to_le_bytes());
    hasher.update(profile_key);
    let devices = mesh.devices();
    hasher.update((devices.len() as u64).to_le_bytes());
    for device in devices {
        hasher.update(&(device.id() as u64).to_le_bytes());
        hasher.update(&(device.process_index() as u64).to_le_bytes());
    }
    hasher.finalize().into()
}

/// Compiles `lowered_program` with `profile` through the compilation cache of `session`. Returns the compiled program
/// as the cache holds it, which handles of the same lowering can share, and that program rebound to `lowered_program`
/// and validated as a replacement of `baseline`.
fn compile_replacement(
    session: &Session,
    lowered_program: &LoweredProgram,
    baseline: &CompiledProgram,
    profile_version: i64,
    profile: &[u8],
) -> Result<(Arc<CompiledProgram>, Arc<CompiledProgram>), Error> {
    if profile.is_empty() {
        return Err(Error::Compilation(CompilationError::InvalidOptions {
            reason: "feedback-directed optimization profile cannot be empty".to_string(),
        }));
    }

    let profile = FeedbackDirectedProfile::new(profile).with_version(profile_version);
    let profiled_lowering = lowered_program.clone().with_feedback_directed_profile(profile);
    let compiled = session.compilation_cache().compile(session, &profiled_lowering)?;
    let rebound = validate_rebound_replacement(session, lowered_program, baseline, Arc::clone(&compiled))?;
    Ok((compiled, rebound))
}

/// Rebinds `compiled` to `lowered_program` and validates that `session` accepts it as a replacement of `baseline`.
fn validate_rebound_replacement(
    session: &Session,
    lowered_program: &LoweredProgram,
    baseline: &CompiledProgram,
    compiled: Arc<CompiledProgram>,
) -> Result<Arc<CompiledProgram>, Error> {
    let rebound = CompiledProgram::rebound_to(compiled, lowered_program);
    session.validate_program_replacement(baseline, &rebound)?;
    Ok(rebound)
}

/// Returns whether `exchange` covers its own process and every process in the sorted `processes` of a mesh that spans
/// several processes.
fn is_valid_profile_guided_exchange(exchange: &dyn CompilationArtifactExchange, processes: &[usize]) -> bool {
    let process_count = exchange.process_count();
    process_count > 1
        && exchange.process_index() < process_count
        && processes.last().is_none_or(|&process| process < process_count)
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::collections::HashMap;
    use std::sync::{Condvar, mpsc};
    use std::{fs, thread};

    use pretty_assertions::assert_eq;

    use ryft_core::{
        ArrayReference, ArrayType, CompilationArtifactExchangePolicy, CompilationCache, DataType, DeviceMesh,
        DiskCache, Print, ReferenceAddUpdate, ReferenceError, ReferenceRead, ReferenceType, Sin,
    };
    use ryft_pjrt::{
        BufferSpecification, BufferType, ClientOptions, CpuClientOptions, ExecutionFence, KeyValueStore,
        load_cpu_plugin,
    };

    #[cfg(feature = "cuda-13")]
    use ryft_core::{
        Dot, DotDimensionNumbers, LogicalMesh, MeshAxis, MeshAxisType, ParallelReduce, ReductionKind, ShardMapOptions,
        Sharding, ShardingDimension, shard_map,
    };
    #[cfg(feature = "cuda-13")]
    use ryft_pjrt::Client;

    use crate::compilation::functions::{CompiledFunction, compile, compile_statefully, stage};
    use crate::compilation::options::CompilationOptions;
    use crate::compilation::tests::OutputAssignmentFixture;
    use crate::distributed::tests::{run_cpu_processes, test_process};
    use crate::execution::tests::{ExecutionFailureInjection, inject_execution_failure};
    use crate::sessions::tests::{
        SkipProfileGuidedClientValidation, domain_mesh, f32_scalar, f32_vector, replicated_scalar_type,
        replicated_vector_type, shares_effect_scope,
    };
    use crate::tests::{cpu_client, hash_of, other_cpu_client, session_with_print_capture, values_to_bytes};
    use crate::{Array, DistributedRuntime, ExecutionError, Platform, Reference, Type};

    #[cfg(feature = "cuda-13")]
    use crate::FromPjrt;
    #[cfg(feature = "cuda-13")]
    use crate::compilation::functions::{ArrayCompilationTracer, CompiledFunctionDispatcher, jit};
    #[cfg(feature = "cuda-13")]
    use crate::distributed::tests::{run_as_cuda_rank, run_cuda_rank_pair};
    #[cfg(feature = "cuda-13")]
    use crate::sessions::tests::read_first_shard;
    #[cfg(feature = "cuda-13")]
    use crate::tests::cuda_client;

    use super::*;

    thread_local! {
        /// Optional error returned by the next attempt to start a GPU profiler on the current thread.
        static INJECTED_PROFILER_ERROR: Cell<Option<PjrtError>> = const { Cell::new(None) };
    }

    /// Starts a GPU profiler unless the current thread has an injected startup error.
    pub(super) fn start_gpu_profiler_with_injection(client: &Client<'_>) -> Result<Profiler, PjrtError> {
        match INJECTED_PROFILER_ERROR.with(Cell::take) {
            Some(error) => Err(error),
            None => start_gpu_profiler(client),
        }
    }

    impl ProfileGuidedProgram {
        /// Runs the checkpoint of the next call of the agreement of this program, as a call does before it claims its
        /// dispatch.
        fn checkpoint(&self) -> Result<(), Error> {
            let ProfileGuidedOptimizationState::MultiProcess(agreement_state) = &self.state.shared else {
                return Ok(());
            };
            let mut next_call = agreement_state.checkpoint.lock().unwrap();
            if agreement_state.is_settled() {
                return Ok(());
            }
            self.advance_agreement(agreement_state, &mut next_call)
        }

        /// Claims the dispatch of the next call and reports its submission right away, as a call does that PJRT
        /// accepts.
        fn claim_submitted_dispatch(
            &self,
            allow_profiling: bool,
        ) -> Result<(ProfileGuidedProgramDispatch, Arc<CompiledProgram>), Error> {
            self.claim_execution_dispatch(allow_profiling).map(|(dispatch, executable, call)| {
                call.submitted();
                (dispatch, executable)
            })
        }
    }

    impl ProfileGuidedOptimizationAgreement<'_> {
        /// Resolves the runtime decision on the candidate of `/proposal/0`, which a leader commits to with `Ok(())`
        /// and rejects with a reason.
        fn decide(&self, decision: Option<Result<(), String>>) -> Result<Result<(), String>, Error> {
            let decision = decision.map(|decision| match decision {
                Ok(()) => ProfileGuidedOptimizationRecord::CommitCandidate { suffix: "/proposal/0".to_string() },
                Err(reason) => ProfileGuidedOptimizationRecord::Abort { reason },
            });
            self.resolve_decision("/decision", decision).map(|decided| decided.map(|_| ()))
        }
    }

    /// Shared record store for [`TestExchange`] handles participating in one simulated job.
    #[derive(Default)]
    struct TestExchangeRecords {
        /// First record published for each key.
        entries: Mutex<HashMap<Vec<u8>, Vec<u8>>>,

        /// Condition variable notified whenever a new entry is inserted into [`Self::entries`].
        published: Condvar,
    }

    impl TestExchangeRecords {
        /// Inserts `value` under `key` unless an earlier entry already exists, notifying waiting receivers.
        fn insert(&self, key: Vec<u8>, value: Vec<u8>) {
            let mut entries = self.entries.lock().unwrap();
            if let std::collections::hash_map::Entry::Vacant(entry) = entries.entry(key) {
                entry.insert(value);
                self.published.notify_all();
            }
        }

        /// Returns a snapshot of all stored entries.
        fn snapshot(&self) -> HashMap<Vec<u8>, Vec<u8>> {
            self.entries.lock().unwrap().clone()
        }
    }

    /// Artifact exchange handle of one simulated process, whose records the handles of all simulated processes share.
    /// By default, receiving a key for which nothing was published times out right away without sleeping.
    struct TestExchange {
        /// Index of the simulated process that this handle belongs to.
        process_index: usize,

        /// Number of simulated processes.
        process_count: usize,

        /// Shared records across all handles of the simulated job.
        records: Arc<TestExchangeRecords>,

        /// Whether [`Self::receive`] waits up to `timeout` for a missing record to be published.
        wait_for_records: bool,

        /// Whether publishing through this handle fails.
        publish_fails: bool,

        /// Whether receiving through this handle fails.
        receive_fails: bool,

        /// Whether receiving through this handle always returns `Ok(None)`.
        receive_times_out: bool,
    }

    impl TestExchange {
        /// Creates the handle of process `process_index` among `process_count` processes that share `records`.
        fn new(process_index: usize, process_count: usize, records: Arc<TestExchangeRecords>) -> Self {
            Self {
                process_index,
                process_count,
                records,
                wait_for_records: false,
                publish_fails: false,
                receive_fails: false,
                receive_times_out: false,
            }
        }
    }

    impl CompilationArtifactExchange for TestExchange {
        fn process_index(&self) -> usize {
            self.process_index
        }

        fn process_count(&self) -> usize {
            self.process_count
        }

        fn publish(&self, key: &[u8], artifact: &[u8]) -> Result<(), CompilationArtifactExchangeError> {
            if self.publish_fails {
                return Err(CompilationArtifactExchangeError::Failed {
                    message: "expected publish failure".to_string(),
                });
            }
            self.records.insert(key.to_vec(), artifact.to_vec());
            Ok(())
        }

        fn receive(&self, key: &[u8], timeout: Duration) -> Result<Option<Vec<u8>>, CompilationArtifactExchangeError> {
            if self.receive_fails {
                return Err(CompilationArtifactExchangeError::Failed {
                    message: "expected receive failure".to_string(),
                });
            }
            if self.receive_times_out {
                return Ok(None);
            }
            let mut entries = self.records.entries.lock().unwrap();
            if let Some(record) = entries.get(key) {
                return Ok(Some(record.clone()));
            }
            if !self.wait_for_records || timeout.is_zero() {
                return Ok(None);
            }
            let start = Instant::now();
            loop {
                let remaining = timeout.saturating_sub(start.elapsed());
                if remaining.is_zero() {
                    return Ok(entries.get(key).cloned());
                }
                let (next_entries, result) = self.records.published.wait_timeout(entries, remaining).unwrap();
                entries = next_entries;
                if let Some(record) = entries.get(key) {
                    return Ok(Some(record.clone()));
                }
                if result.timed_out() {
                    return Ok(None);
                }
            }
        }
    }

    /// Returns the serialized OpenXLA profile (i.e., a `ProfiledInstructionsProto`) that assigns each instruction name
    /// of `costs` its cost in microseconds.
    fn instruction_costs(costs: &[(&str, f64)]) -> Vec<u8> {
        let mut profile = Vec::new();
        for (name, cost) in costs {
            let mut instruction = vec![0x0a, name.len() as u8];
            instruction.extend_from_slice(name.as_bytes());
            instruction.push(0x11);
            instruction.extend_from_slice(&cost.to_le_bytes());
            profile.extend_from_slice(&[0x0a, instruction.len() as u8]);
            profile.extend_from_slice(&instruction);
        }
        profile
    }

    /// Returns a compiled baseline and its lowering with one device assigned to `other_process`. The executable is
    /// compiled on the two local devices and used only to construct a lifecycle for testing process agreement.
    fn profile_agreement_programs(session: &Session, other_process: usize) -> (Arc<CompiledProgram>, LoweredProgram) {
        let local_mesh = domain_mesh(session.client(), "x", 2);
        let devices = local_mesh.devices();
        let mesh = DeviceMesh::new(
            local_mesh.logical_mesh().clone(),
            vec![devices[0], Device::new(devices[1].id(), other_process)],
        )
        .unwrap();
        let lowered = stage::<ArrayType, ArrayType, _>(
            |input| input.sin().unwrap(),
            replicated_vector_type(&local_mesh, 4),
            CompilationOptions::new(local_mesh),
        )
        .unwrap()
        .into_inner()
        .lower(session)
        .unwrap();
        let baseline = session.compile_program(lowered.lowered_program()).unwrap().with_mesh(mesh.clone());
        (Arc::new(baseline), lowered.lowered_program().clone().with_mesh(mesh))
    }

    /// Executes a profile-guided function six times on this rank of the two-rank CUDA job of `runtime`, asserting the
    /// outputs and the phase in `expected_phases` after every call, and `expected_statistics` and
    /// `expected_compilations` compilations of this rank at the end. The function is the only specialization of a
    /// dispatcher of a session whose policy is `options` when `dispatched` is `true`, and a compiled function that is
    /// given `options` otherwise. The session takes part in the job of `runtime` without sharing compiled artifacts,
    /// as in JAX, so every rank compiles every program itself and the records of the agreement go through an artifact
    /// exchange of `runtime`. The function performs three independent all-reduces along `x` with different sizes and
    /// reductions, one of which follows two matrix products, so the latency hiding scheduler is free to order them
    /// differently in the baseline and the optimized executable. Ranks that executed different executables for one
    /// call would issue the collectives in different orders, and would then hang or exchange the wrong values.
    #[cfg(feature = "cuda-13")]
    fn execute_profile_guided_function_on_cuda_rank<const CALLS: usize>(
        runtime: &DistributedRuntime,
        client: &'static Client<'static>,
        options: ProfileGuidedOptimizationOptions,
        dispatched: bool,
        expected_phases: [ProfileGuidedOptimizationPhase; CALLS],
        expected_statistics: ProfileGuidedOptimizationStatistics,
        expected_compilations: u64,
    ) {
        let devices = client
            .devices()
            .unwrap()
            .iter()
            .map(|device| Device::from_pjrt(device).unwrap())
            .collect::<Vec<_>>();
        let builder = Session::builder().client(client).distributed_runtime(runtime.clone());
        let builder = if dispatched { builder.profile_guided_optimization(options) } else { builder };
        let session = builder.build().unwrap();
        let manual_mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let mesh = DeviceMesh::new(manual_mesh.clone(), devices).unwrap();
        let sharded = Sharding::new(manual_mesh.clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let sharded_rows = Sharding::new(
            manual_mesh.clone(),
            vec![ShardingDimension::sharded(["x"]), ShardingDimension::replicated()],
        )
        .unwrap();
        let shardings = (sharded_rows.clone(), sharded.clone(), sharded.clone());
        let (matrix_size, small_size, medium_size) = (384usize, 8usize, 65536usize);
        let vector_type =
            |size: usize| ArrayType::new_static(DataType::F32, [2 * size]).with_sharding(sharded.clone()).unwrap();
        let input_types = (
            ArrayType::new_static(DataType::F32, [2 * matrix_size, matrix_size])
                .with_sharding(sharded_rows)
                .unwrap(),
            vector_type(small_size),
            vector_type(medium_size),
        );
        let reduce = |inputs: (ArrayCompilationTracer, ArrayCompilationTracer, ArrayCompilationTracer)| {
            shard_map(
                |(matrix, small, medium)| {
                    let product = matrix.dot(&matrix, &DotDimensionNumbers::matmul())?;
                    let product = product.dot(&matrix, &DotDimensionNumbers::matmul())?;
                    Ok((
                        product.parallel_reduce(ReductionKind::Sum, "x")?,
                        small.parallel_reduce(ReductionKind::Max, "x")?,
                        (medium.clone() + medium).parallel_reduce(ReductionKind::Min, "x")?,
                    ))
                },
                inputs,
                manual_mesh.clone(),
                shardings.clone(),
                shardings.clone(),
                ShardMapOptions::new(),
            )
            .unwrap()
        };
        type Types = (ArrayType, ArrayType, ArrayType);

        // Constructing the dispatcher traces nothing, so it costs nothing when the compiled function is executed.
        let dispatcher: CompiledFunctionDispatcher<(), Types, Types, _> =
            jit(|(), inputs| Ok::<_, Error>(reduce(inputs)), &session, CompilationOptions::new(mesh.clone()));
        let function = if dispatched {
            None
        } else {
            let compiled: CompiledFunction<Types, Types> =
                compile(reduce, input_types.clone(), &session, CompilationOptions::new(mesh.clone())).unwrap();
            Some(compiled.profile_guided(&session, options).unwrap())
        };

        // Every element of the matrix block of rank `r` is `r + 1`, so the cube of each block has the elements
        // `(r + 1)^3 * 384^2` and their sum is `9 * 384^2`. Element `i` of the small input is `7i % 11`, element `i` of
        // the medium input is `13i % 17`, and rank `r` holds the elements `r * size + j` of each of them.
        let matrix_values = (0..2 * matrix_size * matrix_size)
            .map(|index| (index / (matrix_size * matrix_size) + 1) as f32)
            .collect::<Vec<_>>();
        let small_values = (0..2 * small_size).map(|index| (7 * index % 11) as f32).collect::<Vec<_>>();
        let medium_values = (0..2 * medium_size).map(|index| (13 * index % 17) as f32).collect::<Vec<_>>();
        let input = |r#type: ArrayType, values: &[f32]| {
            Array::from_host_buffer(&session, r#type, mesh.clone(), None, values_to_bytes::<f32>(values)).unwrap()
        };
        let inputs = (
            input(input_types.0.clone(), &matrix_values),
            input(input_types.1.clone(), &small_values),
            input(input_types.2.clone(), &medium_values),
        );
        let expected_product = vec![9.0 * (matrix_size * matrix_size) as f32; matrix_size * matrix_size];
        let expected_small = (0..small_size)
            .map(|index| small_values[index].max(small_values[small_size + index]))
            .collect::<Vec<_>>();
        let expected_medium = (0..medium_size)
            .map(|index| 2.0 * medium_values[index].min(medium_values[medium_size + index]))
            .collect::<Vec<_>>();
        let mut statistics = ProfileGuidedOptimizationStatistics::default();
        for (call, expected_phase) in expected_phases.iter().enumerate() {
            let (product, small, medium) = match &function {
                Some(function) => function.execute(&session, inputs.clone()).unwrap(),
                None => dispatcher.execute((), inputs.clone()).unwrap(),
            };
            assert!(read_first_shard::<f32>(client, &product) == expected_product, "call {call}");
            assert_eq!(read_first_shard::<f32>(client, &small), expected_small, "call {call}");
            assert!(read_first_shard::<f32>(client, &medium) == expected_medium, "call {call}");
            let phase = match &function {
                Some(function) => {
                    let (phase, function_statistics) = function.profile_guided_optimization().unwrap();
                    statistics = function_statistics;
                    phase
                }
                None => {
                    let specializations = dispatcher.profile_guided_specializations();
                    let [(phase, specialization_statistics)] = specializations.try_into().unwrap();
                    statistics = specialization_statistics;
                    phase
                }
            };
            assert_eq!(&phase, expected_phase, "call {call}");
        }
        assert_eq!(statistics, expected_statistics);

        // Nothing went through the artifact exchange of the compilation cache.
        let statistics = session.compilation_cache().statistics();
        assert_eq!(
            (
                statistics.compilations,
                statistics.exchange_publishes,
                statistics.exchange_waits,
                statistics.exchange_hits,
                statistics.exchange_timeouts,
            ),
            (expected_compilations, 0, 0, 0, 0),
        );
    }

    #[test]
    fn test_profile_guided_optimization_options_new() {
        let options = ProfileGuidedOptimizationOptions::new(2, 3).unwrap();
        assert_eq!(options.warmup_executions(), 1);
        assert_eq!(options.profile_count(), 2);
        assert_eq!(options.maximum_profile_attempts(), 3);
        assert_eq!(options.aggregation_percentile(), 90);
        assert_eq!(options.agreement_timeout(), Duration::from_secs(20 * 60));
        assert_eq!(options.profile_version(), 0);
        assert_eq!(options.clone(), options);
        assert!(!format!("{options:?}").is_empty());

        // Equal bounds and `Default` are valid, and equal policies hash identically in maps.
        let equal_bounds = ProfileGuidedOptimizationOptions::new(1, 1).unwrap();
        assert_eq!((equal_bounds.profile_count(), equal_bounds.maximum_profile_attempts()), (1, 1));
        assert_ne!(equal_bounds, options);
        assert_ne!(hash_of(&equal_bounds), hash_of(&options));
        assert_eq!(ProfileGuidedOptimizationOptions::default(), ProfileGuidedOptimizationOptions::new(3, 5).unwrap());
        let entries = HashMap::from([(options, 7)]);
        assert_eq!(entries.get(&ProfileGuidedOptimizationOptions::new(2, 3).unwrap()), Some(&7));
        assert_eq!(entries.get(&equal_bounds), None);
    }

    #[test]
    fn test_profile_guided_optimization_options_with_warmup_executions() {
        let options = ProfileGuidedOptimizationOptions::new(2, 3).unwrap();
        let zero = options.with_warmup_executions(0);
        assert_eq!(zero.warmup_executions(), 0);
        assert_ne!(zero, options);
        assert_ne!(hash_of(&zero), hash_of(&options));

        let four = options.with_warmup_executions(4);
        assert_eq!(four.warmup_executions(), 4);
        assert_ne!(four, zero);
    }

    #[test]
    fn test_profile_guided_optimization_options_new_rejects_unreachable_profiling_policies() {
        assert!(matches!(
            ProfileGuidedOptimizationOptions::new(0, 0),
            Err(Error::Compilation(CompilationError::InvalidOptions { reason }))
                if reason == "`profile_count` must be greater than zero",
        ));
        assert!(matches!(
            ProfileGuidedOptimizationOptions::new(0, 1),
            Err(Error::Compilation(CompilationError::InvalidOptions { reason }))
                if reason == "`profile_count` must be greater than zero",
        ));
        assert!(matches!(
            ProfileGuidedOptimizationOptions::new(2, 1),
            Err(Error::Compilation(CompilationError::InvalidOptions { reason }))
                if reason == "`maximum_profile_attempts` must be at least `profile_count`",
        ));
    }

    #[test]
    fn test_profile_guided_optimization_options_with_aggregation_percentile() {
        let options = ProfileGuidedOptimizationOptions::new(1, 1).unwrap();
        let zero = options.with_aggregation_percentile(0).unwrap();
        assert_eq!(zero.aggregation_percentile(), 0);
        assert_ne!(zero, options);
        assert_ne!(hash_of(&zero), hash_of(&options));

        let maximum = options.with_aggregation_percentile(100).unwrap();
        assert_eq!(maximum.aggregation_percentile(), 100);
        assert_ne!(maximum, zero);

        assert!(matches!(
            options.with_aggregation_percentile(101),
            Err(Error::Compilation(CompilationError::InvalidOptions { reason }))
                if reason == "`percentile` must be in `0..=100`",
        ));
    }

    #[test]
    fn test_profile_guided_optimization_options_with_agreement_timeout() {
        let options = ProfileGuidedOptimizationOptions::new(1, 1).unwrap();
        let zero = options.with_agreement_timeout(Duration::ZERO);
        assert_eq!(zero.agreement_timeout(), Duration::ZERO);
        assert_ne!(zero, options);
        assert_ne!(hash_of(&zero), hash_of(&options));

        let unbounded = options.with_agreement_timeout(Duration::MAX);
        assert_eq!(unbounded.agreement_timeout(), Duration::MAX);
        assert_ne!(unbounded, zero);
    }

    #[test]
    fn test_profile_guided_optimization_options_with_profile_version() {
        let options = ProfileGuidedOptimizationOptions::new(1, 1).unwrap();
        let negative = options.with_profile_version(-1);
        assert_eq!(negative.profile_version(), -1);
        assert_ne!(negative, options);
        assert_ne!(hash_of(&negative), hash_of(&options));

        let versioned = options.with_profile_version(7);
        assert_eq!(versioned.profile_version(), 7);
        assert_ne!(versioned, negative);
    }

    #[test]
    fn test_profile_guided_optimization_phase() {
        let profiling = ProfileGuidedOptimizationPhase::Profiling {
            profiles_collected: 1,
            profile_attempts: 2,
            profile_in_flight: true,
            last_failure: Some("transient".to_string()),
        };
        let compiling = ProfileGuidedOptimizationPhase::Compiling { profiles_collected: 2, profile_attempts: 3 };
        let optimized = ProfileGuidedOptimizationPhase::Optimized { profiles_collected: 2, profile_attempts: 3 };
        let failed = ProfileGuidedOptimizationPhase::Failed {
            profiles_collected: 1,
            profile_attempts: 4,
            reason: "stopped".to_string(),
        };

        assert_eq!(profiling.counts(), (1, 2));
        assert_eq!(compiling.counts(), (2, 3));
        assert_eq!(optimized.counts(), (2, 3));
        assert_eq!(failed.counts(), (1, 4));
        assert_eq!(profiling.clone(), profiling);
        assert_ne!(compiling, optimized);
        assert!(!format!("{failed:?}").is_empty());
    }

    #[test]
    fn test_profile_guided_optimization_statistics() {
        let empty = ProfileGuidedOptimizationStatistics::default();
        assert_eq!(empty.executions(), 0);
        assert_eq!(empty.baseline_executions(), 0);
        assert_eq!(empty.warmup_executions(), 0);
        assert_eq!(empty.profile_attempts(), 0);
        assert_eq!(empty.deferred_profile_attempts(), 0);
        assert_eq!(empty.optimized_executions(), 0);
        assert_eq!(empty.profiling_failures(), 0);
        assert_eq!(empty.recompilations(), 0);
        assert_eq!(empty.recompilation_failures(), 0);
        assert_eq!(empty.executable_replacements(), 0);
        assert_eq!(empty.profile_restoration_hits(), 0);
        assert_eq!(empty.profile_restoration_misses(), 0);
        assert_eq!(empty.profile_restoration_failures(), 0);
        assert_eq!(empty.persisted_profiles(), 0);
        assert_eq!(empty.profile_persistence_failures(), 0);

        let populated = ProfileGuidedOptimizationStatistics {
            executions: 1,
            baseline_executions: 2,
            warmup_executions: 14,
            profile_attempts: 3,
            deferred_profile_attempts: 15,
            optimized_executions: 4,
            profiling_failures: 5,
            recompilations: 6,
            recompilation_failures: 7,
            executable_replacements: 8,
            profile_restoration_hits: 9,
            profile_restoration_misses: 10,
            profile_restoration_failures: 11,
            persisted_profiles: 12,
            profile_persistence_failures: 13,
        };
        assert_eq!(populated.executions(), 1);
        assert_eq!(populated.baseline_executions(), 2);
        assert_eq!(populated.warmup_executions(), 14);
        assert_eq!(populated.profile_attempts(), 3);
        assert_eq!(populated.deferred_profile_attempts(), 15);
        assert_eq!(populated.optimized_executions(), 4);
        assert_eq!(populated.profiling_failures(), 5);
        assert_eq!(populated.recompilations(), 6);
        assert_eq!(populated.recompilation_failures(), 7);
        assert_eq!(populated.executable_replacements(), 8);
        assert_eq!(populated.profile_restoration_hits(), 9);
        assert_eq!(populated.profile_restoration_misses(), 10);
        assert_eq!(populated.profile_restoration_failures(), 11);
        assert_eq!(populated.persisted_profiles(), 12);
        assert_eq!(populated.profile_persistence_failures(), 13);
        assert_eq!(populated.clone(), populated);
        assert_ne!(populated, empty);
        assert!(!format!("{populated:?}").is_empty());
    }

    #[test]
    fn test_compiled_function_profile_guided() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let ordinary_session = Session::builder().client(client).build().unwrap();
        let bypass_session = Session::builder()
            .client(client)
            .profile_guided_optimization(ProfileGuidedOptimizationOptions::default())
            .without_profile_guided_client_validation()
            .build()
            .unwrap();
        let foreign_session = Session::builder().client(other_cpu_client(1)).build().unwrap();
        let input_type = replicated_vector_type(&mesh, 2);
        let compiled: CompiledFunction<ArrayType, ArrayType> = compile(
            |input| input.sin().unwrap(),
            input_type.clone(),
            &bypass_session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();

        // A foreign client session is rejected before options or platform validation.
        assert!(matches!(
            compiled.profile_guided(&foreign_session, ProfileGuidedOptimizationOptions::default()),
            Err(Error::Execution(ExecutionError::ExecutableClientMismatch)),
        ));

        // A baseline function that already carries a feedback-directed profile is rejected.
        let profiled: CompiledFunction<ArrayType, ArrayType> = compile(
            |input| input.sin().unwrap(),
            input_type.clone(),
            &bypass_session,
            CompilationOptions::new(mesh.clone())
                .with_feedback_directed_profile(FeedbackDirectedProfile::new(instruction_costs(&[("sine.1", 1.0)]))),
        )
        .unwrap();
        assert!(matches!(
            profiled.profile_guided(&bypass_session, ProfileGuidedOptimizationOptions::default()),
            Err(Error::Compilation(CompilationError::InvalidOptions { reason }))
                if reason == "profile-guided optimization requires an unprofiled baseline",
        ));

        // A baseline function that already carries a lifecycle is rejected.
        let guided: CompiledFunction<ArrayType, ArrayType> = compile(
            |input| input.sin().unwrap(),
            input_type,
            &bypass_session,
            CompilationOptions::new(mesh).with_profile_guided_optimization(ProfileGuidedOptimizationOptions::default()),
        )
        .unwrap();
        assert!(matches!(
            guided.profile_guided(&bypass_session, ProfileGuidedOptimizationOptions::default()),
            Err(Error::Compilation(CompilationError::InvalidOptions { reason }))
                if reason == "the function already follows a profile-guided optimization lifecycle",
        ));

        // Ordinary non-GPU clients cannot collect instruction-cost profiles.
        assert!(matches!(
            compiled.profile_guided(&ordinary_session, ProfileGuidedOptimizationOptions::default()),
            Err(Error::Compilation(CompilationError::InvalidOptions { reason }))
                if reason == "profile-guided optimization requires a CUDA or ROCm PJRT platform, but found `cpu`",
        ));

        // With client validation bypassed for unit testing, `profile_guided` returns an `ExecutableFunction` backed by
        // the shared lifecycle.
        let options = ProfileGuidedOptimizationOptions::new(2, 4).unwrap();
        let executable = compiled.profile_guided(&bypass_session, options).unwrap();
        assert_eq!(
            executable.profile_guided_optimization(),
            Some((
                ProfileGuidedOptimizationPhase::Profiling {
                    profiles_collected: 0,
                    profile_attempts: 0,
                    profile_in_flight: false,
                    last_failure: None,
                },
                ProfileGuidedOptimizationStatistics::default(),
            )),
        );
    }

    #[cfg(feature = "cuda-13")]
    #[test]
    fn test_profile_guided_function_execute() {
        let client = cuda_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let input_type = replicated_vector_type(&mesh, 4);
        let options = ProfileGuidedOptimizationOptions::new(2, 4).unwrap();
        let compiled: CompiledFunction<ArrayType, ArrayType> =
            compile(|input| input.sin().unwrap(), input_type.clone(), &session, CompilationOptions::new(mesh.clone()))
                .unwrap();
        let function = compiled.profile_guided(&session, options).unwrap();
        let cloned = function.clone();
        assert_eq!(
            function.profile_guided_optimization(),
            Some((
                ProfileGuidedOptimizationPhase::Profiling {
                    profiles_collected: 0,
                    profile_attempts: 0,
                    profile_in_flight: false,
                    last_failure: None,
                },
                ProfileGuidedOptimizationStatistics::default(),
            )),
        );

        // Call 0 runs unprofiled warmup, calls 1 and 2 profile the baseline, call 2 recompiles before returning, and
        // Calls 3 and 4 execute the optimized executable. Clones share the lifecycle.
        let values = [0.0f32, 0.5, 1.0, 1.5];
        for _ in 0..5 {
            let input = Array::from_host_buffer(
                &session,
                input_type.clone(),
                mesh.clone(),
                None,
                values_to_bytes::<f32>(&values).as_slice(),
            )
            .unwrap();
            let output = read_first_shard::<f32>(client, &function.execute(&session, input).unwrap());
            assert_eq!(output.len(), values.len());
            for (actual, value) in output.iter().zip(values) {
                assert!((actual - value.sin()).abs() < 1e-5, "got {actual}, expected ~{}", value.sin());
            }
        }
        let expected_phase = ProfileGuidedOptimizationPhase::Optimized { profiles_collected: 2, profile_attempts: 2 };
        let expected_statistics = ProfileGuidedOptimizationStatistics {
            executions: 5,
            baseline_executions: 3,
            warmup_executions: 1,
            profile_attempts: 2,
            optimized_executions: 2,
            recompilations: 1,
            executable_replacements: 1,
            ..ProfileGuidedOptimizationStatistics::default()
        };
        assert_eq!(function.profile_guided_optimization(), Some((expected_phase.clone(), expected_statistics)));
        assert_eq!(cloned.profile_guided_optimization(), Some((expected_phase, expected_statistics)));
        assert_eq!(function.input_types(), compiled.executable().input_types());
        assert_eq!(function.output_types(), std::slice::from_ref(&input_type));
    }

    #[cfg(feature = "cuda-13")]
    #[test]
    fn test_profile_guided_function_execute_chained_contention_and_send_fence_on_cuda() {
        let client = cuda_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let input_type = replicated_vector_type(&mesh, 4);
        let options = ProfileGuidedOptimizationOptions::new(1, 2).unwrap();
        let compiled: CompiledFunction<ArrayType, ArrayType> =
            compile(|input| input.clone() + input, input_type.clone(), &session, CompilationOptions::new(mesh.clone()))
                .unwrap();
        let function = compiled.profile_guided(&session, options).unwrap();

        // Tight chained `state = f.execute(&session, state)` loop across warmup, contended `Error::Unavailable`
        // deferral (holding a live `Profiler` lease), profile capture + inline recompilation, and an uncompleted
        // cross-host `send_fence`.
        let (pending_event, _pending_promise) = client.event(()).unwrap();
        let mut state = Array::from_host_buffer(
            &session,
            input_type,
            mesh,
            None,
            values_to_bytes::<f32>(&[1.0, 2.0, 3.0, 4.0]).as_slice(),
        )
        .unwrap()
        .with_send_fence(ExecutionFence::new(vec![pending_event]));

        // Call 0: Warmup completes despite the uncompleted `send_fence` on `state`.
        state = function.execute(&session, state).unwrap();
        assert_eq!(function.profile_guided_optimization().unwrap().1.warmup_executions(), 1);

        // Hold an external `Profiler` lease so call 1 observes real `Error::Unavailable` contention and defers without
        // burning `profile_attempts`.
        let held_profiler = client.profiler(&default_gpu_profile_options()).unwrap();
        let (second_event, _second_promise) = client.event(()).unwrap();
        state = function.execute(&session, state.with_send_fence(ExecutionFence::new(vec![second_event]))).unwrap();
        assert_eq!(function.profile_guided_optimization().unwrap().1.deferred_profile_attempts(), 1);
        assert_eq!(function.profile_guided_optimization().unwrap().1.profile_attempts(), 0);
        drop(held_profiler);

        // Call 2 captures the profile and recompiles inline; call 3 runs the `Optimized` executable.
        state = function.execute(&session, state).unwrap();
        state = function.execute(&session, state).unwrap();
        assert_eq!(read_first_shard::<f32>(client, &state), vec![16.0, 32.0, 48.0, 64.0]);
        assert_eq!(
            function.profile_guided_optimization(),
            Some((
                ProfileGuidedOptimizationPhase::Optimized { profiles_collected: 1, profile_attempts: 1 },
                ProfileGuidedOptimizationStatistics {
                    executions: 4,
                    baseline_executions: 3,
                    warmup_executions: 1,
                    profile_attempts: 1,
                    deferred_profile_attempts: 1,
                    optimized_executions: 1,
                    recompilations: 1,
                    executable_replacements: 1,
                    ..ProfileGuidedOptimizationStatistics::default()
                },
            )),
        );
    }

    // Worker of `test_profile_guided_function_execute_on_two_cuda_processes`, which returns immediately unless that
    // test launched it as one of its two ranks. Both ranks warm up on call 0, profile calls 1 and 2, and agree at the
    // checkpoint of call 3, executing the optimized executable from call 3 onwards.
    #[cfg(feature = "cuda-13")]
    #[test]
    #[ignore = "entry point of a process of a multi-process test"]
    fn test_profile_guided_function_execute_cuda_process_helper() {
        run_as_cuda_rank(|runtime, client| {
            let profiling = |profiles| ProfileGuidedOptimizationPhase::Profiling {
                profiles_collected: profiles,
                profile_attempts: profiles,
                profile_in_flight: false,
                last_failure: None,
            };
            let compiling = |profiles| ProfileGuidedOptimizationPhase::Compiling {
                profiles_collected: profiles,
                profile_attempts: profiles,
            };
            let optimized = |profiles| ProfileGuidedOptimizationPhase::Optimized {
                profiles_collected: profiles,
                profile_attempts: profiles,
            };
            execute_profile_guided_function_on_cuda_rank(
                runtime,
                client,
                ProfileGuidedOptimizationOptions::new(2, 4).unwrap().with_agreement_timeout(Duration::from_secs(60)),
                false,
                [profiling(0), profiling(1), compiling(2), optimized(2), optimized(2), optimized(2)],
                ProfileGuidedOptimizationStatistics {
                    executions: 6,
                    baseline_executions: 3,
                    warmup_executions: 1,
                    profile_attempts: 2,
                    optimized_executions: 3,
                    recompilations: 1,
                    executable_replacements: 1,
                    ..ProfileGuidedOptimizationStatistics::default()
                },
                2,
            );
        });
    }

    #[cfg(feature = "cuda-13")]
    #[test]
    #[ignore = "requires one CUDA GPU with NCCL multi-rank support and CUDA MPS"]
    fn test_profile_guided_function_execute_on_two_cuda_processes() {
        // The ranks switch executables at the same call, so they always issue the collectives in the same order.
        run_cuda_rank_pair("compilation::profiling::tests::test_profile_guided_function_execute_cuda_process_helper");
    }

    // Worker of `test_profile_guided_function_execute_aborts_on_two_cuda_processes`, which returns immediately unless
    // that test launched it as one of its two ranks. Rank 1 aggregates at another percentile, so the records of the two
    // ranks have different keys and neither rank receives a record of the other. At call 0, rank 1 times out waiting
    // for `/init` on its own key and settles on the baseline immediately, while rank 0 profiles its first two calls and
    // times out waiting for rank 1's contribution at call 2. Both ranks execute the baseline on every call.
    #[cfg(feature = "cuda-13")]
    #[test]
    #[ignore = "entry point of a process of a multi-process test"]
    fn test_profile_guided_function_execute_aborts_cuda_process_helper() {
        run_as_cuda_rank(|runtime, client| {
            let rank = client.process_index().unwrap();
            let options =
                ProfileGuidedOptimizationOptions::new(2, 4).unwrap().with_agreement_timeout(Duration::from_secs(5));
            let profiling = |profiles| ProfileGuidedOptimizationPhase::Profiling {
                profiles_collected: profiles,
                profile_attempts: profiles,
                profile_in_flight: false,
                last_failure: None,
            };
            let compiling = ProfileGuidedOptimizationPhase::Compiling { profiles_collected: 2, profile_attempts: 2 };
            let leader_failed = ProfileGuidedOptimizationPhase::Failed {
                profiles_collected: 2,
                profile_attempts: 2,
                reason: "process 1 published no profile for call 3 within 5s".to_string(),
            };
            let follower_failed = ProfileGuidedOptimizationPhase::Failed {
                profiles_collected: 0,
                profile_attempts: 0,
                reason: "process 0 published no initial record within 5s".to_string(),
            };
            let expected_phases = if rank == 0 {
                [profiling(0), profiling(1), compiling, leader_failed.clone(), leader_failed.clone(), leader_failed]
            } else {
                [
                    follower_failed.clone(),
                    follower_failed.clone(),
                    follower_failed.clone(),
                    follower_failed.clone(),
                    follower_failed.clone(),
                    follower_failed,
                ]
            };
            let expected_statistics = ProfileGuidedOptimizationStatistics {
                executions: 6,
                baseline_executions: 6,
                warmup_executions: if rank == 0 { 1 } else { 0 },
                profile_attempts: if rank == 0 { 2 } else { 0 },
                recompilation_failures: 1,
                ..ProfileGuidedOptimizationStatistics::default()
            };
            execute_profile_guided_function_on_cuda_rank(
                runtime,
                client,
                [options, options.with_aggregation_percentile(50).unwrap()][rank],
                false,
                expected_phases,
                expected_statistics,
                1,
            );
        });
    }

    #[cfg(feature = "cuda-13")]
    #[test]
    #[ignore = "requires one CUDA GPU with NCCL multi-rank support and CUDA MPS"]
    fn test_profile_guided_function_execute_aborts_on_two_cuda_processes() {
        run_cuda_rank_pair(
            "compilation::profiling::tests::test_profile_guided_function_execute_aborts_cuda_process_helper",
        );
    }

    #[test]
    fn test_profile_guided_program_new() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let directory = tempfile::tempdir().unwrap();
        let session = Session::builder().client(client).build().unwrap();
        let cached_session = Session::builder()
            .client(client)
            .disk_cache(DiskCache::open(directory.path()).unwrap())
            .build()
            .unwrap();
        let input_type = replicated_vector_type(&mesh, 4);
        let options = ProfileGuidedOptimizationOptions::new(2, 3).unwrap();
        let lowered_program =
            stage::<ArrayType, ArrayType, _>(|input| input.sin().unwrap(), input_type, CompilationOptions::new(mesh))
                .unwrap()
                .into_inner()
                .lower(&session)
                .unwrap()
                .lowered_program()
                .clone();
        let program = |session: &Session| {
            let baseline = session.compilation_cache().compile(session, &lowered_program).unwrap();
            ProfileGuidedProgram::new(session.clone(), baseline, lowered_program.clone(), options).unwrap()
        };
        let profiling = ProfileGuidedOptimizationPhase::Profiling {
            profiles_collected: 0,
            profile_attempts: 0,
            profile_in_flight: false,
            last_failure: None,
        };

        // A new lifecycle profiles its baseline, and a session without a disk cache looks up no persisted profile.
        let unrestored = program(&session);
        assert_eq!(unrestored.options(), options);
        assert_eq!(unrestored.phase(), profiling);
        assert_eq!(unrestored.statistics(), ProfileGuidedOptimizationStatistics::default());
        assert!(unrestored.state.shared.profile_key().is_none());

        // A session with a disk cache looks up the persisted profile, which the cache does not hold yet.
        let missed = program(&cached_session);
        assert_eq!(missed.phase(), profiling);
        assert_eq!(
            missed.statistics(),
            ProfileGuidedOptimizationStatistics {
                profile_restoration_misses: 1,
                ..ProfileGuidedOptimizationStatistics::default()
            },
        );
        let key = missed.state.shared.profile_key().unwrap().to_vec();
        drop(missed);

        // An unusable persisted profile records a restoration failure and falls back to profiling.
        let disk_cache = cached_session.compilation_cache().disk_cache().unwrap();
        disk_cache.put_auxiliary(PROFILE_CACHE_NAMESPACE, &key, &[]).unwrap();
        let fallback = program(&cached_session);
        assert_eq!(
            fallback.phase(),
            ProfileGuidedOptimizationPhase::Profiling {
                profiles_collected: 0,
                profile_attempts: 0,
                profile_in_flight: false,
                last_failure: Some(
                    "persisted profile restoration failed: invalid compilation options: feedback-directed \
                     optimization profile cannot be empty"
                        .to_string(),
                ),
            },
        );
        assert_eq!(
            fallback.statistics(),
            ProfileGuidedOptimizationStatistics {
                profile_restoration_failures: 1,
                ..ProfileGuidedOptimizationStatistics::default()
            },
        );
        drop(fallback);

        // A persisted profile is compiled and installed right away, and a second live handle shares the active state.
        disk_cache
            .put_auxiliary(PROFILE_CACHE_NAMESPACE, &key, &instruction_costs(&[("sine.1", 4.0)]))
            .unwrap();
        let restored = program(&cached_session);
        let shared = program(&cached_session);
        assert_eq!(
            restored.phase(),
            ProfileGuidedOptimizationPhase::Optimized { profiles_collected: 0, profile_attempts: 0 },
        );
        assert_eq!(shared.phase(), restored.phase());
        assert_eq!(
            restored.statistics(),
            ProfileGuidedOptimizationStatistics {
                executable_replacements: 1,
                profile_restoration_hits: 1,
                ..ProfileGuidedOptimizationStatistics::default()
            },
        );
        assert_eq!(shared.statistics(), restored.statistics());

        // In a multi-process agreement, the leader reads only raw persisted profile bytes in `new()` without compiling
        // inside `new()`, while a follower never looks up its own disk cache.
        let multi_client = cpu_client(2);
        let multi_directory = tempfile::tempdir().unwrap();
        let base_session = Session::builder().client(multi_client).build().unwrap();
        let (baseline, multi_lowered) = profile_agreement_programs(&base_session, 1);
        let multi_session = |process_index| {
            let cache = CompilationCache::new()
                .with_disk_cache(DiskCache::open(multi_directory.path()).unwrap())
                .with_artifact_exchange(
                    Arc::new(TestExchange::new(process_index, 2, Arc::default())),
                    CompilationArtifactExchangePolicy::Disabled,
                );
            Session::builder().client(multi_client).compilation_cache(cache).build().unwrap()
        };
        let leader_session = multi_session(0);
        let leader_missed =
            ProfileGuidedProgram::new(leader_session.clone(), Arc::clone(&baseline), multi_lowered.clone(), options)
                .unwrap();
        let multi_key = leader_missed.state.shared.profile_key().unwrap().to_vec();
        leader_session
            .compilation_cache()
            .disk_cache()
            .unwrap()
            .put_auxiliary(PROFILE_CACHE_NAMESPACE, &multi_key, &instruction_costs(&[("sine.1", 4.0)]))
            .unwrap();

        let second_leader_session = multi_session(0);
        let leader_restored = ProfileGuidedProgram::new(
            second_leader_session.clone(),
            Arc::clone(&baseline),
            multi_lowered.clone(),
            options,
        )
        .unwrap();
        assert_eq!(second_leader_session.compilation_cache().statistics().compilations, 0);
        assert_eq!(
            leader_restored.phase(),
            ProfileGuidedOptimizationPhase::Compiling { profiles_collected: 0, profile_attempts: 0 },
        );
        assert_eq!(
            leader_restored.statistics(),
            ProfileGuidedOptimizationStatistics {
                profile_restoration_hits: 1,
                ..ProfileGuidedOptimizationStatistics::default()
            },
        );

        let follower = ProfileGuidedProgram::new(multi_session(1), baseline, multi_lowered, options).unwrap();
        assert_eq!(follower.phase(), profiling);
        assert_eq!(follower.statistics(), ProfileGuidedOptimizationStatistics::default());
    }

    #[test]
    fn test_profile_guided_program_new_requires_exchange_for_multiple_processes() {
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let (baseline, lowered) = profile_agreement_programs(&session, 2);
        let with_exchange = |process_index, process_count| {
            let cache = CompilationCache::new().with_artifact_exchange(
                Arc::new(TestExchange::new(process_index, process_count, Arc::default())),
                CompilationArtifactExchangePolicy::Disabled,
            );
            Session::builder().client(client).compilation_cache(cache).build().unwrap()
        };
        let program =
            |session| ProfileGuidedProgram::new(session, Arc::clone(&baseline), lowered.clone(), Default::default());

        let missing = Error::Compilation(CompilationError::InvalidOptions {
            reason: "profile-guided optimization of a program that spans processes requires an artifact exchange of \
                     those processes, either through the distributed runtime of the session or in its compilation cache"
                .to_string(),
        });
        assert_eq!(program(session).err(), Some(missing.clone()));
        assert_eq!(program(with_exchange(0, 0)).err(), Some(missing.clone()));
        assert_eq!(program(with_exchange(0, 1)).err(), Some(missing.clone()));
        assert_eq!(program(with_exchange(0, 2)).err(), Some(missing.clone()));
        assert_eq!(program(with_exchange(3, 3)).err(), Some(missing));

        // Agreement needs a key even when the session has no disk cache and does not share compiled artifacts.
        let program = program(with_exchange(0, 3)).unwrap();
        assert_eq!(program.agreement().unwrap().exchange.process_count(), 3);
        assert!(program.state.shared.profile_key().is_some());
    }

    #[test]
    fn test_profile_guided_program_new_keys_profiles_by_policy() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let directory = tempfile::tempdir().unwrap();
        let session = Session::builder().client(client).build().unwrap();
        let cached_session = Session::builder()
            .client(client)
            .disk_cache(DiskCache::open(directory.path()).unwrap())
            .build()
            .unwrap();
        let lowered_program = stage::<ArrayType, ArrayType, _>(
            |input| input.sin().unwrap(),
            replicated_vector_type(&mesh, 4),
            CompilationOptions::new(mesh),
        )
        .unwrap()
        .into_inner()
        .lower(&session)
        .unwrap()
        .lowered_program()
        .clone();
        let options = ProfileGuidedOptimizationOptions::new(2, 3).unwrap();
        let baseline = Arc::new(session.compile_program(&lowered_program).unwrap());
        let key = |options| {
            ProfileGuidedProgram::new(cached_session.clone(), Arc::clone(&baseline), lowered_program.clone(), options)
                .unwrap()
                .state
                .shared
                .profile_key()
                .unwrap()
                .to_vec()
        };

        // The key follows the persistent key of the baseline program with the options that determine the profile.
        let baseline_key = lowered_program.persistent_compilation_key().unwrap();
        let mut expected = b"RYFT-AGGREGATED-PROFILE\0".to_vec();
        expected.extend_from_slice(&(baseline_key.len() as u64).to_le_bytes());
        expected.extend_from_slice(baseline_key.as_slice());
        expected.extend_from_slice(&2u64.to_le_bytes());
        expected.push(90);
        expected.extend_from_slice(&0i64.to_le_bytes());
        expected.extend_from_slice(&1u64.to_le_bytes());
        assert_eq!(key(options), expected);

        // The attempt budget and the agreement timeout do not change the aggregated profile, so they do not change the
        // key either.
        assert_eq!(key(ProfileGuidedOptimizationOptions::new(2, 5).unwrap()), expected);
        assert_eq!(key(options.with_agreement_timeout(Duration::from_secs(1))), expected);
        assert_ne!(key(options.with_warmup_executions(0)), expected);
        assert_ne!(key(ProfileGuidedOptimizationOptions::new(3, 5).unwrap()), expected);
        assert_ne!(key(options.with_aggregation_percentile(50).unwrap()), expected);
        assert_ne!(key(options.with_profile_version(1)), expected);
    }

    #[test]
    fn test_profile_guided_program_execute() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let directory = tempfile::tempdir().unwrap();
        let session = Session::builder()
            .client(client)
            .disk_cache(DiskCache::open(directory.path()).unwrap())
            .build()
            .unwrap();
        let input_type = replicated_vector_type(&mesh, 2);
        let options = ProfileGuidedOptimizationOptions::new(1, 2).unwrap();
        let lowered_program = stage::<ArrayType, ArrayType, _>(
            |input| input.sin().unwrap(),
            input_type.clone(),
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap()
        .into_inner()
        .lower(&session)
        .unwrap()
        .lowered_program()
        .clone();
        let program = || {
            let baseline = session.compilation_cache().compile(&session, &lowered_program).unwrap();
            ProfileGuidedProgram::new(session.clone(), baseline, lowered_program.clone(), options).unwrap()
        };
        let values = [0.5f32, 1.0];
        let caller = Session::builder().client(client).build().unwrap();
        let execute = |program: &ProfileGuidedProgram| {
            let input = Array::from_host_buffer(
                &session,
                input_type.clone(),
                mesh.clone(),
                None,
                values_to_bytes::<f32>(&values).as_slice(),
            )
            .unwrap();
            let outputs = program.execute(&caller, vec![Value::Array(input)]).unwrap();
            let [Value::Array(output)] = outputs.as_slice() else { panic!("expected one array output") };
            assert!(shares_effect_scope(output.session(), &caller));
            let output = output.copy_to_host().unwrap().elements::<f32>().unwrap();
            assert_eq!(output.len(), values.len());
            assert!(output.iter().zip(values).all(|(output, value)| (output - value.sin()).abs() < 1e-5));
        };

        // Call 0 warms up the baseline; calls 1 and 2 fail profiling on CPU and transition to `Failed`; call 3 runs
        // `Baseline`. Clones share the underlying state.
        let failing = program();
        let cloned = failing.clone();
        for _ in 0..4 {
            execute(&failing);
        }
        assert!(matches!(
            failing.phase(),
            ProfileGuidedOptimizationPhase::Failed { profiles_collected: 0, profile_attempts: 2, .. },
        ));
        assert_eq!(cloned.phase(), failing.phase());
        let expected_failing_statistics = ProfileGuidedOptimizationStatistics {
            executions: 4,
            baseline_executions: 4,
            warmup_executions: 1,
            profile_attempts: 2,
            profiling_failures: 2,
            profile_restoration_misses: 1,
            ..ProfileGuidedOptimizationStatistics::default()
        };
        assert_eq!(failing.statistics(), expected_failing_statistics);
        assert_eq!(cloned.statistics(), expected_failing_statistics);
        let key = failing.state.shared.profile_key().unwrap().to_vec();
        drop(failing);
        drop(cloned);

        // A program that restored a persisted profile executes the executable that was compiled with it.
        let disk_cache = session.compilation_cache().disk_cache().unwrap();
        disk_cache
            .put_auxiliary(PROFILE_CACHE_NAMESPACE, &key, &instruction_costs(&[("sine.1", 4.0)]))
            .unwrap();
        let restored = program();
        execute(&restored);
        assert_eq!(
            restored.statistics(),
            ProfileGuidedOptimizationStatistics {
                executions: 1,
                optimized_executions: 1,
                executable_replacements: 1,
                profile_restoration_hits: 1,
                ..ProfileGuidedOptimizationStatistics::default()
            },
        );

        // Validate RAII `ProfileAttemptGuard`, failed-producer shard buffer admission (with no execution fence),
        // uncompleted `send_fence` non-blocking behavior, and `Error::Unavailable` contention deferral and cap
        // exhaustion.
        let uncached_session = Session::builder().client(client).build().unwrap();
        let guard_options = ProfileGuidedOptimizationOptions::new(1, 2).unwrap();
        let guard_program = ProfileGuidedProgram::new(
            uncached_session.clone(),
            uncached_session.compilation_cache().compile(&uncached_session, &lowered_program).unwrap(),
            lowered_program,
            guard_options,
        )
        .unwrap();
        let valid_input = || {
            Array::from_host_buffer(
                &session,
                input_type.clone(),
                mesh.clone(),
                None,
                values_to_bytes::<f32>(&values).as_slice(),
            )
            .unwrap()
        };

        // 1. Rejected input during warmup releases `warmup_in_flight` without consuming the warmup slot.
        assert_eq!(
            guard_program.execute(&caller, Vec::new()),
            Err(Error::from(ProgramError::InvalidInputCount { expected: 1, actual: 0 })),
        );
        assert_eq!(guard_program.statistics().warmup_executions(), 0);

        // 2. Warmup succeeds even when the input carries an uncompleted cross-process `send_fence`.
        let (warmup_send_event, _warmup_send_promise) = client.event(()).unwrap();
        assert!(
            guard_program
                .execute(
                    &caller,
                    vec![Value::Array(valid_input().with_send_fence(ExecutionFence::new(vec![warmup_send_event])))]
                )
                .is_ok()
        );
        assert_eq!(guard_program.statistics().warmup_executions(), 1);

        // 3. Rejected input AND a failed-producer shard buffer with NO `execution_fence` both fail before starting the
        //    profiler, releasing `profile_in_flight` and preserving `profile_attempts == 0`.
        assert_eq!(
            guard_program.execute(&caller, Vec::new()),
            Err(Error::from(ProgramError::InvalidInputCount { expected: 1, actual: 0 })),
        );
        let pjrt_device = client.addressable_devices().unwrap()[0].clone();
        let manager = client
            .host_to_device_transfer_manager(
                vec![BufferSpecification::new(BufferType::F32, [2])],
                pjrt_device.default_memory().unwrap(),
            )
            .unwrap();
        let failed_buffer = manager.retrieve_buffer(0).unwrap();
        manager.set_error(0, PjrtError::internal("failed producer buffer")).unwrap();
        let failed_array =
            Array::from_addressable_buffers(&session, input_type.clone(), mesh.clone(), None, vec![failed_buffer])
                .unwrap();
        assert!(failed_array.execution_fence().is_none());
        let failed_outputs = guard_program.execute(&caller, vec![Value::Array(failed_array)]).unwrap();
        let [Value::Array(failed_output)] = failed_outputs.as_slice() else { panic!("expected one array output") };
        assert!(matches!(
            failed_output.block_until_ready(),
            Err(Error::Pjrt(PjrtError::Internal { message, .. })) if message.contains("failed producer buffer"),
        ));
        assert_eq!(
            guard_program.phase(),
            ProfileGuidedOptimizationPhase::Profiling {
                profiles_collected: 0,
                profile_attempts: 0,
                profile_in_flight: false,
                last_failure: None,
            },
        );
        assert_eq!(guard_program.statistics().profile_attempts(), 0);

        // Likewise, an input with valid buffers and a failed producer `ExecutionFence` skips profiler startup without
        // consuming `profile_attempts` while still submitting the executable so multi-rank collectives never strand
        // peers and reporting the producer failure through the output fence.
        let (failed_fence_event, failed_fence_promise) = client.event(()).unwrap();
        failed_fence_promise.set(Some(PjrtError::internal("failed producer fence"))).unwrap();
        let fenced_outputs = guard_program
            .execute(
                &caller,
                vec![Value::Array(valid_input().with_execution_fence(ExecutionFence::new(vec![failed_fence_event])))],
            )
            .unwrap();
        let [Value::Array(fenced_output)] = fenced_outputs.as_slice() else { panic!("expected one array output") };
        assert!(matches!(
            fenced_output.block_until_ready(),
            Err(Error::Pjrt(PjrtError::Internal { message, .. })) if message == "failed producer fence",
        ));
        assert_eq!(guard_program.statistics().profile_attempts(), 0);

        // 4. `Error::Unavailable` defers up to `MAXIMUM_CONSECUTIVE_PROFILE_DEFERRALS = 8` times without consuming
        //    `profile_attempts` (even with an uncompleted `send_fence` on inputs), then counts subsequent contended
        //    calls against `maximum_profile_attempts` until `Failed`.
        for expected_deferrals in 1..=MAXIMUM_CONSECUTIVE_PROFILE_DEFERRALS {
            INJECTED_PROFILER_ERROR.with(|slot| {
                slot.set(Some(PjrtError::unavailable("another PJRT profiler session is already active")));
            });
            let (send_event, _send_promise) = client.event(()).unwrap();
            assert!(
                guard_program
                    .execute(
                        &caller,
                        vec![Value::Array(valid_input().with_send_fence(ExecutionFence::new(vec![send_event])))]
                    )
                    .is_ok()
            );
            assert_eq!(guard_program.statistics().deferred_profile_attempts(), expected_deferrals as u64);
            assert_eq!(guard_program.statistics().profile_attempts(), 0);
        }
        for expected_attempts in 1..=2 {
            INJECTED_PROFILER_ERROR.with(|slot| {
                slot.set(Some(PjrtError::unavailable("another PJRT profiler session is already active")));
            });
            assert!(guard_program.execute(&caller, vec![Value::Array(valid_input())]).is_ok());
            assert_eq!(
                guard_program.statistics().deferred_profile_attempts(),
                MAXIMUM_CONSECUTIVE_PROFILE_DEFERRALS as u64
            );
            assert_eq!(guard_program.statistics().profile_attempts(), expected_attempts);
            assert_eq!(guard_program.statistics().profiling_failures(), expected_attempts);
        }
        assert!(matches!(
            guard_program.phase(),
            ProfileGuidedOptimizationPhase::Failed { profiles_collected: 0, profile_attempts: 2, .. },
        ));
    }

    #[test]
    fn test_profile_guided_program_execute_invoking_session_scopes_and_rebind() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let options = ProfileGuidedOptimizationOptions::new(1, 2).unwrap();

        // 1. Independent `with_new_effect_scope()` handles isolate ordered I/O effects on guided programs.
        let (base_session, prints) = session_with_print_capture(client).unwrap();
        let compiler = Session::builder()
            .client(client)
            .profile_guided_optimization(options)
            .without_profile_guided_client_validation()
            .build()
            .unwrap();
        let print_executable = compile::<ArrayType, ArrayType, _>(
            |input| input.print("guided").unwrap(),
            replicated_scalar_type(&mesh, DataType::F32),
            &compiler,
            CompilationOptions::new(mesh.clone()).with_profile_guided_optimization(options),
        )
        .unwrap()
        .into_executable();
        let scope_a = base_session.with_new_effect_scope();
        let scope_b = base_session.with_new_effect_scope();
        assert!(!shares_effect_scope(&scope_a, &scope_b));
        let out_a = print_executable.execute(&scope_a, f32_scalar(&scope_a, &mesh, 10.0)).unwrap();
        let out_b = print_executable.execute(&scope_b, f32_scalar(&scope_b, &mesh, 20.0)).unwrap();
        assert!(shares_effect_scope(out_a.session(), &scope_a));
        assert!(shares_effect_scope(out_b.session(), &scope_b));
        scope_a.effects_barrier().unwrap();
        scope_b.effects_barrier().unwrap();
        let mut lines = prints.take_lines();
        lines.sort();
        assert_eq!(lines, vec!["guided: 10.0", "guided: 20.0"]);

        // 2. A zero-input guided `ExecutableFunction` rejects a foreign-client session before incrementing executions,
        //    and outlives its dropped creator `Session` binding while invoked via a sibling `Session`.
        let directory = tempfile::tempdir().unwrap();
        let zero_input_executable = {
            let creator = Session::builder()
                .client(client)
                .disk_cache(DiskCache::open(directory.path()).unwrap())
                .profile_guided_optimization(options)
                .without_profile_guided_client_validation()
                .build()
                .unwrap();
            let compiled = CompiledFunction::<(), ArrayType>::compile(
                |_, mut captures, ()| Ok(captures.pop().unwrap()),
                vec![f32_scalar(&creator, &mesh, 0.0)],
                (),
                &creator,
                CompilationOptions::new(mesh.clone()),
            )
            .unwrap();
            compiled.profile_guided(&creator, options).unwrap()
        };
        let foreign = Session::builder().client(other_cpu_client(1)).build().unwrap();
        assert_eq!(
            zero_input_executable.execute(&foreign, ()),
            Err(Error::from(ExecutionError::ExecutableClientMismatch)),
        );
        assert_eq!(zero_input_executable.profile_guided_optimization().unwrap().1.executions(), 0);

        let sibling = Session::builder().client(client).build().unwrap();
        let zero_output = zero_input_executable.execute(&sibling, ()).unwrap();
        assert!(shares_effect_scope(zero_output.session(), &sibling));
        assert_eq!(zero_output.copy_to_host_bytes().unwrap(), 0.0f32.to_ne_bytes());
        assert_eq!(zero_input_executable.profile_guided_optimization().unwrap().1.executions(), 1);

        // 3. `OutputAssignmentFixture` (`Fixed` vs. `FromCaller`) with two live guided handles sharing one
        //    `ProfileGuidedOptimizationSingleProcessState` preserves each handle's own output device assignment both
        //    before and after switching to `Optimized`.
        let two_client = cpu_client(2);
        let assignment_session = Session::builder()
            .client(two_client)
            .profile_guided_optimization(options)
            .without_profile_guided_client_validation()
            .build()
            .unwrap();
        let fixture = OutputAssignmentFixture::new(&assignment_session);
        let explicit =
            fixture.stage(true).into_inner().lower(fixture.shared()).unwrap().compile(fixture.shared()).unwrap();
        let relative =
            fixture.stage(false).into_inner().lower(fixture.local()).unwrap().compile(fixture.local()).unwrap();
        let explicit_compiled: CompiledFunction<ArrayType, ArrayType> =
            fixture.shared().compile_staged_function(fixture.stage(true)).unwrap();
        let relative_compiled: CompiledFunction<ArrayType, ArrayType> =
            fixture.local().compile_staged_function(fixture.stage(false)).unwrap();
        drop((explicit, relative));
        let explicit_guided = explicit_compiled.profile_guided(&assignment_session, options).unwrap();
        let relative_guided = relative_compiled.profile_guided(&assignment_session, options).unwrap();

        // Both handles share one `ProfileGuidedOptimizationSingleProcessState` because their `CompilationKey` and
        // `options` are identical.
        let ProfileGuidedOptimizationState::SingleProcess(explicit_state) =
            &explicit_guided.compiled_program().profile_guidance().unwrap().state.shared
        else {
            panic!("expected single-process state");
        };
        let ProfileGuidedOptimizationState::SingleProcess(relative_state) =
            &relative_guided.compiled_program().profile_guidance().unwrap().state.shared
        else {
            panic!("expected single-process state");
        };
        assert!(Arc::ptr_eq(explicit_state, relative_state));

        // Execute both handles on `Baseline` before switching.
        let before_explicit =
            explicit_guided.execute(fixture.local(), OutputAssignmentFixture::upload(fixture.local())).unwrap();
        let before_relative =
            relative_guided.execute(fixture.local(), OutputAssignmentFixture::upload(fixture.local())).unwrap();
        fixture.assert_output(&before_explicit, false);
        fixture.assert_output(&before_relative, true);

        // Install an optimized executable on the shared state and verify both handles rebind to their own output
        // device assignments.
        let guidance = explicit_guided.compiled_program().profile_guidance().unwrap();
        let (raw_optimized, _) = compile_replacement(
            &guidance.state.creation_session,
            &guidance.state.lowered_program,
            &guidance.state.baseline,
            options.profile_version(),
            &instruction_costs(&[("copy", 1.0)]),
        )
        .unwrap();
        explicit_state.lifecycle().profile_restored(Some(raw_optimized));

        let after_explicit =
            explicit_guided.execute(fixture.local(), OutputAssignmentFixture::upload(fixture.local())).unwrap();
        let after_relative =
            relative_guided.execute(fixture.local(), OutputAssignmentFixture::upload(fixture.local())).unwrap();
        fixture.assert_output(&after_explicit, false);
        fixture.assert_output(&after_relative, true);
        assert_eq!(explicit_guided.profile_guided_optimization().unwrap().1.optimized_executions(), 2);
    }

    #[test]
    fn test_profile_guided_program_execute_returns_pending_outputs_once_settled() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let lowered_program = stage::<ArrayType, ArrayType, _>(
            |input| input.clone() + input,
            replicated_scalar_type(&mesh, DataType::F32),
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap()
        .into_inner()
        .lower(&session)
        .unwrap()
        .lowered_program()
        .clone();
        let program = ProfileGuidedProgram::new(
            session.clone(),
            session.compilation_cache().compile(&session, &lowered_program).unwrap(),
            lowered_program,
            ProfileGuidedOptimizationOptions::new(1, 1).unwrap(),
        )
        .unwrap();

        // The first call warms up the baseline and the second uses up the only profiling attempt, which fails on CPU.
        let first_outputs = program.execute(&session, vec![Value::Array(f32_scalar(&session, &mesh, 1.0))]).unwrap();
        let [Value::Array(first_output)] = first_outputs.as_slice() else { panic!("expected one array output") };
        assert_eq!(first_output.copy_to_host_bytes().unwrap(), 2.0f32.to_ne_bytes());
        let second_outputs = program.execute(&session, vec![Value::Array(f32_scalar(&session, &mesh, 1.5))]).unwrap();
        let [Value::Array(second_output)] = second_outputs.as_slice() else { panic!("expected one array output") };
        assert_eq!(second_output.copy_to_host_bytes().unwrap(), 3.0f32.to_ne_bytes());
        assert!(matches!(
            program.phase(),
            ProfileGuidedOptimizationPhase::Failed { profiles_collected: 0, profile_attempts: 1, .. },
        ));

        // Once the lifecycle settles, a call of a program without references returns outputs that may still be
        // pending, so an output reports the failure of a producer that fails after the call returns. The call runs on
        // another thread so that a call that waits for its producer fails the test instead of hanging it.
        let (producer, producer_promise) = client.event(()).unwrap();
        let delayed_input = f32_scalar(&session, &mesh, 2.0).with_execution_fence(ExecutionFence::new(vec![producer]));
        let (sender, receiver) = mpsc::channel();
        let (submitting_program, submitting_session) = (program.clone(), session.clone());
        thread::spawn(move || {
            sender
                .send(submitting_program.execute(&submitting_session, vec![Value::Array(delayed_input)]))
                .unwrap();
        });
        let delayed_outputs = receiver.recv_timeout(Duration::from_secs(60)).unwrap().unwrap();
        producer_promise.set(Some(PjrtError::internal("delayed producer fence failed"))).unwrap();
        let [Value::Array(delayed_output)] = delayed_outputs.as_slice() else { panic!("expected one array output") };
        assert!(matches!(
            delayed_output.copy_to_host_bytes(),
            Err(Error::Pjrt(PjrtError::Internal { message, .. })) if message == "delayed producer fence failed",
        ));
    }

    #[test]
    fn test_profile_guided_program_execute_on_programs_that_bind_references() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let policy = ProfileGuidedOptimizationOptions::new(1, 2).unwrap();
        let (base_session, prints) = session_with_print_capture(client).unwrap();
        let compiler = Session::builder()
            .client(client)
            .profile_guided_optimization(policy)
            .without_profile_guided_client_validation()
            .build()
            .unwrap();
        let scalar_type = replicated_scalar_type(&mesh, DataType::F32);
        let input_types = (Type::Reference(ReferenceType::new(scalar_type.clone())), Type::Array(scalar_type));
        let options = CompilationOptions::new(mesh.clone()).with_profile_guided_optimization(policy);

        // The warmup call of a program that mutates a reference and prints runs in the effect scope of the invoking
        // session.
        let printing = compile_statefully::<(Type, Type), Type, _>(
            |(reference, update)| {
                let printed = update.print("update")?;
                reference.add_update(&printed)?;
                reference.read().map_err(Into::into)
            },
            input_types.clone(),
            &compiler,
            options.clone(),
        )
        .unwrap();
        let scope = base_session.with_new_effect_scope();
        let holder = ArrayReference::new(f32_scalar(&scope, &mesh, 10.0));
        let output = printing
            .execute(
                &scope,
                (Value::Reference(Reference::new(holder, scope.clone())), Value::Array(f32_scalar(&scope, &mesh, 2.5))),
            )
            .unwrap();
        let Value::Array(output) = output else { panic!("expected an array output") };
        assert_eq!(output.copy_to_host_bytes().unwrap(), 12.5f32.to_ne_bytes());
        scope.effects_barrier().unwrap();
        assert_eq!(prints.take_lines(), vec!["update: 2.5"]);
        assert_eq!(printing.profile_guided_optimization().unwrap().1.warmup_executions(), 1);

        // A profiled call whose reference waits for a mutation that fails after its submission starts no profiler.
        // The call fails, the reference is poisoned, and the profiling attempt is not consumed. The asynchronous call
        // runs on another thread so that a call that waits for its producer fails the test instead of hanging it.
        let mutating = compile_statefully::<(Type, Type), Type, _>(
            |(reference, update)| {
                reference.add_update(&update)?;
                reference.read().map_err(Into::into)
            },
            input_types,
            &compiler,
            options,
        )
        .unwrap();
        let poisoned_holder = ArrayReference::new(f32_scalar(&compiler, &mesh, 1.0));
        let reference = || Value::Reference(Reference::new(poisoned_holder.clone(), compiler.clone()));
        let output =
            mutating.execute(&compiler, (reference(), Value::Array(f32_scalar(&compiler, &mesh, 1.0)))).unwrap();
        let Value::Array(output) = output else { panic!("expected an array output") };
        assert_eq!(output.copy_to_host_bytes().unwrap(), 2.0f32.to_ne_bytes());
        assert_eq!(mutating.profile_guided_optimization().unwrap().1.warmup_executions(), 1);

        let (producer, producer_promise) = client.event(()).unwrap();
        let update = f32_scalar(&compiler, &mesh, 1.0).with_execution_fence(ExecutionFence::new(vec![producer]));
        let (sender, receiver) = mpsc::channel();
        let (executable, submitting_session, submitted_reference) =
            (mutating.executable().clone(), compiler.clone(), reference());
        thread::spawn(move || {
            sender
                .send(executable.execute_async(&submitting_session, (submitted_reference, Value::Array(update))))
                .unwrap();
        });
        let pending_failure = receiver.recv_timeout(Duration::from_secs(60)).unwrap();
        producer_promise.set(Some(PjrtError::internal("producer failed"))).unwrap();
        assert!(matches!(
            mutating.execute(&compiler, (reference(), Value::Array(f32_scalar(&compiler, &mesh, 1.0)))),
            Err(Error::Execution(ExecutionError::AsynchronousFailure { reason })) if &*reason == "producer failed",
        ));
        assert!(matches!(
            pending_failure.r#await(),
            Err(Error::Execution(ExecutionError::AsynchronousFailure { reason })) if &*reason == "producer failed",
        ));
        assert_eq!(
            poisoned_holder.read().unwrap_err().downcast_custom::<ReferenceError>(),
            Some(&ReferenceError::ExecutionPoisoned { reason: "producer failed".to_string() }),
        );
        let (phase, statistics) = mutating.profile_guided_optimization().unwrap();
        assert_eq!(
            phase,
            ProfileGuidedOptimizationPhase::Profiling {
                profiles_collected: 0,
                profile_attempts: 0,
                profile_in_flight: false,
                last_failure: None,
            },
        );
        assert_eq!(statistics.profile_attempts(), 0);
    }

    #[test]
    fn test_profile_guided_program_execute_async() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let policy = ProfileGuidedOptimizationOptions::new(1, 2).unwrap();
        let (base_session, prints) = session_with_print_capture(client).unwrap();
        let compiler = Session::builder()
            .client(client)
            .profile_guided_optimization(policy)
            .without_profile_guided_client_validation()
            .build()
            .unwrap();
        let scalar_type = replicated_scalar_type(&mesh, DataType::F32);
        let executable = compile::<ArrayType, ArrayType, _>(
            |input| input.print("ordered").unwrap(),
            scalar_type.clone(),
            &compiler,
            CompilationOptions::new(mesh.clone()).with_profile_guided_optimization(policy),
        )
        .unwrap()
        .into_executable();

        // An asynchronous call of an ordered program returns before the input of an earlier ordered call is filled,
        // and both calls still print in the order of their submission. Neither call claims a warmup or a profiling
        // attempt. The calls run on another thread so that a call that waits for that input fails the test instead
        // of hanging it.
        let device = client.addressable_devices().unwrap()[0].clone();
        let manager = client
            .host_to_device_transfer_manager(
                vec![BufferSpecification::new(BufferType::F32, [])],
                device.default_memory().unwrap(),
            )
            .unwrap();
        let deferred_input = Array::from_addressable_buffers(
            &base_session,
            scalar_type,
            mesh.clone(),
            None,
            vec![manager.retrieve_buffer(0).unwrap()],
        )
        .unwrap();
        let scope = base_session.with_new_effect_scope();
        let ready_input = f32_scalar(&scope, &mesh, 2.0);
        let (sender, receiver) = mpsc::channel();
        let (submitting_executable, submitting_scope) = (executable.clone(), scope.clone());
        thread::spawn(move || {
            let first = submitting_executable.execute_async(&submitting_scope, deferred_input);
            let second = submitting_executable.execute_async(&submitting_scope, ready_input);
            sender.send((first, second)).unwrap();
        });
        let (first, second) = receiver.recv_timeout(Duration::from_secs(60)).unwrap();
        manager.transfer_data(0, Arc::new(1.0f32.to_ne_bytes()), 0, true).unwrap().r#await().unwrap();
        assert_eq!(first.r#await().unwrap().copy_to_host_bytes().unwrap(), 1.0f32.to_ne_bytes());
        assert_eq!(second.r#await().unwrap().copy_to_host_bytes().unwrap(), 2.0f32.to_ne_bytes());
        scope.effects_barrier().unwrap();
        assert_eq!(prints.take_lines(), vec!["ordered: 1.0", "ordered: 2.0"]);
        let statistics = executable.profile_guided_optimization().unwrap().1;
        assert_eq!((statistics.warmup_executions(), statistics.profile_attempts()), (0, 0));
    }

    #[test]
    fn test_profile_guided_optimization_single_process_registry_get_or_init() {
        let registry = ProfileGuidedOptimizationSingleProcessRegistry::default();
        let options = ProfileGuidedOptimizationOptions::new(1, 2).unwrap();

        // Insert and drop `[1; 32]` so its weak pointer expires, then hold a clone of its slot `Arc` (`strong_count ==
        // 2`) while a power-of-two insertion of `[2; 32]` triggers a sweep. The held slot must survive the sweep.
        let transient =
            registry.get_or_init([1; 32], || Arc::new(ProfileGuidedOptimizationSingleProcessState::new(options, None)));
        drop(transient);

        let held_slot = {
            let map = registry.entries.lock().unwrap();
            Arc::clone(map.slots.get(&[1; 32]).unwrap())
        };
        assert_eq!(Arc::strong_count(&held_slot), 2);

        let live_two =
            registry.get_or_init([2; 32], || Arc::new(ProfileGuidedOptimizationSingleProcessState::new(options, None)));
        {
            let map = registry.entries.lock().unwrap();
            assert!(map.slots.contains_key(&[1; 32]));
            assert!(map.slots.contains_key(&[2; 32]));
        }

        // Reattaching on `[1; 32]` populates the surviving slot, and once dropped without external slot clones
        // (`Arc::strong_count == 1`), the next power-of-two sweep removes `[1; 32]`.
        drop(held_slot);
        let reattached =
            registry.get_or_init([1; 32], || Arc::new(ProfileGuidedOptimizationSingleProcessState::new(options, None)));
        drop(reattached);
        let _live_three =
            registry.get_or_init([3; 32], || Arc::new(ProfileGuidedOptimizationSingleProcessState::new(options, None)));
        let _live_four =
            registry.get_or_init([4; 32], || Arc::new(ProfileGuidedOptimizationSingleProcessState::new(options, None)));
        {
            let map = registry.entries.lock().unwrap();
            assert!(!map.slots.contains_key(&[1; 32]));
            assert!(map.slots.contains_key(&[2; 32]));
        }
        drop(live_two);
    }

    #[cfg(feature = "cuda-13")]
    #[test]
    fn test_profile_guided_program_execute_through_compiled_function() {
        let client = cuda_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let values = [0.0f32, 0.5, 1.0, 1.5];
        let input = || {
            Array::from_host_buffer(
                &session,
                replicated_vector_type(&mesh, values.len()),
                mesh.clone(),
                None,
                values_to_bytes::<f32>(&values).as_slice(),
            )
            .unwrap()
        };

        // A function whose options have a policy follows a lifecycle in a session without one. Its first two
        // executions profile its baseline, the second one recompiles before it returns, and the remaining ones execute
        // the optimized executable. Every execution returns the same outputs.
        let function = compile::<ArrayType, ArrayType, _>(
            |input| input.sin().unwrap(),
            replicated_vector_type(&mesh, values.len()),
            &session,
            CompilationOptions::new(mesh.clone())
                .with_profile_guided_optimization(ProfileGuidedOptimizationOptions::new(2, 4).unwrap()),
        )
        .unwrap();
        let executable = function.executable();
        for _ in 0..5 {
            let output = read_first_shard::<f32>(client, &executable.execute(&session, input()).unwrap());
            assert_eq!(output.len(), values.len());
            assert!(output.iter().zip(&values).all(|(output, value)| (output - f32::sin(*value)).abs() < 1e-5));
        }
        assert_eq!(
            function.profile_guided_optimization(),
            Some((
                ProfileGuidedOptimizationPhase::Optimized { profiles_collected: 2, profile_attempts: 2 },
                ProfileGuidedOptimizationStatistics {
                    executions: 5,
                    baseline_executions: 3,
                    warmup_executions: 1,
                    profile_attempts: 2,
                    optimized_executions: 2,
                    recompilations: 1,
                    executable_replacements: 1,
                    ..ProfileGuidedOptimizationStatistics::default()
                },
            )),
        );
    }

    #[cfg(feature = "cuda-13")]
    #[test]
    fn test_profile_guided_program_execute_through_dispatcher() {
        let client = cuda_client();
        let mesh = domain_mesh(client, "x", 1);
        let directory = tempfile::tempdir().unwrap();
        let options = ProfileGuidedOptimizationOptions::new(2, 4).unwrap();
        let session = || {
            Session::builder()
                .client(client)
                .disk_cache(DiskCache::open(directory.path()).unwrap())
                .profile_guided_optimization(options)
                .build()
                .unwrap()
        };
        let input = |session: &Session, values: &[f32]| {
            Array::from_host_buffer(
                session,
                replicated_vector_type(&mesh, values.len()),
                mesh.clone(),
                None,
                values_to_bytes::<f32>(values).as_slice(),
            )
            .unwrap()
        };
        let assert_sines = |output: &Array, values: &[f32]| {
            let output = read_first_shard::<f32>(client, output);
            assert_eq!(output.len(), values.len());
            assert!(output.iter().zip(values).all(|(output, value)| (output - f32::sin(*value)).abs() < 1e-5));
        };
        let values = [0.0f32, 0.5, 1.0, 1.5];

        // Call 0 warms up the specialization, calls 1 and 2 profile its baseline, call 2 recompiles before returning,
        // and calls 3 and 4 execute the optimized executable.
        let first_session = session();
        let function: CompiledFunctionDispatcher<(), ArrayType, ArrayType, _> = jit(
            |(), input: ArrayCompilationTracer| Ok::<_, Error>(input.sin()?),
            &first_session,
            CompilationOptions::new(mesh.clone()),
        );
        for _ in 0..5 {
            assert_sines(&function.execute((), input(&first_session, &values)).unwrap(), &values);
        }

        // Another specialization follows its own lifecycle, and a call inside a compiled function becomes part of that
        // function, so it executes no specialization.
        for _ in 0..2 {
            assert_sines(&function.execute((), input(&first_session, &values[..2])).unwrap(), &values[..2]);
        }
        let caller = compile::<ArrayType, ArrayType, _>(
            |input| function.call((), input).unwrap(),
            replicated_vector_type(&mesh, values.len()),
            &first_session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        assert_sines(&caller.executable().execute(&first_session, input(&first_session, &values)).unwrap(), &values);
        assert_eq!(
            function.profile_guided_specializations(),
            vec![
                (
                    ProfileGuidedOptimizationPhase::Profiling {
                        profiles_collected: 1,
                        profile_attempts: 1,
                        profile_in_flight: false,
                        last_failure: None,
                    },
                    ProfileGuidedOptimizationStatistics {
                        executions: 2,
                        baseline_executions: 2,
                        warmup_executions: 1,
                        profile_attempts: 1,
                        profile_restoration_misses: 1,
                        ..ProfileGuidedOptimizationStatistics::default()
                    },
                ),
                (
                    ProfileGuidedOptimizationPhase::Optimized { profiles_collected: 2, profile_attempts: 2 },
                    ProfileGuidedOptimizationStatistics {
                        executions: 5,
                        baseline_executions: 3,
                        warmup_executions: 1,
                        profile_attempts: 2,
                        optimized_executions: 2,
                        recompilations: 1,
                        executable_replacements: 1,
                        profile_restoration_misses: 1,
                        persisted_profiles: 1,
                        ..ProfileGuidedOptimizationStatistics::default()
                    },
                ),
            ],
        );

        // A dispatcher of another session with the same disk cache restores the persisted profile of the
        // specialization, which then never profiles.
        let second_session = session();
        let function: CompiledFunctionDispatcher<(), ArrayType, ArrayType, _> = jit(
            |(), input: ArrayCompilationTracer| Ok::<_, Error>(input.sin()?),
            &second_session,
            CompilationOptions::new(mesh.clone()),
        );
        assert_sines(&function.execute((), input(&second_session, &values)).unwrap(), &values);
        assert_eq!(
            function.profile_guided_specializations(),
            vec![(
                ProfileGuidedOptimizationPhase::Optimized { profiles_collected: 0, profile_attempts: 0 },
                ProfileGuidedOptimizationStatistics {
                    executions: 1,
                    optimized_executions: 1,
                    executable_replacements: 1,
                    profile_restoration_hits: 1,
                    ..ProfileGuidedOptimizationStatistics::default()
                },
            )],
        );
    }

    // Worker of `test_profile_guided_program_execute_through_dispatcher_on_two_cuda_processes`, which returns
    // immediately unless that test launched it as one of its two ranks. The session of each rank has the same policy,
    // so the only specialization of the dispatcher of each rank follows a lifecycle that was created at the same
    // dispatch, and the ranks agree as the ones of `test_profile_guided_function_execute_cuda_process_helper` do.
    #[cfg(feature = "cuda-13")]
    #[test]
    #[ignore = "entry point of a process of a multi-process test"]
    fn test_profile_guided_program_execute_through_dispatcher_cuda_process_helper() {
        run_as_cuda_rank(|runtime, client| {
            let profiling = |profiles| ProfileGuidedOptimizationPhase::Profiling {
                profiles_collected: profiles,
                profile_attempts: profiles,
                profile_in_flight: false,
                last_failure: None,
            };
            let compiling = |profiles| ProfileGuidedOptimizationPhase::Compiling {
                profiles_collected: profiles,
                profile_attempts: profiles,
            };
            let optimized = |profiles| ProfileGuidedOptimizationPhase::Optimized {
                profiles_collected: profiles,
                profile_attempts: profiles,
            };
            execute_profile_guided_function_on_cuda_rank(
                runtime,
                client,
                ProfileGuidedOptimizationOptions::new(2, 4).unwrap().with_agreement_timeout(Duration::from_secs(60)),
                true,
                [profiling(0), profiling(1), compiling(2), optimized(2), optimized(2), optimized(2)],
                ProfileGuidedOptimizationStatistics {
                    executions: 6,
                    baseline_executions: 3,
                    warmup_executions: 1,
                    profile_attempts: 2,
                    optimized_executions: 3,
                    recompilations: 1,
                    executable_replacements: 1,
                    ..ProfileGuidedOptimizationStatistics::default()
                },
                2,
            );
        });
    }

    #[cfg(feature = "cuda-13")]
    #[test]
    #[ignore = "requires one CUDA GPU with NCCL multi-rank support and CUDA MPS"]
    fn test_profile_guided_program_execute_through_dispatcher_on_two_cuda_processes() {
        run_cuda_rank_pair(
            "compilation::profiling::tests::test_profile_guided_program_execute_through_dispatcher_cuda_process_helper",
        );
    }

    #[test]
    fn test_profile_guided_program_checkpoint() {
        let client = cpu_client(2);
        let base_session = Session::builder().client(client).build().unwrap();
        let (baseline, lowered) = profile_agreement_programs(&base_session, 1);
        let options = ProfileGuidedOptimizationOptions::new(1, 2)
            .unwrap()
            .with_agreement_timeout(Duration::from_secs(5))
            .with_aggregation_percentile(100)
            .unwrap();
        let build_pair = |records: Arc<TestExchangeRecords>, directory: Option<&std::path::Path>| {
            let make = |process_index| {
                let exchange = Arc::new(TestExchange {
                    wait_for_records: true,
                    ..TestExchange::new(process_index, 2, Arc::clone(&records))
                });
                let cache = CompilationCache::new()
                    .with_artifact_exchange(exchange, CompilationArtifactExchangePolicy::Disabled);
                let cache = match directory {
                    Some(path) => cache.with_disk_cache(DiskCache::open(path).unwrap()),
                    None => cache,
                };
                let session = Session::builder().client(client).compilation_cache(cache).build().unwrap();
                ProfileGuidedProgram::new(session, Arc::clone(&baseline), lowered.clone(), options).unwrap()
            };
            (make(0), make(1))
        };
        let step_both = |leader: &ProfileGuidedProgram, follower: &ProfileGuidedProgram| {
            thread::scope(|scope| {
                let first = scope.spawn(|| leader.checkpoint());
                let second = scope.spawn(|| follower.checkpoint());
                (first.join().unwrap(), second.join().unwrap())
            })
        };
        fn agreement_state(program: &ProfileGuidedProgram) -> &Arc<ProfileGuidedOptimizationAgreementState> {
            match &program.state.shared {
                ProfileGuidedOptimizationState::MultiProcess(state) => state,
                ProfileGuidedOptimizationState::SingleProcess(_) => panic!("expected multi-process agreement"),
            }
        }

        // Call 0 exchanges `/init = Continue` on a cold disk cache, after which each process publishes its join record.
        // Call 1 skips runtime exchange during warmup (`call < warmup_executions + profile_count == 2`), call 2
        // exchanges `Continue` while profiles are still missing, and call 3 merges contributions, compiles, votes,
        // commits, and persists on the leader.
        let directory = tempfile::tempdir().unwrap();
        let records = Arc::new(TestExchangeRecords::default());
        let (leader, follower) = build_pair(Arc::clone(&records), Some(directory.path()));
        assert_eq!(step_both(&leader, &follower), (Ok(()), Ok(())));
        assert_eq!(records.snapshot().len(), 3);
        assert_eq!(step_both(&leader, &follower), (Ok(()), Ok(())));
        assert_eq!(records.snapshot().len(), 3);

        // Call 2: neither process has collected its profile yet, so both continue profiling.
        assert_eq!(step_both(&leader, &follower), (Ok(()), Ok(())));
        assert!(matches!(leader.phase(), ProfileGuidedOptimizationPhase::Profiling { .. }));
        assert!(matches!(follower.phase(), ProfileGuidedOptimizationPhase::Profiling { .. }));

        // Both processes finish warmup + profiling and hold their aggregated contributions.
        for (program, cost) in [(&leader, 1.0), (&follower, 3.0)] {
            let mut lifecycle = agreement_state(program).lifecycle();
            assert_eq!(lifecycle.local.claim_dispatch(options).0, ProfileGuidedProgramDispatch::WarmupBaseline);
            lifecycle.local.warmup_succeeded();
            assert_eq!(lifecycle.local.claim_dispatch(options).0, ProfileGuidedProgramDispatch::ProfiledBaseline);
            let collected = lifecycle
                .local
                .profiling_succeeded(
                    PjrtFeedbackDirectedProfile::from_bytes(instruction_costs(&[("sine.1", cost)])),
                    options,
                )
                .unwrap();
            let aggregated = PjrtFeedbackDirectedProfile::aggregated(&collected, 100).unwrap();
            lifecycle.contribution_aggregated(aggregated.bytes().to_vec());
        }

        // Call 3: the processes merge their contributions, compile, vote, commit, and persist on the leader.
        assert_eq!(step_both(&leader, &follower), (Ok(()), Ok(())));
        assert_eq!(
            leader.phase(),
            ProfileGuidedOptimizationPhase::Optimized { profiles_collected: 1, profile_attempts: 1 },
        );
        assert_eq!(
            follower.phase(),
            ProfileGuidedOptimizationPhase::Optimized { profiles_collected: 1, profile_attempts: 1 },
        );
        assert_eq!(leader.statistics().recompilations(), 1);
        assert_eq!(leader.statistics().executable_replacements(), 1);
        assert_eq!(leader.statistics().persisted_profiles(), 1);
        assert_eq!(follower.statistics().recompilations(), 1);
        assert_eq!(follower.statistics().executable_replacements(), 1);
        assert_eq!(follower.statistics().persisted_profiles(), 0);

        // Once settled, later checkpoints return immediately without taking locks.
        assert_eq!(step_both(&leader, &follower), (Ok(()), Ok(())));

        // A new pair with the same disk cache switches immediately at call 0 via `/init = Candidate`, compiling on
        // both ranks at call 0 without wasting any baseline execution.
        let (restored_leader, restored_follower) = build_pair(Arc::default(), Some(directory.path()));
        assert_eq!(step_both(&restored_leader, &restored_follower), (Ok(()), Ok(())));
        assert_eq!(
            restored_leader.phase(),
            ProfileGuidedOptimizationPhase::Optimized { profiles_collected: 0, profile_attempts: 0 },
        );
        assert_eq!(
            restored_follower.phase(),
            ProfileGuidedOptimizationPhase::Optimized { profiles_collected: 0, profile_attempts: 0 },
        );
        assert_eq!(restored_leader.statistics().recompilations(), 0);
        assert_eq!(restored_leader.statistics().executable_replacements(), 1);
        assert_eq!(restored_follower.statistics().recompilations(), 1);
        assert_eq!(restored_follower.statistics().executable_replacements(), 1);

        // A follower that already failed publishes an abort at the runtime checkpoint and settles both processes on
        // the baseline.
        let (abort_leader, abort_follower) = build_pair(Arc::default(), None);
        assert_eq!(step_both(&abort_leader, &abort_follower), (Ok(()), Ok(())));
        assert_eq!(step_both(&abort_leader, &abort_follower), (Ok(()), Ok(())));
        {
            let mut lifecycle = agreement_state(&abort_follower).lifecycle();
            assert_eq!(lifecycle.local.claim_dispatch(options).0, ProfileGuidedProgramDispatch::WarmupBaseline);
            lifecycle.local.warmup_succeeded();
            let _ = lifecycle.local.claim_dispatch(options);
            lifecycle.local.profiling_failed("first".to_string(), options);
            let _ = lifecycle.local.claim_dispatch(options);
            lifecycle.local.profiling_failed("exhausted".to_string(), options);
        }
        assert_eq!(step_both(&abort_leader, &abort_follower), (Ok(()), Ok(())));
        assert_eq!(
            abort_leader.phase(),
            ProfileGuidedOptimizationPhase::Failed {
                profiles_collected: 0,
                profile_attempts: 0,
                reason: "process 1 stopped: exhausted".to_string(),
            },
        );
        assert_eq!(abort_leader.statistics().recompilation_failures(), 1);
        assert_eq!(abort_follower.statistics().recompilation_failures(), 0);

        // A follower with `ProfileGuidedOptimizationPendingRecord::RuntimeDecision` that cannot read `/decision`
        // returns an error without advancing its call index, and retries reading `/decision` on the next call.
        let undecided_records = Arc::new(TestExchangeRecords::default());
        let follower_exchange =
            Arc::new(TestExchange { publish_fails: true, ..TestExchange::new(1, 2, Arc::clone(&undecided_records)) });
        let follower_cache = CompilationCache::new()
            .with_artifact_exchange(follower_exchange, CompilationArtifactExchangePolicy::Disabled);
        let follower_session = Session::builder().client(client).compilation_cache(follower_cache).build().unwrap();
        let undecided_follower = ProfileGuidedProgram::new(
            follower_session,
            Arc::clone(&baseline),
            lowered.clone(),
            options.with_agreement_timeout(Duration::ZERO),
        )
        .unwrap();
        let profile_bytes = instruction_costs(&[("sine.1", 2.0)]);
        let optimized = undecided_follower.compile_with_profile(&profile_bytes).unwrap();
        *undecided_follower.state.pending_candidate.lock().unwrap() =
            Some(("/proposal/1".to_string(), profile_bytes.clone(), optimized));
        agreement_state(&undecided_follower).lifecycle().pending_record =
            Some(ProfileGuidedOptimizationPendingRecord::RuntimeDecision { decision: None });
        assert_eq!(
            undecided_follower.checkpoint(),
            Err(Error::from(ProgramError::InvalidArgument {
                message: "profile-guided optimization executed nothing, because this process cannot read the \
                          decision of the processes of the program: compilation artifact exchange failed: expected \
                          publish failure"
                    .to_string(),
            })),
        );
        assert_eq!(
            agreement_state(&undecided_follower).lifecycle().pending_record,
            Some(ProfileGuidedOptimizationPendingRecord::RuntimeDecision { decision: None }),
        );

        let proposal_key = [
            PROFILE_EXCHANGE_KEY_PREFIX,
            agreement_state(&undecided_follower).agreement_key.as_slice(),
            b"/proposal/1",
        ]
        .concat();
        undecided_records
            .insert(proposal_key, ProfileGuidedOptimizationRecord::Candidate { profile: profile_bytes }.to_bytes());
        let key_prefix =
            [PROFILE_EXCHANGE_KEY_PREFIX, agreement_state(&undecided_follower).agreement_key.as_slice(), b"/decision"]
                .concat();
        undecided_records.insert(
            key_prefix,
            ProfileGuidedOptimizationRecord::CommitCandidate { suffix: "/proposal/1".to_string() }.to_bytes(),
        );
        assert_eq!(undecided_follower.checkpoint(), Ok(()));
        assert_eq!(
            undecided_follower.phase(),
            ProfileGuidedOptimizationPhase::Optimized { profiles_collected: 0, profile_attempts: 0 },
        );
        assert_eq!(
            undecided_follower.claim_submitted_dispatch(true).unwrap().0,
            ProfileGuidedProgramDispatch::Optimized,
        );
    }

    #[test]
    fn test_profile_guided_program_checkpoint_initial_record_timeout_race() {
        let client = cpu_client(2);
        let base_session = Session::builder().client(client).build().unwrap();
        let (baseline, lowered) = profile_agreement_programs(&base_session, 1);
        let options = ProfileGuidedOptimizationOptions::new(1, 2).unwrap().with_agreement_timeout(Duration::ZERO);
        fn agreement_state(program: &ProfileGuidedProgram) -> &Arc<ProfileGuidedOptimizationAgreementState> {
            match &program.state.shared {
                ProfileGuidedOptimizationState::MultiProcess(state) => state,
                ProfileGuidedOptimizationState::SingleProcess(_) => panic!("expected multi-process agreement"),
            }
        }

        // Case 1: Follower times out on initial `receive("/init", 0)` while leader already published `Continue` into
        // `records` (simulated via an exchange whose first receive of `/init` times out and whose publish reads back
        // `Continue`).
        struct FirstReceiveTimeoutExchange {
            inner: TestExchange,
            timed_out_once: AtomicBool,
        }

        impl CompilationArtifactExchange for FirstReceiveTimeoutExchange {
            fn process_index(&self) -> usize {
                self.inner.process_index()
            }

            fn process_count(&self) -> usize {
                self.inner.process_count()
            }

            fn publish(&self, key: &[u8], artifact: &[u8]) -> Result<(), CompilationArtifactExchangeError> {
                self.inner.publish(key, artifact)
            }

            fn receive(
                &self,
                key: &[u8],
                timeout: Duration,
            ) -> Result<Option<Vec<u8>>, CompilationArtifactExchangeError> {
                if key.ends_with(b"/init") && !self.timed_out_once.swap(true, Ordering::SeqCst) {
                    return Ok(None);
                }
                self.inner.receive(key, timeout)
            }
        }

        let continue_records = Arc::new(TestExchangeRecords::default());
        let follower_continue_exchange = Arc::new(FirstReceiveTimeoutExchange {
            inner: TestExchange::new(1, 2, Arc::clone(&continue_records)),
            timed_out_once: AtomicBool::new(false),
        });
        let follower_continue_session = Session::builder()
            .client(client)
            .compilation_cache(
                CompilationCache::new()
                    .with_artifact_exchange(follower_continue_exchange, CompilationArtifactExchangePolicy::Disabled),
            )
            .build()
            .unwrap();
        let follower_continue =
            ProfileGuidedProgram::new(follower_continue_session, Arc::clone(&baseline), lowered.clone(), options)
                .unwrap();
        let init_key =
            [PROFILE_EXCHANGE_KEY_PREFIX, agreement_state(&follower_continue).agreement_key.as_slice(), b"/init"]
                .concat();
        continue_records.insert(init_key, ProfileGuidedOptimizationRecord::Continue.to_bytes());
        assert_eq!(follower_continue.checkpoint(), Ok(()));
        assert!(matches!(follower_continue.phase(), ProfileGuidedOptimizationPhase::Profiling { .. }));
        assert!(!agreement_state(&follower_continue).is_settled());

        // Case 2: Follower times out on initial `receive("/init", 0)` and loses the race to leader's `Candidate`.
        // The follower compiles, votes `/init/vote/1 = Commit`, and commits on the `/init/decision` that names `/init`.
        let candidate_records = Arc::new(TestExchangeRecords::default());
        let follower_candidate_exchange = Arc::new(FirstReceiveTimeoutExchange {
            inner: TestExchange::new(1, 2, Arc::clone(&candidate_records)),
            timed_out_once: AtomicBool::new(false),
        });
        let follower_candidate_session = Session::builder()
            .client(client)
            .compilation_cache(
                CompilationCache::new()
                    .with_artifact_exchange(follower_candidate_exchange, CompilationArtifactExchangePolicy::Disabled),
            )
            .build()
            .unwrap();
        let follower_candidate =
            ProfileGuidedProgram::new(follower_candidate_session, Arc::clone(&baseline), lowered, options).unwrap();
        let prefix =
            [PROFILE_EXCHANGE_KEY_PREFIX, agreement_state(&follower_candidate).agreement_key.as_slice()].concat();
        candidate_records.insert(
            [prefix.as_slice(), b"/init"].concat(),
            ProfileGuidedOptimizationRecord::Candidate { profile: instruction_costs(&[("sine.1", 3.0)]) }.to_bytes(),
        );
        candidate_records.insert(
            [prefix.as_slice(), b"/init/decision"].concat(),
            ProfileGuidedOptimizationRecord::CommitCandidate { suffix: "/init".to_string() }.to_bytes(),
        );
        assert_eq!(follower_candidate.checkpoint(), Ok(()));
        assert_eq!(
            follower_candidate.phase(),
            ProfileGuidedOptimizationPhase::Optimized { profiles_collected: 0, profile_attempts: 0 },
        );
        assert_eq!(
            candidate_records.snapshot().get([prefix.as_slice(), b"/init/vote/1"].concat().as_slice()),
            Some(&ProfileGuidedOptimizationRecord::Commit.to_bytes()),
        );
    }

    #[test]
    fn test_profile_guided_program_checkpoint_recovery() {
        let client = cpu_client(2);
        let base_session = Session::builder().client(client).build().unwrap();
        let (baseline, lowered) = profile_agreement_programs(&base_session, 1);
        let options = ProfileGuidedOptimizationOptions::new(1, 2)
            .unwrap()
            .with_warmup_executions(0)
            .with_agreement_timeout(Duration::ZERO);
        let disabled = CompilationArtifactExchangePolicy::Disabled;
        let program = |exchange: TestExchange, policy: CompilationArtifactExchangePolicy| {
            let cache = CompilationCache::new().with_artifact_exchange(Arc::new(exchange), policy);
            let session = Session::builder().client(client).compilation_cache(cache).build().unwrap();
            ProfileGuidedProgram::new(session, Arc::clone(&baseline), lowered.clone(), options).unwrap()
        };
        fn agreement_state(program: &ProfileGuidedProgram) -> &Arc<ProfileGuidedOptimizationAgreementState> {
            match &program.state.shared {
                ProfileGuidedOptimizationState::MultiProcess(state) => state,
                ProfileGuidedOptimizationState::SingleProcess(_) => panic!("expected multi-process agreement"),
            }
        }
        let key = |program: &ProfileGuidedProgram, suffix: &str| {
            [PROFILE_EXCHANGE_KEY_PREFIX, agreement_state(program).agreement_key.as_slice(), suffix.as_bytes()].concat()
        };
        let candidate =
            |cost| ProfileGuidedOptimizationRecord::Candidate { profile: instruction_costs(&[("sine.1", cost)]) };
        let unreadable_decision = |reason: &str| {
            Err(Error::from(ProgramError::InvalidArgument {
                message: format!(
                    "profile-guided optimization executed nothing, because this process cannot read the decision of \
                     the processes of the program: {reason}",
                ),
            }))
        };

        // A handle that attaches to the records of an agreement that already ended follows the runtime decision at
        // call `0`, whatever the initial record holds. Here the processes rejected the initial candidate and later
        // committed to another one, so replaying the initial record would select the wrong executable.
        for process in [0, 1] {
            let records = Arc::new(TestExchangeRecords::default());
            let rejoined = program(TestExchange::new(process, 2, Arc::clone(&records)), disabled);
            let committed = ProfileGuidedOptimizationRecord::CommitCandidate { suffix: "/proposal/3".to_string() };
            let rejected = ProfileGuidedOptimizationRecord::Abort { reason: "rejected".to_string() };
            records.insert(key(&rejoined, "/init"), candidate(1.0).to_bytes());
            records.insert(key(&rejoined, "/init/decision"), rejected.to_bytes());
            records.insert(key(&rejoined, "/proposal/3"), candidate(9.0).to_bytes());
            records.insert(key(&rejoined, "/decision"), committed.to_bytes());
            let recorded = records.snapshot();
            assert_eq!(rejoined.checkpoint(), Ok(()));
            assert!(agreement_state(&rejoined).is_settled());
            assert_eq!(agreement_state(&rejoined).committed_record_suffix(), Some("/proposal/3".to_string()));
            assert_eq!(records.snapshot(), recorded);
            assert_eq!(rejoined.claim_submitted_dispatch(true).unwrap().0, ProfileGuidedProgramDispatch::Optimized);
        }

        // A recorded abort settles the handle on its baseline.
        let records = Arc::new(TestExchangeRecords::default());
        let aborted = program(TestExchange::new(1, 2, Arc::clone(&records)), disabled);
        let stopped = ProfileGuidedOptimizationRecord::Abort { reason: "process 0 stopped".to_string() };
        records.insert(key(&aborted, "/decision"), stopped.to_bytes());
        assert_eq!(aborted.checkpoint(), Ok(()));
        assert_eq!(
            aborted.phase(),
            ProfileGuidedOptimizationPhase::Failed {
                profiles_collected: 0,
                profile_attempts: 0,
                reason: "process 0 stopped".to_string(),
            },
        );
        assert_eq!(aborted.claim_submitted_dispatch(true).unwrap().0, ProfileGuidedProgramDispatch::Baseline);

        // A bare commit names no candidate, so it is not a decision and the handle dispatches nothing.
        let records = Arc::new(TestExchangeRecords::default());
        let malformed = program(TestExchange::new(1, 2, Arc::clone(&records)), disabled);
        records.insert(key(&malformed, "/decision"), ProfileGuidedOptimizationRecord::Commit.to_bytes());
        assert_eq!(
            malformed.checkpoint(),
            unreadable_decision(
                "compilation artifact exchange is incompatible: the decision is neither a commit of a candidate nor \
                 an abort",
            ),
        );
        assert!(!agreement_state(&malformed).is_settled());
        assert_eq!(*agreement_state(&malformed).checkpoint.lock().unwrap(), 0);
        assert!(malformed.claim_submitted_dispatch(true).is_err());

        // A follower whose vote on a runtime proposal is recorded waits for the decision before it dispatches, because
        // the leader can still count that vote. Here the follower can neither read a decision nor publish an abort.
        let records = Arc::new(TestExchangeRecords::default());
        let voted =
            program(TestExchange { publish_fails: true, ..TestExchange::new(1, 2, Arc::clone(&records)) }, disabled);
        records.insert(key(&voted, "/init"), ProfileGuidedOptimizationRecord::Continue.to_bytes());
        records.insert(key(&voted, "/vote/1"), ProfileGuidedOptimizationRecord::Commit.to_bytes());
        assert_eq!(
            voted.checkpoint(),
            unreadable_decision("compilation artifact exchange failed: expected publish failure"),
        );
        assert_eq!(
            agreement_state(&voted).lifecycle().pending_record,
            Some(ProfileGuidedOptimizationPendingRecord::RuntimeDecision { decision: None }),
        );
        assert!(voted.claim_submitted_dispatch(true).is_err());
        assert_eq!(voted.statistics().baseline_executions(), 0);
        let committed = ProfileGuidedOptimizationRecord::CommitCandidate { suffix: "/proposal/2".to_string() };
        records.insert(key(&voted, "/proposal/2"), candidate(9.0).to_bytes());
        records.insert(key(&voted, "/decision"), committed.to_bytes());
        assert_eq!(voted.claim_submitted_dispatch(true).unwrap().0, ProfileGuidedProgramDispatch::Optimized);

        // A leader that could not publish its decision keeps it, and publishes it on a later call instead of waiting
        // for a record that only it writes.
        let committed = ProfileGuidedOptimizationRecord::CommitCandidate { suffix: "/proposal/1".to_string() };
        let pending =
            Some(ProfileGuidedOptimizationPendingRecord::RuntimeDecision { decision: Some(committed.clone()) });
        let failing =
            program(TestExchange { publish_fails: true, ..TestExchange::new(0, 2, Arc::default()) }, disabled);
        agreement_state(&failing).lifecycle().pending_record = pending.clone();
        assert_eq!(
            failing.checkpoint(),
            unreadable_decision("compilation artifact exchange failed: expected publish failure"),
        );
        assert_eq!(agreement_state(&failing).lifecycle().pending_record, pending);
        let records = Arc::new(TestExchangeRecords::default());
        let leader = program(TestExchange::new(0, 2, Arc::clone(&records)), disabled);
        records.insert(key(&leader, "/proposal/1"), candidate(9.0).to_bytes());
        agreement_state(&leader).lifecycle().pending_record = pending;
        assert_eq!(leader.checkpoint(), Ok(()));
        assert_eq!(records.snapshot().get(&key(&leader, "/decision")), Some(&committed.to_bytes()));
        assert_eq!(agreement_state(&leader).committed_record_suffix(), Some("/proposal/1".to_string()));

        // A handle that is past call `0` also follows a decision that appears in the records, which handles of the
        // same program reach through another exchange object. Without that, this handle would keep its baseline while
        // a handle that another process recreated finds the decision at its call `0`.
        let records = Arc::new(TestExchangeRecords::default());
        let lagging = program(TestExchange::new(0, 2, Arc::clone(&records)), disabled);
        assert_eq!(lagging.checkpoint(), Ok(()));
        assert_eq!(*agreement_state(&lagging).checkpoint.lock().unwrap(), 1);
        let committed = ProfileGuidedOptimizationRecord::CommitCandidate { suffix: "/proposal/3".to_string() };
        records.insert(key(&lagging, "/proposal/3"), candidate(9.0).to_bytes());
        records.insert(key(&lagging, "/decision"), committed.to_bytes());
        assert_eq!(lagging.claim_submitted_dispatch(true).unwrap().0, ProfileGuidedProgramDispatch::Optimized);
        assert_eq!(lagging.statistics().baseline_executions(), 0);

        // A follower that rejects a candidate follows the decision that wins over its abort. Here the processes
        // already committed to the restored candidate, which this follower cannot compile because it must share
        // artifacts and none is published. Its calls fail instead of running the baseline. A wait for an artifact
        // that times out may be transient, so every later call repeats the compilation and none records the failure.
        let sharing = CompilationArtifactExchangePolicy::RequireSharing { timeout: Duration::from_millis(10) };
        let records = Arc::new(TestExchangeRecords::default());
        let rejecting = program(TestExchange::new(1, 2, Arc::clone(&records)), sharing);
        let committed = ProfileGuidedOptimizationRecord::CommitCandidate { suffix: "/init".to_string() };
        records.insert(key(&rejecting, "/init"), candidate(9.0).to_bytes());
        records.insert(key(&rejecting, "/init/decision"), committed.to_bytes());
        assert!(matches!(rejecting.checkpoint(), Err(Error::Core(_))));
        assert!(matches!(
            ProfileGuidedOptimizationRecord::from_bytes(&records.snapshot()[&key(&rejecting, "/init/vote/1")]),
            Ok(ProfileGuidedOptimizationRecord::Abort { .. }),
        ));
        assert_eq!(agreement_state(&rejecting).committed_record_suffix(), Some("/init".to_string()));
        for _ in 0..2 * MAXIMUM_RECOMPILATION_ATTEMPTS {
            assert!(matches!(rejecting.claim_submitted_dispatch(true), Err(Error::Core(_))));
            assert!(rejecting.state.replacement_failure.get().is_none());
        }
        assert_eq!(rejecting.statistics().recompilations(), 1 + 2 * MAXIMUM_RECOMPILATION_ATTEMPTS as u64);
        assert_eq!(rejecting.statistics().baseline_executions(), 0);
        assert_eq!(rejecting.state.creation_session.compilation_cache().statistics().compilations, 0);

        // The leader then publishes its artifact, which this simulated process cannot restore. That failure cannot
        // go away, so the call that finds it records it, and later calls fail with it without compiling again.
        let publishing = program(TestExchange::new(0, 2, Arc::clone(&records)), sharing);
        assert!(publishing.compile_with_profile(&instruction_costs(&[("sine.1", 9.0)])).is_ok());
        let recompilations = rejecting.statistics().recompilations() + 1;
        for _ in 0..2 {
            assert!(matches!(
                rejecting.claim_submitted_dispatch(true),
                Err(Error::Core(error)) if error.to_string()
                    == "compilation artifact exchange requirement was not satisfied: received compilation artifact \
                        is incompatible",
            ));
            assert!(rejecting.state.replacement_failure.get().is_some());
            assert_eq!(rejecting.statistics().recompilations(), recompilations);
        }
        assert_eq!(rejecting.statistics().baseline_executions(), 0);

        // A process stops the agreement once as many of its calls claimed no profiling attempt as serialized
        // synchronous calls need to resolve its profiling, which is two attempts of up to nine calls each. Calls
        // whose executions fail release their attempts and never count, however many there are.
        let maximum_unclaimed_calls = 2 * (MAXIMUM_CONSECUTIVE_PROFILE_DEFERRALS + 1);
        let records = Arc::new(TestExchangeRecords::default());
        let leader = program(TestExchange::new(0, 2, Arc::clone(&records)), disabled);
        for call in 1..=3 * maximum_unclaimed_calls {
            let profile_key = key(&leader, &format!("/profile/{call}/1"));
            records.insert(profile_key, ProfileGuidedOptimizationRecord::Continue.to_bytes());
        }
        assert_eq!(leader.checkpoint(), Ok(()));
        for _ in 0..maximum_unclaimed_calls + 2 {
            assert_eq!(
                leader.claim_submitted_dispatch(true).unwrap().0,
                ProfileGuidedProgramDispatch::ProfiledBaseline,
            );
            leader.release_profiling_attempt();
        }
        assert_eq!(agreement_state(&leader).lifecycle().unclaimed_calls, 0);
        for _ in 0..maximum_unclaimed_calls {
            assert_eq!(leader.claim_submitted_dispatch(false).unwrap().0, ProfileGuidedProgramDispatch::Baseline);
        }
        assert!(!agreement_state(&leader).is_settled());
        assert_eq!(leader.claim_submitted_dispatch(false).unwrap().0, ProfileGuidedProgramDispatch::Baseline);
        let reason = format!(
            "profiling did not complete, because {maximum_unclaimed_calls} call(s) claimed no profiling attempt"
        );
        assert_eq!(
            records.snapshot().get(&key(&leader, "/decision")),
            Some(&ProfileGuidedOptimizationRecord::Abort { reason: reason.clone() }.to_bytes()),
        );
        assert_eq!(
            leader.phase(),
            ProfileGuidedOptimizationPhase::Failed {
                profiles_collected: 0,
                profile_attempts: 0,
                reason: reason.clone()
            },
        );

        // Calls that pass while a capture is in flight do not count, however many there are, so a slow capture can
        // finish. Once it is released, the calls that claim nothing count again.
        let records = Arc::new(TestExchangeRecords::default());
        let leader = program(TestExchange::new(0, 2, Arc::clone(&records)), disabled);
        for call in 1..=2 * maximum_unclaimed_calls {
            let profile_key = key(&leader, &format!("/profile/{call}/1"));
            records.insert(profile_key, ProfileGuidedOptimizationRecord::Continue.to_bytes());
        }
        assert_eq!(leader.checkpoint(), Ok(()));
        assert_eq!(leader.claim_submitted_dispatch(true).unwrap().0, ProfileGuidedProgramDispatch::ProfiledBaseline);
        for _ in 0..maximum_unclaimed_calls + 2 {
            assert_eq!(leader.claim_submitted_dispatch(false).unwrap().0, ProfileGuidedProgramDispatch::Baseline);
        }
        assert_eq!(agreement_state(&leader).lifecycle().unclaimed_calls, 0);
        assert!(!agreement_state(&leader).is_settled());
        leader.release_profiling_attempt();
        assert_eq!(leader.claim_submitted_dispatch(false).unwrap().0, ProfileGuidedProgramDispatch::Baseline);
        assert_eq!(agreement_state(&leader).lifecycle().unclaimed_calls, 1);

        // A follower that stalls contributes the abort itself and proposes it as the decision, in the words that the
        // leader uses for the abort of a follower.
        let records = Arc::new(TestExchangeRecords::default());
        let follower = program(TestExchange::new(1, 2, Arc::clone(&records)), disabled);
        agreement_state(&follower).lifecycle().unclaimed_calls = maximum_unclaimed_calls;
        *agreement_state(&follower).checkpoint.lock().unwrap() = 1;
        assert_eq!(follower.checkpoint(), Ok(()));
        assert_eq!(
            records.snapshot().get(&key(&follower, "/profile/1/1")),
            Some(&ProfileGuidedOptimizationRecord::Abort { reason: reason.clone() }.to_bytes()),
        );
        let stopped = format!("process 1 stopped: {reason}");
        assert_eq!(
            records.snapshot().get(&key(&follower, "/decision")),
            Some(&ProfileGuidedOptimizationRecord::Abort { reason: stopped.clone() }.to_bytes()),
        );
        assert_eq!(
            follower.phase(),
            ProfileGuidedOptimizationPhase::Failed { profiles_collected: 0, profile_attempts: 0, reason: stopped },
        );

        // The bound applies only while a process still needs a profile. A process whose profiling completed after
        // that many calls passed contributes its profile, and the agreement goes on.
        let records = Arc::new(TestExchangeRecords::default());
        let follower = program(TestExchange::new(1, 2, Arc::clone(&records)), disabled);
        {
            let mut lifecycle = agreement_state(&follower).lifecycle();
            lifecycle.unclaimed_calls = maximum_unclaimed_calls;
            lifecycle.enter_compiling();
            lifecycle.contribution_aggregated(instruction_costs(&[("sine.1", 9.0)]));
        }
        *agreement_state(&follower).checkpoint.lock().unwrap() = 1;
        records.insert(key(&follower, "/proposal/1"), ProfileGuidedOptimizationRecord::Continue.to_bytes());
        assert_eq!(follower.checkpoint(), Ok(()));
        assert_eq!(records.snapshot().get(&key(&follower, "/profile/1/1")), Some(&candidate(9.0).to_bytes()));
        assert_eq!(records.snapshot().get(&key(&follower, "/decision")), None);
        assert!(!agreement_state(&follower).is_settled());

        // A follower acts on the contribution that the exchange holds for its process, which another handle of the
        // program published first here, and not on the abort that it meant to contribute. It follows the proposal
        // with the other processes instead of settling on its baseline alone, and then the decision that they reach.
        let records = Arc::new(TestExchangeRecords::default());
        let follower = program(TestExchange::new(1, 2, Arc::clone(&records)), disabled);
        agreement_state(&follower).lifecycle().unclaimed_calls = maximum_unclaimed_calls;
        *agreement_state(&follower).checkpoint.lock().unwrap() = 1;
        records.insert(key(&follower, "/profile/1/1"), ProfileGuidedOptimizationRecord::Continue.to_bytes());
        records.insert(key(&follower, "/proposal/1"), ProfileGuidedOptimizationRecord::Continue.to_bytes());
        assert_eq!(follower.checkpoint(), Ok(()));
        assert_eq!(records.snapshot().get(&key(&follower, "/decision")), None);
        assert!(!agreement_state(&follower).is_settled());
        let committed = ProfileGuidedOptimizationRecord::CommitCandidate { suffix: "/proposal/2".to_string() };
        records.insert(key(&follower, "/proposal/2"), candidate(9.0).to_bytes());
        records.insert(key(&follower, "/decision"), committed.to_bytes());
        assert_eq!(follower.claim_submitted_dispatch(true).unwrap().0, ProfileGuidedProgramDispatch::Optimized);
        assert_eq!(follower.statistics().baseline_executions(), 0);

        // A process that can publish neither its contribution nor the abort that answers that failure does not settle
        // on its baseline, because the other processes may have committed. The abort stays pending for its next call.
        let records = Arc::new(TestExchangeRecords::default());
        let failing =
            program(TestExchange { publish_fails: true, ..TestExchange::new(1, 2, Arc::clone(&records)) }, disabled);
        *agreement_state(&failing).checkpoint.lock().unwrap() = 1;
        assert_eq!(
            failing.checkpoint(),
            unreadable_decision("compilation artifact exchange failed: expected publish failure"),
        );
        assert!(!agreement_state(&failing).is_settled());
        assert_eq!(*agreement_state(&failing).checkpoint.lock().unwrap(), 1);
        assert!(matches!(
            agreement_state(&failing).lifecycle().pending_record,
            Some(ProfileGuidedOptimizationPendingRecord::RuntimeDecision {
                decision: Some(ProfileGuidedOptimizationRecord::Abort { .. }),
            }),
        ));

        // A call that repeats a step of the initial record first follows a runtime decision that the records hold.
        // Here the step is still pending on this handle, while other handles of the program rejected the restored
        // candidate, profiled, and committed to another one. Following the old rejection would keep the baseline.
        for process in [0, 1] {
            for pending in [
                ProfileGuidedOptimizationPendingRecord::InitialRecord,
                ProfileGuidedOptimizationPendingRecord::InitialDecision { decision: None },
            ] {
                let records = Arc::new(TestExchangeRecords::default());
                let retrying = program(TestExchange::new(process, 2, Arc::clone(&records)), disabled);
                agreement_state(&retrying).lifecycle().pending_record = Some(pending);
                let rejected = ProfileGuidedOptimizationRecord::Abort { reason: "rejected".to_string() };
                let committed = ProfileGuidedOptimizationRecord::CommitCandidate { suffix: "/proposal/3".to_string() };
                records.insert(key(&retrying, "/init"), candidate(1.0).to_bytes());
                records.insert(key(&retrying, "/init/decision"), rejected.to_bytes());
                records.insert(key(&retrying, "/proposal/3"), candidate(9.0).to_bytes());
                records.insert(key(&retrying, "/decision"), committed.to_bytes());
                assert_eq!(retrying.claim_submitted_dispatch(true).unwrap().0, ProfileGuidedProgramDispatch::Optimized);
                assert_eq!(agreement_state(&retrying).committed_record_suffix(), Some("/proposal/3".to_string()));
                assert_eq!(agreement_state(&retrying).lifecycle().pending_record, None);
                assert_eq!(retrying.statistics().baseline_executions(), 0);
            }
        }

        // A follower whose vote the records hold resolves the decision at whatever call its handle is, because the
        // leader can still count that vote and commit. Here another handle of the program voted, and this one already
        // ran a call. It cannot publish the abort that answers the missing decision, so its call fails instead of
        // running the baseline, and it follows the commit once the leader publishes it.
        let records = Arc::new(TestExchangeRecords::default());
        let voted =
            program(TestExchange { publish_fails: true, ..TestExchange::new(1, 2, Arc::clone(&records)) }, disabled);
        *agreement_state(&voted).checkpoint.lock().unwrap() = 1;
        records.insert(key(&voted, "/proposal/1"), candidate(9.0).to_bytes());
        records.insert(key(&voted, "/vote/1"), ProfileGuidedOptimizationRecord::Commit.to_bytes());
        assert_eq!(
            voted.claim_submitted_dispatch(true).map(|_| ()),
            unreadable_decision("compilation artifact exchange failed: expected publish failure"),
        );
        assert_eq!(
            agreement_state(&voted).lifecycle().pending_record,
            Some(ProfileGuidedOptimizationPendingRecord::RuntimeDecision { decision: None }),
        );
        let committed = ProfileGuidedOptimizationRecord::CommitCandidate { suffix: "/proposal/1".to_string() };
        records.insert(key(&voted, "/decision"), committed.to_bytes());
        assert_eq!(voted.claim_submitted_dispatch(true).unwrap().0, ProfileGuidedProgramDispatch::Optimized);
        assert_eq!(voted.statistics().baseline_executions(), 0);

        // A follower that can write answers the missing decision with an abort, which the leader then follows instead
        // of its own commit. A step of the initial record that is pending on the handle does not hide the vote.
        for pending in [None, Some(ProfileGuidedOptimizationPendingRecord::InitialDecision { decision: None })] {
            let records = Arc::new(TestExchangeRecords::default());
            let voted = program(TestExchange::new(1, 2, Arc::clone(&records)), disabled);
            *agreement_state(&voted).checkpoint.lock().unwrap() = 1;
            agreement_state(&voted).lifecycle().pending_record = pending;
            records.insert(key(&voted, "/proposal/1"), candidate(9.0).to_bytes());
            records.insert(key(&voted, "/vote/1"), ProfileGuidedOptimizationRecord::Commit.to_bytes());
            assert_eq!(voted.claim_submitted_dispatch(true).unwrap().0, ProfileGuidedProgramDispatch::Baseline);
            let aborted =
                ProfileGuidedOptimizationRecord::Abort { reason: "process 0 published no decision within 0ns".into() };
            assert_eq!(records.snapshot().get(&key(&voted, "/decision")), Some(&aborted.to_bytes()));
            let leader = program(TestExchange::new(0, 2, Arc::clone(&records)), disabled);
            agreement_state(&leader).lifecycle().pending_record =
                Some(ProfileGuidedOptimizationPendingRecord::RuntimeDecision { decision: Some(committed.clone()) });
            assert_eq!(leader.claim_submitted_dispatch(true).unwrap().0, ProfileGuidedProgramDispatch::Baseline);
        }

        // A process that cannot write still follows a decision that it can read. Here the follower already published
        // its abort, so the leader stops repeating the publication of its own commit and settles with the follower.
        let records = Arc::new(TestExchangeRecords::default());
        let leader =
            program(TestExchange { publish_fails: true, ..TestExchange::new(0, 2, Arc::clone(&records)) }, disabled);
        let pending = Some(ProfileGuidedOptimizationPendingRecord::RuntimeDecision { decision: Some(committed) });
        agreement_state(&leader).lifecycle().pending_record = pending.clone();
        assert_eq!(
            leader.checkpoint(),
            unreadable_decision("compilation artifact exchange failed: expected publish failure"),
        );
        assert_eq!(agreement_state(&leader).lifecycle().pending_record, pending);
        let rejected = ProfileGuidedOptimizationRecord::Abort { reason: "rejected".to_string() };
        records.insert(key(&leader, "/decision"), rejected.to_bytes());
        assert_eq!(leader.claim_submitted_dispatch(true).unwrap().0, ProfileGuidedProgramDispatch::Baseline);
        assert_eq!(
            leader.phase(),
            ProfileGuidedOptimizationPhase::Failed {
                profiles_collected: 0,
                profile_attempts: 0,
                reason: "rejected".to_string(),
            },
        );

        // A state whose join record can be neither published nor read dispatches nothing and joins again at the next
        // call, without repeating its initial record.
        let records = Arc::new(TestExchangeRecords::default());
        let joining =
            program(TestExchange { publish_fails: true, ..TestExchange::new(1, 2, Arc::clone(&records)) }, disabled);
        records.insert(key(&joining, "/init"), ProfileGuidedOptimizationRecord::Continue.to_bytes());
        assert_eq!(
            joining.claim_submitted_dispatch(true).map(|_| ()),
            unreadable_decision("compilation artifact exchange failed: expected publish failure"),
        );
        assert_eq!(
            agreement_state(&joining).lifecycle().pending_record,
            Some(ProfileGuidedOptimizationPendingRecord::Join),
        );
        assert_eq!(*agreement_state(&joining).checkpoint.lock().unwrap(), 0);
        records.insert(key(&joining, "/join/1"), agreement_state(&joining).identity.to_vec());
        assert_eq!(joining.checkpoint(), Ok(()));
        assert_eq!(agreement_state(&joining).lifecycle().pending_record, None);
        assert_eq!(*agreement_state(&joining).checkpoint.lock().unwrap(), 1);
        assert!(!agreement_state(&joining).is_settled());

        // A second state of a process stops the agreement before it dispatches its baseline, whether its initial
        // record continues or holds a candidate that the processes rejected. The other processes may be deciding a
        // proposal that the first state of this process votes on, at a call that this state cannot know.
        let second_state = ProfileGuidedOptimizationRecord::Abort {
            reason: "process 1 joined the agreement with a second state".to_string(),
        };
        let rejected = ProfileGuidedOptimizationRecord::Abort { reason: "rejected".to_string() };
        for (initial, initial_decision, pending) in [
            (ProfileGuidedOptimizationRecord::Continue, None, None),
            (candidate(1.0), Some(&rejected), None),
            (
                candidate(1.0),
                Some(&rejected),
                Some(ProfileGuidedOptimizationPendingRecord::InitialDecision { decision: None }),
            ),
        ] {
            let records = Arc::new(TestExchangeRecords::default());
            let second = program(TestExchange::new(1, 2, Arc::clone(&records)), disabled);
            agreement_state(&second).lifecycle().pending_record = pending;
            records.insert(key(&second, "/init"), initial.to_bytes());
            if let Some(initial_decision) = initial_decision {
                records.insert(key(&second, "/init/decision"), initial_decision.to_bytes());
            }
            records.insert(key(&second, "/join/1"), vec![0; 32]);
            assert_eq!(second.claim_submitted_dispatch(true).unwrap().0, ProfileGuidedProgramDispatch::Baseline);
            assert_eq!(records.snapshot().get(&key(&second, "/join/1")), Some(&vec![0; 32]));
            assert_eq!(records.snapshot().get(&key(&second, "/decision")), Some(&second_state.to_bytes()));
            assert_eq!(
                second.phase(),
                ProfileGuidedOptimizationPhase::Failed {
                    profiles_collected: 0,
                    profile_attempts: 0,
                    reason: "process 1 joined the agreement with a second state".to_string(),
                },
            );
        }

        // A second state follows a commit that the processes decided after it looked the decision up, instead of the
        // abort that it proposes.
        for process in [0, 1] {
            let records = Arc::new(TestExchangeRecords::default());
            let second = program(TestExchange::new(process, 2, Arc::clone(&records)), disabled);
            let committed = ProfileGuidedOptimizationRecord::CommitCandidate { suffix: "/proposal/3".to_string() };
            records.insert(key(&second, &format!("/join/{process}")), vec![0; 32]);
            records.insert(key(&second, "/proposal/3"), candidate(9.0).to_bytes());
            records.insert(key(&second, "/decision"), committed.to_bytes());
            let mut next_call = 0;
            assert_eq!(
                second.join_agreement(agreement_state(&second), &second.agreement().unwrap(), &mut next_call),
                Ok(()),
            );
            assert_eq!(next_call, 1);
            assert_eq!(agreement_state(&second).committed_record_suffix(), Some("/proposal/3".to_string()));
            assert_eq!(second.claim_submitted_dispatch(true).unwrap().0, ProfileGuidedProgramDispatch::Optimized);
        }
    }

    #[test]
    fn test_profile_guided_program_checkpoint_second_state() {
        let client = cpu_client(2);
        let base_session = Session::builder().client(client).build().unwrap();
        let (baseline, lowered) = profile_agreement_programs(&base_session, 1);
        let options =
            ProfileGuidedOptimizationOptions::new(1, 2).unwrap().with_agreement_timeout(Duration::from_secs(5));
        let program = |records: &Arc<TestExchangeRecords>, process_index| {
            let exchange =
                TestExchange { wait_for_records: true, ..TestExchange::new(process_index, 2, Arc::clone(records)) };
            let cache = CompilationCache::new()
                .with_artifact_exchange(Arc::new(exchange), CompilationArtifactExchangePolicy::Disabled);
            let session = Session::builder().client(client).compilation_cache(cache).build().unwrap();
            ProfileGuidedProgram::new(session, Arc::clone(&baseline), lowered.clone(), options).unwrap()
        };
        fn agreement_state(program: &ProfileGuidedProgram) -> &Arc<ProfileGuidedOptimizationAgreementState> {
            match &program.state.shared {
                ProfileGuidedOptimizationState::MultiProcess(state) => state,
                ProfileGuidedOptimizationState::SingleProcess(_) => panic!("expected multi-process agreement"),
            }
        }
        let key = |program: &ProfileGuidedProgram, suffix: &str| {
            [PROFILE_EXCHANGE_KEY_PREFIX, agreement_state(program).agreement_key.as_slice(), suffix.as_bytes()].concat()
        };
        let claim_both = |leader: &ProfileGuidedProgram, follower: &ProfileGuidedProgram, allow_profiling: bool| {
            thread::scope(|scope| {
                let leader = scope.spawn(|| leader.claim_submitted_dispatch(allow_profiling).unwrap().0);
                let follower = scope.spawn(|| follower.claim_submitted_dispatch(allow_profiling).unwrap().0);
                (leader.join().unwrap(), follower.join().unwrap())
            })
        };

        // Warms up and profiles one state of each process, which leaves the processes ready to propose a candidate, to
        // vote on it, and to commit at their next call.
        let profile_both = |leader: &ProfileGuidedProgram, follower: &ProfileGuidedProgram| {
            assert_eq!(
                claim_both(leader, follower, true),
                (ProfileGuidedProgramDispatch::WarmupBaseline, ProfileGuidedProgramDispatch::WarmupBaseline),
            );
            for program in [leader, follower] {
                agreement_state(program).lifecycle().local.warmup_succeeded();
            }
            assert_eq!(
                claim_both(leader, follower, true),
                (ProfileGuidedProgramDispatch::ProfiledBaseline, ProfileGuidedProgramDispatch::ProfiledBaseline),
            );
            for (program, cost) in [(leader, 1.0), (follower, 3.0)] {
                let mut lifecycle = agreement_state(program).lifecycle();
                let profile = PjrtFeedbackDirectedProfile::from_bytes(instruction_costs(&[("sine.1", cost)]));
                let collected = lifecycle.local.profiling_succeeded(profile, options).unwrap();
                let aggregated = PjrtFeedbackDirectedProfile::aggregated(&collected, 100).unwrap();
                lifecycle.contribution_aggregated(aggregated.bytes().to_vec());
            }
        };
        let second_state = ProfileGuidedOptimizationPhase::Failed {
            profiles_collected: 0,
            profile_attempts: 0,
            reason: "process 1 joined the agreement with a second state".to_string(),
        };

        // The first state of each process joins the agreement at call `0`.
        let records = Arc::new(TestExchangeRecords::default());
        let (leader, follower) = (program(&records, 0), program(&records, 1));
        profile_both(&leader, &follower);
        for (process, program) in [(0, &leader), (1, &follower)] {
            assert_eq!(
                records.snapshot().get(&key(program, &format!("/join/{process}"))),
                Some(&agreement_state(program).identity.to_vec()),
            );
        }

        // Process 1 submits its next call through a second state, which starts at call `0` while process 0 is about to
        // decide a proposal at call `2`. That state stops the agreement before it dispatches its baseline. Without the
        // abort, the first state of process 1 would contribute and vote at its own next call, and process 0 would
        // switch to the optimized executable at the call that the second state executed on the baseline.
        let second = program(&records, 1);
        assert_eq!(second.claim_submitted_dispatch(false).unwrap().0, ProfileGuidedProgramDispatch::Baseline);
        assert_eq!(second.phase(), second_state);
        assert_eq!(
            claim_both(&leader, &follower, false),
            (ProfileGuidedProgramDispatch::Baseline, ProfileGuidedProgramDispatch::Baseline),
        );
        assert_eq!(leader.statistics().recompilations(), 0);
        assert_eq!(follower.statistics().recompilations(), 0);
        assert!(matches!(
            leader.phase(),
            ProfileGuidedOptimizationPhase::Failed { reason, .. }
                if reason == "process 1 joined the agreement with a second state",
        ));

        // Processes that already committed keep their optimized executable, and a second state follows their commit.
        let records = Arc::new(TestExchangeRecords::default());
        let (leader, follower) = (program(&records, 0), program(&records, 1));
        profile_both(&leader, &follower);
        assert_eq!(
            claim_both(&leader, &follower, false),
            (ProfileGuidedProgramDispatch::Optimized, ProfileGuidedProgramDispatch::Optimized),
        );
        let second = program(&records, 1);
        assert_eq!(second.claim_submitted_dispatch(false).unwrap().0, ProfileGuidedProgramDispatch::Optimized);
        assert_eq!(
            claim_both(&leader, &follower, false),
            (ProfileGuidedProgramDispatch::Optimized, ProfileGuidedProgramDispatch::Optimized),
        );

        // A second state on every process stops the agreement as well, because its call index differs from the one of
        // the first states.
        let records = Arc::new(TestExchangeRecords::default());
        let (leader, follower) = (program(&records, 0), program(&records, 1));
        profile_both(&leader, &follower);
        let (second_leader, second_follower) = (program(&records, 0), program(&records, 1));
        assert_eq!(
            claim_both(&second_leader, &second_follower, true),
            (ProfileGuidedProgramDispatch::Baseline, ProfileGuidedProgramDispatch::Baseline),
        );
        assert_eq!(
            claim_both(&leader, &follower, false),
            (ProfileGuidedProgramDispatch::Baseline, ProfileGuidedProgramDispatch::Baseline),
        );
        assert!(agreement_state(&second_leader).is_settled());
        assert!(agreement_state(&second_follower).is_settled());
    }

    #[test]
    fn test_profile_guided_program_checkpoint_unsubmitted_call() {
        /// Exchange whose next lookup of the runtime decision fails once `lookup_fails` is set.
        struct FailingDecisionLookupExchange {
            inner: TestExchange,
            lookup_fails: AtomicBool,
        }

        impl CompilationArtifactExchange for FailingDecisionLookupExchange {
            fn process_index(&self) -> usize {
                self.inner.process_index()
            }

            fn process_count(&self) -> usize {
                self.inner.process_count()
            }

            fn publish(&self, key: &[u8], artifact: &[u8]) -> Result<(), CompilationArtifactExchangeError> {
                self.inner.publish(key, artifact)
            }

            fn receive(
                &self,
                key: &[u8],
                timeout: Duration,
            ) -> Result<Option<Vec<u8>>, CompilationArtifactExchangeError> {
                if key.ends_with(b"/decision") && timeout.is_zero() && self.lookup_fails.swap(false, Ordering::SeqCst) {
                    return Err(CompilationArtifactExchangeError::Failed {
                        message: "expected decision lookup failure".to_string(),
                    });
                }
                self.inner.receive(key, timeout)
            }
        }

        let client = cpu_client(2);
        let base_session = Session::builder().client(client).build().unwrap();
        let foreign_session = Session::builder().client(other_cpu_client(2)).build().unwrap();
        let (baseline, lowered) = profile_agreement_programs(&base_session, 1);
        let options =
            ProfileGuidedOptimizationOptions::new(1, 2).unwrap().with_agreement_timeout(Duration::from_secs(5));
        let program = |baseline: &Arc<CompiledProgram>,
                       lowered: &LoweredProgram,
                       exchange: Arc<dyn CompilationArtifactExchange>,
                       options: ProfileGuidedOptimizationOptions| {
            let cache =
                CompilationCache::new().with_artifact_exchange(exchange, CompilationArtifactExchangePolicy::Disabled);
            let session = Session::builder().client(client).compilation_cache(cache).build().unwrap();
            ProfileGuidedProgram::new(session, Arc::clone(baseline), lowered.clone(), options).unwrap()
        };
        fn agreement_state(program: &ProfileGuidedProgram) -> &Arc<ProfileGuidedOptimizationAgreementState> {
            match &program.state.shared {
                ProfileGuidedOptimizationState::MultiProcess(state) => state,
                ProfileGuidedOptimizationState::SingleProcess(_) => panic!("expected multi-process agreement"),
            }
        }
        let key = |program: &ProfileGuidedProgram, suffix: &str| {
            [PROFILE_EXCHANGE_KEY_PREFIX, agreement_state(program).agreement_key.as_slice(), suffix.as_bytes()].concat()
        };
        let unsubmitted_calls = |program: &ProfileGuidedProgram| agreement_state(program).lifecycle().unsubmitted_calls;
        let unsubmitted = |call: usize| {
            format!(
                "process 1 stopped: 1 earlier call(s) passed their checkpoint and were not submitted before the \
                 checkpoint of call {call}",
            )
        };
        let stopped = |program: &ProfileGuidedProgram, call: usize| {
            matches!(
                program.phase(),
                ProfileGuidedOptimizationPhase::Failed { reason, .. } if reason == unsubmitted(call),
            ) && program.statistics().recompilations() == 0
        };

        // Creates the two processes of an agreement, whose exchanges wait for the records of each other, and warms
        // both of them up, so that their next call claims a profiling attempt.
        let warmed_up_processes = |leader_exchange: &dyn Fn(TestExchange) -> Arc<dyn CompilationArtifactExchange>| {
            let records = Arc::new(TestExchangeRecords::default());
            let exchange = |process_index| TestExchange {
                wait_for_records: true,
                ..TestExchange::new(process_index, 2, Arc::clone(&records))
            };
            let leader = program(&baseline, &lowered, leader_exchange(exchange(0)), options);
            let follower = program(&baseline, &lowered, Arc::new(exchange(1)), options);
            for program in [&leader, &follower] {
                assert_eq!(
                    program.claim_submitted_dispatch(true).unwrap().0,
                    ProfileGuidedProgramDispatch::WarmupBaseline,
                );
                agreement_state(program).lifecycle().local.warmup_succeeded();
            }
            (records, leader, follower)
        };

        // Both processes fail their second call and submit nothing. Process 0 fails before its checkpoint advances,
        // because its session does not own the program or because it cannot look the decision up, and process 1
        // fails after its checkpoint, on its inputs. Process 1 has then passed one checkpoint more than process 0, so
        // it stops the agreement at its next call, which is the first one at which it exchanges records. Without
        // that, it would contribute and vote one call ahead of process 0 and switch to the optimized executable one
        // call earlier.
        for lookup_fails in [false, true] {
            let leader_exchange = Arc::new(Mutex::new(None));
            let (records, leader, follower) = warmed_up_processes(&|inner| {
                let exchange = Arc::new(FailingDecisionLookupExchange { inner, lookup_fails: AtomicBool::new(false) });
                *leader_exchange.lock().unwrap() = Some(Arc::clone(&exchange));
                exchange
            });
            let leader_exchange = leader_exchange.lock().unwrap().take().unwrap();
            leader_exchange.lookup_fails.store(lookup_fails, Ordering::SeqCst);
            let leader_session = if lookup_fails { &leader.state.creation_session } else { &foreign_session };
            let leader_error = leader.execute_async(leader_session, Vec::new()).r#await().unwrap_err();
            let follower_error =
                follower.execute_async(&follower.state.creation_session, Vec::new()).r#await().unwrap_err();
            assert_eq!(
                matches!(leader_error, Error::Execution(ExecutionError::ExecutableClientMismatch { .. })),
                !lookup_fails,
            );
            assert_eq!(follower_error, Error::from(ProgramError::InvalidInputCount { expected: 1, actual: 0 }));
            assert_eq!(*agreement_state(&leader).checkpoint.lock().unwrap(), 1);
            assert_eq!(*agreement_state(&follower).checkpoint.lock().unwrap(), 2);
            assert_eq!((unsubmitted_calls(&leader), unsubmitted_calls(&follower)), (0, 1));

            for _ in 0..3 {
                for program in [&follower, &leader] {
                    assert_eq!(
                        program.claim_submitted_dispatch(true).unwrap().0,
                        ProfileGuidedProgramDispatch::Baseline,
                    );
                }
            }
            assert_eq!(
                records.snapshot().get(&key(&follower, "/decision")),
                Some(&ProfileGuidedOptimizationRecord::Abort { reason: unsubmitted(2) }.to_bytes()),
            );
            assert!(stopped(&leader, 2) && stopped(&follower, 2));
        }

        // Process 1 passes the checkpoint of its second call and then still prepares the submission of that call on
        // another thread, while process 0 failed that call before its checkpoint. Both processes then make three more
        // calls in the same order. Process 1 has passed one checkpoint more than process 0 and cannot tell whether
        // its earlier call will be submitted, so it stops the agreement at its next call. Without that, the processes
        // would commit at different calls, and the earlier call would fail only after they did.
        let (records, leader, follower) = warmed_up_processes(&|exchange| Arc::new(exchange));
        let (dispatch, _, earlier_call) = follower.claim_execution_dispatch(false).unwrap();
        assert_eq!(dispatch, ProfileGuidedProgramDispatch::Baseline);
        assert_eq!(unsubmitted_calls(&follower), 1);
        assert_eq!(leader.claim_submitted_dispatch(true).unwrap().0, ProfileGuidedProgramDispatch::ProfiledBaseline);
        assert_eq!(follower.claim_submitted_dispatch(true).unwrap().0, ProfileGuidedProgramDispatch::Baseline);
        assert_eq!(
            records.snapshot().get(&key(&follower, "/decision")),
            Some(&ProfileGuidedOptimizationRecord::Abort { reason: unsubmitted(2) }.to_bytes()),
        );
        for _ in 0..2 {
            for program in [&leader, &follower] {
                assert_eq!(program.claim_submitted_dispatch(true).unwrap().0, ProfileGuidedProgramDispatch::Baseline);
            }
        }
        drop(earlier_call);
        assert!(stopped(&leader, 2) && stopped(&follower, 2));

        // A call that PJRT accepts before the next checkpoint at which its process exchanges records stops nothing,
        // so the processes commit at that checkpoint.
        let (_, leader, follower) = warmed_up_processes(&|exchange| Arc::new(exchange));
        let (dispatch, _, call) = follower.claim_execution_dispatch(true).unwrap();
        assert_eq!(dispatch, ProfileGuidedProgramDispatch::ProfiledBaseline);
        assert_eq!(leader.claim_submitted_dispatch(true).unwrap().0, ProfileGuidedProgramDispatch::ProfiledBaseline);
        assert_eq!(unsubmitted_calls(&follower), 1);
        call.submitted();
        assert_eq!(unsubmitted_calls(&follower), 0);
        for (program, cost) in [(&leader, 1.0), (&follower, 3.0)] {
            let mut lifecycle = agreement_state(program).lifecycle();
            let profile = PjrtFeedbackDirectedProfile::from_bytes(instruction_costs(&[("sine.1", cost)]));
            let collected = lifecycle.local.profiling_succeeded(profile, options).unwrap();
            let aggregated = PjrtFeedbackDirectedProfile::aggregated(&collected, 100).unwrap();
            lifecycle.contribution_aggregated(aggregated.bytes().to_vec());
        }
        let dispatches = thread::scope(|scope| {
            let leader = scope.spawn(|| leader.claim_submitted_dispatch(false).unwrap().0);
            let follower = scope.spawn(|| follower.claim_submitted_dispatch(false).unwrap().0);
            (leader.join().unwrap(), follower.join().unwrap())
        });
        assert_eq!(dispatches, (ProfileGuidedProgramDispatch::Optimized, ProfileGuidedProgramDispatch::Optimized));

        // Every way to execute the program counts a call that fails before its submission, whether that call claimed
        // a warmup, a profiling attempt, or neither. The calls below the first checkpoint at which the process
        // exchanges records still dispatch, and that checkpoint stops the agreement.
        type Execute = fn(&ProfileGuidedProgram, &Session, Vec<Value>) -> Result<(), Error>;
        let executions: [Execute; 2] = [
            |program, session, inputs| program.execute(session, inputs).map(|_| ()),
            |program, session, inputs| program.execute_async(session, inputs).r#await().map(|_| ()),
        ];
        for execute in executions {
            for warmup_executions in [0, 1] {
                let records = Arc::new(TestExchangeRecords::default());
                let options = options.with_warmup_executions(warmup_executions).with_agreement_timeout(Duration::ZERO);
                let exchange = Arc::new(TestExchange::new(1, 2, Arc::clone(&records)));
                let follower = program(&baseline, &lowered, exchange, options);
                records.insert(key(&follower, "/init"), ProfileGuidedOptimizationRecord::Continue.to_bytes());
                let error = execute(&follower, &follower.state.creation_session, Vec::new()).unwrap_err();
                assert_eq!(error, Error::from(ProgramError::InvalidInputCount { expected: 1, actual: 0 }));
                assert_eq!(*agreement_state(&follower).checkpoint.lock().unwrap(), 1);
                assert_eq!(unsubmitted_calls(&follower), 1);
                for _ in 0..warmup_executions {
                    assert_eq!(
                        follower.claim_submitted_dispatch(true).unwrap().0,
                        ProfileGuidedProgramDispatch::WarmupBaseline,
                    );
                    agreement_state(&follower).lifecycle().local.warmup_succeeded();
                    assert_eq!(records.snapshot().get(&key(&follower, "/decision")), None);
                }
                assert_eq!(follower.claim_submitted_dispatch(true).unwrap().0, ProfileGuidedProgramDispatch::Baseline);
                assert_eq!(
                    records.snapshot().get(&key(&follower, "/decision")),
                    Some(
                        &ProfileGuidedOptimizationRecord::Abort { reason: unsubmitted(warmup_executions + 1) }
                            .to_bytes()
                    ),
                );
            }
        }

        // A call that fails after PJRT accepted its submission was submitted, whichever way it executes the program,
        // so its process contributes to the next proposal as usual. The baseline of these calls runs on the two local
        // devices, so PJRT accepts it, while its lowering assigns the second device to process 1.
        let local_mesh = domain_mesh(client, "x", 2);
        let devices = local_mesh.devices();
        let mesh =
            DeviceMesh::new(local_mesh.logical_mesh().clone(), vec![devices[0], Device::new(devices[1].id(), 1)])
                .unwrap();
        let local_lowered = stage::<ArrayType, ArrayType, _>(
            |input| input.sin().unwrap(),
            replicated_vector_type(&local_mesh, 4),
            CompilationOptions::new(local_mesh.clone()),
        )
        .unwrap()
        .into_inner()
        .lower(&base_session)
        .unwrap();
        let local_baseline = Arc::new(base_session.compile_program(local_lowered.lowered_program()).unwrap());
        let local_lowered = local_lowered.lowered_program().clone().with_mesh(mesh);
        for execute in executions {
            let records = Arc::new(TestExchangeRecords::default());
            let options = options.with_warmup_executions(0).with_agreement_timeout(Duration::ZERO);
            let exchange = Arc::new(TestExchange::new(1, 2, Arc::clone(&records)));
            let follower = program(&local_baseline, &local_lowered, exchange, options);
            records.insert(key(&follower, "/init"), ProfileGuidedOptimizationRecord::Continue.to_bytes());
            records.insert(key(&follower, "/proposal/1"), ProfileGuidedOptimizationRecord::Continue.to_bytes());
            let input = Value::Array(f32_vector(&base_session, &local_mesh, &[0.0, 1.0, 2.0, 3.0]));
            inject_execution_failure(ExecutionFailureInjection::AfterHandoff);
            let error = execute(&follower, &follower.state.creation_session, vec![input]).unwrap_err();
            let injected = PjrtError::internal("injected failure after execution handoff".to_string());
            assert_eq!(error, Error::Pjrt(injected));
            assert_eq!(*agreement_state(&follower).checkpoint.lock().unwrap(), 1);
            assert_eq!(unsubmitted_calls(&follower), 0);
            assert_eq!(follower.claim_submitted_dispatch(false).unwrap().0, ProfileGuidedProgramDispatch::Baseline);
            assert_eq!(
                records.snapshot().get(&key(&follower, "/profile/1/1")),
                Some(&ProfileGuidedOptimizationRecord::Continue.to_bytes()),
            );
            assert_eq!(records.snapshot().get(&key(&follower, "/decision")), None);
        }

        // A settled agreement counts no call, so a call that fails on it changes nothing.
        let records = Arc::new(TestExchangeRecords::default());
        let exchange = Arc::new(TestExchange::new(1, 2, Arc::clone(&records)));
        let settled = program(&baseline, &lowered, exchange, options);
        let stopped = ProfileGuidedOptimizationRecord::Abort { reason: "process 0 stopped".to_string() };
        records.insert(key(&settled, "/decision"), stopped.to_bytes());
        assert!(settled.execute(&settled.state.creation_session, Vec::new()).is_err());
        assert_eq!(unsubmitted_calls(&settled), 0);
        assert!(matches!(
            settled.phase(),
            ProfileGuidedOptimizationPhase::Failed { reason, .. } if reason == "process 0 stopped",
        ));
    }

    #[test]
    fn test_profile_guided_program_adopt_shared_optimized() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let options = ProfileGuidedOptimizationOptions::new(1, 2).unwrap();
        let lower = |size| {
            stage::<ArrayType, ArrayType, _>(
                |input| input.sin().unwrap(),
                replicated_vector_type(&mesh, size),
                CompilationOptions::new(mesh.clone()),
            )
            .unwrap()
            .into_inner()
            .lower(&session)
            .unwrap()
            .lowered_program()
            .clone()
        };
        let lowered = lower(4);
        let baseline = Arc::new(session.compile_program(&lowered).unwrap());
        let foreign_baseline = Arc::new(session.compile_program(&lower(8)).unwrap());
        let optimized = ProfileGuidedOptimizationPhase::Optimized { profiles_collected: 0, profile_attempts: 0 };

        // A handle rebinds the shared optimized executable to its own lowering once.
        let program =
            ProfileGuidedProgram::new(session.clone(), Arc::clone(&baseline), lowered.clone(), options).unwrap();
        let ProfileGuidedOptimizationState::SingleProcess(shared) = &program.state.shared else {
            panic!("expected single-process state");
        };
        let (shared_optimized, _) = compile_replacement(
            &session,
            &lowered,
            &baseline,
            options.profile_version(),
            &instruction_costs(&[("sine.1", 1.0)]),
        )
        .unwrap();
        shared.lifecycle().profile_restored(Some(Arc::clone(&shared_optimized)));
        let adopted = program.adopt_shared_optimized(Arc::clone(&shared_optimized)).unwrap();
        assert!(Arc::ptr_eq(&program.adopt_shared_optimized(Arc::clone(&shared_optimized)).unwrap(), &adopted));
        assert_eq!(program.phase(), optimized);

        // A handle whose baseline rejects the shared optimized executable is still created. It records the failure
        // once, reports it as its phase, and keeps executing its baseline, while the other handle stays optimized.
        let rejecting = ProfileGuidedProgram::new(session.clone(), foreign_baseline, lowered, options).unwrap();
        let ProfileGuidedOptimizationState::SingleProcess(rejecting_shared) = &rejecting.state.shared else {
            panic!("expected single-process state");
        };
        assert!(Arc::ptr_eq(rejecting_shared, shared));
        let reason = rejecting.state.replacement_failure.get().unwrap().to_string();
        assert_eq!(
            rejecting.phase(),
            ProfileGuidedOptimizationPhase::Failed { profiles_collected: 0, profile_attempts: 0, reason },
        );
        assert!(rejecting.adopt_shared_optimized(shared_optimized).is_none());
        assert_eq!(rejecting.claim_submitted_dispatch(true).unwrap().0, ProfileGuidedProgramDispatch::Baseline);
        assert_eq!(program.phase(), optimized);
        assert_eq!(program.claim_submitted_dispatch(true).unwrap().0, ProfileGuidedProgramDispatch::Optimized);
    }

    #[test]
    fn test_profile_guided_program_checkpoint_edge_cases_and_asynchronous_settlement() {
        let client = cpu_client(2);
        let base_session = Session::builder().client(client).build().unwrap();
        let (baseline, lowered) = profile_agreement_programs(&base_session, 1);
        let options = ProfileGuidedOptimizationOptions::new(1, 2)
            .unwrap()
            .with_warmup_executions(0)
            .with_agreement_timeout(Duration::from_secs(5));
        fn agreement_state(program: &ProfileGuidedProgram) -> &Arc<ProfileGuidedOptimizationAgreementState> {
            match &program.state.shared {
                ProfileGuidedOptimizationState::MultiProcess(state) => state,
                ProfileGuidedOptimizationState::SingleProcess(_) => panic!("expected multi-process agreement"),
            }
        }

        // 1. Leader `/init` write succeeds while initial readback times out: fallback `publish("/init", &Abort)` reads
        //    back the original winning `Candidate`, so the leader honors that `Candidate` instead of aborting.
        struct FirstLeaderReadbackTimeoutExchange {
            inner: TestExchange,
            timed_out_once: AtomicBool,
        }

        impl CompilationArtifactExchange for FirstLeaderReadbackTimeoutExchange {
            fn process_index(&self) -> usize {
                0
            }

            fn process_count(&self) -> usize {
                2
            }

            fn publish(&self, key: &[u8], artifact: &[u8]) -> Result<(), CompilationArtifactExchangeError> {
                self.inner.publish(key, artifact)
            }

            fn receive(
                &self,
                key: &[u8],
                timeout: Duration,
            ) -> Result<Option<Vec<u8>>, CompilationArtifactExchangeError> {
                if key.ends_with(b"/init") && !self.timed_out_once.swap(true, Ordering::SeqCst) {
                    return Ok(None);
                }
                self.inner.receive(key, timeout)
            }
        }

        let leader_race_records = Arc::new(TestExchangeRecords::default());
        let leader_race_dir = tempfile::tempdir().unwrap();
        let seed_session = Session::builder()
            .client(client)
            .compilation_cache(
                CompilationCache::new()
                    .with_disk_cache(DiskCache::open(leader_race_dir.path()).unwrap())
                    .with_artifact_exchange(
                        Arc::new(TestExchange::new(0, 2, Arc::default())),
                        CompilationArtifactExchangePolicy::Disabled,
                    ),
            )
            .build()
            .unwrap();
        let seed_program =
            ProfileGuidedProgram::new(seed_session.clone(), Arc::clone(&baseline), lowered.clone(), options).unwrap();
        let key = seed_program.state.shared.profile_key().unwrap().to_vec();
        seed_session
            .compilation_cache()
            .disk_cache()
            .unwrap()
            .put_auxiliary(PROFILE_CACHE_NAMESPACE, &key, &instruction_costs(&[("sine.1", 4.0)]))
            .unwrap();

        let flaky_leader_exchange: Arc<dyn CompilationArtifactExchange> =
            Arc::new(FirstLeaderReadbackTimeoutExchange {
                inner: TestExchange {
                    wait_for_records: true,
                    ..TestExchange::new(0, 2, Arc::clone(&leader_race_records))
                },
                timed_out_once: AtomicBool::new(false),
            });
        let follower_race_exchange: Arc<dyn CompilationArtifactExchange> = Arc::new(TestExchange {
            wait_for_records: true,
            ..TestExchange::new(1, 2, Arc::clone(&leader_race_records))
        });
        let flaky_leader = ProfileGuidedProgram::new(
            Session::builder()
                .client(client)
                .compilation_cache(
                    CompilationCache::new()
                        .with_disk_cache(DiskCache::open(leader_race_dir.path()).unwrap())
                        .with_artifact_exchange(flaky_leader_exchange, CompilationArtifactExchangePolicy::Disabled),
                )
                .build()
                .unwrap(),
            Arc::clone(&baseline),
            lowered.clone(),
            options,
        )
        .unwrap();
        let follower_race = ProfileGuidedProgram::new(
            Session::builder()
                .client(client)
                .compilation_cache(
                    CompilationCache::new()
                        .with_artifact_exchange(follower_race_exchange, CompilationArtifactExchangePolicy::Disabled),
                )
                .build()
                .unwrap(),
            Arc::clone(&baseline),
            lowered.clone(),
            options,
        )
        .unwrap();
        thread::scope(|scope| {
            let a = scope.spawn(|| flaky_leader.checkpoint());
            let b = scope.spawn(|| follower_race.checkpoint());
            assert_eq!((a.join().unwrap(), b.join().unwrap()), (Ok(()), Ok(())));
        });
        assert_eq!(
            flaky_leader.phase(),
            ProfileGuidedOptimizationPhase::Optimized { profiles_collected: 0, profile_attempts: 0 },
        );
        assert_eq!(
            follower_race.phase(),
            ProfileGuidedOptimizationPhase::Optimized { profiles_collected: 0, profile_attempts: 0 },
        );

        // 2. Stale `pending_candidate` across handles A and B + recreating only the follower's custom exchange wrapper
        //    over the same store after a runtime commit.
        let runtime_records = Arc::new(TestExchangeRecords::default());
        let leader_rt_exchange: Arc<dyn CompilationArtifactExchange> =
            Arc::new(TestExchange { wait_for_records: true, ..TestExchange::new(0, 2, Arc::clone(&runtime_records)) });
        let follower_rt_exchange: Arc<dyn CompilationArtifactExchange> =
            Arc::new(TestExchange { wait_for_records: true, ..TestExchange::new(1, 2, Arc::clone(&runtime_records)) });
        let leader_rt = ProfileGuidedProgram::new(
            Session::builder()
                .client(client)
                .compilation_cache(
                    CompilationCache::new()
                        .with_artifact_exchange(leader_rt_exchange, CompilationArtifactExchangePolicy::Disabled),
                )
                .build()
                .unwrap(),
            Arc::clone(&baseline),
            lowered.clone(),
            options,
        )
        .unwrap();
        let follower_session_rt = Session::builder()
            .client(client)
            .compilation_cache(
                CompilationCache::new()
                    .with_artifact_exchange(follower_rt_exchange, CompilationArtifactExchangePolicy::Disabled),
            )
            .build()
            .unwrap();
        let handle_a =
            ProfileGuidedProgram::new(follower_session_rt.clone(), Arc::clone(&baseline), lowered.clone(), options)
                .unwrap();
        let handle_b =
            ProfileGuidedProgram::new(follower_session_rt, Arc::clone(&baseline), lowered.clone(), options).unwrap();

        // Plant a stale `/init` candidate on `handle_a`, abort `InitialDecision` through `handle_b`, and then commit a
        // different runtime profile at `/proposal/1` resolved through `handle_a`: `handle_a` must install the
        // `/proposal/1` executable rather than its stale `/init` executable.
        let stale_initial_profile = instruction_costs(&[("sine.1", 1.0)]);
        let stale_initial_program = handle_a.compile_with_profile(&stale_initial_profile).unwrap();
        let stale_ptr = Arc::as_ptr(&stale_initial_program);
        *handle_a.state.pending_candidate.lock().unwrap() =
            Some(("/init".to_string(), stale_initial_profile, stale_initial_program));
        let prefix = [PROFILE_EXCHANGE_KEY_PREFIX, agreement_state(&handle_a).agreement_key.as_slice()].concat();
        runtime_records
            .insert([prefix.as_slice(), b"/init"].concat(), ProfileGuidedOptimizationRecord::Continue.to_bytes());
        runtime_records.insert(
            [prefix.as_slice(), b"/init/decision"].concat(),
            ProfileGuidedOptimizationRecord::Abort { reason: "warm candidate rejected".to_string() }.to_bytes(),
        );
        agreement_state(&handle_b).lifecycle().pending_record =
            Some(ProfileGuidedOptimizationPendingRecord::InitialDecision { decision: None });
        assert_eq!(handle_b.checkpoint(), Ok(()));
        assert!(!agreement_state(&handle_b).is_settled());

        let runtime_profile_bytes = instruction_costs(&[("sine.1", 9.0)]);
        runtime_records.insert(
            [prefix.as_slice(), b"/proposal/1"].concat(),
            ProfileGuidedOptimizationRecord::Candidate { profile: runtime_profile_bytes }.to_bytes(),
        );
        runtime_records.insert(
            [prefix.as_slice(), b"/decision"].concat(),
            ProfileGuidedOptimizationRecord::CommitCandidate { suffix: "/proposal/1".to_string() }.to_bytes(),
        );
        agreement_state(&handle_a).lifecycle().pending_record =
            Some(ProfileGuidedOptimizationPendingRecord::RuntimeDecision { decision: None });
        let recompilations_before = handle_a.statistics().recompilations();
        assert_eq!(handle_a.checkpoint(), Ok(()));
        let (_, installed_on_a) = handle_a.claim_submitted_dispatch(true).unwrap();
        assert_eq!(handle_a.statistics().recompilations(), recompilations_before + 1);
        assert!(!std::ptr::eq(Arc::as_ptr(&installed_on_a), stale_ptr));

        // Now recreate a new `TestExchange` wrapper (distinct `Arc` pointer) over `runtime_records` on rank 1:
        // despite `/init` still holding `Continue`, call 0 discovers `/decision = CommitCandidate("/proposal/1")` and
        // dispatches `Optimized` immediately instead of replaying `Baseline`.
        let recreated_rank1_exchange: Arc<dyn CompilationArtifactExchange> =
            Arc::new(TestExchange { wait_for_records: true, ..TestExchange::new(1, 2, Arc::clone(&runtime_records)) });
        let recreated_rank1 = ProfileGuidedProgram::new(
            Session::builder()
                .client(client)
                .compilation_cache(
                    CompilationCache::new()
                        .with_artifact_exchange(recreated_rank1_exchange, CompilationArtifactExchangePolicy::Disabled),
                )
                .build()
                .unwrap(),
            Arc::clone(&baseline),
            lowered.clone(),
            options,
        )
        .unwrap();
        assert!(!Arc::ptr_eq(agreement_state(&recreated_rank1), agreement_state(&handle_a)));
        assert_eq!(recreated_rank1.claim_submitted_dispatch(true).unwrap().0, ProfileGuidedProgramDispatch::Optimized,);
        drop(leader_rt);

        // 3. Recovery error classification: malformed committed record bytes
        //    (`CompilationArtifactExchangeError::Incompatible`) memoize `replacement_failure` permanently on the
        //    first attempt.
        let corrupt_records = Arc::new(TestExchangeRecords::default());
        let corrupt_exchange: Arc<dyn CompilationArtifactExchange> =
            Arc::new(TestExchange::new(1, 2, Arc::clone(&corrupt_records)));
        let corrupt_handle = ProfileGuidedProgram::new(
            Session::builder()
                .client(client)
                .compilation_cache(
                    CompilationCache::new()
                        .with_artifact_exchange(corrupt_exchange, CompilationArtifactExchangePolicy::Disabled),
                )
                .build()
                .unwrap(),
            Arc::clone(&baseline),
            lowered.clone(),
            options,
        )
        .unwrap();
        let corrupt_prefix =
            [PROFILE_EXCHANGE_KEY_PREFIX, agreement_state(&corrupt_handle).agreement_key.as_slice()].concat();
        corrupt_records.insert([corrupt_prefix.as_slice(), b"/init"].concat(), vec![0xff]);
        agreement_state(&corrupt_handle).commit("/init".to_string());
        assert!(corrupt_handle.claim_submitted_dispatch(true).is_err());
        assert!(corrupt_handle.state.replacement_failure.get().is_some());

        let transient_records = Arc::new(TestExchangeRecords::default());
        let transient_exchange: Arc<dyn CompilationArtifactExchange> = Arc::new(FirstLeaderReadbackTimeoutExchange {
            inner: TestExchange::new(1, 2, Arc::clone(&transient_records)),
            timed_out_once: AtomicBool::new(false),
        });
        let transient_handle = ProfileGuidedProgram::new(
            Session::builder()
                .client(client)
                .compilation_cache(
                    CompilationCache::new()
                        .with_artifact_exchange(transient_exchange, CompilationArtifactExchangePolicy::Disabled),
                )
                .build()
                .unwrap(),
            Arc::clone(&baseline),
            lowered.clone(),
            options,
        )
        .unwrap();
        let transient_prefix =
            [PROFILE_EXCHANGE_KEY_PREFIX, agreement_state(&transient_handle).agreement_key.as_slice()].concat();
        transient_records.insert(
            [transient_prefix.as_slice(), b"/init"].concat(),
            ProfileGuidedOptimizationRecord::Candidate { profile: instruction_costs(&[("sine.1", 5.0)]) }.to_bytes(),
        );
        agreement_state(&transient_handle).commit("/init".to_string());
        assert!(transient_handle.claim_submitted_dispatch(true).is_err());
        assert!(transient_handle.state.replacement_failure.get().is_none());
        assert_eq!(transient_handle.claim_submitted_dispatch(true).unwrap().0, ProfileGuidedProgramDispatch::Optimized);

        // 4. Asynchronous calls claim no profiling attempt, so the processes settle on the baseline once as many of
        //    them as the stall bound allows have passed.
        let async_records = Arc::new(TestExchangeRecords::default());
        let async_options = ProfileGuidedOptimizationOptions::new(1, 1)
            .unwrap()
            .with_warmup_executions(1)
            .with_agreement_timeout(Duration::from_secs(5));
        let make_async_rank = |rank| {
            let ex: Arc<dyn CompilationArtifactExchange> = Arc::new(TestExchange {
                wait_for_records: true,
                ..TestExchange::new(rank, 2, Arc::clone(&async_records))
            });
            ProfileGuidedProgram::new(
                Session::builder()
                    .client(client)
                    .compilation_cache(
                        CompilationCache::new().with_artifact_exchange(ex, CompilationArtifactExchangePolicy::Disabled),
                    )
                    .build()
                    .unwrap(),
                Arc::clone(&baseline),
                lowered.clone(),
                async_options,
            )
            .unwrap()
        };
        let async_r0 = make_async_rank(0);
        let async_r1 = make_async_rank(1);
        let total_calls_to_settle = 1 + 1 + 1 + MAXIMUM_CONSECUTIVE_PROFILE_DEFERRALS + 1;
        for _ in 0..total_calls_to_settle {
            thread::scope(|scope| {
                let a = scope.spawn(|| async_r0.claim_submitted_dispatch(false));
                let b = scope.spawn(|| async_r1.claim_submitted_dispatch(false));
                assert_eq!(a.join().unwrap().unwrap().0, ProfileGuidedProgramDispatch::Baseline);
                assert_eq!(b.join().unwrap().unwrap().0, ProfileGuidedProgramDispatch::Baseline);
            });
        }
        assert!(agreement_state(&async_r0).is_settled());
        assert!(agreement_state(&async_r1).is_settled());
        let snapshot_count = async_records.snapshot().len();
        assert_eq!(async_r0.claim_submitted_dispatch(false).unwrap().0, ProfileGuidedProgramDispatch::Baseline);
        assert_eq!(async_r1.claim_submitted_dispatch(false).unwrap().0, ProfileGuidedProgramDispatch::Baseline);
        assert_eq!(async_records.snapshot().len(), snapshot_count);
    }

    #[test]
    fn test_profile_guided_program_checkpoint_exchange_sharing_and_recovery() {
        let client = cpu_client(2);
        let base_session = Session::builder().client(client).build().unwrap();
        let (baseline, lowered) = profile_agreement_programs(&base_session, 1);
        let options =
            ProfileGuidedOptimizationOptions::new(1, 2).unwrap().with_agreement_timeout(Duration::from_secs(5));
        let records = Arc::new(TestExchangeRecords::default());
        let leader_exchange: Arc<dyn CompilationArtifactExchange> =
            Arc::new(TestExchange { wait_for_records: true, ..TestExchange::new(0, 2, Arc::clone(&records)) });
        let shared_rank1_exchange: Arc<dyn CompilationArtifactExchange> =
            Arc::new(TestExchange { wait_for_records: true, ..TestExchange::new(1, 2, Arc::clone(&records)) });

        let directory = tempfile::tempdir().unwrap();
        let leader_session = Session::builder()
            .client(client)
            .compilation_cache(
                CompilationCache::new()
                    .with_disk_cache(DiskCache::open(directory.path()).unwrap())
                    .with_artifact_exchange(Arc::clone(&leader_exchange), CompilationArtifactExchangePolicy::Disabled),
            )
            .build()
            .unwrap();
        let seed =
            ProfileGuidedProgram::new(leader_session.clone(), Arc::clone(&baseline), lowered.clone(), options).unwrap();
        let profile_key = seed.state.shared.profile_key().unwrap().to_vec();
        leader_session
            .compilation_cache()
            .disk_cache()
            .unwrap()
            .put_auxiliary(PROFILE_CACHE_NAMESPACE, &profile_key, &instruction_costs(&[("sine.1", 5.0)]))
            .unwrap();

        let warm_leader_exchange: Arc<dyn CompilationArtifactExchange> =
            Arc::new(TestExchange { wait_for_records: true, ..TestExchange::new(0, 2, Arc::clone(&records)) });
        let warm_leader_session = Session::builder()
            .client(client)
            .compilation_cache(
                CompilationCache::new()
                    .with_disk_cache(DiskCache::open(directory.path()).unwrap())
                    .with_artifact_exchange(warm_leader_exchange, CompilationArtifactExchangePolicy::Disabled),
            )
            .build()
            .unwrap();
        let warm_leader =
            ProfileGuidedProgram::new(warm_leader_session, Arc::clone(&baseline), lowered.clone(), options).unwrap();

        // Two rank 1 sessions sharing `shared_rank1_exchange` created before commitment share one
        // `ProfileGuidedOptimizationAgreementState`. Conflicting `maximum_profile_attempts` or `agreement_timeout` are
        // rejected.
        let rank1_session_a = Session::builder()
            .client(client)
            .compilation_cache(CompilationCache::new().with_artifact_exchange(
                Arc::clone(&shared_rank1_exchange),
                CompilationArtifactExchangePolicy::Disabled,
            ))
            .build()
            .unwrap();
        let rank1_session_b = Session::builder()
            .client(client)
            .compilation_cache(CompilationCache::new().with_artifact_exchange(
                Arc::clone(&shared_rank1_exchange),
                CompilationArtifactExchangePolicy::Disabled,
            ))
            .build()
            .unwrap();
        let rank1_handle_a =
            ProfileGuidedProgram::new(rank1_session_a.clone(), Arc::clone(&baseline), lowered.clone(), options)
                .unwrap();
        let rank1_handle_b =
            ProfileGuidedProgram::new(rank1_session_b.clone(), Arc::clone(&baseline), lowered.clone(), options)
                .unwrap();
        assert!(matches!(
            ProfileGuidedProgram::new(
                rank1_session_b.clone(),
                Arc::clone(&baseline),
                lowered.clone(),
                ProfileGuidedOptimizationOptions::new(1, 5).unwrap().with_agreement_timeout(Duration::from_secs(5)),
            ),
            Err(Error::Compilation(CompilationError::InvalidOptions { reason }))
                if reason.contains("conflicting profile-guided optimization options"),
        ));

        // Commit at call 0 on `warm_leader` + `rank1_handle_a`.
        thread::scope(|scope| {
            let first = scope.spawn(|| warm_leader.checkpoint());
            let second = scope.spawn(|| rank1_handle_a.checkpoint());
            assert_eq!((first.join().unwrap(), second.join().unwrap()), (Ok(()), Ok(())));
        });

        // Both `rank1_handle_b` (created before commitment) and `rank1_handle_c` (created on a third session after
        // commitment) recover `/init` and claim `Optimized` on their very next dispatch, even when invoked through a
        // session with a different cache exchange.
        let rank1_session_c = Session::builder()
            .client(client)
            .compilation_cache(CompilationCache::new().with_artifact_exchange(
                Arc::clone(&shared_rank1_exchange),
                CompilationArtifactExchangePolicy::Disabled,
            ))
            .build()
            .unwrap();
        let rank1_handle_c =
            ProfileGuidedProgram::new(rank1_session_c, Arc::clone(&baseline), lowered.clone(), options).unwrap();
        let different_exchange_caller = Session::builder()
            .client(client)
            .compilation_cache(CompilationCache::new().with_artifact_exchange(
                Arc::new(TestExchange::new(1, 2, Arc::default())),
                CompilationArtifactExchangePolicy::Disabled,
            ))
            .build()
            .unwrap();
        different_exchange_caller.validate_program_owner(&rank1_handle_b.state.baseline).unwrap();
        assert_eq!(rank1_handle_b.claim_submitted_dispatch(true).unwrap().0, ProfileGuidedProgramDispatch::Optimized);
        assert_eq!(rank1_handle_c.claim_submitted_dispatch(true).unwrap().0, ProfileGuidedProgramDispatch::Optimized);

        let weak_rank1_exchange = Arc::downgrade(&shared_rank1_exchange);
        drop((rank1_session_a, rank1_session_b, rank1_handle_a, rank1_handle_b, rank1_handle_c, shared_rank1_exchange));
        assert!(weak_rank1_exchange.upgrade().is_none());

        // Retryable exchange-readback failure vs. permanent deterministic compile failure on `committed_record_suffix`:
        // toggle `flaky_exchange` from failing receive (retryable) to corrupted/deterministic compile failure.
        struct ToggleReceiveExchange {
            records: Arc<TestExchangeRecords>,
            fail_receive: AtomicBool,
        }

        impl CompilationArtifactExchange for ToggleReceiveExchange {
            fn process_index(&self) -> usize {
                1
            }

            fn process_count(&self) -> usize {
                2
            }

            fn publish(&self, key: &[u8], artifact: &[u8]) -> Result<(), CompilationArtifactExchangeError> {
                self.records.insert(key.to_vec(), artifact.to_vec());
                Ok(())
            }

            fn receive(
                &self,
                key: &[u8],
                _timeout: Duration,
            ) -> Result<Option<Vec<u8>>, CompilationArtifactExchangeError> {
                if self.fail_receive.load(Ordering::SeqCst) {
                    return Err(CompilationArtifactExchangeError::Failed {
                        message: "transient readback error".to_string(),
                    });
                }
                Ok(self.records.entries.lock().unwrap().get(key).cloned())
            }
        }

        let recovery_records = Arc::new(TestExchangeRecords::default());
        let toggle = Arc::new(ToggleReceiveExchange {
            records: Arc::clone(&recovery_records),
            fail_receive: AtomicBool::new(true),
        });
        let toggle_exchange: Arc<dyn CompilationArtifactExchange> = toggle.clone();
        let recovery_session = Session::builder()
            .client(client)
            .compilation_cache(
                CompilationCache::new()
                    .with_artifact_exchange(Arc::clone(&toggle_exchange), CompilationArtifactExchangePolicy::Disabled),
            )
            .build()
            .unwrap();
        let recovery_handle =
            ProfileGuidedProgram::new(recovery_session.clone(), Arc::clone(&baseline), lowered.clone(), options)
                .unwrap();
        let ProfileGuidedOptimizationState::MultiProcess(recovery_state) = &recovery_handle.state.shared else {
            unreachable!()
        };
        recovery_state.commit("/init".to_string());

        // First call fails readback transiently without setting `replacement_failure`; healing the exchange succeeds.
        assert!(recovery_handle.claim_submitted_dispatch(true).is_err());
        assert!(recovery_handle.state.replacement_failure.get().is_none());
        toggle.fail_receive.store(false, Ordering::SeqCst);
        let init_key = [PROFILE_EXCHANGE_KEY_PREFIX, recovery_state.agreement_key.as_slice(), b"/init"].concat();
        recovery_records.insert(
            init_key,
            ProfileGuidedOptimizationRecord::Candidate { profile: instruction_costs(&[("sine.1", 5.0)]) }.to_bytes(),
        );
        assert_eq!(recovery_handle.claim_submitted_dispatch(true).unwrap().0, ProfileGuidedProgramDispatch::Optimized);

        // Deterministic replacement validation failure (baseline with mismatched invocation metadata) sets permanent
        // `replacement_failure` so compilation is never repeated and `Baseline` is never run.
        let foreign_baseline = Arc::new(
            recovery_session
                .compile_program(
                    stage::<ArrayType, ArrayType, _>(
                        |input| input.sin().unwrap(),
                        replicated_vector_type(&domain_mesh(client, "x", 2), 8),
                        CompilationOptions::new(domain_mesh(client, "x", 2)),
                    )
                    .unwrap()
                    .into_inner()
                    .lower(&recovery_session)
                    .unwrap()
                    .lowered_program(),
                )
                .unwrap(),
        );
        let incompatible_session = Session::builder()
            .client(client)
            .compilation_cache(
                CompilationCache::new()
                    .with_artifact_exchange(toggle_exchange, CompilationArtifactExchangePolicy::Disabled),
            )
            .build()
            .unwrap();
        let incompatible_handle =
            ProfileGuidedProgram::new(incompatible_session.clone(), foreign_baseline, lowered.clone(), options)
                .unwrap();
        assert!(incompatible_handle.claim_submitted_dispatch(true).is_err());
        assert!(incompatible_handle.state.replacement_failure.get().is_some());
        let compilations_after_first = incompatible_session.compilation_cache().statistics().compilations;
        assert!(incompatible_handle.claim_submitted_dispatch(true).is_err());
        assert_eq!(incompatible_session.compilation_cache().statistics().compilations, compilations_after_first);

        // Disjoint submeshes `{0, 1}` and `{2, 3}` in one 4-process job produce distinct agreement keys and never
        // collide in a shared 4-process exchange record store.
        let four_client = cpu_client(4);
        let local_four = domain_mesh(four_client, "x", 4);
        let four_devices = local_four.devices();
        let submesh_01 = DeviceMesh::new(
            domain_mesh(client, "x", 2).logical_mesh().clone(),
            vec![Device::new(four_devices[0].id(), 0), Device::new(four_devices[1].id(), 1)],
        )
        .unwrap();
        let submesh_23 = DeviceMesh::new(
            domain_mesh(client, "x", 2).logical_mesh().clone(),
            vec![Device::new(four_devices[2].id(), 2), Device::new(four_devices[3].id(), 3)],
        )
        .unwrap();
        let lowered_01 = lowered.clone().with_mesh(submesh_01.clone());
        let lowered_23 = lowered.with_mesh(submesh_23.clone());
        assert_eq!(lowered_01.persistent_compilation_key().unwrap(), lowered_23.persistent_compilation_key().unwrap());
        let baseline_01 = Arc::new(baseline.as_ref().clone().with_mesh(submesh_01));
        let baseline_23 = Arc::new(baseline.as_ref().clone().with_mesh(submesh_23));
        let shared_job_records = Arc::new(TestExchangeRecords::default());
        let make_rank = |rank, rank_baseline, rank_lowered| {
            let exchange = Arc::new(TestExchange {
                wait_for_records: true,
                ..TestExchange::new(rank, 4, Arc::clone(&shared_job_records))
            });
            let session = Session::builder()
                .client(client)
                .compilation_cache(
                    CompilationCache::new()
                        .with_artifact_exchange(exchange, CompilationArtifactExchangePolicy::Disabled),
                )
                .build()
                .unwrap();
            ProfileGuidedProgram::new(session, rank_baseline, rank_lowered, options).unwrap()
        };
        let r0 = make_rank(0, Arc::clone(&baseline_01), lowered_01.clone());
        let r1 = make_rank(1, baseline_01, lowered_01);
        let r2 = make_rank(2, Arc::clone(&baseline_23), lowered_23.clone());
        let r3 = make_rank(3, baseline_23, lowered_23);
        let step_both = |leader: &ProfileGuidedProgram, follower: &ProfileGuidedProgram| {
            thread::scope(|scope| {
                let first = scope.spawn(|| leader.checkpoint());
                let second = scope.spawn(|| follower.checkpoint());
                (first.join().unwrap(), second.join().unwrap())
            })
        };
        // Submesh `{0, 1}` aborts at call 2 while submesh `{2, 3}` commits at call 2 without colliding.
        assert_eq!(step_both(&r0, &r1), (Ok(()), Ok(())));
        assert_eq!(step_both(&r0, &r1), (Ok(()), Ok(())));
        assert_eq!(step_both(&r2, &r3), (Ok(()), Ok(())));
        assert_eq!(step_both(&r2, &r3), (Ok(()), Ok(())));
        {
            let ProfileGuidedOptimizationState::MultiProcess(s1) = &r1.state.shared else { unreachable!() };
            let mut l1 = s1.lifecycle();
            let _ = l1.local.claim_dispatch(options);
            l1.local.warmup_succeeded();
            let _ = l1.local.claim_dispatch(options);
            l1.local.profiling_failed("f1".to_string(), options);
            let _ = l1.local.claim_dispatch(options);
            l1.local.profiling_failed("submesh 01 failed".to_string(), options);
        }
        for p in [&r2, &r3] {
            let ProfileGuidedOptimizationState::MultiProcess(sp) = &p.state.shared else { unreachable!() };
            let mut lp = sp.lifecycle();
            let _ = lp.local.claim_dispatch(options);
            lp.local.warmup_succeeded();
            let _ = lp.local.claim_dispatch(options);
            let collected = lp
                .local
                .profiling_succeeded(
                    PjrtFeedbackDirectedProfile::from_bytes(instruction_costs(&[("sine.1", 2.0)])),
                    options,
                )
                .unwrap();
            let aggregated = PjrtFeedbackDirectedProfile::aggregated(&collected, 100).unwrap();
            lp.contribution_aggregated(aggregated.bytes().to_vec());
        }
        assert_eq!(step_both(&r0, &r1), (Ok(()), Ok(())));
        assert_eq!(step_both(&r2, &r3), (Ok(()), Ok(())));
        assert!(matches!(r0.phase(), ProfileGuidedOptimizationPhase::Failed { .. }));
        assert_eq!(
            r2.phase(),
            ProfileGuidedOptimizationPhase::Optimized { profiles_collected: 1, profile_attempts: 1 },
        );
        assert_eq!(
            r3.phase(),
            ProfileGuidedOptimizationPhase::Optimized { profiles_collected: 1, profile_attempts: 1 },
        );
    }

    #[test]
    fn test_profile_guided_program_compile_with_profile() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let lowered_program = stage::<ArrayType, ArrayType, _>(
            |input| input.sin().unwrap(),
            replicated_vector_type(&mesh, 4),
            CompilationOptions::new(mesh),
        )
        .unwrap()
        .into_inner()
        .lower(&session)
        .unwrap()
        .lowered_program()
        .clone();
        let baseline = session.compilation_cache().compile(&session, &lowered_program).unwrap();
        let program =
            ProfileGuidedProgram::new(session, baseline, lowered_program, ProfileGuidedOptimizationOptions::default())
                .unwrap();

        assert!(matches!(
            program.compile_with_profile(&[]),
            Err(Error::Compilation(CompilationError::InvalidOptions { reason }))
                if reason == "feedback-directed optimization profile cannot be empty",
        ));
        assert!(program.compile_with_profile(&instruction_costs(&[("sine.1", 2.0)])).is_ok());
    }

    #[test]
    fn test_profile_guided_program_persist_profile() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let lowered_program = stage::<ArrayType, ArrayType, _>(
            |input| input.sin().unwrap(),
            replicated_vector_type(&mesh, 4),
            CompilationOptions::new(mesh),
        )
        .unwrap()
        .into_inner()
        .lower(&session)
        .unwrap()
        .lowered_program()
        .clone();
        let baseline = session.compilation_cache().compile(&session, &lowered_program).unwrap();

        // Without a disk cache, persistence is a no-op.
        let uncached = ProfileGuidedProgram::new(
            session,
            Arc::clone(&baseline),
            lowered_program.clone(),
            ProfileGuidedOptimizationOptions::default(),
        )
        .unwrap();
        uncached.persist_profile(&instruction_costs(&[("sine.1", 1.0)]));
        assert_eq!(uncached.statistics(), ProfileGuidedOptimizationStatistics::default());

        // With a working disk cache, persistence increments `persisted_profiles`; when the cache directory is
        // replaced with a regular file, the write failure increments `profile_persistence_failures`.
        let directory = tempfile::tempdir().unwrap();
        let cache_path = directory.path().join("cache");
        let cached_session =
            Session::builder().client(client).disk_cache(DiskCache::open(&cache_path).unwrap()).build().unwrap();
        let cached = ProfileGuidedProgram::new(
            cached_session,
            baseline,
            lowered_program,
            ProfileGuidedOptimizationOptions::default(),
        )
        .unwrap();
        cached.persist_profile(&instruction_costs(&[("sine.1", 1.0)]));
        assert_eq!(cached.statistics().persisted_profiles(), 1);
        assert_eq!(cached.statistics().profile_persistence_failures(), 0);

        fs::remove_dir_all(&cache_path).unwrap();
        fs::write(&cache_path, b"blocked").unwrap();
        cached.persist_profile(&instruction_costs(&[("sine.1", 2.0)]));
        assert_eq!(cached.statistics().persisted_profiles(), 1);
        assert_eq!(cached.statistics().profile_persistence_failures(), 1);
    }

    #[test]
    fn test_profile_guided_optimization_statistics_accumulator_snapshot() {
        let statistics = ProfileGuidedOptimizationStatisticsAccumulator::default();
        assert_eq!(statistics.snapshot(), ProfileGuidedOptimizationStatistics::default());

        statistics.executions.fetch_add(1, Ordering::Relaxed);
        statistics.baseline_executions.fetch_add(2, Ordering::Relaxed);
        statistics.warmup_executions.fetch_add(14, Ordering::Relaxed);
        statistics.profile_attempts.fetch_add(3, Ordering::Relaxed);
        statistics.deferred_profile_attempts.fetch_add(15, Ordering::Relaxed);
        statistics.optimized_executions.fetch_add(4, Ordering::Relaxed);
        statistics.profiling_failures.fetch_add(5, Ordering::Relaxed);
        statistics.recompilations.fetch_add(6, Ordering::Relaxed);
        statistics.recompilation_failures.fetch_add(7, Ordering::Relaxed);
        statistics.executable_replacements.fetch_add(8, Ordering::Relaxed);
        statistics.profile_restoration_hits.fetch_add(9, Ordering::Relaxed);
        statistics.profile_restoration_misses.fetch_add(10, Ordering::Relaxed);
        statistics.profile_restoration_failures.fetch_add(11, Ordering::Relaxed);
        statistics.persisted_profiles.fetch_add(12, Ordering::Relaxed);
        statistics.profile_persistence_failures.fetch_add(13, Ordering::Relaxed);

        assert_eq!(
            statistics.snapshot(),
            ProfileGuidedOptimizationStatistics {
                executions: 1,
                baseline_executions: 2,
                warmup_executions: 14,
                profile_attempts: 3,
                deferred_profile_attempts: 15,
                optimized_executions: 4,
                profiling_failures: 5,
                recompilations: 6,
                recompilation_failures: 7,
                executable_replacements: 8,
                profile_restoration_hits: 9,
                profile_restoration_misses: 10,
                profile_restoration_failures: 11,
                persisted_profiles: 12,
                profile_persistence_failures: 13,
            },
        );
    }

    #[test]
    fn test_profile_guided_optimization_lifecycle_new() {
        let lifecycle = ProfileGuidedOptimizationLifecycle::new("baseline");
        assert_eq!(
            lifecycle.phase,
            ProfileGuidedOptimizationPhase::Profiling {
                profiles_collected: 0,
                profile_attempts: 0,
                profile_in_flight: false,
                last_failure: None,
            },
        );
        assert_eq!(lifecycle.profiles, Vec::new());
        assert_eq!(lifecycle.active, "baseline");
        assert_eq!(lifecycle.claim_unprofiled_dispatch(), (ProfileGuidedProgramDispatch::Baseline, "baseline"));
    }

    #[test]
    fn test_profile_guided_optimization_lifecycle_claim_dispatch() {
        let mut lifecycle = ProfileGuidedOptimizationLifecycle::new("baseline");
        let options = ProfileGuidedOptimizationOptions::new(2, 3).unwrap();

        // Warmup claims `WarmupBaseline` until `warmup_executions` complete; releasing a warmup slot preserves it.
        assert_eq!(lifecycle.claim_dispatch(options), (ProfileGuidedProgramDispatch::WarmupBaseline, "baseline"));
        assert_eq!(lifecycle.claim_dispatch(options), (ProfileGuidedProgramDispatch::Baseline, "baseline"));
        lifecycle.release_warmup_attempt();
        assert_eq!(lifecycle.claim_dispatch(options), (ProfileGuidedProgramDispatch::WarmupBaseline, "baseline"));
        lifecycle.warmup_succeeded();

        // Only one call at a time owns a profiling attempt, which is counted only once it resolves.
        assert_eq!(lifecycle.claim_dispatch(options), (ProfileGuidedProgramDispatch::ProfiledBaseline, "baseline"));
        assert_eq!(lifecycle.claim_dispatch(options), (ProfileGuidedProgramDispatch::Baseline, "baseline"));
        assert_eq!(
            lifecycle.phase,
            ProfileGuidedOptimizationPhase::Profiling {
                profiles_collected: 0,
                profile_attempts: 0,
                profile_in_flight: true,
                last_failure: None,
            },
        );

        // Once resolved attempts reach the budget of a narrower policy, no new profiling attempt is claimed.
        lifecycle.profiling_failed("first".to_string(), options);
        let exhausted = ProfileGuidedOptimizationOptions::new(1, 1).unwrap().with_warmup_executions(0);
        assert_eq!(lifecycle.claim_dispatch(exhausted), (ProfileGuidedProgramDispatch::Baseline, "baseline"));
    }

    #[test]
    fn test_profile_guided_optimization_lifecycle_release_profiling_attempt() {
        let mut lifecycle = ProfileGuidedOptimizationLifecycle::new("baseline");
        let options = ProfileGuidedOptimizationOptions::new(1, 1).unwrap().with_warmup_executions(0);

        // A released attempt does not consume the budget, so the next call claims a new attempt.
        assert_eq!(lifecycle.claim_dispatch(options), (ProfileGuidedProgramDispatch::ProfiledBaseline, "baseline"));
        lifecycle.release_profiling_attempt();
        assert_eq!(
            lifecycle.phase,
            ProfileGuidedOptimizationPhase::Profiling {
                profiles_collected: 0,
                profile_attempts: 0,
                profile_in_flight: false,
                last_failure: None,
            },
        );
        assert_eq!(lifecycle.claim_dispatch(options), (ProfileGuidedProgramDispatch::ProfiledBaseline, "baseline"));

        // Releasing outside the profiling phase leaves the phase unchanged.
        lifecycle.profile_restored("optimized");
        lifecycle.release_profiling_attempt();
        assert_eq!(
            lifecycle.phase,
            ProfileGuidedOptimizationPhase::Optimized { profiles_collected: 0, profile_attempts: 0 },
        );
    }

    #[test]
    fn test_profile_guided_optimization_lifecycle_profiling_succeeded() {
        let mut lifecycle = ProfileGuidedOptimizationLifecycle::new("baseline");
        let options = ProfileGuidedOptimizationOptions::new(2, 3).unwrap().with_warmup_executions(0);
        assert_eq!(lifecycle.claim_dispatch(options), (ProfileGuidedProgramDispatch::ProfiledBaseline, "baseline"));
        assert_eq!(lifecycle.profiling_succeeded(PjrtFeedbackDirectedProfile::from_bytes(vec![1]), options), None);
        assert_eq!(lifecycle.claim_dispatch(options), (ProfileGuidedProgramDispatch::ProfiledBaseline, "baseline"));
        assert_eq!(
            lifecycle.profiling_succeeded(PjrtFeedbackDirectedProfile::from_bytes(vec![2]), options),
            Some(vec![
                PjrtFeedbackDirectedProfile::from_bytes(vec![1]),
                PjrtFeedbackDirectedProfile::from_bytes(vec![2]),
            ]),
        );
        assert_eq!(
            lifecycle.phase,
            ProfileGuidedOptimizationPhase::Compiling { profiles_collected: 2, profile_attempts: 2 },
        );
        assert_eq!(lifecycle.profiles, Vec::new());
        assert_eq!(lifecycle.claim_dispatch(options), (ProfileGuidedProgramDispatch::Baseline, "baseline"));

        // Late profiles outside the profiling phase are ignored.
        assert_eq!(lifecycle.profiling_succeeded(PjrtFeedbackDirectedProfile::from_bytes(vec![3]), options), None);
    }

    #[test]
    fn test_profile_guided_optimization_lifecycle_profiling_succeeded_fails_when_attempts_are_exhausted() {
        let mut lifecycle = ProfileGuidedOptimizationLifecycle::new("baseline");
        let options = ProfileGuidedOptimizationOptions::new(2, 2).unwrap().with_warmup_executions(0);
        assert_eq!(lifecycle.claim_dispatch(options), (ProfileGuidedProgramDispatch::ProfiledBaseline, "baseline"));
        lifecycle.profiling_failed("first attempt failed".to_string(), options);
        assert_eq!(lifecycle.claim_dispatch(options), (ProfileGuidedProgramDispatch::ProfiledBaseline, "baseline"));
        assert_eq!(lifecycle.profiling_succeeded(PjrtFeedbackDirectedProfile::from_bytes(vec![1]), options), None);
        assert_eq!(
            lifecycle.phase,
            ProfileGuidedOptimizationPhase::Failed {
                profiles_collected: 1,
                profile_attempts: 2,
                reason: "collected 1 successful profile(s), fewer than the required 2 after exhausting 2 attempt(s)"
                    .to_string(),
            },
        );
        assert_eq!(lifecycle.profiles, Vec::new());
        assert_eq!(lifecycle.claim_dispatch(options), (ProfileGuidedProgramDispatch::Baseline, "baseline"));
    }

    #[test]
    fn test_profile_guided_optimization_lifecycle_profiling_failed() {
        let mut lifecycle = ProfileGuidedOptimizationLifecycle::new("baseline");
        let options = ProfileGuidedOptimizationOptions::new(2, 3).unwrap().with_warmup_executions(0);

        // A failed attempt is counted and recorded while the budget lasts.
        assert_eq!(lifecycle.claim_dispatch(options), (ProfileGuidedProgramDispatch::ProfiledBaseline, "baseline"));
        assert_eq!(lifecycle.profiling_succeeded(PjrtFeedbackDirectedProfile::from_bytes(vec![1]), options), None);
        assert_eq!(lifecycle.claim_dispatch(options), (ProfileGuidedProgramDispatch::ProfiledBaseline, "baseline"));
        lifecycle.profiling_failed("first failure".to_string(), options);
        assert_eq!(
            lifecycle.phase,
            ProfileGuidedOptimizationPhase::Profiling {
                profiles_collected: 1,
                profile_attempts: 2,
                profile_in_flight: false,
                last_failure: Some("first failure".to_string()),
            },
        );

        // The failure that exhausts the budget stops profiling and clears the collected profiles, and later failures
        // outside the profiling phase are ignored.
        assert_eq!(lifecycle.claim_dispatch(options), (ProfileGuidedProgramDispatch::ProfiledBaseline, "baseline"));
        lifecycle.profiling_failed("second failure".to_string(), options);
        lifecycle.profiling_failed("ignored".to_string(), options);
        assert_eq!(
            lifecycle.phase,
            ProfileGuidedOptimizationPhase::Failed {
                profiles_collected: 1,
                profile_attempts: 3,
                reason: "second failure".to_string(),
            },
        );
        assert_eq!(lifecycle.profiles, Vec::new());
        assert_eq!(lifecycle.claim_dispatch(options), (ProfileGuidedProgramDispatch::Baseline, "baseline"));
    }

    #[test]
    fn test_profile_guided_optimization_lifecycle_compilation_succeeded() {
        let mut lifecycle = ProfileGuidedOptimizationLifecycle::new("baseline");
        let options = ProfileGuidedOptimizationOptions::new(1, 1).unwrap().with_warmup_executions(0);

        // Outside the compiling phase, installation is ignored.
        lifecycle.compilation_succeeded("premature");
        assert_eq!(lifecycle.active, "baseline");

        assert_eq!(lifecycle.claim_dispatch(options), (ProfileGuidedProgramDispatch::ProfiledBaseline, "baseline"));
        assert_eq!(
            lifecycle.profiling_succeeded(PjrtFeedbackDirectedProfile::from_bytes(vec![1]), options),
            Some(vec![PjrtFeedbackDirectedProfile::from_bytes(vec![1])]),
        );
        lifecycle.compilation_succeeded("optimized");
        assert_eq!(
            lifecycle.phase,
            ProfileGuidedOptimizationPhase::Optimized { profiles_collected: 1, profile_attempts: 1 },
        );
        assert_eq!(lifecycle.claim_dispatch(options), (ProfileGuidedProgramDispatch::Optimized, "optimized"));
    }

    #[test]
    fn test_profile_guided_optimization_lifecycle_compilation_deferred() {
        let mut lifecycle = ProfileGuidedOptimizationLifecycle::new("baseline");

        // Every failed recompilation but the last one allowed keeps the profile for a later call.
        for failed_recompilations in 1..MAXIMUM_RECOMPILATION_ATTEMPTS {
            assert!(lifecycle.compilation_deferred(vec![failed_recompilations as u8]));
            assert_eq!(lifecycle.pending_aggregated_profile.take(), Some(vec![failed_recompilations as u8]));
        }
        assert!(!lifecycle.compilation_deferred(vec![0]));
        assert_eq!(lifecycle.pending_aggregated_profile, None);
        assert_eq!(lifecycle.failed_recompilations, MAXIMUM_RECOMPILATION_ATTEMPTS);
    }

    #[test]
    fn test_profile_guided_optimization_lifecycle_compilation_failed() {
        let mut lifecycle = ProfileGuidedOptimizationLifecycle::new("baseline");
        let options = ProfileGuidedOptimizationOptions::new(1, 2).unwrap().with_warmup_executions(0);

        // Outside the compiling phase, compilation failure is ignored.
        lifecycle.compilation_failed("premature".to_string());
        assert!(matches!(lifecycle.phase, ProfileGuidedOptimizationPhase::Profiling { .. }));

        assert_eq!(lifecycle.claim_dispatch(options), (ProfileGuidedProgramDispatch::ProfiledBaseline, "baseline"));
        assert_eq!(
            lifecycle.profiling_succeeded(PjrtFeedbackDirectedProfile::from_bytes(vec![1]), options),
            Some(vec![PjrtFeedbackDirectedProfile::from_bytes(vec![1])]),
        );
        lifecycle.compilation_failed("compile failed".to_string());
        assert_eq!(
            lifecycle.phase,
            ProfileGuidedOptimizationPhase::Failed {
                profiles_collected: 1,
                profile_attempts: 1,
                reason: "compile failed".to_string(),
            },
        );
        assert_eq!(lifecycle.claim_dispatch(options), (ProfileGuidedProgramDispatch::Baseline, "baseline"));
    }

    #[test]
    fn test_profile_guided_optimization_lifecycle_profile_restored() {
        let mut lifecycle = ProfileGuidedOptimizationLifecycle::new("baseline");
        lifecycle.profile_restored("optimized");
        assert_eq!(
            lifecycle.phase,
            ProfileGuidedOptimizationPhase::Optimized { profiles_collected: 0, profile_attempts: 0 },
        );
        assert_eq!(
            lifecycle.claim_dispatch(ProfileGuidedOptimizationOptions::new(1, 1).unwrap()),
            (ProfileGuidedProgramDispatch::Optimized, "optimized"),
        );
    }

    #[test]
    fn test_profile_guided_optimization_lifecycle_profile_restoration_failed() {
        let mut lifecycle = ProfileGuidedOptimizationLifecycle::new("baseline");
        lifecycle.profile_restoration_failed("checksum mismatch".to_string());
        assert_eq!(
            lifecycle.phase,
            ProfileGuidedOptimizationPhase::Profiling {
                profiles_collected: 0,
                profile_attempts: 0,
                profile_in_flight: false,
                last_failure: Some("persisted profile restoration failed: checksum mismatch".to_string()),
            },
        );
        assert_eq!(
            lifecycle.claim_dispatch(ProfileGuidedOptimizationOptions::new(1, 1).unwrap().with_warmup_executions(0)),
            (ProfileGuidedProgramDispatch::ProfiledBaseline, "baseline"),
        );

        // Outside the profiling phase, restoration failure does not overwrite the phase.
        lifecycle.profile_restored("optimized");
        lifecycle.profile_restoration_failed("ignored".to_string());
        assert_eq!(
            lifecycle.phase,
            ProfileGuidedOptimizationPhase::Optimized { profiles_collected: 0, profile_attempts: 0 },
        );
    }

    #[test]
    fn test_profile_guided_optimization_agreement_state_and_lifecycle() {
        let options = ProfileGuidedOptimizationOptions::new(1, 1).unwrap().with_warmup_executions(0);
        let state = ProfileGuidedOptimizationAgreementState::new(0, &[0, 1], b"profile".to_vec(), [7; 32], options);
        assert_eq!((state.leader, state.followers.as_slice()), (0, [1].as_slice()));
        assert!(!state.is_settled());
        assert_eq!(state.committed_record_suffix(), None);

        // Restoring candidate bytes on the leader enters `Compiling` without settling, and an aborted `/init`
        // candidate falls back to `Profiling` with `last_failure` without settling permanently.
        state.record_restored_profile(vec![2, 3]);
        assert_eq!(
            state.lifecycle().local.phase,
            ProfileGuidedOptimizationPhase::Compiling { profiles_collected: 0, profile_attempts: 0 },
        );
        assert_eq!(state.lifecycle().restored_profile, Some(vec![2, 3]));
        assert_eq!(state.statistics.profile_restoration_hits.load(Ordering::Relaxed), 1);

        state.fall_back_from_initial_abort("follower compile failed".to_string(), true);
        assert!(!state.is_settled());
        assert_eq!(
            state.lifecycle().local.phase,
            ProfileGuidedOptimizationPhase::Profiling {
                profiles_collected: 0,
                profile_attempts: 0,
                profile_in_flight: false,
                last_failure: Some("persisted profile restoration failed: follower compile failed".to_string()),
            },
        );
        assert_eq!(state.statistics.profile_restoration_failures.load(Ordering::Relaxed), 1);

        // Collecting the required profile holds the aggregated contribution until a proposal enters `Compiling` and
        // commits, settling the agreement and recording `committed_record_suffix`.
        {
            let mut lifecycle = state.lifecycle();
            assert_eq!(lifecycle.local.claim_unprofiled_dispatch().0, ProfileGuidedProgramDispatch::Baseline);
            assert_eq!(lifecycle.local.claim_dispatch(options).0, ProfileGuidedProgramDispatch::ProfiledBaseline);
            assert_eq!(
                lifecycle.local.profiling_succeeded(PjrtFeedbackDirectedProfile::from_bytes(vec![1]), options),
                Some(vec![PjrtFeedbackDirectedProfile::from_bytes(vec![1])]),
            );
            lifecycle.contribution_aggregated(vec![9]);
            assert_eq!(lifecycle.contribution, Some(vec![9]));
            lifecycle.enter_compiling();
            assert_eq!(lifecycle.contribution, None);
        }
        state.commit("/proposal/1".to_string());
        assert!(state.is_settled());
        assert_eq!(state.committed_record_suffix(), Some("/proposal/1".to_string()));
        assert_eq!(
            state.lifecycle().local.phase,
            ProfileGuidedOptimizationPhase::Optimized { profiles_collected: 1, profile_attempts: 1 },
        );
        assert_eq!(state.lifecycle().local.claim_unprofiled_dispatch().0, ProfileGuidedProgramDispatch::Optimized);

        // Permanent `abort` transitions an unsettled agreement once and preserves an existing failure reason.
        let aborted = ProfileGuidedOptimizationAgreementState::new(0, &[0, 1], b"profile".to_vec(), [8; 32], options);
        aborted.abort("process 1 voted to abort".to_string());
        assert!(aborted.is_settled());
        assert_eq!(
            aborted.lifecycle().local.phase,
            ProfileGuidedOptimizationPhase::Failed {
                profiles_collected: 0,
                profile_attempts: 0,
                reason: "process 1 voted to abort".to_string(),
            },
        );
        assert_eq!(aborted.statistics.recompilation_failures.load(Ordering::Relaxed), 1);
        aborted.abort("second reason".to_string());
        assert_eq!(
            aborted.lifecycle().local.phase,
            ProfileGuidedOptimizationPhase::Failed {
                profiles_collected: 0,
                profile_attempts: 0,
                reason: "process 1 voted to abort".to_string(),
            },
        );
        assert_eq!(aborted.statistics.recompilation_failures.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn test_profile_guided_optimization_record_from_bytes() {
        let records = [
            ProfileGuidedOptimizationRecord::Continue,
            ProfileGuidedOptimizationRecord::Candidate { profile: Vec::new() },
            ProfileGuidedOptimizationRecord::Candidate { profile: vec![7, 8] },
            ProfileGuidedOptimizationRecord::Commit,
            ProfileGuidedOptimizationRecord::CommitCandidate { suffix: "/proposal/3".to_string() },
            ProfileGuidedOptimizationRecord::Abort { reason: String::new() },
            ProfileGuidedOptimizationRecord::Abort { reason: "stopped".to_string() },
        ];
        for record in records {
            assert_eq!(ProfileGuidedOptimizationRecord::from_bytes(&record.to_bytes()), Ok(record));
        }

        // Bytes that encode no record are rejected.
        let malformed = Err(CompilationArtifactExchangeError::Incompatible {
            message: "malformed profile-guided optimization record".to_string(),
        });
        assert_eq!(ProfileGuidedOptimizationRecord::from_bytes(&[]), malformed);
        assert_eq!(ProfileGuidedOptimizationRecord::from_bytes(&[0, 1]), malformed);
        assert_eq!(ProfileGuidedOptimizationRecord::from_bytes(&[2, 0]), malformed);
        assert_eq!(ProfileGuidedOptimizationRecord::from_bytes(&[3, 0xff]), malformed);
        assert_eq!(ProfileGuidedOptimizationRecord::from_bytes(&[4]), malformed);
        assert_eq!(ProfileGuidedOptimizationRecord::from_bytes(&[4, 0xff]), malformed);
        assert_eq!(ProfileGuidedOptimizationRecord::from_bytes(&[5]), malformed);
    }

    #[test]
    fn test_profile_guided_optimization_record_to_bytes() {
        assert_eq!(ProfileGuidedOptimizationRecord::Continue.to_bytes(), vec![0]);
        assert_eq!(ProfileGuidedOptimizationRecord::Candidate { profile: Vec::new() }.to_bytes(), vec![1]);
        assert_eq!(ProfileGuidedOptimizationRecord::Candidate { profile: vec![7, 8] }.to_bytes(), vec![1, 7, 8]);
        assert_eq!(ProfileGuidedOptimizationRecord::Commit.to_bytes(), vec![2]);
        assert_eq!(
            ProfileGuidedOptimizationRecord::CommitCandidate { suffix: "/init".to_string() }.to_bytes(),
            vec![4, b'/', b'i', b'n', b'i', b't'],
        );
        assert_eq!(ProfileGuidedOptimizationRecord::Abort { reason: String::new() }.to_bytes(), vec![3]);
        assert_eq!(ProfileGuidedOptimizationRecord::Abort { reason: "no".to_string() }.to_bytes(), vec![3, b'n', b'o']);
    }

    #[test]
    fn test_profile_guided_optimization_record_into_decision() {
        assert_eq!(
            ProfileGuidedOptimizationRecord::CommitCandidate { suffix: "/proposal/3".to_string() }.into_decision(),
            Ok(Ok("/proposal/3".to_string())),
        );
        assert_eq!(
            ProfileGuidedOptimizationRecord::Abort { reason: "stopped".to_string() }.into_decision(),
            Ok(Err("stopped".to_string())),
        );

        // A bare commit is a vote that names no candidate, so it decides nothing.
        let records = [
            ProfileGuidedOptimizationRecord::Continue,
            ProfileGuidedOptimizationRecord::Candidate { profile: vec![7, 8] },
            ProfileGuidedOptimizationRecord::Commit,
        ];
        for record in records {
            assert_eq!(
                record.into_decision(),
                Err(CompilationArtifactExchangeError::Incompatible {
                    message: "the decision is neither a commit of a candidate nor an abort".to_string(),
                }),
            );
        }
    }

    #[test]
    fn test_profile_guided_optimization_agreement_new() {
        let follower = TestExchange::new(2, 3, Arc::default());
        let timeout = Duration::from_secs(1);

        // The records follow a prefix and the persistent key of the profile, and every other process is a follower.
        let agreement = ProfileGuidedOptimizationAgreement::new(&follower, timeout, b"p", 0, &[0, 1, 2]);
        assert_eq!(agreement.key, b"RYFT-AGGREGATED-PROFILE-EXCHANGE\0p".to_vec());
        assert_eq!((agreement.leader, agreement.followers, agreement.timeout), (0, vec![1, 2], timeout));
    }

    #[test]
    fn test_profile_guided_optimization_agreement_is_leader() {
        let records = Arc::default();
        let first = TestExchange::new(1, 3, Arc::clone(&records));
        let second = TestExchange::new(2, 3, records);
        let timeout = Duration::from_secs(1);

        assert!(ProfileGuidedOptimizationAgreement::new(&first, timeout, b"p", 1, &[1, 2]).is_leader());
        assert!(!ProfileGuidedOptimizationAgreement::new(&second, timeout, b"p", 1, &[1, 2]).is_leader());
    }

    #[test]
    fn test_profile_guided_optimization_agreement_publish() {
        let records = Arc::new(TestExchangeRecords::default());
        let leader = TestExchange::new(0, 2, Arc::clone(&records));
        let failing = TestExchange { publish_fails: true, ..TestExchange::new(0, 2, Arc::clone(&records)) };
        let timing_out = TestExchange { receive_times_out: true, ..TestExchange::new(0, 2, Arc::clone(&records)) };
        let timeout = Duration::from_secs(1);
        let agreement = ProfileGuidedOptimizationAgreement::new(&leader, timeout, b"p", 0, &[0, 1]);
        let candidate = ProfileGuidedOptimizationRecord::Candidate { profile: vec![1, 2] };

        // A published proposal is stored under the key of its call and read back.
        assert_eq!(agreement.publish("/proposal/2", &candidate), Ok(candidate.clone()));
        assert_eq!(
            records.snapshot(),
            HashMap::from([(b"RYFT-AGGREGATED-PROFILE-EXCHANGE\0p/proposal/2".to_vec(), vec![1, 1, 2])]),
        );

        // A leader that publishes after an earlier record (e.g., of another handle of the same program) reads that
        // record back.
        assert_eq!(agreement.publish("/proposal/2", &ProfileGuidedOptimizationRecord::Continue), Ok(candidate));

        // A publication that fails returns the record that the exchange already holds, which is the one that counts.
        assert_eq!(
            ProfileGuidedOptimizationAgreement::new(&failing, timeout, b"p", 0, &[0, 1])
                .publish("/proposal/2", &ProfileGuidedOptimizationRecord::Continue),
            Ok(ProfileGuidedOptimizationRecord::Candidate { profile: vec![1, 2] }),
        );

        // Publication failures without a stored record, readback timeouts, and malformed stored records surface
        // explicitly.
        assert_eq!(
            ProfileGuidedOptimizationAgreement::new(&failing, timeout, b"p", 0, &[0, 1])
                .publish("/proposal/3", &ProfileGuidedOptimizationRecord::Continue),
            Err(CompilationArtifactExchangeError::Failed { message: "expected publish failure".to_string() }),
        );
        assert_eq!(
            ProfileGuidedOptimizationAgreement::new(&timing_out, Duration::MAX, b"p", 0, &[0, 1])
                .publish("/proposal/4", &ProfileGuidedOptimizationRecord::Continue),
            Err(CompilationArtifactExchangeError::TimedOut),
        );
        records.insert(b"RYFT-AGGREGATED-PROFILE-EXCHANGE\0p/proposal/5".to_vec(), vec![9]);
        assert_eq!(
            agreement.publish("/proposal/5", &ProfileGuidedOptimizationRecord::Continue),
            Err(CompilationArtifactExchangeError::Incompatible {
                message: "malformed profile-guided optimization record".to_string(),
            }),
        );
    }

    #[test]
    fn test_profile_guided_optimization_agreement_receive() {
        let records = Arc::new(TestExchangeRecords::default());
        let leader = TestExchange::new(0, 2, Arc::clone(&records));
        let follower = TestExchange::new(1, 2, Arc::clone(&records));
        let failing = TestExchange { receive_fails: true, ..TestExchange::new(1, 2, Arc::clone(&records)) };
        let timeout = Duration::from_secs(1);
        let agreement = ProfileGuidedOptimizationAgreement::new(&follower, timeout, b"p", 0, &[0, 1]);

        // A follower receives nothing before the leader publishes and the record of the leader afterwards.
        assert_eq!(agreement.receive("/proposal/2", timeout), Ok(None));
        assert_eq!(
            ProfileGuidedOptimizationAgreement::new(&leader, timeout, b"p", 0, &[0, 1])
                .publish("/proposal/2", &ProfileGuidedOptimizationRecord::Continue),
            Ok(ProfileGuidedOptimizationRecord::Continue),
        );
        assert_eq!(agreement.receive("/proposal/2", timeout), Ok(Some(ProfileGuidedOptimizationRecord::Continue)));

        // Malformed records and transport failures surface explicitly.
        records.insert(b"RYFT-AGGREGATED-PROFILE-EXCHANGE\0p/proposal/3".to_vec(), vec![9]);
        assert_eq!(
            agreement.receive("/proposal/3", timeout),
            Err(CompilationArtifactExchangeError::Incompatible {
                message: "malformed profile-guided optimization record".to_string(),
            }),
        );
        assert_eq!(
            ProfileGuidedOptimizationAgreement::new(&failing, timeout, b"p", 0, &[0, 1])
                .receive("/proposal/2", timeout),
            Err(CompilationArtifactExchangeError::Failed { message: "expected receive failure".to_string() }),
        );
    }

    #[test]
    fn test_profile_guided_optimization_agreement_collect_contributions() {
        let records = Arc::new(TestExchangeRecords::default());
        let leader = TestExchange::new(0, 3, Arc::clone(&records));
        let first = TestExchange::new(1, 3, Arc::clone(&records));
        let second = TestExchange::new(2, 3, Arc::clone(&records));
        let failing = TestExchange { receive_fails: true, ..TestExchange::new(0, 3, Arc::clone(&records)) };
        let agreement = |exchange, profile_key: &[u8]| {
            ProfileGuidedOptimizationAgreement::new(exchange, Duration::from_secs(1), profile_key, 0, &[0, 1, 2])
        };
        let candidate = |costs| ProfileGuidedOptimizationRecord::Candidate { profile: instruction_costs(costs) };
        let continuation = ProfileGuidedOptimizationRecord::Continue;
        let own = instruction_costs(&[("fusion", 1.0)]);

        // A missing contribution aborts, and `Duration::MAX` does not overflow deadline arithmetic.
        let first_candidate = candidate(&[("fusion", 3.0)]);
        assert_eq!(agreement(&first, b"p").publish("/profile/2/1", &first_candidate), Ok(first_candidate));
        assert_eq!(
            agreement(&leader, b"p").collect_contributions(2, Some(&own), 100),
            ProfileGuidedOptimizationRecord::Abort {
                reason: "process 2 published no profile for call 2 within 1s".to_string(),
            },
        );
        assert!(matches!(
            ProfileGuidedOptimizationAgreement::new(&leader, Duration::MAX, b"p", 0, &[0, 1, 2])
                .collect_contributions(2, Some(&own), 100),
            ProfileGuidedOptimizationRecord::Abort { reason }
                if reason.starts_with("process 2 published no profile for call 2"),
        ));

        // Once every process contributed a profile, the leader proposes their merge at the aggregation percentile,
        // which at 100 keeps the largest cost of every instruction.
        let second_candidate = candidate(&[("fusion", 2.0)]);
        assert_eq!(agreement(&second, b"p").publish("/profile/2/2", &second_candidate), Ok(second_candidate.clone()));
        let merged = PjrtFeedbackDirectedProfile::aggregated(
            &[PjrtFeedbackDirectedProfile::from_bytes(instruction_costs(&[("fusion", 3.0)]))],
            100,
        )
        .unwrap();
        assert_eq!(
            agreement(&leader, b"p").collect_contributions(2, Some(&own), 100),
            ProfileGuidedOptimizationRecord::Candidate { profile: merged.bytes().to_vec() },
        );

        // Any process that still needs profiles, the leader included, makes the proposal a continuation.
        assert_eq!(agreement(&leader, b"p").collect_contributions(2, None, 100), continuation);
        assert_eq!(agreement(&first, b"p").publish("/profile/3/1", &continuation), Ok(continuation.clone()));
        assert_eq!(agreement(&second, b"p").publish("/profile/3/2", &second_candidate), Ok(second_candidate.clone()));
        assert_eq!(agreement(&leader, b"p").collect_contributions(3, Some(&own), 100), continuation);

        // A process that failed publishes an abort, which aborts even while another process still needs profiles.
        let abort = ProfileGuidedOptimizationRecord::Abort { reason: "profiling failed".to_string() };
        assert_eq!(agreement(&first, b"p").publish("/profile/4/1", &continuation), Ok(continuation));
        assert_eq!(agreement(&second, b"p").publish("/profile/4/2", &abort), Ok(abort));
        assert_eq!(
            agreement(&leader, b"p").collect_contributions(4, None, 100),
            ProfileGuidedOptimizationRecord::Abort { reason: "process 2 stopped: profiling failed".to_string() },
        );

        // Unexpected commit records, receive errors, and unmergeable profiles all abort.
        let commit = ProfileGuidedOptimizationRecord::Commit;
        assert_eq!(agreement(&first, b"p").publish("/profile/5/1", &commit), Ok(commit));
        assert_eq!(
            agreement(&leader, b"p").collect_contributions(5, Some(&own), 100),
            ProfileGuidedOptimizationRecord::Abort {
                reason: "the profile of process 1 for call 5 is a commit".to_string(),
            },
        );
        assert_eq!(
            agreement(&failing, b"p").collect_contributions(5, Some(&own), 100),
            ProfileGuidedOptimizationRecord::Abort {
                reason: "receiving the profile of process 1 for call 5 failed: compilation artifact exchange failed: \
                         expected receive failure"
                    .to_string(),
            },
        );

        let malformed = ProfileGuidedOptimizationRecord::Candidate { profile: vec![0xff] };
        assert_eq!(agreement(&first, b"p").publish("/profile/6/1", &malformed), Ok(malformed));
        assert_eq!(agreement(&second, b"p").publish("/profile/6/2", &second_candidate), Ok(second_candidate));
        assert_eq!(
            agreement(&leader, b"p").collect_contributions(6, Some(&own), 100),
            ProfileGuidedOptimizationRecord::Abort {
                reason: "merging the profiles of the processes failed: failed to parse feedback-directed optimization \
                         profile"
                    .to_string(),
            },
        );
    }

    #[test]
    fn test_profile_guided_optimization_agreement_collect_votes() {
        let records = Arc::new(TestExchangeRecords::default());
        let leader = TestExchange::new(0, 3, Arc::clone(&records));
        let first = TestExchange::new(1, 3, Arc::clone(&records));
        let second = TestExchange::new(2, 3, Arc::clone(&records));
        let failing = TestExchange { receive_fails: true, ..TestExchange::new(0, 3, Arc::clone(&records)) };
        let agreement = |exchange, profile_key: &[u8]| {
            ProfileGuidedOptimizationAgreement::new(exchange, Duration::from_secs(1), profile_key, 0, &[0, 1, 2])
        };
        let commit = ProfileGuidedOptimizationRecord::Commit;
        let abort = ProfileGuidedOptimizationRecord::Abort { reason: "compilation failed".to_string() };

        // The leader commits only once every follower voted to commit, and `Duration::MAX` does not overflow.
        assert_eq!(agreement(&first, b"p").publish("/vote/1", &commit), Ok(commit.clone()));
        assert_eq!(
            agreement(&leader, b"p").collect_votes("/vote"),
            Err("process 2 published no vote within 1s".to_string())
        );
        assert!(
            ProfileGuidedOptimizationAgreement::new(&leader, Duration::MAX, b"p", 0, &[0, 1, 2])
                .collect_votes("/vote")
                .is_err_and(|reason| reason.starts_with("process 2 published no vote")),
        );
        assert_eq!(agreement(&second, b"p").publish("/vote/2", &commit), Ok(commit.clone()));
        assert_eq!(agreement(&leader, b"p").collect_votes("/vote"), Ok(()));

        // A single abort vote, a non-vote record, or a receive error aborts.
        assert_eq!(agreement(&first, b"q").publish("/vote/1", &abort), Ok(abort));
        assert_eq!(agreement(&second, b"q").publish("/vote/2", &commit), Ok(commit));
        assert_eq!(
            agreement(&leader, b"q").collect_votes("/vote"),
            Err("process 1 voted to abort: compilation failed".to_string()),
        );

        let continuation = ProfileGuidedOptimizationRecord::Continue;
        assert_eq!(agreement(&first, b"r").publish("/vote/1", &continuation), Ok(continuation));
        assert_eq!(
            agreement(&leader, b"r").collect_votes("/vote"),
            Err("the vote of process 1 is neither a commit nor an abort".to_string()),
        );
        assert_eq!(
            agreement(&failing, b"r").collect_votes("/vote"),
            Err("receiving the vote of process 1 failed: compilation artifact exchange failed: expected receive \
                 failure"
                .to_string()),
        );
    }

    #[test]
    fn test_profile_guided_optimization_agreement_resolve_decision() {
        let records = Arc::new(TestExchangeRecords::default());
        let leader = TestExchange::new(0, 2, Arc::clone(&records));
        let follower = TestExchange::new(1, 2, Arc::clone(&records));
        let failing_publish = TestExchange { publish_fails: true, ..TestExchange::new(1, 2, Arc::clone(&records)) };
        let failing_receive = TestExchange { receive_fails: true, ..TestExchange::new(1, 2, Arc::clone(&records)) };
        let agreement = |exchange, profile_key: &[u8]| {
            ProfileGuidedOptimizationAgreement::new(exchange, Duration::from_secs(1), profile_key, 0, &[0, 1])
        };

        // The leader publishes its commit or abort decision, and the follower reads it.
        assert_eq!(agreement(&leader, b"p").decide(Some(Ok(()))), Ok(Ok(())));
        assert_eq!(agreement(&follower, b"p").decide(None), Ok(Ok(())));
        assert_eq!(
            agreement(&leader, b"abort").decide(Some(Err("leader failed".to_string()))),
            Ok(Err("leader failed".to_string())),
        );
        assert_eq!(agreement(&follower, b"abort").decide(None), Ok(Err("leader failed".to_string())));

        // A follower that receives no decision in time publishes an abort and reads it back, and that abort wins over
        // a later commit of the leader, so every process reads the abort. `Duration::MAX` saturates cleanly.
        let missing_decision = "process 0 published no decision within 2s".to_string();
        assert_eq!(agreement(&follower, b"q").decide(None), Ok(Err(missing_decision.clone())));
        assert_eq!(
            records.snapshot().get(b"RYFT-AGGREGATED-PROFILE-EXCHANGE\0q/decision".as_slice()),
            Some(&ProfileGuidedOptimizationRecord::Abort { reason: missing_decision.clone() }.to_bytes()),
        );
        assert_eq!(agreement(&leader, b"q").decide(Some(Ok(()))), Ok(Err(missing_decision)));
        assert!(
            ProfileGuidedOptimizationAgreement::new(&follower, Duration::MAX, b"max", 0, &[0, 1])
                .decide(None)
                .unwrap()
                .is_err_and(|reason| reason.starts_with("process 0 published no decision")),
        );

        // Non-decision records and unreadable decisions return `ProgramError::InvalidArgument`.
        records.insert(
            b"RYFT-AGGREGATED-PROFILE-EXCHANGE\0invalid/decision".to_vec(),
            ProfileGuidedOptimizationRecord::Continue.to_bytes(),
        );
        assert_eq!(
            agreement(&follower, b"invalid").decide(None),
            Err(Error::from(ProgramError::InvalidArgument {
                message: "profile-guided optimization executed nothing, because this process cannot read the \
                          decision of the processes of the program: compilation artifact exchange is incompatible: \
                          the decision is neither a commit of a candidate nor an abort"
                    .to_string(),
            })),
        );
        assert_eq!(
            agreement(&failing_publish, b"r").decide(None),
            Err(Error::from(ProgramError::InvalidArgument {
                message: "profile-guided optimization executed nothing, because this process cannot read the \
                          decision of the processes of the program: compilation artifact exchange failed: expected \
                          publish failure"
                    .to_string(),
            })),
        );
        assert_eq!(
            agreement(&failing_receive, b"s").decide(None),
            Err(Error::from(ProgramError::InvalidArgument {
                message: "profile-guided optimization executed nothing, because this process cannot read the \
                          decision of the processes of the program: compilation artifact exchange failed: expected \
                          receive failure"
                    .to_string(),
            })),
        );
    }

    // Worker of `test_profile_guided_optimization_agreement_resolve_decision_between_two_cpu_processes`, which returns
    // immediately unless that test launched it as one of its two processes.
    #[test]
    #[ignore = "entry point of a process of a multi-process test"]
    fn test_profile_guided_optimization_agreement_resolve_decision_cpu_process_helper() {
        let Some((process_index, address)) = test_process() else {
            return;
        };
        let runtime = DistributedRuntime::initialize(&load_cpu_plugin().unwrap(), &address, 2, process_index).unwrap();
        let timeout = Duration::from_secs(10);
        let options = ProfileGuidedOptimizationOptions::new(1, 2).unwrap().with_agreement_timeout(timeout);

        // Runtime-first exchange selection: when a session is attached to `DistributedRuntime`, `ProfileGuidedProgram`
        // always uses the runtime's exchange even when `CompilationCache` carries a custom `TestExchange` (so agreement
        // records and `ProfileGuidedOptimizationAgreementState` stay aligned on the runtime across sessions).
        {
            let directory = tempfile::tempdir().unwrap();
            let session = Session::builder()
                .platform(Platform::Cpu)
                .client_options(ClientOptions::CPU(CpuClientOptions { device_count: Some(2), ..Default::default() }))
                .distributed_runtime(runtime.clone())
                .disk_cache(DiskCache::open(directory.path()).unwrap())
                .build()
                .unwrap();
            let (raw_baseline, raw_lowered) = profile_agreement_programs(&session, 1 - process_index);
            let shared_mesh = DeviceMesh::new(
                raw_lowered.invocation().mesh().logical_mesh().clone(),
                vec![Device::new(0, 0), Device::new(2048, 1)],
            )
            .unwrap();
            let baseline = Arc::new(raw_baseline.as_ref().clone().with_mesh(shared_mesh.clone()));
            let lowered = raw_lowered.with_mesh(shared_mesh);
            let custom_exchange: Arc<dyn CompilationArtifactExchange> =
                Arc::new(TestExchange::new(process_index, 2, Arc::default()));
            let custom_cached_session =
                Session::builder()
                    .client(session.client())
                    .distributed_runtime(runtime.clone())
                    .compilation_cache(CompilationCache::new().with_artifact_exchange(
                        Arc::clone(&custom_exchange),
                        CompilationArtifactExchangePolicy::Disabled,
                    ))
                    .build()
                    .unwrap();
            let runtime_backed = ProfileGuidedProgram::new(
                custom_cached_session.clone(),
                Arc::clone(&baseline),
                lowered.clone(),
                options,
            )
            .unwrap();
            assert!(!std::ptr::addr_eq(runtime_backed.agreement().unwrap().exchange, custom_exchange.as_ref()));

            // Seed a persisted profile on rank 0's disk cache so a fresh agreement on `runtime` commits at call 0,
            // while rank 1 creates both a pre-commitment second session/handle and a post-commitment third
            // session/handle (and validates invocation through a session with a different cache exchange).
            let warm_options = options.with_profile_version(13);
            if process_index == 0 {
                let probe_session = Session::builder()
                    .client(session.client())
                    .compilation_cache(
                        CompilationCache::new()
                            .with_disk_cache(DiskCache::open(directory.path()).unwrap())
                            .with_artifact_exchange(
                                Arc::new(TestExchange::new(0, 2, Arc::default())),
                                CompilationArtifactExchangePolicy::Disabled,
                            ),
                    )
                    .build()
                    .unwrap();
                let probe =
                    ProfileGuidedProgram::new(probe_session, Arc::clone(&baseline), lowered.clone(), warm_options)
                        .unwrap();
                let key_v13 = probe.state.shared.profile_key().unwrap().to_vec();
                session
                    .compilation_cache()
                    .disk_cache()
                    .unwrap()
                    .put_auxiliary(PROFILE_CACHE_NAMESPACE, &key_v13, &instruction_costs(&[("sine.1", 6.0)]))
                    .unwrap();

                let run_leader_session = Session::builder()
                    .client(session.client())
                    .distributed_runtime(runtime.clone())
                    .disk_cache(DiskCache::open(directory.path()).unwrap())
                    .build()
                    .unwrap();
                let run_leader =
                    ProfileGuidedProgram::new(run_leader_session, Arc::clone(&baseline), lowered.clone(), warm_options)
                        .unwrap();
                assert_eq!(
                    run_leader.claim_submitted_dispatch(true).unwrap().0,
                    ProfileGuidedProgramDispatch::Optimized
                );
            } else {
                let pre_commit_session_a =
                    Session::builder().client(session.client()).distributed_runtime(runtime.clone()).build().unwrap();
                let pre_commit_session_b =
                    Session::builder().client(session.client()).distributed_runtime(runtime.clone()).build().unwrap();
                let handle_a = ProfileGuidedProgram::new(
                    pre_commit_session_a,
                    Arc::clone(&baseline),
                    lowered.clone(),
                    options.with_profile_version(13),
                )
                .unwrap();
                let handle_b = ProfileGuidedProgram::new(
                    pre_commit_session_b,
                    Arc::clone(&baseline),
                    lowered.clone(),
                    options.with_profile_version(13),
                )
                .unwrap();
                assert_eq!(handle_a.claim_submitted_dispatch(true).unwrap().0, ProfileGuidedProgramDispatch::Optimized);

                // Both `handle_b` (created before commitment) and `handle_c` (created on a new session after
                // commitment) recover `/init` from the distributed exchange and dispatch `Optimized` immediately.
                let post_commit_session_c =
                    Session::builder().client(session.client()).distributed_runtime(runtime.clone()).build().unwrap();
                let handle_c = ProfileGuidedProgram::new(
                    post_commit_session_c,
                    Arc::clone(&baseline),
                    lowered.clone(),
                    options.with_profile_version(13),
                )
                .unwrap();
                custom_cached_session.validate_program_owner(&handle_b.state.baseline).unwrap();
                assert_eq!(handle_b.claim_submitted_dispatch(true).unwrap().0, ProfileGuidedProgramDispatch::Optimized);
                assert_eq!(handle_c.claim_submitted_dispatch(true).unwrap().0, ProfileGuidedProgramDispatch::Optimized);
            }

            let exchange = runtime.new_compilation_artifact_exchange();
            let agreement = ProfileGuidedOptimizationAgreement::new(exchange.as_ref(), timeout, b"profile", 0, &[0, 1]);
            let candidate = ProfileGuidedOptimizationRecord::Candidate { profile: vec![1, 2, 3] };

            if process_index == 0 {
                assert_eq!(agreement.publish("/proposal/2", &candidate), Ok(candidate));
                assert_eq!(agreement.collect_votes("/vote"), Ok(()));
                assert_eq!(agreement.decide(Some(Ok(()))), Ok(Ok(())));
            } else {
                let commit = ProfileGuidedOptimizationRecord::Commit;
                assert_eq!(agreement.receive("/proposal/2", timeout), Ok(Some(candidate)));
                assert_eq!(agreement.publish("/vote/1", &commit), Ok(commit));
                assert_eq!(agreement.decide(None), Ok(Ok(())));
            }

            // Two-process non-blocking `execute_async` over `DistributedRuntime`: rank 0 submits and
            // signals via the distributed key-value store before rank 1 even enters `execute_async`,
            // proving call-0 `/init` and async submission return without blocking for peer execution.
            let zero_lowered =
                stage::<(), (), _>(|()| (), (), CompilationOptions::new(domain_mesh(session.client(), "x", 2)))
                    .unwrap()
                    .into_inner()
                    .lower(&session)
                    .unwrap()
                    .lowered_program()
                    .clone();
            let zero_baseline = Arc::new(
                session.compile_program(&zero_lowered).unwrap().with_mesh(lowered.invocation().mesh().clone()),
            );
            let async_guided = ProfileGuidedProgram::new(
                session.clone(),
                zero_baseline,
                zero_lowered.with_mesh(lowered.invocation().mesh().clone()),
                options.with_profile_version(21),
            )
            .unwrap();
            let signal_key = b"ryft/test/rank0-execute-async-returned";
            if process_index == 0 {
                let execution = async_guided.execute_async(&session, Vec::new());
                runtime.key_value_store().put(signal_key, b"returned").unwrap();
                assert_eq!(execution.r#await().unwrap().len(), 0);
            } else {
                assert_eq!(runtime.key_value_store().get(signal_key, timeout).unwrap(), b"returned");
                let execution = async_guided.execute_async(&session, Vec::new());
                assert_eq!(execution.r#await().unwrap().len(), 0);
            }
            assert_eq!(async_guided.statistics().warmup_executions(), 0);
            assert_eq!(async_guided.statistics().profile_attempts(), 0);

            let acknowledgement = b"ryft/test/profile-guided-optimization-decision-received";
            if process_index == 0 {
                runtime.key_value_store().get(acknowledgement, timeout).unwrap();
            } else {
                runtime.key_value_store().put(acknowledgement, b"ready").unwrap();
            }
        }

        // Dropping every `Session` and `ProfileGuidedProgram` handle and shutting down `DistributedRuntime` on both
        // processes completes cleanly.
        runtime.shutdown().unwrap();
    }

    #[test]
    fn test_profile_guided_optimization_agreement_resolve_decision_between_two_cpu_processes() {
        run_cpu_processes(
            "compilation::profiling::tests::test_profile_guided_optimization_agreement_resolve_decision_cpu_process_helper",
            2,
        );
    }

    #[cfg(feature = "cuda-13")]
    #[test]
    fn test_stateful_compiled_function_execute_on_cuda() {
        let client = cuda_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let vector_type = replicated_vector_type(&mesh, 4);
        let options = ProfileGuidedOptimizationOptions::new(1, 3).unwrap();

        // 1. Read-only `Reference`: call 0 warms up, call 1 profiles and recompiles inline, call 2 runs `Optimized`.
        let read_only = compile_statefully::<Type, Type, _>(
            |reference| Ok((reference.read()? * reference.read()?).sin()?),
            Type::Reference(ReferenceType::new(vector_type.clone())),
            &session,
            CompilationOptions::new(mesh.clone()).with_profile_guided_optimization(options),
        )
        .unwrap();
        let read_reference = ArrayReference::new(
            Array::from_host_buffer(
                &session,
                vector_type.clone(),
                mesh.clone(),
                None,
                values_to_bytes::<f32>(&[0.5, 1.0, 1.5, 2.0]),
            )
            .unwrap(),
        );
        for _ in 0..3 {
            let output = read_only
                .execute(&session, Value::Reference(Reference::new(read_reference.clone(), session.clone())))
                .unwrap();
            let Value::Array(output) = output else { panic!("expected array output") };
            let actual = read_first_shard::<f32>(client, &output);
            for (got, x) in actual.iter().zip([0.5f32, 1.0, 1.5, 2.0]) {
                assert!((got - (x * x).sin()).abs() < 1e-5);
            }
        }
        assert_eq!(
            read_only.profile_guided_optimization(),
            Some((
                ProfileGuidedOptimizationPhase::Optimized { profiles_collected: 1, profile_attempts: 1 },
                ProfileGuidedOptimizationStatistics {
                    executions: 3,
                    baseline_executions: 2,
                    warmup_executions: 1,
                    profile_attempts: 1,
                    optimized_executions: 1,
                    recompilations: 1,
                    executable_replacements: 1,
                    ..ProfileGuidedOptimizationStatistics::default()
                },
            )),
        );

        // 2. Mutated `Reference`: call 0 warms up, call 1 profiles and recompiles inline, call 2 runs `Optimized`.
        let mutating = compile_statefully::<(Type, Type), Type, _>(
            |(reference, update)| {
                reference.add_update(&update)?;
                reference.read().map_err(Into::into)
            },
            (Type::Reference(ReferenceType::new(vector_type.clone())), Type::Array(vector_type.clone())),
            &session,
            CompilationOptions::new(mesh.clone()).with_profile_guided_optimization(options),
        )
        .unwrap();
        let mutated_reference = ArrayReference::new(
            Array::from_host_buffer(
                &session,
                vector_type.clone(),
                mesh.clone(),
                None,
                values_to_bytes::<f32>(&[1.0, 2.0, 3.0, 4.0]),
            )
            .unwrap(),
        );
        for _ in 0..3 {
            let delta = Array::from_host_buffer(
                &session,
                vector_type.clone(),
                mesh.clone(),
                None,
                values_to_bytes::<f32>(&[2.0, 2.0, 2.0, 2.0]),
            )
            .unwrap();
            let _ = mutating
                .execute(
                    &session,
                    (Value::Reference(Reference::new(mutated_reference.clone(), session.clone())), Value::Array(delta)),
                )
                .unwrap();
        }
        assert_eq!(read_first_shard::<f32>(client, &mutated_reference.read().unwrap()), vec![7.0, 8.0, 9.0, 10.0]);
        assert_eq!(
            mutating.profile_guided_optimization(),
            Some((
                ProfileGuidedOptimizationPhase::Optimized { profiles_collected: 1, profile_attempts: 1 },
                ProfileGuidedOptimizationStatistics {
                    executions: 3,
                    baseline_executions: 2,
                    warmup_executions: 1,
                    profile_attempts: 1,
                    optimized_executions: 1,
                    recompilations: 1,
                    executable_replacements: 1,
                    ..ProfileGuidedOptimizationStatistics::default()
                },
            )),
        );
    }

    #[cfg(feature = "cuda-13")]
    #[test]
    #[ignore = "entry point of a process of a multi-process test"]
    fn test_profile_guided_function_execute_async_deferred_fill_cuda_process_helper() {
        run_as_cuda_rank(|runtime, client| {
            let rank = client.process_index().unwrap();
            let devices = client
                .devices()
                .unwrap()
                .iter()
                .map(|device| Device::from_pjrt(device).unwrap())
                .collect::<Vec<_>>();
            let session = Session::builder().client(client).distributed_runtime(runtime.clone()).build().unwrap();
            let manual_mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Manual).unwrap()]).unwrap();
            let mesh = DeviceMesh::new(manual_mesh.clone(), devices).unwrap();
            let sharded = Sharding::new(manual_mesh.clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
            let input_type = ArrayType::new_static(DataType::F32, [4]).with_sharding(sharded.clone()).unwrap();
            let compiled: CompiledFunction<ArrayType, ArrayType> = compile(
                |input| {
                    shard_map(
                        |shard| shard.parallel_reduce(ReductionKind::Sum, "x"),
                        input,
                        manual_mesh.clone(),
                        sharded.clone(),
                        sharded.clone(),
                        ShardMapOptions::new(),
                    )
                    .unwrap()
                },
                input_type.clone(),
                &session,
                CompilationOptions::new(mesh.clone()).with_profile_guided_optimization(
                    ProfileGuidedOptimizationOptions::new(1, 2)
                        .unwrap()
                        .with_agreement_timeout(Duration::from_secs(30)),
                ),
            )
            .unwrap();
            let executable = compiled.into_executable();
            // Initialize XLA GPU's NCCL communicator clique first, then verify non-blocking `execute_async` on 2-rank
            // CUDA: rank 1 passes an input carrying an unfulfilled producer `ExecutionFence` that is fulfilled only
            // after both ranks have returned from `execute_async` and exchanged post-return signals.
            let initial = Array::from_host_buffer(
                &session,
                input_type.clone(),
                mesh.clone(),
                None,
                values_to_bytes::<f32>(&[1.0, 2.0, 3.0, 4.0]),
            )
            .unwrap();
            assert_eq!(
                read_first_shard::<f32>(client, &executable.execute(&session, initial).unwrap()),
                vec![4.0, 6.0]
            );

            let rank0_returned = b"ryft/test/cuda-rank0-execute-async-returned";
            let rank1_returned = b"ryft/test/cuda-rank1-execute-async-returned";
            let timeout = Duration::from_secs(30);
            if rank == 0 {
                let ready = Array::from_host_buffer(
                    &session,
                    input_type.clone(),
                    mesh.clone(),
                    None,
                    values_to_bytes::<f32>(&[1.0, 2.0, 3.0, 4.0]),
                )
                .unwrap();
                let execution = executable.execute_async(&session, ready);
                runtime.key_value_store().put(rank0_returned, b"returned").unwrap();
                assert_eq!(runtime.key_value_store().get(rank1_returned, timeout).unwrap(), b"returned");
                let output = execution.r#await().unwrap();
                assert_eq!(read_first_shard::<f32>(client, &output), vec![4.0, 6.0]);
            } else {
                let (pending_event, pending_promise) = client.event(()).unwrap();
                let pending_input = Array::from_host_buffer(
                    &session,
                    input_type.clone(),
                    mesh.clone(),
                    None,
                    values_to_bytes::<f32>(&[1.0, 2.0, 3.0, 4.0]),
                )
                .unwrap()
                .with_execution_fence(ExecutionFence::new(vec![pending_event]));
                let execution = executable.execute_async(&session, pending_input);
                assert!(matches!(execution.is_ready(), Ok(false)));
                runtime.key_value_store().put(rank1_returned, b"returned").unwrap();
                assert_eq!(runtime.key_value_store().get(rank0_returned, timeout).unwrap(), b"returned");
                pending_promise.set(None).unwrap();
                let output = execution.r#await().unwrap();
                assert_eq!(read_first_shard::<f32>(client, &output), vec![4.0, 6.0]);
            }

            // Next synchronous call claims `ProfiledBaseline` on both ranks: rank 1 passes a failed producer
            // `ExecutionFence`, skipping profiler startup (`profile_attempts == 0` on rank 1) while still submitting
            // the NCCL `all-reduce` executable so rank 0 never hangs and rank 1 observes the producer error through the
            // output fence identically to `Baseline`.
            if rank == 0 {
                let ready = Array::from_host_buffer(
                    &session,
                    input_type.clone(),
                    mesh.clone(),
                    None,
                    values_to_bytes::<f32>(&[2.0, 4.0, 6.0, 8.0]),
                )
                .unwrap();
                let output = executable.execute(&session, ready).unwrap();
                assert_eq!(read_first_shard::<f32>(client, &output), vec![8.0, 12.0]);
            } else {
                let (failed_event, failed_promise) = client.event(()).unwrap();
                failed_promise.set(Some(PjrtError::internal("rank 1 failed producer fence"))).unwrap();
                let failed_input = Array::from_host_buffer(
                    &session,
                    input_type.clone(),
                    mesh.clone(),
                    None,
                    values_to_bytes::<f32>(&[2.0, 4.0, 6.0, 8.0]),
                )
                .unwrap()
                .with_execution_fence(ExecutionFence::new(vec![failed_event]));
                let failed_output = executable.execute(&session, failed_input).unwrap();
                assert!(matches!(
                    failed_output.block_until_ready(),
                    Err(Error::Pjrt(PjrtError::Internal { message, .. }))
                        if message.contains("rank 1 failed producer fence"),
                ));
                assert_eq!(executable.profile_guided_optimization().unwrap().1.profile_attempts(), 0);
            }

            // Subsequent synchronous calls on both ranks continue cleanly, converge on the runtime candidate once both
            // ranks have collected 1 profile, and execute `Optimized`.
            for _ in 0..3 {
                let ready = Array::from_host_buffer(
                    &session,
                    input_type.clone(),
                    mesh.clone(),
                    None,
                    values_to_bytes::<f32>(&[3.0, 5.0, 7.0, 9.0]),
                )
                .unwrap();
                let output = executable.execute(&session, ready).unwrap();
                assert_eq!(read_first_shard::<f32>(client, &output), vec![10.0, 14.0]);
            }
            assert!(matches!(
                executable.profile_guided_optimization().unwrap().0,
                ProfileGuidedOptimizationPhase::Optimized { .. },
            ));
        });
    }

    #[cfg(feature = "cuda-13")]
    #[test]
    #[ignore = "requires one CUDA GPU with NCCL multi-rank support and CUDA MPS"]
    fn test_profile_guided_function_execute_async_deferred_fill_on_two_cuda_processes() {
        run_cuda_rank_pair(
            "compilation::profiling::tests::test_profile_guided_function_execute_async_deferred_fill_cuda_process_helper",
        );
    }

    #[test]
    fn test_validate_profile_guided_client() {
        assert!(matches!(
            validate_profile_guided_client(cpu_client(1)),
            Err(Error::Compilation(CompilationError::InvalidOptions { reason }))
                if reason == "profile-guided optimization requires a CUDA or ROCm PJRT platform, but found `cpu`",
        ));

        #[cfg(feature = "cuda-13")]
        assert!(validate_profile_guided_client(cuda_client()).is_ok());
    }

    #[test]
    fn test_error_is_transient_recompilation_error() {
        // Failures of the runtime that can go away are transient, and a program that the compiler rejects is not.
        assert!(Error::Pjrt(PjrtError::unavailable("restarting")).is_transient_recompilation_error());
        assert!(Error::Pjrt(PjrtError::resource_exhausted("temporary")).is_transient_recompilation_error());
        assert!(!Error::Pjrt(PjrtError::invalid_argument("bad HLO")).is_transient_recompilation_error());

        // A cache that must share artifacts reports whether its exchange may still supply the artifact. Every other
        // core error is a failure of the compilation itself.
        let requirement = |message: &str, is_transient| {
            Error::from(ProgramError::custom(CompilationArtifactExchangeRequirementError {
                message: message.to_string(),
                is_transient,
            }))
        };
        assert!(requirement("timed out waiting for a compilation artifact", true).is_transient_recompilation_error());
        assert!(
            !requirement("received compilation artifact is incompatible", false).is_transient_recompilation_error()
        );
        assert!(
            !Error::from(ProgramError::InvalidArgument { message: "expected failure".to_string() })
                .is_transient_recompilation_error(),
        );
    }
}
