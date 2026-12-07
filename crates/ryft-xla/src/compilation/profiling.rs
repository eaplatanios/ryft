use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use ryft_core::{
    ArrayType, CompilationArtifactExchange, CompilationArtifactExchangeError, CompilationCacheDomain, Device,
    Parameterized, ParameterizedFamily, ProgramError,
};
use ryft_pjrt::Client;
use ryft_pjrt::extensions::profiler::FeedbackDirectedProfile as PjrtFeedbackDirectedProfile;
use ryft_pjrt::protos::{ProfileDeviceType, ProfileOptions};

use crate::compilation::CompilationError;
use crate::compilation::functions::ExecutableFunction;
use crate::compilation::options::FeedbackDirectedProfile;
use crate::compilation::programs::{CompiledProgram, LoweredProgram};
use crate::sessions::effects::validate_effect_dispatch;
use crate::{Array, Constant, Error, Session, Type, Value};

/// Namespace of the auxiliary disk cache entries that persist aggregated profiles.
const PROFILE_CACHE_NAMESPACE: &str = "xla-aggregated-profile-v1";

/// Prefix of the persistent keys under which aggregated profiles are stored in the disk cache and addressed in the
/// agreement among the processes of a program.
const PROFILE_KEY_PREFIX: &[u8] = b"RYFT-AGGREGATED-PROFILE\0";

/// Prefix of the artifact exchange keys of the records of the agreement among the processes of a program, which the
/// persistent keys of the profiles and the suffixes of the records follow.
const PROFILE_EXCHANGE_KEY_PREFIX: &[u8] = b"RYFT-AGGREGATED-PROFILE-EXCHANGE\0";

/// Default value for [`ProfileGuidedOptimizationOptions::agreement_timeout`].
const DEFAULT_AGREEMENT_TIMEOUT: Duration = Duration::from_secs(20 * 60);

/// Policy of the profiling and recompilation lifecycle of a [`ProfileGuidedFunction`],
/// of a [`CompiledFunction`](crate::CompiledFunction) whose options have a policy, or of every executable
/// specialization of a [`jit`](crate::jit) dispatcher whose options or session have a policy.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct ProfileGuidedOptimizationOptions {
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
    /// Creates a policy that collects `profile_count` successful profiles in at most `maximum_profile_attempts`
    /// profiling attempts, with an aggregation percentile of `90`, an agreement timeout of 20 minutes, and a profile
    /// version of `0`.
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
            profile_count,
            maximum_profile_attempts,
            aggregation_percentile: 90,
            agreement_timeout: DEFAULT_AGREEMENT_TIMEOUT,
            profile_version: 0,
        })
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
    pub fn with_agreement_timeout(mut self, timeout: Duration) -> Self {
        self.agreement_timeout = timeout;
        self
    }

    /// Sets the profile version forwarded in PJRT compilation options.
    #[inline]
    pub fn with_profile_version(mut self, version: i64) -> Self {
        self.profile_version = version;
        self
    }

    /// Returns the required number of successful profiles.
    #[inline]
    pub fn profile_count(&self) -> usize {
        self.profile_count
    }

    /// Returns the maximum number of profiling attempts, including failed ones.
    #[inline]
    pub fn maximum_profile_attempts(&self) -> usize {
        self.maximum_profile_attempts
    }

    /// Returns the OpenXLA aggregation percentile.
    #[inline]
    pub fn aggregation_percentile(&self) -> u8 {
        self.aggregation_percentile
    }

    /// Returns the maximum time that a process of a program that spans several processes waits for a record of another
    /// process in the agreement among them.
    #[inline]
    pub fn agreement_timeout(&self) -> Duration {
        self.agreement_timeout
    }

    /// Returns the XLA profile version forwarded at recompilation.
    #[inline]
    pub fn profile_version(&self) -> i64 {
        self.profile_version
    }
}

impl Default for ProfileGuidedOptimizationOptions {
    #[inline]
    fn default() -> Self {
        Self::new(3, 5).unwrap()
    }
}

/// Observable phase of a [`ProfileGuidedFunction`], of a [`CompiledFunction`](crate::CompiledFunction) whose options
/// have a policy, or of an executable specialization of a dispatcher that follows a policy. For a program whose mesh
/// spans several processes, every process collects its own profiles and reports its own counts.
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

/// Snapshot of the activity counters of a [`ProfileGuidedFunction`], of a
/// [`CompiledFunction`](crate::CompiledFunction) whose options have a policy, or of an executable specialization of a
/// dispatcher that follows a policy, which are read without taking a lock. For a program whose mesh spans several
/// processes, each process profiles and counts its own activity, and only the leader of the agreement among them
/// persists the merged profile.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct ProfileGuidedOptimizationStatistics {
    /// Total executions of the function or specialization through its lifecycle, including calls that executed nothing
    /// because the decision of the processes could not be read.
    executions: u64,

    /// Calls dispatched to the baseline, including calls that owned a profiling attempt.
    baseline_executions: u64,

    /// Profiling attempts that resolved, successfully or not. An attempt whose execution failed is released without
    /// resolving.
    profile_attempts: u64,

    /// Calls dispatched after an optimized executable was installed.
    optimized_executions: u64,

    /// Profiling attempts that failed to yield a usable OpenXLA profile.
    profiling_failures: u64,

    /// Compilations with an aggregated profile, which for a program that spans processes is the merged profile that
    /// the leader proposes. This is at most one.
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

    /// Returns the calls dispatched to the baseline, including calls that owned a profiling attempt.
    #[inline]
    pub fn baseline_executions(&self) -> u64 {
        self.baseline_executions
    }

    /// Returns the profiling attempts that resolved, successfully or not.
    #[inline]
    pub fn profile_attempts(&self) -> u64 {
        self.profile_attempts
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

/// Executable that profiles a bounded number of executions of its baseline at runtime and then recompiles once with
/// the aggregated profile, which mirrors JAX's automatic Profile-Guided Latency Estimator flow. This is created by
/// [`CompiledFunction::profile_guided`](crate::CompiledFunction::profile_guided). Clones share their state. A
/// [`CompiledFunction`](crate::CompiledFunction) whose options have a policy and every executable specialization of
/// a [`jit`](crate::jit) dispatcher whose options or session have a policy follow the same lifecycle without such a
/// handle.
///
/// At most one call at a time owns a profiling attempt, and only that call synchronizes its own baseline execution so
/// that the XProf trace is complete. Concurrent calls clone the currently active executable handle and execute without
/// holding any lock. The call that collects the last required profile recompiles inline before it returns.
/// Recompilation happens at most once and is terminal. It either installs one compatible executable or records a
/// permanent failure while continuing to serve the baseline.
///
/// When the mesh of the program includes devices of several processes, a call in which one process executes the
/// baseline and another executes the optimized executable can hang, because the profile can reorder the collectives
/// of the program. These processes therefore agree on one switch through an artifact exchange, which is that of the
/// compilation cache of the session when it has one, whatever its sharing policy, and otherwise one of the distributed
/// runtime of the session. They must call [`Self::execute`] the same number of times in the same order, as every
/// program with collectives across processes already requires. Every process profiles the same calls and aggregates its
/// own profiles into its contribution without compiling. Profiling in every process keeps the measurement conditions of
/// all processes equal, and the merged profile then reflects how every process observes each collective rather than how
/// one of them does. Every call from call `profile_count` onwards (counting from zero) is a checkpoint until the
/// processes decide. At a checkpoint, every other process publishes its contribution, and the lowest process, which is
/// the leader, collects them and proposes to keep the baseline while any process still needs profiles, to stop when a
/// contribution is missing or a process failed, or to switch to the executable compiled with the merge of all
/// contributions at the aggregation percentile. A leader that restored a persisted profile proposes it right away.
/// On a proposal to switch, every process compiles with the proposed profile and every other process votes, and the
/// leader decides to switch only when every process compiled successfully. So either all processes switch at the same
/// call or all keep executing the baseline. Every wait is bounded by
/// [`ProfileGuidedOptimizationOptions::agreement_timeout`], or by twice that timeout for a wait that includes a
/// collection by the leader, and a process that waited in vain stops. A process that may have voted to switch but
/// cannot read the decision executes nothing and returns an error, and its next call reads the decision again. The
/// leader persists the merged profile after the switch, and the other processes never use their own persisted profiles.
pub struct ProfileGuidedFunction<Input: Parameterized<ArrayType>, Output: Parameterized<ArrayType>>
where
    Input::Family: ParameterizedFamily<Type> + ParameterizedFamily<Constant>,
    Output::Family: ParameterizedFamily<Type> + ParameterizedFamily<Constant>,
{
    /// Executable whose compiled program carries [`Self::program`], so that executing it through its session follows
    /// the lifecycle of this function.
    function: ExecutableFunction<Input, Output>,

    /// Lifecycle of this function, which all of its clones share.
    program: ProfileGuidedProgram,
}

impl<Input: Parameterized<ArrayType>, Output: Parameterized<ArrayType>> ProfileGuidedFunction<Input, Output>
where
    Input::Family: ParameterizedFamily<Type> + ParameterizedFamily<Constant>,
    Output::Family: ParameterizedFamily<Type> + ParameterizedFamily<Constant>,
{
    /// Creates a function over `baseline`, the executable compiled from `lowered_program`, whose executions follow a
    /// new [`ProfileGuidedProgram`] with `options`. Refer to [`ProfileGuidedProgram::new`] for the persisted profile
    /// that it restores.
    ///
    /// # Errors
    ///
    /// Returns an error when `lowered_program` already carries a feedback-directed profile, when `baseline` already
    /// follows a lifecycle, when the platform of `session` is neither CUDA nor ROCm, when the client has no profiler
    /// extension, and the errors of [`ProfileGuidedProgram::new`].
    pub(crate) fn new(
        session: Session,
        baseline: ExecutableFunction<Input, Output>,
        lowered_program: LoweredProgram,
        options: ProfileGuidedOptimizationOptions,
    ) -> Result<Self, Error> {
        if lowered_program.has_feedback_directed_profile() {
            return Err(Error::Compilation(CompilationError::InvalidOptions {
                reason: "profile-guided optimization requires an unprofiled baseline".to_string(),
            }));
        }

        if baseline.compiled_program().profile_guidance().is_some() {
            return Err(Error::Compilation(CompilationError::InvalidOptions {
                reason: "the function already follows a profile-guided optimization lifecycle".to_string(),
            }));
        }

        validate_profile_guided_client(session.client())?;

        let compiled = baseline.compiled_program().clone();
        let program = ProfileGuidedProgram::new(session.clone(), Arc::new(compiled.clone()), lowered_program, options)?;
        let guided = Arc::new(compiled.with_profile_guidance(program.clone()));
        let function = session.replace_executable_program(&baseline, guided)?;

        Ok(Self { function, program })
    }

    /// Returns the immutable profiling and aggregation policy of this function.
    #[inline]
    pub fn options(&self) -> ProfileGuidedOptimizationOptions {
        self.program.options()
    }

    /// Returns a snapshot of the current [`ProfileGuidedOptimizationPhase`].
    #[inline]
    pub fn phase(&self) -> ProfileGuidedOptimizationPhase {
        self.program.phase()
    }

    /// Returns a snapshot of the [`ProfileGuidedOptimizationStatistics`], which takes no lock.
    #[inline]
    pub fn statistics(&self) -> ProfileGuidedOptimizationStatistics {
        self.program.statistics()
    }

    /// Returns the effective types of the flat public inputs, in argument order. They are those of the baseline
    /// executable, because every replacement preserves its input types, shardings, and layouts.
    #[inline]
    pub fn input_types(&self) -> &[ArrayType] {
        self.function.input_types()
    }

    /// Returns the effective types of the flat public outputs, in result order. They are those of the baseline
    /// executable, because every replacement preserves its output types and layouts. The optimized executable can
    /// place an output that lowering left open over auto mesh axes differently, which the output arrays of an
    /// execution report.
    #[inline]
    pub fn output_types(&self) -> &[ArrayType] {
        self.function.output_types()
    }

    /// Executes the active executable on `inputs`. When this call claims a profiling attempt, it executes the baseline
    /// under the profiler and, if it collects the last required profile, recompiles before returning. For a program
    /// whose mesh includes devices of several processes, a call that is a checkpoint first agrees with the other
    /// processes on the executable to execute.
    ///
    /// # Errors
    ///
    /// Returns the error of the execution. Also returns an error without executing anything when this process may have
    /// voted to switch to the optimized executable but cannot read the decision of the processes, in which case the
    /// next call reads it again. Profiling, aggregation, recompilation, and agreement failures are recorded in
    /// [`Self::phase`] and [`Self::statistics`] instead.
    #[inline]
    pub fn execute(&self, inputs: Input::To<Array>) -> Result<Output::To<Array>, Error>
    where
        Input::Family: ParameterizedFamily<Array> + ParameterizedFamily<Value>,
        Output::Family: ParameterizedFamily<Array> + ParameterizedFamily<Value>,
        Output::To<Array>:
            Parameterized<Array, Family = Output::Family, ParameterStructure = Output::ParameterStructure>,
    {
        self.function.execute(&self.program.state.session, inputs)
    }
}

impl<Input: Parameterized<ArrayType>, Output: Parameterized<ArrayType>> Clone for ProfileGuidedFunction<Input, Output>
where
    Input::Family: ParameterizedFamily<Type> + ParameterizedFamily<Constant>,
    Output::Family: ParameterizedFamily<Type> + ParameterizedFamily<Constant>,
{
    #[inline]
    fn clone(&self) -> Self {
        Self { function: self.function.clone(), program: self.program.clone() }
    }
}

/// Profiling and recompilation lifecycle of one compiled program over flat values, which does not depend on the
/// structures of the inputs and outputs of a function. It is the state behind a [`ProfileGuidedFunction`], behind
/// a [`CompiledFunction`](crate::CompiledFunction) whose options have a policy, and behind every executable
/// specialization that a [`jit`](crate::jit) dispatcher compiles with a policy (including one from
/// [`SessionBuilder::profile_guided_optimization`](crate::SessionBuilder::profile_guided_optimization)).
/// A [`CompiledProgram`] handle carries it. [`CompilationDomain::execute`](ryft_core::CompilationDomain::execute)
/// dispatches the active executable through the invoking [`Session`], while the session that created the lifecycle
/// owns its recompilation and cross-process agreement. The baseline and optimized programs carry no lifecycle
/// themselves. Clones share their state.
#[derive(Clone)]
pub(crate) struct ProfileGuidedProgram {
    /// State shared by all clones of this program.
    state: Arc<ProfileGuidedProgramState>,
}

impl ProfileGuidedProgram {
    /// Creates the lifecycle of `baseline`, the program compiled from `lowered_program`, and compiles an executable
    /// with a persisted profile right away when the disk cache holds one. A process that profiles on its own installs
    /// that executable, and the leader of an agreement among processes proposes it at its first checkpoint. The caller
    /// ensures that `lowered_program` carries no feedback-directed profile and that the client of `session` can
    /// profile.
    ///
    /// # Errors
    ///
    /// Returns an error when the mesh of `lowered_program` includes devices of several processes but neither the
    /// compilation cache of `session` has an artifact exchange covering those processes nor `session` has a
    /// distributed runtime, or when the persistent key of the profile cannot be computed.
    pub(crate) fn new(
        session: Session,
        baseline: Arc<CompiledProgram>,
        lowered_program: LoweredProgram,
        options: ProfileGuidedOptimizationOptions,
    ) -> Result<Self, Error> {
        let mut processes =
            lowered_program.invocation().mesh().devices().iter().map(Device::process_index).collect::<Vec<_>>();
        processes.sort_unstable();
        processes.dedup();
        let spans_processes = processes.len() > 1;
        let cache = session.compilation_cache();
        let cache_exchange = cache.artifact_exchange();

        // The cache exchange takes precedence for agreement regardless of its artifact sharing policy.
        let runtime_exchange = if spans_processes && cache_exchange.is_none() {
            session.distributed_runtime().map(|runtime| runtime.new_compilation_artifact_exchange())
        } else {
            None
        };
        if spans_processes
            && !cache_exchange
                .or(runtime_exchange.as_deref())
                .is_some_and(|exchange| is_valid_profile_guided_exchange(exchange, &processes))
        {
            return Err(Error::Compilation(CompilationError::InvalidOptions {
                reason: "profile-guided optimization of a program that spans processes requires an artifact exchange \
                         of those processes, either in the compilation cache of the session or through its distributed \
                         runtime"
                    .to_string(),
            }));
        }

        // The disk cache and cross-process agreement use the same key. Only options that determine the aggregated
        // profile are part of the key.
        let profile_key = if spans_processes || cache.disk_cache().is_some() {
            let baseline_key = lowered_program.persistent_compilation_key()?;
            let mut key = Vec::with_capacity(
                PROFILE_KEY_PREFIX.len() + 2 * size_of::<u64>() + baseline_key.len() + 1 + size_of::<i64>(),
            );
            key.extend_from_slice(PROFILE_KEY_PREFIX);
            key.extend_from_slice(&(baseline_key.len() as u64).to_le_bytes());
            key.extend_from_slice(baseline_key.as_slice());
            key.extend_from_slice(&(options.profile_count as u64).to_le_bytes());
            key.push(options.aggregation_percentile);
            key.extend_from_slice(&options.profile_version.to_le_bytes());
            Some(key)
        } else {
            None
        };

        let program = Self {
            state: Arc::new(ProfileGuidedProgramState {
                session,
                lifecycle: Mutex::new(ProfileGuidedOptimizationLifecycle::new(Arc::clone(&baseline))),
                baseline,
                lowered_program,
                options,
                profile_key,
                processes,
                runtime_exchange,
                checkpoint: Mutex::new(0),
                statistics: ProfileGuidedOptimizationStatisticsAccumulator::default(),
            }),
        };

        // A persisted profile replaces profiling, so it is looked up and compiled right away. The other processes of an
        // agreement among processes never look up their persisted profiles, because they compile with the profile that
        // the leader proposes.
        let state = &program.state;
        let statistics = &state.statistics;
        let follower = program.agreement().is_some_and(|agreement| !agreement.is_leader());

        if !follower
            && let Some(key) = state.profile_key.as_deref()
            && let Some(disk_cache) = state.session.compilation_cache().disk_cache()
        {
            let restored = match disk_cache.get_auxiliary(PROFILE_CACHE_NAMESPACE, key) {
                Ok(Some(profile)) => Some(
                    program
                        .compile_with_profile(&profile)
                        .map(|optimized| (profile, optimized))
                        .map_err(|error| error.to_string()),
                ),
                Ok(None) => None,
                Err(error) => Some(Err(error.to_string())),
            };

            match restored {
                Some(Ok((profile, optimized))) if spans_processes => {
                    // The leader of an agreement holds the executable as the candidate that it proposes at its first
                    // checkpoint.
                    program.lifecycle().candidate_compiled(profile, optimized);
                    statistics.profile_restoration_hits.fetch_add(1, Ordering::Relaxed);
                }
                Some(Ok((_, optimized))) => {
                    // A process that profiles on its own installs the executable.
                    program.lifecycle().profile_restored(optimized);
                    statistics.profile_restoration_hits.fetch_add(1, Ordering::Relaxed);
                    statistics.executable_replacements.fetch_add(1, Ordering::Relaxed);
                }
                Some(Err(reason)) => {
                    // A failed lookup or compilation is recorded and leaves the program profiling.
                    statistics.profile_restoration_failures.fetch_add(1, Ordering::Relaxed);
                    program.lifecycle().profile_restoration_failed(reason);
                }
                None => {
                    statistics.profile_restoration_misses.fetch_add(1, Ordering::Relaxed);
                }
            }
        }

        Ok(program)
    }

    /// Returns the immutable profiling and aggregation policy of this program.
    #[inline]
    pub(crate) fn options(&self) -> ProfileGuidedOptimizationOptions {
        self.state.options
    }

    /// Returns a snapshot of the current [`ProfileGuidedOptimizationPhase`].
    #[inline]
    pub(crate) fn phase(&self) -> ProfileGuidedOptimizationPhase {
        self.lifecycle().phase.clone()
    }

    /// Returns a snapshot of the [`ProfileGuidedOptimizationStatistics`], which takes no lock.
    #[inline]
    pub(crate) fn statistics(&self) -> ProfileGuidedOptimizationStatistics {
        self.state.statistics.snapshot()
    }

    /// Executes the active program through `session` and returns its public outputs. The flat `inputs` start with the
    /// captures, as [`CompilationDomain::execute`](ryft_core::CompilationDomain::execute) specifies. A call that
    /// claims a profiling attempt executes the baseline under the profiler and, if it collects the last required
    /// profile, recompiles before returning. For a program that spans several processes, a checkpoint first agrees
    /// with the other processes on which executable to run.
    ///
    /// # Errors
    ///
    /// Rejects reentrant dispatch from a managed callback and returns
    /// [`ExecutionError::ExecutableClientMismatch`](crate::ExecutionError::ExecutableClientMismatch) for a foreign
    /// client. Both checks precede any profiling or cross-process agreement. Execution errors propagate to
    /// the caller. A process that may have voted to switch but cannot read the decision returns an error before
    /// execution and retries the read on its next call. Profiling, aggregation, recompilation, and other agreement
    /// failures are recorded in [`Self::phase`] and [`Self::statistics`].
    pub(crate) fn execute(&self, session: &Session, inputs: Vec<Value>) -> Result<Vec<Value>, Error> {
        validate_effect_dispatch()?;
        session.validate_program_owner(&self.state.baseline)?;

        self.state.statistics.executions.fetch_add(1, Ordering::Relaxed);
        if self.state.processes.len() > 1 {
            self.checkpoint()?;
        }

        let (dispatch, executable) = self.lifecycle().claim_dispatch(self.state.options);
        match dispatch {
            ProfileGuidedProgramDispatch::ProfiledBaseline => {
                self.state.statistics.baseline_executions.fetch_add(1, Ordering::Relaxed);
                self.execute_with_profiling(session, &executable, inputs)
            }
            ProfileGuidedProgramDispatch::Baseline => {
                self.state.statistics.baseline_executions.fetch_add(1, Ordering::Relaxed);
                session.execute_stateless(&executable, inputs)
            }
            ProfileGuidedProgramDispatch::Optimized => {
                self.state.statistics.optimized_executions.fetch_add(1, Ordering::Relaxed);
                session.execute_stateless(&executable, inputs)
            }
        }
    }

    /// Locks and returns the [`ProfileGuidedOptimizationLifecycle`] of this program.
    fn lifecycle(&self) -> MutexGuard<'_, ProfileGuidedOptimizationLifecycle<Arc<CompiledProgram>>> {
        self.state.lifecycle.lock().expect("profile-guided lifecycle mutex should not be poisoned")
    }

    /// Claims the index of this call and, when the call is a checkpoint of the agreement among the processes of the
    /// program, takes part in it, so that the dispatch that the call claims next is the one that every process claims.
    /// The checkpoint mutex serializes concurrent calls until the processes decide, and the lifecycle mutex is held
    /// only to read and update the lifecycle.
    ///
    /// Every other process publishes its contribution first. The leader collects them unless it restored a persisted
    /// profile, publishes its proposal, and acts on the proposal that it reads back, because a proposal of another
    /// handle of the same program may precede it. Every other process acts on the proposal that it receives. No process
    /// switches without a commit decision, which only the leader publishes after it read a commit vote of every other
    /// process, so a process that has not voted to commit can stop on its own. It also publishes its stop as the
    /// decision, so that the others stop as well.
    ///
    /// # Errors
    ///
    /// Returns an error when this process may have voted to commit but cannot read the decision. The lifecycle then
    /// keeps the candidate, and the next call reads the decision again.
    fn checkpoint(&self) -> Result<(), Error> {
        if self.lifecycle().settled {
            return Ok(());
        }

        let Some(agreement) = self.agreement() else {
            return Ok(());
        };

        let mut next_call =
            self.state.checkpoint.lock().expect("profile-guided checkpoint mutex should not be poisoned");
        let call = *next_call;
        *next_call += 1;

        let (settled, undecided) = {
            let lifecycle = self.lifecycle();
            (lifecycle.settled, lifecycle.undecided)
        };

        if settled || call < self.state.options.profile_count {
            return Ok(());
        }

        let statistics = &self.state.statistics;
        let decision = if undecided {
            None
        } else {
            let suffix = format!("/proposal/{call}");
            let (restored, contribution, failure) = {
                let lifecycle = self.lifecycle();
                let failure = match &lifecycle.phase {
                    ProfileGuidedOptimizationPhase::Failed { reason, .. } => Some(reason.clone()),
                    _ => None,
                };
                (
                    lifecycle.candidate.as_ref().map(|(profile, _)| profile.clone()),
                    lifecycle.contribution.clone(),
                    failure,
                )
            };

            let proposal = if agreement.is_leader() {
                let proposal = match (restored, failure) {
                    (Some(profile), _) => ProfileGuidedOptimizationRecord::Candidate { profile },
                    (None, Some(reason)) => ProfileGuidedOptimizationRecord::Abort { reason },
                    (None, None) => agreement.collect_contributions(
                        call,
                        contribution.as_deref(),
                        self.state.options.aggregation_percentile,
                    ),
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

                let contributed = agreement
                    .publish(&format!("/profile/{call}/{}", agreement.exchange.process_index()), &contribution);
                match contributed {
                    Ok(_) => {
                        // A process that failed never votes, so the leader cannot commit, and it can stop right away.
                        if let ProfileGuidedOptimizationRecord::Abort { reason } = contribution {
                            if self.lifecycle().aborted(reason) {
                                statistics.recompilation_failures.fetch_add(1, Ordering::Relaxed);
                            }
                            return Ok(());
                        }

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

            let candidate = match proposal {
                Ok(ProfileGuidedOptimizationRecord::Continue) => return Ok(()),
                Ok(ProfileGuidedOptimizationRecord::Candidate { profile }) => Ok(profile),
                Ok(ProfileGuidedOptimizationRecord::Commit) => {
                    Err(format!("the proposal for call {call} is a commit, which only votes and decisions can be"))
                }
                Ok(ProfileGuidedOptimizationRecord::Abort { reason }) => {
                    if self.lifecycle().aborted(reason) {
                        statistics.recompilation_failures.fetch_add(1, Ordering::Relaxed);
                    }
                    return Ok(());
                }
                Err(reason) => Err(reason),
            };

            let profile = match candidate {
                Ok(profile) => profile,
                Err(mut reason) => {
                    let decision = ProfileGuidedOptimizationRecord::Abort { reason: reason.clone() };
                    if let Err(error) = agreement.publish("/decision", &decision) {
                        reason.push_str(&format!("; notifying the other processes also failed: {error}"));
                    }
                    if self.lifecycle().aborted(reason) {
                        statistics.recompilation_failures.fetch_add(1, Ordering::Relaxed);
                    }
                    return Ok(());
                }
            };

            // A leader that restored a persisted profile reuses its executable when the proposal carries that profile.
            let own = self.lifecycle().candidate_proposed(&profile);
            let compiled = match own {
                Some(optimized) => Ok(optimized),
                None => {
                    statistics.recompilations.fetch_add(1, Ordering::Relaxed);
                    self.compile_with_profile(&profile)
                        .map_err(|error| format!("compiling the proposed candidate failed: {error}"))
                }
            };

            let decision = if agreement.is_leader() {
                Some(compiled.as_ref().map(|_| ()).map_err(Clone::clone).and_then(|()| agreement.collect_votes()))
            } else {
                let vote = match &compiled {
                    Ok(_) => ProfileGuidedOptimizationRecord::Commit,
                    Err(reason) => ProfileGuidedOptimizationRecord::Abort { reason: reason.clone() },
                };

                let suffix = format!("/vote/{}", agreement.exchange.process_index());

                let failure = match (agreement.publish(&suffix, &vote), &compiled) {
                    (Ok(ProfileGuidedOptimizationRecord::Abort { reason }), _) => Some(reason),
                    (Ok(ProfileGuidedOptimizationRecord::Commit), _) => None,
                    (Ok(_), _) => Some(format!(
                        "the vote of process {} is neither a commit nor an abort",
                        agreement.exchange.process_index(),
                    )),
                    (Err(_), Err(reason)) => Some(reason.clone()),
                    (Err(_), Ok(_)) => {
                        // A vote that was published but not read back may have been a commit vote.
                        None
                    }
                };

                if let Some(reason) = failure {
                    if self.lifecycle().aborted(reason) {
                        statistics.recompilation_failures.fetch_add(1, Ordering::Relaxed);
                    }
                    return Ok(());
                }

                None
            };

            self.lifecycle().decision_pending(compiled.ok().map(|optimized| (profile, optimized)));

            decision
        };

        match agreement.decide(decision)? {
            Ok(()) => {
                let committed = self.lifecycle().committed();
                match committed {
                    Some(profile) => {
                        statistics.executable_replacements.fetch_add(1, Ordering::Relaxed);
                        if agreement.is_leader() {
                            self.persist_profile(&profile);
                        }
                    }
                    None => {
                        statistics.recompilation_failures.fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
            Err(reason) => {
                if self.lifecycle().aborted(reason) {
                    statistics.recompilation_failures.fetch_add(1, Ordering::Relaxed);
                }
            }
        }

        Ok(())
    }

    /// Executes the baseline `executable` through `session` under the profiler and records the resulting profile. The
    /// call that collects the last required profile aggregates the profiles. A process that profiles on its own then
    /// compiles and installs the optimized executable. A process in a cross-process agreement holds the aggregated
    /// profile as its contribution. A profiler that cannot be created or started fails the attempt, and the call then
    /// executes without it. A failed execution releases the attempt without counting it, unless stopping the profiler
    /// fails as well.
    fn execute_with_profiling(
        &self,
        session: &Session,
        executable: &CompiledProgram,
        inputs: Vec<Value>,
    ) -> Result<Vec<Value>, Error> {
        let profile_options = ProfileOptions {
            version: 1,
            device_type: ProfileDeviceType::Gpu as i32,
            host_tracing_level: 0,
            device_tracing_level: 1,
            python_tracing_level: 0,
            enable_hlo_proto: true,
            raise_error_on_start_failure: true,
            ..ProfileOptions::default()
        };

        let profiler = match session.client().profiler(&profile_options) {
            Ok(profiler) => profiler,
            Err(error) => {
                self.record_profiling_failure(error.to_string());
                return session.execute_stateless(executable, inputs);
            }
        };

        if let Err(error) = profiler.start() {
            self.record_profiling_failure(error.to_string());
            return session.execute_stateless(executable, inputs);
        }

        let outputs = session
            .execute_stateless_async(executable, inputs)
            .and_then(|execution| execution.block_until_ready().map_err(Error::from));

        let outputs = match outputs {
            Ok(outputs) => outputs,
            Err(error) => {
                match profiler.stop() {
                    Ok(()) => self.lifecycle().release_profiling_attempt(),
                    Err(stop_error) => {
                        self.record_profiling_failure(format!("{error}; profiler stop also failed: {stop_error}"));
                    }
                }
                return Err(error);
            }
        };

        let profile = profiler
            .stop()
            .and_then(|()| profiler.results())
            .and_then(|results| PjrtFeedbackDirectedProfile::from_x_space(&results))
            .map_err(|error| error.to_string())
            .and_then(|profile| {
                if profile.bytes().is_empty() {
                    Err("profiler trace contains no instruction costs".to_string())
                } else {
                    Ok(profile)
                }
            });

        let statistics = &self.state.statistics;
        let profiles = match profile {
            Ok(profile) => {
                statistics.profile_attempts.fetch_add(1, Ordering::Relaxed);
                self.lifecycle().profiling_succeeded(profile, self.state.options)
            }
            Err(reason) => {
                self.record_profiling_failure(reason);
                None
            }
        };

        // The call that collects the last required profile aggregates all of them. A failed aggregation or compilation
        // stops profiling permanently.
        let Some(profiles) = profiles else {
            return Ok(outputs);
        };

        let aggregated =
            PjrtFeedbackDirectedProfile::aggregated(profiles.as_slice(), self.state.options.aggregation_percentile)
                .map(|profile| profile.bytes().to_vec())
                .map_err(|error| error.to_string());

        if self.state.processes.len() > 1 {
            // A process of an agreement among processes holds the aggregated profile as its contribution, and compiles
            // only with the profile that the leader proposes.
            match aggregated {
                Ok(profile) => self.lifecycle().contribution_aggregated(profile),
                Err(reason) => {
                    statistics.recompilation_failures.fetch_add(1, Ordering::Relaxed);
                    self.lifecycle().compilation_failed(reason);
                }
            }
        } else {
            // A process that profiles on its own compiles with the aggregated profile, installs the optimized
            // executable, and persists the profile.
            let compiled = aggregated.and_then(|profile| {
                statistics.recompilations.fetch_add(1, Ordering::Relaxed);
                match self.compile_with_profile(&profile) {
                    Ok(optimized) => Ok((optimized, profile)),
                    Err(error) => Err(error.to_string()),
                }
            });

            match compiled {
                Ok((optimized, profile)) => {
                    self.lifecycle().compilation_succeeded(optimized);
                    statistics.executable_replacements.fetch_add(1, Ordering::Relaxed);
                    self.persist_profile(&profile);
                }
                Err(reason) => {
                    statistics.recompilation_failures.fetch_add(1, Ordering::Relaxed);
                    self.lifecycle().compilation_failed(reason);
                }
            }
        }

        Ok(outputs)
    }

    /// Records one failed profiling attempt.
    fn record_profiling_failure(&self, reason: String) {
        self.state.statistics.profile_attempts.fetch_add(1, Ordering::Relaxed);
        self.state.statistics.profiling_failures.fetch_add(1, Ordering::Relaxed);
        self.lifecycle().profiling_failed(reason, self.state.options);
    }

    /// Compiles the baseline lowering with the aggregated `profile` attached and validates the result as a replacement
    /// of the baseline executable.
    fn compile_with_profile(&self, profile: &[u8]) -> Result<Arc<CompiledProgram>, Error> {
        if profile.is_empty() {
            return Err(Error::Compilation(CompilationError::InvalidOptions {
                reason: "feedback-directed optimization profile cannot be empty".to_string(),
            }));
        }

        let profile = FeedbackDirectedProfile::new(profile).with_version(self.state.options.profile_version);
        let lowered_program = self.state.lowered_program.clone().with_feedback_directed_profile(profile);
        let session = &self.state.session;
        let program = session.compilation_cache().compile(session, &lowered_program)?;

        // A program from the cache may have been compiled, or persisted and restored, for another lowering with the
        // same key and profile. Its persisted form records the committed outputs of that lowering, which can differ
        // from those that this lowering requests, and its boundary types have the dimension variable identities of
        // that lowering, so it takes both from this lowering, as `CompilationDomain::compile` does for every request.
        let program = CompiledProgram::rebound_to(program, &lowered_program);

        session.validate_program_replacement(&self.state.baseline, &program)?;

        Ok(program)
    }

    /// Persists the aggregated `profile` in the disk cache, counting rather than propagating failures.
    fn persist_profile(&self, profile: &[u8]) {
        let Some(key) = self.state.profile_key.as_deref() else {
            return;
        };

        let Some(disk_cache) = self.state.session.compilation_cache().disk_cache() else {
            return;
        };

        match disk_cache.put_auxiliary(PROFILE_CACHE_NAMESPACE, key, profile) {
            Ok(()) => {
                self.state.statistics.persisted_profiles.fetch_add(1, Ordering::Relaxed);
            }
            Err(_) => {
                self.state.statistics.profile_persistence_failures.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    /// Returns the agreement among the processes of the program through the artifact exchange of the compilation cache
    /// of the session or, when the cache has none, through that of the distributed runtime of the session. Returns
    /// [`None`] when the program has devices of a single process, which [`Self::new`] ensures for every program
    /// without an exchange covering its processes.
    fn agreement(&self) -> Option<ProfileGuidedOptimizationAgreement<'_>> {
        if self.state.processes.len() < 2 {
            return None;
        }
        let session = &self.state.session;
        let exchange = session
            .compilation_cache()
            .artifact_exchange()
            .or(self.state.runtime_exchange.as_deref())
            .filter(|exchange| is_valid_profile_guided_exchange(*exchange, &self.state.processes))?;
        Some(ProfileGuidedOptimizationAgreement::new(
            exchange,
            self.state.options.agreement_timeout,
            self.state.profile_key.as_deref()?,
            session.artifact_exchange_leader(&self.state.lowered_program),
            &self.state.processes,
        ))
    }
}

/// State shared by the clones of a [`ProfileGuidedProgram`]. Its single `lifecycle` mutex guards the phase, the
/// collected profiles, the candidate, and the active executable together, and it is never held while an executable
/// executes or compiles or while the artifact exchange is used. A call claims its dispatch and clones the active
/// executable handle under one hold of the mutex, and the single caller that owns recompilation, restoration, or a
/// decision of the processes installs the optimized executable and advances the phase under one hold as well. A call
/// therefore always executes the executable that its dispatch names. The `checkpoint` mutex is held for the whole
/// checkpoint of a call, including exchange waits and compilation, but never while an executable executes.
struct ProfileGuidedProgramState {
    /// [`Session`] that owns recompilation and cross-process agreement. An explicit [`ProfileGuidedFunction`] also
    /// executes through this session.
    session: Session,

    /// Unprofiled baseline executable, which also defines the invocation contract of every replacement.
    baseline: Arc<CompiledProgram>,

    /// Lowering of the baseline, which recompilation reuses with a feedback-directed profile attached.
    lowered_program: LoweredProgram,

    /// Profiling and aggregation policy.
    options: ProfileGuidedOptimizationOptions,

    /// Key of the persisted aggregated profile, which also addresses the records of the agreement among processes in
    /// the artifact exchange, or [`None`] when profiles are neither persisted nor agreed on.
    profile_key: Option<Vec<u8>>,

    /// Sorted indices of the processes that own devices of the mesh of the program. More than one process makes them
    /// agree on the switch to the optimized executable.
    processes: Vec<usize>,

    /// Artifact exchange of the distributed runtime of the session, which carries the records of the agreement among
    /// processes when the compilation cache of the session has no artifact exchange, and [`None`] otherwise.
    runtime_exchange: Option<Arc<dyn CompilationArtifactExchange>>,

    /// Index of the next call for the agreement among processes, whose mutex serializes the checkpoints of concurrent
    /// calls until the processes decide.
    checkpoint: Mutex<usize>,

    /// Phase, collected profiles, candidate, and active executable.
    lifecycle: Mutex<ProfileGuidedOptimizationLifecycle<Arc<CompiledProgram>>>,

    /// Activity counters behind [`ProfileGuidedOptimizationStatistics`].
    statistics: ProfileGuidedOptimizationStatisticsAccumulator,
}

/// Counters behind [`ProfileGuidedOptimizationStatistics`], updated with relaxed atomic operations so that recording
/// activity never takes a lock.
#[derive(Default)]
struct ProfileGuidedOptimizationStatisticsAccumulator {
    /// Counter of [`ProfileGuidedOptimizationStatistics::executions`].
    executions: AtomicU64,

    /// Counter of [`ProfileGuidedOptimizationStatistics::baseline_executions`].
    baseline_executions: AtomicU64,

    /// Counter of [`ProfileGuidedOptimizationStatistics::profile_attempts`].
    profile_attempts: AtomicU64,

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
            profile_attempts: self.profile_attempts.load(Ordering::Relaxed),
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

/// Executable that one call of a [`ProfileGuidedProgram`] is dispatched to.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum ProfileGuidedProgramDispatch {
    /// The baseline executable, executed under the profiler because this call owns a profiling attempt.
    ProfiledBaseline,

    /// The baseline executable, executed without profiling.
    Baseline,

    /// The optimized executable.
    Optimized,
}

/// Lifecycle of a [`ProfileGuidedProgram`], which is its phase together with the profiles collected so far, the
/// executable that calls are dispatched to, and the contribution, candidate, and progress of the agreement among
/// processes. `Executable` is `Arc<CompiledProgram>` in production, and the parameter keeps the lifecycle testable
/// without a compiled program.
struct ProfileGuidedOptimizationLifecycle<Executable> {
    /// Observable phase.
    phase: ProfileGuidedOptimizationPhase,

    /// Successful profiles collected while profiling, which are handed to recompilation
    /// or cleared once profiling stops.
    profiles: Vec<PjrtFeedbackDirectedProfile>,

    /// Executable that calls are dispatched to, which is the baseline until an optimized executable is installed.
    active: Executable,

    /// Aggregated profile that this process contributes to an agreement among processes once it collected the
    /// required profiles, which it holds until a proposal of a candidate or the end of the agreement.
    contribution: Option<Vec<u8>>,

    /// Optimized executable of an agreement among processes together with the profile that it was compiled with.
    /// A leader that restored a persisted profile holds that candidate until it proposes it, and every process holds
    /// the candidate that it compiled for a proposal until the processes decide.
    candidate: Option<(Vec<u8>, Executable)>,

    /// Whether this process may have voted to commit to its candidate and must read the decision of the processes
    /// before it executes anything.
    undecided: bool,

    /// Whether the processes settled the agreement, after which calls are no longer checkpoints.
    settled: bool,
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
            profiles: Vec::new(),
            active: baseline,
            contribution: None,
            candidate: None,
            undecided: false,
            settled: false,
        }
    }

    /// Selects the dispatch of one call and returns it together with the active executable. A call claims a profiling
    /// attempt, which it then owns, only while no other attempt is in flight and the attempt budget of `options` is
    /// not exhausted. Attempts are counted when they resolve, and at most one is in flight, so the budget check is
    /// exact.
    fn claim_dispatch(
        &mut self,
        options: ProfileGuidedOptimizationOptions,
    ) -> (ProfileGuidedProgramDispatch, Executable) {
        let dispatch = match &mut self.phase {
            ProfileGuidedOptimizationPhase::Profiling { profile_attempts, profile_in_flight, .. }
                if !*profile_in_flight && *profile_attempts < options.maximum_profile_attempts =>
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

    /// Releases the in-flight profiling attempt without counting it, because its execution failed for a reason that
    /// says nothing about profiling.
    fn release_profiling_attempt(&mut self) {
        if let ProfileGuidedOptimizationPhase::Profiling { profile_in_flight, .. } = &mut self.phase {
            *profile_in_flight = false;
        }
    }

    /// Records a successful profile of the in-flight attempt. Returns all collected profiles, and enters the compiling
    /// phase, once `options` require no more profiles. Fails permanently when the attempt budget is exhausted before
    /// enough profiles were collected.
    fn profiling_succeeded(
        &mut self,
        profile: PjrtFeedbackDirectedProfile,
        options: ProfileGuidedOptimizationOptions,
    ) -> Option<Vec<PjrtFeedbackDirectedProfile>> {
        let ProfileGuidedOptimizationPhase::Profiling { profile_attempts, .. } = self.phase else {
            return None;
        };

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

    /// Records a failed profiling attempt, which stops profiling permanently once the attempt budget of `options` is
    /// exhausted.
    fn profiling_failed(&mut self, reason: String, options: ProfileGuidedOptimizationOptions) {
        let ProfileGuidedOptimizationPhase::Profiling { profile_attempts, .. } = self.phase else {
            return;
        };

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

    /// Records that aggregation or recompilation failed, which stops recompilation permanently.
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

    /// Holds `optimized`, which was compiled with the persisted `profile`, as the candidate that the leader of an
    /// agreement among processes proposes at its next checkpoint, and stays in the compiling phase until the processes
    /// decide. Does nothing once they settled.
    fn candidate_compiled(&mut self, profile: Vec<u8>, optimized: Executable) {
        if self.settled {
            return;
        }

        let (profiles_collected, profile_attempts) = self.phase.counts();

        self.phase = ProfileGuidedOptimizationPhase::Compiling { profiles_collected, profile_attempts };
        self.profiles.clear();
        self.candidate = Some((profile, optimized));
    }

    /// Holds the aggregated `profile` of this process as its contribution to an agreement among processes, while it
    /// stays in the compiling phase that collecting the last required profile entered. Does nothing once the processes
    /// settled or when this process is not compiling.
    fn contribution_aggregated(&mut self, profile: Vec<u8>) {
        if !self.settled && matches!(self.phase, ProfileGuidedOptimizationPhase::Compiling { .. }) {
            self.contribution = Some(profile);
        }
    }

    /// Enters the compiling phase for a proposal of the candidate compiled with `profile`, which ends profiling and
    /// drops the contribution of this process. Returns the executable of the restored candidate of this process when
    /// it was compiled with `profile`, so that the process need not compile it again, and drops any other candidate.
    fn candidate_proposed(&mut self, profile: &[u8]) -> Option<Executable> {
        let (profiles_collected, profile_attempts) = self.phase.counts();
        self.phase = ProfileGuidedOptimizationPhase::Compiling { profiles_collected, profile_attempts };
        self.profiles.clear();
        self.contribution = None;
        self.candidate.take().filter(|(own, _)| own == profile).map(|(_, optimized)| optimized)
    }

    /// Holds the `candidate` that this process compiled for a proposal, or none when compilation failed, while this
    /// process may have voted to commit and must read the decision of the processes before it executes anything.
    fn decision_pending(&mut self, candidate: Option<(Vec<u8>, Executable)>) {
        self.candidate = candidate;
        self.undecided = true;
    }

    /// Installs the candidate that the processes committed to and settles the agreement. Returns the profile of the
    /// candidate, or [`None`] after failing permanently when this process holds no candidate, which only happens when
    /// it could not compile the candidate that another handle of the same program committed to.
    fn committed(&mut self) -> Option<Vec<u8>> {
        let (profiles_collected, profile_attempts) = self.phase.counts();

        self.profiles.clear();
        self.contribution = None;
        self.undecided = false;
        self.settled = true;

        let Some((profile, optimized)) = self.candidate.take() else {
            self.phase = ProfileGuidedOptimizationPhase::Failed {
                profiles_collected,
                profile_attempts,
                reason: "the processes committed to a candidate that this process could not compile".to_string(),
            };
            return None;
        };

        self.phase = ProfileGuidedOptimizationPhase::Optimized { profiles_collected, profile_attempts };
        self.active = optimized;

        Some(profile)
    }

    /// Settles the agreement as aborted for `reason`, after which the baseline stays active. Returns whether this
    /// entered the failed phase, which a process that already failed keeps together with its own reason.
    fn aborted(&mut self, reason: String) -> bool {
        self.profiles.clear();
        self.contribution = None;
        self.candidate = None;
        self.undecided = false;
        self.settled = true;

        if matches!(self.phase, ProfileGuidedOptimizationPhase::Failed { .. }) {
            return false;
        }

        let (profiles_collected, profile_attempts) = self.phase.counts();

        self.phase = ProfileGuidedOptimizationPhase::Failed { profiles_collected, profile_attempts, reason };

        true
    }
}

/// Record of the agreement among the processes of a program, which the artifact exchange holds as one tag byte
/// followed by the payload of the record (i.e., the profile of a candidate or the UTF-8 reason of an abort). The
/// same records serve as proposals, votes, and decisions.
#[derive(Clone, Debug, PartialEq, Eq)]
enum ProfileGuidedOptimizationRecord {
    /// Proposal to keep executing the baseline for the call of the proposal.
    Continue,

    /// Proposal to switch to the executable compiled with `profile`.
    Candidate { profile: Vec<u8> },

    /// Vote or decision to switch to the proposed candidate.
    Commit,

    /// Proposal, vote, or decision to stop permanently and keep executing the baseline, for `reason`.
    Abort { reason: String },
}

impl ProfileGuidedOptimizationRecord {
    /// Decodes a record from `bytes`.
    ///
    /// # Errors
    ///
    /// Returns [`CompilationArtifactExchangeError::Incompatible`] when `bytes` do not encode a record.
    fn from_bytes(bytes: &[u8]) -> Result<Self, CompilationArtifactExchangeError> {
        match bytes {
            [0] => Some(Self::Continue),
            [1, profile @ ..] => Some(Self::Candidate { profile: profile.to_vec() }),
            [2] => Some(Self::Commit),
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
            Self::Abort { reason } => [&[3], reason.as_bytes()].concat(),
        }
    }
}

/// Agreement among the processes of a program whose mesh includes devices of several processes on whether and at which
/// call they switch from the baseline to an executable compiled with one profile. It addresses its records in the
/// artifact exchange by [`PROFILE_EXCHANGE_KEY_PREFIX`], the persistent key of the profile, and a suffix, which is
/// `/profile/` followed by the index of the call, `/`, and the index of the process for the contributions of the other
/// processes, `/proposal/` followed by the index of the call for the proposals of the leader, `/vote/` followed by the
/// index of the process for the votes of the other processes, and `/decision` for the decision. The first record
/// published for a key is authoritative, so a process reads every record that it publishes back and acts on what it
/// reads. This is also how a second handle of the same program converges to the outcome of the first one, whose records
/// outlive it. JAX shares one profile in the same way, which the process that owns the lowest device publishes.
struct ProfileGuidedOptimizationAgreement<'o> {
    /// Artifact exchange through which the processes share the records.
    exchange: &'o dyn CompilationArtifactExchange,

    /// Prefix of the keys of the records, which is [`PROFILE_EXCHANGE_KEY_PREFIX`] followed by the persistent key of
    /// the profile.
    key: Vec<u8>,

    /// Index of the process that collects contributions, proposes, and decides, which is the lowest process of the
    /// mesh and the exchange leader of the baseline program.
    leader: usize,

    /// Indices of the other processes of the mesh, which contribute profiles and vote.
    followers: Vec<usize>,

    /// Maximum time of every wait, which is [`ProfileGuidedOptimizationOptions::agreement_timeout`].
    timeout: Duration,
}

impl<'o> ProfileGuidedOptimizationAgreement<'o> {
    /// Creates the agreement among `processes` on the profile whose persistent key is `profile_key`, which `leader`
    /// leads, through `exchange`, waiting at most `timeout` for each record.
    fn new(
        exchange: &'o dyn CompilationArtifactExchange,
        timeout: Duration,
        profile_key: &[u8],
        leader: usize,
        processes: &[usize],
    ) -> Self {
        let key = [PROFILE_EXCHANGE_KEY_PREFIX, profile_key].concat();
        let followers = processes.iter().copied().filter(|process| *process != leader).collect();
        Self { exchange, key, leader, followers, timeout }
    }

    /// Returns whether this process leads the agreement.
    fn is_leader(&self) -> bool {
        self.exchange.process_index() == self.leader
    }

    /// Publishes `record` under the key with `suffix` and returns the record that the exchange holds for that key
    /// afterwards, which is an earlier record when one exists.
    fn publish(
        &self,
        suffix: &str,
        record: &ProfileGuidedOptimizationRecord,
    ) -> Result<ProfileGuidedOptimizationRecord, CompilationArtifactExchangeError> {
        let key = [self.key.as_slice(), suffix.as_bytes()].concat();
        self.exchange.publish(&key, &record.to_bytes())?;
        match self.exchange.receive(&key, self.timeout)? {
            Some(record) => ProfileGuidedOptimizationRecord::from_bytes(&record),
            None => Err(CompilationArtifactExchangeError::TimedOut),
        }
    }

    /// Waits up to `timeout` for the record under the key with `suffix`, returning [`None`] when none arrives in time.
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

    /// Collects the contribution of every follower for `call`, all within one timeout, and returns the proposal of
    /// the leader whose own contribution is `own`, which is [`None`] while it still needs profiles. The proposal is
    /// an abort when a contribution is missing, cannot be read, or is an abort, and otherwise a continuation while any
    /// process, the leader included, still needs profiles. Once every process contributed a profile, the proposal is
    /// the candidate whose profile merges all contributions at `percentile`, or an abort when they cannot be merged.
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
                Ok(Some(ProfileGuidedOptimizationRecord::Candidate { profile })) => {
                    if let Some(profiles) = &mut profiles {
                        profiles.push(PjrtFeedbackDirectedProfile::from_bytes(profile));
                    }
                }
                Ok(Some(ProfileGuidedOptimizationRecord::Continue)) => profiles = None,
                Ok(Some(ProfileGuidedOptimizationRecord::Abort { reason })) => {
                    return ProfileGuidedOptimizationRecord::Abort {
                        reason: format!("process {follower} stopped: {reason}"),
                    };
                }
                Ok(Some(ProfileGuidedOptimizationRecord::Commit)) => {
                    return ProfileGuidedOptimizationRecord::Abort {
                        reason: format!("the profile of process {follower} for call {call} is a commit"),
                    };
                }
                Ok(None) => {
                    return ProfileGuidedOptimizationRecord::Abort {
                        reason: format!(
                            "process {follower} published no profile for call {call} within {:?}",
                            self.timeout,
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

    /// Waits for the vote of every follower, all within one timeout, as the leader does after it proposed a candidate.
    /// Returns the reason to abort when a follower voted to abort, published no vote in time, or published a vote that
    /// cannot be read.
    fn collect_votes(&self) -> Result<(), String> {
        let start = Instant::now();
        for follower in &self.followers {
            let timeout = self.timeout.saturating_sub(start.elapsed());
            match self.receive(&format!("/vote/{follower}"), timeout) {
                Ok(Some(ProfileGuidedOptimizationRecord::Commit)) => {}
                Ok(Some(ProfileGuidedOptimizationRecord::Abort { reason })) => {
                    return Err(format!("process {follower} voted to abort: {reason}"));
                }
                Ok(Some(
                    ProfileGuidedOptimizationRecord::Continue | ProfileGuidedOptimizationRecord::Candidate { .. },
                )) => {
                    return Err(format!("the vote of process {follower} is neither a commit nor an abort"));
                }
                Ok(None) => return Err(format!("process {} published no vote within {:?}", follower, self.timeout)),
                Err(error) => return Err(format!("receiving the vote of process {follower} failed: {error}")),
            }
        }
        Ok(())
    }

    /// Returns the decision of the processes, which is `Ok(())` to commit and the reason to abort otherwise. The
    /// leader passes its own `decision`, which it publishes and reads back. Another process passes [`None`] and waits
    /// for the decision for twice the timeout, because the leader may spend one timeout collecting votes first. When
    /// none arrives in time, it publishes an abort as the decision and reads the decision back, because the leader
    /// cannot commit after that.
    ///
    /// # Errors
    ///
    /// Returns an error when the decision cannot be read, in which case a process that may have voted to commit must
    /// execute nothing and try again.
    fn decide(&self, decision: Option<Result<(), String>>) -> Result<Result<(), String>, Error> {
        let timeout = self.timeout.saturating_mul(2);
        let decided = match decision {
            Some(Ok(())) => self.publish("/decision", &ProfileGuidedOptimizationRecord::Commit),
            Some(Err(reason)) => self.publish("/decision", &ProfileGuidedOptimizationRecord::Abort { reason }),
            None => match self.receive("/decision", timeout) {
                Ok(Some(decision)) => Ok(decision),
                Ok(None) => {
                    let reason = format!("process {} published no decision within {:?}", self.leader, timeout);
                    self.publish("/decision", &ProfileGuidedOptimizationRecord::Abort { reason })
                }
                Err(error) => {
                    let reason = format!("receiving the decision failed: {error}");
                    self.publish("/decision", &ProfileGuidedOptimizationRecord::Abort { reason })
                }
            },
        };

        let decided = decided.and_then(|decision| match decision {
            ProfileGuidedOptimizationRecord::Commit => Ok(Ok(())),
            ProfileGuidedOptimizationRecord::Abort { reason } => Ok(Err(reason)),
            ProfileGuidedOptimizationRecord::Continue | ProfileGuidedOptimizationRecord::Candidate { .. } => {
                Err(CompilationArtifactExchangeError::Incompatible {
                    message: "the decision is neither a commit nor an abort".to_string(),
                })
            }
        });

        decided.map_err(|error| {
            ProgramError::InvalidArgument {
                message: format!(
                    "profile-guided optimization executed nothing, because this process cannot read the decision of \
                     the processes of the program: {error}",
                ),
            }
            .into()
        })
    }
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

/// Returns whether `exchange` covers every process in the sorted `processes` of a multi-process mesh as well as its
/// own process index.
fn is_valid_profile_guided_exchange(exchange: &dyn CompilationArtifactExchange, processes: &[usize]) -> bool {
    let process_count = exchange.process_count();
    process_count > 1
        && exchange.process_index() < process_count
        && processes.last().is_none_or(|&process| process < process_count)
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::Condvar;
    use std::{fs, thread};

    use pretty_assertions::assert_eq;

    use ryft_core::{CompilationArtifactExchangePolicy, CompilationCache, DeviceMesh, DiskCache, Sin};
    use ryft_pjrt::{ClientOptions, CpuClientOptions, KeyValueStore, load_cpu_plugin};

    #[cfg(feature = "cuda-13")]
    use ryft_core::{
        DataType, Dot, DotDimensionNumbers, LogicalMesh, MeshAxis, MeshAxisType, ParallelReduce, ReductionKind,
        ShardMapOptions, Sharding, ShardingDimension, shard_map,
    };
    #[cfg(feature = "cuda-13")]
    use ryft_pjrt::Client;

    use crate::compilation::functions::{CompiledFunction, compile, stage};
    use crate::compilation::options::CompilationOptions;
    use crate::distributed::tests::{run_cpu_processes, test_process};
    use crate::sessions::tests::{
        SkipProfileGuidedClientValidation, domain_mesh, replicated_vector_type, shares_effect_scope,
    };
    use crate::tests::{cpu_client, hash_of, values_to_bytes};
    use crate::{DistributedRuntime, Platform};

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
    fn execute_profile_guided_function_on_cuda_rank(
        runtime: &DistributedRuntime,
        client: &'static Client<'static>,
        options: ProfileGuidedOptimizationOptions,
        dispatched: bool,
        expected_phases: [ProfileGuidedOptimizationPhase; 6],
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
                Some(function) => function.execute(inputs.clone()).unwrap(),
                None => dispatcher.execute((), inputs.clone()).unwrap(),
            };
            assert!(read_first_shard::<f32>(client, &product) == expected_product, "call {call}");
            assert_eq!(read_first_shard::<f32>(client, &small), expected_small, "call {call}");
            assert!(read_first_shard::<f32>(client, &medium) == expected_medium, "call {call}");
            let phase = match &function {
                Some(function) => {
                    statistics = function.statistics();
                    function.phase()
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
        assert_eq!(empty.profile_attempts(), 0);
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
            profile_attempts: 3,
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
        assert_eq!(populated.profile_attempts(), 3);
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
    fn test_profile_guided_function_new() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder()
            .client(client)
            .profile_guided_optimization(ProfileGuidedOptimizationOptions::default())
            .without_profile_guided_client_validation()
            .build()
            .unwrap();
        let input_type = replicated_vector_type(&mesh, 2);
        let unprofiled = stage::<ArrayType, ArrayType, _>(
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
        let compiled: CompiledFunction<ArrayType, ArrayType> =
            compile(|input| input.sin().unwrap(), input_type.clone(), &session, CompilationOptions::new(mesh.clone()))
                .unwrap();

        // A baseline lowering that already carries a feedback-directed profile is rejected.
        let profiled = unprofiled.clone().with_feedback_directed_profile(FeedbackDirectedProfile::new(vec![1, 2]));
        assert!(matches!(
            ProfileGuidedFunction::new(
                session.clone(),
                compiled.executable(),
                profiled,
                ProfileGuidedOptimizationOptions::default(),
            ),
            Err(Error::Compilation(CompilationError::InvalidOptions { reason }))
                if reason == "profile-guided optimization requires an unprofiled baseline",
        ));

        // A baseline executable that already carries a lifecycle is rejected.
        let guided: CompiledFunction<ArrayType, ArrayType> = compile(
            |input| input.sin().unwrap(),
            input_type,
            &session,
            CompilationOptions::new(mesh).with_profile_guided_optimization(ProfileGuidedOptimizationOptions::default()),
        )
        .unwrap();
        assert!(matches!(
            ProfileGuidedFunction::new(
                session.clone(),
                guided.executable(),
                unprofiled.clone(),
                ProfileGuidedOptimizationOptions::default(),
            ),
            Err(Error::Compilation(CompilationError::InvalidOptions { reason }))
                if reason == "the function already follows a profile-guided optimization lifecycle",
        ));

        // Non-GPU clients cannot collect instruction-cost profiles.
        assert!(matches!(
            ProfileGuidedFunction::new(
                session,
                compiled.executable(),
                unprofiled,
                ProfileGuidedOptimizationOptions::default(),
            ),
            Err(Error::Compilation(CompilationError::InvalidOptions { reason }))
                if reason == "profile-guided optimization requires a CUDA or ROCm PJRT platform, but found `cpu`",
        ));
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
        assert_eq!(function.options(), options);
        assert_eq!(
            function.phase(),
            ProfileGuidedOptimizationPhase::Profiling {
                profiles_collected: 0,
                profile_attempts: 0,
                profile_in_flight: false,
                last_failure: None,
            },
        );

        // The first two calls profile the baseline, the second one recompiles before it returns, and the remaining
        // calls execute the optimized executable. Clones share the lifecycle, and every call returns the same outputs.
        let values = [0.0f32, 0.5, 1.0, 1.5];
        for _ in 0..4 {
            let input = Array::from_host_buffer(
                &session,
                input_type.clone(),
                mesh.clone(),
                None,
                values_to_bytes::<f32>(&values).as_slice(),
            )
            .unwrap();
            let output = read_first_shard::<f32>(client, &function.execute(input).unwrap());
            assert_eq!(output.len(), values.len());
            for (actual, value) in output.iter().zip(values) {
                assert!((actual - value.sin()).abs() < 1e-5, "got {actual}, expected ~{}", value.sin());
            }
        }
        let expected_phase = ProfileGuidedOptimizationPhase::Optimized { profiles_collected: 2, profile_attempts: 2 };
        let expected_statistics = ProfileGuidedOptimizationStatistics {
            executions: 4,
            baseline_executions: 2,
            profile_attempts: 2,
            optimized_executions: 2,
            recompilations: 1,
            executable_replacements: 1,
            ..ProfileGuidedOptimizationStatistics::default()
        };
        assert_eq!(function.phase(), expected_phase);
        assert_eq!(cloned.phase(), expected_phase);
        assert_eq!(function.statistics(), expected_statistics);
        assert_eq!(cloned.statistics(), expected_statistics);
        assert_eq!(function.input_types(), compiled.executable().input_types());
        assert_eq!(function.output_types(), std::slice::from_ref(&input_type));
    }

    // Worker of `test_profile_guided_function_execute_on_two_cuda_processes`, which returns immediately unless that
    // test launched it as one of its two ranks. Both ranks use the same options and profile the first two calls. At the
    // checkpoint of the third call, rank 0 proposes the merge of the profiles of both ranks, both ranks compile it, and
    // they commit, so both ranks execute the optimized executable from that call onwards.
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
                [profiling(1), compiling(2), optimized(2), optimized(2), optimized(2), optimized(2)],
                ProfileGuidedOptimizationStatistics {
                    executions: 6,
                    baseline_executions: 2,
                    profile_attempts: 2,
                    optimized_executions: 4,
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
    // ranks have different keys and neither rank receives a record of the other. Both ranks profile the first two
    // calls. At the checkpoint of the third call, rank 0 waits in vain for the profile of rank 1 and proposes to abort,
    // while rank 1 waits in vain for a proposal. Both ranks abort without compiling and keep executing the baseline.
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
            let failed = |reason: &str| ProfileGuidedOptimizationPhase::Failed {
                profiles_collected: 2,
                profile_attempts: 2,
                reason: reason.to_string(),
            };
            let failed = [
                failed("process 1 published no profile for call 2 within 5s"),
                failed("process 0 published no proposal for call 2 within 10s"),
            ][rank]
                .clone();
            execute_profile_guided_function_on_cuda_rank(
                runtime,
                client,
                [options, options.with_aggregation_percentile(50).unwrap()][rank],
                false,
                [profiling(1), compiling, failed.clone(), failed.clone(), failed.clone(), failed],
                ProfileGuidedOptimizationStatistics {
                    executions: 6,
                    baseline_executions: 6,
                    profile_attempts: 2,
                    recompilation_failures: 1,
                    ..ProfileGuidedOptimizationStatistics::default()
                },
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
        assert!(unrestored.state.profile_key.is_none());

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

        // An unusable persisted profile records a restoration failure and falls back to profiling.
        let key = missed.state.profile_key.as_deref().unwrap();
        let disk_cache = cached_session.compilation_cache().disk_cache().unwrap();
        disk_cache.put_auxiliary(PROFILE_CACHE_NAMESPACE, key, &[]).unwrap();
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

        // A persisted profile is compiled and installed right away, so a single-process program never profiles.
        disk_cache
            .put_auxiliary(PROFILE_CACHE_NAMESPACE, key, &instruction_costs(&[("sine.1", 4.0)]))
            .unwrap();
        let restored = program(&cached_session);
        assert_eq!(
            restored.phase(),
            ProfileGuidedOptimizationPhase::Optimized { profiles_collected: 0, profile_attempts: 0 },
        );
        assert_eq!(
            restored.statistics(),
            ProfileGuidedOptimizationStatistics {
                executable_replacements: 1,
                profile_restoration_hits: 1,
                ..ProfileGuidedOptimizationStatistics::default()
            },
        );

        // In a multi-process agreement, the leader holds the restored candidate in the compiling phase without
        // installing it yet, while a follower never looks up its own disk cache.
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
        let multi_key = leader_missed.state.profile_key.as_deref().unwrap();
        leader_session
            .compilation_cache()
            .disk_cache()
            .unwrap()
            .put_auxiliary(PROFILE_CACHE_NAMESPACE, multi_key, &instruction_costs(&[("sine.1", 4.0)]))
            .unwrap();

        let leader_restored =
            ProfileGuidedProgram::new(leader_session, Arc::clone(&baseline), multi_lowered.clone(), options).unwrap();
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
                     those processes, either in the compilation cache of the session or through its distributed runtime"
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
        assert!(program.state.profile_key.is_some());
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
                .profile_key
                .clone()
                .unwrap()
        };

        // The key follows the persistent key of the baseline program with the options that determine the profile.
        let baseline_key = lowered_program.persistent_compilation_key().unwrap();
        let mut expected = b"RYFT-AGGREGATED-PROFILE\0".to_vec();
        expected.extend_from_slice(&(baseline_key.len() as u64).to_le_bytes());
        expected.extend_from_slice(baseline_key.as_slice());
        expected.extend_from_slice(&2u64.to_le_bytes());
        expected.push(90);
        expected.extend_from_slice(&0i64.to_le_bytes());
        assert_eq!(key(options), expected);

        // The attempt budget and the agreement timeout do not change the aggregated profile, so they do not change the
        // key either.
        assert_eq!(key(ProfileGuidedOptimizationOptions::new(2, 5).unwrap()), expected);
        assert_eq!(key(options.with_agreement_timeout(Duration::from_secs(1))), expected);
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

        // The CPU client cannot profile, so both attempts of the policy fail and every call executes the baseline.
        // Clones share the underlying state.
        let failing = program();
        let cloned = failing.clone();
        for _ in 0..3 {
            execute(&failing);
        }
        assert!(matches!(
            failing.phase(),
            ProfileGuidedOptimizationPhase::Failed { profiles_collected: 0, profile_attempts: 2, .. },
        ));
        assert_eq!(cloned.phase(), failing.phase());
        let expected_failing_statistics = ProfileGuidedOptimizationStatistics {
            executions: 3,
            baseline_executions: 3,
            profile_attempts: 2,
            profiling_failures: 2,
            profile_restoration_misses: 1,
            ..ProfileGuidedOptimizationStatistics::default()
        };
        assert_eq!(failing.statistics(), expected_failing_statistics);
        assert_eq!(cloned.statistics(), expected_failing_statistics);

        // A program that restored a persisted profile executes the executable that was compiled with it.
        let key = failing.state.profile_key.as_deref().unwrap();
        let disk_cache = session.compilation_cache().disk_cache().unwrap();
        disk_cache
            .put_auxiliary(PROFILE_CACHE_NAMESPACE, key, &instruction_costs(&[("sine.1", 4.0)]))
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

        // The inputs of a call are validated against the program whatever the phase.
        assert_eq!(
            restored.execute(&session, Vec::new()).map(|_| ()),
            Err(Error::from(ProgramError::InvalidInputCount { expected: 1, actual: 0 })),
        );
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
        for _ in 0..4 {
            let output = read_first_shard::<f32>(client, &executable.execute(&session, input()).unwrap());
            assert_eq!(output.len(), values.len());
            assert!(output.iter().zip(&values).all(|(output, value)| (output - f32::sin(*value)).abs() < 1e-5));
        }
        assert_eq!(
            function.profile_guided_optimization(),
            Some((
                ProfileGuidedOptimizationPhase::Optimized { profiles_collected: 2, profile_attempts: 2 },
                ProfileGuidedOptimizationStatistics {
                    executions: 4,
                    baseline_executions: 2,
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

        // The first two executions of a specialization profile its baseline, the second one recompiles before it
        // returns, and the remaining ones execute the optimized executable. Every execution returns the same outputs.
        let first_session = session();
        let function: CompiledFunctionDispatcher<(), ArrayType, ArrayType, _> = jit(
            |(), input: ArrayCompilationTracer| Ok::<_, Error>(input.sin()?),
            &first_session,
            CompilationOptions::new(mesh.clone()),
        );
        for _ in 0..4 {
            assert_sines(&function.execute((), input(&first_session, &values)).unwrap(), &values);
        }

        // Another specialization follows its own lifecycle, and a call inside a compiled function becomes part of that
        // function, so it executes no specialization.
        assert_sines(&function.execute((), input(&first_session, &values[..2])).unwrap(), &values[..2]);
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
                        executions: 1,
                        baseline_executions: 1,
                        profile_attempts: 1,
                        profile_restoration_misses: 1,
                        ..ProfileGuidedOptimizationStatistics::default()
                    },
                ),
                (
                    ProfileGuidedOptimizationPhase::Optimized { profiles_collected: 2, profile_attempts: 2 },
                    ProfileGuidedOptimizationStatistics {
                        executions: 4,
                        baseline_executions: 2,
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
                [profiling(1), compiling(2), optimized(2), optimized(2), optimized(2), optimized(2)],
                ProfileGuidedOptimizationStatistics {
                    executions: 6,
                    baseline_executions: 2,
                    profile_attempts: 2,
                    optimized_executions: 4,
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

        // Calls before `profile_count` return immediately without exchanging records. Once `call >= profile_count`,
        // processes that still need profiles exchange `Continue`, and once both contribute profiles, the leader merges
        // them, both compile, commit, and persist on the leader.
        let directory = tempfile::tempdir().unwrap();
        let records = Arc::new(TestExchangeRecords::default());
        let (leader, follower) = build_pair(Arc::clone(&records), Some(directory.path()));
        assert_eq!(step_both(&leader, &follower), (Ok(()), Ok(())));
        assert!(records.snapshot().is_empty());

        // Call 1: neither process has collected its profile yet, so both continue profiling.
        assert_eq!(step_both(&leader, &follower), (Ok(()), Ok(())));
        assert!(matches!(leader.phase(), ProfileGuidedOptimizationPhase::Profiling { .. }));
        assert!(matches!(follower.phase(), ProfileGuidedOptimizationPhase::Profiling { .. }));

        // Both processes finish profiling and hold their aggregated contributions.
        for (program, cost) in [(&leader, 1.0), (&follower, 3.0)] {
            let mut lifecycle = program.lifecycle();
            let _ = lifecycle.claim_dispatch(options);
            let collected = lifecycle
                .profiling_succeeded(
                    PjrtFeedbackDirectedProfile::from_bytes(instruction_costs(&[("sine.1", cost)])),
                    options,
                )
                .unwrap();
            let aggregated = PjrtFeedbackDirectedProfile::aggregated(&collected, 100).unwrap();
            lifecycle.contribution_aggregated(aggregated.bytes().to_vec());
        }

        // Call 2: the processes merge their contributions, compile, vote, commit, and persist on the leader.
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

        // Once settled, later checkpoints return immediately.
        assert_eq!(step_both(&leader, &follower), (Ok(()), Ok(())));

        // A new pair with the same disk cache restores the persisted profile on the leader without recompiling it at
        // the checkpoint, while the follower compiles the proposed candidate.
        let (restored_leader, restored_follower) = build_pair(Arc::default(), Some(directory.path()));
        assert_eq!(step_both(&restored_leader, &restored_follower), (Ok(()), Ok(())));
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

        // A follower that already failed publishes an abort and settles both processes on the baseline.
        let (abort_leader, abort_follower) = build_pair(Arc::default(), None);
        assert_eq!(step_both(&abort_leader, &abort_follower), (Ok(()), Ok(())));
        {
            let mut lifecycle = abort_follower.lifecycle();
            let _ = lifecycle.claim_dispatch(options);
            lifecycle.profiling_failed("first".to_string(), options);
            let _ = lifecycle.claim_dispatch(options);
            lifecycle.profiling_failed("exhausted".to_string(), options);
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

        // A follower that voted to commit (`undecided == true`) but cannot read `/decision` returns an error without
        // executing, and retries reading `/decision` on the next call.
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
        let optimized = undecided_follower.compile_with_profile(&instruction_costs(&[("sine.1", 2.0)])).unwrap();
        {
            let mut lifecycle = undecided_follower.lifecycle();
            let _ = lifecycle.claim_dispatch(options);
            lifecycle.decision_pending(Some((instruction_costs(&[("sine.1", 2.0)]), optimized)));
        }
        assert_eq!(undecided_follower.checkpoint(), Ok(()));
        assert_eq!(
            undecided_follower.checkpoint(),
            Err(Error::from(ProgramError::InvalidArgument {
                message: "profile-guided optimization executed nothing, because this process cannot read the \
                          decision of the processes of the program: compilation artifact exchange failed: expected \
                          publish failure"
                    .to_string(),
            })),
        );
        assert!(undecided_follower.lifecycle().undecided);

        let key_prefix =
            [PROFILE_EXCHANGE_KEY_PREFIX, undecided_follower.state.profile_key.as_deref().unwrap(), b"/decision"]
                .concat();
        undecided_records.insert(key_prefix, ProfileGuidedOptimizationRecord::Commit.to_bytes());
        assert_eq!(undecided_follower.checkpoint(), Ok(()));
        assert_eq!(
            undecided_follower.phase(),
            ProfileGuidedOptimizationPhase::Optimized { profiles_collected: 0, profile_attempts: 0 },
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
        statistics.profile_attempts.fetch_add(3, Ordering::Relaxed);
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
                profile_attempts: 3,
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
        assert_eq!(lifecycle.contribution, None);
        assert_eq!(lifecycle.candidate, None);
        assert!(!lifecycle.undecided);
        assert!(!lifecycle.settled);
    }

    #[test]
    fn test_profile_guided_optimization_lifecycle_claim_dispatch() {
        let mut lifecycle = ProfileGuidedOptimizationLifecycle::new("baseline");
        let options = ProfileGuidedOptimizationOptions::new(2, 3).unwrap();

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
        let exhausted = ProfileGuidedOptimizationOptions::new(1, 1).unwrap();
        assert_eq!(lifecycle.claim_dispatch(exhausted), (ProfileGuidedProgramDispatch::Baseline, "baseline"));
    }

    #[test]
    fn test_profile_guided_optimization_lifecycle_release_profiling_attempt() {
        let mut lifecycle = ProfileGuidedOptimizationLifecycle::new("baseline");
        let options = ProfileGuidedOptimizationOptions::new(1, 1).unwrap();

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
        let options = ProfileGuidedOptimizationOptions::new(2, 3).unwrap();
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
        let options = ProfileGuidedOptimizationOptions::new(2, 2).unwrap();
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
        let options = ProfileGuidedOptimizationOptions::new(2, 3).unwrap();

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
        let options = ProfileGuidedOptimizationOptions::new(1, 1).unwrap();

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
    fn test_profile_guided_optimization_lifecycle_compilation_failed() {
        let mut lifecycle = ProfileGuidedOptimizationLifecycle::new("baseline");
        let options = ProfileGuidedOptimizationOptions::new(1, 2).unwrap();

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
            lifecycle.claim_dispatch(ProfileGuidedOptimizationOptions::new(1, 1).unwrap()),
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
    fn test_profile_guided_optimization_lifecycle_candidate_compiled() {
        let options = ProfileGuidedOptimizationOptions::new(1, 1).unwrap();

        // The leader of an agreement among processes holds the candidate that it compiled with a persisted profile,
        // which ends profiling before it starts, and keeps executing the baseline until the processes decide.
        let mut lifecycle = ProfileGuidedOptimizationLifecycle::new("baseline");
        lifecycle.candidate_compiled(vec![2], "restored");
        assert_eq!(
            lifecycle.phase,
            ProfileGuidedOptimizationPhase::Compiling { profiles_collected: 0, profile_attempts: 0 },
        );
        assert_eq!(lifecycle.candidate, Some((vec![2], "restored")));
        assert_eq!(lifecycle.claim_dispatch(options), (ProfileGuidedProgramDispatch::Baseline, "baseline"));

        // A candidate that arrives after the processes settled is dropped.
        assert!(lifecycle.aborted("stopped".to_string()));
        lifecycle.candidate_compiled(vec![3], "late");
        assert_eq!(lifecycle.candidate, None);
        assert_eq!(
            lifecycle.phase,
            ProfileGuidedOptimizationPhase::Failed {
                profiles_collected: 0,
                profile_attempts: 0,
                reason: "stopped".to_string(),
            },
        );
    }

    #[test]
    fn test_profile_guided_optimization_lifecycle_contribution_aggregated() {
        let options = ProfileGuidedOptimizationOptions::new(1, 1).unwrap();

        // A process that is still profiling has nothing to contribute.
        let mut lifecycle = ProfileGuidedOptimizationLifecycle::new("baseline");
        lifecycle.contribution_aggregated(vec![1]);
        assert_eq!(lifecycle.contribution, None);

        // Once the last required profile is collected, the process holds its aggregated profile without compiling and
        // keeps executing the baseline.
        assert_eq!(lifecycle.claim_dispatch(options), (ProfileGuidedProgramDispatch::ProfiledBaseline, "baseline"));
        assert_eq!(
            lifecycle.profiling_succeeded(PjrtFeedbackDirectedProfile::from_bytes(vec![1]), options),
            Some(vec![PjrtFeedbackDirectedProfile::from_bytes(vec![1])]),
        );
        lifecycle.contribution_aggregated(vec![1]);
        assert_eq!(lifecycle.contribution, Some(vec![1]));
        assert_eq!(
            lifecycle.phase,
            ProfileGuidedOptimizationPhase::Compiling { profiles_collected: 1, profile_attempts: 1 },
        );
        assert_eq!(lifecycle.claim_dispatch(options), (ProfileGuidedProgramDispatch::Baseline, "baseline"));

        // A proposal of a candidate drops the contribution, and so does the end of the agreement.
        assert_eq!(lifecycle.candidate_proposed(&[1]), None);
        assert_eq!(lifecycle.contribution, None);
        assert!(lifecycle.aborted("stopped".to_string()));
        lifecycle.contribution_aggregated(vec![2]);
        assert_eq!(lifecycle.contribution, None);
    }

    #[test]
    fn test_profile_guided_optimization_lifecycle_candidate_proposed() {
        let options = ProfileGuidedOptimizationOptions::new(2, 3).unwrap();

        // A proposal ends profiling, and a leader reuses its restored candidate when the proposal carries its profile.
        let mut leader = ProfileGuidedOptimizationLifecycle::new("baseline");
        assert_eq!(leader.claim_dispatch(options), (ProfileGuidedProgramDispatch::ProfiledBaseline, "baseline"));
        assert_eq!(leader.profiling_succeeded(PjrtFeedbackDirectedProfile::from_bytes(vec![1]), options), None);
        assert_eq!(leader.candidate_proposed(&[1]), None);
        assert_eq!(
            leader.phase,
            ProfileGuidedOptimizationPhase::Compiling { profiles_collected: 1, profile_attempts: 1 },
        );
        assert_eq!(leader.profiles, Vec::new());
        leader.candidate_compiled(vec![1], "own");
        assert_eq!(leader.candidate_proposed(&[1]), Some("own"));
        assert_eq!(leader.candidate, None);

        // A candidate compiled with another profile is dropped, because the process compiles the proposed one.
        leader.candidate_compiled(vec![1], "own");
        assert_eq!(leader.candidate_proposed(&[2]), None);
        assert_eq!(leader.candidate, None);

        // A process without profiles enters the compiling phase with zero counts.
        let mut unprofiled = ProfileGuidedOptimizationLifecycle::new("baseline");
        assert_eq!(unprofiled.candidate_proposed(&[1]), None);
        assert_eq!(
            unprofiled.phase,
            ProfileGuidedOptimizationPhase::Compiling { profiles_collected: 0, profile_attempts: 0 },
        );
        assert_eq!(unprofiled.claim_dispatch(options), (ProfileGuidedProgramDispatch::Baseline, "baseline"));
    }

    #[test]
    fn test_profile_guided_optimization_lifecycle_decision_pending() {
        let options = ProfileGuidedOptimizationOptions::new(1, 1).unwrap();
        let mut lifecycle = ProfileGuidedOptimizationLifecycle::new("baseline");
        assert_eq!(lifecycle.candidate_proposed(&[1]), None);
        lifecycle.decision_pending(Some((vec![1], "optimized")));
        assert_eq!(lifecycle.candidate, Some((vec![1], "optimized")));
        assert_eq!((lifecycle.undecided, lifecycle.settled), (true, false));
        assert_eq!(lifecycle.claim_dispatch(options), (ProfileGuidedProgramDispatch::Baseline, "baseline"));
    }

    #[test]
    fn test_profile_guided_optimization_lifecycle_committed() {
        let options = ProfileGuidedOptimizationOptions::new(1, 1).unwrap();

        // A process that may have voted to commit waits for the decision, and a commit installs its candidate.
        let mut lifecycle = ProfileGuidedOptimizationLifecycle::new("baseline");
        assert_eq!(lifecycle.candidate_proposed(&[1]), None);
        lifecycle.decision_pending(Some((vec![1], "optimized")));
        assert_eq!(lifecycle.committed(), Some(vec![1]));
        assert_eq!(
            lifecycle.phase,
            ProfileGuidedOptimizationPhase::Optimized { profiles_collected: 0, profile_attempts: 0 },
        );
        assert_eq!((&lifecycle.candidate, lifecycle.undecided, lifecycle.settled), (&None, false, true));
        assert_eq!(lifecycle.claim_dispatch(options), (ProfileGuidedProgramDispatch::Optimized, "optimized"));

        // A process that holds no candidate cannot follow a commit and fails instead.
        let mut lifecycle = ProfileGuidedOptimizationLifecycle::new("baseline");
        assert_eq!(lifecycle.candidate_proposed(&[1]), None);
        lifecycle.decision_pending(None);
        assert_eq!(lifecycle.committed(), None);
        assert_eq!(
            lifecycle.phase,
            ProfileGuidedOptimizationPhase::Failed {
                profiles_collected: 0,
                profile_attempts: 0,
                reason: "the processes committed to a candidate that this process could not compile".to_string(),
            },
        );
        assert_eq!(lifecycle.claim_dispatch(options), (ProfileGuidedProgramDispatch::Baseline, "baseline"));
    }

    #[test]
    fn test_profile_guided_optimization_lifecycle_aborted() {
        let options = ProfileGuidedOptimizationOptions::new(1, 1).unwrap();
        let mut lifecycle = ProfileGuidedOptimizationLifecycle::new("baseline");
        assert_eq!(lifecycle.candidate_proposed(&[1]), None);
        lifecycle.decision_pending(Some((vec![1], "optimized")));

        // An abort drops the candidate and settles the agreement with the baseline.
        assert!(lifecycle.aborted("process 1 voted to abort".to_string()));
        assert_eq!(
            lifecycle.phase,
            ProfileGuidedOptimizationPhase::Failed {
                profiles_collected: 0,
                profile_attempts: 0,
                reason: "process 1 voted to abort".to_string(),
            },
        );
        assert_eq!((&lifecycle.candidate, lifecycle.undecided, lifecycle.settled), (&None, false, true));
        assert_eq!(lifecycle.claim_dispatch(options), (ProfileGuidedProgramDispatch::Baseline, "baseline"));

        // A process that already failed keeps its own reason.
        assert!(!lifecycle.aborted("another reason".to_string()));
        assert_eq!(
            lifecycle.phase,
            ProfileGuidedOptimizationPhase::Failed {
                profiles_collected: 0,
                profile_attempts: 0,
                reason: "process 1 voted to abort".to_string(),
            },
        );
    }

    #[test]
    fn test_profile_guided_optimization_record_from_bytes() {
        let records = [
            ProfileGuidedOptimizationRecord::Continue,
            ProfileGuidedOptimizationRecord::Candidate { profile: Vec::new() },
            ProfileGuidedOptimizationRecord::Candidate { profile: vec![7, 8] },
            ProfileGuidedOptimizationRecord::Commit,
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
    }

    #[test]
    fn test_profile_guided_optimization_record_to_bytes() {
        assert_eq!(ProfileGuidedOptimizationRecord::Continue.to_bytes(), vec![0]);
        assert_eq!(ProfileGuidedOptimizationRecord::Candidate { profile: Vec::new() }.to_bytes(), vec![1]);
        assert_eq!(ProfileGuidedOptimizationRecord::Candidate { profile: vec![7, 8] }.to_bytes(), vec![1, 7, 8]);
        assert_eq!(ProfileGuidedOptimizationRecord::Commit.to_bytes(), vec![2]);
        assert_eq!(ProfileGuidedOptimizationRecord::Abort { reason: String::new() }.to_bytes(), vec![3]);
        assert_eq!(ProfileGuidedOptimizationRecord::Abort { reason: "no".to_string() }.to_bytes(), vec![3, b'n', b'o']);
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

        // Publication failures, readback timeouts, and malformed stored records surface explicitly.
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
        assert_eq!(agreement(&leader, b"p").collect_votes(), Err("process 2 published no vote within 1s".to_string()));
        assert!(
            ProfileGuidedOptimizationAgreement::new(&leader, Duration::MAX, b"p", 0, &[0, 1, 2])
                .collect_votes()
                .is_err_and(|reason| reason.starts_with("process 2 published no vote")),
        );
        assert_eq!(agreement(&second, b"p").publish("/vote/2", &commit), Ok(commit.clone()));
        assert_eq!(agreement(&leader, b"p").collect_votes(), Ok(()));

        // A single abort vote, a non-vote record, or a receive error aborts.
        assert_eq!(agreement(&first, b"q").publish("/vote/1", &abort), Ok(abort));
        assert_eq!(agreement(&second, b"q").publish("/vote/2", &commit), Ok(commit));
        assert_eq!(
            agreement(&leader, b"q").collect_votes(),
            Err("process 1 voted to abort: compilation failed".to_string()),
        );

        let continuation = ProfileGuidedOptimizationRecord::Continue;
        assert_eq!(agreement(&first, b"r").publish("/vote/1", &continuation), Ok(continuation));
        assert_eq!(
            agreement(&leader, b"r").collect_votes(),
            Err("the vote of process 1 is neither a commit nor an abort".to_string()),
        );
        assert_eq!(
            agreement(&failing, b"r").collect_votes(),
            Err("receiving the vote of process 1 failed: compilation artifact exchange failed: expected receive \
                 failure"
                .to_string()),
        );
    }

    #[test]
    fn test_profile_guided_optimization_agreement_decide() {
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
                          the decision is neither a commit nor an abort"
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

    // Worker of `test_profile_guided_optimization_agreement_decide_between_two_cpu_processes`, which returns
    // immediately unless that test launched it as one of its two processes.
    #[test]
    #[ignore = "entry point of a process of a multi-process test"]
    fn test_profile_guided_optimization_agreement_decide_cpu_process_helper() {
        let Some((process_index, address)) = test_process() else {
            return;
        };
        let runtime = DistributedRuntime::initialize(&load_cpu_plugin().unwrap(), &address, 2, process_index).unwrap();
        let exchange = runtime.new_compilation_artifact_exchange();
        let timeout = Duration::from_secs(10);

        // Without an artifact exchange in the compilation cache, the agreement of a program that spans processes uses
        // an exchange of the distributed runtime of the session. An exchange in the cache takes precedence, even when
        // its policy shares nothing.
        let session = Session::builder()
            .platform(Platform::Cpu)
            .client_options(ClientOptions::CPU(CpuClientOptions { device_count: Some(2), ..Default::default() }))
            .distributed_runtime(runtime.clone())
            .build()
            .unwrap();
        let (baseline, lowered) = profile_agreement_programs(&session, 1 - process_index);
        let program = |session: Session| {
            ProfileGuidedProgram::new(session, Arc::clone(&baseline), lowered.clone(), Default::default()).unwrap()
        };
        let fallback = program(session.clone());
        let runtime_exchange = fallback.state.runtime_exchange.as_ref().unwrap();
        assert_eq!((runtime_exchange.process_index(), runtime_exchange.process_count()), (process_index, 2));
        let cache = CompilationCache::new()
            .with_artifact_exchange(Arc::clone(&exchange), CompilationArtifactExchangePolicy::Disabled);
        let cached_session = Session::builder()
            .client(session.client())
            .distributed_runtime(runtime.clone())
            .compilation_cache(cache)
            .build()
            .unwrap();
        let cached = program(cached_session);
        assert!(cached.state.runtime_exchange.is_none());
        assert!(std::ptr::eq(cached.agreement().unwrap().exchange, exchange.as_ref()));
        let agreement = ProfileGuidedOptimizationAgreement::new(exchange.as_ref(), timeout, b"profile", 0, &[0, 1]);
        let candidate = ProfileGuidedOptimizationRecord::Candidate { profile: vec![1, 2, 3] };

        // The leader proposes its candidate, the follower votes to commit, and both processes read the commit of the
        // leader through the distributed exchange.
        if process_index == 0 {
            assert_eq!(agreement.publish("/proposal/2", &candidate), Ok(candidate));
            assert_eq!(agreement.collect_votes(), Ok(()));
            assert_eq!(agreement.decide(Some(Ok(()))), Ok(Ok(())));
        } else {
            let commit = ProfileGuidedOptimizationRecord::Commit;
            assert_eq!(agreement.receive("/proposal/2", timeout), Ok(Some(candidate)));
            assert_eq!(agreement.publish("/vote/1", &commit), Ok(commit));
            assert_eq!(agreement.decide(None), Ok(Ok(())));
        }

        // The leader keeps the coordination service alive until the follower has read the decision.
        let acknowledgement = b"ryft/test/profile-guided-optimization-decision-received";
        if process_index == 0 {
            runtime.key_value_store().get(acknowledgement, timeout).unwrap();
        } else {
            runtime.key_value_store().put(acknowledgement, b"ready").unwrap();
        }
    }

    #[test]
    fn test_profile_guided_optimization_agreement_decide_between_two_cpu_processes() {
        run_cpu_processes(
            "compilation::profiling::tests::test_profile_guided_optimization_agreement_decide_cpu_process_helper",
            2,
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
}
