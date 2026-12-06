use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use ryft_core::{
    ArrayType, CompilationArtifactExchange, CompilationArtifactExchangeError, CompilationArtifactExchangePolicy,
    CompilationCacheDomain, Parameterized, ParameterizedFamily, ProgramError,
};
use ryft_pjrt::extensions::profiler::FeedbackDirectedProfile as PjrtFeedbackDirectedProfile;
use ryft_pjrt::protos::{ProfileDeviceType, ProfileOptions};

use crate::compilation::CompilationError;
use crate::compilation::functions::ExecutableFunction;
use crate::compilation::options::FeedbackDirectedProfile;
use crate::compilation::programs::{CompiledProgram, LoweredProgram};
use crate::{Array, Constant, Error, Session, Type, Value};

/// Namespace of the auxiliary disk cache entries that persist aggregated profiles.
const PROFILE_CACHE_NAMESPACE: &str = "xla-aggregated-profile-v1";

/// Prefix of the artifact exchange keys of the records of the agreement among the processes of a program, which the
/// persistent keys of the profiles and the suffixes of the records follow.
const PROFILE_EXCHANGE_KEY_PREFIX: &[u8] = b"RYFT-AGGREGATED-PROFILE-EXCHANGE\0";

/// Policy of the profiling and recompilation lifecycle of one [`ProfileGuidedFunction`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ProfileGuidedOptimizationOptions {
    /// Number of successful profiles to collect before recompiling.
    profile_count: usize,

    /// Maximum number of profiling attempts, including failed ones.
    maximum_profile_attempts: usize,

    /// Percentile in `0..=100` at which OpenXLA aggregates the instruction costs of the collected profiles.
    aggregation_percentile: u8,

    /// Profile version forwarded in the PJRT compilation options of the recompilation.
    profile_version: i64,
}

impl ProfileGuidedOptimizationOptions {
    /// Creates a policy that collects `profile_count` successful profiles in at most `maximum_profile_attempts`
    /// profiling attempts, with an aggregation percentile of `90` and a profile version of `0`.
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

        Ok(Self { profile_count, maximum_profile_attempts, aggregation_percentile: 90, profile_version: 0 })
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

/// Observable phase of a [`ProfileGuidedFunction`]. For a program whose mesh spans several processes, only the leader
/// of the agreement among them collects profiles, so the counts of the other processes stay zero.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProfileGuidedOptimizationPhase {
    /// The baseline remains active while successful profiles are collected. A process that follows the leader of an
    /// agreement among processes collects none and stays in this phase until the leader proposes an optimized
    /// executable.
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
    /// remains active. For a program that spans processes, this phase lasts from the moment that a process compiles
    /// or holds the optimized executable until the processes decide whether to switch to it.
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

/// Snapshot of the activity counters of a [`ProfileGuidedFunction`], which are read without taking a lock. For a
/// program whose mesh spans several processes, each process counts its own activity, and only the leader of the
/// agreement among them profiles and persists profiles.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct ProfileGuidedOptimizationStatistics {
    /// Total calls of [`ProfileGuidedFunction::execute`], including calls that executed nothing because the decision
    /// of the processes could not be read.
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

    /// Compilations with an aggregated profile, whether this process aggregated the profile or received it in a
    /// proposal. This is at most one, except on a leader whose own profile differs from that of an earlier proposal
    /// for the same program, which compiles both.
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
    /// Returns the total calls of [`ProfileGuidedFunction::execute`], including calls that executed nothing because
    /// the decision of the processes could not be read.
    #[inline]
    pub fn executions(&self) -> u64 {
        self.executions
    }

    /// Returns the calls dispatched to the baseline, including calls that owned a profiling attempt.
    #[inline]
    pub fn baseline_executions(&self) -> u64 {
        self.baseline_executions
    }

    /// Returns the profiling attempts that resolved, successfully or not. Only a process that profiles counts them,
    /// so the followers of an agreement among processes count none.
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

    /// Returns the compilations with an aggregated profile, whether this process aggregated the profile or received it
    /// in a proposal of the leader of an agreement among processes. This is at most one, except on a leader whose own
    /// profile differs from that of an earlier proposal for the same program, which compiles both.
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
    /// The followers of an agreement never look up their persisted profiles.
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

    /// Returns the aggregated profiles persisted after a successful replacement. Only a process that profiles persists
    /// its profile, so the followers of an agreement among processes persist none.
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
/// [`CompiledFunction::profile_guided`](crate::CompiledFunction::profile_guided). Clones share their state.
///
/// At most one call at a time owns a profiling attempt, and only that call synchronizes its own baseline execution so
/// that the XProf trace is complete. Concurrent calls clone the currently active executable handle and execute without
/// holding any lock. The call that collects the last required profile recompiles inline before it returns, and in a
/// distributed session whose compilation cache exchanges artifacts it first waits for the profile of the exchange
/// leader, for as long as it would wait for a compiled artifact. Recompilation happens at most once and is terminal.
/// It either installs one compatible executable or records a permanent failure while continuing to serve the baseline.
///
/// Each process of a distributed session profiles and recompiles on its own, so processes can switch from the baseline
/// to the optimized executable at different calls, and one process can execute the baseline while another executes the
/// optimized executable for the same call.
pub struct ProfileGuidedFunction<Input: Parameterized<ArrayType>, Output: Parameterized<ArrayType>>
where
    Input::Family: ParameterizedFamily<Type> + ParameterizedFamily<Constant>,
    Output::Family: ParameterizedFamily<Type> + ParameterizedFamily<Constant>,
{
    /// State shared by all clones of this function.
    state: Arc<ProfileGuidedFunctionState<Input, Output>>,
}

impl<Input: Parameterized<ArrayType>, Output: Parameterized<ArrayType>> ProfileGuidedFunction<Input, Output>
where
    Input::Family: ParameterizedFamily<Type> + ParameterizedFamily<Constant>,
    Output::Family: ParameterizedFamily<Type> + ParameterizedFamily<Constant>,
{
    /// Creates a function over `baseline`, the executable compiled from `lowered_program`, and installs an executable
    /// compiled with a persisted profile right away when the disk cache holds one.
    ///
    /// # Errors
    ///
    /// Returns an error when `lowered_program` already carries a feedback-directed profile, when the platform of
    /// `session` is neither CUDA nor ROCm, when the client has no profiler extension, or when the persistent key
    /// of the profile cannot be computed.
    pub(crate) fn new(
        session: Session,
        baseline: ExecutableFunction<Input, Output>,
        lowered_program: LoweredProgram,
        options: ProfileGuidedOptimizationOptions,
    ) -> Result<Self, Error> {
        let profiled = lowered_program
            .invocation()
            .pjrt_compilation_options()
            .executable_build_options
            .as_ref()
            .is_some_and(|build_options| !build_options.fdo_profile.is_empty());

        if profiled {
            return Err(Error::Compilation(CompilationError::InvalidOptions {
                reason: "profile-guided optimization requires an unprofiled baseline".to_string(),
            }));
        }

        let client = session.client();

        validate_profile_guided_platform(client.platform_name()?.as_ref())?;

        client.profiler_extension()?;

        let profile_key = persistent_profile_key(&session, &lowered_program, options)?;
        let function = Self {
            state: Arc::new(ProfileGuidedFunctionState {
                session,
                lifecycle: Mutex::new(ProfileGuidedOptimizationLifecycle::new(baseline.clone())),
                baseline,
                program: lowered_program,
                options,
                profile_key,
                statistics: ProfileGuidedOptimizationStatisticsAccumulator::default(),
            }),
        };
        function.restore_persisted_profile();

        Ok(function)
    }

    /// Returns the immutable profiling and aggregation policy of this function.
    #[inline]
    pub fn options(&self) -> ProfileGuidedOptimizationOptions {
        self.state.options
    }

    /// Returns a snapshot of the current [`ProfileGuidedOptimizationPhase`].
    #[inline]
    pub fn phase(&self) -> ProfileGuidedOptimizationPhase {
        self.lifecycle().phase.clone()
    }

    /// Returns a snapshot of the [`ProfileGuidedOptimizationStatistics`], which takes no lock.
    #[inline]
    pub fn statistics(&self) -> ProfileGuidedOptimizationStatistics {
        self.state.statistics.snapshot()
    }

    /// Returns the effective types of the flat public inputs, in argument order. They are those of the baseline
    /// executable, because every replacement preserves its input types, shardings, and layouts.
    #[inline]
    pub fn input_types(&self) -> &[ArrayType] {
        self.state.baseline.input_types()
    }

    /// Returns the effective types of the flat public outputs of the currently active executable, in result order.
    /// A replacement may place an output that the lowering left open differently from the baseline, so these types can
    /// change when the optimized executable is installed.
    #[inline]
    pub fn output_types(&self) -> Vec<ArrayType> {
        self.lifecycle().active.output_types().to_vec()
    }

    /// Executes the active executable on `inputs`. When this call claims a profiling attempt, it executes the baseline
    /// under the profiler and, if it collects the last required profile, recompiles before returning.
    ///
    /// # Errors
    ///
    /// Returns the error of the execution. Profiling, aggregation, exchange, and recompilation failures are recorded
    /// in [`Self::phase`] and [`Self::statistics`] instead.
    pub fn execute(&self, inputs: Input::To<Array>) -> Result<Output::To<Array>, Error>
    where
        Input::Family: ParameterizedFamily<Array> + ParameterizedFamily<Value>,
        Output::Family: ParameterizedFamily<Array> + ParameterizedFamily<Value>,
        Output::To<Array>:
            Parameterized<Array, Family = Output::Family, ParameterStructure = Output::ParameterStructure>,
    {
        self.state.statistics.executions.fetch_add(1, Ordering::Relaxed);
        let (dispatch, executable) = self.lifecycle().claim_dispatch(self.state.options);
        match dispatch {
            ProfileGuidedFunctionDispatch::ProfiledBaseline => {
                self.state.statistics.baseline_executions.fetch_add(1, Ordering::Relaxed);
                self.profile_baseline(executable, inputs)
            }
            ProfileGuidedFunctionDispatch::Baseline => {
                self.state.statistics.baseline_executions.fetch_add(1, Ordering::Relaxed);
                executable.execute(&self.state.session, inputs)
            }
            ProfileGuidedFunctionDispatch::Optimized => {
                self.state.statistics.optimized_executions.fetch_add(1, Ordering::Relaxed);
                executable.execute(&self.state.session, inputs)
            }
        }
    }

    // TODO(eaplatanios): Review from here onwards.

    /// Locks and returns the [`ProfileGuidedOptimizationLifecycle`] of this function.
    fn lifecycle(&self) -> MutexGuard<'_, ProfileGuidedOptimizationLifecycle<ExecutableFunction<Input, Output>>> {
        self.state.lifecycle.lock().expect("profile-guided lifecycle mutex should not be poisoned")
    }

    /// Executes `executable`, which is the baseline, under the profiler and records the resulting profile, recompiling
    /// once enough profiles were collected. A profiler that cannot be created or started fails the attempt, and the
    /// call then executes without it. A failed execution releases the attempt without counting it, unless stopping the
    /// profiler fails as well.
    fn profile_baseline(
        &self,
        executable: ExecutableFunction<Input, Output>,
        inputs: Input::To<Array>,
    ) -> Result<Output::To<Array>, Error>
    where
        Input::Family: ParameterizedFamily<Array> + ParameterizedFamily<Value>,
        Output::Family: ParameterizedFamily<Array> + ParameterizedFamily<Value>,
        Output::To<Array>:
            Parameterized<Array, Family = Output::Family, ParameterStructure = Output::ParameterStructure>,
    {
        let session = &self.state.session;
        let profiler_options = ProfileOptions {
            version: 1,
            device_type: ProfileDeviceType::Gpu as i32,
            host_tracing_level: 0,
            device_tracing_level: 1,
            python_tracing_level: 0,
            enable_hlo_proto: true,
            raise_error_on_start_failure: true,
            ..ProfileOptions::default()
        };
        let profiler = match session.client().profiler(&profiler_options) {
            Ok(profiler) => profiler,
            Err(error) => {
                self.record_profiling_failure(error.to_string());
                return executable.execute(session, inputs);
            }
        };
        if let Err(error) = profiler.start() {
            self.record_profiling_failure(error.to_string());
            return executable.execute(session, inputs);
        }
        let outputs =
            executable.execute_async(session, inputs).and_then(|execution| Ok(execution.block_until_ready()?));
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
        match profile {
            Ok(profile) => {
                self.state.statistics.profile_attempts.fetch_add(1, Ordering::Relaxed);
                let profiles = self.lifecycle().profile_succeeded(profile, self.state.options);
                match profiles {
                    Some(profiles) => self.recompile(profiles),
                    None => self.publish_failure(),
                }
            }
            Err(reason) => self.record_profiling_failure(reason),
        }
        Ok(outputs)
    }

    /// Records one failed profiling attempt.
    fn record_profiling_failure(&self, reason: String) {
        self.state.statistics.profile_attempts.fetch_add(1, Ordering::Relaxed);
        self.state.statistics.profiling_failures.fetch_add(1, Ordering::Relaxed);
        self.lifecycle().profiling_failed(reason, self.state.options);
        self.publish_failure();
    }

    /// Compiles the baseline lowering with the aggregated `profile` attached and validates the result as a replacement
    /// of the baseline executable.
    fn compile_with_profile(&self, profile: &[u8]) -> Result<ExecutableFunction<Input, Output>, Error> {
        let profile = FeedbackDirectedProfile::new(profile).with_version(self.state.options.profile_version);
        let lowered_program = self.state.program.clone().with_feedback_directed_profile(profile);
        let session = &self.state.session;
        let program = session.compilation_cache().compile(session, &lowered_program)?;

        // A program from the cache may have been compiled, or persisted and restored, for another lowering with the
        // same key and profile. Its persisted form records the committed outputs of that lowering, which can differ
        // from those that this lowering requests, and its boundary types have the dimension variable identities of
        // that lowering, so it takes both from this lowering, as `CompilationDomain::compile` does for every request.
        let program = CompiledProgram::rebound_to(program, &lowered_program);
        session.replace_executable_program(&self.state.baseline, program)
    }

    /// Installs an executable compiled with the persisted aggregated profile, if the disk cache holds one. Failures
    /// are recorded and leave the function profiling.
    fn restore_persisted_profile(&self) {
        let Some(key) = self.state.profile_key.as_deref() else {
            return;
        };
        let Some(disk_cache) = self.state.session.compilation_cache().disk_cache() else {
            return;
        };
        let restored = match disk_cache.get_auxiliary(PROFILE_CACHE_NAMESPACE, key) {
            Ok(Some(profile)) => self
                .compile_with_profile(&profile)
                .and_then(|optimized| {
                    // An exchange leader publishes the restored profile only once it compiled, because the other
                    // processes of a distributed session wait for it when they recompile after collecting profiles of
                    // their own, and a profile that fails to compile would fail their recompilations as well.
                    if let Some(exchange) = self.profile_exchange().filter(ProfileExchange::is_leader) {
                        exchange.publish(&profile)?;
                    }
                    Ok(optimized)
                })
                .map_err(|error| error.to_string()),
            Ok(None) => {
                self.state.statistics.profile_restoration_misses.fetch_add(1, Ordering::Relaxed);
                return;
            }
            Err(error) => Err(error.to_string()),
        };
        match restored {
            Ok(optimized) => {
                self.lifecycle().profile_restored(optimized);
                self.state.statistics.profile_restoration_hits.fetch_add(1, Ordering::Relaxed);
                self.state.statistics.executable_replacements.fetch_add(1, Ordering::Relaxed);
            }
            Err(reason) => {
                self.state.statistics.profile_restoration_failures.fetch_add(1, Ordering::Relaxed);
                self.lifecycle().profile_restoration_failed(reason);
            }
        }
    }

    /// Persists the aggregated `profile` in the disk cache, counting rather than propagating failures. Among the
    /// processes of a distributed session that share their profile, only the exchange leader persists it.
    fn persist_profile(&self, profile: &[u8]) {
        let Some(key) = self.state.profile_key.as_deref() else {
            return;
        };
        let Some(disk_cache) = self.state.session.compilation_cache().disk_cache() else {
            return;
        };
        if self.profile_exchange().is_some_and(|exchange| !exchange.is_leader()) {
            return;
        }
        match disk_cache.put_auxiliary(PROFILE_CACHE_NAMESPACE, key, profile) {
            Ok(()) => {
                self.state.statistics.persisted_profiles.fetch_add(1, Ordering::Relaxed);
            }
            Err(_) => {
                self.state.statistics.profile_persistence_failures.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    /// Aggregates `profiles`, converges on one profile with the other processes of a distributed session (refer to
    /// [`ProfileExchange::resolve`]), compiles the optimized executable, and installs it, or stops permanently when
    /// aggregation, the exchange, or compilation fails.
    fn recompile(&self, profiles: Vec<PjrtFeedbackDirectedProfile>) {
        self.state.statistics.recompilations.fetch_add(1, Ordering::Relaxed);
        let compiled =
            PjrtFeedbackDirectedProfile::aggregated(profiles.as_slice(), self.state.options.aggregation_percentile)
                .map_err(Error::from)
                .map(|profile| profile.bytes().to_vec())
                .and_then(|profile| match self.profile_exchange() {
                    Some(exchange) => exchange.resolve(profile),
                    None => Ok(profile),
                })
                .and_then(|profile| Ok((self.compile_with_profile(&profile)?, profile)));
        match compiled {
            Ok((optimized, profile)) => {
                self.lifecycle().compilation_succeeded(optimized);
                self.state.statistics.executable_replacements.fetch_add(1, Ordering::Relaxed);
                self.persist_profile(&profile);
            }
            Err(error) => {
                self.state.statistics.recompilation_failures.fetch_add(1, Ordering::Relaxed);
                self.lifecycle().compilation_failed(error.to_string());
                self.publish_failure();
            }
        }
    }

    /// Publishes the reason of a [`ProfileGuidedOptimizationPhase::Failed`] phase through the profile exchange when
    /// this process leads it, so that the other processes of a distributed session stop waiting for a profile that
    /// will never be published. The lifecycle mutex is not held while publishing. A failed publication is appended to
    /// the reason. Publishing after a profile was already published is harmless, because the first record for a key
    /// stays authoritative.
    fn publish_failure(&self) {
        let Some(exchange) = self.profile_exchange().filter(ProfileExchange::is_leader) else {
            return;
        };
        let reason = match &self.lifecycle().phase {
            ProfileGuidedOptimizationPhase::Failed { reason, .. } => reason.clone(),
            _ => return,
        };
        if let Err(error) = exchange.publish_failure(&reason)
            && let ProfileGuidedOptimizationPhase::Failed { reason, .. } = &mut self.lifecycle().phase
        {
            reason.push_str(&format!("; notifying the other processes also failed: {error}"));
        }
    }

    /// Returns the exchange through which the processes of a distributed session share the aggregated profile, or
    /// [`None`] when the compilation cache of the session has no active artifact exchange.
    fn profile_exchange(&self) -> Option<ProfileExchange<'_>> {
        let key = self.state.profile_key.as_deref()?;
        let session = &self.state.session;
        let cache = session.compilation_cache();
        let leader = session.artifact_exchange_leader(&self.state.program);
        ProfileExchange::new(cache.artifact_exchange(), cache.artifact_exchange_policy(), key, leader)
    }
}

impl<Input: Parameterized<ArrayType>, Output: Parameterized<ArrayType>> Clone for ProfileGuidedFunction<Input, Output>
where
    Input::Family: ParameterizedFamily<Type> + ParameterizedFamily<Constant>,
    Output::Family: ParameterizedFamily<Type> + ParameterizedFamily<Constant>,
{
    #[inline]
    fn clone(&self) -> Self {
        Self { state: Arc::clone(&self.state) }
    }
}

/// State shared by the clones of a [`ProfileGuidedFunction`]. Its single `lifecycle` mutex guards the phase, the
/// collected profiles, and the active executable together, and it is never held while an executable executes or
/// compiles or while the profile exchange is used. A call claims its dispatch and clones the active executable handle
/// under one hold of the mutex, and the single caller that owns recompilation or restoration installs the optimized
/// executable and advances the phase under one hold as well. A call therefore always executes the executable that its
/// dispatch names.
struct ProfileGuidedFunctionState<Input: Parameterized<ArrayType>, Output: Parameterized<ArrayType>>
where
    Input::Family: ParameterizedFamily<Type> + ParameterizedFamily<Constant>,
    Output::Family: ParameterizedFamily<Type> + ParameterizedFamily<Constant>,
{
    /// [`Session`] that executes and recompiles the function.
    session: Session,

    /// Unprofiled baseline executable, which also defines the invocation contract of every replacement.
    baseline: ExecutableFunction<Input, Output>,

    /// Lowering of the baseline, which recompilation reuses with a feedback-directed profile attached.
    program: LoweredProgram,

    /// Profiling and aggregation policy.
    options: ProfileGuidedOptimizationOptions,

    /// Key of the persisted aggregated profile, which also addresses it in the artifact exchange, or [`None`] when
    /// profiles are neither persisted nor exchanged.
    profile_key: Option<Vec<u8>>,

    /// Phase, collected profiles, and active executable.
    lifecycle: Mutex<ProfileGuidedOptimizationLifecycle<ExecutableFunction<Input, Output>>>,

    /// Activity counters behind [`ProfileGuidedFunction::statistics`].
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

/// Executable that one call of a [`ProfileGuidedFunction`] is dispatched to.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum ProfileGuidedFunctionDispatch {
    /// The baseline executable, executed under the profiler because this call owns a profiling attempt.
    ProfiledBaseline,

    /// The baseline executable, executed without profiling.
    Baseline,

    /// The optimized executable.
    Optimized,
}

/// Lifecycle of a [`ProfileGuidedFunction`], which is its phase together with the profiles collected so far and the
/// executable that calls are dispatched to. `Executable` is an [`ExecutableFunction`] in production, and the parameter
/// keeps the lifecycle testable without a compiled function.
struct ProfileGuidedOptimizationLifecycle<Executable> {
    /// Observable phase.
    phase: ProfileGuidedOptimizationPhase,

    /// Successful profiles collected while profiling, which are handed to recompilation or cleared once profiling
    /// stops.
    profiles: Vec<PjrtFeedbackDirectedProfile>,

    /// Executable that calls are dispatched to, which is the baseline until an optimized executable is installed.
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
            profiles: Vec::new(),
            active: baseline,
        }
    }

    /// Selects the dispatch of one call and returns it together with the active executable. A call claims a profiling
    /// attempt, which it then owns, only while no other attempt is in flight and the attempt budget of `options` is not
    /// exhausted. Attempts are counted when they resolve, and at most one is in flight, so the budget check is exact.
    fn claim_dispatch(
        &mut self,
        options: ProfileGuidedOptimizationOptions,
    ) -> (ProfileGuidedFunctionDispatch, Executable) {
        let dispatch = match &mut self.phase {
            ProfileGuidedOptimizationPhase::Profiling { profile_attempts, profile_in_flight, .. }
                if !*profile_in_flight && *profile_attempts < options.maximum_profile_attempts =>
            {
                *profile_in_flight = true;
                ProfileGuidedFunctionDispatch::ProfiledBaseline
            }
            ProfileGuidedOptimizationPhase::Optimized { .. } => ProfileGuidedFunctionDispatch::Optimized,
            ProfileGuidedOptimizationPhase::Profiling { .. }
            | ProfileGuidedOptimizationPhase::Compiling { .. }
            | ProfileGuidedOptimizationPhase::Failed { .. } => ProfileGuidedFunctionDispatch::Baseline,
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
    fn profile_succeeded(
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
                    "collected {profiles_collected} successful profile(s), fewer than the required {} after \
                     exhausting {profile_attempts} attempt(s)",
                    options.profile_count,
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

    /// Records that aggregation, the exchange, or recompilation failed, which stops recompilation permanently.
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

/// Artifact exchange through which the processes of one distributed session converge on one aggregated profile. Each
/// process aggregates the profiles that it collected itself, so the profiles of different processes differ, and so
/// would the compilation keys of the executables that they recompile, which the exchange of compiled artifacts could
/// then never share, because followers would wait for keys that the leader never publishes. Instead, the exchange
/// leader of the baseline program (refer to [`CompilationCacheDomain::artifact_exchange_leader`]) publishes its own
/// profile and every other process recompiles with the profile that it receives, waiting for it as long as for
/// compiled artifacts. This is how JAX shares its profiles, which the process that owns the lowest device publishes
/// under a key derived from the cache key of the program without a profile (refer to `jax/_src/compiler.py`).
struct ProfileExchange<'o> {
    /// Artifact exchange of the compilation cache of the session.
    exchange: &'o dyn CompilationArtifactExchange,

    /// Key of the profile in the exchange, which is [`PROFILE_EXCHANGE_KEY_PREFIX`] followed by the persistent key of
    /// the profile.
    key: Vec<u8>,

    /// Index of the process that leads the exchange and publishes its profile.
    leader: usize,

    /// Maximum time that a follower waits for the profile of the leader.
    timeout: Duration,

    /// Whether a process may recompile with its own profile after the exchange could not supply or publish the profile
    /// of the leader.
    permits_local_fallback: bool,
}

impl<'o> ProfileExchange<'o> {
    /// Returns the exchange of the profile whose persistent key is `profile_key`, or [`None`] when there is no
    /// `exchange`, when `policy` disables it, or when it has a single process, in which cases every process keeps its
    /// own profile.
    ///
    /// # Parameters
    ///
    ///   - `exchange`: Artifact exchange of the compilation cache of the session, if any.
    ///   - `policy`: Artifact exchange policy of the compilation cache of the session.
    ///   - `profile_key`: Persistent key of the profile, which identifies the baseline program and the profiling
    ///     policy.
    ///   - `leader`: Index of the exchange leader of the baseline program.
    fn new(
        exchange: Option<&'o dyn CompilationArtifactExchange>,
        policy: CompilationArtifactExchangePolicy,
        profile_key: &[u8],
        leader: usize,
    ) -> Option<Self> {
        let exchange = exchange.filter(|exchange| exchange.process_count() != 1)?;
        let timeout = policy.timeout()?;
        let mut key = Vec::with_capacity(PROFILE_EXCHANGE_KEY_PREFIX.len() + profile_key.len());
        key.extend_from_slice(PROFILE_EXCHANGE_KEY_PREFIX);
        key.extend_from_slice(profile_key);
        Some(Self { exchange, key, leader, timeout, permits_local_fallback: policy.permits_local_fallback() })
    }

    /// Returns whether this process leads the exchange, which makes it publish and persist its profile.
    fn is_leader(&self) -> bool {
        self.exchange.process_index() == self.leader
    }

    /// Publishes `profile` as the profile of the leader. A failed publication is an error only when the policy requires
    /// sharing, because the followers then cannot recompile, and is otherwise ignored, because the followers then fall
    /// back to their own profiles.
    fn publish(&self, profile: &[u8]) -> Result<(), Error> {
        match self.exchange.publish(&self.key, profile) {
            Ok(()) => Ok(()),
            Err(_) if self.permits_local_fallback => Ok(()),
            Err(error) => Err(Self::unsatisfied(format!("publishing the profile failed: {error}"))),
        }
    }

    /// Publishes a terminal failure of the leader with `reason`, so that followers stop waiting for its profile (refer
    /// to [`CompilationArtifactExchange::publish_failure`]).
    fn publish_failure(&self, reason: &str) -> Result<(), CompilationArtifactExchangeError> {
        self.exchange.publish_failure(&self.key, reason)
    }

    /// Returns the profile that this process recompiles with, given its own aggregated `profile`. The leader publishes
    /// `profile` and returns it, and a follower returns the profile that it receives from the leader. A follower that
    /// receives nothing within the timeout, or whose exchange fails, returns its own `profile` unless the policy
    /// requires sharing, in which case this function returns an error, which fails the recompilation.
    fn resolve(&self, profile: Vec<u8>) -> Result<Vec<u8>, Error> {
        if self.is_leader() {
            self.publish(&profile)?;
            return Ok(profile);
        }
        let reason = match self.exchange.receive(&self.key, self.timeout) {
            Ok(Some(shared)) => return Ok(shared),
            Ok(None) => format!("process {} published no profile within {:?}", self.leader, self.timeout),
            Err(error) => error.to_string(),
        };
        if self.permits_local_fallback { Ok(profile) } else { Err(Self::unsatisfied(reason)) }
    }

    /// Returns the error of a profile exchange that the policy requires but that failed for `reason`.
    fn unsatisfied(reason: String) -> Error {
        ProgramError::InvalidArgument { message: format!("profile exchange requirement was not satisfied: {reason}") }
            .into()
    }
}

/// Validates that `platform_name` names a CUDA or ROCm platform, which are the platforms whose profiles OpenXLA can
/// use for profile-guided recompilation.
fn validate_profile_guided_platform(platform_name: &str) -> Result<(), Error> {
    if platform_name.eq_ignore_ascii_case("cuda") || platform_name.eq_ignore_ascii_case("rocm") {
        Ok(())
    } else {
        Err(Error::Compilation(CompilationError::InvalidOptions {
            reason: format!(
                "profile-guided optimization requires a CUDA or ROCm PJRT platform, but found `{platform_name}`",
            ),
        }))
    }
}

/// Returns the key under which the aggregated profile of `lowered_program` is persisted and exchanged, or [`None`]
/// when the compilation cache of `session` has neither a disk cache nor an active artifact exchange. The key combines
/// the persistent key of the baseline program with the parts of `options` that determine the aggregated profile,
/// which are the number of profiles, the aggregation percentile, and the profile version.
fn persistent_profile_key(
    session: &Session,
    lowered_program: &LoweredProgram,
    options: ProfileGuidedOptimizationOptions,
) -> Result<Option<Vec<u8>>, Error> {
    let cache = session.compilation_cache();
    let exchange_active = cache.artifact_exchange_policy().timeout().is_some()
        && cache.artifact_exchange().is_some_and(|exchange| exchange.process_count() != 1);
    if cache.disk_cache().is_none() && !exchange_active {
        return Ok(None);
    }
    let prefix = b"RYFT-AGGREGATED-PROFILE\0";
    let baseline_key = lowered_program.persistent_compilation_key()?;
    let mut key = Vec::with_capacity(prefix.len() + 2 * size_of::<u64>() + baseline_key.len() + 1 + size_of::<i64>());
    key.extend_from_slice(prefix);
    key.extend_from_slice(&(baseline_key.len() as u64).to_le_bytes());
    key.extend_from_slice(baseline_key.as_slice());
    key.extend_from_slice(&(options.profile_count as u64).to_le_bytes());
    key.push(options.aggregation_percentile);
    key.extend_from_slice(&options.profile_version.to_le_bytes());
    Ok(Some(key))
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use pretty_assertions::assert_eq;
    #[cfg(feature = "cuda-13")]
    use ryft_core::{
        DataType, Device, DeviceMesh, Dot, DotDimensionNumbers, LogicalMesh, MeshAxis, MeshAxisType, ParallelReduce,
        ReductionKind, ShardMapOptions, Sharding, ShardingDimension, shard_map,
    };
    use ryft_core::{DiskCache, Sin};
    use ryft_pjrt::{KeyValueStore, load_cpu_plugin};

    use crate::DistributedRuntime;
    #[cfg(feature = "cuda-13")]
    use crate::FromPjrt;
    use crate::compilation::functions::stage;
    #[cfg(feature = "cuda-13")]
    use crate::compilation::functions::{CompiledFunction, compile};
    use crate::compilation::options::CompilationOptions;
    #[cfg(feature = "cuda-13")]
    use crate::distributed::tests::{run_as_cuda_rank, run_cuda_rank_pair};
    use crate::distributed::tests::{run_cpu_processes, test_process};
    #[cfg(feature = "cuda-13")]
    use crate::sessions::tests::read_first_shard;
    use crate::sessions::tests::{domain_mesh, replicated_vector_type};
    use crate::tests::cpu_client;
    #[cfg(feature = "cuda-13")]
    use crate::tests::{cuda_client, values_to_bytes};

    use super::*;

    /// Artifact exchange handle of one simulated process, whose records the handles of all simulated processes share.
    /// Receiving a key for which nothing was published times out right away.
    struct TestExchange {
        /// Index of the simulated process that this handle belongs to.
        process_index: usize,

        /// Number of simulated processes.
        process_count: usize,

        /// First record published for each key, which is either an artifact or the message of a terminal failure.
        records: Arc<Mutex<HashMap<Vec<u8>, Result<Vec<u8>, String>>>>,

        /// Whether publishing an artifact or a failure through this handle fails.
        publish_fails: bool,
    }

    impl TestExchange {
        /// Creates the handle of process `process_index` among `process_count` processes that share `records`.
        fn new(
            process_index: usize,
            process_count: usize,
            records: Arc<Mutex<HashMap<Vec<u8>, Result<Vec<u8>, String>>>>,
        ) -> Self {
            Self { process_index, process_count, records, publish_fails: false }
        }

        /// Stores `record` under `key` unless a record for `key` already exists, or fails when `publish_fails` is set.
        fn record(&self, key: &[u8], record: Result<Vec<u8>, String>) -> Result<(), CompilationArtifactExchangeError> {
            if self.publish_fails {
                return Err(CompilationArtifactExchangeError::Failed {
                    message: "expected publish failure".to_string(),
                });
            }
            self.records.lock().unwrap().entry(key.to_vec()).or_insert(record);
            Ok(())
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
            self.record(key, Ok(artifact.to_vec()))
        }

        fn publish_failure(&self, key: &[u8], message: &str) -> Result<(), CompilationArtifactExchangeError> {
            self.record(key, Err(message.to_string()))
        }

        fn receive(&self, key: &[u8], timeout: Duration) -> Result<Option<Vec<u8>>, CompilationArtifactExchangeError> {
            let _ = timeout;
            match self.records.lock().unwrap().get(key) {
                None => Ok(None),
                Some(Ok(artifact)) => Ok(Some(artifact.clone())),
                Some(Err(message)) => Err(CompilationArtifactExchangeError::Failed { message: message.clone() }),
            }
        }
    }

    #[test]
    fn test_profile_guided_optimization_options_new() {
        let options = ProfileGuidedOptimizationOptions::new(2, 3).unwrap();
        assert_eq!(options.profile_count(), 2);
        assert_eq!(options.maximum_profile_attempts(), 3);
        assert_eq!(options.aggregation_percentile(), 90);
        assert_eq!(options.profile_version(), 0);
        assert_eq!(ProfileGuidedOptimizationOptions::default(), ProfileGuidedOptimizationOptions::new(3, 5).unwrap());
    }

    #[test]
    fn test_profile_guided_optimization_options_new_rejects_unreachable_profiling_policies() {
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
        assert_eq!(options.with_aggregation_percentile(100).unwrap().aggregation_percentile(), 100);
        assert!(matches!(
            options.with_aggregation_percentile(101),
            Err(Error::Compilation(CompilationError::InvalidOptions { reason }))
                if reason == "`percentile` must be in `0..=100`",
        ));
    }

    #[test]
    fn test_profile_guided_optimization_options_with_profile_version() {
        assert_eq!(ProfileGuidedOptimizationOptions::new(1, 1).unwrap().with_profile_version(7).profile_version(), 7);
    }

    #[cfg(feature = "cuda-13")]
    #[test]
    fn test_profile_guided_function_execute() {
        let client = cuda_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let input_type = replicated_vector_type(&mesh, 4);
        let compiled: CompiledFunction<ArrayType, ArrayType> =
            compile(|input| input.sin().unwrap(), input_type.clone(), &session, CompilationOptions::new(mesh.clone()))
                .unwrap();
        let function = compiled.profile_guided(&session, ProfileGuidedOptimizationOptions::new(2, 4).unwrap()).unwrap();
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
        // calls execute the optimized executable. Every call returns the same outputs.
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
        assert_eq!(
            function.phase(),
            ProfileGuidedOptimizationPhase::Optimized { profiles_collected: 2, profile_attempts: 2 }
        );
        assert_eq!(
            function.statistics(),
            ProfileGuidedOptimizationStatistics {
                executions: 4,
                baseline_executions: 2,
                profile_attempts: 2,
                optimized_executions: 2,
                recompilations: 1,
                executable_replacements: 1,
                ..ProfileGuidedOptimizationStatistics::default()
            },
        );
        assert_eq!(function.input_types(), compiled.executable().input_types());
        assert_eq!(function.output_types(), vec![input_type]);
    }

    // Worker of `test_profile_guided_function_execute_on_two_cuda_processes`, which returns immediately unless that
    // test launched it as one of its two ranks. Each rank profiles and recompiles on its own, because the session has
    // no artifact exchange, and rank 0 switches to its optimized executable after its first call while rank 1 switches
    // after its third, so the second and third calls execute the optimized executable on rank 0 and the baseline on
    // rank 1. The function performs three independent all-reduces along `x` with different sizes and reductions, one
    // of which follows two matrix products, so the latency hiding scheduler is free to order them differently in the
    // two executables. Ranks that issued the collectives in different orders would hang or exchange the wrong values.
    #[cfg(feature = "cuda-13")]
    #[test]
    #[ignore = "entry point of a process of a multi-process test"]
    fn test_profile_guided_function_execute_cuda_process_helper() {
        run_as_cuda_rank(|client| {
            let rank = client.process_index().unwrap();
            let devices = client
                .devices()
                .unwrap()
                .iter()
                .map(|device| Device::from_pjrt(device).unwrap())
                .collect::<Vec<_>>();
            let session = Session::builder().client(client).build().unwrap();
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
            let compiled: CompiledFunction<(ArrayType, ArrayType, ArrayType), (ArrayType, ArrayType, ArrayType)> =
                compile(
                    |inputs| {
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
                    },
                    input_types.clone(),
                    &session,
                    CompilationOptions::new(mesh.clone()),
                )
                .unwrap();
            let (profile_count, maximum_profile_attempts) = [(1, 2), (3, 6)][rank];
            let options = ProfileGuidedOptimizationOptions::new(profile_count, maximum_profile_attempts).unwrap();
            let function = compiled.profile_guided(&session, options).unwrap();

            // Every element of the matrix block of rank `r` is `r + 1`, so the cube of each block has the elements
            // `(r + 1)^3 * 384^2` and their sum is `9 * 384^2`. Element `i` of the small input is `7i % 11`, element
            // `i` of the medium input is `13i % 17`, and rank `r` holds the elements `r * size + j` of each of them.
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

            // Rank 0 recompiles during its first call and rank 1 during its third, and every call of either rank
            // returns the same outputs, whichever executable each rank executes.
            let profiling = |profiles| ProfileGuidedOptimizationPhase::Profiling {
                profiles_collected: profiles,
                profile_attempts: profiles,
                profile_in_flight: false,
                last_failure: None,
            };
            let optimized = |profiles| ProfileGuidedOptimizationPhase::Optimized {
                profiles_collected: profiles,
                profile_attempts: profiles,
            };
            let expected_phases = [
                [optimized(1), optimized(1), optimized(1), optimized(1), optimized(1), optimized(1)],
                [profiling(1), profiling(2), optimized(3), optimized(3), optimized(3), optimized(3)],
            ];
            for (call, expected_phase) in expected_phases[rank].iter().enumerate() {
                let (product, small, medium) = function.execute(inputs.clone()).unwrap();
                assert!(read_first_shard::<f32>(client, &product) == expected_product, "call {call}");
                assert_eq!(read_first_shard::<f32>(client, &small), expected_small, "call {call}");
                assert!(read_first_shard::<f32>(client, &medium) == expected_medium, "call {call}");
                assert_eq!(&function.phase(), expected_phase, "call {call}");
            }
            let expected_statistics = [
                ProfileGuidedOptimizationStatistics {
                    executions: 6,
                    baseline_executions: 1,
                    profile_attempts: 1,
                    optimized_executions: 5,
                    recompilations: 1,
                    executable_replacements: 1,
                    ..ProfileGuidedOptimizationStatistics::default()
                },
                ProfileGuidedOptimizationStatistics {
                    executions: 6,
                    baseline_executions: 3,
                    profile_attempts: 3,
                    optimized_executions: 3,
                    recompilations: 1,
                    executable_replacements: 1,
                    ..ProfileGuidedOptimizationStatistics::default()
                },
            ];
            assert_eq!(function.statistics(), expected_statistics[rank]);
        });
    }

    #[cfg(feature = "cuda-13")]
    #[test]
    #[ignore = "requires one CUDA GPU with NCCL multi-rank support and CUDA MPS"]
    fn test_profile_guided_function_execute_on_two_cuda_processes() {
        // The ranks execute different executables of one program for some calls, which communicate through NCCL.
        run_cuda_rank_pair("compilation::profiling::tests::test_profile_guided_function_execute_cuda_process_helper");
    }

    #[test]
    fn test_profile_guided_optimization_statistics_accumulator_snapshot() {
        let statistics = ProfileGuidedOptimizationStatisticsAccumulator::default();
        statistics.executions.fetch_add(3, Ordering::Relaxed);
        statistics.baseline_executions.fetch_add(2, Ordering::Relaxed);
        statistics.profiling_failures.fetch_add(1, Ordering::Relaxed);
        let snapshot = statistics.snapshot();
        assert_eq!(
            snapshot,
            ProfileGuidedOptimizationStatistics {
                executions: 3,
                baseline_executions: 2,
                profiling_failures: 1,
                ..ProfileGuidedOptimizationStatistics::default()
            },
        );
        assert_eq!(snapshot.executions(), 3);
        assert_eq!(snapshot.baseline_executions(), 2);
        assert_eq!(snapshot.profiling_failures(), 1);
        assert_eq!(snapshot.optimized_executions(), 0);
    }

    #[test]
    fn test_profile_guided_optimization_lifecycle_claim_dispatch() {
        let mut lifecycle = ProfileGuidedOptimizationLifecycle::new("baseline");
        let options = ProfileGuidedOptimizationOptions::new(2, 3).unwrap();

        // Only one call at a time owns a profiling attempt, which is counted only once it resolves.
        assert_eq!(lifecycle.claim_dispatch(options), (ProfileGuidedFunctionDispatch::ProfiledBaseline, "baseline"));
        assert_eq!(lifecycle.claim_dispatch(options), (ProfileGuidedFunctionDispatch::Baseline, "baseline"));
        assert_eq!(
            lifecycle.phase,
            ProfileGuidedOptimizationPhase::Profiling {
                profiles_collected: 0,
                profile_attempts: 0,
                profile_in_flight: true,
                last_failure: None,
            },
        );
    }

    #[test]
    fn test_profile_guided_optimization_lifecycle_release_profiling_attempt() {
        let mut lifecycle = ProfileGuidedOptimizationLifecycle::new("baseline");
        let options = ProfileGuidedOptimizationOptions::new(1, 1).unwrap();

        // A released attempt does not consume the budget, so the next call claims a new attempt.
        assert_eq!(lifecycle.claim_dispatch(options), (ProfileGuidedFunctionDispatch::ProfiledBaseline, "baseline"));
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
        assert_eq!(lifecycle.claim_dispatch(options), (ProfileGuidedFunctionDispatch::ProfiledBaseline, "baseline"));
    }

    #[test]
    fn test_profile_guided_optimization_lifecycle_profile_succeeded() {
        let mut lifecycle = ProfileGuidedOptimizationLifecycle::new("baseline");
        let options = ProfileGuidedOptimizationOptions::new(2, 3).unwrap();
        assert_eq!(lifecycle.claim_dispatch(options), (ProfileGuidedFunctionDispatch::ProfiledBaseline, "baseline"));
        assert_eq!(lifecycle.profile_succeeded(PjrtFeedbackDirectedProfile::from_bytes(vec![1]), options), None);
        assert_eq!(lifecycle.claim_dispatch(options), (ProfileGuidedFunctionDispatch::ProfiledBaseline, "baseline"));
        assert_eq!(
            lifecycle.profile_succeeded(PjrtFeedbackDirectedProfile::from_bytes(vec![2]), options),
            Some(vec![
                PjrtFeedbackDirectedProfile::from_bytes(vec![1]),
                PjrtFeedbackDirectedProfile::from_bytes(vec![2]),
            ]),
        );
        assert_eq!(
            lifecycle.phase,
            ProfileGuidedOptimizationPhase::Compiling { profiles_collected: 2, profile_attempts: 2 }
        );
        assert_eq!(lifecycle.profiles, Vec::new());
        assert_eq!(lifecycle.claim_dispatch(options), (ProfileGuidedFunctionDispatch::Baseline, "baseline"));
    }

    #[test]
    fn test_profile_guided_optimization_lifecycle_profile_succeeded_fails_when_attempts_are_exhausted() {
        let mut lifecycle = ProfileGuidedOptimizationLifecycle::new("baseline");
        let options = ProfileGuidedOptimizationOptions::new(2, 2).unwrap();
        assert_eq!(lifecycle.claim_dispatch(options), (ProfileGuidedFunctionDispatch::ProfiledBaseline, "baseline"));
        lifecycle.profiling_failed("first attempt failed".to_string(), options);
        assert_eq!(lifecycle.claim_dispatch(options), (ProfileGuidedFunctionDispatch::ProfiledBaseline, "baseline"));
        assert_eq!(lifecycle.profile_succeeded(PjrtFeedbackDirectedProfile::from_bytes(vec![1]), options), None);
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
        assert_eq!(lifecycle.claim_dispatch(options), (ProfileGuidedFunctionDispatch::Baseline, "baseline"));
    }

    #[test]
    fn test_profile_guided_optimization_lifecycle_profiling_failed() {
        let mut lifecycle = ProfileGuidedOptimizationLifecycle::new("baseline");
        let options = ProfileGuidedOptimizationOptions::new(2, 3).unwrap();

        // A failed attempt is counted and recorded while the budget lasts.
        assert_eq!(lifecycle.claim_dispatch(options), (ProfileGuidedFunctionDispatch::ProfiledBaseline, "baseline"));
        assert_eq!(lifecycle.profile_succeeded(PjrtFeedbackDirectedProfile::from_bytes(vec![1]), options), None);
        assert_eq!(lifecycle.claim_dispatch(options), (ProfileGuidedFunctionDispatch::ProfiledBaseline, "baseline"));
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

        // The failure that exhausts the budget stops profiling and clears the collected profiles.
        assert_eq!(lifecycle.claim_dispatch(options), (ProfileGuidedFunctionDispatch::ProfiledBaseline, "baseline"));
        lifecycle.profiling_failed("second failure".to_string(), options);
        assert_eq!(
            lifecycle.phase,
            ProfileGuidedOptimizationPhase::Failed {
                profiles_collected: 1,
                profile_attempts: 3,
                reason: "second failure".to_string(),
            },
        );
        assert_eq!(lifecycle.profiles, Vec::new());
        assert_eq!(lifecycle.claim_dispatch(options), (ProfileGuidedFunctionDispatch::Baseline, "baseline"));
    }

    #[test]
    fn test_profile_guided_optimization_lifecycle_compilation_succeeded() {
        let mut lifecycle = ProfileGuidedOptimizationLifecycle::new("baseline");
        let options = ProfileGuidedOptimizationOptions::new(1, 1).unwrap();
        assert_eq!(lifecycle.claim_dispatch(options), (ProfileGuidedFunctionDispatch::ProfiledBaseline, "baseline"));
        assert_eq!(
            lifecycle.profile_succeeded(PjrtFeedbackDirectedProfile::from_bytes(vec![1]), options),
            Some(vec![PjrtFeedbackDirectedProfile::from_bytes(vec![1])]),
        );
        lifecycle.compilation_succeeded("optimized");
        assert_eq!(
            lifecycle.phase,
            ProfileGuidedOptimizationPhase::Optimized { profiles_collected: 1, profile_attempts: 1 }
        );
        assert_eq!(lifecycle.claim_dispatch(options), (ProfileGuidedFunctionDispatch::Optimized, "optimized"));
    }

    #[test]
    fn test_profile_guided_optimization_lifecycle_compilation_failed() {
        let mut lifecycle = ProfileGuidedOptimizationLifecycle::new("baseline");
        let options = ProfileGuidedOptimizationOptions::new(1, 2).unwrap();
        assert_eq!(lifecycle.claim_dispatch(options), (ProfileGuidedFunctionDispatch::ProfiledBaseline, "baseline"));
        assert_eq!(
            lifecycle.profile_succeeded(PjrtFeedbackDirectedProfile::from_bytes(vec![1]), options),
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
        assert_eq!(lifecycle.claim_dispatch(options), (ProfileGuidedFunctionDispatch::Baseline, "baseline"));
    }

    #[test]
    fn test_profile_guided_optimization_lifecycle_profile_restored() {
        let mut lifecycle = ProfileGuidedOptimizationLifecycle::new("baseline");
        lifecycle.profile_restored("optimized");
        assert_eq!(
            lifecycle.phase,
            ProfileGuidedOptimizationPhase::Optimized { profiles_collected: 0, profile_attempts: 0 }
        );
        assert_eq!(
            lifecycle.claim_dispatch(ProfileGuidedOptimizationOptions::new(1, 1).unwrap()),
            (ProfileGuidedFunctionDispatch::Optimized, "optimized"),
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
            (ProfileGuidedFunctionDispatch::ProfiledBaseline, "baseline"),
        );
    }

    #[test]
    fn test_profile_exchange_new() {
        let records = Arc::default();
        let follower = TestExchange::new(1, 2, Arc::clone(&records));
        let single = TestExchange::new(0, 1, records);
        let timeout = Duration::from_secs(1);
        let prefer = CompilationArtifactExchangePolicy::PreferSharing { timeout };
        let require = CompilationArtifactExchangePolicy::RequireSharing { timeout };

        // Without an exchange, under a disabled policy, and with a single process, every process keeps its own profile.
        assert!(ProfileExchange::new(None, prefer, b"profile", 0).is_none());
        let disabled = CompilationArtifactExchangePolicy::Disabled;
        assert!(ProfileExchange::new(Some(&follower), disabled, b"profile", 0).is_none());
        assert!(ProfileExchange::new(Some(&single), prefer, b"profile", 0).is_none());

        // An active exchange addresses the profile by its persistent key after a prefix and follows the policy.
        let exchange = ProfileExchange::new(Some(&follower), prefer, b"profile", 0).unwrap();
        assert_eq!(exchange.key, b"RYFT-AGGREGATED-PROFILE-EXCHANGE\0profile".to_vec());
        assert_eq!((exchange.leader, exchange.timeout, exchange.permits_local_fallback), (0, timeout, true));
        let exchange = ProfileExchange::new(Some(&follower), require, b"profile", 0).unwrap();
        assert!(!exchange.permits_local_fallback);
    }

    #[test]
    fn test_profile_exchange_is_leader() {
        let records = Arc::default();
        let first = TestExchange::new(0, 2, Arc::clone(&records));
        let second = TestExchange::new(1, 2, records);
        let policy = CompilationArtifactExchangePolicy::PreferSharing { timeout: Duration::from_secs(1) };
        let is_leader = |handle: &TestExchange, leader: usize| {
            ProfileExchange::new(Some(handle), policy, b"profile", leader).unwrap().is_leader()
        };
        assert!(is_leader(&first, 0));
        assert!(!is_leader(&second, 0));
        assert!(!is_leader(&first, 1));
        assert!(is_leader(&second, 1));
    }

    #[test]
    fn test_profile_exchange_publish() {
        let records = Arc::new(Mutex::new(HashMap::new()));
        let leader = TestExchange::new(0, 2, Arc::clone(&records));
        let failing = TestExchange { publish_fails: true, ..TestExchange::new(0, 2, Arc::clone(&records)) };
        let timeout = Duration::from_secs(1);
        let prefer = CompilationArtifactExchangePolicy::PreferSharing { timeout };
        let require = CompilationArtifactExchangePolicy::RequireSharing { timeout };
        let publish = |handle: &TestExchange, policy, profile: &[u8]| {
            ProfileExchange::new(Some(handle), policy, b"p", 0).unwrap().publish(profile)
        };

        // A published profile is stored under the exchange key of the profile.
        assert_eq!(publish(&leader, require, &[1, 2]), Ok(()));
        assert_eq!(
            records.lock().unwrap().clone(),
            HashMap::from([(b"RYFT-AGGREGATED-PROFILE-EXCHANGE\0p".to_vec(), Ok(vec![1, 2]))]),
        );

        // A failed publication is ignored when the followers may fall back to their own profiles.
        assert_eq!(publish(&failing, prefer, &[3]), Ok(()));
        assert_eq!(
            publish(&failing, require, &[3]),
            Err(Error::from(ProgramError::InvalidArgument {
                message: "profile exchange requirement was not satisfied: publishing the profile failed: \
                          compilation artifact exchange failed: expected publish failure"
                    .to_string(),
            })),
        );
    }

    #[test]
    fn test_profile_exchange_publish_failure() {
        let records = Arc::new(Mutex::new(HashMap::new()));
        let leader = TestExchange::new(0, 2, Arc::clone(&records));
        let follower = TestExchange::new(1, 2, Arc::clone(&records));
        let failing = TestExchange { publish_fails: true, ..TestExchange::new(0, 2, Arc::clone(&records)) };
        let timeout = Duration::from_secs(1);
        let prefer = CompilationArtifactExchangePolicy::PreferSharing { timeout };
        let require = CompilationArtifactExchangePolicy::RequireSharing { timeout };
        let leader = ProfileExchange::new(Some(&leader), require, b"p", 0).unwrap();
        let failing = ProfileExchange::new(Some(&failing), require, b"p", 0).unwrap();

        // A published failure stops a follower from waiting, which then falls back to its own profile unless the
        // policy requires sharing.
        assert_eq!(leader.publish_failure("recompilation failed"), Ok(()));
        assert_eq!(ProfileExchange::new(Some(&follower), prefer, b"p", 0).unwrap().resolve(vec![2]), Ok(vec![2]));
        assert_eq!(
            ProfileExchange::new(Some(&follower), require, b"p", 0).unwrap().resolve(vec![2]),
            Err(Error::from(ProgramError::InvalidArgument {
                message: "profile exchange requirement was not satisfied: compilation artifact exchange failed: \
                          recompilation failed"
                    .to_string(),
            })),
        );

        // The first record for a key stays authoritative, so a later profile does not replace the failure.
        assert_eq!(leader.publish(&[1]), Ok(()));
        assert_eq!(
            records.lock().unwrap().clone(),
            HashMap::from([(b"RYFT-AGGREGATED-PROFILE-EXCHANGE\0p".to_vec(), Err("recompilation failed".to_string()))]),
        );

        // A failed publication is returned to the caller.
        assert_eq!(
            failing.publish_failure("recompilation failed"),
            Err(CompilationArtifactExchangeError::Failed { message: "expected publish failure".to_string() }),
        );
    }

    #[test]
    fn test_profile_exchange_resolve() {
        let records = Arc::default();
        let leader = TestExchange::new(0, 2, Arc::clone(&records));
        let follower = TestExchange::new(1, 2, Arc::clone(&records));
        let timeout = Duration::from_secs(1);
        let prefer = CompilationArtifactExchangePolicy::PreferSharing { timeout };
        let require = CompilationArtifactExchangePolicy::RequireSharing { timeout };
        let resolve = |handle: &TestExchange, policy, profile: Vec<u8>| {
            ProfileExchange::new(Some(handle), policy, b"p", 0).unwrap().resolve(profile)
        };

        // A follower that receives no profile in time recompiles with its own profile when the policy prefers sharing,
        // and fails when it requires sharing.
        assert_eq!(resolve(&follower, prefer, vec![2]), Ok(vec![2]));
        assert_eq!(
            resolve(&follower, require, vec![2]),
            Err(Error::from(ProgramError::InvalidArgument {
                message: "profile exchange requirement was not satisfied: process 0 published no profile within 1s"
                    .to_string(),
            })),
        );

        // The leader recompiles with its own profile and publishes it, and followers then recompile with it as well.
        assert_eq!(resolve(&leader, require, vec![1]), Ok(vec![1]));
        assert_eq!(resolve(&follower, prefer, vec![2]), Ok(vec![1]));
        assert_eq!(resolve(&follower, require, vec![2]), Ok(vec![1]));

        // A leader whose publication fails still recompiles with its own profile unless the policy requires sharing.
        let failing = TestExchange { publish_fails: true, ..TestExchange::new(0, 2, records) };
        assert_eq!(resolve(&failing, prefer, vec![3]), Ok(vec![3]));
        assert_eq!(
            resolve(&failing, require, vec![3]),
            Err(Error::from(ProgramError::InvalidArgument {
                message: "profile exchange requirement was not satisfied: publishing the profile failed: \
                          compilation artifact exchange failed: expected publish failure"
                    .to_string(),
            })),
        );
    }

    // Worker of `test_profile_exchange_resolve_between_two_cpu_processes`, which returns immediately unless that test
    // launched it as one of its two processes.
    #[test]
    #[ignore = "entry point of a process of a multi-process test"]
    fn test_profile_exchange_resolve_cpu_process_helper() {
        let Some((process_index, address)) = test_process() else {
            return;
        };
        let runtime = DistributedRuntime::initialize(&load_cpu_plugin().unwrap(), &address, 2, process_index).unwrap();
        let exchange = runtime.new_compilation_artifact_exchange();
        let policy = CompilationArtifactExchangePolicy::RequireSharing { timeout: Duration::from_secs(10) };
        let profile_exchange = ProfileExchange::new(Some(exchange.as_ref()), policy, b"profile", 0).unwrap();

        // Each process aggregated a different profile, and both recompile with the profile of process zero.
        assert_eq!(profile_exchange.resolve(vec![process_index as u8; 4]), Ok(vec![0; 4]));

        // The leader keeps the coordination service alive until the follower has received the profile.
        let acknowledgement = b"ryft/test/aggregated-profile-received";
        if process_index == 0 {
            runtime.key_value_store().get(acknowledgement, Duration::from_secs(10)).unwrap();
        } else {
            runtime.key_value_store().put(acknowledgement, b"ready").unwrap();
        }
    }

    #[test]
    fn test_profile_exchange_resolve_between_two_cpu_processes() {
        run_cpu_processes("compilation::profiling::tests::test_profile_exchange_resolve_cpu_process_helper", 2);
    }

    #[test]
    fn test_validate_profile_guided_platform() {
        assert!(matches!(validate_profile_guided_platform("cuda"), Ok(())));
        assert!(matches!(validate_profile_guided_platform("ROCm"), Ok(())));
        assert!(matches!(
            validate_profile_guided_platform("cpu"),
            Err(Error::Compilation(CompilationError::InvalidOptions { reason }))
                if reason == "profile-guided optimization requires a CUDA or ROCm PJRT platform, but found `cpu`",
        ));
    }

    #[test]
    fn test_persistent_profile_key() {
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
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap()
        .into_inner()
        .lower(&session)
        .unwrap()
        .lowered_program()
        .clone();
        let options = ProfileGuidedOptimizationOptions::new(2, 3).unwrap();
        let key = |options| persistent_profile_key(&cached_session, &lowered_program, options).unwrap().unwrap();

        // Profiles are neither persisted nor exchanged without a disk cache or an active artifact exchange.
        assert_eq!(persistent_profile_key(&session, &lowered_program, options).unwrap(), None);

        // The key follows the persistent key of the baseline program with the options that determine the profile.
        let baseline_key = lowered_program.persistent_compilation_key().unwrap();
        let mut expected = b"RYFT-AGGREGATED-PROFILE\0".to_vec();
        expected.extend_from_slice(&(baseline_key.len() as u64).to_le_bytes());
        expected.extend_from_slice(baseline_key.as_slice());
        expected.extend_from_slice(&2u64.to_le_bytes());
        expected.push(90);
        expected.extend_from_slice(&0i64.to_le_bytes());
        assert_eq!(key(options), expected);

        // The attempt budget does not change the aggregated profile, so it does not change the key either.
        assert_eq!(key(ProfileGuidedOptimizationOptions::new(2, 5).unwrap()), expected);
        assert_ne!(key(ProfileGuidedOptimizationOptions::new(3, 5).unwrap()), expected);
        assert_ne!(key(options.with_aggregation_percentile(50).unwrap()), expected);
        assert_ne!(key(options.with_profile_version(1)), expected);
    }
}
