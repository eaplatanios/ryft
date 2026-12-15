//! Qualifies staged array programs against an ordinary XLA reference, measures them on the same inputs, and publishes
//! a warmed executable. A region can contain one kernel, several calls with private intermediates, or ordinary
//! operations. No fallback is attempted after a submission failure.
//!
//! Use [`Session::kernel_environment`] to bind the contract to the runtime and device mesh. Use one [`KernelTuner`] per
//! device for both schedule and region measurements. Pass each selected schedule as a separate [`KernelRegion`] with
//! its own compiler binding. [`KernelTuner::prepare_contract`] takes the gate once and runs all trials under one
//! deadline. [`KernelCatalog::select`] subsequently needs neither the tuner nor the tracing closures.

use std::collections::HashMap;
use std::ops::RangeInclusive;
use std::panic::Location;
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use ryft_core::programs::serialization::SerializationEncoder;
use ryft_core::{
    Array as HostArray, ArrayOperation, CompilationCacheDomain, CompilationTracer, DeviceMesh, ExecutableFunction,
    Execution, LoweredFunction, ProgramError, RegionKey, StagedFunction, Typed,
};
use ryft_kernels::{
    KernelCallContext, KernelCatalog, KernelCompilerReport, KernelContract, KernelDefinition, KernelEnvironment,
    KernelExecutionKey, KernelOperation, KernelPattern, KernelTuningKey, KernelVariant, NoKernelExtension,
};

use crate::arrays::host::dense_host_value_bytes;
use crate::kernels::staging::{KernelCompilerBinding, KernelExecutionFacts, definition_from_body};
use crate::kernels::tuning::{
    KernelTuner, KernelTuningBudget, KernelTuningError, MAXIMUM_IDENTITY_BYTES, MAXIMUM_RECORD_BYTES,
    MAXIMUM_TOTAL_SAMPLES, upper_median,
};
use crate::kernels::{CustomCallOperationKernelExtension, outlining, validate_kernel_effects};
use crate::{Array, CompilationOptions, Constant, Error, Operation, Session, Type, Value};

impl Session {
    /// Returns the [`KernelEnvironment`] for a [`KernelContract`] on `mesh`. The returned environment retains the
    /// supplied mesh and identifies the runtime and devices of this session in mesh order. It can be shared by
    /// candidates with different compiler bindings and by the ordinary reference implementation.
    ///
    /// This queries the session's [`Target`](crate::Target) without compiling a kernel or changing the default mesh.
    /// [`KernelTuner::prepare_contract`] checks the environment again before qualifying candidates.
    ///
    /// # Errors
    ///
    /// Returns an error if the session cannot query its target, a device is missing from that target or the
    /// [`KernelExecutionFacts`] cannot be encoded as a [`KernelExecutionKey`].
    pub fn kernel_environment(&self, mesh: &DeviceMesh) -> Result<KernelEnvironment, Error> {
        let facts = KernelExecutionFacts::from_target(self.target()?, mesh)?;
        let execution = facts.execution_key()?;
        Ok(KernelEnvironment::Device { mesh: mesh.clone(), execution })
    }
}

impl KernelTuner {
    /// Qualifies the reference and alternatives, then replaces the catalog with warmed programs for this contract.
    /// The reference comes first in the report and wins ties. A different contract or generation never inherits a
    /// previous executable by label. Repeated [`KernelCatalog::select`] calls operate on warmed programs.
    ///
    /// The compiler binding verifies each portable call once for its report, admission and code generation key.
    /// Equivalent regions can share a trial only if every corresponding pair of calls has matching
    /// [tuning keys](KernelCompilerReport::tuning_key). A missing key keeps distinct requests separate.
    /// Lowering independently verifies the staged calls before compilation.
    ///
    /// Each seed is a complete input snapshot. Supply a seed for each relevant mask, routing pattern, proposed
    /// write or rejected speculation. Qualification runs every seed. Samples cycle through the seeds in order.
    /// Read-only inputs remain resident. Fresh copies of mutable inputs are part of every timed invocation.
    /// All writes must be functional array results. This API does not admit external state or distributed work.
    ///
    /// If the tuner has a [`DiskCache`](ryft_core::DiskCache), a compatible complete record can skip measurement.
    /// Live admission and lowering precede lookup. The session's separate executable cache handles compilation and
    /// reload. Both the reference and the chosen executable must reproduce the qualified outputs before publication.
    ///
    /// # Parameters
    ///
    ///   - `session`: Owner of the device client, executable cache, and required runtime providers.
    ///   - `contract`: Versioned computation, environment, placement, permitted updates and result tolerances.
    ///   - `reference`: Ordinary array computation with no native kernels.
    ///   - `alternatives`: Proposed implementations in tie-breaking order.
    ///   - `seeds`: Nonempty sequence of full host snapshots in input order.
    ///   - `options`: Shared search budget, workload identity and deployment limits.
    ///   - `cancelled`: Cooperative stop signal, checked again after each completed submission.
    ///   - `catalog`: Catalog to replace on success. Only programs for this contract are published.
    ///   - `generation`: New generation, strictly greater than the catalog's current generation.
    ///
    /// # Errors
    ///
    /// Returns [`KernelTuningError`] for invalid contracts, custom policies, a stale generation, an invalid reference,
    /// no eligible implementation, cancellation, timeout, storage or execution failure. The report records rejected
    /// alternatives. A submitted invocation is always drained, even on cancellation. Errors preserve the catalog.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_contract<'o>(
        &self,
        session: &Session,
        contract: &KernelContract,
        reference: KernelRegion<'o>,
        alternatives: Vec<KernelRegion<'o>>,
        seeds: &[Vec<HostArray>],
        options: &KernelSelectionOptions,
        cancelled: &AtomicBool,
        catalog: &mut KernelCatalog<PreparedKernel>,
        generation: u64,
    ) -> Result<KernelSelectionReport, KernelTuningError> {
        // Share one deadline and one device gate across staging, qualification and measurement. A concurrent
        // schedule search on this tuner would otherwise interfere with the timings.
        let started = Instant::now();
        options.budget.validate_progress(cancelled, started)?;
        let _guard = self.enter()?;

        if generation <= catalog.generation() {
            return Err(KernelTuningError::Invalid { message: "replacement generation must increase".into() });
        }

        // Each candidate, including the reference, may run every seed. Bound the total without multiplying two
        // caller-supplied counts.
        if alternatives.len() >= options.budget.maximum_candidates()
            || seeds.is_empty()
            || seeds.len() > MAXIMUM_TOTAL_SAMPLES / (alternatives.len() + 1)
            || options.expected.as_ref().is_some_and(|expected| expected.len() != seeds.len())
            || options.occupancy.is_empty()
            || options.call_count == Some(0)
            || options.environment.is_empty()
            || options.environment.len() > MAXIMUM_IDENTITY_BYTES
        {
            return Err(KernelTuningError::Invalid {
                message: "invalid contract search limits, seeds, or environment".into(),
            });
        }

        contract
            .validate_comparison()
            .map_err(|error| KernelTuningError::Invalid { message: error.to_string() })?;

        let KernelEnvironment::Device { mesh, execution } = contract.environment() else {
            return Err(KernelTuningError::Invalid {
                message: "contract selection requires a device environment".into(),
            });
        };

        // The contract can outlive the session that created it. Resolve its devices against this client before
        // using either the compiler binding or cached measurements.
        let facts = KernelExecutionFacts::from_target(
            session.target().map_err(KernelTuningError::from_execution_error)?,
            mesh,
        )?;

        if mesh.devices().len() != 1 || facts.execution_key()? != *execution {
            return Err(KernelTuningError::Invalid {
                message: "contract requires one device matching the live execution facts".into(),
            });
        }

        let mut search = Search {
            session: session.with_device_mesh(mesh.clone()),
            contract,
            options,
            facts,
            started,
            cancelled,
            compilations: 0,
            bytes: 0,
            admitted: Vec::new(),
        };

        // Reserve the compilation budget for explicit proposals first, even if the caller put discovery first.
        // Restore declaration order for measurements, tie breaking, diagnostics and cache validation.
        let mut proposals = std::iter::once(reference).chain(alternatives).enumerate().collect::<Vec<_>>();
        proposals[1..].sort_by_key(|(_, region)| matches!(region.implementation, Implementation::Discovery(_)));
        let mut staged = Vec::<StagedRegion>::with_capacity(proposals.len());
        for (index, region) in proposals {
            if region.name.trim().is_empty() || staged.iter().any(|other| other.report.name == region.name) {
                return Err(KernelTuningError::Invalid {
                    message: "empty or duplicate contract implementation name".into(),
                });
            }

            search.check()?;

            let binding = match &region.implementation {
                Implementation::Discovery(binding) => {
                    Some((hex::encode(Sha256::digest(binding.configuration())), binding.maximum_programs()))
                }
                _ => None,
            };

            let (mut report, lowering) = search.stage(region, &staged)?;

            if let Some(binding) = binding {
                // Share the compiler artifact with an explicit kernel. The measurement additionally depends
                // on the proof, source program and binding, even when the pattern or compiler rejects the proposal.
                let key = (outlining::VERSION, &staged[0].report.identity, report.pattern, binding, &report.identity);
                report.identity = hex::encode(Sha256::digest(serde_json::to_vec(&key)?));
            }

            if lowering.is_some() && staged.iter().any(|other| other.report.identity == report.identity) {
                return Err(KernelTuningError::Invalid {
                    message: "duplicate contract implementation identity".into(),
                });
            }

            staged.push(StagedRegion { index, report, lowering });
        }

        staged.sort_unstable_by_key(|region| region.index);
        let (candidates, lowerings): (Vec<_>, Vec<_>) =
            staged.into_iter().map(|region| (region.report, region.lowering)).unzip();

        // Look up timings only after staging has established which proposals the current compilers admit.
        let identity = search.identity(&candidates, seeds, execution)?;
        search.check()?;

        let mut record = Record { identity, candidates, winner: 0 };

        let cached = match self.cache() {
            Some(cache) if !options.refresh => cache.get_auxiliary(NAMESPACE, record.identity.as_bytes())?,
            _ => None,
        };

        let cache_hit = cached.is_some();
        if let Some(bytes) = cached {
            if bytes.len() > MAXIMUM_RECORD_BYTES {
                return Err(KernelTuningError::Invalid { message: "contract record exceeds size limit".into() });
            }

            let mut stored: Record = serde_json::from_slice(&bytes)?;
            stored.validate(&record, options)?;

            // Moving a declaration leaves the measurements valid. Diagnostics should point to the current call site.
            for (report, current) in stored.candidates.iter_mut().zip(record.candidates) {
                report.location = current.location;
            }

            record = stored;
        }

        let next = search.run(&mut record, lowerings, seeds, generation, cache_hit)?;
        search.check()?;

        if !cache_hit && let Some(cache) = self.cache() {
            let bytes = serde_json::to_vec(&record)?;
            if bytes.len() > MAXIMUM_RECORD_BYTES {
                return Err(KernelTuningError::Invalid { message: "contract record exceeds size limit".into() });
            }

            search.check()?;
            cache.put_auxiliary(NAMESPACE, record.identity.as_bytes(), &bytes)?;
        }

        // The generation check above remains valid through the exclusive borrow. No failed preparation or cache write
        // can expose a partly populated replacement or displace an older executable.
        catalog.replace(next).map_err(|error| KernelTuningError::Invalid { message: error.to_string() })?;

        Ok(KernelSelectionReport { record, cache_hit })
    }
}

/// The trace runs once per preparation. It can borrow definitions owned by the caller.
type Trace<'o> =
    Box<dyn FnOnce(Vec<CompilationTracer<Session>>) -> Result<Vec<CompilationTracer<Session>>, ProgramError> + 'o>;

/// Verify both explicit and generated kernels before exposing them to the staging context.
fn kernel_trace<'o>(
    contract: &KernelContract,
    definition: &'o KernelDefinition,
) -> Result<Trace<'o>, KernelTuningError> {
    let verified = definition.verify().map_err(|error| KernelTuningError::Invalid { message: error.to_string() })?;
    contract
        .validate_kernel(&verified)
        .map_err(|error| KernelTuningError::Invalid { message: error.to_string() })?;
    Ok(Box::new(move |inputs| {
        let context = inputs
            .first()
            .ok_or_else(|| ProgramError::InvalidArgument {
                message: "a nullary kernel requires an explicit tracing context".into(),
            })?
            .context();
        context.call_kernel(definition, &inputs)
    }))
}

/// How to obtain a region once the ordinary program and live device are known.
enum Implementation<'o> {
    /// Traces the caller's function once on the contract inputs using the supplied compilation options.
    Function(CompilationOptions, Trace<'o>),

    /// Stages a single call to the caller's portable kernel with the contract inputs in signature order.
    Kernel(CompilationOptions, &'o KernelDefinition),

    /// Derives a kernel from the entire staged reference and pairs its compilation options with the supplied binding.
    Discovery(KernelCompilerBinding),

    /// Records why the tuner should exclude this region without tracing it.
    Unsupported(String),
}

/// A proposed implementation of a contract. The first region of a search is always the ordinary reference.
/// Other regions may use a different number of kernels or none at all. Every visible update must be returned
/// as an array and identified by [`Self::with_aliases`].
pub struct KernelRegion<'o> {
    /// Name used in diagnostics and catalog entries. It must be unique within the search.
    name: String,

    /// Call site where the author declared this region, including an unsupported alternative.
    location: &'static Location<'static>,

    /// Public state updates as pairs of output and input indices. Each output replaces the corresponding input.
    aliases: Vec<(usize, usize)>,

    /// Consumed once under the tuner gate.
    implementation: Implementation<'o>,
}

impl<'o> KernelRegion<'o> {
    /// Defers tracing until the tuner holds the device gate. The supplied function receives the contract's inputs
    /// in signature order. Its result contains all public outputs, including new versions of mutable inputs.
    /// A native kernel requires an explicit [`CompilationOptions::with_kernel_compiler_binding`].
    #[track_caller]
    pub fn new<F>(name: impl Into<String>, options: CompilationOptions, function: F) -> Self
    where
        F: 'o + FnOnce(Vec<CompilationTracer<Session>>) -> Result<Vec<CompilationTracer<Session>>, ProgramError>,
    {
        Self {
            name: name.into(),
            location: Location::caller(),
            aliases: Vec::new(),
            implementation: Implementation::Function(options, Box::new(function)),
        }
    }

    /// Stages a single portable definition and takes its output-to-input alias map from the call itself.
    #[track_caller]
    pub fn kernel(name: impl Into<String>, options: CompilationOptions, definition: &'o KernelDefinition) -> Self {
        Self {
            name: name.into(),
            location: Location::caller(),
            aliases: definition.operation().aliases(),
            implementation: Implementation::Kernel(options, definition),
        }
    }

    /// Requests an alternative derived from the entire ordinary reference, using its compilation options and the
    /// supplied compiler binding. Each request occupies one candidate slot. A match still needs compiler admission,
    /// numerical qualification and timing.
    ///
    /// Use [`KernelCandidateReport::pattern`] to inspect the recognized computation and
    /// [`KernelCandidateReport::rejection`] for a missed or excluded proposal. If the reference has already been
    /// transformed, only the final staged program is considered. The original trace runs once.
    #[track_caller]
    pub fn discover(name: impl Into<String>, binding: KernelCompilerBinding) -> Self {
        Self {
            name: name.into(),
            location: Location::caller(),
            aliases: Vec::new(),
            implementation: Implementation::Discovery(binding),
        }
    }

    /// Records a known exclusion, such as an unavailable compiler, without running a tracing closure.
    #[track_caller]
    pub fn unsupported(name: impl Into<String>, reason: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            location: Location::caller(),
            aliases: Vec::new(),
            implementation: Implementation::Unsupported(reason.into()),
        }
    }

    /// Declares the public updates of an ordinary or composite region as `(output, input)` pairs.
    /// Updates private to the region do not belong here.
    pub fn with_aliases(mut self, aliases: Vec<(usize, usize)>) -> Self {
        self.aliases = aliases;
        self
    }
}

/// Qualification inputs and deployment constraints. Candidate count includes the reference and every schedule.
/// Limits apply to this entire preparation rather than restarting for each definition.
#[derive(Debug)]
pub struct KernelSelectionOptions {
    /// Candidate and time limits for the whole search, with warmup and sample counts for each measured region.
    budget: KernelTuningBudget,

    /// Caller-supplied identity of the workload and runtime settings that the session cannot infer.
    environment: Vec<u8>,

    /// Independent results for checking the ordinary reference, in seed order and then contract output order.
    expected: Option<Vec<Vec<HostArray>>>,

    /// Inclusive range of active work item counts covered by the seeds and accepted by the published variants.
    occupancy: RangeInclusive<usize>,

    /// Maximum total number of kernel calls admitted for lowering and executables requested from the session.
    compilation_limit: usize,

    /// Maximum combined size in bytes of the executables serialized during preparation.
    artifact_limit: u64,

    /// Maximum temporary device storage in bytes for any one published executable.
    scratch_limit: u64,

    /// Largest acceptable 95th percentile of the measured invocation durations.
    latency_limit: Duration,

    /// Largest acceptable preparation time for a published implementation.
    startup_limit: Duration,

    /// Number of invocations over which to amortize startup cost. [`None`] ranks by steady-state latency alone.
    call_count: Option<u64>,

    /// Whether to repeat timing even when the cache contains measurements for this search.
    refresh: bool,
}

impl KernelSelectionOptions {
    /// Creates a fixed-membership, uncaptured search for occupancy one. Identify the workload, software versions,
    /// driver, ordinary precision choices and any runtime settings outside the session in `environment`.
    /// The coordinator also fingerprints the actual inputs, ordered lowerings and live target.
    #[inline]
    pub fn new(budget: KernelTuningBudget, environment: impl Into<Vec<u8>>) -> Self {
        Self {
            budget,
            environment: environment.into(),
            expected: None,
            occupancy: 1..=1,
            compilation_limit: usize::MAX,
            artifact_limit: u64::MAX,
            scratch_limit: u64::MAX,
            latency_limit: Duration::MAX,
            startup_limit: Duration::MAX,
            call_count: None,
            refresh: false,
        }
    }

    /// Checks the ordinary execution against independent expected results for every seed before timing.
    /// Without this check the caller designates the ordinary implementation itself as the oracle.
    #[inline]
    pub fn with_expected(mut self, expected: Vec<Vec<HostArray>>) -> Self {
        self.expected = Some(expected);
        self
    }

    /// Sets the occupancies covered by these seeds. Publication accepts only requests inside these bounds.
    #[inline]
    pub fn with_occupancy(mut self, occupancy: RangeInclusive<usize>) -> Self {
        self.occupancy = occupancy;
        self
    }

    /// Limits combined compiler admissions, charging each scheduled kernel call and each whole XLA executable.
    #[inline]
    pub fn with_compilation_limit(mut self, limit: usize) -> Self {
        self.compilation_limit = limit;
        self
    }

    /// Limits the sum of serialized executable sizes across the search, in bytes.
    #[inline]
    pub fn with_artifact_limit(mut self, limit: u64) -> Self {
        self.artifact_limit = limit;
        self
    }

    /// Excludes regions requiring more than `limit` temporary device bytes.
    #[inline]
    pub fn with_scratch_limit(mut self, limit: u64) -> Self {
        self.scratch_limit = limit;
        self
    }

    /// Excludes regions whose measured 95th percentile exceeds `limit`.
    #[inline]
    pub fn with_latency_limit(mut self, limit: Duration) -> Self {
        self.latency_limit = limit;
        self
    }

    /// Excludes regions whose preparation cost exceeds `limit`.
    #[inline]
    pub fn with_startup_limit(mut self, limit: Duration) -> Self {
        self.startup_limit = limit;
        self
    }

    /// Ranks by preparation time plus `count` times median latency for a short deployment. Zero is invalid.
    /// The default ranks by the steady-state median only.
    #[inline]
    pub fn with_call_count(mut self, count: u64) -> Self {
        self.call_count = Some(count);
        self
    }

    /// Forces new measurements while retaining the previous record if the search fails.
    #[inline]
    pub fn with_refresh(mut self, refresh: bool) -> Self {
        self.refresh = refresh;
        self
    }
}

/// Diagnostics for one implementation, including a rejected one. Timing samples exclude qualification readback
/// and include submission, completion and any required reset of mutable inputs.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KernelCandidateReport {
    /// Name of the proposed [`KernelRegion`], retained even if the search rejected it.
    name: String,

    /// SHA-256 digest of the lowering and its kernel calls. Before lowering, this identifies the definitions
    /// inspected so far or the reason the search could not inspect any.
    identity: String,

    /// Declaration site in the current process. Cache hits use the location from the current proposal.
    #[serde(skip)]
    location: String,

    /// Computation recognized in the ordinary reference, before the compiler admits the generated definition.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pattern: Option<KernelPattern>,

    /// Digests of the code generation keys for admitted kernel calls, in program order.
    configuration: Vec<String>,

    /// Compiler decisions in program order, including those for a call that failed admission.
    compiler_reports: Vec<KernelCompilerReport>,

    /// Host time spent staging, lowering and obtaining the executable, including compilation cache lookup.
    compile_time: Duration,

    /// Preparation cost for ranking a measured region, including compilation, qualification and warmup.
    /// Timed invocations are excluded.
    startup: Duration,

    /// Serialized executable size in bytes, or zero if the search never obtained an executable.
    artifact_bytes: u64,

    /// Temporary device storage in bytes reported by the executable, or zero before compilation.
    scratch_bytes: u64,

    /// Invocation durations in submission order, including resets of mutable inputs and waiting for completion.
    samples: Vec<Duration>,

    /// Reason for excluding this candidate, or [`None`] if it remains eligible.
    rejection: Option<String>,
}

impl KernelCandidateReport {
    /// Returns the label supplied by the author.
    #[inline]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns the pattern recognized for an automatic proposal, including a match later rejected by the
    /// compiler or qualification. Explicit implementations and missed patterns return [`None`].
    #[inline]
    pub fn pattern(&self) -> Option<KernelPattern> {
        self.pattern
    }

    /// Returns the SHA-256 digest of the region's compilation contract, independently of its label.
    #[inline]
    pub fn identity(&self) -> &str {
        &self.identity
    }

    /// Returns the declaration site in the current process, including when measurements came from disk.
    #[inline]
    pub fn location(&self) -> &str {
        &self.location
    }

    /// Returns the digest of each participating kernel's code generation key in program order.
    #[inline]
    pub fn configuration(&self) -> &[String] {
        &self.configuration
    }

    /// Returns the compiler decisions for each participating kernel in program order.
    #[inline]
    pub fn compiler_reports(&self) -> &[KernelCompilerReport] {
        &self.compiler_reports
    }

    /// Returns the time spent lowering and obtaining the executable, including any cache lookup.
    #[inline]
    pub fn compile_time(&self) -> Duration {
        self.compile_time
    }

    /// Returns preparation time, including qualification and warmup.
    #[inline]
    pub fn startup(&self) -> Duration {
        self.startup
    }

    /// Returns the serialized executable size in bytes, or zero for a region rejected before compilation.
    #[inline]
    pub fn artifact_bytes(&self) -> u64 {
        self.artifact_bytes
    }

    /// Returns the temporary device storage reported by the executable.
    #[inline]
    pub fn scratch_bytes(&self) -> u64 {
        self.scratch_bytes
    }

    /// Returns the measured invocation durations in submission order.
    #[inline]
    pub fn samples(&self) -> &[Duration] {
        &self.samples
    }

    /// Returns the exclusion reason, if any.
    #[inline]
    pub fn rejection(&self) -> Option<&str> {
        self.rejection.as_deref()
    }

    /// Returns the upper median when measurements are available.
    #[inline]
    pub fn median(&self) -> Option<Duration> {
        (!self.samples.is_empty()).then(|| upper_median(&self.samples))
    }

    /// Returns the nearest-rank 95th percentile when measurements are available.
    #[inline]
    pub fn p95(&self) -> Option<Duration> {
        let mut sorted = self.samples.clone();
        sorted.sort_unstable();

        // Ranks start at one. A rank of zero means the proposal has no samples.
        sorted.get((sorted.len() * 95).div_ceil(100).checked_sub(1)?).copied()
    }

    /// Deployment filters take precedence over median latency.
    fn limit(&self, options: &KernelSelectionOptions) -> Option<&'static str> {
        if self.scratch_bytes > options.scratch_limit {
            Some("temporary storage exceeds the limit")
        } else if self.startup > options.startup_limit {
            Some("preparation exceeds the limit")
        } else if self.p95().is_some_and(|p95| p95 > options.latency_limit) {
            Some("95th percentile exceeds the limit")
        } else {
            None
        }
    }
}

/// A complete measurement record in reference-first order.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Record {
    /// Digest of the contract, ordered proposals, workload, seeds, expected results and search limits.
    identity: String,

    /// Reports for the ordinary reference followed by every alternative in declaration order, including rejections.
    candidates: Vec<KernelCandidateReport>,

    /// Index of the highest ranked eligible candidate, checked again when loading a cached record.
    winner: usize,
}

impl Record {
    /// Ranks qualified implementations by median latency including any amortized startup cost. The 95th percentile
    /// breaks ties, followed by declaration order.
    fn best(&self, options: &KernelSelectionOptions) -> Result<usize, KernelTuningError> {
        self.candidates
            .iter()
            .enumerate()
            .filter(|(_, report)| report.rejection.is_none() && !report.samples.is_empty())
            .min_by_key(|(_, report)| {
                // All candidates share a denominator. Comparing remainders preserves subnanosecond differences
                // without multiplying each median by a potentially large call count.
                let startup = report.startup.as_nanos();
                let (whole, remainder) = options
                    .call_count
                    .map_or((0, 0), |count| (startup / u128::from(count), startup % u128::from(count)));
                (report.median().unwrap().as_nanos() + whole, remainder, report.p95())
            })
            .map(|(index, _)| index)
            .ok_or_else(|| KernelTuningError::Invalid {
                message: "no qualified implementation satisfies the deployment limits".into(),
            })
    }

    /// Validate the complete record before indexing any winner or reusing its measurements.
    fn validate(&self, live: &Self, options: &KernelSelectionOptions) -> Result<(), KernelTuningError> {
        let stale = || KernelTuningError::Invalid { message: "stale or inconsistent contract record".into() };
        if self.identity != live.identity || self.candidates.len() != live.candidates.len() {
            return Err(stale());
        }

        let mut elapsed = Duration::ZERO;
        let mut bytes = 0u64;
        for (index, (stored, proposal)) in self.candidates.iter().zip(&live.candidates).enumerate() {
            // Live admission failures must agree. A proposal that passed admission may still have failed
            // qualification before timing. Measured proposals must reproduce the same deployment decision.
            if stored.name != proposal.name
                || stored.identity != proposal.identity
                || stored.pattern != proposal.pattern
                || stored.configuration != proposal.configuration
                || stored.compiler_reports != proposal.compiler_reports
                || proposal.rejection.is_some() && stored.rejection != proposal.rejection
                || stored.rejection.as_ref().is_some_and(|reason| reason.trim().is_empty())
                || stored.samples.is_empty() && (stored.rejection.is_none() || index == 0)
                || !stored.samples.is_empty()
                    && (stored.samples.len() != options.budget.repeats()
                        || stored.artifact_bytes == 0
                        || stored.compile_time > stored.startup
                        || stored.limit(options) != stored.rejection.as_deref())
            {
                return Err(stale());
            }

            bytes = bytes.checked_add(stored.artifact_bytes).ok_or_else(stale)?;

            for duration in stored.samples.iter().chain([&stored.startup]) {
                elapsed = elapsed.checked_add(*duration).ok_or_else(stale)?;
            }
        }

        // Reconstruct the totals and winner before using the stored index to choose which programs to compile.
        if bytes > options.artifact_limit
            || elapsed >= options.budget.maximum_time()
            || self.winner != self.best(options)?
        {
            return Err(stale());
        }

        Ok(())
    }
}

/// The evidence used to publish a warmed generation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KernelSelectionReport {
    /// Measurements and selection decision used to publish this generation.
    record: Record,

    /// Whether preparation reused the measurements. The session caches executables independently.
    cache_hit: bool,
}

impl KernelSelectionReport {
    /// Returns the measurement identity, independent of the destination generation.
    #[inline]
    pub fn identity(&self) -> &str {
        &self.record.identity
    }

    /// Returns the selected implementation's name.
    #[inline]
    pub fn winner(&self) -> &str {
        self.record.candidates[self.record.winner].name()
    }

    /// Returns whether this preparation reused a complete measurement record.
    #[inline]
    pub fn cache_hit(&self) -> bool {
        self.cache_hit
    }

    /// Returns the ordinary reference and all proposed alternatives in declaration order.
    #[inline]
    pub fn candidates(&self) -> &[KernelCandidateReport] {
        &self.record.candidates
    }
}

/// The executable held by a [`KernelCatalog`]. A submitted request keeps its original program alive even when the
/// caller publishes a newer generation before completion.
pub struct PreparedKernel {
    /// Session bound to the contract's mesh for input placement and execution.
    session: Session,

    /// Qualified program that accepts device arrays and returns the contract's outputs in order.
    executable: ExecutableFunction<Session, Vec<Type>, Vec<Type>>,
}

impl PreparedKernel {
    /// Uploads host arrays in argument order and returns device arrays ready for [`Self::submit`]. Use this when
    /// several calls to the same program can reuse read-only inputs. For a single call with fresh inputs, use
    /// [`Self::submit_host`].
    ///
    /// The program determines each input's placement. Independent transfers are queued before waiting for any of them.
    /// Each input keeps its own device buffer. The kernel has not run when this function returns.
    ///
    /// # Errors
    ///
    /// Returns a type, placement or transfer error. On submission failure, stops queuing transfers and waits for all
    /// previous uploads. If several inputs fail, returns the first error in argument order.
    pub fn upload(&self, inputs: &[HostArray]) -> Result<Vec<Array>, Error> {
        let program = self.executable.compiled_program();
        let types = program.input_types();
        if types.len() != inputs.len() {
            return Err(ProgramError::InvalidArgument { message: "incorrect contract input count".into() }.into());
        }

        // Queue independent transfers before waiting. The executable determines placement, so only the logical
        // shape and element type have to match the host array.
        let mut buffers = Vec::with_capacity(inputs.len());
        let submitted = types.iter().zip(inputs).try_for_each(|(r#type, input)| {
            let host = input.r#type();
            if host.data_type() != r#type.data_type() || host.static_shape() != r#type.static_shape() {
                return Err(ProgramError::InvalidArgument {
                    message: "contract seed type differs from its input".into(),
                }
                .into());
            }
            let bytes = dense_host_value_bytes(input)?;
            buffers.push(Array::from_host_buffer(&self.session, r#type.clone(), None, None, bytes)?);
            Ok::<_, Error>(())
        });

        // Every queued transfer precedes a possible submission failure in argument order. Eagerly wait for all
        // of them even after an error, retaining the first failure.
        let mut completed = Ok(());
        for buffer in &buffers {
            completed = completed.and(buffer.block_until_ready());
        }
        completed.and(submitted)?;

        Ok(buffers)
    }

    /// Runs this program once with fresh host inputs. Pass this function to
    /// [`KernelSelection::submit`](ryft_kernels::KernelSelection::submit) when the caller has host arrays.
    /// [`Self::upload`] waits for the inputs before execution starts. Await the returned [`Execution`] to collect the
    /// outputs or observe a failure. An upload error prevents the launch.
    ///
    /// For repeated calls with the same read-only inputs, upload them once and use [`Self::submit`].
    #[inline]
    pub fn submit_host(&self, inputs: Vec<HostArray>) -> Execution<Vec<Value>, Error> {
        match self.upload(&inputs) {
            Ok(placed) => self.submit(placed),
            Err(error) => Execution::ready(Err(error)),
        }
    }

    /// Submits one execution without tracing, tuning, or retrying a failed write.
    #[inline]
    pub fn submit(&self, inputs: Vec<Array>) -> Execution<Vec<Value>, Error> {
        self.executable.execute_async(&self.session, inputs.into_iter().map(Value::Array).collect())
    }
}

/// Independent storage namespace for completed contract measurements. Executables retain the session's compilation
/// cache keys and never use this measurement identity as a substitute.
const NAMESPACE: &str = "kernel-contract-v2";

/// One bounded experiment. The runtime gate spans staging, admission, measurement and publication.
struct Search<'o> {
    /// Session bound to the requested mesh for staging, compilation, transfers and execution.
    session: Session,

    /// Shared input and output types, permitted state updates and numerical agreement required of each region.
    contract: &'o KernelContract,

    /// Workload identity, qualification criteria and limits shared across all proposals.
    options: &'o KernelSelectionOptions,

    /// Live runtime and device capabilities checked against the contract and supplied to each compiler binding.
    facts: KernelExecutionFacts,

    /// Start of preparation, before acquiring the tuner gate. All candidates share the same deadline.
    started: Instant,

    /// Cooperative stop signal checked between steps. Submitted work drains before preparation returns.
    cancelled: &'o AtomicBool,

    /// Kernel calls and executable requests charged against the compilation limit, including cache lookups.
    compilations: usize,

    /// Total serialized executable bytes charged so far, including candidates rejected after compilation.
    bytes: u64,

    /// Admitted regions and the indices of their reports in the candidate list. The original reports distinguish
    /// duplicate requests from distinct requests that can share a trial.
    admitted: Vec<(Admission, usize)>,
}

/// Keep a slot even for a rejected region so that reports and lowerings line up on a cache hit.
struct StagedRegion {
    /// Declaration order, with the ordinary reference at index zero.
    index: usize,

    /// Evidence gathered during admission.
    report: KernelCandidateReport,

    /// Only admitted candidates proceed to compilation.
    lowering: Option<LoweredFunction<Session, Vec<Type>, Vec<Type>>>,
}

impl Search<'_> {
    /// Checks the cooperative deadline before the next potentially expensive step.
    fn check(&self) -> Result<(), KernelTuningError> {
        self.options.budget.validate_progress(self.cancelled, self.started)
    }

    /// Charge a compiler admission before entering either the native compiler or the PJRT executable cache.
    fn charge(&mut self, count: usize) -> Result<(), KernelTuningError> {
        self.check()?;
        self.compilations = self
            .compilations
            .checked_add(count)
            .filter(|&total| total <= self.options.compilation_limit)
            .ok_or_else(|| KernelTuningError::Invalid { message: "contract compilation limit exceeded".into() })?;
        Ok(())
    }

    /// Inspect the actual staged calls, including private intermediates. A label or identical public signature
    /// cannot establish implementation identity. The persistent lowering key includes the full enclosing program.
    fn stage(
        &mut self,
        region: KernelRegion<'_>,
        candidates: &[StagedRegion],
    ) -> Result<(KernelCandidateReport, Option<LoweredFunction<Session, Vec<Type>, Vec<Type>>>), KernelTuningError>
    {
        let reference = candidates.is_empty();
        let direct = matches!(region.implementation, Implementation::Kernel(..) | Implementation::Discovery(_));
        let start = Instant::now();
        let mut report = KernelCandidateReport {
            name: region.name,
            location: region.location.to_string(),
            identity: String::new(),
            pattern: None,
            configuration: Vec::new(),
            compiler_reports: Vec::new(),
            compile_time: Duration::ZERO,
            startup: Duration::ZERO,
            artifact_bytes: 0,
            scratch_bytes: 0,
            samples: Vec::new(),
            rejection: None,
        };

        // Preserve the evidence gathered up to a failed check. A failed alternative gets a report, while a
        // failed reference leaves no basis for comparing the other proposals.
        let result = (|| {
            let contract = self.contract;
            let generated;
            let (options, trace) = match region.implementation {
                Implementation::Function(options, trace) => (options, trace),
                Implementation::Kernel(options, definition) => (options, kernel_trace(contract, definition)?),
                Implementation::Discovery(binding) => {
                    let invalid = |message: &str| KernelTuningError::Invalid { message: message.into() };
                    let ordinary = candidates
                        .first()
                        .and_then(|region| region.lowering.as_ref())
                        .ok_or_else(|| invalid("discovery requires an ordinary reference"))?;
                    outlining::validate_options(ordinary.options()).map_err(invalid)?;
                    let program = ordinary.staged().lifted_program().map_err(|error| invalid(&error.to_string()))?;
                    let pattern = outlining::recognize(&program, contract).map_err(invalid)?;
                    report.pattern = Some(pattern);
                    generated =
                        pattern.definition(contract.input_types()).map_err(|error| invalid(&error.to_string()))?;
                    let options = ordinary.options().clone().with_kernel_compiler_binding(binding);
                    (options, kernel_trace(contract, &generated)?)
                }
                Implementation::Unsupported(message) => return Err(KernelTuningError::Invalid { message }),
            };

            // A background replacement could change the executable between qualification and timing.
            if options.profile_guided_optimization().is_some() {
                return Err(KernelTuningError::Invalid {
                    message: "contract execution requires a fixed executable without background optimization".into(),
                });
            }

            if options.mesh() != self.session.device_mesh().map_err(KernelTuningError::from_execution_error)? {
                return Err(KernelTuningError::Invalid { message: "region uses a different device mesh".into() });
            }

            let inputs = contract.input_types().iter().cloned().map(Type::Array).collect();

            // Each invocation gets a fresh copy of only the declared state inputs. Donating any other buffer
            // would invalidate a resident input needed by later trials.
            if let Some(flags) = options.donation_flags()
                && (flags.len() != contract.input_types().len()
                    || flags.iter().enumerate().any(|(index, donated)| {
                        *donated && !contract.aliases().iter().any(|&(_, input)| input == index)
                    }))
            {
                return Err(KernelTuningError::Invalid {
                    message: "donation outside the declared state updates".into(),
                });
            }

            let staged = StagedFunction::<Session, Vec<Type>, Vec<Type>>::stage(
                |_, _, inputs| Ok(trace(inputs)?),
                vec![],
                inputs,
                options,
            )
            .map_err(KernelTuningError::from_compilation_error)?;

            let outputs = staged
                .output_types()
                .iter()
                .map(|output| match output {
                    Type::Array(array) => Ok(array.clone()),
                    _ => Err(KernelTuningError::Invalid { message: "contract regions require array outputs".into() }),
                })
                .collect::<Result<Vec<_>, _>>()?;

            contract
                .validate_region(contract.input_types(), &outputs, &region.aliases)
                .map_err(|error| KernelTuningError::Invalid { message: error.to_string() })?;

            // The boundary check covers public updates. Inspect the full staged computation as nested regions
            // can introduce effects and native calls through private intermediates.
            let program =
                staged.lifted_program().map_err(|error| KernelTuningError::Invalid { message: error.to_string() })?;
            let effects = program.effects();
            if effects.has_deferred_work() {
                return Err(KernelTuningError::Invalid {
                    message: "region has unresolved transformation obligations".into(),
                });
            }

            validate_kernel_effects(effects)?;

            let options = staged.options();
            let settings = self.session.compilation_options().merge(options.session_compilation_options());
            let binding = settings.kernel_compiler_binding();
            let mut keys = Vec::new();
            let mut code_generation_keys = Vec::new();
            for body in program.regions().iter() {
                for instruction in body.instructions() {
                    // An already lowered call would bypass live admission and could even appear in the reference.
                    if let Operation::Array(ArrayOperation::CustomCall(call)) | Operation::CustomCall(call) =
                        instruction.operation()
                        && call.has_kernel_attribute()
                    {
                        return Err(KernelTuningError::Invalid {
                            message: "expected a portable definition before kernel selection".into(),
                        });
                    }

                    let Operation::Kernel(operation) = instruction.operation() else { continue };
                    let KernelOperation::Call(call) = operation.operation() else { continue };

                    if reference {
                        return Err(KernelTuningError::Invalid {
                            message: "the ordinary reference contains a kernel call".into(),
                        });
                    }

                    // Rebuild the definition from the body attached to this call. Conversion fails if the body
                    // requires a target extension that the portable compiler binding cannot inspect.
                    let [body] = instruction.regions() else {
                        return Err(KernelTuningError::Invalid { message: "expected one kernel body".into() });
                    };
                    let body = program
                        .region_ref(*body)
                        .map_err(|error| KernelTuningError::Invalid { message: error.to_string() })?;
                    let definition = definition_from_body(call, body)
                        .map_err(|error| KernelTuningError::Invalid { message: error.to_string() })?;
                    let portable = definition
                        .body()
                        .map_operations(|operation| operation.clone().map_extension(NoKernelExtension::try_from))
                        .map_err(|error| KernelTuningError::Invalid { message: error.to_string() })?;
                    let definition = KernelDefinition::new(definition.operation().clone(), portable)
                        .map_err(|error| KernelTuningError::Invalid { message: error.to_string() })?;

                    // Keep the semantic identity of the prefix even if the compiler rejects this call.
                    let key = definition
                        .semantic_key()
                        .map_err(|error| KernelTuningError::Invalid { message: error.to_string() })?;
                    keys.push(key);
                    report.identity = hex::encode(Sha256::digest(serde_json::to_vec(&keys)?));

                    let binding = binding.ok_or_else(|| KernelTuningError::Invalid {
                        message: "no kernel compiler binding for this target".into(),
                    })?;
                    let key = binding.inspect_candidate(&definition, &self.facts, &mut report.compiler_reports)?;

                    report.configuration.push(hex::encode(Sha256::digest(&key)));
                    code_generation_keys.push(key);
                }
            }

            let admission = Admission {
                region: program.entry_region_ref().key(),
                direct_kernel: direct.then(|| report.identity.clone()),
                environment: self.session.compute_kernel_tuning_environment(
                    options,
                    contract.input_types(),
                    &self.options.environment,
                )?,
                donation: options.donation_flags().map(<[bool]>::to_vec),
                tuning_keys: report
                    .compiler_reports
                    .iter()
                    .zip(code_generation_keys)
                    .map(|(report, key)| report.tuning_key(key))
                    .collect(),
            };

            Ok::<_, KernelTuningError>((staged, admission, keys))
        })();

        self.check()?;

        let (staged, admission, keys) = match result {
            Ok(valid) => valid,
            Err(error) if reference => return Err(error),
            Err(error) => {
                let reason = error.to_string();
                if report.identity.is_empty() {
                    report.identity = hex::encode(Sha256::digest(reason.as_bytes()));
                }
                report.rejection = Some(reason);
                report.startup = start.elapsed();
                return Ok((report, None));
            }
        };

        // An identical request is a duplicate. Distinct requests may share a trial only when every call
        // supplied a tuning key. Two missing keys give no evidence of equivalent code generation.
        for (other, index) in &self.admitted {
            if !other.equivalent(&admission) {
                continue;
            }

            let previous = &candidates[*index].report;
            if previous.configuration == report.configuration && previous.compiler_reports == report.compiler_reports {
                if report.pattern.is_some() {
                    report.rejection = Some("same kernel and compiler settings already admitted".into());
                    report.startup = start.elapsed();
                    return Ok((report, None));
                }
                return Err(KernelTuningError::Invalid {
                    message: "duplicate contract implementation identity".into(),
                });
            }

            if admission.tuning_keys.is_some() {
                report.rejection = Some("equivalent effective schedule already admitted".into());
                report.startup = start.elapsed();
                return Ok((report, None));
            }
        }

        // Lowering can invoke the native compiler once per call. Charge these separately from the enclosing
        // executable request, which is made only for regions that proceed to execution.
        // Leave room for the reference and every previously admitted executable. An optional discovery must
        // never consume the last request needed to run the original program.
        if report.pattern.is_some()
            && self.options.compilation_limit.saturating_sub(self.compilations) < self.admitted.len() + keys.len() + 1
        {
            report.rejection = Some("insufficient compilation budget for outlining".into());
            report.startup = start.elapsed();
            return Ok((report, None));
        }
        self.charge(keys.len())?;

        let lowered = staged.lower(&self.session);
        self.check()?;
        let lowered = match lowered {
            Ok(lowered) => lowered,
            Err(error) if report.pattern.is_some() => {
                report.rejection = Some(format!("outlined kernel lowering failed: {error}"));
                report.startup = start.elapsed();
                return Ok((report, None));
            }
            Err(error) => return Err(KernelTuningError::from_compilation_error(error)),
        };

        self.admitted.push((admission, candidates.len()));

        // A session constant could change the computation without changing any of the supplied seeds.
        if !lowered.lowered_program().session_constants().is_empty() {
            return Err(KernelTuningError::Invalid {
                message: "pass runtime constants as explicit contract inputs".into(),
            });
        }

        let key = lowered
            .lowered_program()
            .persistent_compilation_key()
            .map_err(KernelTuningError::from_compilation_error)?;

        // Distinct scratch limits or unreported settings can produce identical lowerings. They still need independent
        // admission and measurements.
        let identity = serde_json::to_vec(&(
            hex::encode(Sha256::digest(key)),
            keys,
            &report.configuration,
            &report.compiler_reports,
            self.contract.aliases(),
        ))?;

        report.identity = hex::encode(Sha256::digest(identity));
        report.compile_time = start.elapsed();

        Ok((report, Some(lowered)))
    }

    /// Use the same canonical session options and input encoding as a schedule search. Hash payload bytes directly.
    /// Serializing a large resident weight table as a JSON array would make the identity proportional to its size.
    fn identity(
        &self,
        reports: &[KernelCandidateReport],
        seeds: &[Vec<HostArray>],
        execution: &KernelExecutionKey,
    ) -> Result<String, KernelTuningError> {
        let contract = self.contract;
        let options = self.options;

        let environment = self.session.compute_kernel_tuning_environment(
            &CompilationOptions::new(
                self.session.device_mesh().map_err(KernelTuningError::from_execution_error)?.clone(),
            ),
            contract.input_types(),
            &options.environment,
        )?;

        let mut encoder = SerializationEncoder::new();
        let outputs = contract
            .output_types()
            .iter()
            .map(|output| output.encode(&mut encoder))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|error| KernelTuningError::Invalid { message: error.to_string() })?;

        // Changing a limit can change the winner. Refresh and the catalog generation only control reuse
        // and publication, so neither belongs in the measurement key.
        let limits = (
            options.budget,
            &options.occupancy,
            options.compilation_limit,
            options.artifact_limit,
            options.scratch_limit,
            options.latency_limit,
            options.startup_limit,
            options.call_count,
        );

        // Keep rejected proposals and declaration order because the cached report includes both.
        let proposals = reports
            .iter()
            .map(|report| {
                (&report.name, &report.identity, &report.compiler_reports, &report.configuration, &report.rejection)
            })
            .collect::<Vec<_>>();

        let metadata = serde_json::to_vec(&(
            NAMESPACE,
            "uncaptured-submit-reset-through-completion-v1",
            contract.name(),
            contract.version(),
            contract.aliases(),
            outputs,
            contract.numerics(),
            hex::encode(Sha256::digest(execution.as_bytes())),
            hex::encode(Sha256::digest(environment)),
            limits,
            proposals,
        ))?;
        if metadata.len() > MAXIMUM_IDENTITY_BYTES {
            return Err(KernelTuningError::Invalid { message: "contract identity exceeds size limit".into() });
        }

        let mut identity = Sha256::new();
        identity.update(Sha256::digest(metadata));
        // Prefix each sequence with its length to distinguish seed boundaries and the start of expected results.
        // Shared storage is hashed once. Only the type and content digests enter the key, so it survives a restart.
        let mut previous = HashMap::new();
        for sets in [seeds, options.expected.as_deref().unwrap_or_default()] {
            identity.update((sets.len() as u64).to_le_bytes());
            for arrays in sets {
                identity.update((arrays.len() as u64).to_le_bytes());
                for array in arrays {
                    self.check()?;
                    let bytes = array.storage_bytes();
                    let hash = previous.entry(std::ptr::from_ref(bytes)).or_insert_with(|| Sha256::digest(bytes));
                    let mut encoder = SerializationEncoder::new();
                    let r#type = array
                        .r#type()
                        .encode(&mut encoder)
                        .map_err(|error| KernelTuningError::Invalid { message: error.to_string() })?;
                    identity.update(Sha256::digest(serde_json::to_vec(&r#type)?));
                    identity.update(*hash);
                }
            }
        }

        Ok(hex::encode(identity.finalize()))
    }

    /// A cache hit skips timing, but still admits and checks the reference and selected executable. A fresh
    /// experiment retains only the reference and the best eligible alternative seen so far.
    fn run(
        &mut self,
        record: &mut Record,
        lowerings: Vec<Option<LoweredFunction<Session, Vec<Type>, Vec<Type>>>>,
        seeds: &[Vec<HostArray>],
        generation: u64,
        cache_hit: bool,
    ) -> Result<KernelCatalog<PreparedKernel>, KernelTuningError> {
        let contract = self.contract;

        // Place the snapshots before starting any candidate timer. Wait between transfers so the next deadline
        // check can stop the search without leaving uploads in flight.
        let mut resident: Vec<Vec<Array>> = Vec::with_capacity(seeds.len());
        let mut uploads = HashMap::new();
        for seed in seeds {
            self.check()?;
            if seed.len() != contract.input_types().len() {
                return Err(KernelTuningError::Invalid {
                    message: "seed input count differs from the contract".into(),
                });
            }

            let mut inputs = Vec::with_capacity(seed.len());
            for (index, (array, r#type)) in seed.iter().zip(contract.input_types()).enumerate() {
                self.check()?;
                let host = array.r#type();
                if host.data_type() != r#type.data_type() || host.static_shape() != r#type.static_shape() {
                    return Err(KernelTuningError::Execution {
                        message: "contract seed type differs from its input".into(),
                    });
                }

                // Cloned seeds can share a large immutable table. Include the argument index because the same
                // host storage may need different placements at different positions in the contract.
                let key = (index, host, std::ptr::from_ref(array.storage_bytes()));
                inputs.push(match uploads.insert(key, resident.len()) {
                    Some(row) => resident[row][index].clone(),
                    None => {
                        let bytes = dense_host_value_bytes(array).map_err(KernelTuningError::from_execution_error)?;
                        let placed = Array::from_host_buffer(&self.session, r#type.clone(), None, None, bytes)
                            .map_err(KernelTuningError::from_execution_error)?;
                        placed.block_until_ready().map_err(KernelTuningError::from_execution_error)?;
                        placed
                    }
                });
            }

            resident.push(inputs);
        }

        let mut expected = Vec::with_capacity(seeds.len());
        let mut programs = Vec::new();
        for (index, lowering) in lowerings.into_iter().enumerate() {
            let Some(lowering) = lowering else { continue };

            // Only the reference and winner need to reproduce their results when reusing measurements.
            if cache_hit && index != 0 && index != record.winner {
                continue;
            }

            self.charge(1)?;

            let report = &mut record.candidates[index];
            let start = Instant::now();
            let compiled = lowering.compile(&self.session);
            let compile_time = start.elapsed();
            self.check()?;
            let compiled = match compiled {
                Ok(compiled) => compiled,
                Err(error) if !cache_hit && report.pattern.is_some() => {
                    report.compile_time += compile_time;
                    report.startup = report.compile_time;
                    report.rejection = Some(format!("outlined executable compilation failed: {error}"));
                    continue;
                }
                Err(error) => return Err(KernelTuningError::from_compilation_error(error)),
            };

            // Even a hit in the executable cache consumes artifact space. Count the serialized program before
            // any further checks can disqualify it.
            let bytes = self
                .session
                .serialize_program(compiled.program())
                .map_err(KernelTuningError::from_compilation_error)?
                .ok_or_else(|| KernelTuningError::Invalid {
                    message: "executable serialization is unavailable".into(),
                })?
                .len() as u64;
            self.bytes = self
                .bytes
                .checked_add(bytes)
                .filter(|&bytes| bytes <= self.options.artifact_limit)
                .ok_or_else(|| KernelTuningError::Invalid { message: "contract artifact limit exceeded".into() })?;

            let memory = compiled
                .program()
                .executable()
                .executable()
                .and_then(|value| value.memory_statistics())
                .map_err(|error| KernelTuningError::Compiler { message: error.to_string() })?;
            let scratch = u64::try_from(memory.device_temporary_size_in_bytes)
                .map_err(|_| KernelTuningError::Invalid { message: "missing temporary storage estimate".into() })?;

            // A changed allocation invalidates the cached ranking. In a fresh search an oversized reference
            // still has to produce the answers used to qualify the alternatives.
            if cache_hit {
                if scratch != report.scratch_bytes {
                    return Err(KernelTuningError::Invalid { message: "cached temporary storage changed".into() });
                }
            } else {
                report.compile_time += compile_time;
                report.scratch_bytes = scratch;
                report.artifact_bytes = bytes;
                if index != 0 && scratch > self.options.scratch_limit {
                    report.rejection = Some("temporary storage exceeds the limit".into());
                    continue;
                }
            }

            let program = PreparedKernel { session: self.session.clone(), executable: compiled.into_executable() };

            let invoke = |row: usize| -> Result<Vec<Value>, KernelTuningError> {
                // Shared inputs stay resident. Restore every permitted update from the validated seed inside
                // the timed invocation so each trial pays for its own reset and starts with the same state.
                let mut inputs = resident[row].clone();
                for &(_, input) in contract.aliases() {
                    let bytes =
                        dense_host_value_bytes(&seeds[row][input]).map_err(KernelTuningError::from_execution_error)?;
                    let r#type = contract.input_types()[input].clone();
                    inputs[input] = Array::from_host_buffer(&self.session, r#type, None, None, bytes)
                        .map_err(KernelTuningError::from_execution_error)?;
                    inputs[input].block_until_ready().map_err(KernelTuningError::from_execution_error)?;
                }
                self.check()?;
                program.submit(inputs).r#await().map_err(KernelTuningError::from_execution_error)
            };

            // Independent expected results check the reference. Compare every alternative to that same reference
            // because agreement within a tolerance need not be transitive.
            for row in 0..seeds.len() {
                self.check()?;
                let actual = invoke(row)?
                    .into_iter()
                    .map(|output| match output {
                        Value::Array(array) => array.copy_to_host().map_err(KernelTuningError::from_execution_error),
                        _ => Err(KernelTuningError::Invalid { message: "non-array contract result".into() }),
                    })
                    .collect::<Result<Vec<_>, _>>()?;

                if index == 0 {
                    let oracle = self.options.expected.as_ref().map_or(actual.as_slice(), |sets| &sets[row]);
                    contract
                        .validate_outputs(oracle, &actual)
                        .map_err(|error| KernelTuningError::Invalid { message: error.to_string() })?;
                    expected.push(actual);
                } else if let Err(error) = contract.validate_outputs(&expected[row], &actual) {
                    // A cached winner that no longer qualifies invalidates the whole selection. The other
                    // candidates have no fresh measurements to fall back on.
                    if cache_hit {
                        return Err(KernelTuningError::Invalid { message: error.to_string() });
                    }
                    report.rejection = Some(format!("seed {row} differs from the reference: {error}"));
                    break;
                }
            }

            self.check()?;

            if !cache_hit && report.rejection.is_none() {
                report.samples = self
                    .options
                    .budget
                    .measure(self.started, self.cancelled, |sample| invoke(sample % seeds.len()).map(drop))?;
                // The timer includes compilation and the measured samples. Remove both to isolate additional
                // startup work such as qualification and warmup. Compilation is already in `compile_time`.
                let measured = report.samples.iter().copied().sum::<Duration>();
                report.startup = report.compile_time + start.elapsed().saturating_sub(compile_time + measured);
                report.rejection = report.limit(self.options).map(str::to_owned);
            }

            if report.rejection.is_none() {
                // Keep the eligible reference as a fallback and release any displaced winner immediately.
                programs.push((index, program));
                let winner = record.best(self.options)?;
                programs.retain(|(index, _)| *index == 0 || *index == winner);
            }
        }

        record.winner = record.best(self.options)?;
        let mut next = KernelCatalog::new(generation);
        if !programs.iter().any(|&(index, _)| index == record.winner) {
            return Err(KernelTuningError::Invalid { message: "missing qualified winner".into() });
        }

        for (index, program) in programs {
            let report = &record.candidates[index];
            let variant = KernelVariant::new(
                report.name.clone(),
                self.options.occupancy.clone(),
                report.startup,
                report.median().unwrap(),
                report.p95().unwrap(),
            )
            .map_err(|error| KernelTuningError::Invalid { message: error.to_string() })?
            .with_scratch_bytes(report.scratch_bytes)
            .with_fallback(index == 0);
            next.publish(contract, variant, program)
                .map_err(|error| KernelTuningError::Invalid { message: error.to_string() })?;
        }

        Ok(next)
    }
}

/// Compare structural keys in memory before invoking a native compiler. The disk identity separately includes the
/// complete lowering key, whose compiler configuration can differ even for ignored schedule requests.
struct Admission {
    /// Structural identity of the staged entry region, including its nested computations.
    region: RegionKey<Constant, Operation>,

    /// Digest of the portable semantic key for a region that is exactly one kernel with its arguments in order.
    /// This omits diagnostic identities, including those of independently traced grid axes.
    direct_kernel: Option<String>,

    /// Encoding of the effective XLA options, mesh, input types and caller-supplied workload identity.
    environment: Vec<u8>,

    /// Explicit buffer donation flags in input order, or [`None`] when the caller left donation unspecified.
    donation: Option<Vec<bool>>,

    /// Tuning keys in call order. A missing key for any call prevents merging distinct proposals.
    tuning_keys: Option<Vec<KernelTuningKey>>,
}

impl Admission {
    /// Separately traced kernel mappings can have different local identities. Only a direct call can use the
    /// portable definition as the identity of the entire region. A closure can permute operands or add other work.
    fn equivalent(&self, other: &Self) -> bool {
        self.environment == other.environment
            && self.donation == other.donation
            && self.tuning_keys == other.tuning_keys
            && (self.region == other.region
                || self.direct_kernel.is_some() && self.direct_kernel == other.direct_kernel)
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::time::Duration;

    use pretty_assertions::assert_eq;
    use tempfile::tempdir;

    use ryft_core::{
        Add, Array, ArrayType, DataType, Device, DeviceMesh, DiskCache, Dot, DotDimensionNumbers, FillLike, Layout,
        MeshAxis, MeshAxisType, ParameterProjection, ProgramError, StagedFunction, TiledLayout, Typed, bf16,
    };
    use ryft_kernels::{
        KernelCallContext, KernelCatalog, KernelContract, KernelDefinition, KernelEnvironment, KernelExecutionKey,
        KernelNumerics, KernelPattern, KernelRequest, KernelSchedule,
    };

    use crate::kernels::compilation::tests::add_one_definition;
    use crate::kernels::staging::KernelExecutionFacts;
    use crate::kernels::tests::{cpu_binding, definition};
    use crate::kernels::tuning::tests::schedule_binding;
    use crate::kernels::tuning::{KernelTuner, KernelTuningBudget, KernelTuningError};
    use crate::tests::{ADD_ONE_CUSTOM_CALL_TARGET, cpu_client, ensure_add_one_handler_registered};
    use crate::{CompilationOptions, Error, KernelCallError, Session, Type};

    use super::{KernelRegion, KernelSelectionOptions, NAMESPACE, PreparedKernel, Record};

    /// One CPU program and two exact snapshots. The ordinary computation adds two, which also admits two
    /// consecutive calls to the registered add-one handler without making the first output public.
    struct Fixture {
        /// CPU session shared by the reference and its alternatives.
        session: Session,

        /// Placed signature and comparison policy for adding two.
        contract: KernelContract,

        /// Options for the reference before attaching any kernel compiler.
        compilation: CompilationOptions,

        /// Host input snapshots in qualification order.
        seeds: Vec<Vec<Array>>,

        /// Limits for a search with the reference and up to five alternatives.
        options: KernelSelectionOptions,
    }

    impl Fixture {
        /// Creates an independent single-device contract and search budget.
        fn new() -> Self {
            let session = Session::builder().client(cpu_client(1)).build().unwrap();
            let mesh = session.mesh([]).unwrap();
            let environment = session.kernel_environment(&mesh).unwrap();
            let r#type = ArrayType::new_static(DataType::F32, [2]);
            let contract = KernelContract::new(
                "plus two",
                1,
                environment,
                KernelNumerics::Exact,
                vec![r#type.clone()],
                vec![r#type],
                vec![],
            )
            .unwrap();
            let compilation = CompilationOptions::new(mesh);
            let seeds =
                vec![vec![Array::vector(vec![1f32, 2.0]).unwrap()], vec![Array::vector(vec![-1f32, 0.0]).unwrap()]];
            let budget = KernelTuningBudget::new(6, 1, 3, Duration::from_secs(60)).unwrap();
            let options = KernelSelectionOptions::new(budget, b"fixed seeds");
            Self { session, contract, compilation, seeds, options }
        }

        /// Traces the reference using ordinary array operations.
        fn ordinary(&self, name: &str) -> KernelRegion<'static> {
            KernelRegion::new(name, self.compilation.clone(), |inputs| {
                let inputs = inputs.project_parameters::<ArrayType>()?;
                Ok(vec![inputs[0].add(&inputs[0].fill_like(2f32)?)?.into_value()])
            })
        }

        /// Qualifies the proposed regions for the next generation of the catalog.
        fn prepare<'o>(
            &self,
            tuner: &KernelTuner,
            alternatives: Vec<KernelRegion<'o>>,
            catalog: &mut KernelCatalog<PreparedKernel>,
        ) -> Result<super::KernelSelectionReport, KernelTuningError> {
            tuner.prepare_contract(
                &self.session,
                &self.contract,
                self.ordinary("ordinary"),
                alternatives,
                &self.seeds,
                &self.options,
                &AtomicBool::new(false),
                catalog,
                catalog.generation() + 1,
            )
        }
    }

    /// Implements the reference with two calls to the same native kernel under the supplied compiler binding.
    fn split_region<'o>(name: &str, options: CompilationOptions, add_one: &'o KernelDefinition) -> KernelRegion<'o> {
        KernelRegion::new(name, options, move |inputs| {
            let context = inputs[0].context();
            let intermediate = context.call_kernel(add_one, &inputs)?;
            context.call_kernel(add_one, &intermediate)
        })
    }

    /// Compiles a pass-through program so the upload tests can inspect placement without timing any executions.
    fn identity(inputs: &[Array]) -> PreparedKernel {
        let fixture = Fixture::new();
        let session = fixture.session.with_device_mesh(fixture.compilation.mesh().clone());
        let types = inputs.iter().map(|array| Type::Array(array.r#type().into_owned())).collect();
        let staged = StagedFunction::<Session, Vec<Type>, Vec<Type>>::stage(
            |_, _, inputs| Ok(inputs),
            vec![],
            types,
            fixture.compilation,
        )
        .unwrap();
        let compiled = staged.lower(&session).unwrap().compile(&session).unwrap();
        PreparedKernel { session, executable: compiled.into_executable() }
    }

    #[test]
    fn test_session_kernel_environment() {
        let session = Session::builder().client(cpu_client(2)).build().unwrap();
        let mesh = session.mesh([MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let reversed =
            DeviceMesh::new(mesh.logical_mesh().clone(), mesh.devices().iter().rev().copied().collect()).unwrap();
        let environment = session.kernel_environment(&reversed).unwrap();
        let KernelEnvironment::Device { mesh: actual, execution } = &environment else { panic!("expected a device") };
        assert_eq!(actual, &reversed);
        let facts = KernelExecutionFacts::from_target(session.target().unwrap(), &reversed).unwrap();
        assert_eq!(execution, &facts.execution_key().unwrap());
        assert_eq!(session.kernel_environment(&reversed), Ok(environment.clone()));
        assert_ne!(session.kernel_environment(&mesh).unwrap(), environment);
    }

    #[test]
    fn test_session_kernel_environment_unknown_device() {
        let session = Session::builder().client(cpu_client(1)).build().unwrap();
        let mesh = session.mesh([]).unwrap();
        let unknown = DeviceMesh::new(mesh.logical_mesh().clone(), vec![Device::new(usize::MAX, 0)]).unwrap();
        assert_eq!(
            session.kernel_environment(&unknown),
            Err(Error::KernelCall(KernelCallError::Invalid {
                message: format!("kernel execution device {} is not visible to the live client", usize::MAX),
            })),
        );
    }

    #[test]
    fn test_kernel_tuner_prepare_contract() {
        let fixture = Fixture::new();
        ensure_add_one_handler_registered(fixture.session.client()).unwrap();
        let add_one = add_one_definition();
        let inspections = Arc::new(AtomicUsize::new(0));
        let binding =
            cpu_binding(b"native-add", ADD_ONE_CUSTOM_CALL_TARGET, 1024).with_inspection_count(inspections.clone());
        let options = fixture.compilation.clone().with_kernel_compiler_binding(binding);
        let split = split_region("two calls", options.clone(), &add_one);
        let incorrect = KernelRegion::kernel("one call", options, &add_one);
        let unsupported = KernelRegion::kernel("unbound", fixture.compilation.clone(), &add_one);
        let tuner = KernelTuner::new(None);
        let mut catalog = KernelCatalog::new(0);
        let report = fixture.prepare(&tuner, vec![split, incorrect, unsupported], &mut catalog).unwrap();
        // The split region contains two calls, the incorrect one contains one and the unbound one has no compiler.
        assert_eq!(inspections.load(Ordering::Relaxed), 3);
        assert!(!report.cache_hit());
        let [ordinary, split, incorrect, unsupported] = report.candidates() else { panic!("expected four candidates") };
        for candidate in [ordinary, split] {
            assert_eq!(candidate.rejection(), None);
            assert_eq!(candidate.samples().len(), 3);
            assert!(candidate.median().unwrap() <= candidate.p95().unwrap());
            assert!(candidate.artifact_bytes() > 0);
        }
        assert_eq!(split.configuration().len(), 2);
        assert_eq!(split.compiler_reports().len(), 2);
        assert_eq!(
            serde_json::to_value(split).unwrap()["compiler_reports"],
            serde_json::to_value(split.compiler_reports()).unwrap(),
        );
        assert_ne!(split.identity(), incorrect.identity());
        assert!(incorrect.samples().is_empty());
        assert!(incorrect.rejection().unwrap().starts_with("seed 0 differs from the reference"));
        assert!(unsupported.samples().is_empty());
        assert!(unsupported.rejection().unwrap().contains("no kernel compiler binding for this target"));

        let selected = catalog.select(&fixture.contract, KernelRequest::new(1, 1)).unwrap();
        assert_eq!(selected.variant().name(), report.winner());
        let pending = selected.submit(fixture.seeds[0].clone(), PreparedKernel::submit_host).unwrap();
        let next = fixture.prepare(&tuner, vec![], &mut catalog).unwrap();
        assert_eq!(next.winner(), "ordinary");
        assert_eq!(pending.generation(), 1);
        assert_eq!(catalog.generation(), 2);
        let result = pending.r#await().unwrap();
        assert_eq!(result[0].as_array().unwrap().copy_to_host().unwrap(), Array::vector(vec![3f32, 4.0]).unwrap());
    }

    #[test]
    fn test_kernel_tuner_prepare_contract_tuning_keys() {
        let fixture = Fixture::new();
        ensure_add_one_handler_registered(fixture.session.client()).unwrap();
        let add_one = add_one_definition();
        let reports = Arc::new(AtomicUsize::new(0));
        let first = KernelSchedule::new();
        let alternatives = [
            ("first", first),
            ("ignored", first.with_buffering_depth(NonZeroUsize::MIN)),
            ("limited", first.with_maximum_scratch_bytes(0)),
            ("depth nine", first.with_buffering_depth(NonZeroUsize::new(9).unwrap())),
            ("depth ten", first.with_buffering_depth(NonZeroUsize::new(10).unwrap())),
        ]
        .into_iter()
        .map(|(name, schedule)| {
            let binding = schedule_binding(schedule, ADD_ONE_CUSTOM_CALL_TARGET, reports.clone());
            let options = fixture.compilation.clone().with_kernel_compiler_binding(binding);
            split_region(name, options, &add_one)
        })
        .collect();
        let report = fixture.prepare(&KernelTuner::new(None), alternatives, &mut KernelCatalog::new(0)).unwrap();
        // Five alternatives contain two calls each. Computing the code generation keys must reuse those reports.
        assert_eq!(reports.load(Ordering::Relaxed), 10);
        let [_, first, ignored, limited, nine, ten] = report.candidates() else { panic!("expected six candidates") };
        for candidate in [first, limited, nine, ten] {
            assert_eq!(candidate.rejection(), None);
            assert_eq!(candidate.samples().len(), 3);
        }
        assert_eq!(ignored.rejection(), Some("equivalent effective schedule already admitted"));
        assert!(ignored.samples().is_empty());
        assert_eq!(
            limited.compiler_reports()[0].effective_schedule(),
            first.compiler_reports()[0].effective_schedule(),
        );
        assert_ne!(limited.identity(), first.identity());
        // The fixture admits both requests despite rejecting their hints. Two missing keys cannot merge them.
        assert_eq!(nine.compiler_reports()[0].tuning_key(vec![1]), None);
        assert_eq!(ten.compiler_reports()[0].tuning_key(vec![1]), None);
        assert_ne!(nine.identity(), ten.identity());
    }

    #[test]
    fn test_kernel_tuner_prepare_contract_cache() {
        let directory = tempdir().unwrap();
        let cache = Arc::new(DiskCache::open(directory.path()).unwrap());
        let tuner = KernelTuner::new(Some(cache.clone()));
        let mut fixture = Fixture::new();
        let mut catalog = KernelCatalog::new(0);
        let first = fixture.prepare(&tuner, vec![], &mut catalog).unwrap();
        assert!(!first.cache_hit());
        let new_tuner = KernelTuner::new(Some(Arc::new(DiskCache::open(directory.path()).unwrap())));
        let restored = Fixture::new().prepare(&new_tuner, vec![], &mut catalog).unwrap();
        assert!(restored.cache_hit());
        assert_eq!(restored.candidates(), first.candidates());

        fixture.seeds.reverse();
        let reordered = fixture.prepare(&tuner, vec![], &mut catalog).unwrap();
        assert!(!reordered.cache_hit());
        assert_ne!(reordered.identity(), first.identity());

        let key = reordered.identity().as_bytes();
        let bytes = cache.get_auxiliary(NAMESPACE, key).unwrap().unwrap();
        let mut record: Record = serde_json::from_slice(&bytes).unwrap();
        record.candidates[0].samples.clear();
        cache.put_auxiliary(NAMESPACE, key, &serde_json::to_vec(&record).unwrap()).unwrap();
        assert_eq!(
            fixture.prepare(&tuner, vec![], &mut catalog),
            Err(KernelTuningError::Invalid { message: "stale or inconsistent contract record".into() }),
        );
        assert_eq!(catalog.generation(), 3);
        fixture.options = fixture.options.with_refresh(true);
        assert!(!fixture.prepare(&tuner, vec![], &mut catalog).unwrap().cache_hit());
    }

    #[test]
    fn test_kernel_tuner_prepare_contract_cache_compiler_configuration() {
        let directory = tempdir().unwrap();
        let tuner = KernelTuner::new(Some(Arc::new(DiskCache::open(directory.path()).unwrap())));
        let fixture = Fixture::new();
        ensure_add_one_handler_registered(fixture.session.client()).unwrap();
        let add_one = add_one_definition();
        let mut catalog = KernelCatalog::new(0);
        let mut prepare = |key: &[u8]| {
            let binding = cpu_binding(key, ADD_ONE_CUSTOM_CALL_TARGET, 1024);
            let options = fixture.compilation.clone().with_kernel_compiler_binding(binding);
            let split = split_region("two calls", options, &add_one);
            fixture.prepare(&tuner, vec![split], &mut catalog).unwrap()
        };

        let first = prepare(b"compiler-a");
        let second = prepare(b"compiler-b");
        assert!(!first.cache_hit());
        assert!(!second.cache_hit());
        assert_eq!(first.candidates()[1].rejection(), None);
        assert_eq!(second.candidates()[1].rejection(), None);
        assert_ne!(first.candidates()[1].configuration(), second.candidates()[1].configuration());
        assert_ne!(first.identity(), second.identity());
        let restored = prepare(b"compiler-a");
        assert!(restored.cache_hit());
        assert_eq!(restored.identity(), first.identity());
        assert!(catalog.select(&fixture.contract, KernelRequest::new(3, 1)).is_ok());
    }

    #[test]
    fn test_kernel_tuner_prepare_contract_failure_preserves_generation() {
        let mut fixture = Fixture::new();
        let tuner = KernelTuner::new(None);
        let mut catalog = KernelCatalog::new(0);
        fixture.prepare(&tuner, vec![], &mut catalog).unwrap();
        let duplicate = fixture.ordinary("same implementation");
        assert_eq!(
            fixture.prepare(&tuner, vec![duplicate], &mut catalog),
            Err(KernelTuningError::Invalid { message: "duplicate contract implementation identity".into() }),
        );
        let cancelled = AtomicBool::new(false);
        let cancel = KernelRegion::new("cancel", fixture.compilation.clone(), |inputs| {
            cancelled.store(true, Ordering::Release);
            Ok(inputs)
        });
        assert_eq!(
            tuner.prepare_contract(
                &fixture.session,
                &fixture.contract,
                fixture.ordinary("ordinary"),
                vec![cancel],
                &fixture.seeds,
                &fixture.options,
                &cancelled,
                &mut catalog,
                2
            ),
            Err(KernelTuningError::Cancelled),
        );
        let _guard = tuner.enter().unwrap();
        assert_eq!(fixture.prepare(&tuner, vec![], &mut catalog), Err(KernelTuningError::Busy));
        drop(_guard);
        fixture.options = fixture.options.with_compilation_limit(0);
        assert_eq!(
            fixture.prepare(&tuner, vec![], &mut catalog),
            Err(KernelTuningError::Invalid { message: "contract compilation limit exceeded".into() }),
        );
        fixture.options = fixture.options.with_compilation_limit(1).with_artifact_limit(1);
        assert_eq!(
            fixture.prepare(&tuner, vec![], &mut catalog),
            Err(KernelTuningError::Invalid { message: "contract artifact limit exceeded".into() }),
        );
        assert_eq!(catalog.generation(), 1);
    }

    #[test]
    fn test_kernel_tuner_prepare_contract_invalid_seed() {
        let mut fixture = Fixture::new();
        let tuner = KernelTuner::new(None);
        let mut catalog = KernelCatalog::new(0);
        fixture.seeds[1].clear();
        assert_eq!(
            fixture.prepare(&tuner, vec![], &mut catalog),
            Err(KernelTuningError::Invalid { message: "seed input count differs from the contract".into() }),
        );
        fixture.seeds[1].push(Array::vector(vec![1u32, 2]).unwrap());
        assert_eq!(
            fixture.prepare(&tuner, vec![], &mut catalog),
            Err(KernelTuningError::Execution { message: "contract seed type differs from its input".into() }),
        );
        assert_eq!(catalog.generation(), 0);
    }

    #[test]
    fn test_kernel_tuner_prepare_contract_execution_failure() {
        let fixture = Fixture::new();
        let tuner = KernelTuner::new(None);
        let mut catalog = KernelCatalog::new(0);
        fixture.prepare(&tuner, vec![], &mut catalog).unwrap();
        let environment = fixture.contract.environment().clone();
        let r#type = ArrayType::scalar(DataType::I32);
        let contract = KernelContract::new(
            "state",
            1,
            environment,
            KernelNumerics::Exact,
            vec![r#type.clone()],
            vec![r#type],
            vec![(0, 0)],
        )
        .unwrap();
        let ordinary = KernelRegion::new("ordinary", fixture.compilation.clone(), Ok).with_aliases(vec![(0, 0)]);

        // This handler checks its input type before accessing the data. It rejects the integer state at
        // execution, which must abort the entire experiment even though the reference already succeeded.
        ensure_add_one_handler_registered(fixture.session.client()).unwrap();
        let binding = cpu_binding(b"requires-f32", ADD_ONE_CUSTOM_CALL_TARGET, 1024);
        let definition = definition();
        let alternative = KernelRegion::kernel(
            "invalid handler",
            fixture.compilation.with_kernel_compiler_binding(binding),
            &definition,
        );
        let result = tuner.prepare_contract(
            &fixture.session,
            &contract,
            ordinary,
            vec![alternative],
            &[vec![Array::scalar(2i32).unwrap()]],
            &fixture.options,
            &AtomicBool::new(false),
            &mut catalog,
            2,
        );
        assert!(matches!(result, Err(KernelTuningError::Execution { .. })), "{result:?}");
        assert_eq!(catalog.generation(), 1);
        assert!(catalog.select(&fixture.contract, KernelRequest::new(1, 1)).is_ok());
    }

    #[test]
    fn test_kernel_tuner_prepare_contract_reference_and_state() {
        let mut fixture = Fixture::new();
        let tuner = KernelTuner::new(None);
        let mut catalog = KernelCatalog::new(0);
        let original = &fixture.contract;
        fixture.contract = KernelContract::new(
            original.name(),
            2,
            original.environment().clone(),
            original.numerics().clone(),
            original.input_types().to_vec(),
            original.output_types().to_vec(),
            vec![(0, 0)],
        )
        .unwrap();
        let reference = fixture.ordinary("ordinary").with_aliases(vec![(0, 0)]);
        let hidden = fixture.ordinary("missing update");
        let incorrect = KernelRegion::new("wrong update", fixture.compilation.clone(), Ok).with_aliases(vec![(0, 0)]);
        let wrong = KernelRegion::new("wrong reference", fixture.compilation.clone(), Ok).with_aliases(vec![(0, 0)]);
        let options = fixture.options.with_expected(vec![
            vec![Array::vector(vec![3f32, 4.0]).unwrap()],
            vec![Array::vector(vec![1f32, 2.0]).unwrap()],
        ]);
        let report = tuner
            .prepare_contract(
                &fixture.session,
                &fixture.contract,
                reference,
                vec![hidden, incorrect],
                &fixture.seeds,
                &options,
                &AtomicBool::new(false),
                &mut catalog,
                1,
            )
            .unwrap();
        assert_eq!(report.winner(), "ordinary");
        assert!(report.candidates()[1].rejection().is_some());
        assert!(report.candidates()[2].rejection().unwrap().starts_with("seed 0 differs from the reference"));
        assert!(report.candidates()[2].samples().is_empty());

        // A failed independent reference check cannot displace the prior generation.
        assert!(matches!(
            tuner.prepare_contract(
                &fixture.session,
                &fixture.contract,
                wrong,
                vec![],
                &fixture.seeds,
                &options,
                &AtomicBool::new(false),
                &mut catalog,
                2
            ),
            Err(KernelTuningError::Invalid { .. })
        ));
        assert_eq!(catalog.generation(), 1);
    }

    #[test]
    fn test_kernel_tuner_prepare_contract_custom_comparison() {
        let mut fixture = Fixture::new();
        let original = &fixture.contract;
        fixture.contract = KernelContract::new(
            original.name(),
            original.version(),
            original.environment().clone(),
            KernelNumerics::Custom("external".into()),
            original.input_types().to_vec(),
            original.output_types().to_vec(),
            original.aliases().to_vec(),
        )
        .unwrap();
        let mut catalog = KernelCatalog::new(0);
        assert_eq!(
            fixture.prepare(&KernelTuner::new(None), vec![], &mut catalog),
            Err(KernelTuningError::Invalid {
                message: "invalid kernel contract: custom policies require a separate validator".into(),
            }),
        );
        assert_eq!(catalog.generation(), 0);
    }

    #[test]
    fn test_kernel_tuner_prepare_contract_rejects_environment_drift() {
        let mut fixture = Fixture::new();
        let original = &fixture.contract;
        let environment = KernelEnvironment::Device {
            mesh: fixture.compilation.mesh().clone(),
            execution: KernelExecutionKey::new(b"another runtime".as_slice()).unwrap(),
        };
        fixture.contract = KernelContract::new(
            original.name(),
            original.version(),
            environment,
            original.numerics().clone(),
            original.input_types().to_vec(),
            original.output_types().to_vec(),
            original.aliases().to_vec(),
        )
        .unwrap();
        assert_eq!(
            fixture.prepare(&KernelTuner::new(None), vec![], &mut KernelCatalog::new(0)),
            Err(KernelTuningError::Invalid {
                message: "contract requires one device matching the live execution facts".into()
            }),
        );
    }

    #[test]
    fn test_kernel_region_discover() {
        let fixture = Fixture::new();
        let directory = tempdir().unwrap();
        let cache = Arc::new(DiskCache::open(directory.path()).unwrap());
        let tuner = KernelTuner::new(Some(cache.clone()));
        let mut catalog = KernelCatalog::new(0);
        let inspections = Arc::new(AtomicUsize::new(0));
        let proposal = |key: &[u8]| {
            let binding = cpu_binding(key, "unused", 1024).with_inspection_count(inspections.clone());
            KernelRegion::discover("discovered", binding)
        };
        let first = fixture.prepare(&tuner, vec![proposal(b"first")], &mut catalog).unwrap();
        let [ordinary, missed] = first.candidates() else { panic!("expected two candidates") };
        assert_eq!(ordinary.pattern(), None);
        assert_eq!(missed.pattern(), None);
        assert!(serde_json::to_value(missed).unwrap().get("pattern").is_none());
        assert_eq!(
            missed.rejection(),
            Some("invalid kernel tuning request: no whole-region kernel pattern matches this computation"),
        );
        assert_eq!(first.winner(), "ordinary");
        assert!(fixture.prepare(&tuner, vec![proposal(b"first")], &mut catalog).unwrap().cache_hit());
        let changed = fixture.prepare(&tuner, vec![proposal(b"second")], &mut catalog).unwrap();
        assert_ne!(first.identity(), changed.identity());
        assert!(!changed.cache_hit());
        assert_eq!(inspections.load(Ordering::Relaxed), 0);

        // A cached match must not change a live miss into a claimed discovery.
        let key = changed.identity().as_bytes();
        let bytes = cache.get_auxiliary(NAMESPACE, key).unwrap().unwrap();
        let mut record: Record = serde_json::from_slice(&bytes).unwrap();
        record.candidates[1].pattern = Some(KernelPattern::MatrixProduct);
        cache.put_auxiliary(NAMESPACE, key, &serde_json::to_vec(&record).unwrap()).unwrap();
        assert_eq!(
            fixture.prepare(&tuner, vec![proposal(b"second")], &mut catalog),
            Err(KernelTuningError::Invalid { message: "stale or inconsistent contract record".into() }),
        );
        assert_eq!(catalog.generation(), 3);
        assert_eq!(
            tuner.prepare_contract(
                &fixture.session,
                &fixture.contract,
                proposal(b"first"),
                vec![],
                &fixture.seeds,
                &fixture.options,
                &AtomicBool::new(false),
                &mut catalog,
                4,
            ),
            Err(KernelTuningError::Invalid { message: "discovery requires an ordinary reference".into() }),
        );
    }

    #[test]
    fn test_kernel_candidate_report_pattern() {
        let fixture = Fixture::new();
        let tuner = KernelTuner::new(None);
        let matrix = ArrayType::new_static(DataType::BF16, [64, 64]);
        let contract = KernelContract::new(
            "product",
            1,
            fixture.contract.environment().clone(),
            KernelNumerics::Exact,
            vec![matrix.clone(), matrix],
            vec![ArrayType::new_static(DataType::F32, [64, 64])],
            vec![],
        )
        .unwrap();
        let ones = Array::matrix(64, 64, vec![bf16::ONE; 64 * 64]).unwrap();
        let seeds = [vec![ones.clone(), ones]];
        let options = fixture.options.with_compilation_limit(3);
        let traces = AtomicUsize::new(0);
        let inspections = Arc::new(AtomicUsize::new(0));
        let mut catalog = KernelCatalog::new(0);

        // Two ordinary executables leave room for one request. The outlined kernel needs both a native call
        // and its enclosing executable, so it must stop after admission regardless of declaration order.
        for (generation, index) in [(1, 1), (2, 2)] {
            let reference = KernelRegion::new("ordinary", fixture.compilation.clone(), |inputs| {
                traces.fetch_add(1, Ordering::Relaxed);
                let inputs = inputs.project_parameters::<ArrayType>()?;
                let product =
                    inputs[0].dot_with_accumulation_type(&inputs[1], &DotDimensionNumbers::matmul(), DataType::F32)?;
                Ok(vec![product.into_value()])
            });
            let explicit = KernelRegion::new("explicit", fixture.compilation.clone(), |inputs| {
                let inputs = inputs.project_parameters::<ArrayType>()?;
                let product =
                    inputs[0].dot_with_accumulation_type(&inputs[1], &DotDimensionNumbers::matmul(), DataType::F32)?;
                Ok(vec![product.add(&product.fill_like(0f32)?)?.into_value()])
            });
            let binding = cpu_binding(b"probe", "unused", 1024).with_inspection_count(inspections.clone());
            let mut proposals = vec![explicit];
            proposals.insert(index - 1, KernelRegion::discover("discovered", binding));
            let result = tuner
                .prepare_contract(
                    &fixture.session,
                    &contract,
                    reference,
                    proposals,
                    &seeds,
                    &options,
                    &AtomicBool::new(false),
                    &mut catalog,
                    generation,
                )
                .unwrap();
            let report = &result.candidates()[index];
            assert_eq!(report.name(), "discovered");
            assert_eq!(report.pattern(), Some(KernelPattern::MatrixProduct));
            assert_eq!(serde_json::to_value(report).unwrap()["pattern"], "MatrixProduct");
            assert_eq!(report.rejection(), Some("insufficient compilation budget for outlining"));
            assert!(report.samples().is_empty());
            assert_eq!(result.candidates()[3 - index].rejection(), None);
            assert_eq!(result.candidates()[3 - index].samples().len(), 3);
        }
        assert_eq!(traces.load(Ordering::Relaxed), 2);
        assert_eq!(inspections.load(Ordering::Relaxed), 2);
        assert_eq!(catalog.generation(), 2);
    }

    #[test]
    fn test_kernel_region_kernel_independent_traces() {
        let fixture = Fixture::new();
        let matrix = ArrayType::new_static(DataType::BF16, [64, 64]);
        let contract = KernelContract::new(
            "product",
            1,
            fixture.contract.environment().clone(),
            KernelNumerics::Exact,
            vec![matrix.clone(), matrix],
            vec![ArrayType::new_static(DataType::F32, [64, 64])],
            vec![],
        )
        .unwrap();
        let first = KernelPattern::MatrixProduct.definition(contract.input_types()).unwrap();
        let second = KernelPattern::MatrixProduct.definition(contract.input_types()).unwrap();
        let ordinary = KernelRegion::new("ordinary", fixture.compilation.clone(), |inputs| {
            let inputs = inputs.project_parameters::<ArrayType>()?;
            let product =
                inputs[0].dot_with_accumulation_type(&inputs[1], &DotDimensionNumbers::matmul(), DataType::F32)?;
            Ok(vec![product.into_value()])
        });

        // A single native compilation is enough for duplicate detection. Never submit the fixture handler.
        let binding = cpu_binding(b"duplicate", "unused", 1024);
        let options = fixture.compilation.with_kernel_compiler_binding(binding);
        let proposals = vec![
            KernelRegion::kernel("first", options.clone(), &first),
            KernelRegion::kernel("second", options, &second),
        ];
        let ones = Array::matrix(64, 64, vec![bf16::ONE; 64 * 64]).unwrap();
        assert_eq!(
            KernelTuner::new(None).prepare_contract(
                &fixture.session,
                &contract,
                ordinary,
                proposals,
                &[vec![ones.clone(), ones]],
                &fixture.options.with_compilation_limit(1),
                &AtomicBool::new(false),
                &mut KernelCatalog::new(0),
                1,
            ),
            Err(KernelTuningError::Invalid { message: "duplicate contract implementation identity".into() }),
        );
    }

    #[test]
    fn test_record_best() {
        let mut fixture = Fixture::new();
        let mut record = fixture.prepare(&KernelTuner::new(None), vec![], &mut KernelCatalog::new(0)).unwrap().record;
        let ordinary = &mut record.candidates[0];
        ordinary.samples = [10, 10, 15].map(Duration::from_micros).to_vec();
        ordinary.startup = Duration::from_micros(2);
        let mut alternative = ordinary.clone();
        alternative.name = "alternative".into();
        record.candidates.push(alternative);

        // An exact tie and a performance miss both preserve the ordinary implementation.
        assert_eq!(record.best(&fixture.options), Ok(0));
        record.candidates[1].samples = [10, 11, 12].map(Duration::from_micros).to_vec();
        assert_eq!(record.best(&fixture.options), Ok(0));
        record.candidates[1].samples = [10, 10, 12].map(Duration::from_micros).to_vec();
        assert_eq!(record.best(&fixture.options), Ok(1));

        // Saving a microsecond per call pays off only after amortizing the extra preparation.
        record.candidates[1].samples = [9, 9, 12].map(Duration::from_micros).to_vec();
        record.candidates[1].startup = Duration::from_micros(13);
        fixture.options = fixture.options.with_call_count(10);
        assert_eq!(record.best(&fixture.options), Ok(0));
        fixture.options = fixture.options.with_call_count(12);
        assert_eq!(record.best(&fixture.options), Ok(1));

        // A faster median cannot compensate for a missed p95 limit.
        fixture.options = fixture.options.with_latency_limit(Duration::from_micros(16));
        record.candidates[1].samples[2] = Duration::from_micros(17);
        record.candidates[1].rejection = record.candidates[1].limit(&fixture.options).map(str::to_owned);
        assert_eq!(record.candidates[1].rejection(), Some("95th percentile exceeds the limit"));
        assert_eq!(record.best(&fixture.options), Ok(0));
    }

    #[test]
    fn test_prepared_kernel_upload() {
        let inputs = [Array::scalar(7u32).unwrap(), Array::vector(vec![1f32, -2.0]).unwrap()];
        let program = identity(&inputs);
        let placed = program.upload(&inputs).unwrap();
        assert_eq!(placed.len(), inputs.len());
        for (array, input) in placed.iter().zip(&inputs) {
            let buffer = array.addressable_shards().next().unwrap().buffer().unwrap();
            assert_eq!(buffer.ready().unwrap().ready(), Ok(true));
            assert_eq!(array.copy_to_host().unwrap(), *input);
        }
    }

    #[test]
    fn test_prepared_kernel_upload_empty() {
        assert!(identity(&[]).upload(&[]).unwrap().is_empty());
    }

    #[test]
    fn test_prepared_kernel_upload_layout() {
        let matrix = ArrayType::new_static(DataType::F32, [2, 3]);
        let elements = [1f32, 2., 3., 4., 5., 6.];
        let dense = Array::from_elements(matrix.clone(), &elements).unwrap();
        let program = identity(std::slice::from_ref(&dense));
        let layout = Layout::Tiled(TiledLayout::new(vec![0, 1], vec![]));
        let input = Array::from_elements(matrix.with_layout(layout), &elements).unwrap();
        assert_ne!(input.storage_bytes(), dense.storage_bytes());
        let placed = program.upload(&[input]).unwrap();
        assert_eq!(placed[0].copy_to_host().unwrap(), dense);
    }

    #[test]
    fn test_prepared_kernel_upload_invalid_inputs() {
        let inputs = [Array::scalar(7u32).unwrap(), Array::vector(vec![1f32, -2.0]).unwrap()];
        let program = identity(&inputs);
        assert_eq!(
            program.upload(&inputs[..1]).unwrap_err(),
            Error::from(ProgramError::InvalidArgument { message: "incorrect contract input count".into() }),
        );

        // The first transfer has already been queued when the second argument fails validation.
        for wrong in [Array::vector(vec![1u32, 2]).unwrap(), Array::scalar(1f32).unwrap()] {
            assert_eq!(
                program.upload(&[inputs[0].clone(), wrong]).unwrap_err(),
                Error::from(ProgramError::InvalidArgument {
                    message: "contract seed type differs from its input".into()
                }),
            );
        }
        let placed = program.upload(&inputs).unwrap();
        assert_eq!(placed[0].copy_to_host().unwrap(), inputs[0]);
        assert_eq!(placed[1].copy_to_host().unwrap(), inputs[1]);
    }

    #[test]
    fn test_prepared_kernel_submit_host() {
        let fixture = Fixture::new();
        let mut catalog = KernelCatalog::new(0);
        fixture.prepare(&KernelTuner::new(None), vec![], &mut catalog).unwrap();
        let selected = catalog.select(&fixture.contract, KernelRequest::new(1, 1)).unwrap();
        let program = selected.program();
        assert_eq!(
            program.submit_host(Vec::new()).r#await().unwrap_err(),
            Error::from(ProgramError::InvalidArgument { message: "incorrect contract input count".into() }),
        );
        let submission = selected.submit(fixture.seeds[1].clone(), PreparedKernel::submit_host).unwrap();
        let result = submission.r#await().unwrap();
        assert_eq!(result[0].as_array().unwrap().copy_to_host().unwrap(), Array::vector(vec![1f32, 2.0]).unwrap());
    }

    #[test]
    fn test_prepared_kernel_submit() {
        let fixture = Fixture::new();
        let mut catalog = KernelCatalog::new(0);
        fixture.prepare(&KernelTuner::new(None), vec![], &mut catalog).unwrap();
        let selected = catalog.select(&fixture.contract, KernelRequest::new(1, 1)).unwrap();
        let program = selected.program();
        let resident = program.upload(&fixture.seeds[0]).unwrap();
        let expected = Array::vector(vec![3f32, 4.0]).unwrap();
        for _ in 0..2 {
            let result = program.submit(resident.clone()).r#await().unwrap();
            assert_eq!(result[0].as_array().unwrap().copy_to_host().unwrap(), expected);
        }
        assert_eq!(resident[0].copy_to_host().unwrap(), fixture.seeds[0][0]);
    }
}
