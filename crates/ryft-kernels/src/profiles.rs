//! Selection and lifetime of warmed kernels and multi-kernel regions.
//!
//! A [`KernelProfile`] identifies one computation, its exact placed array signature, target environment and numerical
//! contract. A [`KernelCatalog`] for one weight generation holds a finite set of already prepared implementations.
//! A [`KernelVariant`] records the conditions under which its publisher qualified it and the cost measured under those
//! conditions. The publisher is responsible for verifying numerical agreement, qualifying the actual launch path and
//! accounting for resources before publication.
//!
//! Selection takes a [`KernelRequest`] describing live conditions. Occupancy counts active logical work items within
//! a fixed physical capacity. Lengths, page numbers, request IDs and prefix contents stay in the input buffers.
//! Changing any of them requires neither a new profile nor compilation. If a graph requires stable addresses, its owner
//! must bind the buffers for the lifetime of the graph and check the actual addresses at launch. Type equality alone
//! cannot establish that a binding is safe.
//!
//! A [`KernelSelection`] borrows its catalog until submission. A [`KernelSubmission`] retains the selected program
//! independently through whole-invocation completion, even after replacement of the catalog. Include the weights,
//! native modules and any reusable storage in the program owner. Use [`KernelSubmission::discard`] to cancel
//! publication and observe any asynchronous error. Neither dropping a submission nor discarding its results
//! rolls back mutations. Use private replacements for state that must survive cancellation.

use std::ops::RangeInclusive;
use std::sync::Arc;
use std::time::Duration;

use thiserror::Error;

use ryft_core::{ArrayIrType, ArrayType, DeviceMesh, Execution, Layout, TiledLayout, Tolerance, TypeError, Typed};

use crate::compilation::VerifiedKernel;
use crate::operations::KernelExtension;

/// Errors building a catalog or binding a request before backend submission.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum KernelProfileError {
    #[error("invalid kernel profile: {message}")]
    Invalid { message: &'static str },

    #[error(transparent)]
    Type(#[from] TypeError),

    #[error("kernel variant `{name}` is already published for this profile")]
    Duplicate { name: String },

    #[error("requested kernel generation {requested} but the published generation is {published}")]
    Generation { requested: u64, published: u64 },

    #[error("no warmed implementation for this kernel profile")]
    Missing,

    #[error("no warmed kernel variant satisfies the request")]
    Incompatible,

    #[error("expected {expected} kernel inputs but received {actual}")]
    InputCount { expected: usize, actual: usize },

    #[error("input {index} has type `{actual}` but the kernel profile requires `{expected}`")]
    InputType { index: usize, expected: ArrayType, actual: ArrayType },
}

/// Environment in which the publisher measured the implementations of a [`KernelProfile`]. A device target binds an
/// ordered [`DeviceMesh`] to two independent backend keys. Keep the same environment for competing implementations,
/// including an ordinary fallback measured alongside a kernel.
///
/// The keys must use stable encodings. For example, an XLA publisher can use the configuration key of its kernel
/// execution facts and the configuration of its compiler binding. Include any additional driver or library versions
/// that affect qualification. Debug strings do not provide stable identities.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum KernelProfileTarget {
    /// The portable host interpreter in the current process.
    Interpreter,

    /// An execution environment with a fixed placement and runtime and compiler identities.
    Device {
        /// Physical device and process identifiers in logical mesh order.
        mesh: DeviceMesh,

        /// Platform, runtime version, plugin capabilities and ordered device facts.
        execution: Arc<[u8]>,

        /// Compiler and adapter configuration shared by this qualification run.
        compiler: Arc<[u8]>,
    },
}

/// Required agreement with the publisher's reference results. The publisher checks the values before publishing a
/// variant. Catalog selection compares policies by equality, without inferring that one tolerance implies another.
/// Compiler settings such as rounding mode belong to the target configuration.
///
/// # Example
///
/// A kernel updates keys and values and returns attention. Only the attention may differ from the reference.
///
/// ```rust
/// # use ryft_core::Tolerance;
/// # use ryft_kernels::KernelNumerics;
/// # fn example() -> Result<(), ryft_core::ProgramError> {
/// let attention = Tolerance::new(0.0, 1.0 / 128.0, 0)?;
/// let policy = KernelNumerics::PerOutput([
///     KernelNumerics::Exact,
///     KernelNumerics::Exact,
///     KernelNumerics::Approximate(attention),
/// ].into());
/// # Ok(())
/// # }
/// # example().unwrap();
/// ```
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum KernelNumerics {
    /// Require identical element bits, including signed zeros and NaN payloads.
    Exact,

    /// Allow the absolute, relative or ULP error bounds of [`Tolerance`]. For example, a pure relative tolerance
    /// requires numerical equality at a zero reference value.
    Approximate(Tolerance),

    /// Specify one policy for each result in [`KernelProfile::output_types`] order. Entries cannot themselves be
    /// per-output policies.
    PerOutput(Arc<[KernelNumerics]>),

    /// Identify an application-defined comparison by a nonblank, stable identifier. Change the identifier whenever
    /// the comparison changes.
    Custom(Arc<str>),
}

impl KernelNumerics {
    /// Validates a single result policy, including when it applies uniformly to every result.
    fn validate_result(&self) -> Result<(), KernelProfileError> {
        match self {
            Self::Exact | Self::Approximate(_) => Ok(()),
            Self::PerOutput(_) => Err(KernelProfileError::Invalid { message: "nested per-output numerical policy" }),
            Self::Custom(name) if name.trim().is_empty() => {
                Err(KernelProfileError::Invalid { message: "empty custom numerical policy" })
            }
            Self::Custom(_) => Ok(()),
        }
    }
}

/// Static contract shared by implementations that may substitute for one another. Equality includes the full
/// [`ArrayType`] of every input and result, including placement, memory and layout.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct KernelProfile {
    /// Identity of the computation, including the interpretation of any state slots.
    name: Arc<str>,

    /// Device and software environment in which the measurements are valid.
    target: KernelProfileTarget,

    /// Required agreement with the reference results.
    numerics: KernelNumerics,

    /// Physical capacity of the inputs, including any scalar prefetch values.
    inputs: Arc<[ArrayType]>,

    /// Result signature in the order expected by the caller.
    outputs: Arc<[ArrayType]>,
}

impl KernelProfile {
    /// Describes a region with a fixed array signature. For a single verified kernel, prefer [`Self::from_kernel`].
    /// Give each distinct computation a unique `name`, even when its array signature matches another region. Include
    /// device identity and relevant compiler and library versions in `target` and the required numerical agreement
    /// in `numerics`. A change in any of these fields requires independent qualification.
    ///
    /// # Errors
    ///
    /// Returns an error for a blank name or custom policy, empty device keys, a nested or incorrectly sized per-output
    /// policy, a dynamic extent, or an invalid placement or layout.
    pub fn new(
        name: impl Into<String>,
        target: KernelProfileTarget,
        numerics: KernelNumerics,
        inputs: Vec<ArrayType>,
        outputs: Vec<ArrayType>,
    ) -> Result<Self, KernelProfileError> {
        let name = name.into();
        if name.trim().is_empty() {
            return Err(KernelProfileError::Invalid { message: "empty computation name" });
        }

        if let KernelProfileTarget::Device { execution, compiler, .. } = &target
            && (execution.is_empty() || compiler.is_empty())
        {
            return Err(KernelProfileError::Invalid { message: "empty execution or compiler configuration" });
        }

        if let KernelNumerics::PerOutput(policies) = &numerics {
            if policies.len() != outputs.len() {
                return Err(KernelProfileError::Invalid { message: "expected one numerical policy per output" });
            }

            for policy in policies.iter() {
                policy.validate_result()?;
            }
        } else {
            numerics.validate_result()?;
        }

        for r#type in inputs.iter().chain(&outputs) {
            if r#type.static_dimensions().is_none() {
                return Err(KernelProfileError::Invalid { message: "expected static array dimensions" });
            }

            if let Some(sharding) = r#type.sharding() {
                r#type.clone().with_sharding(sharding.clone()).map_err(TypeError::from)?;
                if let KernelProfileTarget::Device { mesh, .. } = &target
                    && sharding.mesh() != mesh.logical_mesh()
                {
                    return Err(KernelProfileError::Invalid { message: "sharding differs from target mesh" });
                }
            }

            // A compact layout also checks the storage size when no layout was requested. Keep that choice out of the
            // profile so an unspecified layout stays distinct from an explicit one.
            let layout = r#type
                .layout()
                .cloned()
                .unwrap_or_else(|| Layout::Tiled(TiledLayout::new((0..r#type.rank()).rev().collect(), vec![])));
            r#type.validate_shard_layout(&layout, r#type.sharding(), false)?;
        }

        Ok(Self { name: name.into(), target, numerics, inputs: inputs.into(), outputs: outputs.into() })
    }

    /// Uses the verified definition's semantic key and infers the placed results from the input types in call order.
    /// Prefetch values follow the read-only and read-write parameters.
    ///
    /// # Errors
    ///
    /// Returns an error for a missing semantic key, incompatible input types or any error of [`Self::new`].
    pub fn from_kernel<Extension: KernelExtension>(
        kernel: &VerifiedKernel<'_, Extension>,
        target: KernelProfileTarget,
        numerics: KernelNumerics,
        inputs: Vec<ArrayType>,
    ) -> Result<Self, KernelProfileError> {
        let definition = kernel.definition();
        let types = inputs.iter().cloned().map(ArrayIrType::Array).collect::<Vec<_>>();
        let outputs = definition.operation().output_types_for(&types)?;
        let outputs =
            outputs.iter().map(<&ArrayType>::try_from).map(|r#type| r#type.cloned()).collect::<Result<_, _>>()?;
        Self::new(definition.semantic_key()?, target, numerics, inputs, outputs)
    }

    /// Returns the identity of the computation.
    #[inline]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns the hardware and software identity.
    #[inline]
    pub fn target(&self) -> &KernelProfileTarget {
        &self.target
    }

    /// Returns the numerical policy used for qualification.
    #[inline]
    pub fn numerics(&self) -> &KernelNumerics {
        &self.numerics
    }

    /// Returns the required placed input types.
    #[inline]
    pub fn input_types(&self) -> &[ArrayType] {
        &self.inputs
    }

    /// Returns the qualified result types.
    #[inline]
    pub fn output_types(&self) -> &[ArrayType] {
        &self.outputs
    }

    /// Checks actual inputs without reading array contents, staging a program or consulting a compiler.
    ///
    /// # Errors
    ///
    /// Returns an error for a different input count or the first differing type.
    pub fn validate_inputs<V: Typed<Type = ArrayType>>(&self, inputs: &[V]) -> Result<(), KernelProfileError> {
        if inputs.len() != self.inputs.len() {
            return Err(KernelProfileError::InputCount { expected: self.inputs.len(), actual: inputs.len() });
        }

        for (index, (input, expected)) in inputs.iter().zip(self.inputs.iter()).enumerate() {
            let actual = input.r#type();
            if actual.as_ref() != expected {
                return Err(KernelProfileError::InputType {
                    index,
                    expected: expected.clone(),
                    actual: actual.into_owned(),
                });
            }
        }

        Ok(())
    }
}

/// Graph execution qualified for an implementation. A request must match the mode exactly.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum KernelReplay {
    /// Ordinary submissions without capture.
    #[default]
    Uncaptured,

    /// Only supported segments replay. Other launches stay outside capture.
    Segmented,

    /// A graph covers the entire profiled region.
    Whole,
}

/// Conditions and measured costs of one warmed implementation. Record separate variants for occupancy ranges with
/// different performance. Costs describe the complete region on the same workload.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KernelVariant {
    /// Implementation and configuration identifier within its profile.
    name: String,

    /// Inclusive range of qualified active work item counts.
    occupancy: RangeInclusive<usize>,

    /// One-time preparation, including compilation, module loading and graph setup.
    startup: Duration,

    /// Median latency through completion, excluding preparation.
    median: Duration,

    /// 95th percentile latency through completion.
    p95: Duration,

    /// Temporary storage required to execute the variant.
    scratch_bytes: u64,

    /// Whether active slots may change between submissions.
    changing_membership: bool,

    /// Whether this implementation is reserved for requests with no applicable primary variant.
    fallback: bool,

    /// Scope of the qualified capture.
    replay: KernelReplay,
}

impl KernelVariant {
    /// Creates an uncaptured primary variant for fixed membership with no scratch requirement.
    ///
    /// # Errors
    ///
    /// Returns an error for an empty name or range, or a 95th percentile smaller than the median.
    pub fn new(
        name: impl Into<String>,
        occupancy: RangeInclusive<usize>,
        startup: Duration,
        median: Duration,
        p95: Duration,
    ) -> Result<Self, KernelProfileError> {
        let name = name.into();
        if name.trim().is_empty() || occupancy.is_empty() || p95 < median {
            return Err(KernelProfileError::Invalid { message: "invalid variant name, occupancy or latency" });
        }
        Ok(Self {
            name,
            occupancy,
            startup,
            median,
            p95,
            scratch_bytes: 0,
            changing_membership: false,
            fallback: false,
            replay: KernelReplay::Uncaptured,
        })
    }

    /// Sets the required temporary storage in bytes.
    #[inline]
    pub fn with_scratch_bytes(mut self, bytes: u64) -> Self {
        self.scratch_bytes = bytes;
        self
    }

    /// Records whether this variant supports a change of active slots.
    #[inline]
    pub fn with_changing_membership(mut self, supported: bool) -> Self {
        self.changing_membership = supported;
        self
    }

    /// Reserves the variant for requests with no compatible primary when `fallback` is true.
    #[inline]
    pub fn with_fallback(mut self, fallback: bool) -> Self {
        self.fallback = fallback;
        self
    }

    /// Records the actual qualified graph mode. This field does not enable capture in a backend.
    #[inline]
    pub fn with_replay(mut self, replay: KernelReplay) -> Self {
        self.replay = replay;
        self
    }

    /// Returns the implementation identifier.
    #[inline]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns the qualified range of active work items.
    #[inline]
    pub fn occupancy(&self) -> RangeInclusive<usize> {
        self.occupancy.clone()
    }

    /// Returns the measured one-time preparation cost.
    #[inline]
    pub fn startup(&self) -> Duration {
        self.startup
    }

    /// Returns the measured median latency.
    #[inline]
    pub fn median(&self) -> Duration {
        self.median
    }

    /// Returns the measured 95th percentile latency.
    #[inline]
    pub fn p95(&self) -> Duration {
        self.p95
    }

    /// Returns the required temporary storage in bytes.
    #[inline]
    pub fn scratch_bytes(&self) -> u64 {
        self.scratch_bytes
    }

    /// Returns whether the active slots can change between calls.
    #[inline]
    pub fn supports_changing_membership(&self) -> bool {
        self.changing_membership
    }

    /// Returns whether this is a fallback implementation.
    #[inline]
    pub fn is_fallback(&self) -> bool {
        self.fallback
    }

    /// Returns the qualified replay mode.
    #[inline]
    pub fn replay(&self) -> KernelReplay {
        self.replay
    }

    /// Returns whether the live request fits this implementation's qualified envelope.
    fn accepts(&self, request: KernelRequest) -> bool {
        self.occupancy.contains(&request.occupancy)
            && self.scratch_bytes <= request.scratch_limit
            && self.p95 <= request.latency_limit
            && (!request.changing_membership || self.changing_membership)
            && self.replay == request.replay
    }
}

/// Live admission conditions, separate from the [`KernelProfile`] and the compiled artifact.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct KernelRequest {
    /// Required weight generation.
    generation: u64,

    /// Active logical work items.
    occupancy: usize,

    /// Available temporary storage.
    scratch_limit: u64,

    /// Maximum admitted 95th percentile latency.
    latency_limit: Duration,

    /// Whether a request changes the assignment of work to slots.
    changing_membership: bool,

    /// Required graph mode.
    replay: KernelReplay,
}

impl KernelRequest {
    /// Requests uncaptured execution with fixed membership and no storage or latency limit.
    #[inline]
    pub fn new(generation: u64, occupancy: usize) -> Self {
        Self {
            generation,
            occupancy,
            scratch_limit: u64::MAX,
            latency_limit: Duration::MAX,
            changing_membership: false,
            replay: KernelReplay::Uncaptured,
        }
    }

    /// Limits temporary storage to the available bytes.
    #[inline]
    pub fn with_scratch_limit(mut self, bytes: u64) -> Self {
        self.scratch_limit = bytes;
        self
    }

    /// Limits admission by the measured 95th percentile. This cannot guarantee a deadline.
    #[inline]
    pub fn with_latency_limit(mut self, limit: Duration) -> Self {
        self.latency_limit = limit;
        self
    }

    /// Requires support for changed slot assignments when `changed` is true.
    #[inline]
    pub fn with_changing_membership(mut self, changed: bool) -> Self {
        self.changing_membership = changed;
        self
    }

    /// Requires an exact graph mode match, including for fallback variants.
    #[inline]
    pub fn with_replay(mut self, replay: KernelReplay) -> Self {
        self.replay = replay;
        self
    }
}

/// Already warmed programs for a single weight generation. Use a common program type `P` for the competing
/// implementations. It can be an enum or include owners of immutable bound weights. Mutation requires exclusive
/// access, so selection and submission cannot span an invalidation.
#[derive(Debug)]
pub struct KernelCatalog<P> {
    /// Generation shared by every published program.
    generation: u64,

    /// Small finite set of qualified variants, in publication order.
    entries: Vec<Entry<P>>,
}

impl<P> KernelCatalog<P> {
    /// Creates an empty catalog for `generation`.
    #[inline]
    pub fn new(generation: u64) -> Self {
        Self { generation, entries: Vec::new() }
    }

    /// Returns the generation accepted for new requests.
    #[inline]
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// Lists warmed alternatives for this exact profile in publication order.
    #[inline]
    pub fn variants(&self, profile: &KernelProfile) -> impl Iterator<Item = &KernelVariant> {
        self.entries.iter().filter(move |entry| &entry.profile == profile).map(|entry| &entry.variant)
    }

    /// Publishes a qualified program. The publisher must check the program against the profile, including its results
    /// and numerical policy, and own the resources required by the program for this generation.
    ///
    /// # Errors
    ///
    /// Returns [`KernelProfileError::Duplicate`] if the name is already in use for this profile.
    pub fn publish(
        &mut self,
        profile: &KernelProfile,
        variant: KernelVariant,
        program: P,
    ) -> Result<(), KernelProfileError> {
        if self.variants(profile).any(|published| published.name == variant.name) {
            return Err(KernelProfileError::Duplicate { name: variant.name });
        }
        self.entries.push(Entry { profile: profile.clone(), variant, program: Arc::new(program) });
        Ok(())
    }

    /// Removes every implementation of the given profile from future selection and returns the number removed.
    /// Pending submissions keep their selected program alive.
    pub fn invalidate(&mut self, profile: &KernelProfile) -> usize {
        let count = self.entries.len();
        self.entries.retain(|entry| &entry.profile != profile);
        count - self.entries.len()
    }

    /// Replaces the entire catalog with an independently prepared generation. Prior submissions retain their programs
    /// but no new request can select one from the old generation.
    ///
    /// # Errors
    ///
    /// Returns an error without changing the catalog if the new generation does not strictly increase.
    pub fn replace(&mut self, next: Self) -> Result<(), KernelProfileError> {
        if next.generation <= self.generation {
            return Err(KernelProfileError::Invalid { message: "replacement generation must increase" });
        }
        *self = next;
        Ok(())
    }

    /// Selects the compatible primary with the lowest median, breaking ties by tail latency and then publication order.
    /// Only if all primaries are ineligible does the same ranking apply to fallbacks. This path does not trace,
    /// compile, upload buffers or retry a failed submission.
    ///
    /// # Errors
    ///
    /// Distinguishes stale or future generations, unknown profiles and requests outside every warmed variant.
    pub fn select(
        &self,
        profile: &KernelProfile,
        request: KernelRequest,
    ) -> Result<KernelSelection<'_, P>, KernelProfileError> {
        if request.generation != self.generation {
            return Err(KernelProfileError::Generation { requested: request.generation, published: self.generation });
        }

        let mut candidates = self.entries.iter().filter(|entry| &entry.profile == profile).peekable();
        if candidates.peek().is_none() {
            return Err(KernelProfileError::Missing);
        }

        let entry = candidates
            .filter(|entry| entry.variant.accepts(request))
            .min_by_key(|entry| (entry.variant.fallback, entry.variant.median, entry.variant.p95))
            .ok_or(KernelProfileError::Incompatible)?;

        Ok(KernelSelection { generation: self.generation, entry })
    }
}

/// A borrowed choice of program for one request. Submit before changing the catalog.
#[derive(Debug)]
pub struct KernelSelection<'o, P> {
    /// Generation checked at selection.
    generation: u64,

    /// Matching published entry.
    entry: &'o Entry<P>,
}

impl<P> KernelSelection<'_, P> {
    /// Returns the measurements and admission limits of the selected program.
    #[inline]
    pub fn variant(&self) -> &KernelVariant {
        &self.entry.variant
    }

    /// Borrows the warmed program, for example to place inputs in its session before submission.
    #[inline]
    pub fn program(&self) -> &P {
        &self.entry.program
    }

    /// Validates actual input types, then calls `submit` once. The backend must validate any remaining constraints,
    /// including device ownership, buffer lifetimes, aliasing and data-dependent indices. Its [`Execution`] must cover
    /// every use of the selected resources. Report errors before enqueue with [`Execution::ready`]. After enqueue a
    /// backend must establish completion even if reconstruction fails.
    ///
    /// # Errors
    ///
    /// Returns the error of [`KernelProfile::validate_inputs`] before invoking `submit`.
    pub fn submit<V: Typed<Type = ArrayType>, T, E>(
        self,
        inputs: Vec<V>,
        submit: impl FnOnce(&P, Vec<V>) -> Execution<T, E>,
    ) -> Result<KernelSubmission<P, T, E>, KernelProfileError> {
        self.entry.profile.validate_inputs(&inputs)?;
        let program = self.entry.program.clone();
        let execution = submit(&program, inputs);
        Ok(KernelSubmission {
            generation: self.generation,
            predecessors: Vec::new(),
            execution: Some(execution),
            program,
        })
    }
}

/// Submission that pins its warmed program through completion. Dropping it waits for completion and discards the
/// result, including any error. Await or discard explicitly to observe failures.
#[must_use = "await the submission or discard its result after completion"]
pub struct KernelSubmission<P, T, E> {
    /// Generation used to execute this submission.
    generation: u64,

    /// Earlier invocations whose pending output handles were passed to the next stage.
    predecessors: Vec<Execution<(), E>>,

    /// Last invocation. Absent after a wait or if a predecessor failed to produce output handles.
    execution: Option<Execution<T, E>>,

    /// Keeps the program and its bound resources alive until the invocation has drained.
    program: Arc<P>,
}

impl<P, T, E> KernelSubmission<P, T, E> {
    /// Returns the generation of this result even after a catalog replacement.
    #[inline]
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// Checks the entire chain without blocking. Returns `Ok(false)` while any stage is pending, even after another
    /// stage fails. Await the submission to observe reconstruction errors.
    ///
    /// # Errors
    ///
    /// Returns the first asynchronous failure in submission order once all stages are terminal.
    pub fn is_ready(&self) -> Result<bool, E> {
        let mut result = Ok(true);
        let previous = self.predecessors.iter().map(Execution::is_ready);
        for status in previous.chain(self.execution.iter().map(Execution::is_ready)) {
            if matches!(status, Ok(false)) {
                return Ok(false);
            }
            result = result.and(status);
        }
        result
    }

    /// Enqueues work on the pending output handles immediately, without first waiting for the producer. For example,
    /// the next stage can enqueue a copy into an owned host buffer. The backend must order the copy after the producer
    /// and return an [`Execution`] covering every use of the destination. Never read pending storage on the host from
    /// `submit`. The [submission contract](KernelSelection::submit) applies to each stage.
    ///
    /// If a stage cannot produce handles, later callbacks are skipped. An asynchronous failure can arrive after all
    /// stages have been submitted. Waiting, discarding and dropping drain every submitted stage before releasing the
    /// program, even on failure.
    pub fn then<U>(mut self, submit: impl FnOnce(T) -> Execution<U, E>) -> KernelSubmission<P, U, E> {
        let mut output = None;
        if let Some(producer) = self.execution.take() {
            // Retain the original completion and its error mapping, including on a reconstruction failure.
            // Install it before invoking user code so unwinding also drains the producer.
            self.predecessors.push(producer.and_then(|value| {
                output = Some(value);
                Ok(())
            }));
        }

        let execution = output.map(submit);
        KernelSubmission {
            generation: self.generation,
            predecessors: std::mem::take(&mut self.predecessors),
            execution,
            program: Arc::clone(&self.program),
        }
    }

    /// Waits for completion before releasing the selected program.
    ///
    /// # Errors
    ///
    /// Returns the first failure in submission order. Within each stage completion failures take precedence over
    /// reconstruction failures, as for [`Execution::await`].
    #[inline]
    pub fn r#await(mut self) -> Result<T, E> {
        let previous = self.drain_predecessors();
        let result = self.execution.take().map(Execution::r#await);
        previous?;
        result.expect("only a failed predecessor can prevent submission")
    }

    /// Cancels publication, drains submitted work and discards any successful result.
    ///
    /// # Errors
    ///
    /// Reports the same failures as [`Self::await`].
    #[inline]
    pub fn discard(self) -> Result<(), E> {
        self.r#await().map(drop)
    }

    /// Always visit later stages, retaining the first failure.
    fn drain_predecessors(&mut self) -> Result<(), E> {
        let mut result = Ok(());
        for execution in self.predecessors.drain(..) {
            result = result.and(execution.r#await());
        }
        result
    }
}

impl<P, T, E> Drop for KernelSubmission<P, T, E> {
    #[inline]
    fn drop(&mut self) {
        drop(self.drain_predecessors());
        if let Some(execution) = self.execution.take() {
            // There is no caller to receive an asynchronous failure on implicit cancellation.
            drop(execution.r#await());
        }
    }
}

/// A published variant and the resources shared with its outstanding submissions.
#[derive(Debug)]
struct Entry<P> {
    /// Exact contract required by this variant.
    profile: KernelProfile,

    /// Limits and measurements for selection.
    variant: KernelVariant,

    /// The warmed program, its bindings and their owners.
    program: Arc<P>,
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Weak};
    use std::time::Duration;

    use pretty_assertions::assert_eq;

    use ryft_core::{
        Array, ArrayType, DataType, Device, DeviceMesh, DimensionBounds, DimensionVariable, Execution, Layout,
        LogicalMesh, MeshAxis, MeshAxisType, ReferenceCompletion, ReferenceCompletionBackend, Shape, Sharding,
        ShardingDimension, ShardingError, StridedLayout, TiledLayout, Tolerance, TypeError,
    };
    use ryft_macros::kernel;

    use super::KernelNumerics::{Approximate, Custom, Exact, PerOutput};
    use super::KernelProfileTarget::Interpreter;
    use super::{
        KernelCatalog, KernelProfile, KernelProfileError, KernelProfileTarget, KernelReplay, KernelRequest,
        KernelVariant,
    };

    /// Doubles a single vector in a verified kernel.
    #[kernel(crate = "crate")]
    fn double(
        #[input(data_type = I32, rank = 1)] input: &Array,
        #[output(data_type = I32, shape = [input.shape()[0]])] output: &mut Array,
    ) {
        output.store(input.load() + input.load());
    }

    /// One physical device with independently varied runtime and compiler identities.
    fn device_target(id: usize, execution: &[u8], compiler: &[u8]) -> KernelProfileTarget {
        let logical = LogicalMesh::new(vec![MeshAxis::new("x", 1, MeshAxisType::Explicit).unwrap()]).unwrap();
        let mesh = DeviceMesh::new(logical, vec![Device::new(id, 0)]).unwrap();
        KernelProfileTarget::Device { mesh, execution: execution.into(), compiler: compiler.into() }
    }

    /// One fixed region signature shared by the ranking and lifetime tests.
    fn profile() -> KernelProfile {
        let vector = ArrayType::new_static(DataType::I32, [2]);
        KernelProfile::new("step", Interpreter, Exact, vec![vector.clone()], vec![vector]).unwrap()
    }

    /// Records the costs of a warmed two-slot implementation.
    fn variant(name: &str, median: u64, p95: u64) -> KernelVariant {
        KernelVariant::new(
            name,
            1..=2,
            Duration::from_secs(1),
            Duration::from_micros(median),
            Duration::from_micros(p95),
        )
        .unwrap()
    }

    /// The last owner of the weights must survive the actual wait, including during implicit cancellation.
    struct Pending {
        weights: Weak<()>,
        waited: Arc<AtomicBool>,
    }

    impl ReferenceCompletionBackend for Pending {
        fn r#await(&self) -> Result<(), Arc<str>> {
            assert!(self.weights.upgrade().is_some());
            self.waited.store(true, Ordering::SeqCst);
            Ok(())
        }

        fn is_ready(&self) -> Result<bool, Arc<str>> {
            Ok(self.waited.load(Ordering::SeqCst))
        }
    }

    #[test]
    fn test_kernel_profile_new() {
        assert_eq!(
            KernelProfile::new(" ", Interpreter, Exact, vec![], vec![]),
            Err(KernelProfileError::Invalid { message: "empty computation name" }),
        );
        let rows = DimensionVariable::new("rows", DimensionBounds::unbounded());
        let dynamic = ArrayType::new(DataType::I32, Shape::new(vec![rows.into()]));
        assert_eq!(
            KernelProfile::new("step", Interpreter, Exact, vec![], vec![dynamic]),
            Err(KernelProfileError::Invalid { message: "expected static array dimensions" }),
        );
    }

    #[test]
    fn test_kernel_profile_new_target() {
        let invalid = KernelProfileError::Invalid { message: "empty execution or compiler configuration" };
        for target in [device_target(0, &[], &[2]), device_target(0, &[1], &[])] {
            assert_eq!(KernelProfile::new("step", target, Exact, vec![], vec![]), Err(invalid.clone()));
        }
        let logical = LogicalMesh::new(vec![MeshAxis::new("y", 1, MeshAxisType::Explicit).unwrap()]).unwrap();
        let sharding = Sharding::new(logical, vec![]).unwrap();
        let scalar = ArrayType::scalar(DataType::I32).with_sharding(sharding).unwrap();
        assert_eq!(
            KernelProfile::new("step", device_target(0, &[1], &[2]), Exact, vec![], vec![scalar]),
            Err(KernelProfileError::Invalid { message: "sharding differs from target mesh" }),
        );
    }

    #[test]
    fn test_kernel_profile_new_numerics() {
        let outputs = vec![ArrayType::scalar(DataType::F32)];
        let invalid = KernelProfileError::Invalid { message: "empty custom numerical policy" };
        for policy in [Custom(" ".into()), PerOutput(Arc::new([Custom("".into())]))] {
            assert_eq!(KernelProfile::new("step", Interpreter, policy, vec![], outputs.clone()), Err(invalid.clone()));
        }
        assert_eq!(
            KernelProfile::new("step", Interpreter, PerOutput(Arc::new([])), vec![], outputs.clone()),
            Err(KernelProfileError::Invalid { message: "expected one numerical policy per output" }),
        );
        let nested = PerOutput(Arc::new([PerOutput(Arc::new([Exact]))]));
        assert_eq!(
            KernelProfile::new("step", Interpreter, nested, vec![], outputs),
            Err(KernelProfileError::Invalid { message: "nested per-output numerical policy" }),
        );
    }

    #[test]
    fn test_kernel_profile_new_identity() {
        let tolerance = Approximate(Tolerance::new(0.0, 1.0 / 128.0, 0).unwrap());
        let policy = PerOutput(Arc::new([Exact, tolerance.clone()]));
        let target = device_target(0, &[1], &[2]);
        let outputs = vec![ArrayType::scalar(DataType::BF16); 2];
        let make = |target, policy| KernelProfile::new("step", target, policy, vec![], outputs.clone()).unwrap();
        let profile = make(target.clone(), policy.clone());
        assert_eq!(profile.target(), &target);
        assert_eq!(profile.numerics(), &policy);
        let published = HashMap::from([(profile.clone(), 1)]);
        assert_eq!(published.get(&profile), Some(&1));
        assert_eq!(published.get(&make(device_target(0, &[1], &[2]), policy.clone())), Some(&1));
        assert_eq!(published.get(&make(device_target(1, &[1], &[2]), policy.clone())), None);
        assert_eq!(published.get(&make(device_target(0, &[1, 2], &[2]), policy.clone())), None);
        assert_eq!(published.get(&make(device_target(0, &[1], &[2, 2]), policy)), None);
        assert_eq!(published.get(&make(target.clone(), PerOutput(Arc::new([tolerance, Exact])))), None);
        let tighter = Approximate(Tolerance::new(0.0, 1.0 / 256.0, 0).unwrap());
        assert_eq!(published.get(&make(target.clone(), PerOutput(Arc::new([Exact, tighter])))), None);
        assert_ne!(make(target.clone(), Exact), make(target, Custom("exact".into())));
    }

    #[test]
    fn test_kernel_profile_new_validates_storage() {
        let vector = ArrayType::new_static(DataType::F32, [usize::MAX / 4 + 1]);
        let layout = Layout::Tiled(TiledLayout::new(vec![0], vec![]));
        let error = vector.clone().with_layout(layout).validate_layout().unwrap_err();
        assert_eq!(
            KernelProfile::new("step", Interpreter, Exact, vec![vector], vec![]),
            Err(KernelProfileError::Type(error)),
        );
    }

    #[test]
    fn test_kernel_profile_new_shard_layout() {
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let target = KernelProfileTarget::Device {
            mesh: DeviceMesh::new(mesh.clone(), vec![Device::new(0, 0), Device::new(1, 0)]).unwrap(),
            execution: Arc::new([1]),
            compiler: Arc::new([2]),
        };
        let columns =
            Sharding::new(mesh, vec![ShardingDimension::Replicated, ShardingDimension::sharded(["x"])]).unwrap();
        let matrix = ArrayType::new_static(DataType::F32, [4, 4]).with_sharding(columns).unwrap();
        let local = matrix.clone().with_layout(Layout::Strided(StridedLayout::new(vec![8, 4])));
        let profile = KernelProfile::new("step", target.clone(), Exact, vec![local.clone()], vec![]).unwrap();
        assert_eq!(profile.input_types(), std::slice::from_ref(&local));
        let unplaced = local.clone().with_sharding(None).unwrap();
        assert_eq!(
            profile.validate_inputs(std::slice::from_ref(&unplaced)),
            Err(KernelProfileError::InputType { index: 0, expected: local, actual: unplaced.clone() }),
        );
        let error = unplaced.validate_layout().unwrap_err();
        assert_eq!(
            KernelProfile::new("step", target.clone(), Exact, vec![], vec![unplaced]),
            Err(KernelProfileError::Type(error)),
        );
        let stale = matrix.with_shape(Shape::new(vec![]));
        assert_eq!(
            KernelProfile::new("step", target, Exact, vec![stale], vec![]),
            Err(KernelProfileError::Type(
                ShardingError::ShardingRankMismatch { sharding_rank: 2, array_rank: 0 }.into()
            )),
        );
    }

    #[test]
    fn test_kernel_profile_from_kernel() {
        let vector = ArrayType::new_static(DataType::I32, [2]);
        let (definition, binder) = double::specialize(&vector).unwrap();
        let verified = definition.verify().unwrap();
        let profile = KernelProfile::from_kernel(&verified, Interpreter, Exact, vec![vector.clone()]).unwrap();
        assert_eq!(profile.name(), definition.semantic_key().unwrap());
        assert_eq!(profile.target(), &Interpreter);
        assert_eq!(profile.numerics(), &Exact);
        assert_eq!(
            KernelProfile::from_kernel(&verified, Interpreter, PerOutput(Arc::new([])), vec![vector.clone()]),
            Err(KernelProfileError::Invalid { message: "expected one numerical policy per output" }),
        );
        assert_eq!(profile.output_types(), &[vector]);
        assert_eq!(
            KernelProfile::from_kernel(&verified, Interpreter, Exact, vec![]),
            Err(KernelProfileError::Type(TypeError::invalid(
                "`kernel_call` input types do not match its logical signature"
            ))),
        );
        let mut catalog = KernelCatalog::new(4);
        catalog.publish(&profile, variant("host", 2, 3), definition).unwrap();
        for values in [[1i32, 3], [5, 4]] {
            let input = Array::vector(values.to_vec()).unwrap();
            let (input, finish) = binder.bind(&input).unwrap();
            let selection = catalog.select(&profile, KernelRequest::new(4, 2)).unwrap();
            let pending = selection
                .submit(vec![input], |program, inputs| Execution::ready(program.interpret(inputs, 1)))
                .unwrap();
            let result = finish(pending.r#await().unwrap());
            assert_eq!(result, Ok(Array::vector(values.map(|value| value * 2).to_vec()).unwrap()));
        }
    }

    #[test]
    fn test_kernel_profile_name() {
        assert_eq!(profile().name(), "step");
    }

    #[test]
    fn test_kernel_profile_target() {
        assert_eq!(profile().target(), &Interpreter);
    }

    #[test]
    fn test_kernel_profile_numerics() {
        assert_eq!(profile().numerics(), &Exact);
    }

    #[test]
    fn test_kernel_profile_input_types() {
        assert_eq!(profile().input_types(), &[ArrayType::new_static(DataType::I32, [2])]);
    }

    #[test]
    fn test_kernel_profile_output_types() {
        assert_eq!(profile().output_types(), &[ArrayType::new_static(DataType::I32, [2])]);
    }

    #[test]
    fn test_kernel_profile_validate_inputs() {
        let profile = profile();
        assert_eq!(profile.validate_inputs(&[Array::vector(vec![5i32, 0]).unwrap()]), Ok(()));
        assert_eq!(
            profile.validate_inputs::<Array>(&[]),
            Err(KernelProfileError::InputCount { expected: 1, actual: 0 }),
        );
        let expected = profile.input_types()[0].clone();
        let actual = expected.clone().with_layout(Layout::Strided(StridedLayout::new(vec![4])));
        assert_eq!(
            profile.validate_inputs(std::slice::from_ref(&actual)),
            Err(KernelProfileError::InputType { index: 0, expected, actual }),
        );
    }

    #[test]
    fn test_kernel_variant_new() {
        let error = KernelProfileError::Invalid { message: "invalid variant name, occupancy or latency" };
        for (name, range, p95) in [("", 0..=1, 1), ("x", std::ops::RangeInclusive::new(2, 1), 1), ("x", 1..=1, 0)] {
            assert_eq!(
                KernelVariant::new(name, range, Duration::ZERO, Duration::from_secs(1), Duration::from_secs(p95)),
                Err(error.clone()),
            );
        }
    }

    #[test]
    fn test_kernel_variant_with_scratch_bytes() {
        assert_eq!(variant("step", 2, 3).with_scratch_bytes(256).scratch_bytes(), 256);
    }

    #[test]
    fn test_kernel_variant_with_changing_membership() {
        assert!(variant("step", 2, 3).with_changing_membership(true).supports_changing_membership());
    }

    #[test]
    fn test_kernel_variant_with_fallback() {
        assert!(variant("host", 2, 3).with_fallback(true).is_fallback());
    }

    #[test]
    fn test_kernel_variant_with_replay() {
        assert_eq!(variant("step", 2, 3).with_replay(KernelReplay::Whole).replay(), KernelReplay::Whole);
    }

    #[test]
    fn test_kernel_variant_name() {
        assert_eq!(variant("step", 2, 3).name(), "step");
    }

    #[test]
    fn test_kernel_variant_occupancy() {
        assert_eq!(variant("step", 2, 3).occupancy(), 1..=2);
    }

    #[test]
    fn test_kernel_variant_startup() {
        assert_eq!(variant("step", 2, 3).startup(), Duration::from_secs(1));
    }

    #[test]
    fn test_kernel_variant_median() {
        assert_eq!(variant("step", 2, 3).median(), Duration::from_micros(2));
    }

    #[test]
    fn test_kernel_variant_p95() {
        assert_eq!(variant("step", 2, 3).p95(), Duration::from_micros(3));
    }

    #[test]
    fn test_kernel_variant_scratch_bytes() {
        assert_eq!(variant("step", 2, 3).scratch_bytes(), 0);
    }

    #[test]
    fn test_kernel_variant_supports_changing_membership() {
        assert!(!variant("step", 2, 3).supports_changing_membership());
    }

    #[test]
    fn test_kernel_variant_is_fallback() {
        assert!(!variant("step", 2, 3).is_fallback());
    }

    #[test]
    fn test_kernel_variant_replay() {
        assert_eq!(variant("step", 2, 3).replay(), KernelReplay::Uncaptured);
    }

    #[test]
    fn test_kernel_request_new() {
        let step = variant("step", 2, 3);
        assert!(!step.accepts(KernelRequest::new(1, 0)));
        assert!(step.accepts(KernelRequest::new(1, 1)));
        assert!(step.accepts(KernelRequest::new(1, 2)));
        assert!(!step.accepts(KernelRequest::new(1, 3)));
    }

    #[test]
    fn test_kernel_request_with_scratch_limit() {
        let step = variant("step", 2, 3).with_scratch_bytes(512);
        let request = KernelRequest::new(1, 1);
        assert!(!step.accepts(request.with_scratch_limit(511)));
        assert!(step.accepts(request.with_scratch_limit(512)));
    }

    #[test]
    fn test_kernel_request_with_latency_limit() {
        let step = variant("step", 2, 3);
        let request = KernelRequest::new(1, 1);
        assert!(!step.accepts(request.with_latency_limit(step.median())));
        assert!(step.accepts(request.with_latency_limit(step.p95())));
    }

    #[test]
    fn test_kernel_request_with_changing_membership() {
        let step = variant("step", 2, 3);
        let request = KernelRequest::new(1, 1).with_changing_membership(true);
        assert!(!step.accepts(request));
        assert!(step.with_changing_membership(true).accepts(request));
    }

    #[test]
    fn test_kernel_request_with_replay() {
        let step = variant("step", 2, 3).with_replay(KernelReplay::Segmented);
        let request = KernelRequest::new(1, 1);
        assert!(!step.accepts(request));
        assert!(!step.accepts(request.with_replay(KernelReplay::Whole)));
        assert!(step.accepts(request.with_replay(KernelReplay::Segmented)));
    }

    #[test]
    fn test_kernel_catalog_new() {
        let catalog = KernelCatalog::<()>::new(0);
        assert_eq!(catalog.select(&profile(), KernelRequest::new(0, 1)).unwrap_err(), KernelProfileError::Missing);
    }

    #[test]
    fn test_kernel_catalog_generation() {
        assert_eq!(KernelCatalog::<()>::new(2).generation(), 2);
    }

    #[test]
    fn test_kernel_catalog_variants() {
        let mut catalog = KernelCatalog::new(1);
        let profile = profile();
        let other = KernelProfile::new("step", Interpreter, Exact, vec![], vec![]).unwrap();
        catalog.publish(&profile, variant("x", 2, 3), ()).unwrap();
        catalog.publish(&other, variant("x", 3, 4), ()).unwrap();
        catalog.publish(&profile, variant("y", 1, 4), ()).unwrap();
        assert_eq!(catalog.variants(&profile).map(KernelVariant::name).collect::<Vec<_>>(), vec!["x", "y"]);
        assert_eq!(catalog.variants(&other).count(), 1);
    }

    #[test]
    fn test_kernel_catalog_publish() {
        let mut catalog = KernelCatalog::new(1);
        let profile = profile();
        assert_eq!(catalog.publish(&profile, variant("step", 2, 3), 5), Ok(()));
        assert_eq!(
            catalog.publish(&profile, variant("step", 1, 2), 6),
            Err(KernelProfileError::Duplicate { name: "step".into() }),
        );
        assert_eq!(*catalog.select(&profile, KernelRequest::new(1, 1)).unwrap().program(), 5);
    }

    #[test]
    fn test_kernel_catalog_invalidate() {
        let mut catalog = KernelCatalog::new(1);
        let profile = profile();
        let other = KernelProfile::new("other", Interpreter, Exact, vec![], vec![]).unwrap();
        catalog.publish(&profile, variant("x", 2, 3), ()).unwrap();
        catalog.publish(&profile, variant("y", 3, 4), ()).unwrap();
        catalog.publish(&other, variant("x", 3, 4), ()).unwrap();
        assert_eq!(catalog.invalidate(&profile), 2);
        assert_eq!(catalog.invalidate(&profile), 0);
        assert_eq!(catalog.variants(&other).count(), 1);
        assert_eq!(catalog.select(&profile, KernelRequest::new(1, 1)).unwrap_err(), KernelProfileError::Missing);
    }

    #[test]
    fn test_kernel_catalog_replace() {
        let mut catalog = KernelCatalog::new(1);
        let profile = profile();
        let request = KernelRequest::new(1, 2);
        catalog.publish(&profile, variant("x", 2, 3), 7).unwrap();
        for version in [0, 1] {
            assert_eq!(
                catalog.replace(KernelCatalog::new(version)),
                Err(KernelProfileError::Invalid { message: "replacement generation must increase" }),
            );
            assert_eq!(*catalog.select(&profile, request).unwrap().program(), 7);
        }
        let mut next = KernelCatalog::new(2);
        next.publish(&profile, variant("x", 3, 4), 8).unwrap();
        assert_eq!(catalog.replace(next), Ok(()));
        assert_eq!(
            catalog.select(&profile, request).unwrap_err(),
            KernelProfileError::Generation { requested: 1, published: 2 },
        );
        assert_eq!(*catalog.select(&profile, KernelRequest::new(2, 2)).unwrap().program(), 8);
    }

    #[test]
    fn test_kernel_catalog_select() {
        let mut catalog = KernelCatalog::new(2);
        let profile = profile();
        let ordinary = variant("ordinary", 1, 2).with_changing_membership(true).with_fallback(true);
        catalog.publish(&profile, ordinary, 1).unwrap();
        catalog.publish(&profile, variant("slow", 4, 5), 2).unwrap();
        catalog.publish(&profile, variant("tail", 2, 7), 3).unwrap();
        catalog.publish(&profile, variant("first", 2, 6).with_scratch_bytes(16), 4).unwrap();
        catalog.publish(&profile, variant("second", 2, 6), 5).unwrap();
        let request = KernelRequest::new(2, 1);
        let select = |request| catalog.select(&profile, request).map(|selection| *selection.program());
        assert_eq!(select(request), Ok(4));
        assert_eq!(select(request.with_scratch_limit(15)), Ok(5));
        assert_eq!(select(request.with_latency_limit(Duration::from_micros(5))), Ok(2));
        assert_eq!(select(request.with_changing_membership(true)), Ok(1));
        assert_eq!(select(request.with_replay(KernelReplay::Whole)), Err(KernelProfileError::Incompatible));
        assert_eq!(select(KernelRequest::new(2, 3)), Err(KernelProfileError::Incompatible));
        assert_eq!(
            select(KernelRequest::new(3, 2)),
            Err(KernelProfileError::Generation { requested: 3, published: 2 })
        );
    }

    #[test]
    fn test_kernel_catalog_select_identity() {
        let mut catalog = KernelCatalog::new(1);
        let profile = profile();
        catalog.publish(&profile, variant("x", 2, 3), ()).unwrap();
        let mut changed = profile.clone();
        changed.target = device_target(0, &[1], &[2]);
        let mut precision = profile.clone();
        precision.numerics = Approximate(Tolerance::new(0.0, 0.01, 0).unwrap());
        let mut signature = profile.clone();
        signature.outputs = Arc::new([]);
        for missing in [changed, precision, signature] {
            assert_eq!(catalog.select(&missing, KernelRequest::new(1, 2)).unwrap_err(), KernelProfileError::Missing);
        }
    }

    #[test]
    fn test_kernel_selection_variant() {
        let mut catalog = KernelCatalog::new(1);
        let profile = profile();
        let step = variant("step", 2, 3);
        catalog.publish(&profile, step.clone(), 7).unwrap();
        assert_eq!(catalog.select(&profile, KernelRequest::new(1, 2)).unwrap().variant(), &step);
    }

    #[test]
    fn test_kernel_selection_program() {
        let mut catalog = KernelCatalog::new(1);
        let profile = profile();
        catalog.publish(&profile, variant("step", 2, 3), 7).unwrap();
        assert_eq!(*catalog.select(&profile, KernelRequest::new(1, 2)).unwrap().program(), 7);
    }

    #[test]
    fn test_kernel_selection_submit() {
        let mut catalog = KernelCatalog::new(1);
        let profile = profile();
        catalog.publish(&profile, variant("step", 2, 3), 7).unwrap();
        let selection = catalog.select(&profile, KernelRequest::new(1, 1)).unwrap();
        let result = selection.submit::<Array, (), ()>(vec![], |_, _| panic!("submitted an invalid signature"));
        assert_eq!(result.err(), Some(KernelProfileError::InputCount { expected: 1, actual: 0 }));
        let selection = catalog.select(&profile, KernelRequest::new(1, 1)).unwrap();
        let actual = ArrayType::new_static(DataType::F32, [2]);
        let result = selection.submit::<_, (), ()>(vec![actual.clone()], |_, _| panic!("submitted a different type"));
        assert_eq!(
            result.err(),
            Some(KernelProfileError::InputType { index: 0, expected: profile.input_types()[0].clone(), actual })
        );
    }

    #[test]
    fn test_kernel_submission_generation() {
        let profile = profile();
        let mut catalog = KernelCatalog::new(1);
        catalog.publish(&profile, variant("step", 2, 3), 7).unwrap();
        let selection = catalog.select(&profile, KernelRequest::new(1, 1)).unwrap();
        let pending = selection
            .submit(profile.input_types().to_vec(), |&value, _| Execution::ready(Ok::<_, ()>(value)))
            .unwrap();
        catalog.replace(KernelCatalog::new(2)).unwrap();
        assert_eq!(pending.generation(), 1);
        assert_eq!(pending.r#await(), Ok(7));
    }

    #[test]
    fn test_kernel_submission_is_ready() {
        let profile = profile();
        let mut catalog = KernelCatalog::new(1);
        catalog.publish(&profile, variant("step", 2, 3), ()).unwrap();
        let selection = catalog.select(&profile, KernelRequest::new(1, 1)).unwrap();
        let pending =
            selection.submit(profile.input_types().to_vec(), |_, _| Execution::ready(Ok::<_, ()>(()))).unwrap();
        assert_eq!(pending.is_ready(), Ok(true));
        assert_eq!(pending.r#await(), Ok(()));
    }

    #[test]
    fn test_kernel_submission_then() {
        let profile = profile();
        for cancel in [false, true] {
            let mut catalog = KernelCatalog::new(1);
            let weights = Arc::new(());
            let previous = Arc::downgrade(&weights);
            catalog.publish(&profile, variant("step", 2, 3), weights).unwrap();
            let selection = catalog.select(&profile, KernelRequest::new(1, 1)).unwrap();
            let [producer, readback] = [(); 2].map(|()| {
                ReferenceCompletion::new(Pending {
                    weights: previous.clone(),
                    waited: Arc::new(AtomicBool::new(false)),
                })
            });
            let pending = selection
                .submit(profile.input_types().to_vec(), |_, _| {
                    Execution::pending(Ok(7), producer.clone(), |error| error)
                })
                .unwrap();
            catalog.replace(KernelCatalog::new(2)).unwrap();
            let mut queued = false;
            let pending = pending
                .then(|value| {
                    queued = true;
                    assert_eq!(producer.is_ready(), Ok(false));
                    Execution::pending(Ok([value]), readback.clone(), |error| error)
                })
                .then(|values| Execution::ready(Ok(values.to_vec())));
            assert!(queued);
            assert_eq!(pending.generation(), 1);
            assert_eq!(pending.is_ready(), Ok(false));
            if cancel {
                drop(pending);
            } else {
                // Even a completed readback cannot establish completion of the producer.
                readback.r#await().unwrap();
                assert_eq!(pending.is_ready(), Ok(false));
                assert_eq!(pending.r#await(), Ok(vec![7]));
            }
            assert_eq!(producer.is_ready(), Ok(true));
            assert_eq!(readback.is_ready(), Ok(true));
            assert!(previous.upgrade().is_none());
        }
    }

    #[test]
    fn test_kernel_submission_then_reconstruction_failure() {
        let profile = profile();
        let mut catalog = KernelCatalog::new(1);
        catalog.publish(&profile, variant("step", 2, 3), Arc::new(())).unwrap();
        let selection = catalog.select(&profile, KernelRequest::new(1, 1)).unwrap();
        let waited = Arc::new(AtomicBool::new(false));
        let pending = selection
            .submit(profile.input_types().to_vec(), |program, _| {
                let wait = Pending { weights: Arc::downgrade(program), waited: Arc::clone(&waited) };
                let completion = ReferenceCompletion::new(wait);
                Execution::<(), _>::pending(Err("reconstruction failed".into()), completion, |error| error)
            })
            .unwrap()
            .then::<()>(|_| panic!("submitted a readback without an output"))
            .then::<()>(|_| panic!("submitted work after a skipped readback"));
        assert!(!waited.load(Ordering::SeqCst));
        assert_eq!(pending.is_ready(), Ok(false));
        assert_eq!(pending.r#await(), Err("reconstruction failed".into()));
        assert!(waited.load(Ordering::SeqCst));
    }

    #[test]
    fn test_kernel_submission_await() {
        let profile = profile();
        for cancel in [false, true] {
            let mut catalog = KernelCatalog::new(1);
            let weights = Arc::new(());
            let previous = Arc::downgrade(&weights);
            catalog.publish(&profile, variant("step", 2, 3), weights).unwrap();
            let selection = catalog.select(&profile, KernelRequest::new(1, 1)).unwrap();
            let waited = Arc::new(AtomicBool::new(false));
            let pending = selection
                .submit(profile.input_types().to_vec(), |program, _| {
                    let wait = Pending { weights: Arc::downgrade(program), waited: Arc::clone(&waited) };
                    Execution::pending(Ok(7), ReferenceCompletion::new(wait), |error| error)
                })
                .unwrap();
            catalog.replace(KernelCatalog::new(2)).unwrap();
            assert_eq!(pending.is_ready(), Ok(false));
            assert!(previous.upgrade().is_some());
            if cancel {
                drop(pending);
            } else {
                assert_eq!(pending.r#await(), Ok(7));
            }
            assert!(waited.load(Ordering::SeqCst));
            assert!(previous.upgrade().is_none());
        }
    }

    #[test]
    fn test_kernel_submission_discard() {
        let profile = profile();
        let mut catalog = KernelCatalog::new(1);
        catalog.publish(&profile, variant("step", 2, 3), 7).unwrap();
        catalog.publish(&profile, variant("backup", 1, 2).with_fallback(true), 8).unwrap();
        let selection = catalog.select(&profile, KernelRequest::new(1, 1)).unwrap();
        let pending = selection
            .submit(profile.input_types().to_vec(), |&value, _| {
                assert_eq!(value, 7);
                Execution::<(), _>::ready(Err("submission failed"))
            })
            .unwrap();
        assert_eq!(pending.discard(), Err("submission failed"));
    }

    #[test]
    fn test_kernel_submission_discard_completion_failure() {
        let profile = profile();
        let mut catalog = KernelCatalog::new(1);
        catalog.publish(&profile, variant("step", 2, 3), ()).unwrap();
        let selection = catalog.select(&profile, KernelRequest::new(1, 1)).unwrap();
        let pending = selection
            .submit(profile.input_types().to_vec(), |_, _| {
                let completion = ReferenceCompletion::ready(Err("device failed".into()));
                Execution::<(), _>::pending(Err("reconstruction failed".into()), completion, |error| error)
            })
            .unwrap();
        assert_eq!(catalog.invalidate(&profile), 1);
        assert_eq!(pending.is_ready(), Err("device failed".into()));
        assert_eq!(pending.discard(), Err("device failed".into()));
    }
}
