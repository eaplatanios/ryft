use std::borrow::Cow;
use std::fmt::Debug;
use std::hash::Hash;
use std::sync::Arc;

use crate::captures::{CaptureConstant, CapturePlacement};
use crate::compilation::caching::{DiskCache, LocalCompilation};
use crate::compilation::functions::{
    CompilationTracer, CompiledFunctionDispatcher, ExecutableFunction, Execution, StagedFunction, StagedProgram,
};
use crate::contexts::{Domain, StagingContext};
use crate::operations::CallOperation;
use crate::parameters::{Parameterized, ParameterizedFamily};
use crate::programs::{FlatProgram, ProgramError, TypedProgram, Value};
use crate::tracing::DomainTracingContext;

/// Default number of compiled specializations retained by one [`CompiledFunctionDispatcher`].
const DEFAULT_JIT_CACHE_CAPACITY: usize = 256;

/// Inputs used to derive a [`CompilationDomain::dispatch_signature`]. [`Self::Call`] requests a staged signature, and
/// [`Self::Values`] requests an independently dispatched executable. Both requests can borrow runtime values that
/// outlive the dispatch request.
pub enum DispatchInputs<'v, V: Value + 'v> {
    /// One record per staged call input in input order. Each record holds its effective type after validation of any
    /// [`declared staging types`](CompiledFunctionDispatcher::with_staged_input_types), and a runtime value when
    /// available for normalization. An input without an available value carries [`None`].
    Call(Vec<(V::Type, Option<&'v V>)>),

    /// One record per executable input in input order. Each record holds its effective type after validation of any
    /// [`declared staging types`](CompiledFunctionDispatcher::with_staged_input_types), and its runtime value. A
    /// concrete extent may therefore be represented by a symbolic dimension in the effective type.
    Values(Vec<(V::Type, &'v V)>),
}

impl<V: Value> DispatchInputs<'_, V> {
    /// Consumes this request and returns its effective input types in a shared slice, discarding runtime value
    /// borrows. Backends that key dispatch by these types can share the slice with the key.
    #[inline]
    pub fn into_types(self) -> Arc<[V::Type]> {
        match self {
            Self::Call(inputs) => inputs.into_iter().map(|(r#type, _)| r#type).collect(),
            Self::Values(inputs) => inputs.into_iter().map(|(r#type, _)| r#type).collect(),
        }
    }
}

/// One way in which a requested [`CompilationDomain::DispatchKey`] differs from a retained one, as reported by
/// [`CompilationDomain::dispatch_key_differences`]. A [`CompiledFunctionDispatcher`] maps the flat input index of
/// a difference to the path of that input in the structure of its function inputs when it explains a specialization
/// miss using [`DispatchMissExplanation`](crate::DispatchMissExplanation).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DispatchKeyDifference {
    /// Flat index of the input that the difference concerns, or [`None`] for a difference that concerns no single
    /// input (e.g., a different dispatch policy).
    input: Option<usize>,

    /// Human-readable description of the difference, written as a clause that reads on its own (e.g., "the type is
    /// `f32[3]` now and `f32[2]` before"). Explanations render the input path after it.
    description: String,
}

impl DispatchKeyDifference {
    /// Creates a new [`DispatchKeyDifference`].
    ///
    /// # Parameters
    ///
    ///   - `input`: Flat index of the input that the difference concerns, or [`None`] for a difference that concerns
    ///     no single input.
    ///   - `description`: Human-readable description of the difference, written as a clause that reads on its own
    ///     (e.g., "the type is `f32[3]` now and `f32[2]` before").
    #[inline]
    pub fn new(input: Option<usize>, description: impl Into<String>) -> Self {
        Self { input, description: description.into() }
    }

    /// Returns the flat index of the input that this difference concerns, if any.
    #[inline]
    pub fn input(&self) -> Option<usize> {
        self.input
    }

    /// Returns the human-readable description of this difference.
    #[inline]
    pub fn description(&self) -> &str {
        &self.description
    }
}

/// [`CompilationDomain`]s are [`Domain`]s that support lowering, compiling, and executing staged programs.
/// Compilation is deliberately split into four phases:
///
///   1. [`StagedProgram::stage`] traces a flat closure into a [`StagedProgram`], typically through
///      [`StagedFunction::stage`] or [`Compile::stage`] for typed callers.
///   2. [`Self::lower`] lowers a [`StagedProgram`] into a [`Self::LoweredProgram`], typically through
///      [`StagedFunction::lower`](StagedFunction::lower).
///   3. [`Self::compile`] compiles a [`Self::LoweredProgram`] into a [`Self::CompiledProgram`], typically
///      through [`LoweredFunction::compile`](crate::LoweredFunction::compile).
///   4. [`Self::execute`] executes a [`Self::CompiledProgram`] on flat runtime inputs, typically through
///      [`ExecutableFunction::execute`].
///
/// Core owns staging and everything that depends on the structured input and output types of a function. It traces
/// closures, lifts runtime captures into leading program inputs, checks input counts and compiled output types, and
/// reconstructs structured outputs. Backends implement [`Self::lower`], [`Self::compile`], and [`Self::execute`] over
/// flat programs, types, and values, including any backend validation, caching, or runtime conversion. Staging traces
/// exactly the input types that it receives. Backends apply options that change input types before staging (i.e., in
/// [`Self::dispatch_signature`] for retained dispatch), apply options that change output types during lowering, and
/// reject staged functions that they cannot execute during lowering as well.
pub trait CompilationDomain: Domain<Constant: CaptureConstant> + Clone {
    /// Backend-defined key for one input specialization of a retained Just-In-Time (JIT) dispatcher.
    type DispatchKey: Clone + Eq + Hash;

    /// Backend-specific lowered program representation produced by [`Self::lower`].
    type LoweredProgram: TypedProgram<Type = Self::Type>;

    /// Backend-specific compiled program representation produced by [`Self::compile`].
    type CompiledProgram: TypedProgram<Type = Self::Type>;

    /// Backend-specific compilation options type. Meshes, sharding and layout overrides, donation declarations,
    /// compiler flags, etc., are all represented as part of this type.
    type Options;

    /// Backend-specific error type. Staging and call boundary errors flow through it as [`ProgramError`]s,
    /// which is why it requires [`From<ProgramError>`].
    type Error: std::error::Error + From<ProgramError>;

    /// Derives the dispatch key, effective staged input types, and optional specialized options for `inputs`.
    /// [`DispatchInputs::Call`] applies semantic declarations from `options` when staging a call. A call request can
    /// also normalize the supplied types using available runtime values, for example by removing incidental placement
    /// from a relocatable input. Executable policies such as input-extent bucketing and specialization on runtime
    /// placement over auto mesh axes apply to [`DispatchInputs::Values`] requests. Runtime placement used for
    /// specialization must participate in both the key and the options used for lowering.
    ///
    /// Returning [`None`] for the specialized options uses `options` unchanged. Equal keys must identify types
    /// and options that are interchangeable for tracing, lowering, compilation, and calls. The shared type slice
    /// lets exact dispatch share one allocation with its key, avoiding deep type clones on specialization hits. Most
    /// backends preserve the requested types and return no specialized options. Staged calls use the effective types
    /// as their key, so equal effective types must imply interchangeable specialized options.
    ///
    /// This function needs no domain instance because staging a call does not require a retained dispatcher to have
    /// selected its execution domain.
    ///
    /// # Errors
    ///
    /// Returns an error when `options` are incompatible with `inputs` or their dispatch policy.
    fn dispatch_signature(
        inputs: DispatchInputs<'_, Self::Value>,
        options: &Self::Options,
    ) -> Result<(Self::DispatchKey, Arc<[Self::Type]>, Option<Self::Options>), Self::Error>;

    /// Returns the ways in which the requested dispatch `key` differs from a `retained` one, which a
    /// [`CompiledFunctionDispatcher`] reports when it explains a specialization miss to the reporter installed via
    /// [`CompiledFunctionDispatcher::with_miss_reporter`]. The dispatcher calls this function only on such misses,
    /// so it costs nothing on dispatch hits. The differences are diagnostics and need not be exhaustive. The default
    /// returns no differences, in which case the explanation only states that the dispatch keys differ.
    #[inline]
    fn dispatch_key_differences(key: &Self::DispatchKey, retained: &Self::DispatchKey) -> Vec<DispatchKeyDifference> {
        let _ = (key, retained);
        Vec::new()
    }

    /// Returns the [`CapturePlacement`] of the function that staging with `options` compiles, which replaces that of
    /// the scope that the function is staged in and seeds its trace and every trace nested in it (e.g., the body of a
    /// [`rematerialize`](crate::rematerialize) call). Refer to
    /// [`CapturePlacementContext::capture_placement`](crate::CapturePlacementContext::capture_placement) for more
    /// information. Like [`Self::dispatch_signature`], this function needs no domain instance. The default returns
    /// [`CapturePlacement::Preserve`].
    #[inline]
    fn capture_placement(options: &Self::Options) -> CapturePlacement {
        let _ = options;
        CapturePlacement::Preserve
    }

    /// Returns the constant that a function staged under [`CapturePlacement::FollowCall`] (refer to
    /// [`Self::capture_placement`]) holds for `capture`, a runtime value that enters its trace, in place of a capture,
    /// or [`None`] to register `capture` in the capture table of the staged program as usual. Every runtime value that
    /// enters such a trace goes through it, a value that the function captures explicitly and a value that its trace
    /// or a trace nested in it imports alike (refer to
    /// [`CapturingContext::capture`](crate::CapturingContext::capture)), so that a backend gives a captured value one
    /// type however it enters. A backend uses it for a capture that the function receives with another type than its
    /// own (e.g., an array whose type names a mesh that the function must not depend on), so that the function is
    /// traced with the type that it receives the capture with, while the backend materializes the capture only if it
    /// survives the pruning of the staged program. The returned constant must describe `capture`, and the function
    /// receives it as a tracer of that constant in the position of `capture`. Like [`Self::dispatch_signature`],
    /// this function needs no domain instance. The default returns [`None`], and a trace under
    /// [`CapturePlacement::Preserve`] never calls it.
    ///
    /// # Errors
    ///
    /// Returns an error when `capture` cannot become a constant that it should become.
    #[inline]
    fn capture_constant(capture: &Self::Value) -> Result<Option<Self::Constant>, ProgramError> {
        let _ = capture;
        Ok(None)
    }

    /// Adapts the flat public `inputs` of one [`CompiledFunctionDispatcher`] call to `input_types`, which are the
    /// effective types that [`Self::dispatch_signature`] derived for its specialization. The dispatcher calls this
    /// function before every execution, on hits and misses alike. A backend overrides it when it stages types that
    /// the inputs of a call do not refine (e.g., static shapes at the bounds of their buckets, to which it then pads
    /// the inputs). The default returns `inputs` unchanged.
    ///
    /// # Errors
    ///
    /// Returns an error when an input cannot be adapted to its staged type.
    #[inline]
    fn prepare_dispatch_inputs(
        &self,
        inputs: Vec<Self::Value>,
        input_types: &[Self::Type],
        options: &Self::Options,
    ) -> Result<Vec<Self::Value>, Self::Error> {
        let _ = (input_types, options);
        Ok(inputs)
    }

    /// Returns the operation that calls a staged function whose lifted program is `callee` and whose options are
    /// `options`, given `operation`, which is the call that [`CallOperation::new`] constructs for the capture prefix of
    /// `callee`. A backend uses it to record facts about the boundary of the called function that its options hold or
    /// that only a walk of its whole program can tell (e.g., an output sharding override that stages nothing, or
    /// whether the function places a value on devices of its own), so that the call keeps the boundary contract of the
    /// function. `dispatched` tells whether the function is a staged specialization of a [`CompiledFunctionDispatcher`]
    /// whose executables the dispatcher specializes on the runtime values of their inputs (i.e., through
    /// [`DispatchInputs::Values`]), rather than a function that is compiled for its input types alone, so that
    /// a backend whose specializations depend on such values can make the calls of a dispatcher agree with its
    /// executions.
    ///
    /// Core calls this function the first time [`StagedProgram::call_in_context`] binds a call of the program.
    /// Later calls reuse the returned operation, instantiating result identities for each call site (i.e., using
    /// [`CallOperation::with_callee_type_signature`]). The default returns `operation` unchanged, which suits
    /// backends whose callee programs show their whole boundary.
    ///
    /// The returned operation must be a call of the same callee with the same capture prefix, inputs, outputs, and
    /// types as `operation`, because core binds it with the callee program and the inputs of the staged function. Like
    /// [`Self::dispatch_signature`], this function needs no domain instance because staging a call does not require a
    /// retained dispatcher to have selected its execution domain.
    #[inline]
    fn call_operation(
        operation: CallOperation<Self::Type>,
        callee: &FlatProgram<Self>,
        options: &Self::Options,
        dispatched: bool,
    ) -> CallOperation<Self::Type> {
        let _ = (callee, options, dispatched);
        operation
    }

    /// Lowers `staged` into the lowered program representation of this backend. Callers typically use
    /// [`StagedFunction::lower`] rather than calling this function directly. The lowered program must capture every
    /// option, compiler, target, and topology property that affects compilation, because caching backends derive the
    /// identity of compiled programs from the lowered program alone.
    ///
    /// # Parameters
    ///
    ///   - `staged`: Owned staging artifact borrowed for lowering. Use [`StagedProgram::lifted_program`] to obtain the
    ///     source program with captures lifted into leading inputs.
    fn lower(&self, staged: &StagedProgram<Self>) -> Result<Self::LoweredProgram, Self::Error>;

    /// Compiles a lowered program into an executable program of this backend, and returns it together with the runtime
    /// values of the hidden captures that lowering introduced in addition to the captures of its staged source. A
    /// backend introduces such captures for runtime values that the staged program refers to through lifetime-free
    /// constants retained outside of it (e.g., by a runtime session), so that the executable depends only on their
    /// types, and most backends return none. A [`CompiledFunction`](crate::CompiledFunction) supplies them after the
    /// source captures on every call. Callers use [`LoweredFunction::compile`](crate::LoweredFunction::compile) rather
    /// than calling this function directly, which also checks that the output types of the compiled program refine
    /// those of the lowered program.
    ///
    /// Caching backends usually obtain the executable through
    /// [`CompilationCache::compile`](crate::CompilationCache::compile). The cache must store only the executable,
    /// which callers with different captured values share, while the hidden capture values belong to `program` and
    /// are resolved for every request, including cache hits.
    fn compile(
        &self,
        program: &Self::LoweredProgram,
    ) -> Result<(Arc<Self::CompiledProgram>, Vec<Self::Value>), Self::Error>;

    /// Executes a compiled program on flat runtime `inputs` and returns its flat outputs. Callers typically use
    /// [`ExecutableFunction::execute`] rather than calling this function directly. The backend retains any declaration
    /// metadata it needs in [`Self::CompiledProgram`] and validates inputs according to its execution contract.
    ///
    /// The returned values may still represent pending work, whose failure they report later. A program that binds
    /// external mutable references has effects that no output reports, so the backend waits for the completion of
    /// the whole invocation before it returns. It must also keep hidden state results out of the outputs that it
    /// returns and preserve its reference transaction guarantees even when the public output has no leaves or fails
    /// reconstruction. A backend that does not support such programs must reject them.
    ///
    /// # Parameters
    ///
    ///   - `program`: Compiled program to execute.
    ///   - `inputs`: Runtime captures of the compiled function followed by its public inputs, in the
    ///     `[captures..., public inputs...]` order of lifted programs.
    fn execute(
        &self,
        program: &Self::CompiledProgram,
        inputs: Vec<Self::Value>,
    ) -> Result<Vec<Self::Value>, Self::Error>;

    /// Submits a compiled program on flat runtime `inputs` and returns its flat outputs together with the
    /// completion of the whole invocation, _without_ waiting for that completion. The parameters are the same as for
    /// [`Self::execute`], and so are the guarantees for a program that binds external mutable references. Callers use
    /// [`ExecutableFunction::execute_async`] rather than calling this function directly.
    ///
    /// The default implementation returns the result of [`Self::execute`] as an [`Execution`] that has already
    /// completed. A backend whose values can represent pending work must override this function, so that the returned
    /// completion covers that work. A backend may also do less here than in [`Self::execute`] when the additional
    /// work has to wait for the invocation (e.g., runtime profile capture).
    #[inline]
    fn execute_async(
        &self,
        program: &Self::CompiledProgram,
        inputs: Vec<Self::Value>,
    ) -> Execution<Vec<Self::Value>, Self::Error> {
        Execution::ready(self.execute(program, inputs))
    }
}

/// Optional capability for caching backend-compiled programs in a [`CompilationCache`](crate::CompilationCache).
/// Cache identity is derived from the lowered program alone. [`CompilationDomain::lower`] folds every option, compiler,
/// target, and topology property that affects compilation into [`CompilationDomain::LoweredProgram`]. Equal keys
/// share one backend compilation. [`Self::reuse_cached_program`] can bind that result to request-specific metadata.
///
/// In-memory caching and coordination of concurrent compilations for the same key require only
/// [`Self::compilation_key`]. Persistent caching and artifact exchange additionally use the optional
/// [`Self::persistent_cache_key`] and serialization hooks (i.e., [`Self::serialize_program`] and
/// [`Self::deserialize_program`]). Domains that authenticate local compilations can wrap the serialized bytes in
/// [`Self::encode_disk_entry`], verify them in [`Self::deserialize_disk_entry`], and limit which programs are shared
/// with peers through [`Self::supports_artifact_exchange`].
pub trait CompilationCacheDomain: CompilationDomain {
    /// Exact structural cache key for reusable compiled programs.
    type CacheKey: Clone + Eq + Hash + Send + Sync + 'static;

    /// Constructs the exact compilation cache key for `program`. Equal keys must allow [`Self::reuse_cached_program`]
    /// to serve each request from the same backend compilation.
    fn compilation_key(&self, program: &Self::LoweredProgram) -> Result<Self::CacheKey, Self::Error>;

    /// Compiles `program` without consulting any cache. [`CompilationCache::compile`](crate::CompilationCache::compile)
    /// invokes this function only when no cached or exchanged program can serve `program`.
    fn compile_uncached(&self, program: &Self::LoweredProgram) -> Result<Self::CompiledProgram, Self::Error>;

    /// Validates and returns `compiled` for the requesting `program`, rebinding request-specific metadata as needed.
    /// A backend may wrap the same executable with fresh metadata for this caller. Other requests can still hold the
    /// cached program. The default returns the supplied shared handle. A rejected persistent or exchanged artifact is
    /// an incompatible miss. Rejecting an in-memory or shared in-flight program fails the compilation with the returned
    /// error.
    #[inline]
    fn reuse_cached_program(
        &self,
        program: &Self::LoweredProgram,
        compiled: Arc<Self::CompiledProgram>,
    ) -> Result<Arc<Self::CompiledProgram>, Self::Error> {
        let _ = program;
        Ok(compiled)
    }

    /// Returns canonical bytes identifying `program` for persistent caching, or `Ok(None)` when this domain does not
    /// support persistent executable caching. The compilation cache calls this hook for a memory miss when a disk cache
    /// or active artifact exchange can use the key. Every process sharing a cache entry must produce identical bytes
    /// covering the computation, options, compiler and backend versions, and target topology. Core hashes these bytes
    /// to obtain safe filenames.
    ///
    /// # Errors
    ///
    /// Returns an error when encoding a supported persistent compilation key fails.
    #[inline]
    fn persistent_cache_key(&self, program: &Self::LoweredProgram) -> Result<Option<Vec<u8>>, Self::Error> {
        let _ = program;
        Ok(None)
    }

    /// Returns whether peers can exchange the serialized executable for `program`. All participating processes must
    /// agree. Returning `false` keeps local disk caching available and follows the configured fallback policy when
    /// an exchange is active. The default allows exchange for every program with a persistent key.
    #[inline]
    fn supports_artifact_exchange(&self, program: &Self::LoweredProgram) -> bool {
        let _ = program;
        true
    }

    /// Returns the index of the exchange leader of `program` (i.e., of the process that compiles it and publishes its
    /// artifact through a [`CompilationArtifactExchange`](crate::CompilationArtifactExchange)), while every other
    /// process that compiles `program` is a follower that receives that artifact. The leader must be one of the
    /// processes that compile `program`, or its followers wait for an artifact that nobody publishes, and every process
    /// must return the same index for `program` from information that all of them share. Domains whose programs can
    /// run on a subset of the processes (e.g., on a mesh of their devices) therefore return the lowest index among
    /// those processes. The default is process zero, which suits domains whose every compilation takes place on every
    /// process.
    #[inline]
    fn artifact_exchange_leader(&self, program: &Self::LoweredProgram) -> usize {
        let _ = program;
        0
    }

    /// Serializes a compiled program for persistent caching and artifact exchange. Returns `Ok(Some(bytes))` on success
    /// or `Ok(None)` when serialization is unavailable for this backend instance or compiled program (e.g., when the
    /// active runtime plugin does not implement executable serialization). This runtime capability check allows a
    /// domain to retain in-memory caching even when it cannot serialize executables.
    ///
    /// # Errors
    ///
    /// Returns an error when serialization fails. Unavailable serialization is reported as `Ok(None)` instead.
    #[inline]
    fn serialize_program(&self, program: &Self::CompiledProgram) -> Result<Option<Vec<u8>>, Self::Error> {
        let _ = program;
        Ok(None)
    }

    /// Deserializes a persistent cache or artifact exchange payload for the requesting `program`. Returns
    /// `Ok(Some(compiled))` on success or `Ok(None)` when deserialization is unavailable for this backend instance or
    /// the payload is incompatible with the current backend, compiler, or target, or with `program`. An incompatible
    /// payload is a cache miss rather than a decoding failure.
    ///
    /// The payload was found under the [`Self::persistent_cache_key`] of `program`, which may leave out properties
    /// that do not change generated code (e.g., which devices of the same kinds the program runs on). The domain binds
    /// the restored program to those properties of `program`, after checking that everything else that the payload
    /// records agrees with `program`, so that a restored program never serves a request that needs another one.
    /// [`Self::reuse_cached_program`] then validates the result like any other cached program.
    ///
    /// # Parameters
    ///
    ///   - `program`: Lowered program that requests the payload.
    ///   - `bytes`: Payload that [`Self::serialize_program`] produced.
    ///
    /// # Errors
    ///
    /// Returns an error for malformed payloads or failures while restoring an otherwise compatible compiled program.
    #[inline]
    fn deserialize_program(
        &self,
        program: &Self::LoweredProgram,
        bytes: &[u8],
    ) -> Result<Option<Self::CompiledProgram>, Self::Error> {
        let _ = (program, bytes);
        Ok(None)
    }

    /// Encodes a fresh local compilation for disk storage after it meets the write thresholds. The default stores
    /// the serialized program unchanged. A domain can authenticate the bytes together with [`LocalCompilation::key`]
    /// or return [`None`] to skip the disk write. The exchange always uses the original serialization.
    #[inline]
    fn encode_disk_entry<'o>(&self, entry: LocalCompilation<'o, Self>) -> Option<Cow<'o, [u8]>> {
        Some(Cow::Borrowed(entry.bytes()))
    }

    /// Restores a disk entry for `program` and returns the serialized program an exchange leader can publish. The
    /// default passes the whole entry to [`Self::deserialize_program`]. Domains that authenticate entries must verify
    /// the payload against the persistent key of `program` before deserialization and return `Ok(None)` on failure.
    /// The cache treats an incompatible entry as a miss and checks the result with [`Self::reuse_cached_program`].
    ///
    /// # Errors
    ///
    /// Returns an error if deserialization fails.
    #[inline]
    fn deserialize_disk_entry<'o>(
        &self,
        program: &Self::LoweredProgram,
        cache: &DiskCache,
        bytes: &'o [u8],
    ) -> Result<Option<(Self::CompiledProgram, &'o [u8])>, Self::Error> {
        let _ = cache;
        Ok(self.deserialize_program(program, bytes)?.map(|compiled| (compiled, bytes)))
    }
}

/// Optional capability for inspecting a compiled program without recompiling it. Analysis is deliberately separate from
/// [`CompilationDomain`] because not every backend or runtime plugin can expose compiler cost and memory information.
/// Implementations should cache immutable backend results when querying them is expensive. Calling this function must
/// never trigger compilation.
pub trait AnalyzableCompilationDomain: CompilationDomain {
    /// Backend-owned typed analysis report type.
    type Analysis;

    /// Analyzes the compiled program carried by the provided [`ExecutableFunction`] without recompiling it.
    fn analyze<Input: Parameterized<Self::Type>, Output: Parameterized<Self::Type>>(
        &self,
        executable: &ExecutableFunction<Self, Input, Output>,
    ) -> Result<Self::Analysis, Self::Error>;
}

/// Typed staging and retained compilation through an explicit [`CompilationDomain`]. Retained dispatchers bind to
/// this domain when they are constructed. The global [`stage`] and [`jit`] functions infer their domain from runtime
/// input values instead.
pub trait Compile: CompilationDomain {
    /// Stages an infallible capture-free function for this domain with the given input types and options. Staging
    /// depends only on the types of this domain, so `self` only selects the domain type. Use [`StagedFunction::stage`]
    /// when the function is fallible or closes over runtime captures.
    #[inline]
    fn stage<Input, Output, F>(
        &self,
        function: F,
        input_types: Input,
        options: Self::Options,
    ) -> Result<StagedFunction<Self, Input, Output>, Self::Error>
    where
        Input: Parameterized<Self::Type>,
        Input::Family: ParameterizedFamily<Self::Constant> + ParameterizedFamily<CompilationTracer<Self>>,
        Output: Parameterized<Self::Type>,
        Output::Family: ParameterizedFamily<Self::Constant> + ParameterizedFamily<CompilationTracer<Self>>,
        Output::To<CompilationTracer<Self>>: Parameterized<
                CompilationTracer<Self>,
                To<Self::Type> = Output,
                To<Self::Constant> = Output::To<Self::Constant>,
            >,
        F: FnOnce(Input::To<CompilationTracer<Self>>) -> Output::To<CompilationTracer<Self>>,
        DomainTracingContext<Self, Self::Value>:
            StagingContext<Type = Self::Type, Constant = Self::Constant, Operation = Self::Operation>,
    {
        StagedFunction::stage(|_, _, inputs| Ok(function(inputs)), Vec::new(), input_types, options)
    }

    /// Constructs a retained Just-In-Time (JIT) compilation dispatcher for `function` through this domain with default
    /// options and cache capacity. The function is fallible during tracing, and an infallible function returns its
    /// outputs wrapped in [`Ok`]. Staging, lowering, and compilation happen on the first call for each specialization.
    /// Refer to [`CompiledFunctionDispatcher`] for the dispatch semantics.
    #[inline]
    fn jit<Static, Input, Output, F>(&self, function: F) -> CompiledFunctionDispatcher<Self, Static, Input, Output, F>
    where
        Self::Type: Eq + Hash,
        Self::Options: Default,
        Static: Clone + Debug + Eq + Hash,
        Input: Parameterized<Self::Type>,
        Input::Family: ParameterizedFamily<Self::Constant> + ParameterizedFamily<CompilationTracer<Self>>,
        Input::ParameterStructure: Eq + Hash,
        Output: Parameterized<Self::Type>,
        Output::Family: ParameterizedFamily<Self::Constant> + ParameterizedFamily<CompilationTracer<Self>>,
        F: Fn(Static, Input::To<CompilationTracer<Self>>) -> Result<Output::To<CompilationTracer<Self>>, Self::Error>,
        DomainTracingContext<Self, Self::Value>:
            StagingContext<Type = Self::Type, Constant = Self::Constant, Operation = Self::Operation>,
    {
        self.jit_with_options(function, Self::Options::default())
    }

    /// Constructs a retained Just-In-Time (JIT) compilation dispatcher for `function` through this domain with explicit
    /// options and default cache capacity. The function is fallible during tracing, and an infallible function returns
    /// its outputs wrapped in [`Ok`]. Staging, lowering, and compilation happen on the first call for each
    /// specialization. Refer to [`CompiledFunctionDispatcher`] for the dispatch semantics.
    #[inline]
    fn jit_with_options<Static, Input, Output, F>(
        &self,
        function: F,
        options: Self::Options,
    ) -> CompiledFunctionDispatcher<Self, Static, Input, Output, F>
    where
        Self::Type: Eq + Hash,
        Static: Clone + Debug + Eq + Hash,
        Input: Parameterized<Self::Type>,
        Input::Family: ParameterizedFamily<Self::Constant> + ParameterizedFamily<CompilationTracer<Self>>,
        Input::ParameterStructure: Eq + Hash,
        Output: Parameterized<Self::Type>,
        Output::Family: ParameterizedFamily<Self::Constant> + ParameterizedFamily<CompilationTracer<Self>>,
        F: Fn(Static, Input::To<CompilationTracer<Self>>) -> Result<Output::To<CompilationTracer<Self>>, Self::Error>,
        DomainTracingContext<Self, Self::Value>:
            StagingContext<Type = Self::Type, Constant = Self::Constant, Operation = Self::Operation>,
    {
        self.jit_with_options_and_capacity(function, options, DEFAULT_JIT_CACHE_CAPACITY)
    }

    /// Constructs a retained Just-In-Time (JIT) compilation dispatcher for `function` through this domain with explicit
    /// options that retains at most `capacity` compiled specializations. The function is fallible during tracing, and
    /// an infallible function returns its outputs wrapped in [`Ok`]. Staging, lowering, and compilation happen on the
    /// first call for each specialization. Refer to [`CompiledFunctionDispatcher`] for the dispatch semantics.
    #[inline]
    fn jit_with_options_and_capacity<Static, Input, Output, F>(
        &self,
        function: F,
        options: Self::Options,
        capacity: usize,
    ) -> CompiledFunctionDispatcher<Self, Static, Input, Output, F>
    where
        Self::Type: Eq + Hash,
        Static: Clone + Debug + Eq + Hash,
        Input: Parameterized<Self::Type>,
        Input::Family: ParameterizedFamily<Self::Constant> + ParameterizedFamily<CompilationTracer<Self>>,
        Input::ParameterStructure: Eq + Hash,
        Output: Parameterized<Self::Type>,
        Output::Family: ParameterizedFamily<Self::Constant> + ParameterizedFamily<CompilationTracer<Self>>,
        F: Fn(Static, Input::To<CompilationTracer<Self>>) -> Result<Output::To<CompilationTracer<Self>>, Self::Error>,
        DomainTracingContext<Self, Self::Value>:
            StagingContext<Type = Self::Type, Constant = Self::Constant, Operation = Self::Operation>,
    {
        CompiledFunctionDispatcher::new(self, function, options, capacity)
    }
}

impl<C: CompilationDomain> Compile for C {}

/// Stages an infallible capture-free function using the domain and abstract types of runtime `inputs`. The inputs are
/// used only to recover their domain and signature, and the function runs on fresh symbolic tracers. The first input
/// leaf supplies the domain through [`Value::domain`]. Use [`Compile::stage`] for abstract input types or inputs with
/// no leaves, and [`StagedFunction::stage`] for fallible functions or explicit runtime captures.
///
/// # Errors
///
/// Returns an error if the inputs have no leaves or staging fails.
pub fn stage<V, Input, Output, F>(
    function: F,
    inputs: Input,
    options: <V::Domain as CompilationDomain>::Options,
) -> Result<StagedFunction<V::Domain, Input::To<V::Type>, Output>, <V::Domain as CompilationDomain>::Error>
where
    V: Value<Domain: CompilationDomain>,
    Input: Parameterized<V>,
    Input::Family: ParameterizedFamily<V::Type>
        + ParameterizedFamily<<V::Domain as Domain>::Constant>
        + ParameterizedFamily<CompilationTracer<V::Domain>>,
    Input::To<V::Type>:
        Parameterized<V::Type, To<CompilationTracer<V::Domain>> = Input::To<CompilationTracer<V::Domain>>>,
    Output: Parameterized<V::Type>,
    Output::Family:
        ParameterizedFamily<<V::Domain as Domain>::Constant> + ParameterizedFamily<CompilationTracer<V::Domain>>,
    Output::To<CompilationTracer<V::Domain>>: Parameterized<
            CompilationTracer<V::Domain>,
            To<V::Type> = Output,
            To<<V::Domain as Domain>::Constant> = Output::To<<V::Domain as Domain>::Constant>,
        >,
    F: FnOnce(Input::To<CompilationTracer<V::Domain>>) -> Output::To<CompilationTracer<V::Domain>>,
    DomainTracingContext<V::Domain, V>: StagingContext<
            Type = V::Type,
            Constant = <V::Domain as Domain>::Constant,
            Operation = <V::Domain as Domain>::Operation,
        >,
{
    let domain = inputs.parameters().next().map(Value::domain).ok_or_else(|| ProgramError::InvalidArgument {
        message: "staging requires an input leaf to infer a domain; use an explicit domain for empty inputs"
            .to_string(),
    })?;
    let input_types = Input::To::<V::Type>::from_parameters(
        inputs.parameter_structure(),
        inputs.parameters().map(|input| input.r#type().into_owned()),
    )
    .map_err(ProgramError::from)?;
    domain.stage(function, input_types, options)
}

/// Constructs a retained Just-In-Time (JIT) compilation dispatcher for `function` with default options and cache
/// capacity, inferring its domain on the first non-empty call. `function` is fallible so that it can reject its inputs
/// while it is traced, and an infallible function returns its outputs wrapped in [`Ok`]. Staging, lowering, and
/// compilation happen on the first call for each specialization. The first input leaf supplies the fixed domain
/// through [`Value::domain`], even if that first call later fails. Use [`Compile::jit`] to select a domain explicitly
/// or support a nullary function. Refer to [`CompiledFunctionDispatcher`] for shared domain selection and dispatch
/// semantics.
#[inline]
pub fn jit<C, Static, Input, Output, F>(function: F) -> CompiledFunctionDispatcher<C, Static, Input, Output, F>
where
    C: CompilationDomain<Options: Default>,
    C::Type: Eq + Hash,
    C::Value: Value<Domain = C>,
    Static: Clone + Debug + Eq + Hash,
    Input: Parameterized<C::Type>,
    Input::Family: ParameterizedFamily<C::Constant> + ParameterizedFamily<CompilationTracer<C>>,
    Input::ParameterStructure: Eq + Hash,
    Output: Parameterized<C::Type>,
    Output::Family: ParameterizedFamily<C::Constant> + ParameterizedFamily<CompilationTracer<C>>,
    F: Fn(Static, Input::To<CompilationTracer<C>>) -> Result<Output::To<CompilationTracer<C>>, C::Error>,
    DomainTracingContext<C, C::Value>: StagingContext<Type = C::Type, Constant = C::Constant, Operation = C::Operation>,
{
    jit_with_options(function, C::Options::default())
}

/// Constructs a retained Just-In-Time (JIT) compilation dispatcher for `function` with explicit options and the default
/// cache capacity, inferring its domain on the first non-empty call. `function` is fallible so that it can reject its
/// inputs while it is traced, and an infallible function returns its outputs wrapped in [`Ok`]. Staging, lowering, and
/// compilation happen on the first call for each specialization. The first input leaf supplies the fixed domain through
/// [`Value::domain`], even if that first call later fails. Use [`Compile::jit_with_options`] to select a domain
/// explicitly or support a nullary function. Refer to [`CompiledFunctionDispatcher`] for shared domain selection
/// and dispatch semantics.
#[inline]
pub fn jit_with_options<C, Static, Input, Output, F>(
    function: F,
    options: C::Options,
) -> CompiledFunctionDispatcher<C, Static, Input, Output, F>
where
    C: CompilationDomain,
    C::Type: Eq + Hash,
    C::Value: Value<Domain = C>,
    Static: Clone + Debug + Eq + Hash,
    Input: Parameterized<C::Type>,
    Input::Family: ParameterizedFamily<C::Constant> + ParameterizedFamily<CompilationTracer<C>>,
    Input::ParameterStructure: Eq + Hash,
    Output: Parameterized<C::Type>,
    Output::Family: ParameterizedFamily<C::Constant> + ParameterizedFamily<CompilationTracer<C>>,
    F: Fn(Static, Input::To<CompilationTracer<C>>) -> Result<Output::To<CompilationTracer<C>>, C::Error>,
    DomainTracingContext<C, C::Value>: StagingContext<Type = C::Type, Constant = C::Constant, Operation = C::Operation>,
{
    jit_with_options_and_capacity(function, options, DEFAULT_JIT_CACHE_CAPACITY)
}

/// Constructs a retained Just-In-Time (JIT) compilation dispatcher for `function` with explicit options that retains at
/// most `capacity` compiled specializations and infers its domain on the first non-empty call. `function` is fallible
/// so that it can reject its inputs while it is traced, and an infallible function returns its outputs wrapped in
/// [`Ok`].
/// Staging, lowering, and compilation happen on the first call for each specialization. The first input leaf supplies
/// the fixed domain through [`Value::domain`], even if that first call later fails. Use
/// [`Compile::jit_with_options_and_capacity`] to select a domain explicitly or support a nullary function.
/// Refer to [`CompiledFunctionDispatcher`] for shared domain selection and dispatch semantics.
#[inline]
pub fn jit_with_options_and_capacity<C, Static, Input, Output, F>(
    function: F,
    options: C::Options,
    capacity: usize,
) -> CompiledFunctionDispatcher<C, Static, Input, Output, F>
where
    C: CompilationDomain,
    C::Type: Eq + Hash,
    C::Value: Value<Domain = C>,
    Static: Clone + Debug + Eq + Hash,
    Input: Parameterized<C::Type>,
    Input::Family: ParameterizedFamily<C::Constant> + ParameterizedFamily<CompilationTracer<C>>,
    Input::ParameterStructure: Eq + Hash,
    Output: Parameterized<C::Type>,
    Output::Family: ParameterizedFamily<C::Constant> + ParameterizedFamily<CompilationTracer<C>>,
    F: Fn(Static, Input::To<CompilationTracer<C>>) -> Result<Output::To<CompilationTracer<C>>, C::Error>,
    DomainTracingContext<C, C::Value>: StagingContext<Type = C::Type, Constant = C::Constant, Operation = C::Operation>,
{
    CompiledFunctionDispatcher::inferred(function, options, capacity)
}

#[cfg(test)]
mod tests {
    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use crate::arrays::{Array, ArrayType, DataType, Dimension, DimensionBounds, DimensionVariable, Shape};
    use crate::compilation::functions::{CompilationTracer, CompiledFunctionDispatcher};
    use crate::compilation::tests::{
        CarriedArray, CarriedDomain, CarriedOptions, TestDomain, compile_from_one_call_site,
    };
    use crate::operations::NegOperation;

    use super::*;

    #[test]
    fn test_dispatch_inputs_into_types() {
        let input = Array::vector(vec![1f32, 2.0]).unwrap();
        let declared = ArrayType::new(
            DataType::F32,
            Shape::new(vec![Dimension::Dynamic(DimensionVariable::new(
                "items",
                DimensionBounds::new(0, Some(5)).unwrap(),
            ))]),
        );
        let declared_types: Arc<[_]> = [declared.clone()].into();
        assert_eq!(DispatchInputs::<Array>::Call(vec![(declared.clone(), None)]).into_types(), declared_types);

        // Runtime dispatch preserves the validated symbolic declaration for a concrete input of extent 2.
        assert_eq!(DispatchInputs::Values(vec![(declared, &input)]).into_types(), declared_types);

        let empty_types: Arc<[ArrayType]> = [].into();
        assert_eq!(DispatchInputs::<Array>::Call(Vec::new()).into_types(), empty_types);
        assert_eq!(DispatchInputs::<Array>::Values(Vec::new()).into_types(), empty_types);
    }

    #[test]
    fn test_compile_stage() {
        let domain = CarriedDomain::new();
        let options = CarriedOptions { marker: 1 };
        let staged: StagedFunction<CarriedDomain, ArrayType, ArrayType> = domain
            .stage(
                |input: CompilationTracer<CarriedDomain>| input.unary(NegOperation::new()),
                ArrayType::scalar(DataType::F64),
                options.clone(),
            )
            .unwrap();
        assert_eq!(staged.input_types(), &[ArrayType::scalar(DataType::F64)]);
        assert_eq!(staged.output_types(), &[ArrayType::scalar(DataType::F64)]);
        assert_eq!(staged.options(), &options);
        assert_eq!(
            staged.source_program().program().to_string(),
            indoc! {"
                lambda %0:f64[] .
                let %1:f64[] = neg %0
                in (%1)
            "}
            .trim_end(),
        );
        assert_eq!(domain.compilation_count(), 0);
    }

    #[test]
    fn test_compile_stage_distinguishes_computations_from_one_call_site() {
        // Staging keys nothing on the Rust call site, so closures from one call site that capture different host
        // values produce distinct programs, which the compilation cache keeps apart.
        let domain = TestDomain::new();
        let identity = compile_from_one_call_site(&domain, false);
        let negate = compile_from_one_call_site(&domain, true);
        assert_eq!(
            identity.executable().execute(&domain, Array::scalar(3.0).unwrap()),
            Ok(Array::scalar(3.0).unwrap())
        );
        assert_eq!(negate.executable().execute(&domain, Array::scalar(3.0).unwrap()), Ok(Array::scalar(-3.0).unwrap()));
        assert_eq!(domain.compilation_count(), 2);
    }

    #[test]
    fn test_compile_jit() {
        let domain = CarriedDomain::new();
        let function: CompiledFunctionDispatcher<CarriedDomain, (), ArrayType, ArrayType, _> =
            domain.jit(|(), input: CompilationTracer<CarriedDomain>| Ok(input.unary(NegOperation::new())));
        assert_eq!(function.domain(), Some(&domain));
        assert_eq!(function.options(), &CarriedOptions::default());
        assert_eq!(function.cache_capacity(), DEFAULT_JIT_CACHE_CAPACITY);
        assert_eq!(domain.compilation_count(), 0);
        assert_eq!(function.execute((), domain.scalar(2.0)), Ok(domain.scalar(-2.0)));
        assert_eq!(domain.compilation_count(), 1);
    }

    #[test]
    fn test_compile_jit_with_options() {
        let domain = CarriedDomain::new();
        let options = CarriedOptions { marker: 1 };
        let function: CompiledFunctionDispatcher<CarriedDomain, (), ArrayType, ArrayType, _> =
            domain.jit_with_options(|(), input: CompilationTracer<CarriedDomain>| Ok(input), options.clone());
        assert_eq!(function.domain(), Some(&domain));
        assert_eq!(function.options(), &options);
        assert_eq!(function.cache_capacity(), DEFAULT_JIT_CACHE_CAPACITY);
        assert_eq!(function.execute((), domain.scalar(2.0)), Ok(domain.scalar(2.0)));
    }

    #[test]
    fn test_compile_jit_with_options_and_capacity() {
        let domain = CarriedDomain::new();
        let options = CarriedOptions { marker: 1 };
        let function: CompiledFunctionDispatcher<CarriedDomain, bool, ArrayType, ArrayType, _> = domain
            .jit_with_options_and_capacity(
                |negate, input: CompilationTracer<CarriedDomain>| {
                    Ok(if negate { input.unary(NegOperation::new()) } else { input })
                },
                options.clone(),
                1,
            );
        assert_eq!(function.domain(), Some(&domain));
        assert_eq!(function.options(), &options);
        assert_eq!(function.cache_capacity(), 1);

        // Alternating static values evict the only retained specialization, so every call traces and compiles again.
        assert_eq!(function.execute(false, domain.scalar(2.0)), Ok(domain.scalar(2.0)));
        assert_eq!(function.execute(true, domain.scalar(2.0)), Ok(domain.scalar(-2.0)));
        assert_eq!(function.execute(false, domain.scalar(2.0)), Ok(domain.scalar(2.0)));
        assert_eq!(function.executable_specialization_count(), 1);
        assert_eq!(function.statistics().dispatch_misses, 3);
        assert_eq!(domain.compilation_count(), 3);
    }

    #[test]
    fn test_stage() {
        let domain = CarriedDomain::new();
        let options = CarriedOptions { marker: 1 };
        let staged: StagedFunction<CarriedDomain, ArrayType, ArrayType> = stage(
            |input: CompilationTracer<CarriedDomain>| input.unary(NegOperation::new()),
            domain.scalar(2.0),
            options.clone(),
        )
        .unwrap();
        assert_eq!(staged.input_types(), &[ArrayType::scalar(DataType::F64)]);
        assert_eq!(staged.output_types(), &[ArrayType::scalar(DataType::F64)]);
        assert_eq!(staged.options(), &options);
        assert_eq!(
            staged.source_program().program().to_string(),
            indoc! {"
                lambda %0:f64[] .
                let %1:f64[] = neg %0
                in (%1)
            "}
            .trim_end(),
        );

        // The staged function runs on fresh tracers and is compiled through the domain recovered from its inputs.
        assert_eq!(domain.compilation_count(), 0);
        let compiled = staged.lower(&domain).unwrap().compile(&domain).unwrap();
        assert_eq!(compiled.executable().execute(&domain, domain.scalar(3.0)), Ok(domain.scalar(-3.0)));
        assert_eq!(domain.compilation_count(), 1);
    }

    #[test]
    fn test_stage_rejects_inputs_without_leaves() {
        assert!(matches!(
            stage::<CarriedArray, _, Vec<ArrayType>, _>(
                |inputs| inputs,
                Vec::<CarriedArray>::new(),
                CarriedOptions::default(),
            ),
            Err(ProgramError::InvalidArgument { message })
                if message == "staging requires an input leaf to infer a domain; use an explicit domain for empty \
                               inputs",
        ));
    }

    #[test]
    fn test_jit() {
        let first_domain = CarriedDomain::new();
        let second_domain = CarriedDomain::new();
        let function: CompiledFunctionDispatcher<CarriedDomain, (), Vec<ArrayType>, ArrayType, _> =
            jit(|(), inputs: Vec<CompilationTracer<CarriedDomain>>| Ok(inputs[0].unary(NegOperation::new())));
        assert_eq!(function.domain(), None);
        assert_eq!(function.options(), &CarriedOptions::default());
        assert_eq!(function.cache_capacity(), DEFAULT_JIT_CACHE_CAPACITY);

        // The first input leaf of the first call selects the domain, even when other leaves carry another domain.
        assert_eq!(
            function.execute((), vec![first_domain.scalar(2.0), second_domain.scalar(3.0)]),
            Ok(first_domain.scalar(-2.0)),
        );
        assert_eq!(function.domain(), Some(&first_domain));
        assert_eq!(first_domain.compilation_count(), 1);
        assert_eq!(second_domain.compilation_count(), 0);
    }

    #[test]
    fn test_jit_with_options() {
        let domain = CarriedDomain::new();
        let options = CarriedOptions { marker: 1 };
        let function: CompiledFunctionDispatcher<CarriedDomain, (), ArrayType, ArrayType, _> =
            jit_with_options(|(), input: CompilationTracer<CarriedDomain>| Ok(input), options.clone());
        assert_eq!(function.domain(), None);
        assert_eq!(function.options(), &options);
        assert_eq!(function.cache_capacity(), DEFAULT_JIT_CACHE_CAPACITY);
        assert_eq!(function.execute((), domain.scalar(2.0)), Ok(domain.scalar(2.0)));
        assert_eq!(function.domain(), Some(&domain));
    }

    #[test]
    fn test_jit_with_options_and_capacity() {
        let domain = CarriedDomain::new();
        let options = CarriedOptions { marker: 1 };
        let function: CompiledFunctionDispatcher<CarriedDomain, (), ArrayType, ArrayType, _> =
            jit_with_options_and_capacity(|(), input: CompilationTracer<CarriedDomain>| Ok(input), options.clone(), 1);
        assert_eq!(function.domain(), None);
        assert_eq!(function.options(), &options);
        assert_eq!(function.cache_capacity(), 1);
        assert_eq!(function.execute((), domain.scalar(2.0)), Ok(domain.scalar(2.0)));
        assert_eq!(function.domain(), Some(&domain));
    }
}
