use std::borrow::Cow;
use std::fmt::Debug;
use std::hash::Hash;
use std::sync::Arc;

use ryft_core::{
    ArrayIrBatchingPolicy, ArrayType, BatchAxis, BatchAxisSpecification, BatchingError, BatchingTracer, CallOperation,
    CapturePlacementContext, ClosedProgram, CompilationTracer, Compile, CompiledFunction as CoreCompiledFunction,
    CompiledFunctionDispatcher as CoreCompiledFunctionDispatcher, ConstrainSharding, Context, ContextProjection,
    Device, DeviceMesh, DifferentiableType, DifferentiationTracer, Dimension, DimensionValue, DispatchMissExplanation,
    DispatcherStatistics, DomainTracingContext, ExecutableFunction as CoreExecutableFunction, ImportingContext,
    LinearizationTracer, MeshAxisType, MeshContext, NamedAxes, Parameter, Parameterized, ParameterizedFamily,
    ProgramError, ProjectedContext, ProjectedValue, Reshard, Sharding, ShardingDimension,
    StagedFunction as CoreStagedFunction, StagedProgram, StatefulExecution, TypeError, Typed, Value as CoreValue,
    ValueProjection, batch_in_parent, differentiate_in_parent_at,
};
use ryft_pjrt::{Error as PjrtError, Execution};

use crate::compilation::domains::with_input_shardings;
use crate::compilation::options::{CompilationOptions, FeedbackDirectedProfile};
use crate::compilation::profiling::{
    MAXIMUM_CONSECUTIVE_PROFILE_DEFERRALS, ProfileGuidedOptimizationOptions, ProfileGuidedOptimizationPhase,
    ProfileGuidedOptimizationStatistics, ProfileGuidedProgram, default_gpu_profile_options,
    validate_profile_guided_client,
};
use crate::compilation::programs::CompiledProgram;
use crate::compilation::{CompilationError, ProgramBoundarySide};
use crate::execution::validate_input_type;
use crate::sessions::effects::validate_effect_dispatch;
use crate::{Array, Constant, Error, ExecutionError, Operation, Session, Type, Value};

/// Tracer exposed by the public XLA compilation facade over arrays.
pub type ArrayCompilationTracer = ProjectedValue<ArrayType, CompilationTracer<Session>>;

/// Retained XLA Just-In-Time (JIT) compilation dispatcher over arrays with explicit static parameters on the host.
///
/// [`Self::execute`] runs the dispatcher on concrete arrays. Its first execution for each `(static parameters, dynamic
/// parameter structure, dynamic abstract types)` specialization stages, lowers, and requests compilation, and warm
/// executions dispatch directly to the retained executable. Static values should be configuration with a low
/// cardinality, such as axes, shapes, or Boolean branch choices, while arrays remain dynamic.
///
/// [`Self::call`] instead calls the closure as a `call` operation in any context, including eager, staging, and
/// transform contexts. Executables retain no source program, so a call traces the closure again on demand into a source
/// specialization, which is additionally keyed by the named axes and default mesh of the calling context and retained
/// in a cache separate from the executables. Transformed calls therefore never evict executables, and warm executions
/// never trace. Host side effects of the closure run once per executable specialization and once per source
/// specialization. Both kinds of specialization stage the output sharding overrides of the dispatcher's
/// [`CompilationOptions`], and calls bring their inputs to the input sharding overrides first, so that
/// calls and executions agree on the placement of values at the boundary.
///
/// When the options of the dispatcher have a profile-guided optimization policy (refer to
/// [`CompilationOptions::with_profile_guided_optimization`]), which [`jit`] takes from its session when they have
/// none, [`Self::execute`] also optimizes each executable specialization with profiles of its own executions, which
/// [`Self::profile_guided_specializations`] reports.
pub struct CompiledFunctionDispatcher<
    Static: Clone + Debug + Eq + Hash,
    Input: Parameterized<ArrayType>,
    Output: Parameterized<ArrayType>,
    F,
> where
    Input::ParameterStructure: Eq + Hash,
    Input::Family: ParameterizedFamily<Type> + ParameterizedFamily<Constant>,
    Output::Family: ParameterizedFamily<Type> + ParameterizedFamily<Constant>,
{
    /// Array IR domain dispatcher hidden behind the public array projection boundary.
    function: CoreCompiledFunctionDispatcher<Session, Static, ProgramParameters<Input>, ProgramParameters<Output>, F>,
}

impl<Static, Input, Output, F> CompiledFunctionDispatcher<Static, Input, Output, F>
where
    Static: Clone + Debug + Eq + Hash,
    Input: Parameterized<ArrayType>,
    Input::ParameterStructure: Eq + Hash,
    Input::Family: ParameterizedFamily<Type> + ParameterizedFamily<Constant>,
    Output: Parameterized<ArrayType>,
    Output::Family: ParameterizedFamily<Type> + ParameterizedFamily<Constant>,
{
    /// Returns this handle with `reporter` installed as the hook that explains its specialization misses before
    /// tracing. Explanations of executable misses describe how the [`DispatchKey`](crate::DispatchKey) of the request
    /// differs from that of the closest retained specialization (e.g., in an input type or in a runtime placement over
    /// auto mesh axes). Refer to [`CoreCompiledFunctionDispatcher::with_miss_reporter`] for more information.
    #[inline]
    pub fn with_miss_reporter(self, reporter: Arc<dyn Fn(&DispatchMissExplanation) + Send + Sync>) -> Self {
        Self { function: self.function.with_miss_reporter(reporter) }
    }

    /// Returns a snapshot of this dispatcher's frontend activity.
    #[inline]
    pub fn statistics(&self) -> DispatcherStatistics {
        self.function.statistics()
    }

    /// Returns a snapshot of the [`ProfileGuidedOptimizationPhase`] and of the [`ProfileGuidedOptimizationStatistics`]
    /// of each executable specialization that this dispatcher retains and that optimizes itself with profiles of its
    /// own executions, from the most to the least recently used specialization. Only a dispatcher whose options have
    /// a policy, which [`jit`] takes from its session when they have none, has such specializations. Specializations
    /// of one program share its profiling state, or the agreement of its processes, and report the phase and the
    /// statistics of that shared state. The state of a program on one process lives as long as a handle uses it, so
    /// compiling the program again after its last handle was dropped starts a new state, which restores any persisted
    /// profile from the disk cache.
    #[inline]
    pub fn profile_guided_specializations(
        &self,
    ) -> Vec<(ProfileGuidedOptimizationPhase, ProfileGuidedOptimizationStatistics)> {
        self.function
            .executable_specializations()
            .iter()
            .filter_map(|executable| executable.compiled_program().profile_guidance())
            .map(|guidance| (guidance.phase(), guidance.statistics()))
            .collect()
    }
}

impl<Static, Input, Output, F> CompiledFunctionDispatcher<Static, Input, Output, F>
where
    Static: Clone + Debug + Eq + Hash,
    Input: Parameterized<ArrayType>,
    Input::ParameterStructure: Eq + Hash,
    Input::Family: ParameterizedFamily<Type>
        + ParameterizedFamily<Constant>
        + ParameterizedFamily<Array>
        + ParameterizedFamily<Value>
        + ParameterizedFamily<CompilationTracer<Session>>,
    Output: Parameterized<ArrayType>,
    Output::Family: ParameterizedFamily<Type>
        + ParameterizedFamily<Constant>
        + ParameterizedFamily<Array>
        + ParameterizedFamily<Value>
        + ParameterizedFamily<CompilationTracer<Session>>,
{
    /// Executes a specialization with public array inputs, compiling it on a miss and reusing it on warm invocations.
    /// The array IR runtime outputs are projected back to the array representation of the output container family.
    #[inline]
    pub fn execute(&self, static_parameters: Static, inputs: Input::To<Array>) -> Result<Output::To<Array>, Error>
    where
        F: Fn(
            Static,
            ProgramParameterValues<Input, CompilationTracer<Session>>,
        ) -> Result<ProgramParameterValues<Output, CompilationTracer<Session>>, Error>,
        ProgramParameters<Input>: Parameterized<Type, To<Type> = ProgramParameters<Input>>,
        ProgramParameters<Output>: Parameterized<Type, To<Type> = ProgramParameters<Output>>,
        ProgramParameterValues<Input, Value>: Parameterized<Value, To<Type> = ProgramParameters<Input>>,
        ProgramParameterValues<Output, CompilationTracer<Session>>: Parameterized<
                CompilationTracer<Session>,
                To<Type> = ProgramParameters<Output>,
                To<Constant> = ProgramConstants<Output>,
            >,
    {
        let inputs = lift::<Input, Value>(inputs)?;
        Ok(project::<Output, Value>(self.function.execute(static_parameters, inputs)?)?)
    }

    /// Calls the staged specialization of this dispatcher for `static_parameters` and the abstract types of `inputs` as
    /// a `call` operation in the array IR context recovered from `inputs`. Unlike [`Self::execute`], it works under any
    /// context, including eager, staging, and transform contexts, so this dispatcher's closure composes with enclosing
    /// transforms and compilations. Inputs and outputs are `ArrayType` values of a [`ProjectedContext`] over that
    /// context (e.g., [`Array`]s under a [`Session`] and [`ProjectedValue`]s under traces and transforms), as for
    /// [`StagedFunction::call`]. The closure is traced with the named axes and default mesh of that context, so it can
    /// read named batch and mesh axes of its caller. Refer to [`CoreCompiledFunctionDispatcher::call_in_context`] for
    /// how staged specializations are traced and retained.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::InvalidInputCount`] when `inputs` has no leaves, and the errors of
    /// [`Self::call_in_context`] otherwise.
    #[inline]
    pub fn call<V, C, Path>(&self, static_parameters: Static, inputs: Input::To<V>) -> Result<Output::To<V>, Error>
    where
        F: Fn(
            Static,
            ProgramParameterValues<Input, CompilationTracer<Session>>,
        ) -> Result<ProgramParameterValues<Output, CompilationTracer<Session>>, Error>,
        V: CoreValue<Type = ArrayType, Domain = ProjectedContext<C, ArrayType>>,
        C: Context<Type = Type, Constant = Constant, Operation = Operation>
            + ContextProjection<ArrayType>
            + ImportingContext<Session, Path>
            + NamedAxes
            + MeshContext
            + CapturePlacementContext,
        C::Value: ValueProjection<ArrayType, Projected = V> + Reshard + ConstrainSharding,
        Input::Family: ParameterizedFamily<C::Value> + ParameterizedFamily<V>,
        Output::Family: ParameterizedFamily<C::Value> + ParameterizedFamily<V>,
    {
        let context = inputs
            .parameters()
            .next()
            .ok_or(ProgramError::InvalidInputCount { expected: 1, actual: 0 })?
            .domain();
        self.call_in_context(context.parent(), static_parameters, inputs)
    }

    /// Calls like [`Self::call`] in the provided array IR `context`, whose `ArrayType` projection the inputs and
    /// outputs use. An explicit context also serves nullary calls.
    ///
    /// # Errors
    ///
    /// Returns an error when the session rejects the staged input types, when tracing the closure fails, when the same
    /// thread recursively requests a staged specialization that it is still producing, or when importing a capture,
    /// binding the call, or reassembling the structured outputs fails.
    #[inline]
    pub fn call_in_context<C, Path>(
        &self,
        context: &C,
        static_parameters: Static,
        inputs: Input::To<<C::Value as ValueProjection<ArrayType>>::Projected>,
    ) -> Result<Output::To<<C::Value as ValueProjection<ArrayType>>::Projected>, Error>
    where
        F: Fn(
            Static,
            ProgramParameterValues<Input, CompilationTracer<Session>>,
        ) -> Result<ProgramParameterValues<Output, CompilationTracer<Session>>, Error>,
        C: Context<Type = Type, Constant = Constant, Operation = Operation>
            + ImportingContext<Session, Path>
            + NamedAxes
            + MeshContext
            + CapturePlacementContext,
        C::Value: ValueProjection<ArrayType, Projected: Parameter> + Reshard + ConstrainSharding,
        Input::Family:
            ParameterizedFamily<C::Value> + ParameterizedFamily<<C::Value as ValueProjection<ArrayType>>::Projected>,
        Output::Family:
            ParameterizedFamily<C::Value> + ParameterizedFamily<<C::Value as ValueProjection<ArrayType>>::Projected>,
    {
        // The dispatcher traces with its input shardings and the call applies them on the callee devices.
        let inputs = lift::<Input, C::Value>(inputs)?;
        let outputs = self.function.call_in_context(context, static_parameters, inputs)?;
        Ok(project::<Output, C::Value>(outputs)?)
    }
}

impl<Static, Input, Output, F> Clone for CompiledFunctionDispatcher<Static, Input, Output, F>
where
    Static: Clone + Debug + Eq + Hash,
    Input: Parameterized<ArrayType>,
    Input::ParameterStructure: Eq + Hash,
    Input::Family: ParameterizedFamily<Type> + ParameterizedFamily<Constant>,
    Output: Parameterized<ArrayType>,
    Output::Family: ParameterizedFamily<Type> + ParameterizedFamily<Constant>,
    CoreCompiledFunctionDispatcher<Session, Static, ProgramParameters<Input>, ProgramParameters<Output>, F>: Clone,
{
    #[inline]
    fn clone(&self) -> Self {
        Self { function: self.function.clone() }
    }
}

/// Retained heterogeneous XLA Just-In-Time (JIT) dispatcher whose calls may bind external references.
///
/// The dispatcher retains one compiled specialization per combination of static parameters and input types, exactly
/// like [`CompiledFunctionDispatcher`], but its boundary is the heterogeneous [`Value`] family, whose leaves of
/// reference type bind live [`ArrayReference`](ryft_core::ArrayReference) values at call time instead of immutable
/// arrays. Every reference must be a root handle that uses its allocation's stored type identities. A read-only
/// reference may refine the declared type, including by supplying a concrete layout or a runtime extent for a bounded
/// dimension of a replicated array. A mutated reference must have the exact type of its compiled replacement, including
/// its effective sharding, memory, and optional layout. The runtime snapshots the references before submission and
/// publishes read leases and replacement values before exposing public outputs.
pub struct StatefulCompiledFunctionDispatcher<
    Static: Clone + Debug + Eq + Hash,
    Input: Parameterized<Type>,
    Output: Parameterized<Type>,
    F,
> where
    Input::ParameterStructure: Eq + Hash,
    Input::Family: ParameterizedFamily<Constant>,
    Output::Family: ParameterizedFamily<Constant>,
{
    /// Backend-neutral dispatcher retaining heterogeneous runtime values and compiled specializations.
    function: CoreCompiledFunctionDispatcher<Session, Static, Input, Output, F>,
}

impl<Static, Input, Output, F> StatefulCompiledFunctionDispatcher<Static, Input, Output, F>
where
    Static: Clone + Debug + Eq + Hash,
    Input: Parameterized<Type>,
    Input::ParameterStructure: Eq + Hash,
    Input::Family: ParameterizedFamily<Constant>,
    Output: Parameterized<Type>,
    Output::Family: ParameterizedFamily<Constant>,
{
    /// Returns this handle with `reporter` installed as the hook that explains its specialization misses before
    /// tracing. Refer to [`CompiledFunctionDispatcher::with_miss_reporter`] for more information.
    #[inline]
    pub fn with_miss_reporter(self, reporter: Arc<dyn Fn(&DispatchMissExplanation) + Send + Sync>) -> Self {
        Self { function: self.function.with_miss_reporter(reporter) }
    }

    /// Returns a snapshot of the [`ProfileGuidedOptimizationPhase`] and of the [`ProfileGuidedOptimizationStatistics`]
    /// of this dispatcher's specializations, from the most to the least recently used specialization.
    #[inline]
    pub fn profile_guided_specializations(
        &self,
    ) -> Vec<(ProfileGuidedOptimizationPhase, ProfileGuidedOptimizationStatistics)> {
        self.function
            .executable_specializations()
            .iter()
            .filter_map(|executable| executable.compiled_program().profile_guidance())
            .map(|guidance| (guidance.phase(), guidance.statistics()))
            .collect()
    }

    /// Returns a snapshot of this dispatcher's frontend activity. Refer to [`DispatcherStatistics`]
    /// for more information.
    #[inline]
    pub fn statistics(&self) -> DispatcherStatistics {
        self.function.statistics()
    }
}

impl<Static, Input, Output, F> StatefulCompiledFunctionDispatcher<Static, Input, Output, F>
where
    Static: Clone + Debug + Eq + Hash,
    Input: Parameterized<Type>,
    Input::ParameterStructure: Eq + Hash,
    Input::Family:
        ParameterizedFamily<Constant> + ParameterizedFamily<Value> + ParameterizedFamily<CompilationTracer<Session>>,
    Input::To<Value>:
        Parameterized<Value, Family = Input::Family, ParameterStructure = Input::ParameterStructure, To<Type> = Input>,
    Output: Parameterized<Type>,
    Output::Family:
        ParameterizedFamily<Constant> + ParameterizedFamily<Value> + ParameterizedFamily<CompilationTracer<Session>>,
    Output::To<Value>: Parameterized<Value, Family = Output::Family, ParameterStructure = Output::ParameterStructure>,
    Output::To<CompilationTracer<Session>>:
        Parameterized<CompilationTracer<Session>, To<Type> = Output, To<Constant> = Output::To<Constant>>,
{
    /// Executes one specialization statefully, compiling it on the first call and reusing it on warm calls. The call
    /// snapshots every bound reference in ascending identity order, completes fallible preparation without retaining
    /// reference state locks, and revalidates reference generations before submission. It waits for the completion
    /// returned by [`Self::execute_statefully`], so completion errors are reported and read-only leases have completed
    /// before it returns. Mutated references reconcile their ready or poisoned state lazily on their next access.
    #[inline]
    pub fn execute_statefully_and_wait(
        &self,
        static_parameters: Static,
        inputs: Input::To<Value>,
    ) -> Result<Output::To<Value>, Error>
    where
        F: Fn(Static, Input::To<CompilationTracer<Session>>) -> Result<Output::To<CompilationTracer<Session>>, Error>,
    {
        self.function.execute_statefully_and_wait(static_parameters, inputs)
    }

    /// Executes one retained specialization statefully and returns its [`StatefulExecution`], which carries the
    /// completion of the call. The returned [`StatefulExecution`] may already carry reconstructed public outputs backed
    /// by pending device values. Awaiting it observes the completion of the whole invocation, including asynchronous
    /// execution errors that would otherwise surface only when the affected reference is next accessed. Dropping the
    /// result never cancels submitted work.
    #[inline]
    pub fn execute_statefully(
        &self,
        static_parameters: Static,
        inputs: Input::To<Value>,
    ) -> StatefulExecution<Output::To<Value>, Error>
    where
        F: Fn(Static, Input::To<CompilationTracer<Session>>) -> Result<Output::To<CompilationTracer<Session>>, Error>,
    {
        self.function.execute_statefully(static_parameters, inputs)
    }
}

impl<Static, Input, Output, F> Clone for StatefulCompiledFunctionDispatcher<Static, Input, Output, F>
where
    Static: Clone + Debug + Eq + Hash,
    Input: Parameterized<Type>,
    Input::ParameterStructure: Eq + Hash,
    Input::Family: ParameterizedFamily<Constant>,
    Output: Parameterized<Type>,
    Output::Family: ParameterizedFamily<Constant>,
    CoreCompiledFunctionDispatcher<Session, Static, Input, Output, F>: Clone,
{
    #[inline]
    fn clone(&self) -> Self {
        Self { function: self.function.clone() }
    }
}

/// Compiled heterogeneous XLA function whose invocation may bind external references. This is the counterpart of
/// [`StatefulCompiledFunctionDispatcher`] for a fixed signature. Its reference inputs follow the same rules for
/// binding, updating, and awaiting external references as the dispatcher.
pub struct StatefulCompiledFunction<Input: Parameterized<Type>, Output: Parameterized<Type>>
where
    Input::Family: ParameterizedFamily<Constant>,
    Output::Family: ParameterizedFamily<Constant>,
{
    /// Backend-neutral compiled function retaining the array IR runtime boundary.
    function: CoreCompiledFunction<Session, Input, Output>,
}

impl<Input, Output> StatefulCompiledFunction<Input, Output>
where
    Input: Parameterized<Type>,
    Output: Parameterized<Type>,
    Input::Family: ParameterizedFamily<Constant> + ParameterizedFamily<Value>,
    Output::Family: ParameterizedFamily<Constant> + ParameterizedFamily<Value>,
    Input::To<Value>: Parameterized<Value>,
    Output::To<Value>: Parameterized<Value, Family = Output::Family, ParameterStructure = Output::ParameterStructure>,
{
    /// Returns the executable handle, which retains only the runtime state of this function.
    #[inline]
    pub fn executable(&self) -> &CoreExecutableFunction<Session, Input, Output> {
        self.function.executable()
    }

    /// Returns the public flat output types, excluding the hidden final state output suffix that reference
    /// discharge appends for mutated external references.
    #[inline]
    pub fn output_types(&self) -> Cow<'_, [Type]> {
        self.function.executable().output_types()
    }

    /// Executes synchronously and returns public outputs after the reference transaction completes. The call waits for
    /// the completion of the call after pending reference state and read leases are published. A failed completion
    /// therefore cannot leave silently stale reference state behind. When this function follows a profile-guided
    /// optimization lifecycle, synchronous executions here collect runtime profiles and recompile inline once the
    /// required profiles succeed. Refer to the documentation of
    /// [`StatefulCompiledFunctionDispatcher::execute_statefully_and_wait`] for the complete transaction contract.
    #[inline]
    pub fn execute_statefully_and_wait(
        &self,
        session: &Session,
        inputs: Input::To<Value>,
    ) -> Result<Output::To<Value>, Error> {
        self.function.executable().execute_statefully_and_wait(session, inputs)
    }

    /// Submits a stateful call and returns its result, which carries the completion of the call and never cancels it.
    /// When this function follows a profile-guided optimization lifecycle, asynchronous submissions here participate
    /// in cross-process executable selection and run the active baseline or optimized executable without blocking to
    /// capture profiles. Refer to the documentation of [`StatefulCompiledFunctionDispatcher::execute_statefully`]
    /// for the contract that governs completion and the observation of errors.
    #[inline]
    pub fn execute_statefully(
        &self,
        session: &Session,
        inputs: Input::To<Value>,
    ) -> StatefulExecution<Output::To<Value>, Error> {
        self.function.executable().execute_statefully(session, inputs)
    }
}

impl<Input: Parameterized<Type>, Output: Parameterized<Type>> StatefulCompiledFunction<Input, Output>
where
    Input::Family: ParameterizedFamily<Constant>,
    Output::Family: ParameterizedFamily<Constant>,
{
    /// Compiles one heterogeneous signature of `function` for stateful invocation. This is the general constructor,
    /// whose `function` is fallible and receives the symbolic capture constants, the capture tracers, and the
    /// structured input tracers, in that order. Use [`compile_statefully`] for a function without captures.
    ///
    /// A captured reference participates in the same reference transaction as a public reference input and cannot
    /// alias any other capture or public input in the invocation.
    ///
    /// # Parameters
    ///
    ///   - `function`: Fallible closure to trace.
    ///   - `captures`: Runtime arrays and references to register in the capture table of the source program.
    ///   - `input_types`: Structured abstract input signature, to which the input sharding overrides of
    ///     `options` apply.
    ///   - `session`: Session that lowers and compiles the staged program.
    ///   - `options`: Options retained for lowering and compilation.
    pub fn compile<F>(
        function: F,
        captures: Vec<Value>,
        input_types: Input,
        session: &Session,
        options: CompilationOptions,
    ) -> Result<Self, Error>
    where
        F: FnOnce(
            Vec<Constant>,
            Vec<CompilationTracer<Session>>,
            Input::To<CompilationTracer<Session>>,
        ) -> Result<Output::To<CompilationTracer<Session>>, Error>,
        Input::Family: ParameterizedFamily<CompilationTracer<Session>>,
        Input::ParameterStructure: Hash,
        Output::Family: ParameterizedFamily<CompilationTracer<Session>>,
        Output::To<CompilationTracer<Session>>:
            Parameterized<CompilationTracer<Session>, To<Type> = Output, To<Constant> = Output::To<Constant>>,
    {
        let input_types = with_input_shardings(input_types, options.input_shardings())?;
        let output_shardings = options.output_shardings().map(<[Sharding]>::to_vec);
        let staged = CoreStagedFunction::<Session, Input, Output>::stage(
            |capture_constants, capture_tracers, inputs| {
                place(function(capture_constants, capture_tracers, inputs)?, output_shardings.as_deref())
            },
            captures,
            input_types,
            options,
        )?;
        let lowered = staged.lower(session)?;
        Ok(Self { function: lowered.compile(session)? })
    }

    /// Returns a snapshot of the [`ProfileGuidedOptimizationPhase`] and [`ProfileGuidedOptimizationStatistics`]
    /// of this stateful function's profile-guided optimization lifecycle, or [`None`] when it follows none.
    #[inline]
    pub fn profile_guided_optimization(
        &self,
    ) -> Option<(ProfileGuidedOptimizationPhase, ProfileGuidedOptimizationStatistics)> {
        self.function.program().profile_guidance().map(|guidance| (guidance.phase(), guidance.statistics()))
    }

    /// Returns a stateful executable handle wrapping this function as the baseline of a profile-guided optimization
    /// lifecycle governed by `options`. Synchronous calls through [`Session::execute_statefully_and_wait`] collect
    /// runtime profiles and recompile inline once `options.profile_count()` profiles succeed, while non-blocking calls
    /// through [`Session::execute_statefully`] run the active baseline or optimized executable without blocking to
    /// capture profiles.
    ///
    /// # Errors
    ///
    /// Returns [`ExecutionError::ExecutableClientMismatch`] if `session` belongs to a foreign PJRT client, and
    /// [`CompilationError::InvalidOptions`] if this function already carries a feedback-directed profile or
    /// profile-guided optimization lifecycle, or if `session` cannot collect GPU profiles.
    pub fn profile_guided(
        &self,
        session: &Session,
        options: ProfileGuidedOptimizationOptions,
    ) -> Result<CoreExecutableFunction<Session, Input, Output>, Error> {
        validate_unprofiled_baseline(session, self.function.program(), false)?;
        let lowered_program = self.function.lowered().lowered_program();
        let baseline = Arc::new(self.function.program().clone());
        let guidance =
            ProfileGuidedProgram::new(session.clone(), Arc::clone(&baseline), lowered_program.clone(), options)?;
        let guided = Arc::new(baseline.as_ref().clone().with_profile_guidance(guidance));
        session.validate_program_replacement(self.function.program(), &guided)?;
        Ok(self.function.executable().with_compiled_program(guided))
    }
}

/// Staged XLA function that has not been compiled. Returned by [`stage`] and [`Self::stage`]. Holds the traced source
/// [`Program`](ryft_core::Program) of one closure together with its captured runtime [`Array`]s and input and output
/// type metadata, without compiling a PJRT executable. This is the right handle for functions that are only composed
/// into larger programs. [`Self::call`] calls it in any context as a `call` boundary that carries its source program,
/// and [`Session::compile_staged_function`] produces a [`CompiledFunction`] when an executable is needed. Executable
/// cache identity is derived from the complete lowered computation and the backend state that affects compilation,
/// so equivalent lowerings can share an executable even when they were produced at different Rust call sites.
pub struct StagedFunction<Input: Parameterized<ArrayType>, Output: Parameterized<ArrayType>>
where
    Input::Family: ParameterizedFamily<ArrayType> + ParameterizedFamily<Type> + ParameterizedFamily<Constant>,
    Output::Family: ParameterizedFamily<ArrayType> + ParameterizedFamily<Type> + ParameterizedFamily<Constant>,
{
    /// Backend-neutral staged function carrying the source program, captures, structures, and retained options.
    function: CoreStagedFunction<Session, ProgramParameters<Input>, ProgramParameters<Output>>,
}

impl<Input: Parameterized<ArrayType>, Output: Parameterized<ArrayType>> StagedFunction<Input, Output>
where
    Input::Family: ParameterizedFamily<ArrayType> + ParameterizedFamily<Type> + ParameterizedFamily<Constant>,
    Output::Family: ParameterizedFamily<ArrayType> + ParameterizedFamily<Type> + ParameterizedFamily<Constant>,
{
    /// Traces `function` into a staged program, without compiling a PJRT executable. This is the general constructor,
    /// whose `function` is fallible and receives the symbolic capture constants, the capture tracers, and the
    /// structured input tracers, in that order. Use [`stage`] for an infallible function without captures. Captures are
    /// runtime arrays that the staged program reads without embedding them in the IR. They are retained on the staged
    /// handle, and every [`Self::call`] imports them into the calling context as leading inputs of its `call` boundary.
    /// The outputs of `function` receive the output sharding overrides of `options`.
    ///
    /// # Parameters
    ///
    ///   - `function`: Fallible closure to trace.
    ///   - `captures`: Runtime arrays to register in the capture table of the source program.
    ///   - `input_types`: Structured abstract input signature, to which the input sharding overrides
    ///     of `options` apply.
    ///   - `options`: Options retained for lowering and compilation.
    pub fn stage<F>(
        function: F,
        captures: Vec<Array>,
        input_types: Input,
        options: CompilationOptions,
    ) -> Result<Self, Error>
    where
        F: FnOnce(
            Vec<Constant>,
            Vec<ArrayCompilationTracer>,
            Input::To<ArrayCompilationTracer>,
        ) -> Result<Output::To<ArrayCompilationTracer>, Error>,
        Input::Family: ParameterizedFamily<ArrayCompilationTracer> + ParameterizedFamily<CompilationTracer<Session>>,
        Input::ParameterStructure: Hash,
        Output::Family: ParameterizedFamily<ArrayCompilationTracer> + ParameterizedFamily<CompilationTracer<Session>>,
        Output::To<ArrayCompilationTracer>:
            Parameterized<ArrayCompilationTracer, To<ArrayType> = Output, To<Constant> = Output::To<Constant>>,
        ProgramParameterValues<Output, CompilationTracer<Session>>: Parameterized<
                CompilationTracer<Session>,
                To<Type> = ProgramParameters<Output>,
                To<Constant> = ProgramConstants<Output>,
            >,
    {
        // A capture over a logical mesh of another topology than the mesh of the function is staged
        // with the type with which the function receives it and placed only if the function uses it.
        let captures = captures.into_iter().map(Value::Array).collect::<Vec<_>>();
        let input_structure = input_types.parameter_structure();
        let input_types =
            ProgramParameters::<Input>::from_parameters(input_structure, input_types.into_parameters().map(Type::from))
                .map_err(ProgramError::from)?;
        let output_shardings = options.output_shardings().map(<[Sharding]>::to_vec);
        let input_types = with_input_shardings(input_types, options.input_shardings())?;
        let function = CoreStagedFunction::<Session, ProgramParameters<Input>, ProgramParameters<Output>>::stage(
            move |capture_references,
                  capture_tracers: Vec<CompilationTracer<Session>>,
                  inputs: ProgramParameterValues<Input, CompilationTracer<Session>>| {
                let capture_tracers = capture_tracers
                    .into_iter()
                    .map(ValueProjection::<ArrayType>::into_projected)
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(ProgramError::from)?;
                let inputs = project::<Input, CompilationTracer<Session>>(inputs)?;
                let outputs =
                    lift::<Output, CompilationTracer<Session>>(function(capture_references, capture_tracers, inputs)?)?;
                place(outputs, output_shardings.as_deref())
            },
            captures,
            input_types,
            options,
        )?;
        Ok(Self { function })
    }

    /// Returns the flat staging artifact of this function, which the export of staged functions lowers.
    #[inline]
    pub(crate) fn staged_program(&self) -> &StagedProgram<Session> {
        self.function.staged_program()
    }

    /// Returns the flat staged source [`Program`](ryft_core::Program) together with its captured runtime values.
    /// Use it for program transforms (e.g., transposition or partial evaluation of the program itself) and for
    /// diagnostics such as printed IR, instruction counts, and graph rendering. Transforms of values instead call this
    /// function through [`Self::call`].
    #[inline]
    pub fn source_program(&self) -> &ClosedProgram<Value, Constant, Operation, Vec<Constant>, Vec<Constant>> {
        self.function.source_program()
    }

    /// Returns the parameter structure of the inputs of this function, whose paths the export of staged functions
    /// records.
    #[inline]
    pub fn input_structure(&self) -> &Input::ParameterStructure {
        self.function.input_structure()
    }

    /// Returns the parameter structure of the outputs of this function, whose paths the export of staged functions
    /// records.
    #[inline]
    pub fn output_structure(&self) -> &Output::ParameterStructure {
        self.function.output_structure()
    }

    /// Calls this function as a `call` operation in the array IR context `C` recovered from `inputs`. The call binds
    /// a boundary that carries this function's retained source program, so enclosing transforms rewrite it through the
    /// ordinary rules of the `call` operation. Inputs and outputs are `ArrayType` values of a [`ProjectedContext`] over
    /// `C`, which the call recovers from the first input. Under a [`Session`], they are [`Array`]s and the call
    /// executes immediately through eager dispatch. Under a trace or a transform (e.g., forward mode differentiation),
    /// they are [`ProjectedValue`]s of its tracers and the call is recorded or rewritten there. The captured runtime
    /// arrays of this function enter `C` through [`ImportingContext`], which treats them as values that do not vary
    /// across a batch, have structurally zero tangents, and are known to partial evaluation. Traces over constants
    /// alone (e.g., the bodies of [`rematerialize`](ryft_core::rematerialize) and [`composite`](ryft_core::composite))
    /// import them as session constants instead. The call applies its input sharding requirements at the boundary after
    /// checking the devices of its committed public inputs. Use [`Self::call_in_context`] for nullary functions,
    /// because no input exists from which to recover the context.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::InvalidInputCount`] when `inputs` has no leaves, and an error when importing a capture,
    /// binding the call, or reassembling the structured outputs fails.
    #[inline]
    pub fn call<V, C, Path>(&self, inputs: Input::To<V>) -> Result<Output::To<V>, ProgramError>
    where
        V: CoreValue<Type = ArrayType, Domain = ProjectedContext<C, ArrayType>>,
        C: Context<Type = Type, Constant = Constant, Operation = Operation>
            + ContextProjection<ArrayType>
            + ImportingContext<Session, Path>,
        C::Value: ValueProjection<ArrayType, Projected = V> + Reshard + ConstrainSharding,
        Input::Family: ParameterizedFamily<C::Value> + ParameterizedFamily<V>,
        Output::Family: ParameterizedFamily<C::Value> + ParameterizedFamily<V>,
    {
        let context = inputs
            .parameters()
            .next()
            .ok_or(ProgramError::InvalidInputCount { expected: 1, actual: 0 })?
            .domain();
        self.call_in_context(context.parent(), inputs)
    }

    /// Calls this function like [`Self::call`] in the provided array IR `context`, whose `ArrayType` projection the
    /// inputs and outputs use. An explicit context also serves nullary functions.
    ///
    /// # Errors
    ///
    /// Returns an error when importing a capture, binding the call, or reassembling the structured outputs fails.
    #[inline]
    pub fn call_in_context<C, Path>(
        &self,
        context: &C,
        inputs: Input::To<<C::Value as ValueProjection<ArrayType>>::Projected>,
    ) -> Result<Output::To<<C::Value as ValueProjection<ArrayType>>::Projected>, ProgramError>
    where
        C: Context<Type = Type, Constant = Constant, Operation = Operation> + ImportingContext<Session, Path>,
        C::Value: ValueProjection<ArrayType, Projected: Parameter> + Reshard + ConstrainSharding,
        Input::Family:
            ParameterizedFamily<C::Value> + ParameterizedFamily<<C::Value as ValueProjection<ArrayType>>::Projected>,
        Output::Family:
            ParameterizedFamily<C::Value> + ParameterizedFamily<<C::Value as ValueProjection<ArrayType>>::Projected>,
    {
        let inputs = lift::<Input, C::Value>(inputs)?;
        project::<Output, C::Value>(self.function.call_in_context(context, inputs)?)
    }
}

impl<Input: Parameterized<ArrayType>, Output: Parameterized<ArrayType>> Clone for StagedFunction<Input, Output>
where
    Input::Family: ParameterizedFamily<ArrayType> + ParameterizedFamily<Type> + ParameterizedFamily<Constant>,
    Output::Family: ParameterizedFamily<ArrayType> + ParameterizedFamily<Type> + ParameterizedFamily<Constant>,
{
    #[inline]
    fn clone(&self) -> Self {
        Self { function: self.function.clone() }
    }
}

impl<Input: Parameterized<ArrayType>, Output: Parameterized<ArrayType>>
    From<CoreStagedFunction<Session, ProgramParameters<Input>, ProgramParameters<Output>>>
    for StagedFunction<Input, Output>
where
    Input::Family: ParameterizedFamily<ArrayType> + ParameterizedFamily<Type> + ParameterizedFamily<Constant>,
    Output::Family: ParameterizedFamily<ArrayType> + ParameterizedFamily<Type> + ParameterizedFamily<Constant>,
{
    #[inline]
    fn from(function: CoreStagedFunction<Session, ProgramParameters<Input>, ProgramParameters<Output>>) -> Self {
        Self { function }
    }
}

/// XLA executable handle that retains only runtime state. Unlike [`CompiledFunction`], this type does not retain the
/// shared staged program or the lowering metadata that transforms use. It can only execute and inspect its runtime
/// signature, so it cannot be called inside traces or transforms, which require [`CompiledFunction::call`] and the
/// source program that it carries. Its thread safety is derived from its backend state, and no unsafe blanket
/// implementation is used.
pub struct ExecutableFunction<Input: Parameterized<ArrayType>, Output: Parameterized<ArrayType>>
where
    Input::Family: ParameterizedFamily<Type> + ParameterizedFamily<Constant>,
    Output::Family: ParameterizedFamily<Type> + ParameterizedFamily<Constant>,
{
    /// Backend-neutral executable function retaining the compiled program, the captured runtime values, and the
    /// runtime signature.
    function: CoreExecutableFunction<Session, ProgramParameters<Input>, ProgramParameters<Output>>,
}

impl<Input: Parameterized<ArrayType>, Output: Parameterized<ArrayType>> ExecutableFunction<Input, Output>
where
    Input::Family: ParameterizedFamily<Type> + ParameterizedFamily<Constant>,
    Output::Family: ParameterizedFamily<Type> + ParameterizedFamily<Constant>,
{
    /// Returns the [`CompiledProgram`] that this executable executes.
    #[inline]
    pub fn compiled_program(&self) -> &CompiledProgram {
        self.function.compiled_program()
    }

    /// Returns the device mesh this executable runs against.
    #[inline]
    pub fn mesh(&self) -> &DeviceMesh {
        self.function.compiled_program().invocation().mesh()
    }

    /// Returns the effective types of the flat public inputs, in argument order. Delegates to
    /// [`CompiledProgram::input_types`].
    #[inline]
    pub fn input_types(&self) -> &[ArrayType] {
        self.function.compiled_program().input_types()
    }

    /// Returns the effective types of the flat public outputs, in result order. Delegates to
    /// [`CompiledProgram::output_types`]. For a function that follows a profile-guided optimization lifecycle, every
    /// replacement preserves the output types and layouts of its baseline executable.
    #[inline]
    pub fn output_types(&self) -> &[ArrayType] {
        self.function.compiled_program().output_types()
    }

    /// Returns the sharding with which the executable receives each flat public input, or [`None`] for an input that
    /// it never reads. Delegates to [`CompiledProgram::input_shardings`].
    #[inline]
    pub fn input_shardings(&self) -> Vec<Option<Sharding>> {
        self.function.compiled_program().input_shardings()
    }

    /// Returns the placement of each flat public output over all mesh axes. Delegates to
    /// [`CompiledProgram::output_shardings`]. For a function that follows a profile-guided optimization lifecycle,
    /// these are the ones of its baseline executable. The optimized executable can place an output that lowering left
    /// open over auto mesh axes differently, which the output arrays of an execution report.
    #[inline]
    pub fn output_shardings(&self) -> &[Sharding] {
        self.function.compiled_program().output_shardings()
    }

    /// Returns a snapshot of the [`ProfileGuidedOptimizationPhase`] and of the
    /// [`ProfileGuidedOptimizationStatistics`] of the lifecycle with which this function optimizes itself with
    /// profiles of its own executions, or [`None`] when it follows none. A function follows a lifecycle when its
    /// compilation options have a policy (refer to [`CompilationOptions::with_profile_guided_optimization`]) or when
    /// it was obtained from [`CompiledFunction::profile_guided`]. Handles that share the profiling state of one
    /// program, or the agreement of its processes, report the phase and the statistics of that shared state.
    #[inline]
    pub fn profile_guided_optimization(
        &self,
    ) -> Option<(ProfileGuidedOptimizationPhase, ProfileGuidedOptimizationStatistics)> {
        let guidance = self.function.compiled_program().profile_guidance()?;
        Some((guidance.phase(), guidance.statistics()))
    }

    /// Executes this function through `session` on concrete [`Array`] inputs and reconstructs its structured outputs.
    /// A committed public input must already be on the executable's ordered physical devices. Its logical mesh name and
    /// sharding may differ. Captures and uncommitted inputs are placed on the executable's mesh. Returned arrays can
    /// still have pending device work. Use [`Self::execute_async`] when a completion handle for the whole invocation
    /// is needed, including for a function with no array outputs.
    ///
    /// # Errors
    ///
    /// Returns an error if the executable belongs to another client, input validation or output reconstruction fails,
    /// or execution reports a failure. Deferred device failures can also surface when an output is awaited.
    #[inline]
    pub fn execute(&self, session: &Session, inputs: Input::To<Array>) -> Result<Output::To<Array>, Error>
    where
        Input: Parameterized<
                ArrayType,
                Family: ParameterizedFamily<Type>
                            + ParameterizedFamily<Constant>
                            + ParameterizedFamily<Array>
                            + ParameterizedFamily<Value>,
            >,
        Output: Parameterized<
                ArrayType,
                Family: ParameterizedFamily<Type>
                            + ParameterizedFamily<Constant>
                            + ParameterizedFamily<Array>
                            + ParameterizedFamily<Value>,
            >,
        Output::To<Array>:
            Parameterized<Array, Family = Output::Family, ParameterStructure = Output::ParameterStructure>,
    {
        let inputs = lift::<Input, Value>(inputs)?;
        Ok(project::<Output, Value>(self.function.execute(session, inputs)?)?)
    }

    /// Submits this function through `session` and returns its structured outputs together with the completion of the
    /// whole invocation, including for a function with no array outputs. Await the returned [`Execution`] to observe
    /// asynchronous execution failures.
    ///
    /// When this function follows a profile-guided optimization lifecycle, asynchronous submissions here participate
    /// in cross-process executable selection and run the active baseline or optimized executable without blocking on
    /// device completion to capture profiles. Use [`Self::execute`] when synchronous runtime profile collection is
    /// desired.
    ///
    /// Erased inputs of zero size await producer completion before submission because no executable input buffer can
    /// carry their dependency. Input preparation and output reconstruction for bounded dynamic shapes can also wait
    /// for transfers.
    ///
    /// # Errors
    ///
    /// Returns an error if the executable requires stateful invocation, belongs to another client, or fails input
    /// validation, cross-process agreement, submission, or output reconstruction.
    pub fn execute_async(
        &self,
        session: &Session,
        inputs: Input::To<Array>,
    ) -> Result<Execution<Output::To<Array>>, Error>
    where
        Input: Parameterized<
                ArrayType,
                Family: ParameterizedFamily<Type>
                            + ParameterizedFamily<Constant>
                            + ParameterizedFamily<Array>
                            + ParameterizedFamily<Value>,
            >,
        Output: Parameterized<
                ArrayType,
                Family: ParameterizedFamily<Type>
                            + ParameterizedFamily<Constant>
                            + ParameterizedFamily<Array>
                            + ParameterizedFamily<Value>,
            >,
        Output::To<Array>:
            Parameterized<Array, Family = Output::Family, ParameterStructure = Output::ParameterStructure>,
    {
        validate_effect_dispatch()?;

        if self.function.compiled_program().requires_stateful_call() {
            return Err(ExecutionError::StatefulInvocationRequired.into());
        }

        session.validate_program_owner(self.function.compiled_program())?;

        let flat_inputs = lift::<Input, Value>(inputs)?.into_parameters().collect::<Vec<_>>();

        self.function.validate_input_count(flat_inputs.len())?;
        for (expected, actual) in self.function.input_types().iter().zip(flat_inputs.iter().map(Typed::r#type)) {
            validate_input_type(
                <&ArrayType>::try_from(expected).map_err(ProgramError::from)?,
                <&ArrayType>::try_from(actual.as_ref()).map_err(ProgramError::from)?,
            )?;
        }

        let inputs = self
            .function
            .inputs_with_captures(flat_inputs)
            .into_iter()
            .map(ValueProjection::<ArrayType>::into_projected)
            .collect::<Result<Vec<_>, _>>()
            .map_err(ProgramError::from)?;
        let program = self.function.compiled_program();
        let execution = match program.profile_guidance() {
            Some(guidance) => guidance.execute_program_async(session, inputs)?,
            None => session.execute_program_async(program, inputs)?,
        };
        let (flat_outputs, fence) = execution.into_parts();

        self.function.compiled_program().validate_output_types(flat_outputs.as_slice())?;

        let outputs = ProgramParameterValues::<Output, Value>::from_parameters(
            self.function.output_structure().clone(),
            flat_outputs.into_iter().map(Value::Array),
        )
        .map_err(ProgramError::from)?;

        Ok(Execution::new(project::<Output, Value>(outputs)?, fence))
    }

    /// Executes this single-process unprofiled baseline function synchronously under PJRT's profiler and returns its
    /// structured outputs together with the extracted [`FeedbackDirectedProfile`] (or the profile extraction error when
    /// execution succeeded but trace capture or extraction failed). That error is [`PjrtError::Unavailable`] only when
    /// another profiler session kept this one from starting, so that nothing was captured. A profiler that fails after
    /// it started reports [`CompilationError::ProfileCollectionFailed`].
    ///
    /// Before starting the profiler, this function waits locally only on this invocation's own producer execution
    /// fences, addressable shard buffers, and ordered predecessor tokens (without blocking on unrelated device work
    /// or outgoing cross-process `send_fence`s), and awaits [`Execution::block_until_ready`] on every path before
    /// returning.
    ///
    /// # Errors
    ///
    /// Returns an error before executing if `session` belongs to a foreign PJRT client, if `session` cannot collect
    /// profiles, if this function requires stateful invocation, spans multiple processes, already carries a
    /// [`FeedbackDirectedProfile`], or already follows a profile-guided optimization lifecycle, or if input
    /// validation or program execution fails.
    pub fn execute_with_profiling(
        &self,
        session: &Session,
        inputs: Input::To<Array>,
    ) -> Result<(Output::To<Array>, Result<FeedbackDirectedProfile, Error>), Error>
    where
        Input: Parameterized<
                ArrayType,
                Family: ParameterizedFamily<Type>
                            + ParameterizedFamily<Constant>
                            + ParameterizedFamily<Array>
                            + ParameterizedFamily<Value>,
            >,
        Output: Parameterized<
                ArrayType,
                Family: ParameterizedFamily<Type>
                            + ParameterizedFamily<Constant>
                            + ParameterizedFamily<Array>
                            + ParameterizedFamily<Value>,
            >,
        Output::To<Array>:
            Parameterized<Array, Family = Output::Family, ParameterStructure = Output::ParameterStructure>,
    {
        self.validate_explicit_profile_capture(session)?;

        let flat_inputs = lift::<Input, Value>(inputs)?.into_parameters().collect::<Vec<_>>();
        self.function.validate_input_count(flat_inputs.len())?;
        for (expected, actual) in self.function.input_types().iter().zip(flat_inputs.iter().map(Typed::r#type)) {
            validate_input_type(
                <&ArrayType>::try_from(expected).map_err(ProgramError::from)?,
                <&ArrayType>::try_from(actual.as_ref()).map_err(ProgramError::from)?,
            )?;
        }

        let inputs = self
            .function
            .inputs_with_captures(flat_inputs)
            .into_iter()
            .map(ValueProjection::<ArrayType>::into_projected)
            .collect::<Result<Vec<_>, _>>()
            .map_err(ProgramError::from)?;

        let mut startup_error: Option<Error> = None;
        let (execution_result, profiler) = session.execute_program_with_profiler(
            self.function.compiled_program(),
            inputs,
            Some(|session: &Session| {
                let started = session
                    .client()
                    .profiler(&default_gpu_profile_options())
                    .and_then(|profiler| profiler.start().map(|()| profiler));
                match started {
                    Ok(profiler) => Some(profiler),
                    Err(error) => {
                        startup_error = Some(error.into());
                        None
                    }
                }
            }),
            || {},
        );

        let execution = match execution_result {
            Ok(execution) => execution,
            Err(error) => {
                // The error of the execution takes precedence over a profiler that fails to stop.
                if let Some(profiler) = profiler {
                    let _ = profiler.stop();
                }
                return Err(error);
            }
        };

        let flat_outputs = match execution.block_until_ready().map_err(Error::from).and_then(|flat_outputs| {
            for output in &flat_outputs {
                for shard in output.addressable_shards() {
                    if let Some(buffer) = shard.buffer() {
                        buffer.ready()?.r#await()?;
                    }
                }
            }
            Ok(flat_outputs)
        }) {
            Ok(flat_outputs) => flat_outputs,
            Err(error) => {
                // The error of the execution takes precedence over a profiler that fails to stop.
                if let Some(profiler) = profiler {
                    let _ = profiler.stop();
                }
                return Err(error);
            }
        };

        let profile_result = match profiler {
            Some(profiler) => {
                // A profiler that fails after the capture started reports a failed collection, so that
                // `PjrtError::Unavailable` only ever says that another profiler session kept this one from starting.
                let results = profiler.stop().and_then(|()| profiler.results()).map_err(|error| {
                    Error::Compilation(CompilationError::ProfileCollectionFailed {
                        reason: format!("the profiler could not return its trace: {error}"),
                    })
                });
                drop(profiler);
                results.and_then(|x_space| FeedbackDirectedProfile::from_x_space(&x_space))
            }
            None => Err(startup_error.unwrap_or_else(|| {
                Error::Compilation(CompilationError::ProfileCollectionFailed {
                    reason: "the profiler was not started, because an input of the execution had failed".to_string(),
                })
            })),
        };

        self.function.compiled_program().validate_output_types(flat_outputs.as_slice())?;

        let outputs = ProgramParameterValues::<Output, Value>::from_parameters(
            self.function.output_structure().clone(),
            flat_outputs.into_iter().map(Value::Array),
        )
        .map_err(ProgramError::from)?;

        Ok((project::<Output, Value>(outputs)?, profile_result))
    }

    /// Runs offline profile collection on this single-process unprofiled baseline function according to
    /// `options`, consuming at most one execution per item yielded by `inputs` and returning the aggregated
    /// [`FeedbackDirectedProfile`] tagged with `options.profile_version()`. This function first executes
    /// `options.warmup_executions()` synchronous warmups without profiling, then executes profiled runs via
    /// [`Self::execute_with_profiling`] until `options.profile_count()` non-empty profiles succeed, and aggregates
    /// them at `options.aggregation_percentile()`. A profiled run that finds another profiler session active (i.e.,
    /// [`PjrtError::Unavailable`]) is deferred without counting an attempt, up to eight times in a row.
    ///
    /// # Errors
    ///
    /// Returns an error if explicit profile capture admission fails, if `inputs` yields fewer items than needed to
    /// complete warmup and collect `options.profile_count()` profiles, if any execution fails, or if the attempt budget
    /// is exhausted before `options.profile_count()` profiles succeed.
    pub fn collect_feedback_directed_profile<I>(
        &self,
        session: &Session,
        options: ProfileGuidedOptimizationOptions,
        inputs: I,
    ) -> Result<FeedbackDirectedProfile, Error>
    where
        I: IntoIterator<Item = Input::To<Array>>,
        Input: Parameterized<
                ArrayType,
                Family: ParameterizedFamily<Type>
                            + ParameterizedFamily<Constant>
                            + ParameterizedFamily<Array>
                            + ParameterizedFamily<Value>,
            >,
        Output: Parameterized<
                ArrayType,
                Family: ParameterizedFamily<Type>
                            + ParameterizedFamily<Constant>
                            + ParameterizedFamily<Array>
                            + ParameterizedFamily<Value>,
            >,
        Output::To<Array>:
            Parameterized<Array, Family = Output::Family, ParameterStructure = Output::ParameterStructure>,
    {
        self.validate_explicit_profile_capture(session)?;

        let mut inputs = inputs.into_iter();
        for _ in 0..options.warmup_executions() {
            let Some(input) = inputs.next() else {
                return Err(ProgramError::InvalidArgument {
                    message: format!(
                        "`inputs` ended before completing {} warmup execution(s)",
                        options.warmup_executions(),
                    ),
                }
                .into());
            };
            let execution = self.execute_async(session, input)?;
            execution.block_until_ready()?;
        }

        let mut profiles = Vec::new();
        let mut attempts = 0usize;
        let mut consecutive_deferrals = 0usize;
        let mut last_error: Option<Error> = None;
        while profiles.len() < options.profile_count() && attempts < options.maximum_profile_attempts() {
            let Some(input) = inputs.next() else {
                return Err(ProgramError::InvalidArgument {
                    message: format!(
                        "`inputs` ended after collecting {} of {} required feedback-directed profile(s)",
                        profiles.len(),
                        options.profile_count(),
                    ),
                }
                .into());
            };

            let (_, profile_result) = self.execute_with_profiling(session, input)?;
            match profile_result {
                Ok(profile) => {
                    consecutive_deferrals = 0;
                    attempts += 1;
                    profiles.push(profile);
                }
                Err(error @ Error::Pjrt(PjrtError::Unavailable { .. }))
                    if consecutive_deferrals < MAXIMUM_CONSECUTIVE_PROFILE_DEFERRALS =>
                {
                    consecutive_deferrals += 1;
                    last_error = Some(error);
                }
                Err(error) => {
                    if !matches!(error, Error::Pjrt(PjrtError::Unavailable { .. })) {
                        consecutive_deferrals = 0;
                    }
                    attempts += 1;
                    last_error = Some(error);
                }
            }
        }

        if profiles.len() < options.profile_count() {
            let detail = last_error.map(|error| format!("; last error: {error}")).unwrap_or_default();
            return Err(Error::Compilation(CompilationError::ProfileCollectionFailed {
                reason: format!(
                    "collected {} successful profile(s), fewer than the required {} after exhausting {} attempt(s){}",
                    profiles.len(),
                    options.profile_count(),
                    attempts,
                    detail,
                ),
            }));
        }

        Ok(FeedbackDirectedProfile::aggregate(&profiles, options.aggregation_percentile())?
            .with_version(options.profile_version()))
    }

    /// Validates that this executable function and `session` satisfy single-process explicit profile capture
    /// preconditions before running or consuming any inputs.
    fn validate_explicit_profile_capture(&self, session: &Session) -> Result<(), Error> {
        validate_effect_dispatch()?;
        let program = self.function.compiled_program();
        if program.requires_stateful_call() {
            return Err(ExecutionError::StatefulInvocationRequired.into());
        }
        validate_unprofiled_baseline(session, program, true)
    }
}

impl<Input: Parameterized<ArrayType>, Output: Parameterized<ArrayType>> Clone for ExecutableFunction<Input, Output>
where
    Input::Family: ParameterizedFamily<Type> + ParameterizedFamily<Constant>,
    Output::Family: ParameterizedFamily<Type> + ParameterizedFamily<Constant>,
{
    #[inline]
    fn clone(&self) -> Self {
        Self { function: self.function.clone() }
    }
}

impl<Input: Parameterized<ArrayType>, Output: Parameterized<ArrayType>>
    From<CoreExecutableFunction<Session, ProgramParameters<Input>, ProgramParameters<Output>>>
    for ExecutableFunction<Input, Output>
where
    Input::Family: ParameterizedFamily<Type> + ParameterizedFamily<Constant>,
    Output::Family: ParameterizedFamily<Type> + ParameterizedFamily<Constant>,
{
    #[inline]
    fn from(function: CoreExecutableFunction<Session, ProgramParameters<Input>, ProgramParameters<Output>>) -> Self {
        Self { function }
    }
}

impl Session {
    /// Lowers and compiles a staged XLA function using the options that it retained when it was staged. When those
    /// options have a profile-guided optimization policy, executions of the returned function follow it.
    #[inline]
    pub fn compile_staged_function<Input, Output>(
        &self,
        staged: StagedFunction<Input, Output>,
    ) -> Result<CompiledFunction<Input, Output>, Error>
    where
        Input: Parameterized<ArrayType>,
        Input::Family: ParameterizedFamily<ArrayType> + ParameterizedFamily<Type> + ParameterizedFamily<Constant>,
        Output: Parameterized<ArrayType>,
        Output::Family: ParameterizedFamily<ArrayType> + ParameterizedFamily<Type> + ParameterizedFamily<Constant>,
    {
        let function = staged.function.lower(self)?.compile(self)?;
        Ok(CompiledFunction { function })
    }

    /// Replaces an executable program while preserving and validating its ownership and complete invocation contract.
    #[inline]
    pub(super) fn replace_executable_program<Input, Output>(
        &self,
        executable: &ExecutableFunction<Input, Output>,
        program: Arc<CompiledProgram>,
    ) -> Result<ExecutableFunction<Input, Output>, Error>
    where
        Input: Parameterized<ArrayType>,
        Input::Family: ParameterizedFamily<Type> + ParameterizedFamily<Constant>,
        Output: Parameterized<ArrayType>,
        Output::Family: ParameterizedFamily<Type> + ParameterizedFamily<Constant>,
    {
        self.validate_program_replacement(executable.function.compiled_program(), &program)?;
        Ok(ExecutableFunction { function: executable.function.with_compiled_program(program) })
    }

    /// Validates that `replacement` can execute in place of `current`, which requires that this session owns both
    /// programs and that `replacement` preserves the complete invocation contract and the output layouts of `current`.
    pub(super) fn validate_program_replacement(
        &self,
        current: &CompiledProgram,
        replacement: &CompiledProgram,
    ) -> Result<(), Error> {
        self.validate_program_owner(current)?;
        self.validate_program_owner(replacement)?;
        current.invocation().validate_replacement(replacement.invocation())?;

        if current
            .logical_output_types()
            .iter()
            .zip(replacement.logical_output_types())
            .any(|(current, new)| current.layout() != new.layout())
        {
            return Err(CompilationError::IncompatibleExecutable {
                reason: "replacement executable has incompatible output layouts".to_string(),
            }
            .into());
        }

        Ok(())
    }
}

/// Compiled XLA function for one explicit abstract signature. Returned by [`compile`], [`Self::compile`], and
/// [`Session::compile_staged_function`]. This function holds the cached [`CompiledProgram`], which a PJRT executable
/// backs, together with the [`StagedFunction`] it was compiled from, whose input and output type metadata marshals a
/// [`Parameterized`] tree of [`Array`]s into the executable and reassembles the outputs into the expected output
/// structure. [`Self::executable`] extracts the [`ExecutableFunction`] that retains only runtime state and executes
/// this signature directly.
///
/// The retained staged function also keeps the source [`Program`](ryft_core::Program) that was compiled, which makes
/// this handle transformable. [`Self::call`] calls the function in any context as a `call` boundary that carries this
/// source, so it composes with enclosing transforms and compilations. [`Self::batch`], [`Self::gradient`], and
/// [`Self::jvp`] compile transformed functions around such a call, and [`Self::source_program`] exposes the source
/// for program transforms and diagnostics (e.g., printed IR, instruction counts, and graph rendering).
pub struct CompiledFunction<Input: Parameterized<ArrayType>, Output: Parameterized<ArrayType>>
where
    Input::Family: ParameterizedFamily<ArrayType> + ParameterizedFamily<Type> + ParameterizedFamily<Constant>,
    Output::Family: ParameterizedFamily<ArrayType> + ParameterizedFamily<Type> + ParameterizedFamily<Constant>,
{
    /// Backend-neutral compiled function backed by an XLA executable. Retains the staged source function,
    /// captured runtime buffers, output structure, and compilation options through its lowered metadata.
    function: CoreCompiledFunction<Session, ProgramParameters<Input>, ProgramParameters<Output>>,
}

impl<Input: Parameterized<ArrayType>, Output: Parameterized<ArrayType>> CompiledFunction<Input, Output>
where
    Input::Family: ParameterizedFamily<ArrayType> + ParameterizedFamily<Type> + ParameterizedFamily<Constant>,
    Output::Family: ParameterizedFamily<ArrayType> + ParameterizedFamily<Type> + ParameterizedFamily<Constant>,
{
    /// Stages `function` through [`StagedFunction::stage`] and compiles the result against `session`. This is the
    /// general constructor, whose `function` is fallible and receives the symbolic capture constants, the capture
    /// tracers, and the structured input tracers, in that order. Use [`compile`] for an infallible function without
    /// captures.
    ///
    /// Captures are compiled as hidden executable inputs and are supplied from the returned function at execution
    /// time, so callers of the compiled function still pass only `Input` inputs.
    ///
    /// # Parameters
    ///
    ///   - `function`: Fallible closure to trace.
    ///   - `captures`: Runtime arrays to register in the capture table of the source program.
    ///   - `input_types`: Structured abstract input signature, to which the input sharding overrides
    ///     of `options` apply.
    ///   - `session`: Session that lowers and compiles the staged program.
    ///   - `options`: Options retained for lowering and compilation.
    #[inline]
    pub fn compile<F>(
        function: F,
        captures: Vec<Array>,
        input_types: Input,
        session: &Session,
        options: CompilationOptions,
    ) -> Result<Self, Error>
    where
        F: FnOnce(
            Vec<Constant>,
            Vec<ArrayCompilationTracer>,
            Input::To<ArrayCompilationTracer>,
        ) -> Result<Output::To<ArrayCompilationTracer>, Error>,
        Input::Family: ParameterizedFamily<ArrayCompilationTracer> + ParameterizedFamily<CompilationTracer<Session>>,
        Input::ParameterStructure: Hash,
        Output::Family: ParameterizedFamily<ArrayCompilationTracer> + ParameterizedFamily<CompilationTracer<Session>>,
        Output::To<ArrayCompilationTracer>:
            Parameterized<ArrayCompilationTracer, To<ArrayType> = Output, To<Constant> = Output::To<Constant>>,
        ProgramParameterValues<Output, CompilationTracer<Session>>: Parameterized<
                CompilationTracer<Session>,
                To<Type> = ProgramParameters<Output>,
                To<Constant> = ProgramConstants<Output>,
            >,
    {
        session.compile_staged_function(StagedFunction::stage(function, captures, input_types, options)?)
    }

    /// Returns the device mesh recorded in the compiled program's [invocation metadata](CompiledProgram::invocation).
    #[inline]
    pub fn mesh(&self) -> &DeviceMesh {
        self.function.program().invocation().mesh()
    }

    /// Returns the effective types of the flat public inputs, in argument order. Delegates to
    /// [`CompiledProgram::input_types`].
    #[inline]
    pub fn input_types(&self) -> &[ArrayType] {
        self.function.program().input_types()
    }

    /// Returns the effective types of the flat public outputs, in result order. Delegates to
    /// [`CompiledProgram::output_types`].
    #[inline]
    pub fn output_types(&self) -> &[ArrayType] {
        self.function.program().output_types()
    }

    /// Returns the parameter structure of the inputs of this function.
    #[inline]
    pub fn input_structure(&self) -> &Input::ParameterStructure {
        self.function.staged().input_structure()
    }

    /// Returns the parameter structure of the outputs of this function.
    #[inline]
    pub fn output_structure(&self) -> &Output::ParameterStructure {
        self.function.staged().output_structure()
    }

    /// Returns the sharding with which the executable receives each flat public input, or [`None`] for an input that
    /// it never reads. Delegates to [`CompiledProgram::input_shardings`].
    #[inline]
    pub fn input_shardings(&self) -> Vec<Option<Sharding>> {
        self.function.program().input_shardings()
    }

    /// Returns the placement of each flat public output over all mesh axes. Delegates to
    /// [`CompiledProgram::output_shardings`]. For a function that follows a profile-guided optimization lifecycle,
    /// these are the ones of its baseline executable. The optimized executable can place an output that lowering left
    /// open over auto mesh axes differently, which the output arrays of an execution report.
    #[inline]
    pub fn output_shardings(&self) -> &[Sharding] {
        self.function.program().output_shardings()
    }

    /// Returns a snapshot of the [`ProfileGuidedOptimizationPhase`] and of the
    /// [`ProfileGuidedOptimizationStatistics`] of the lifecycle with which this function optimizes itself with
    /// profiles of its own executions, or [`None`] when it follows none. A function follows a lifecycle when its
    /// compilation options have a policy (i.e., set using [`CompilationOptions::with_profile_guided_optimization`]).
    /// Handles that share the profiling state of one program, or the agreement of its processes, report the phase
    /// and the statistics of that shared state.
    #[inline]
    pub fn profile_guided_optimization(
        &self,
    ) -> Option<(ProfileGuidedOptimizationPhase, ProfileGuidedOptimizationStatistics)> {
        let guidance = self.function.program().profile_guidance()?;
        Some((guidance.phase(), guidance.statistics()))
    }

    /// Returns, for each flat public input, whether lowering ignored its requested donation, or an empty slice when no
    /// input was donated. Delegates to
    /// [`LoweredProgram::unusable_donations`](crate::compilation::LoweredProgram::unusable_donations).
    #[inline]
    pub fn unusable_donations(&self) -> &[bool] {
        self.function.lowered().lowered_program().unusable_donations()
    }

    /// Returns the flat source [`Program`](ryft_core::Program) that produced the compiled artifact. Use it for
    /// program transforms (e.g., transposition or partial evaluation of the program itself) and for diagnostics such
    /// as printed IR, instruction counts, and graph rendering. Transforms of values instead call this function through
    /// [`Self::call`].
    #[inline]
    pub fn source_program(&self) -> &ClosedProgram<Value, Constant, Operation, Vec<Constant>, Vec<Constant>> {
        self.function.source_program()
    }

    /// Returns the staged function this executable was compiled from.
    #[inline]
    pub fn staged(&self) -> StagedFunction<Input, Output> {
        self.function.staged().clone().into()
    }

    /// Returns a handle that retains only runtime state and omits staged and lowered transform metadata.
    #[inline]
    pub fn executable(&self) -> ExecutableFunction<Input, Output> {
        ExecutableFunction { function: self.function.executable().clone() }
    }

    /// Consumes this transformable handle and returns its executable, which retains only runtime state.
    #[inline]
    pub fn into_executable(self) -> ExecutableFunction<Input, Output> {
        ExecutableFunction { function: self.function.into_executable() }
    }

    /// Returns an [`ExecutableFunction`] that profiles a bounded number of synchronous executions of this function as
    /// `options` specify and then recompiles its lowering once with the aggregated profile, using `session` for
    /// compilation caches and replacement validation while dispatching each call through the invoking session. Like
    /// [`Self::executable`], the returned handle retains only runtime state. When the mesh of this function includes
    /// devices of several processes, these processes agree on one profile and on the call at which they all switch to
    /// the optimized executable through the exchange of the distributed runtime of `session` (i.e., the one returned by
    /// [`DistributedRuntime::new_compilation_artifact_exchange`](crate::DistributedRuntime::new_compilation_artifact_exchange))
    /// or, for a session without a runtime, through the exchange of its compilation cache (i.e., the one returned by
    /// [`CompilationCache::shared_artifact_exchange`](ryft_core::CompilationCache::shared_artifact_exchange)).
    /// A function whose compilation options already have a policy follows such a lifecycle on its own,
    /// so this function is for one that was compiled without a policy.
    ///
    /// # Errors
    ///
    /// Returns an error when the client of `session` does not own the executable of this function, when this function
    /// was compiled with a feedback-directed profile or already follows a lifecycle, when the platform of `session` is
    /// neither CUDA nor ROCm, when the client has no profiler extension, when the mesh of this function includes
    /// devices of several processes but `session` has neither a distributed runtime nor a multi-process artifact
    /// exchange in its compilation cache, when an active multi-process agreement for the same program has
    /// conflicting options, or when the persistent key of the profile cannot be computed.
    pub fn profile_guided(
        &self,
        session: &Session,
        options: ProfileGuidedOptimizationOptions,
    ) -> Result<ExecutableFunction<Input, Output>, Error> {
        validate_unprofiled_baseline(session, self.function.program(), false)?;
        let lowered_program = self.function.lowered().lowered_program();
        let baseline = Arc::new(self.function.program().clone());
        let guidance =
            ProfileGuidedProgram::new(session.clone(), Arc::clone(&baseline), lowered_program.clone(), options)?;
        let guided = Arc::new(baseline.as_ref().clone().with_profile_guidance(guidance));
        session.replace_executable_program(&self.executable(), guided)
    }

    /// Calls this compiled function as a `call` operation in the array IR context recovered from `inputs`, exactly
    /// as [`StagedFunction::call`] calls its retained staged function. Under a [`Session`], the call executes through
    /// eager dispatch rather than through the retained executable, so use [`ExecutableFunction::execute`] to run that
    /// executable directly on concrete arrays. Refer to the documentation of [`StagedFunction::call`] for more
    /// information.
    #[inline]
    pub fn call<L, C, Path>(&self, inputs: Input::To<L>) -> Result<Output::To<L>, ProgramError>
    where
        L: CoreValue<Type = ArrayType, Domain = ProjectedContext<C, ArrayType>>,
        C: Context<Type = Type, Constant = Constant, Operation = Operation>
            + ContextProjection<ArrayType>
            + ImportingContext<Session, Path>,
        C::Value: ValueProjection<ArrayType, Projected = L> + Reshard + ConstrainSharding,
        Input::Family: ParameterizedFamily<C::Value> + ParameterizedFamily<L>,
        Output::Family: ParameterizedFamily<C::Value> + ParameterizedFamily<L>,
    {
        let context = inputs
            .parameters()
            .next()
            .ok_or(ProgramError::InvalidInputCount { expected: 1, actual: 0 })?
            .domain();
        self.call_in_context(context.parent(), inputs)
    }

    /// Calls this compiled function like [`Self::call`] in the provided array IR `context`. Refer to the documentation
    /// of [`StagedFunction::call_in_context`] for more information.
    #[inline]
    pub fn call_in_context<C, Path>(
        &self,
        context: &C,
        inputs: Input::To<<C::Value as ValueProjection<ArrayType>>::Projected>,
    ) -> Result<Output::To<<C::Value as ValueProjection<ArrayType>>::Projected>, ProgramError>
    where
        C: Context<Type = Type, Constant = Constant, Operation = Operation> + ImportingContext<Session, Path>,
        C::Value: ValueProjection<ArrayType, Projected: Parameter> + Reshard + ConstrainSharding,
        Input::Family:
            ParameterizedFamily<C::Value> + ParameterizedFamily<<C::Value as ValueProjection<ArrayType>>::Projected>,
        Output::Family:
            ParameterizedFamily<C::Value> + ParameterizedFamily<<C::Value as ValueProjection<ArrayType>>::Projected>,
    {
        let inputs = lift::<Input, C::Value>(inputs)?;
        project::<Output, C::Value>(self.function.call_in_context(context, inputs)?)
    }

    /// Executes this single-process unprofiled baseline function synchronously under PJRT's profiler.
    /// Refer to [`ExecutableFunction::execute_with_profiling`] for more information.
    #[inline]
    pub fn execute_with_profiling(
        &self,
        session: &Session,
        inputs: Input::To<Array>,
    ) -> Result<(Output::To<Array>, Result<FeedbackDirectedProfile, Error>), Error>
    where
        Input: Parameterized<
                ArrayType,
                Family: ParameterizedFamily<Type>
                            + ParameterizedFamily<Constant>
                            + ParameterizedFamily<Array>
                            + ParameterizedFamily<Value>,
            >,
        Output: Parameterized<
                ArrayType,
                Family: ParameterizedFamily<Type>
                            + ParameterizedFamily<Constant>
                            + ParameterizedFamily<Array>
                            + ParameterizedFamily<Value>,
            >,
        Output::To<Array>:
            Parameterized<Array, Family = Output::Family, ParameterStructure = Output::ParameterStructure>,
    {
        self.executable().execute_with_profiling(session, inputs)
    }

    /// Runs offline profile collection on this single-process unprofiled baseline function according to `options`.
    /// Refer to [`ExecutableFunction::collect_feedback_directed_profile`] for more information.
    #[inline]
    pub fn collect_feedback_directed_profile<I>(
        &self,
        session: &Session,
        options: ProfileGuidedOptimizationOptions,
        inputs: I,
    ) -> Result<FeedbackDirectedProfile, Error>
    where
        I: IntoIterator<Item = Input::To<Array>>,
        Input: Parameterized<
                ArrayType,
                Family: ParameterizedFamily<Type>
                            + ParameterizedFamily<Constant>
                            + ParameterizedFamily<Array>
                            + ParameterizedFamily<Value>,
            >,
        Output: Parameterized<
                ArrayType,
                Family: ParameterizedFamily<Type>
                            + ParameterizedFamily<Constant>
                            + ParameterizedFamily<Array>
                            + ParameterizedFamily<Value>,
            >,
        Output::To<Array>:
            Parameterized<Array, Family = Output::Family, ParameterStructure = Output::ParameterStructure>,
    {
        self.executable().collect_feedback_directed_profile(session, options, inputs)
    }

    /// Returns the [`CompilationOptions`] with which functions derived from this one (e.g., its gradient) are compiled.
    /// They keep the options that select how programs lower and compile (i.e., the mesh, the PJRT compilation option
    /// overrides, the kernel compiler binding, the ragged dot lowering strategy, and whether unused inputs are kept)
    /// and drop the ones that describe this function's own executable (i.e., its PJRT compilation options template,
    /// donation flags, input extent bucketing, and feedback-directed profile), which do not apply to a derived
    /// function. `input_shardings` and `output_shardings` are the sharding overrides of the inputs and outputs of the
    /// derived function, which carries the overrides of this function for the inputs and outputs that it shares with
    /// it, so that its executable receives each such input where an execution of this function does, rather than
    /// gathering it at its entry to split it again at the call of this function. A derived function also keeps the
    /// profile-guided optimization policy of this function, with which it follows a lifecycle of its own, because the
    /// policy says how a function optimizes itself and not what the profiles of this function are.
    fn derived_options(
        &self,
        input_shardings: Option<Vec<Sharding>>,
        output_shardings: Option<Vec<Sharding>>,
    ) -> CompilationOptions {
        let options = self.function.staged().options();
        let derived = CompilationOptions::new(self.mesh().clone())
            .with_keep_unused(options.keep_unused())
            .with_session_compilation_options(options.session_compilation_options().without_pjrt_compilation_options());
        let derived = match options.profile_guided_optimization() {
            Some(policy) => derived.with_profile_guided_optimization(policy),
            None => derived,
        };
        let derived = match input_shardings {
            Some(shardings) => derived.with_input_shardings(shardings),
            None => derived,
        };
        match output_shardings {
            Some(shardings) => derived.with_output_shardings(shardings),
            None => derived,
        }
    }

    /// Returns the sharding overrides of the inputs and of the outputs of this function, each repeated `count` times,
    /// for a derived function whose inputs and outputs are `count` copies of those of this function with the same
    /// shapes (e.g., `count = 1` for the inputs of its gradient, and `count = 2` for the primals and tangents of its
    /// Jacobian-Vector Product, or JVP).
    fn repeated_boundary_shardings(&self, count: usize) -> (Option<Vec<Sharding>>, Option<Vec<Sharding>>) {
        let options = self.function.staged().options();
        let repeated =
            |shardings: &[Sharding]| shardings.iter().cycle().take(shardings.len() * count).cloned().collect();
        (options.input_shardings().map(repeated), options.output_shardings().map(repeated))
    }

    /// Returns the input signature used to trace a derived function. At least one array leaf is required to select
    /// the parent transform context.
    fn input_signature(&self) -> Result<Input, Error> {
        let staged = self.function.staged();
        if staged.input_types().is_empty() {
            return Err(ProgramError::InvalidInputCount { expected: 1, actual: 0 }.into());
        }
        let input_types = staged
            .input_types()
            .iter()
            .map(|r#type| <&ArrayType>::try_from(r#type).cloned().map_err(ProgramError::from))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Input::from_parameters(staged.input_structure().clone(), input_types).map_err(ProgramError::from)?)
    }
}

impl<Input: Clone + Parameterized<ArrayType, To<ArrayType> = Input>, Output: Parameterized<ArrayType>>
    CompiledFunction<Input, Output>
where
    Input::Family: ParameterizedFamily<ArrayType, To = Input>
        + ParameterizedFamily<Type>
        + ParameterizedFamily<Constant>
        + ParameterizedFamily<CompilationTracer<Session>>,
    Input::ParameterStructure: Hash,
    Output::Family: ParameterizedFamily<ArrayType>
        + ParameterizedFamily<Type>
        + ParameterizedFamily<Constant>
        + ParameterizedFamily<CompilationTracer<Session>>,
{
    /// Compiles the forward mode Jacobian-Vector Product (JVP) of this function. It takes `(primals, tangents)` and
    /// returns `(primal_outputs, tangent_outputs)`, as in JAX's `jax.jvp`. Each tangent leaf has the tangent type of
    /// the corresponding primal.
    ///
    /// The derived function applies [`differentiate_in_parent_at`] to [`Self::call`]. The call retains the staged
    /// program and imports its captures into the new trace. Both the primal and tangent boundaries inherit the
    /// corresponding sharding overrides of this function.
    ///
    /// Each invocation stages and lowers a JVP. Keep the returned function to execute it on new values. Repeated
    /// invocations share the source program's transform cache and the session's compilation cache.
    ///
    /// # Errors
    ///
    /// Returns an error if there are no input leaves or if deriving or compiling the JVP fails.
    pub fn jvp(&self, session: &Session) -> Result<CompiledFunction<(Input, Input), (Output, Output)>, Error>
    where
        Input::Family: ParameterizedFamily<ArrayCompilationTracer, To = Input::To<ArrayCompilationTracer>>
            + ParameterizedFamily<CompilationDifferentiationTracer>
            + ParameterizedFamily<ArrayCompilationDifferentiationTracer>,
        Input::To<ArrayCompilationTracer>: Parameterized<
                ArrayCompilationTracer,
                To<ArrayCompilationDifferentiationTracer> = Input::To<ArrayCompilationDifferentiationTracer>,
            >,
        Output::Family: ParameterizedFamily<ArrayCompilationTracer, To = Output::To<ArrayCompilationTracer>>
            + ParameterizedFamily<CompilationDifferentiationTracer>
            + ParameterizedFamily<ArrayCompilationDifferentiationTracer>,
        Output::To<ArrayCompilationDifferentiationTracer>: Parameterized<
                ArrayCompilationDifferentiationTracer,
                To<ArrayCompilationTracer> = Output::To<ArrayCompilationTracer>,
            >,
        Output::To<ArrayCompilationTracer>:
            Parameterized<ArrayCompilationTracer, To<ArrayType> = Output, To<Constant> = Output::To<Constant>>,
        ProgramParameterValues<Output, CompilationTracer<Session>>: Parameterized<
                CompilationTracer<Session>,
                To<Type> = ProgramParameters<Output>,
                To<Constant> = ProgramConstants<Output>,
            >,
    {
        let input_signature = self.input_signature()?;
        let tangent_signature = input_signature.clone().try_map_parameters(|r#type| r#type.tangent())?;
        let (input_shardings, output_shardings) = self.repeated_boundary_shardings(2);
        CompiledFunction::<(Input, Input), (Output, Output)>::compile(
            |_, _, (primals, tangents)| {
                Ok(differentiate_in_parent_at(primals).jvp(tangents, |inputs| self.call(inputs))?)
            },
            Vec::new(),
            (input_signature, tangent_signature),
            session,
            self.derived_options(input_shardings, output_shardings),
        )
    }
}

impl<Input: Parameterized<ArrayType, To<ArrayType> = Input>> CompiledFunction<Input, ArrayType>
where
    Input::Family: ParameterizedFamily<ArrayType, To = Input>
        + ParameterizedFamily<Type>
        + ParameterizedFamily<Constant>
        + ParameterizedFamily<CompilationTracer<Session>>,
    Input::ParameterStructure: Hash,
{
    /// Compiles the reverse mode gradient of this function with respect to all its input leaves. The function must
    /// return one real, differentiable rank-0 array. The gradient has the same tree structure as the inputs.
    ///
    /// The derived function applies [`differentiate_in_parent_at`] to [`Self::call`], so differentiation uses the
    /// retained staged program and imports its captures into the new trace. Its inputs retain this function's input
    /// sharding overrides. The scalar output's sharding override applies to the original call inside the gradient.
    ///
    /// Each invocation stages and lowers a gradient. Keep the returned function to execute it on new inputs, with
    /// residuals computed at execution time. Repeated invocations share the source program's transform cache and the
    /// session's compilation cache.
    ///
    /// # Errors
    ///
    /// Returns an error if there are no input leaves, the output cannot seed a real scalar gradient, or deriving or
    /// compiling the gradient fails.
    pub fn gradient(&self, session: &Session) -> Result<CompiledFunction<Input, Input>, Error>
    where
        Input::Family: ParameterizedFamily<ArrayCompilationTracer>
            + ParameterizedFamily<CompilationLinearizationTracer>
            + ParameterizedFamily<ArrayCompilationLinearizationTracer>,
        Input::To<ArrayCompilationTracer>: Parameterized<
                ArrayCompilationTracer,
                To<ArrayCompilationTracer> = Input::To<ArrayCompilationTracer>,
                To<ArrayCompilationLinearizationTracer> = Input::To<ArrayCompilationLinearizationTracer>,
                To<ArrayType> = Input,
                To<Constant> = Input::To<Constant>,
            >,
        ProgramParameterValues<Input, CompilationTracer<Session>>: Parameterized<
                CompilationTracer<Session>,
                To<Type> = ProgramParameters<Input>,
                To<Constant> = ProgramConstants<Input>,
            >,
    {
        CompiledFunction::<Input, Input>::compile(
            |_, _, primals| Ok(differentiate_in_parent_at(primals).gradient(|inputs| self.call(inputs))?),
            Vec::new(),
            self.input_signature()?,
            session,
            self.derived_options(self.repeated_boundary_shardings(1).0, None),
        )
    }
}

impl<Input: Parameterized<ArrayType, To<ArrayType> = Input>, Output: Parameterized<ArrayType>>
    CompiledFunction<Input, Output>
where
    Input::Family: ParameterizedFamily<ArrayType, To = Input>
        + ParameterizedFamily<Type>
        + ParameterizedFamily<Constant>
        + ParameterizedFamily<BatchAxis>
        + ParameterizedFamily<ArrayCompilationTracer>
        + ParameterizedFamily<CompilationTracer<Session>>
        + ParameterizedFamily<CompilationBatchingTracer>
        + ParameterizedFamily<ArrayCompilationBatchingTracer>,
    Input::To<ArrayCompilationTracer>: Parameterized<
            ArrayCompilationTracer,
            To<ArrayCompilationBatchingTracer> = Input::To<ArrayCompilationBatchingTracer>,
        >,
    Input::ParameterStructure: Hash,
    Output::Family: ParameterizedFamily<ArrayType>
        + ParameterizedFamily<Type>
        + ParameterizedFamily<Constant>
        + ParameterizedFamily<BatchAxis>
        + ParameterizedFamily<ArrayCompilationTracer>
        + ParameterizedFamily<CompilationTracer<Session>>
        + ParameterizedFamily<CompilationBatchingTracer>
        + ParameterizedFamily<ArrayCompilationBatchingTracer>,
    Output::To<ArrayCompilationTracer>:
        Parameterized<ArrayCompilationTracer, To<ArrayType> = Output, To<Constant> = Output::To<Constant>>,
    Output::To<ArrayCompilationBatchingTracer>:
        Parameterized<ArrayCompilationBatchingTracer, To<ArrayCompilationTracer> = Output::To<ArrayCompilationTracer>>,
    ProgramParameterValues<Output, CompilationTracer<Session>>: Parameterized<
            CompilationTracer<Session>,
            To<Type> = ProgramParameters<Output>,
            To<Constant> = ProgramConstants<Output>,
        >,
{
    /// Compiles a function that applies `self` over a batch with the static extent of `batch_axis`. The derived
    /// function uses [`batch_in_parent`] to batch [`Self::call`] in the enclosing array IR trace. Its captures are
    /// shared across batch items, and the compiled result composes with further transforms.
    ///
    /// The input and output axis specifications broadcast over their respective parameter structures. Each mapped
    /// input gains a batch axis at its specified position. A replicated input keeps its type, and the explicit extent
    /// also drives batches whose inputs are all replicated. The batch axis name is visible to collectives and
    /// [`AxisIndex`](ryft_core::AxisIndex) inside the call.
    ///
    /// Input and output sharding overrides apply per item. The new axis of a mapped leaf uses the placement in
    /// `batch_axis`, which defaults to replication. For example, `ShardingDimension::sharded(["data"])` splits the
    /// batch across an explicit `data` mesh axis. Array types cannot record splits along automatic mesh axes, so such
    /// a request can leave the batch axis replicated or fail when batching a per-item sharding override. To supply a
    /// runtime extent, call [`batch_in_parent`] directly inside a function staged with an explicit extent input.
    ///
    /// # Errors
    ///
    /// Returns an error when `batch_axis` has no extent, when this function has no inputs, when the batch axes do not
    /// fit the input or output structures, or when batching or compiling the function fails.
    pub fn batch<InputBatchAxes: Parameterized<BatchAxis>, OutputBatchAxes: Parameterized<BatchAxis>>(
        &self,
        session: &Session,
        input_batch_axes: InputBatchAxes,
        output_batch_axes: OutputBatchAxes,
        batch_axis: BatchAxisSpecification<usize>,
    ) -> Result<CompiledFunction<Input, Output>, Error> {
        let extent = *batch_axis.extent().ok_or_else(|| ProgramError::InvalidArgument {
            message: "compiled function batching requires an explicit static batch extent".to_string(),
        })?;

        let input_axes = input_batch_axes
            .broadcast_to_parameter_structure::<Input::To<BatchAxis>>(self.input_structure().clone())
            .map_err(ProgramError::from)?
            .into_parameters()
            .collect::<Vec<_>>();
        let output_axes = output_batch_axes
            .broadcast_to_parameter_structure::<Output::To<BatchAxis>>(self.output_structure().clone())
            .map_err(ProgramError::from)?
            .into_parameters()
            .collect::<Vec<_>>();

        // Insert the batch axis into the type of every mapped input leaf with the requested placement, normalizing it
        // against the batched rank as `batch` does for its inputs. The requested placement is first validated against
        // the placement with which this function receives the item, whatever the item type records, so that a request
        // that no placement can satisfy (e.g., one that names a mesh axis that the mesh of this function lacks, or one
        // that the placement of the item already uses) is rejected with the error of `Sharding::batched`, as it is for
        // an item type that records a sharding. An item type that records no sharding is then refined by that
        // placement, as the batching rule of a call of this function refines it, so that the batch axis keeps its
        // placement. A valid placement that no type can record (i.e., along an auto mesh axis) leaves the item type
        // as it is.
        let options = self.function.staged().options();
        let batch_sharding = batch_axis.sharding().cloned().unwrap_or_else(ShardingDimension::replicated);
        let mesh = options.mesh().logical_mesh();
        let batched_input_types = self
            .input_signature()?
            .into_parameters()
            .zip(&input_axes)
            .map(|(r#type, input_axis)| match input_axis.axis() {
                None => Ok(r#type),
                Some(axis) => {
                    let position = axis.normalize(r#type.rank() + 1).map_err(ProgramError::from)?;
                    let dimension = Dimension::Static(extent);
                    let refined = match batch_axis.sharding() {
                        Some(_) => {
                            let boundary = CallOperation::declared_input_sharding(&r#type, mesh);
                            match boundary.batched(position, batch_sharding.clone())?.references_auto_axis() {
                                true => None,
                                false => CallOperation::boundary_input_type(&r#type, &boundary),
                            }
                        }
                        None => None,
                    };
                    Ok(refined.as_ref().unwrap_or(&r#type).batched(position, dimension, batch_sharding.clone())?)
                }
            })
            .collect::<Result<Vec<_>, BatchingError>>()
            .map_err(ProgramError::from)?;
        let batched_input_types =
            Input::from_parameters(self.input_structure().clone(), batched_input_types).map_err(ProgramError::from)?;

        // The sharding overrides of this function apply to each batch item, as an explicit placement does under
        // batching, and the batch dimension of a mapped input or output takes the placement of the batch axis.
        let batched = |shardings: Option<&[Sharding]>, axes: &[BatchAxis]| {
            shardings
                .map(|shardings| {
                    shardings
                        .iter()
                        .zip(axes)
                        .map(|(sharding, axis)| match axis.axis() {
                            None => Ok(sharding.clone()),
                            Some(axis) => {
                                let position =
                                    axis.normalize(sharding.dimensions().len() + 1).map_err(ProgramError::from)?;
                                let mut dimensions = sharding.dimensions().to_vec();
                                dimensions.insert(position, batch_sharding.clone());
                                Ok(sharding.with_dimensions(dimensions)?)
                            }
                        })
                        .collect::<Result<Vec<_>, Error>>()
                })
                .transpose()
        };

        let input_shardings = batched(options.input_shardings(), &input_axes)?;
        let output_shardings = batched(options.output_shardings(), &output_axes)?;

        CompiledFunction::<Input, Output>::compile(
            move |_, _, inputs| {
                let context = inputs
                    .parameters()
                    .next()
                    .ok_or(ProgramError::InvalidInputCount { expected: 1, actual: 0 })?
                    .domain();
                let extent = context.parent().lift(Constant::Dimension(DimensionValue::constant(extent)?))?;
                let mut specification = batch_axis.name().map(BatchAxisSpecification::named).unwrap_or_default();
                if let Some(sharding) = batch_axis.sharding() {
                    specification = specification.with_sharding(sharding.clone());
                }
                Ok(batch_in_parent(
                    |inputs| self.call(inputs),
                    inputs,
                    input_batch_axes,
                    output_batch_axes,
                    specification.with_extent(extent),
                )?)
            },
            Vec::new(),
            batched_input_types,
            session,
            self.derived_options(input_shardings, output_shardings),
        )
    }
}

impl<Input: Parameterized<ArrayType>, Output: Parameterized<ArrayType>> Clone for CompiledFunction<Input, Output>
where
    Input::Family: ParameterizedFamily<ArrayType> + ParameterizedFamily<Type> + ParameterizedFamily<Constant>,
    Output::Family: ParameterizedFamily<ArrayType> + ParameterizedFamily<Type> + ParameterizedFamily<Constant>,
{
    #[inline]
    fn clone(&self) -> Self {
        Self { function: self.function.clone() }
    }
}

/// Traces `function` against `input_types` and returns the abstract output type tree, without lowering or compiling.
pub fn infer_output_types<Input: Parameterized<ArrayType>, Output: Parameterized<ArrayType>, F>(
    function: F,
    input_types: Input,
) -> Result<Output, Error>
where
    Input::Family: ParameterizedFamily<ArrayType>
        + ParameterizedFamily<Type>
        + ParameterizedFamily<Constant>
        + ParameterizedFamily<ArrayCompilationTracer>
        + ParameterizedFamily<CompilationTracer<Session>>,
    Output::Family: ParameterizedFamily<ArrayType>
        + ParameterizedFamily<Type>
        + ParameterizedFamily<Constant>
        + ParameterizedFamily<ArrayCompilationTracer>
        + ParameterizedFamily<CompilationTracer<Session>>,
    Output::To<ArrayCompilationTracer>: Parameterized<ArrayCompilationTracer, To<ArrayType> = Output>,
    F: FnOnce(Input::To<ArrayCompilationTracer>) -> Output::To<ArrayCompilationTracer>,
{
    let input_structure = input_types.parameter_structure();
    let input_types =
        ProgramParameters::<Input>::from_parameters(input_structure, input_types.into_parameters().map(Type::from))?;
    let output_types = DomainTracingContext::<Session, Value>::infer_output_type(
        |tracers| {
            let input_structure = tracers.parameter_structure();
            let input_parameters = tracers
                .into_parameters()
                .map(|value| ValueProjection::<ArrayType>::into_projected(value).map_err(ProgramError::from))
                .collect::<Result<Vec<_>, _>>()?;
            let tracers = Input::To::<ArrayCompilationTracer>::from_parameters(input_structure, input_parameters)?;
            let outputs = function(tracers);
            let output_structure = outputs.parameter_structure();
            ProgramParameterValues::<Output, CompilationTracer<Session>>::from_parameters(
                output_structure,
                outputs.into_parameters().map(ProjectedValue::into_value),
            )
            .map_err(ProgramError::from)
        },
        input_types,
    )?;
    let output_structure = output_types.parameter_structure();
    let output_parameters = output_types
        .into_parameters()
        .map(|r#type| <&ArrayType>::try_from(&r#type).cloned().map_err(ProgramError::from))
        .collect::<Result<Vec<_>, _>>()?;
    Output::from_parameters(output_structure, output_parameters).map_err(Error::from)
}

/// Traces `function` into a staged program and returns a [`StagedFunction`] handle, without compiling a PJRT
/// executable. This is the counterpart of [`compile`] that only stages. Use it for functions that are composed into
/// larger programs or transforms through [`StagedFunction::call`] rather than executed directly, so that no executable
/// is built for them. Compile the staged handle later with [`Session::compile_staged_function`] when direct execution
/// is needed. `options` are applied to the abstract input signature before tracing and retained for subsequent lowering
/// and compilation. Use [`StagedFunction::stage`] when the function is fallible or has explicit captures.
#[inline]
pub fn stage<Input: Parameterized<ArrayType>, Output: Parameterized<ArrayType>, F>(
    function: F,
    input_types: Input,
    options: CompilationOptions,
) -> Result<StagedFunction<Input, Output>, Error>
where
    Input::Family: ParameterizedFamily<ArrayType>
        + ParameterizedFamily<Type>
        + ParameterizedFamily<Constant>
        + ParameterizedFamily<ArrayCompilationTracer>
        + ParameterizedFamily<CompilationTracer<Session>>,
    Input::ParameterStructure: Hash,
    Output::Family: ParameterizedFamily<ArrayType>
        + ParameterizedFamily<Type>
        + ParameterizedFamily<Constant>
        + ParameterizedFamily<ArrayCompilationTracer>
        + ParameterizedFamily<CompilationTracer<Session>>,
    Output::To<ArrayCompilationTracer>:
        Parameterized<ArrayCompilationTracer, To<ArrayType> = Output, To<Constant> = Output::To<Constant>>,
    ProgramParameterValues<Output, CompilationTracer<Session>>: Parameterized<
            CompilationTracer<Session>,
            To<Type> = ProgramParameters<Output>,
            To<Constant> = ProgramConstants<Output>,
        >,
    F: FnOnce(Input::To<ArrayCompilationTracer>) -> Output::To<ArrayCompilationTracer>,
{
    StagedFunction::stage(|_, _, inputs| Ok(function(inputs)), Vec::new(), input_types, options)
}

/// Compiles one explicit abstract signature of `function` and returns a [`CompiledFunction`] that executes that
/// specialization on subsequent calls. Use [`jit`] when runtime calls should select and retain specializations.
///
/// Where each entry point of the result runs, and whether it commits its outputs, is stated in
/// [Where Compiled Functions Run](self#where-compiled-functions-run). Use [`CompiledFunction::compile`] when the
/// function is fallible or has explicit captures.
///
/// The function is traced into a fresh XLA program, in which compiled functions that it calls register their runtime
/// captures as captures of the new program (refer to [`StagedFunction::call`]). The resulting program is then
/// compiled and executed against `session`. Its [`CompilationCache`](ryft_core::compilation::CompilationCache)
/// structurally shares equivalent lowerings even when they originate at different Rust call sites.
#[inline]
pub fn compile<Input: Parameterized<ArrayType>, Output: Parameterized<ArrayType>, F>(
    function: F,
    input_types: Input,
    session: &Session,
    options: CompilationOptions,
) -> Result<CompiledFunction<Input, Output>, Error>
where
    Input::Family: ParameterizedFamily<ArrayType>
        + ParameterizedFamily<Type>
        + ParameterizedFamily<Constant>
        + ParameterizedFamily<ArrayCompilationTracer>
        + ParameterizedFamily<CompilationTracer<Session>>,
    Input::ParameterStructure: Hash,
    Output::Family: ParameterizedFamily<ArrayType>
        + ParameterizedFamily<Type>
        + ParameterizedFamily<Constant>
        + ParameterizedFamily<ArrayCompilationTracer>
        + ParameterizedFamily<CompilationTracer<Session>>,
    Output::To<ArrayCompilationTracer>:
        Parameterized<ArrayCompilationTracer, To<ArrayType> = Output, To<Constant> = Output::To<Constant>>,
    ProgramParameterValues<Output, CompilationTracer<Session>>: Parameterized<
            CompilationTracer<Session>,
            To<Type> = ProgramParameters<Output>,
            To<Constant> = ProgramConstants<Output>,
        >,
    F: FnOnce(Input::To<ArrayCompilationTracer>) -> Output::To<ArrayCompilationTracer>,
{
    CompiledFunction::compile(|_, _, inputs| Ok(function(inputs)), Vec::new(), input_types, session, options)
}

/// Compiles one heterogeneous signature of `function` for stateful invocation. Use
/// [`StatefulCompiledFunction::compile`] when the function has explicit captures.
#[inline]
pub fn compile_statefully<Input, Output, F>(
    function: F,
    input_types: Input,
    session: &Session,
    options: CompilationOptions,
) -> Result<StatefulCompiledFunction<Input, Output>, Error>
where
    Input: Parameterized<Type>,
    Input::Family: ParameterizedFamily<Constant> + ParameterizedFamily<CompilationTracer<Session>>,
    Input::ParameterStructure: Hash,
    Output: Parameterized<Type>,
    Output::Family: ParameterizedFamily<Constant> + ParameterizedFamily<CompilationTracer<Session>>,
    Output::To<CompilationTracer<Session>>:
        Parameterized<CompilationTracer<Session>, To<Type> = Output, To<Constant> = Output::To<Constant>>,
    F: FnOnce(Input::To<CompilationTracer<Session>>) -> Result<Output::To<CompilationTracer<Session>>, Error>,
{
    StatefulCompiledFunction::compile(move |_, _, inputs| function(inputs), Vec::new(), input_types, session, options)
}

/// Constructs a retained dispatcher for `function` with the provided `options`. Execute it on concrete
/// arrays through [`CompiledFunctionDispatcher::execute`], and call it from traces and transforms through
/// [`CompiledFunctionDispatcher::call`]. Every entry point of the dispatcher runs, and commits its outputs,
/// as the same entry point of a function compiled for the mesh of `options` does. Refer to
/// [Where Compiled Functions Run](self#where-compiled-functions-run) for more information.
///
/// `function` is fallible so that it can reject its inputs while it is traced, and an infallible function
/// returns its outputs wrapped in [`Ok`].
///
/// When `options` have a profile-guided optimization policy, executions of the dispatcher optimize each of its
/// executable specializations with profiles of their own executions. Options without a policy take the policy of
/// `session`, if any.
pub fn jit<Static, Input, Output, F>(
    function: F,
    session: &Session,
    options: CompilationOptions,
) -> CompiledFunctionDispatcher<
    Static,
    Input,
    Output,
    impl Fn(
        Static,
        ProgramParameterValues<Input, CompilationTracer<Session>>,
    ) -> Result<ProgramParameterValues<Output, CompilationTracer<Session>>, Error>,
>
where
    Static: Clone + Debug + Eq + Hash,
    Input: Parameterized<ArrayType>,
    Input::ParameterStructure: Eq + Hash,
    Input::Family: ParameterizedFamily<Type>
        + ParameterizedFamily<Constant>
        + ParameterizedFamily<CompilationTracer<Session>>
        + ParameterizedFamily<ArrayCompilationTracer>,
    Output: Parameterized<ArrayType>,
    Output::Family: ParameterizedFamily<Type>
        + ParameterizedFamily<Constant>
        + ParameterizedFamily<CompilationTracer<Session>>
        + ParameterizedFamily<ArrayCompilationTracer>,
    F: Fn(Static, Input::To<ArrayCompilationTracer>) -> Result<Output::To<ArrayCompilationTracer>, Error>,
{
    // Executable and staged specializations both trace this closure, so both stage the output sharding overrides.
    let output_shardings = options.output_shardings().map(<[Sharding]>::to_vec);
    let function = move |static_parameters, inputs| {
        let outputs = function(static_parameters, project::<Input, CompilationTracer<Session>>(inputs)?)?;
        place(lift::<Output, CompilationTracer<Session>>(outputs)?, output_shardings.as_deref())
    };

    // Lowering reads the policy of the options, so the policy of the session reaches it through them.
    let options = match (options.profile_guided_optimization(), session.profile_guided_optimization()) {
        (None, Some(policy)) => options.with_profile_guided_optimization(policy),
        _ => options,
    };

    CompiledFunctionDispatcher { function: session.jit_with_options(function, options) }
}

/// Constructs a retained stateful dispatcher for a heterogeneous XLA `function` with the provided `options`. `function`
/// is fallible so that it can reject its inputs while it is traced, and an infallible function returns its outputs
/// wrapped in [`Ok`]. When `options` have no profile-guided optimization policy, [`jit_statefully`] inherits the policy
/// of `session` if it has one.
pub fn jit_statefully<Static, Input, Output, F>(
    function: F,
    session: &Session,
    options: CompilationOptions,
) -> StatefulCompiledFunctionDispatcher<
    Static,
    Input,
    Output,
    impl Fn(Static, Input::To<CompilationTracer<Session>>) -> Result<Output::To<CompilationTracer<Session>>, Error>
    + use<Static, Input, Output, F>,
>
where
    Static: Clone + Debug + Eq + Hash,
    Input: Parameterized<Type, Family: ParameterizedFamily<Constant> + ParameterizedFamily<CompilationTracer<Session>>>,
    Input::ParameterStructure: Eq + Hash,
    Output:
        Parameterized<Type, Family: ParameterizedFamily<Constant> + ParameterizedFamily<CompilationTracer<Session>>>,
    F: Fn(Static, Input::To<CompilationTracer<Session>>) -> Result<Output::To<CompilationTracer<Session>>, Error>,
{
    let output_shardings = options.output_shardings().map(<[Sharding]>::to_vec);
    let options = match (options.profile_guided_optimization(), session.profile_guided_optimization()) {
        (None, Some(policy)) => options.with_profile_guided_optimization(policy),
        _ => options,
    };
    StatefulCompiledFunctionDispatcher {
        function: session.jit_with_options(
            move |static_parameters, inputs| place(function(static_parameters, inputs)?, output_shardings.as_deref()),
            options,
        ),
    }
}

/// Internal reparameterization of one public array parameter tree into the production array IR type family.
type ProgramParameters<P> = <P as Parameterized<ArrayType>>::To<Type>;

/// Internal value tree corresponding to one public array parameter tree.
type ProgramParameterValues<P, V> = <ProgramParameters<P> as Parameterized<Type>>::To<V>;

/// Tree of captured constants corresponding to one public array parameter tree.
type ProgramConstants<P> = ProgramParameterValues<P, Constant>;

/// Tracer passed to a JVP inside the XLA compilation trace.
type CompilationDifferentiationTracer = DifferentiationTracer<DomainTracingContext<Session, Value>>;

/// Array projection of the differentiation tracer for a compiled function.
type ArrayCompilationDifferentiationTracer = ProjectedValue<ArrayType, CompilationDifferentiationTracer>;

/// Tracer passed to a reverse mode linearization inside the XLA compilation trace.
type CompilationLinearizationTracer = LinearizationTracer<DomainTracingContext<Session, Value>>;

/// Array projection of the linearization tracer for a compiled function.
type ArrayCompilationLinearizationTracer = ProjectedValue<ArrayType, CompilationLinearizationTracer>;

/// Batched tracer of one array IR batching level directly inside an XLA compilation trace.
type CompilationBatchingTracer = BatchingTracer<DomainTracingContext<Session, Value>, ArrayIrBatchingPolicy>;

/// Array projection of the batching tracer for a compiled function.
type ArrayCompilationBatchingTracer = ProjectedValue<ArrayType, CompilationBatchingTracer>;

/// Projects one tree of array IR values of any context (e.g., runtime [`Value`]s or [`CompilationTracer`]s) to the
/// tree of their `ArrayType` projections.
fn project<P, V>(
    values: ProgramParameterValues<P, V>,
) -> Result<P::To<<V as ValueProjection<ArrayType>>::Projected>, ProgramError>
where
    P: Parameterized<ArrayType>,
    P::Family: ParameterizedFamily<Type>
        + ParameterizedFamily<V>
        + ParameterizedFamily<<V as ValueProjection<ArrayType>>::Projected>,
    V: CoreValue<Type = Type> + ValueProjection<ArrayType, Projected: Parameter>,
{
    let structure = values.parameter_structure();
    let parameters = values
        .into_parameters()
        .map(|value| ValueProjection::<ArrayType>::into_projected(value).map_err(ProgramError::from))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(P::To::<<V as ValueProjection<ArrayType>>::Projected>::from_parameters(structure, parameters)?)
}

/// Lifts one tree of `ArrayType` projections (e.g., public [`Array`]s or [`ArrayCompilationTracer`]s) back into the
/// tree of the array IR values that they project.
fn lift<P, V>(
    values: P::To<<V as ValueProjection<ArrayType>>::Projected>,
) -> Result<ProgramParameterValues<P, V>, ProgramError>
where
    P: Parameterized<ArrayType>,
    P::Family: ParameterizedFamily<Type>
        + ParameterizedFamily<V>
        + ParameterizedFamily<<V as ValueProjection<ArrayType>>::Projected>,
    V: CoreValue<Type = Type> + ValueProjection<ArrayType, Projected: Parameter>,
{
    let structure = values.parameter_structure();
    let parameters = values.into_parameters().map(<V as ValueProjection<ArrayType>>::from_projected);
    Ok(ProgramParameterValues::<P, V>::from_parameters(structure, parameters)?)
}

/// Stages the output sharding overrides `shardings` (i.e., [`CompilationOptions::output_shardings`]) on the outputs of
/// a traced function, so that the staged function and every call of it have the output types that its executions
/// return. Lowering rejects sharding overrides on dimensions and references.
fn place<V, P>(outputs: P, shardings: Option<&[Sharding]>) -> Result<P, Error>
where
    V: CoreValue<Type = Type> + Reshard + ConstrainSharding,
    P: Parameterized<V>,
{
    let Some(shardings) = shardings else {
        return Ok(outputs);
    };
    let structure = outputs.parameter_structure();
    let outputs = outputs.into_parameters().collect::<Vec<_>>();
    if shardings.len() != outputs.len() {
        return Err(Error::Compilation(CompilationError::ShardingCountMismatch {
            side: ProgramBoundarySide::Output,
            expected: outputs.len(),
            actual: shardings.len(),
        }));
    }
    let outputs = outputs
        .into_iter()
        .zip(shardings)
        .map(|(output, sharding)| match output.r#type().as_ref() {
            Type::Array(current) => {
                // Use `ArrayType::with_sharding` to compare the explicit placement, including normalization of an
                // anonymous single-device mesh.
                let tracked = sharding.without_auto_axes();
                let already_tracked =
                    current.clone().with_sharding(tracked.clone()).map_err(TypeError::from)? == *current;
                let output = if already_tracked { output } else { output.reshard(&tracked)? };
                if !sharding.references_auto_axis() {
                    return Ok(output);
                }

                // The constraint names only the auto mesh axes of `sharding`, because lowering merges it with the
                // explicit placement that the type now tracks.
                let is_auto = |axis: &&String| sharding.mesh().axis_type(axis) == Some(MeshAxisType::Auto);
                let dimensions = sharding
                    .dimensions()
                    .iter()
                    .map(|dimension| match dimension {
                        ShardingDimension::Sharded(axes) => {
                            let axes = axes.iter().filter(is_auto).cloned().collect::<Vec<_>>();
                            if axes.is_empty() {
                                ShardingDimension::Replicated
                            } else {
                                ShardingDimension::Sharded(axes)
                            }
                        }
                        dimension => dimension.clone(),
                    })
                    .collect();
                let constraint = Sharding::new(sharding.mesh().clone(), dimensions)
                    .map_err(|error| ProgramError::InvalidArgument { message: error.to_string() })?;
                output.constrain_sharding(&constraint)
            }
            Type::Dimension(_) | Type::Reference(_) => Ok(output),
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(P::from_parameters(structure, outputs).map_err(ProgramError::from)?)
}

/// Shared admission check verifying that `session` owns `program`, `program` is an unprofiled and unguided baseline,
/// `session` supports profile capture, and, when `require_single_process` is `true`, `program` runs on a single
/// process.
fn validate_unprofiled_baseline(
    session: &Session,
    program: &CompiledProgram,
    require_single_process: bool,
) -> Result<(), Error> {
    session.validate_program_owner(program)?;

    if program.has_feedback_directed_profile() {
        return Err(Error::Compilation(CompilationError::InvalidOptions {
            reason: "profile-guided optimization requires an unprofiled baseline".to_string(),
        }));
    }

    if program.profile_guidance().is_some() {
        return Err(Error::Compilation(CompilationError::InvalidOptions {
            reason: "the function already follows a profile-guided optimization lifecycle".to_string(),
        }));
    }

    if require_single_process {
        let mut processes = program.invocation().mesh().devices().iter().map(Device::process_index).collect::<Vec<_>>();
        processes.sort_unstable();
        processes.dedup();
        if processes.len() > 1 {
            return Err(Error::Compilation(CompilationError::InvalidOptions {
                reason: "explicit feedback-directed profile capture requires a single-process mesh".to_string(),
            }));
        }
    }

    if session.profile_guided_optimization().is_none() {
        validate_profile_guided_client(session.client())?;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

    use indoc::{formatdoc, indoc};
    use pretty_assertions::assert_eq;

    use ryft_core::{
        Add, AddOperation, ArrayReference, ArrayReferenceTransform, ArraySliceAxis, ArrayType, Atan2, AttachedRegions,
        AxisIndex, BatchAxis, BatchAxisSpecification, Broadcast, CallOperation, Compare, ComparisonDirection,
        CompilationCacheDomain, CompilationDomain, CompositeKey, Condition, Context, ConvertElementType, Cos,
        CotangentAccumulator, CotangentDestinationKind, DataType, Device, DifferentiableType, Differentiate,
        DifferentiationError, Dimension, DimensionBounds, DimensionSize, DimensionSizeOperation, DimensionVariable,
        DispatchCacheKind, DispatchMissReason, DomainTracer, Dot, DotDimensionNumbers, EagerInterpretationDriver,
        Error as CoreError, EverythingSavable, ForwardModeDifferentiate, Hessian, ImportingContext,
        InterpretableOperation, Jacobian, Layout, LogicalMesh, MaybeZero, Memory, MeshAxis, MeshAxisType, Mul, Neg,
        NothingSavable, Parameter, PartialEvaluationOutput, PartitionedProgram, Place, Placeholder, Placement, Program,
        ProgramBuilder, ProgramError, ProjectedContext, Reduce, ReductionKind, ReferenceAddUpdate, ReferenceFreeze,
        ReferenceNew, ReferenceRead, ReferenceType, ResidualInputSource, ResidualPolicyReference, ScanOperation,
        ScanOptions, Shape, ShardMapOptions, Sharding, ShardingDimension, Sin, Slice,
        StagedFunction as CoreStagedFunction, TiledLayout, Trace, Tracer, TracingContext, TranspositionContext, Typed,
        TypedProgram, UnreducedKind, Value as CoreValue, ValueProjection, WhileOptions, batch, batch_in_parent,
        composite, differentiate_at, differentiate_in_parent_at, rematerialize, scan, shard_map, r#while,
    };
    use ryft_macros::Parameterized;
    use ryft_pjrt::protos::{OptionOverride, OptionValue};
    use ryft_pjrt::{BufferSpecification, BufferType, Error as PjrtError, ExecutionFence};

    use crate::compilation::options::{CompilationOptions, FeedbackDirectedProfile};
    use crate::compilation::profiling::ProfileGuidedOptimizationOptions;
    use crate::compilation::tests::OutputAssignmentFixture;
    use crate::compilation::{CompilationError, ProgramBoundarySide};
    use crate::lowering::programs::{
        CallTraversal, ProgramSessionConstants, RegionLoweringExtension, RegionReadAnalysis,
    };
    use crate::lowering::rules::LoweringRules;
    use crate::sessions::tests::{
        SkipProfileGuidedClientValidation, domain_mesh, read_first_shard, read_sharded_f32_array,
        replicated_scalar_type, replicated_vector_type, two_device_mesh,
    };
    #[cfg(feature = "cuda-13")]
    use crate::tests::cuda_client;
    use crate::tests::{
        assert_send_sync, cpu_client, execution_client, other_cpu_client, values_from_bytes, values_to_bytes,
    };
    use crate::{
        Array, ArrayShard, ArrayTracer, Constant, Error, ExecutionError, FromPjrt, Operation,
        RaggedDotLoweringStrategy, Reference, Session, ThroughSession, ToPjrt, Type, Value, trace_with_context,
    };

    use super::*;

    type Body = Tracer<TracingContext<Constant, Operation>>;

    impl<Input: Parameterized<ArrayType>, Output: Parameterized<ArrayType>> StagedFunction<Input, Output>
    where
        Input::Family: ParameterizedFamily<ArrayType> + ParameterizedFamily<Type> + ParameterizedFamily<Constant>,
        Output::Family: ParameterizedFamily<ArrayType> + ParameterizedFamily<Type> + ParameterizedFamily<Constant>,
    {
        /// Consumes this facade and returns its array IR staged artifact for verification within the crate.
        pub(crate) fn into_inner(
            self,
        ) -> CoreStagedFunction<Session, ProgramParameters<Input>, ProgramParameters<Output>> {
            self.function
        }
    }

    /// Returns the number of runtime captures of the staged program of `function` and the number of distinct arrays
    /// that its session constants hold, which is how a function holds a capture whose type records nothing beyond
    /// replication (refer to `Session::capture_constant`).
    fn captured_arrays<Input: Parameterized<ArrayType>, Output: Parameterized<ArrayType>>(
        function: &CompiledFunction<Input, Output>,
    ) -> (usize, usize)
    where
        Input::Family: ParameterizedFamily<ArrayType> + ParameterizedFamily<Type> + ParameterizedFamily<Constant>,
        Output::Family: ParameterizedFamily<ArrayType> + ParameterizedFamily<Type> + ParameterizedFamily<Constant>,
    {
        let program = function.source_program().to_program_with_lifted_captures().unwrap();
        let regions = program.entry_region_ref().emitted_regions(None, LoweringRules::builtin(), CallTraversal::Enter);
        let session_constants =
            ProgramSessionConstants::from_regions(regions, RegionReadAnalysis::new(None, LoweringRules::builtin()))
                .into_inputs();
        (function.source_program().captures().len(), session_constants.len())
    }

    /// Traces `f(reference, update) = { reference += update; read(reference) }` over a `ref<f32[]>` and an `f32[]` into
    /// the XLA program universe, so that program transforms of a program with references can be replayed into a
    /// stateful compilation.
    fn accumulate_and_read_program(
        reference_type: &Type,
        array_type: &ArrayType,
    ) -> Program<Constant, Operation, Vec<Constant>, Vec<Constant>> {
        let (_, program) = <Session>::trace(
            |(reference, update): (DomainTracer<Session>, DomainTracer<Session>)| {
                reference.add_update(&update)?;
                reference.read()
            },
            (reference_type.clone(), Type::Array(array_type.clone())),
        )
        .unwrap();
        program.into_flat_program()
    }

    #[test]
    fn test_compiled_function_dispatcher_with_miss_reporter() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let reports = Arc::new(Mutex::new(Vec::new()));
        let reporter_reports = Arc::clone(&reports);
        let function: CompiledFunctionDispatcher<bool, ArrayType, ArrayType, _> = jit(
            |apply_sine, input: ArrayCompilationTracer| Ok(if apply_sine { input.sin()? } else { input }),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .with_miss_reporter(Arc::new(move |explanation: &DispatchMissExplanation| {
            reporter_reports.lock().unwrap().push((explanation.cache(), explanation.reason().clone()));
        }));
        let input = Array::from_host_buffer(
            &session,
            replicated_vector_type(&mesh, 1),
            mesh,
            None,
            values_to_bytes::<f32>(&[0.5]).as_slice(),
        )
        .unwrap();
        function.execute(true, input.clone()).unwrap();
        function.execute(true, input.clone()).unwrap();
        function.execute(false, input).unwrap();

        // Only misses are reported, each relative to the closest retained executable specialization.
        assert_eq!(
            *reports.lock().unwrap(),
            vec![
                (DispatchCacheKind::Executable, DispatchMissReason::NoRetainedSpecializations),
                (
                    DispatchCacheKind::Executable,
                    DispatchMissReason::StaticParameters {
                        requested: "false".to_string(),
                        closest: "true".to_string(),
                    },
                ),
            ],
        );
    }

    #[test]
    fn test_compiled_function_dispatcher_statistics() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let input_type = replicated_vector_type(&mesh, 2);
        let function: CompiledFunctionDispatcher<(), ArrayType, ArrayType, _> = jit(
            |(), x: ArrayCompilationTracer| Ok::<_, Error>(x.sin()?),
            &session,
            CompilationOptions::new(mesh.clone()),
        );
        let input = Array::from_host_buffer(
            &session,
            input_type.clone(),
            mesh.clone(),
            None,
            values_to_bytes::<f32>(&[0.0, 0.0]).as_slice(),
        )
        .unwrap();
        function.execute((), input).unwrap();
        compile::<ArrayType, ArrayType, _>(
            |x| function.call((), x).unwrap(),
            input_type,
            &session,
            CompilationOptions::new(mesh),
        )
        .unwrap();

        // Executions count toward the executable cache and calls toward the staged cache, while traces count both.
        let statistics = function.statistics();
        assert_eq!(
            (
                statistics.dispatch_hits,
                statistics.dispatch_misses,
                statistics.staged_cache_hits,
                statistics.staged_cache_misses,
            ),
            (0, 1, 0, 1),
        );
        assert_eq!((statistics.traces, statistics.lowerings, statistics.compilation_requests), (2, 1, 1));
    }

    #[test]
    fn test_compiled_function_dispatcher_profile_guided_specializations() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder()
            .client(client)
            .profile_guided_optimization(ProfileGuidedOptimizationOptions::new(1, 2).unwrap())
            .without_profile_guided_client_validation()
            .build()
            .unwrap();
        let function: CompiledFunctionDispatcher<(), ArrayType, ArrayType, _> = jit(
            |(), x: ArrayCompilationTracer| Ok::<_, Error>(x.sin()?),
            &session,
            CompilationOptions::new(mesh.clone()),
        );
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
        assert_eq!(function.profile_guided_specializations(), vec![]);

        // Every executable specialization follows its own lifecycle. Call 0 warms up the specialization, and on CPU
        // subsequent profiling attempts fail and execute the baseline.
        for _ in 0..4 {
            let output = function.execute((), input(&session, &[0.5])).unwrap();
            assert!((read_first_shard::<f32>(client, &output)[0] - 0.5f32.sin()).abs() < 1e-5);
        }
        for _ in 0..2 {
            function.execute((), input(&session, &[0.5, 1.0])).unwrap();
        }

        // A call inside a compiled function becomes part of that function, so it executes no specialization.
        let caller = compile::<ArrayType, ArrayType, _>(
            |x| function.call((), x).unwrap(),
            replicated_vector_type(&mesh, 1),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        caller.executable().execute(&session, input(&session, &[0.5])).unwrap();

        // The specializations are reported from the most to the least recently used one.
        let specializations = function.profile_guided_specializations();
        let [(recent_phase, recent_statistics), (phase, statistics)] = specializations.as_slice() else {
            panic!("expected two profile-guided specializations");
        };
        assert!(matches!(
            recent_phase,
            ProfileGuidedOptimizationPhase::Profiling {
                profiles_collected: 0,
                profile_attempts: 1,
                profile_in_flight: false,
                last_failure: Some(_),
            },
        ));
        assert_eq!((recent_statistics.executions(), recent_statistics.baseline_executions()), (2, 2));
        assert_eq!(recent_statistics.warmup_executions(), 1);
        assert_eq!((recent_statistics.profile_attempts(), recent_statistics.profiling_failures()), (1, 1));
        assert!(matches!(
            phase,
            ProfileGuidedOptimizationPhase::Failed { profiles_collected: 0, profile_attempts: 2, .. },
        ));
        assert_eq!((statistics.executions(), statistics.baseline_executions()), (4, 4));
        assert_eq!(statistics.warmup_executions(), 1);
        assert_eq!((statistics.profile_attempts(), statistics.profiling_failures()), (2, 2));

        // The policy of the options of a dispatcher replaces that of its session.
        let function: CompiledFunctionDispatcher<(), ArrayType, ArrayType, _> = jit(
            |(), x: ArrayCompilationTracer| Ok::<_, Error>(x.sin()?),
            &session,
            CompilationOptions::new(mesh.clone())
                .with_profile_guided_optimization(ProfileGuidedOptimizationOptions::new(1, 1).unwrap()),
        );
        function.execute((), input(&session, &[0.5])).unwrap();
        function.execute((), input(&session, &[0.5])).unwrap();
        assert!(matches!(
            function.profile_guided_specializations().as_slice(),
            [(ProfileGuidedOptimizationPhase::Failed { profiles_collected: 0, profile_attempts: 1, .. }, _)],
        ));

        // The specializations of a dispatcher follow no lifecycle when neither its options nor its session have a
        // policy.
        let session = Session::builder().client(client).build().unwrap();
        let function: CompiledFunctionDispatcher<(), ArrayType, ArrayType, _> = jit(
            |(), x: ArrayCompilationTracer| Ok::<_, Error>(x.sin()?),
            &session,
            CompilationOptions::new(mesh.clone()),
        );
        function.execute((), input(&session, &[0.5])).unwrap();
        assert_eq!(function.profile_guided_specializations(), vec![]);
    }

    #[test]
    fn test_compiled_function_dispatcher_execute() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let function: CompiledFunctionDispatcher<bool, ArrayType, ArrayType, _> = jit(
            |apply_sine, input: ArrayCompilationTracer| Ok(if apply_sine { input.sin()? } else { input }),
            &session,
            CompilationOptions::new(mesh.clone()),
        );

        let input_type = replicated_vector_type(&mesh, 1);
        let source =
            Array::from_host_buffer(&session, input_type, mesh, None, values_to_bytes::<f32>(&[0.5]).as_slice())
                .unwrap();

        let sine = function.execute(true, source.clone()).unwrap();
        let warm_sine = function.execute(true, source.clone()).unwrap();
        let identity = function.execute(false, source).unwrap();
        assert!((read_first_shard::<f32>(client, &sine)[0] - 0.5f32.sin()).abs() < 1e-5);
        assert!((read_first_shard::<f32>(client, &warm_sine)[0] - 0.5f32.sin()).abs() < 1e-5);
        assert_eq!(read_first_shard::<f32>(client, &identity), vec![0.5]);

        let statistics = function.statistics();
        assert_eq!(statistics.dispatch_hits, 1);
        assert_eq!(statistics.dispatch_misses, 2);
        assert_eq!(statistics.traces, 2);
        assert_eq!(statistics.lowerings, 2);
        assert_eq!(statistics.compilation_requests, 2);
    }

    #[test]
    fn test_compiled_function_dispatcher_execute_specializes_on_input_placement_over_auto_axes() {
        let client = cpu_client(2);
        let mesh = two_device_mesh(client, MeshAxisType::Auto);
        let session = Session::builder().client(client).build().unwrap();
        let sharded = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let replicated = Sharding::replicated(mesh.logical_mesh().clone(), 1);
        let input_type = ArrayType::new_static(DataType::F32, [4]);
        let bytes = values_to_bytes::<f32>(&[0.0, 0.5, 1.0, 1.5]);
        let sharded_input = Array::from_host_buffer(
            &session,
            input_type.clone(),
            mesh.clone(),
            Some(sharded.clone()),
            bytes.as_slice(),
        )
        .unwrap();
        let replicated_input =
            Array::from_host_buffer(&session, input_type, mesh.clone(), Some(replicated.clone()), bytes.as_slice())
                .unwrap();
        assert_eq!(sharded_input.r#type(), replicated_input.r#type());

        // Inputs whose types agree but whose placements over auto mesh axes differ get their own executables, which
        // keep each placement instead of resharding to the other, and the compiler chooses the output placements.
        let dispatcher: CompiledFunctionDispatcher<(), ArrayType, ArrayType, _> = jit(
            |(), x: ArrayCompilationTracer| Ok::<_, Error>(x.sin()?),
            &session,
            CompilationOptions::new(mesh.clone()),
        );
        let sharded_output = dispatcher.execute((), sharded_input.clone()).unwrap();
        let replicated_output = dispatcher.execute((), replicated_input).unwrap();
        let _ = dispatcher.execute((), sharded_input).unwrap();
        let statistics = dispatcher.statistics();
        assert_eq!((statistics.dispatch_misses, statistics.dispatch_hits), (2, 1));
        assert_eq!(sharded_output.sharding(), &sharded);
        assert_eq!(replicated_output.sharding(), &replicated);
        assert_eq!(sharded_output.r#type(), replicated_output.r#type());
    }

    #[test]
    fn test_compiled_function_dispatcher_call() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let input_type = replicated_vector_type(&mesh, 2);
        let function: CompiledFunctionDispatcher<(), ArrayType, ArrayType, _> = jit(
            |(), x: ArrayCompilationTracer| Ok::<_, Error>(x.sin()?),
            &session,
            CompilationOptions::new(mesh.clone()),
        );

        // A call traces the closure into the calling trace, and neither lowers, compiles, nor executes it.
        let outer: CompiledFunction<ArrayType, ArrayType> = compile(
            |x| function.call((), x).unwrap().cos().unwrap(),
            input_type.clone(),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let statistics = function.statistics();
        assert_eq!((statistics.staged_cache_hits, statistics.staged_cache_misses, statistics.traces), (0, 1, 1));
        assert_eq!((statistics.dispatch_misses, statistics.lowerings, statistics.compilation_requests), (0, 0, 0));
        let input = Array::from_host_buffer(
            &session,
            input_type.clone(),
            mesh.clone(),
            None,
            values_to_bytes::<f32>(&[0.5, -1.0]).as_slice(),
        )
        .unwrap();
        let observed = read_first_shard::<f32>(client, &outer.executable().execute(&session, input).unwrap());
        assert!(observed.iter().zip([0.5f32, -1.0]).all(|(observed, x)| (observed - x.sin().cos()).abs() < 1e-6));

        // Another call with the same types and scope reuses the staged specialization.
        compile::<ArrayType, ArrayType, _>(
            |x| function.call((), x).unwrap(),
            input_type,
            &session,
            CompilationOptions::new(mesh),
        )
        .unwrap();
        let statistics = function.statistics();
        assert_eq!((statistics.staged_cache_hits, statistics.staged_cache_misses, statistics.traces), (1, 1, 1));
    }

    #[test]
    fn test_compiled_function_dispatcher_call_reads_axis_index_inside_jvp() {
        // The index of an eager batch axis lives on the mesh with which the session places values that name no mesh
        // (i.e., the canonical mesh of one device), so the batched values live there too and combine with it.
        let client = execution_client();
        let mesh = domain_mesh(client, "device", 1);
        let session = Session::builder().client(client).build().unwrap();
        let vector_type = replicated_vector_type(&mesh, 3);
        let xs = Array::from_host_buffer(
            &session,
            vector_type,
            mesh.clone(),
            None,
            values_to_bytes::<f32>(&[10.0, 20.0, 30.0]).as_slice(),
        )
        .unwrap();

        // `x ↦ x + i` reads the index `i` of the enclosing batch axis from inside a `jvp` trace. Calling it as a
        // compiled function, whose staged specialization is traced with the named axes of the caller, matches calling
        // it inline.
        macro_rules! plus_axis_index {
            ($x:expr) => {{
                let x = $x;
                let index = x.domain().parent().axis_index("i")?;
                let index = ValueProjection::<ArrayType>::into_projected(index)
                    .map_err(ProgramError::from)?
                    .convert_element_type(DataType::F32)?;
                x.add(&index)?
            }};
        }
        let dispatcher: CompiledFunctionDispatcher<(), ArrayType, ArrayType, _> = jit(
            |(), x: ArrayCompilationTracer| Ok::<_, Error>(plus_axis_index!(x)),
            &session,
            CompilationOptions::new(mesh.clone()),
        );
        let inline = batch_in_parent(
            |x| Ok(differentiate_in_parent_at(x.clone()).jvp(x, |x| Ok(plus_axis_index!(x)))?),
            xs.clone(),
            BatchAxis::new(0),
            (BatchAxis::new(0), BatchAxis::new(0)),
            BatchAxisSpecification::named("i"),
        )
        .unwrap();
        let compiled = batch_in_parent(
            |x| {
                Ok(differentiate_in_parent_at(x.clone()).jvp(x, |x| {
                    dispatcher.call((), x).map_err(|error| ProgramError::InvalidArgument { message: error.to_string() })
                })?)
            },
            xs,
            BatchAxis::new(0),
            (BatchAxis::new(0), BatchAxis::new(0)),
            BatchAxisSpecification::named("i"),
        )
        .unwrap();
        for (output, tangent) in [inline, compiled] {
            assert_eq!(read_first_shard::<f32>(client, &output), vec![10.0, 21.0, 32.0]);
            assert_eq!(read_first_shard::<f32>(client, &tangent), vec![10.0, 20.0, 30.0]);
        }
    }

    #[test]
    fn test_compiled_function_dispatcher_call_with_named_axes() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let matrix_type = ArrayType::new_static(DataType::F32, [3, 2])
            .with_sharding(Sharding::replicated(mesh.logical_mesh().clone(), 2))
            .unwrap();

        // The closure reads the index along the named batch axis `i` of the level that calls it. The call traces
        // it in that level's scope, and batching the resulting call resolves the axis once per batch item.
        let function: CompiledFunctionDispatcher<(), ArrayType, ArrayType, _> = jit(
            |(), x: ArrayCompilationTracer| {
                let index = x.into_value().context().axis_index("i")?;
                Ok::<_, Error>(
                    ValueProjection::<ArrayType>::into_projected(index)
                        .map_err(ProgramError::from)?
                        .convert_element_type(DataType::F32)?,
                )
            },
            &session,
            CompilationOptions::new(mesh.clone()),
        );
        let outer: CompiledFunction<ArrayType, ArrayType> = compile(
            |x| {
                let output = batch(
                    |x| Ok(function.call((), ValueProjection::<ArrayType>::into_projected(x)?).unwrap().into_value()),
                    x.into_value(),
                    BatchAxis::new(0),
                    BatchAxis::new(0),
                    BatchAxisSpecification::named("i"),
                )
                .unwrap();
                ValueProjection::<ArrayType>::into_projected(output).unwrap()
            },
            matrix_type.clone(),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let input = Array::from_host_buffer(
            &session,
            matrix_type.clone(),
            mesh.clone(),
            None,
            values_to_bytes::<f32>(&[0.0; 6]).as_slice(),
        )
        .unwrap();
        assert_eq!(
            read_first_shard::<f32>(client, &outer.executable().execute(&session, input).unwrap()),
            vec![0.0, 1.0, 2.0],
        );

        // With only replicated inputs and an explicit extent, the call must still be rebatched at the named level,
        // because its callee reads that level by name. Binding the callee unchanged would let `axis_index` escape it.
        let outer: CompiledFunction<ArrayType, ArrayType> = compile(
            |x| {
                let x = x.into_value();
                let extent = x.dimension_size(0).unwrap();
                let output = batch(
                    |x| Ok(function.call((), ValueProjection::<ArrayType>::into_projected(x)?).unwrap().into_value()),
                    x,
                    BatchAxis::replicated(),
                    BatchAxis::new(0),
                    BatchAxisSpecification::named("i").with_extent(extent),
                )
                .unwrap();
                ValueProjection::<ArrayType>::into_projected(output).unwrap()
            },
            matrix_type.clone(),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let input =
            Array::from_host_buffer(&session, matrix_type, mesh, None, values_to_bytes::<f32>(&[0.0; 6]).as_slice())
                .unwrap();
        assert_eq!(
            read_first_shard::<f32>(client, &outer.executable().execute(&session, input).unwrap()),
            vec![0.0, 1.0, 2.0],
        );
    }

    #[test]
    fn test_compiled_function_dispatcher_call_keeps_replicated_output_override_inside_compile() {
        let client = cpu_client(2);
        let mesh = two_device_mesh(client, MeshAxisType::Auto);
        let session = Session::builder().client(client).build().unwrap();
        let sharded = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let replicated = Sharding::replicated(mesh.logical_mesh().clone(), 1);
        let shapes = |array: &Array| array.shards().iter().map(|shard| shard.shape().to_string()).collect::<Vec<_>>();
        let values =
            |array: &Array| array.shards().iter().map(|shard| shard.copy_to_host_bytes().unwrap()).collect::<Vec<_>>();

        // The closure splits its value along `x` but requests a replicated output, which stages nothing in its body.
        // Executed directly or called inside a compiled function, it returns two replicas.
        let vector_type = ArrayType::new_static(DataType::I32, [4]);
        let vector = Array::from_host_buffer(
            &session,
            vector_type.clone(),
            mesh.clone(),
            None,
            values_to_bytes(&[1i32, 2, 3, 4]),
        )
        .unwrap();
        let target = Placement::new(mesh.clone(), sharded.clone()).unwrap();
        let placing: CompiledFunctionDispatcher<(), ArrayType, ArrayType, _> = jit(
            move |(), x: ArrayCompilationTracer| Ok::<_, Error>(x.place(&target, None)?),
            &session,
            CompilationOptions::new(mesh.clone()).with_output_shardings(vec![replicated.clone()]),
        );
        let wrapped: CompiledFunction<ArrayType, ArrayType> = compile(
            |x| placing.call((), x).unwrap(),
            vector_type.clone(),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        for output in
            [placing.execute((), vector.clone()).unwrap(), wrapped.executable().execute(&session, vector).unwrap()]
        {
            output.block_until_ready().unwrap();
            assert_eq!(output.sharding(), &replicated);
            assert!(output.is_committed());
            assert_eq!(shapes(&output), vec!["[4]", "[4]"]);
            assert_eq!(values(&output), vec![values_to_bytes(&[1i32, 2, 3, 4]), values_to_bytes(&[1i32, 2, 3, 4])]);
        }
    }

    #[test]
    fn test_compiled_function_dispatcher_call_in_context() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let input_type = replicated_vector_type(&mesh, 2);
        let function: CompiledFunctionDispatcher<(), ArrayType, ArrayType, _> = jit(
            |(), x: ArrayCompilationTracer| Ok::<_, Error>(x.sin()?),
            &session,
            CompilationOptions::new(mesh.clone()),
        );

        // A call in the explicit context of the enclosing trace stages the closure there like `call` does, and neither
        // lowers nor compiles it.
        let outer: CompiledFunction<ArrayType, ArrayType> = compile(
            |x| {
                let context = x.domain();
                function.call_in_context(context.parent(), (), x).unwrap()
            },
            input_type.clone(),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let statistics = function.statistics();
        assert_eq!((statistics.staged_cache_misses, statistics.traces, statistics.dispatch_misses), (1, 1, 0));
        let input =
            Array::from_host_buffer(&session, input_type, mesh, None, values_to_bytes::<f32>(&[0.0, 0.0]).as_slice())
                .unwrap();
        assert_eq!(
            read_first_shard::<f32>(client, &outer.executable().execute(&session, input).unwrap()),
            vec![0.0, 0.0],
        );
    }

    #[test]
    fn test_compiled_function_dispatcher_clone() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let input_type = replicated_vector_type(&mesh, 2);
        let function: CompiledFunctionDispatcher<(), ArrayType, ArrayType, _> = jit(
            |(), x: ArrayCompilationTracer| Ok::<_, Error>(x.sin()?),
            &session,
            CompilationOptions::new(mesh.clone()),
        );
        let clone = function.clone();
        let input =
            Array::from_host_buffer(&session, input_type, mesh, None, values_to_bytes::<f32>(&[0.0, 0.0]).as_slice())
                .unwrap();
        function.execute((), input.clone()).unwrap();
        clone.execute((), input).unwrap();

        // A clone shares the retained specializations and the statistics of the original, so the execution through the
        // clone reuses the specialization that the execution through the original compiled.
        for statistics in [function.statistics(), clone.statistics()] {
            assert_eq!((statistics.dispatch_misses, statistics.dispatch_hits), (1, 1));
        }
    }

    #[test]
    fn test_stateful_compiled_function_dispatcher_with_miss_reporter() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let reports = Arc::new(Mutex::new(Vec::new()));
        let reporter_reports = Arc::clone(&reports);
        let function = jit_statefully::<bool, Type, Type, _>(
            |_, reference| Ok(reference.read()?),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .with_miss_reporter(Arc::new(move |explanation: &DispatchMissExplanation| {
            reporter_reports.lock().unwrap().push((explanation.cache(), explanation.reason().clone()));
        }));
        let reference = ArrayReference::new(
            Array::from_host_buffer(
                &session,
                replicated_scalar_type(&mesh, DataType::F32),
                mesh.clone(),
                None,
                7.0f32.to_ne_bytes().as_slice(),
            )
            .unwrap(),
        );
        for static_parameter in [true, true, false] {
            function
                .execute_statefully_and_wait(
                    static_parameter,
                    Value::Reference(Reference::new(reference.clone(), session.clone())),
                )
                .unwrap();
        }

        // Only misses are reported, each relative to the closest retained executable specialization.
        assert_eq!(
            *reports.lock().unwrap(),
            vec![
                (DispatchCacheKind::Executable, DispatchMissReason::NoRetainedSpecializations),
                (
                    DispatchCacheKind::Executable,
                    DispatchMissReason::StaticParameters {
                        requested: "false".to_string(),
                        closest: "true".to_string(),
                    },
                ),
            ],
        );
    }

    #[test]
    fn test_stateful_compiled_function_dispatcher_statistics() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let function = jit_statefully::<(), Type, Type, _>(
            |(), reference| Ok(reference.read()?),
            &session,
            CompilationOptions::new(mesh.clone()),
        );
        let reference = ArrayReference::new(
            Array::from_host_buffer(
                &session,
                replicated_scalar_type(&mesh, DataType::F32),
                mesh.clone(),
                None,
                7.0f32.to_ne_bytes().as_slice(),
            )
            .unwrap(),
        );
        for _ in 0..2 {
            function
                .execute_statefully_and_wait((), Value::Reference(Reference::new(reference.clone(), session.clone())))
                .unwrap();
        }

        // The first execution traces, lowers, and compiles a specialization that the second execution reuses.
        let statistics = function.statistics();
        assert_eq!(
            (
                statistics.dispatch_misses,
                statistics.dispatch_hits,
                statistics.traces,
                statistics.lowerings,
                statistics.compilation_requests,
            ),
            (1, 1, 1, 1, 1),
        );
    }

    #[test]
    fn test_stateful_compiled_function_dispatcher_execute_statefully_and_wait() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let array_type = replicated_scalar_type(&mesh, DataType::F32);
        let function = jit_statefully::<(), (Type, Type), Type, _>(
            |(), (reference, update): (CompilationTracer<Session>, CompilationTracer<Session>)| {
                reference.add_update(&update)?;
                Ok(reference.read()?)
            },
            &session,
            CompilationOptions::new(mesh.clone()),
        );
        let reference = ArrayReference::new(
            Array::from_host_buffer(&session, array_type.clone(), mesh.clone(), None, 1.0f32.to_ne_bytes().as_slice())
                .unwrap(),
        );

        for expected in [3.0f32, 5.0] {
            let update = Array::from_host_buffer(
                &session,
                array_type.clone(),
                mesh.clone(),
                None,
                2.0f32.to_ne_bytes().as_slice(),
            )
            .unwrap();
            let output = function
                .execute_statefully_and_wait(
                    (),
                    (Value::Reference(Reference::new(reference.clone(), session.clone())), Value::Array(update)),
                )
                .unwrap();
            let Value::Array(output) = output else { panic!("stateful public output must be an array") };
            assert_eq!(read_first_shard::<f32>(client, &output), vec![expected]);
        }
        let statistics = function.statistics();
        assert_eq!(statistics.dispatch_misses, 1);
        assert_eq!(statistics.dispatch_hits, 1);
    }

    #[test]
    fn test_stateful_compiled_function_dispatcher_execute_statefully_and_wait_resolves_read_only_reference_layouts() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let options = CompilationOptions::new(mesh.clone())
            .with_automatic_input_layouts(vec![true])
            .with_automatic_output_layouts(vec![true]);
        let function = jit_statefully::<(), Type, Type, _>(|(), reference| Ok(reference.read()?), &session, options);

        // With automatic input layouts, a read-only reference keeps its own layout, so references in either dimension
        // order share one executable, read back the same elements in one output layout, and keep their layouts.
        let values = [1f32, 2., 3., 4., 5., 6.];
        for order in [[0, 1], [1, 0]] {
            let layout = Layout::Tiled(TiledLayout::new(order.to_vec(), vec![]));
            let r#type = ArrayType::new_static(DataType::F32, [2, 3]).with_layout(layout.clone());
            let array =
                Array::from_host_buffer(&session, r#type, mesh.clone(), None, values_to_bytes(&values)).unwrap();
            let holder = ArrayReference::new(array);
            let input = Value::Reference(Reference::new(holder.clone(), session.clone()));
            let output = function.execute_statefully_and_wait((), input).unwrap();
            let Value::Array(output) = output else { panic!("expected a public array output") };
            assert_eq!(output.copy_to_host().unwrap().elements::<f32>().unwrap(), values);
            assert_eq!(output.layout(), Some(&Layout::Tiled(TiledLayout::new(vec![1, 0], vec![]))));
            assert_eq!(holder.read().unwrap().layout(), Some(&layout));
        }
        assert_eq!(function.statistics().dispatch_hits, 1);
    }

    #[test]
    fn test_stateful_compiled_function_dispatcher_execute_statefully() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let array_type = replicated_scalar_type(&mesh, DataType::F32);
        let function = jit_statefully::<(), (Type, Type), Type, _>(
            |(), (reference, update): (CompilationTracer<Session>, CompilationTracer<Session>)| {
                reference.add_update(&update)?;
                Ok(reference.read()?)
            },
            &session,
            CompilationOptions::new(mesh.clone()),
        );
        let reference = ArrayReference::new(
            Array::from_host_buffer(&session, array_type.clone(), mesh.clone(), None, 1.0f32.to_ne_bytes().as_slice())
                .unwrap(),
        );
        let update =
            Array::from_host_buffer(&session, array_type, mesh, None, 2.0f32.to_ne_bytes().as_slice()).unwrap();
        let output = function
            .execute_statefully(
                (),
                (Value::Reference(Reference::new(reference.clone(), session.clone())), Value::Array(update)),
            )
            .r#await()
            .unwrap();
        let Value::Array(output) = output else { panic!("stateful public output must be an array") };
        assert_eq!(read_first_shard::<f32>(client, &output), vec![3.0]);
        assert_eq!(read_first_shard::<f32>(client, &reference.read().unwrap()), vec![3.0]);
    }

    #[test]
    fn test_stateful_compiled_function_dispatcher_clone() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let function = jit_statefully::<(), Type, Type, _>(
            |(), reference| Ok(reference.read()?),
            &session,
            CompilationOptions::new(mesh.clone()),
        );
        let clone = function.clone();
        let reference = ArrayReference::new(
            Array::from_host_buffer(
                &session,
                replicated_scalar_type(&mesh, DataType::F32),
                mesh.clone(),
                None,
                7.0f32.to_ne_bytes().as_slice(),
            )
            .unwrap(),
        );
        function
            .execute_statefully_and_wait((), Value::Reference(Reference::new(reference.clone(), session.clone())))
            .unwrap();
        clone
            .execute_statefully_and_wait((), Value::Reference(Reference::new(reference.clone(), session.clone())))
            .unwrap();

        // A clone shares the retained specializations and the statistics of the original, so the execution through the
        // clone reuses the specialization that the execution through the original compiled.
        for statistics in [function.statistics(), clone.statistics()] {
            assert_eq!((statistics.dispatch_misses, statistics.dispatch_hits), (1, 1));
        }
    }

    #[test]
    fn test_stateful_compiled_function_executable() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let array_type = replicated_scalar_type(&mesh, DataType::F32);
        let compiled = compile_statefully::<(Type, Type), Type, _>(
            |(reference, update)| {
                reference.add_update(&update)?;
                reference.read().map_err(Into::into)
            },
            (Type::Reference(ReferenceType::new(array_type.clone())), Type::Array(array_type.clone())),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        assert_eq!(compiled.executable().output_types().as_ref(), &[Type::Array(array_type.clone())]);

        // The executable handle runs only stateless invocations, so it rejects one that binds a reference and leaves
        // the reference untouched.
        let reference = ArrayReference::new(
            Array::from_host_buffer(&session, array_type.clone(), mesh.clone(), None, 1.0f32.to_ne_bytes().as_slice())
                .unwrap(),
        );
        let update =
            Array::from_host_buffer(&session, array_type, mesh, None, 2.0f32.to_ne_bytes().as_slice()).unwrap();
        assert!(matches!(
            compiled.executable().execute(
                &session,
                (Value::Reference(Reference::new(reference.clone(), session.clone())), Value::Array(update)),
            ),
            Err(Error::Execution(ExecutionError::StatefulInvocationRequired)),
        ));
        assert_eq!(read_first_shard::<f32>(client, &reference.read().unwrap()), vec![1.0]);
    }

    #[test]
    fn test_stateful_compiled_function_output_types() {
        // The public output types exclude the hidden final state output that the mutated reference appends.
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let array_type = replicated_scalar_type(&mesh, DataType::F32);
        let reference_type = Type::Reference(ReferenceType::new(array_type.clone()));
        let compiled = compile_statefully::<(Type, Type), Type, _>(
            |(reference, update)| {
                reference.add_update(&update)?;
                reference.read().map_err(Into::into)
            },
            (reference_type, Type::Array(array_type.clone())),
            &session,
            CompilationOptions::new(mesh),
        )
        .unwrap();
        assert_eq!(compiled.output_types().as_ref(), &[Type::Array(array_type)]);
    }

    #[test]
    fn test_stateful_compiled_function_execute_statefully_and_wait() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let array_type = ArrayType::scalar(DataType::F32);
        let reference_type = Type::Reference(ReferenceType::new(array_type.clone()));
        let compiled = compile_statefully::<(Type, Type), Type, _>(
            |(reference, update)| {
                reference.add_update(&update)?;
                reference.read().map_err(Into::into)
            },
            (reference_type, Type::Array(array_type.clone())),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let initial =
            Array::from_host_buffer(&session, array_type.clone(), mesh.clone(), None, 1.0f32.to_ne_bytes().as_slice())
                .unwrap();
        assert_eq!(initial.r#type().as_ref(), &replicated_scalar_type(&mesh, DataType::F32));
        let reference = ArrayReference::new(initial);
        let retained_snapshot = reference.read().unwrap();

        for expected in [3.0f32, 5.0] {
            let update = Array::from_host_buffer(
                &session,
                array_type.clone(),
                mesh.clone(),
                None,
                2.0f32.to_ne_bytes().as_slice(),
            )
            .unwrap();
            let output = compiled
                .execute_statefully_and_wait(
                    &session,
                    (Value::Reference(Reference::new(reference.clone(), session.clone())), Value::Array(update)),
                )
                .unwrap();
            let Value::Array(output) = output else { panic!("stateful public output must be an array") };
            assert_eq!(read_first_shard::<f32>(client, &output), vec![expected]);
            assert_eq!(read_first_shard::<f32>(client, &reference.read().unwrap()), vec![expected]);
        }
        assert_eq!(read_first_shard::<f32>(client, &retained_snapshot), vec![1.0]);
    }

    #[test]
    fn test_stateful_compiled_function_execute_statefully_and_wait_commits_tangent_references() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let array_type = ArrayType::scalar(DataType::F32);
        let reference_type = Type::Reference(ReferenceType::new(array_type.clone()));

        // The program transform derives `[r, x, ṙ, ẋ] ↦ [y, ẏ]`, and replaying it into the stateful trace makes
        // both the reference and its tangent reference public holders of the compiled function.
        let jvp = accumulate_and_read_program(&reference_type, &array_type).jvp().unwrap();
        assert_eq!(
            jvp.input_types(),
            vec![
                reference_type.clone(),
                Type::Array(array_type.clone()),
                reference_type.clone(),
                Type::Array(array_type.clone()),
            ],
        );
        let compiled = compile_statefully::<(Type, Type, Type, Type), (Type, Type), _>(
            |(reference, update, tangent_reference, tangent_update)| {
                let context = reference.context().clone();
                let mut outputs =
                    jvp.interpret_in_context(&context, vec![reference, update, tangent_reference, tangent_update])?;
                let tangent = outputs.remove(1);
                Ok((outputs.remove(0), tangent))
            },
            (reference_type.clone(), Type::Array(array_type.clone()), reference_type, Type::Array(array_type.clone())),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();

        // Both references are committed after the call. The primal holder accumulates the update, the tangent holder
        // accumulates the tangent update, and the outputs read the committed states.
        let scalar = |value: f32| {
            Array::from_host_buffer(&session, array_type.clone(), mesh.clone(), None, value.to_ne_bytes().as_slice())
                .unwrap()
        };
        let reference = ArrayReference::new(scalar(1.0));
        let tangent_reference = ArrayReference::new(scalar(10.0));
        let (primal, tangent) = compiled
            .execute_statefully_and_wait(
                &session,
                (
                    Value::Reference(Reference::new(reference.clone(), session.clone())),
                    Value::Array(scalar(3.0)),
                    Value::Reference(Reference::new(tangent_reference.clone(), session.clone())),
                    Value::Array(scalar(100.0)),
                ),
            )
            .unwrap();
        let Value::Array(primal) = primal else { panic!("stateful primal output must be an array") };
        let Value::Array(tangent) = tangent else { panic!("stateful tangent output must be an array") };
        assert_eq!(read_first_shard::<f32>(client, &primal), vec![4.0]);
        assert_eq!(read_first_shard::<f32>(client, &tangent), vec![110.0]);
        assert_eq!(read_first_shard::<f32>(client, &reference.read().unwrap()), vec![4.0]);
        assert_eq!(read_first_shard::<f32>(client, &tangent_reference.read().unwrap()), vec![110.0]);
    }

    #[test]
    fn test_stateful_compiled_function_execute_statefully_and_wait_commits_cotangent_references() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let array_type = ArrayType::scalar(DataType::F32);
        let reference_type = Type::Reference(ReferenceType::new(array_type.clone()));

        // The program pullback of `y = { r += x; read(r) }` under a `Reference` destination for `r` consumes
        // `[ȳ, r̄]` and returns `[r̄, x̄]`, where the destination is returned by identity. The stateful ABI cannot
        // return a forwarded reference, so the compiled closure keeps `x̄` and lets the destination commit as a public
        // holder.
        let (_, tangent, residual_count, _) =
            accumulate_and_read_program(&reference_type, &array_type).linearize().unwrap().into_parts();
        assert_eq!(residual_count, 0);
        let pullback = tangent
            .transpose_with_respect_to(
                &[0, 1],
                &[CotangentDestinationKind::Reference, CotangentDestinationKind::Return],
            )
            .unwrap();
        assert_eq!(pullback.input_types(), vec![Type::Array(array_type.clone()), reference_type.clone()]);
        assert_eq!(pullback.output_types(), vec![reference_type.clone(), Type::Array(array_type.clone())]);
        let compiled = compile_statefully::<(Type, Type), Type, _>(
            |(cotangent_reference, output_cotangent)| {
                let context = cotangent_reference.context().clone();
                let mut outputs =
                    pullback.interpret_in_context(&context, vec![output_cotangent, cotangent_reference])?;
                Ok(outputs.remove(1))
            },
            (reference_type, Type::Array(array_type.clone())),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();

        // The read accumulates `ȳ` into the destination and the accumulation hands the accumulated cotangent to `x̄`
        // while leaving the destination unchanged, so both end at `5 + 2`.
        let scalar = |value: f32| {
            Array::from_host_buffer(&session, array_type.clone(), mesh.clone(), None, value.to_ne_bytes().as_slice())
                .unwrap()
        };
        let cotangent_reference = ArrayReference::new(scalar(5.0));
        let input_cotangent = compiled
            .execute_statefully_and_wait(
                &session,
                (
                    Value::Reference(Reference::new(cotangent_reference.clone(), session.clone())),
                    Value::Array(scalar(2.0)),
                ),
            )
            .unwrap();
        let Value::Array(input_cotangent) = input_cotangent else {
            panic!("stateful cotangent output must be an array")
        };
        assert_eq!(read_first_shard::<f32>(client, &input_cotangent), vec![7.0]);
        assert_eq!(read_first_shard::<f32>(client, &cotangent_reference.read().unwrap()), vec![7.0]);
    }

    #[test]
    fn test_stateful_compiled_function_execute_statefully_and_wait_without_references() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let array_type = replicated_scalar_type(&mesh, DataType::F32);
        let compiled = compile_statefully::<Type, Type, _>(
            |input| {
                let input = ValueProjection::<ArrayType>::into_projected(input).map_err(ProgramError::from)?;
                Ok((input.clone() + input).into_value())
            },
            Type::Array(array_type.clone()),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let input = Array::from_host_buffer(&session, array_type, mesh, None, 3.0f32.to_ne_bytes().as_slice()).unwrap();

        let output = compiled.execute_statefully_and_wait(&session, Value::Array(input)).unwrap();
        let Value::Array(output) = output else { panic!("stateful all-array output must be an array") };
        assert_eq!(read_first_shard::<f32>(client, &output), vec![6.0]);
    }

    #[test]
    fn test_stateful_compiled_function_execute_statefully_and_wait_keeps_read_only_holder_ready() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let array_type = replicated_scalar_type(&mesh, DataType::F32);
        let compiled = compile_statefully::<Type, Type, _>(
            |reference| reference.read().map_err(Into::into),
            Type::Reference(ReferenceType::new(array_type.clone())),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let reference = ArrayReference::new(
            Array::from_host_buffer(&session, array_type, mesh, None, 7.0f32.to_ne_bytes().as_slice()).unwrap(),
        );
        for _ in 0..2 {
            let output = compiled
                .execute_statefully_and_wait(
                    &session,
                    Value::Reference(Reference::new(reference.clone(), session.clone())),
                )
                .unwrap();
            let Value::Array(output) = output else { panic!("stateful public output must be an array") };
            assert_eq!(read_first_shard::<f32>(client, &output), vec![7.0]);
            assert_eq!(read_first_shard::<f32>(client, &reference.read().unwrap()), vec![7.0]);
        }
    }

    #[test]
    fn test_stateful_compiled_function_execute_statefully() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let array_type = replicated_scalar_type(&mesh, DataType::F32);
        let compiled = compile_statefully::<(Type, Type), Type, _>(
            |(reference, update)| {
                reference.add_update(&update)?;
                reference.read().map_err(Into::into)
            },
            (Type::Reference(ReferenceType::new(array_type.clone())), Type::Array(array_type.clone())),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let reference = ArrayReference::new(
            Array::from_host_buffer(&session, array_type.clone(), mesh.clone(), None, 1.0f32.to_ne_bytes().as_slice())
                .unwrap(),
        );
        let update =
            Array::from_host_buffer(&session, array_type, mesh, None, 2.0f32.to_ne_bytes().as_slice()).unwrap();
        let output = compiled
            .execute_statefully(
                &session,
                (Value::Reference(Reference::new(reference.clone(), session.clone())), Value::Array(update)),
            )
            .r#await()
            .unwrap();
        let Value::Array(output) = output else { panic!("stateful public output must be an array") };
        assert_eq!(read_first_shard::<f32>(client, &output), vec![3.0]);
        assert_eq!(read_first_shard::<f32>(client, &reference.read().unwrap()), vec![3.0]);
    }

    #[test]
    fn test_stateful_compiled_function_execute_statefully_without_references() {
        // An invocation without references binds no holders, and awaiting its execution still returns its outputs.
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let array_type = replicated_scalar_type(&mesh, DataType::F32);
        let compiled = compile_statefully::<Type, Type, _>(
            |input| {
                let input = ValueProjection::<ArrayType>::into_projected(input).map_err(ProgramError::from)?;
                Ok((input.clone() + input).into_value())
            },
            Type::Array(array_type.clone()),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let input = Array::from_host_buffer(&session, array_type, mesh, None, 3.0f32.to_ne_bytes().as_slice()).unwrap();

        let output = compiled.execute_statefully(&session, Value::Array(input)).r#await().unwrap();
        let Value::Array(output) = output else { panic!("stateful all-array output must be an array") };
        assert_eq!(read_first_shard::<f32>(client, &output), vec![6.0]);
    }

    #[test]
    fn test_stateful_compiled_function_compile() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let array_type = replicated_scalar_type(&mesh, DataType::F32);
        let reference = ArrayReference::new(
            Array::from_host_buffer(&session, array_type.clone(), mesh.clone(), None, 1.0f32.to_ne_bytes().as_slice())
                .unwrap(),
        );
        let compiled = StatefulCompiledFunction::<Type, Type>::compile(
            |_, captures, update| {
                captures[0].add_update(&update)?;
                captures[0].read().map_err(Into::into)
            },
            vec![Value::Reference(Reference::new(reference.clone(), session.clone()))],
            Type::Array(array_type.clone()),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();

        // Stateful functions support both compile-time `with_profile_guided_optimization` and post-compile
        // `StatefulCompiledFunction::profile_guided`.
        let bypass_session = Session::builder()
            .client(cpu_client(1))
            .profile_guided_optimization(ProfileGuidedOptimizationOptions::new(1, 2).unwrap())
            .without_profile_guided_client_validation()
            .build()
            .unwrap();
        let cpu_mesh = domain_mesh(cpu_client(1), "x", 1);
        let cpu_array_type = replicated_scalar_type(&cpu_mesh, DataType::F32);
        let unguided_stateful = StatefulCompiledFunction::<Type, Type>::compile(
            |_, _, input| Ok(input),
            Vec::new(),
            Type::Array(cpu_array_type.clone()),
            &bypass_session,
            CompilationOptions::new(cpu_mesh.clone()),
        )
        .unwrap();
        assert_eq!(unguided_stateful.profile_guided_optimization(), None);
        let opted_in = unguided_stateful
            .profile_guided(&bypass_session, ProfileGuidedOptimizationOptions::new(1, 2).unwrap())
            .unwrap();
        for _ in 0..2 {
            let scalar = Array::from_host_buffer(
                &bypass_session,
                cpu_array_type.clone(),
                cpu_mesh.clone(),
                None,
                5.0f32.to_ne_bytes().as_slice(),
            )
            .unwrap();
            let Value::Array(result) =
                opted_in.execute_statefully_and_wait(&bypass_session, Value::Array(scalar)).unwrap()
            else {
                panic!("expected array output");
            };
            assert_eq!(result.copy_to_host_bytes().unwrap(), 5.0f32.to_ne_bytes());
        }
        let opted_in_guidance = opted_in.compiled_program().profile_guidance().unwrap();
        assert_eq!(opted_in_guidance.statistics().executions(), 2);
        assert_eq!(opted_in_guidance.statistics().warmup_executions(), 1);
        assert_eq!(opted_in_guidance.statistics().profile_attempts(), 1);

        let guided_stateful = StatefulCompiledFunction::<Type, Type>::compile(
            |_, _, input| Ok(input),
            Vec::new(),
            Type::Array(cpu_array_type),
            &bypass_session,
            CompilationOptions::new(cpu_mesh)
                .with_profile_guided_optimization(ProfileGuidedOptimizationOptions::new(1, 2).unwrap()),
        )
        .unwrap();
        assert!(guided_stateful.profile_guided_optimization().is_some());
        assert!(matches!(
            guided_stateful.profile_guided(&bypass_session, ProfileGuidedOptimizationOptions::default()),
            Err(Error::Compilation(CompilationError::InvalidOptions { reason }))
                if reason == "the function already follows a profile-guided optimization lifecycle",
        ));

        let update =
            Array::from_host_buffer(&session, array_type, mesh, None, 2.0f32.to_ne_bytes().as_slice()).unwrap();
        let output = compiled.execute_statefully_and_wait(&session, Value::Array(update)).unwrap();
        let Value::Array(output) = output else { panic!("stateful public output must be an array") };
        assert_eq!(read_first_shard::<f32>(client, &output), vec![3.0]);
        assert_eq!(read_first_shard::<f32>(client, &reference.read().unwrap()), vec![3.0]);
    }

    #[test]
    fn test_stateful_compiled_function_compile_shares_one_placement_of_each_capture() {
        // Every compiled signature that captures one array and every retention of that array share one placed copy of
        // it for each destination (refer to `Session::place_constant`), so the number of copies does not grow with
        // the number of signatures, stagings, or differently named meshes that capture the array.
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let device = Device::from_pjrt(&client.addressable_devices().unwrap()[1]).unwrap();
        let singleton = |name: &str| {
            let logical_mesh = LogicalMesh::new(vec![MeshAxis::new(name, 1, MeshAxisType::Explicit).unwrap()]).unwrap();
            DeviceMesh::new(logical_mesh, vec![device]).unwrap()
        };
        let r#type = ArrayType::scalar(DataType::F32);
        let capture = Array::from_host_buffer(&session, r#type, None, None, 2.5f32.to_ne_bytes()).unwrap();
        let buffer = |array: &Array| Arc::clone(array.shards()[0].buffer().unwrap());
        let functions = (1..=8)
            .map(|size| {
                StatefulCompiledFunction::<Type, Type>::compile(
                    |_, captures, _| Ok(captures[0].clone()),
                    vec![Value::Array(capture.clone())],
                    Type::Array(ArrayType::new_static(DataType::F32, [size])),
                    &session,
                    CompilationOptions::new(singleton("q")),
                )
                .unwrap()
            })
            .collect::<Vec<_>>();
        let compiled = functions
            .iter()
            .map(|function| {
                let [Value::Array(placed)] = function.executable().captures() else {
                    panic!("expected one captured array");
                };
                buffer(placed)
            })
            .collect::<Vec<_>>();
        assert!(compiled.iter().all(|placed| Arc::ptr_eq(placed, &compiled[0])));
        assert!(!Arc::ptr_eq(&compiled[0], &buffer(&capture)));

        // Lifts of independent retentions of the array onto the same mesh receive that same copy.
        let target = session.with_device_mesh(singleton("q"));
        let lifted = (0..16)
            .map(|_| {
                let constant = Session::capture_constant(&Value::Array(capture.clone())).unwrap().unwrap();
                let Value::Array(array) = target.lift(constant).unwrap() else { panic!("expected an array") };
                buffer(&array)
            })
            .collect::<Vec<_>>();
        assert!(lifted.iter().all(|placed| Arc::ptr_eq(placed, &compiled[0])));

        // On one process, a placement onto the same devices starts from that copy, and a placement onto a mesh that
        // differs only in its axis names shares its buffers, so sixteen such meshes share the copy as well.
        let constant = Session::capture_constant(&Value::Array(capture.clone())).unwrap().unwrap();
        let lift = |name: &str| {
            let Value::Array(array) = session.with_device_mesh(singleton(name)).lift(constant.clone()).unwrap() else {
                panic!("expected an array");
            };
            array
        };
        // A copy serves as the source of another placement only after its transfer completes, and placements never
        // wait for it, so the test waits here.
        lift("q").block_until_ready().unwrap();
        let renamed = (0..16).map(|index| buffer(&lift(&format!("q{index}")))).collect::<Vec<_>>();
        assert!(renamed.iter().all(|placed| Arc::ptr_eq(placed, &compiled[0])));
        let mesh = singleton("r");
        let sharding = Sharding::replicated(mesh.logical_mesh().clone(), 0);
        let relabeled = lift("q0").reshard_on_devices(&session, &mesh, &sharding, false).unwrap();
        assert!(Arc::ptr_eq(&buffer(&relabeled), &compiled[0]));
    }

    #[test]
    fn test_stateful_compiled_function_compile_rejects_duplicate_reference_captures() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let array_type = replicated_scalar_type(&mesh, DataType::F32);
        let reference = ArrayReference::new(
            Array::from_host_buffer(&session, array_type.clone(), mesh.clone(), None, 1.0f32.to_ne_bytes().as_slice())
                .unwrap(),
        );
        let result = StatefulCompiledFunction::<Type, Type>::compile(
            |_, captures, _| captures[0].read().map_err(Into::into),
            vec![
                Value::Reference(Reference::new(reference.clone(), session.clone())),
                Value::Reference(Reference::new(reference, session.clone())),
            ],
            Type::Array(array_type),
            &session,
            CompilationOptions::new(mesh),
        );
        assert!(matches!(
            result,
            Err(Error::Core(core_error)) if matches!(
                core_error.as_ref(),
                CoreError::Program(ProgramError::InvalidArgument { message })
                    if *message == "capture 1 and capture 0 bind the same reference allocation",
            ),
        ));
    }

    #[test]
    fn test_staged_function_stage() {
        // Staging traces the function without building an executable, and it holds a replicated capture as a session
        // constant rather than as a runtime capture.
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let input_type = replicated_scalar_type(&mesh, DataType::F32);
        let bias =
            Array::from_host_buffer(&session, input_type.clone(), mesh.clone(), None, 0.25f32.to_ne_bytes().as_slice())
                .unwrap();
        let staged: StagedFunction<ArrayType, ArrayType> = StagedFunction::stage(
            |_, captures, x| Ok(x + captures[0].clone()),
            vec![bias],
            input_type,
            CompilationOptions::new(mesh),
        )
        .unwrap();
        assert_eq!(session.cached_program_count(), 0);
        assert_eq!(staged.source_program().captures().len(), 0);
        assert_eq!(
            staged.source_program().to_program_with_lifted_captures().unwrap().to_string(),
            indoc! {"
                lambda %0:f32[][sharding={mesh<['x'=1:auto]>, []}] .
                let %1:f32[] = const session:f32[]
                    %2:f32[][sharding={mesh<['x'=1:auto]>, []}] = add %0 %1
                in (%2)"},
        );
    }

    #[test]
    fn test_staged_function_source_program() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let staged: StagedFunction<ArrayType, ArrayType> =
            stage(|x| x.sin().unwrap(), replicated_vector_type(&mesh, 4), CompilationOptions::new(mesh.clone()))
                .unwrap();
        assert_eq!(
            staged.source_program().program().to_string(),
            indoc! {"
                lambda %0:f32[4][sharding={mesh<['x'=1:auto]>, [{}]}] .
                let %1:f32[4][sharding={mesh<['x'=1:auto]>, [{}]}] = sin %0
                in (%1)"},
        );
    }

    #[test]
    fn test_staged_function_input_structure() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let input_type = replicated_scalar_type(&mesh, DataType::F32);
        let staged: StagedFunction<(ArrayType, ArrayType), ArrayType> =
            stage(|(input, _)| input, (input_type.clone(), input_type.clone()), CompilationOptions::new(mesh)).unwrap();

        assert_eq!(staged.input_structure(), &(input_type.clone(), input_type).parameter_structure());
    }

    #[test]
    fn test_staged_function_output_structure() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let input_type = replicated_scalar_type(&mesh, DataType::F32);
        let staged: StagedFunction<ArrayType, (ArrayType, ArrayType)> = stage(
            |input: ArrayCompilationTracer| (input.clone(), input.sin().unwrap()),
            input_type.clone(),
            CompilationOptions::new(mesh),
        )
        .unwrap();

        assert_eq!(staged.output_structure(), &(input_type.clone(), input_type).parameter_structure());
    }

    #[test]
    fn test_staged_function_call() {
        // A staged function with a capture that is never compiled itself can be called inside an outer `compile`,
        // which imports its replicated capture as a session constant of the outer program. Only the outer program is
        // compiled.
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();

        let sharding = Sharding::replicated(mesh.logical_mesh().clone(), 0);
        let input_type = ArrayType::new(DataType::F32, Shape::new(Vec::new())).with_sharding(sharding).unwrap();
        let bias = Array::from_host_buffer(
            &session,
            input_type.clone(),
            mesh.clone(),
            None,
            values_to_bytes::<f32>(&[0.25]).as_slice(),
        )
        .unwrap();
        let inner: StagedFunction<ArrayType, ArrayType> = StagedFunction::stage(
            |_, captures, x| Ok((x + captures[0].clone()).sin().unwrap()),
            vec![bias],
            input_type.clone(),
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        assert_eq!(session.cached_program_count(), 0, "staging the inner function must not compile it");

        let outer: CompiledFunction<ArrayType, ArrayType> = compile(
            move |x| inner.call(x).unwrap().cos().unwrap(),
            input_type.clone(),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        assert_eq!(session.cached_program_count(), 1, "only the outer program should be compiled");
        assert_eq!(captured_arrays(&outer), (0, 1));

        let input_value = 0.5f32;
        let input = Array::from_host_buffer(
            &session,
            input_type,
            mesh.clone(),
            None,
            values_to_bytes::<f32>([input_value].as_slice()).as_slice(),
        )
        .unwrap();
        let observed = read_first_shard::<f32>(client, &outer.executable().execute(&session, input).unwrap());
        assert_eq!(observed.len(), 1);
        let expected = (input_value + 0.25).sin().cos();
        assert!((observed[0] - expected).abs() < 1e-5, "expected cos(sin(x + bias)) = {expected}, got {}", observed[0]);
    }

    #[test]
    fn test_staged_function_call_twice_in_one_function() {
        // Two calls of one staged function inside one compiled function compute `g(x) = sin(x) + sin(x) = 2 sin(x)`.
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();

        let sharding = Sharding::replicated(mesh.logical_mesh().clone(), 0);
        let input_type = ArrayType::new(DataType::F32, Shape::new(Vec::new())).with_sharding(sharding).unwrap();

        let inner: StagedFunction<ArrayType, ArrayType> =
            stage(|x| x.sin().unwrap(), input_type.clone(), CompilationOptions::new(mesh.clone())).unwrap();
        let outer: CompiledFunction<ArrayType, ArrayType> = compile(
            move |x| inner.call(x.clone()).unwrap() + inner.call(x).unwrap(),
            input_type.clone(),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();

        let point = 0.5f32;
        let input = Array::from_host_buffer(
            &session,
            input_type,
            mesh,
            None,
            values_to_bytes::<f32>([point].as_slice()).as_slice(),
        )
        .unwrap();
        let observed = read_first_shard::<f32>(client, &outer.executable().execute(&session, input).unwrap());
        assert_eq!(observed.len(), 1);
        let expected = 2.0 * point.sin();
        assert!((observed[0] - expected).abs() < 1e-5, "expected 2*sin({point}) = {expected}, got {}", observed[0]);
    }

    #[test]
    fn test_staged_function_call_in_context() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let array_type = ArrayType::scalar(DataType::F32);
        let capture =
            Array::from_host_buffer(&session, array_type.clone(), mesh.clone(), None, 7f32.to_ne_bytes().as_slice())
                .unwrap();
        let inner: StagedFunction<(), ArrayType> = StagedFunction::stage(
            |_, mut captures, ()| Ok(captures.remove(0)),
            vec![capture],
            (),
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        assert_eq!(
            inner.source_program().to_program_with_lifted_captures().unwrap().to_string(),
            indoc! {"
                lambda  .
                let %0:f32[] = const session:f32[]
                in (%0)"},
        );

        let outer = CoreStagedFunction::<Session, Type, (Type, Type)>::stage(
            |_, _, input| {
                // No input leaf can recover the enclosing trace when the callee has no public inputs.
                assert!(matches!(
                    inner.call::<ArrayCompilationTracer, _, _>(()),
                    Err(ProgramError::InvalidInputCount { expected: 1, actual: 0 }),
                ));
                let context = input.context();
                let typed = inner.call_in_context(context, ())?.into_value();
                let mut flat = inner.staged_program().call_in_context(context, Vec::new())?;
                Ok((typed, flat.remove(0)))
            },
            Vec::new(),
            Type::Array(array_type.clone()),
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let compiled = outer.lower(&session).unwrap().compile(&session).unwrap();
        let input = Value::Array(
            Array::from_host_buffer(&session, array_type, mesh, None, 1f32.to_ne_bytes().as_slice()).unwrap(),
        );
        let (Value::Array(typed), Value::Array(flat)) = compiled.executable().execute(&session, input).unwrap() else {
            panic!("capture-only calls must return arrays");
        };
        assert_eq!(read_first_shard::<f32>(client, &typed), vec![7.0]);
        assert_eq!(read_first_shard::<f32>(client, &flat), vec![7.0]);
    }

    #[test]
    fn test_staged_function_is_send_and_sync() {
        assert_send_sync::<StagedFunction<ArrayType, ArrayType>>();
    }

    #[test]
    fn test_staged_function_clone() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let staged: StagedFunction<ArrayType, ArrayType> =
            stage(|x| x.sin().unwrap(), replicated_vector_type(&mesh, 4), CompilationOptions::new(mesh.clone()))
                .unwrap();
        let clone = staged.clone();

        // A clone shares the staged program of the original rather than tracing or copying it.
        assert!(std::ptr::eq(staged.source_program(), clone.source_program()));
    }

    #[test]
    fn test_staged_function_from() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let array_type = replicated_vector_type(&mesh, 4);
        let function = CoreStagedFunction::<Session, Type, Type>::stage(
            |_, _, input| Ok(ValueProjection::<ArrayType>::into_projected(input)?.sin()?.into_value()),
            Vec::new(),
            Type::Array(array_type),
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let staged = StagedFunction::<ArrayType, ArrayType>::from(function);
        assert_eq!(
            staged.source_program().program().to_string(),
            indoc! {"
                lambda %0:f32[4][sharding={mesh<['x'=1:auto]>, [{}]}] .
                let %1:f32[4][sharding={mesh<['x'=1:auto]>, [{}]}] = sin %0
                in (%1)"},
        );
    }

    #[test]
    fn test_executable_function_mesh() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let input_type = replicated_scalar_type(&mesh, DataType::F32);
        let compiled: CompiledFunction<ArrayType, ArrayType> =
            compile(|input| input.sin().unwrap(), input_type, &session, CompilationOptions::new(mesh.clone())).unwrap();
        assert_eq!(compiled.executable().mesh(), &mesh);
    }

    #[test]
    fn test_executable_function_input_types() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let input_type = replicated_scalar_type(&mesh, DataType::F32);
        let unused_type = replicated_scalar_type(&mesh, DataType::I32);
        let executable: ExecutableFunction<(ArrayType, ArrayType), ArrayType> = compile(
            |(input, _)| input,
            (input_type.clone(), unused_type.clone()),
            &session,
            CompilationOptions::new(mesh),
        )
        .unwrap()
        .into_executable();

        assert_eq!(executable.input_types(), &[input_type, unused_type]);
    }

    #[test]
    fn test_executable_function_output_types() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let input_type = replicated_scalar_type(&mesh, DataType::F32);
        let executable: ExecutableFunction<ArrayType, (ArrayType, ArrayType)> = compile(
            |input: ArrayCompilationTracer| (input.clone(), input.sin().unwrap()),
            input_type.clone(),
            &session,
            CompilationOptions::new(mesh),
        )
        .unwrap()
        .into_executable();

        assert_eq!(executable.output_types(), &[input_type.clone(), input_type]);
    }

    #[test]
    fn test_executable_function_input_shardings() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let input_type = replicated_scalar_type(&mesh, DataType::F32);
        let unused_type = replicated_scalar_type(&mesh, DataType::I32);
        let executable: ExecutableFunction<(ArrayType, ArrayType), ArrayType> =
            compile(|(input, _)| input, (input_type, unused_type), &session, CompilationOptions::new(mesh.clone()))
                .unwrap()
                .into_executable();

        // The executable never reads the second input, so it receives it with no sharding.
        assert_eq!(
            executable.input_shardings(),
            vec![Some(Sharding::replicated(mesh.logical_mesh().clone(), 0)), None],
        );
    }

    #[test]
    fn test_executable_function_output_shardings() {
        let client = cpu_client(2);
        let mesh = two_device_mesh(client, MeshAxisType::Explicit);
        let session = Session::builder().client(client).build().unwrap();
        let sharded = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let options = CompilationOptions::new(mesh.clone()).with_output_shardings(vec![sharded.clone()]);
        let executable: ExecutableFunction<ArrayType, ArrayType> =
            compile(|x| x.sin().unwrap(), replicated_vector_type(&mesh, 4), &session, options)
                .unwrap()
                .into_executable();

        assert_eq!(executable.output_shardings(), &[sharded]);
    }

    #[test]
    fn test_executable_function_profile_guided_optimization() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder()
            .client(client)
            .profile_guided_optimization(ProfileGuidedOptimizationOptions::default())
            .without_profile_guided_client_validation()
            .build()
            .unwrap();
        let input_type = replicated_vector_type(&mesh, 2);
        let input = || {
            Array::from_host_buffer(
                &session,
                input_type.clone(),
                mesh.clone(),
                None,
                values_to_bytes::<f32>(&[0.5, 1.0]).as_slice(),
            )
            .unwrap()
        };
        let guided_options = CompilationOptions::new(mesh.clone())
            .with_profile_guided_optimization(ProfileGuidedOptimizationOptions::new(1, 2).unwrap());

        // A function follows a lifecycle only for a policy of its own options, whatever the policy of its session.
        let executable: ExecutableFunction<ArrayType, ArrayType> =
            compile(|x| x.sin().unwrap(), input_type.clone(), &session, CompilationOptions::new(mesh.clone()))
                .unwrap()
                .into_executable();
        assert!(executable.profile_guided_optimization().is_none());

        let executable: ExecutableFunction<ArrayType, ArrayType> =
            compile(|x| x.sin().unwrap(), input_type.clone(), &session, guided_options)
                .unwrap()
                .into_executable();
        let (phase, statistics) = executable.profile_guided_optimization().unwrap();
        assert!(matches!(phase, ProfileGuidedOptimizationPhase::Profiling { profile_attempts: 0, .. }));
        assert_eq!(statistics.executions(), 0);

        // Every execution goes through the lifecycle. The CPU client cannot profile, so the two attempts of the policy
        // fail and every execution executes the baseline.
        for _ in 0..3 {
            let output = read_first_shard::<f32>(client, &executable.execute(&session, input()).unwrap());
            assert!((output[0] - 0.5f32.sin()).abs() < 1e-5 && (output[1] - 1.0f32.sin()).abs() < 1e-5);
        }
        let (phase, statistics) = executable.clone().profile_guided_optimization().unwrap();
        assert!(matches!(
            phase,
            ProfileGuidedOptimizationPhase::Failed { profiles_collected: 0, profile_attempts: 2, .. },
        ));
        assert_eq!((statistics.executions(), statistics.baseline_executions()), (3, 3));
        assert_eq!((statistics.profile_attempts(), statistics.profiling_failures()), (2, 2));
    }

    #[test]
    fn test_executable_function_execute() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();

        let input_type = replicated_vector_type(&mesh, 1);
        let executable: ExecutableFunction<ArrayType, ArrayType> =
            compile(|input| input.sin().unwrap(), input_type.clone(), &session, CompilationOptions::new(mesh.clone()))
                .unwrap()
                .into_executable();
        let input =
            Array::from_host_buffer(&session, input_type, mesh, None, values_to_bytes::<f32>(&[0.5]).as_slice())
                .unwrap();

        let output = executable.execute(&session, input).unwrap();

        assert!((read_first_shard::<f32>(client, &output)[0] - 0.5f32.sin()).abs() < 1e-5);
    }

    #[test]
    fn test_executable_function_execute_rejects_foreign_client() {
        let client = execution_client();
        let other_client = other_cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let other_session = Session::builder().client(other_client).build().unwrap();
        let input_type = replicated_vector_type(&mesh, 1);
        let executable: ExecutableFunction<ArrayType, ArrayType> =
            compile(|input| input.sin().unwrap(), input_type.clone(), &session, CompilationOptions::new(mesh.clone()))
                .unwrap()
                .into_executable();
        let input =
            Array::from_host_buffer(&session, input_type, mesh, None, values_to_bytes::<f32>(&[0.5]).as_slice())
                .unwrap();

        assert!(matches!(
            executable.execute(&other_session, input),
            Err(Error::Execution(ExecutionError::ExecutableClientMismatch)),
        ));
    }

    #[test]
    fn test_executable_function_execute_across_threads() {
        assert_send_sync::<ExecutableFunction<ArrayType, ArrayType>>();

        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let input_type = replicated_vector_type(&mesh, 1);
        let executable: ExecutableFunction<ArrayType, ArrayType> =
            compile(|input| input.sin().unwrap(), input_type.clone(), &session, CompilationOptions::new(mesh.clone()))
                .unwrap()
                .into_executable();
        let input =
            Array::from_host_buffer(&session, input_type, mesh, None, values_to_bytes::<f32>(&[0.5]).as_slice())
                .unwrap();

        let output =
            std::thread::scope(|scope| scope.spawn(move || executable.execute(&session, input)).join().unwrap())
                .unwrap();
        assert!((read_first_shard::<f32>(client, &output)[0] - 0.5f32.sin()).abs() < 1e-5);
    }

    #[test]
    fn test_executable_function_execute_reshards_mismatched_inputs() {
        let client = cpu_client(2);
        let mesh = two_device_mesh(client, MeshAxisType::Auto);
        let session = Session::builder().client(client).build().unwrap();

        // The executable expects an input sharded along `x` across both devices, but the caller passes a fully
        // replicated array, which `ExecutableFunction::execute` silently reshards before executing.
        let shape = Shape::new(vec![Dimension::Static(4)]);
        let sharded = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let replicated = Sharding::replicated(mesh.logical_mesh().clone(), 1);
        let replicated_input_type = ArrayType::new(DataType::F32, shape).with_sharding(replicated).unwrap();
        let options = CompilationOptions::new(mesh.clone()).with_input_shardings(vec![sharded.clone()]);
        let compiled: CompiledFunction<ArrayType, ArrayType> =
            compile(|x| x.sin().unwrap(), replicated_input_type.clone(), &session, options).unwrap();

        let values = [0.0f32, 0.5, 1.0, 1.5];
        let source = Array::from_host_buffer(
            &session,
            replicated_input_type,
            mesh.clone(),
            None,
            values_to_bytes::<f32>(&values).as_slice(),
        )
        .unwrap();
        let output = compiled.executable().execute(&session, source).unwrap();
        assert_eq!(output.sharding(), &sharded);

        let observed = read_sharded_f32_array(&output);
        assert_eq!(observed.len(), values.len());
        assert!(observed.iter().zip(values).all(|(observed, value)| (observed - value.sin()).abs() < 1e-5));
    }

    #[test]
    fn test_executable_function_execute_async() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let input_type = replicated_vector_type(&mesh, 1);
        let executable: ExecutableFunction<ArrayType, ArrayType> =
            compile(|input| input.sin().unwrap(), input_type.clone(), &session, CompilationOptions::new(mesh.clone()))
                .unwrap()
                .into_executable();
        let input =
            Array::from_host_buffer(&session, input_type, mesh, None, values_to_bytes::<f32>(&[0.5]).as_slice())
                .unwrap();

        let execution = executable.execute_async(&session, input).unwrap();
        execution.fence().block_until_ready().unwrap();
        let output = execution.into_output();
        assert!((read_first_shard::<f32>(client, &output)[0] - 0.5f32.sin()).abs() < 1e-5);
    }

    #[test]
    fn test_executable_function_execute_async_rejects_foreign_client() {
        let client = execution_client();
        let other_client = other_cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let other_session = Session::builder().client(other_client).build().unwrap();
        let input_type = replicated_vector_type(&mesh, 1);
        let executable: ExecutableFunction<ArrayType, ArrayType> =
            compile(|input| input.sin().unwrap(), input_type.clone(), &session, CompilationOptions::new(mesh.clone()))
                .unwrap()
                .into_executable();
        let input =
            Array::from_host_buffer(&session, input_type, mesh, None, values_to_bytes::<f32>(&[0.5]).as_slice())
                .unwrap();

        assert!(matches!(
            executable.execute_async(&other_session, input),
            Err(Error::Execution(ExecutionError::ExecutableClientMismatch)),
        ));
    }

    #[test]
    fn test_executable_function_execute_async_rejects_stateful_executables() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let array_type = replicated_scalar_type(&mesh, DataType::F32);
        let compiled = compile_statefully::<Type, Type, _>(
            |reference| reference.read().map_err(Into::into),
            Type::Reference(ReferenceType::new(array_type.clone())),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();

        // A stateful compilation produces an ordinary runtime executable over the same flat signature, so the
        // asynchronous entry point for arrays is reachable and must refuse the holder transaction up front rather
        // than enqueueing an execution whose hidden final state outputs nothing would publish.
        let executable: ExecutableFunction<ArrayType, ArrayType> =
            ExecutableFunction { function: compiled.executable().clone() };
        let input = Array::from_host_buffer(&session, array_type, mesh, None, 7.0f32.to_ne_bytes().as_slice()).unwrap();
        assert!(matches!(
            executable.execute_async(&session, input),
            Err(Error::Execution(ExecutionError::StatefulInvocationRequired)),
        ));
    }

    #[test]
    fn test_executable_function_execute_async_non_blocking_on_profile_guided_functions() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder()
            .client(client)
            .profile_guided_optimization(ProfileGuidedOptimizationOptions::default())
            .without_profile_guided_client_validation()
            .build()
            .unwrap();
        let input_type = replicated_vector_type(&mesh, 2);
        let guided_options = CompilationOptions::new(mesh.clone())
            .with_profile_guided_optimization(ProfileGuidedOptimizationOptions::new(1, 2).unwrap());
        let executable: ExecutableFunction<ArrayType, ArrayType> =
            compile(|x| x.sin().unwrap(), input_type.clone(), &session, guided_options)
                .unwrap()
                .into_executable();

        // Asynchronous submission on a profile-guided function submits the active executable without blocking for
        // device completion and without claiming a warmup or profiling slot. A `HostToDeviceTransferManager` buffer
        // whose fill is deferred returns an `Execution` before its host bytes are transferred.
        let pjrt_device = client.addressable_devices().unwrap()[0].clone();
        let manager = client
            .host_to_device_transfer_manager(
                vec![BufferSpecification::new(BufferType::F32, [2])],
                pjrt_device.default_memory().unwrap(),
            )
            .unwrap();
        let deferred_buffer = manager.retrieve_buffer(0).unwrap();
        let deferred_input =
            Array::from_addressable_buffers(&session, input_type, mesh, None, vec![deferred_buffer]).unwrap();
        let execution = executable.execute_async(&session, deferred_input).unwrap();
        let (_, statistics) = executable.profile_guided_optimization().unwrap();
        assert_eq!(statistics.executions(), 1);
        assert_eq!(statistics.baseline_executions(), 1);
        assert_eq!(statistics.warmup_executions(), 0);
        assert_eq!(statistics.profile_attempts(), 0);

        manager
            .transfer_data(0, Arc::new(values_to_bytes::<f32>(&[0.5, 1.0])), 0, true)
            .unwrap()
            .r#await()
            .unwrap();
        let output = execution.block_until_ready().unwrap();
        let actual = read_first_shard::<f32>(client, &output);
        assert!((actual[0] - 0.5f32.sin()).abs() < 1e-5 && (actual[1] - 1.0f32.sin()).abs() < 1e-5);
    }

    #[test]
    fn test_executable_function_execute_async_retains_zero_output_completion() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();

        let input_type = replicated_vector_type(&mesh, 1);
        let compiled: CompiledFunction<ArrayType, ()> =
            compile(|_| (), input_type.clone(), &session, CompilationOptions::new(mesh.clone())).unwrap();
        let input =
            Array::from_host_buffer(&session, input_type, mesh, None, values_to_bytes::<f32>(&[1.0]).as_slice())
                .unwrap();

        let execution = compiled.executable().execute_async(&session, input).unwrap();
        assert_eq!(execution.output(), &());
        execution.fence().block_until_ready().unwrap();
        execution.block_until_ready().unwrap();
    }

    #[test]
    fn test_executable_function_execute_with_profiling_and_collect_feedback_directed_profile() {
        let client = cpu_client(2);
        let single_device = Device::from_pjrt(client.addressable_devices().unwrap()[0].clone()).unwrap();
        let other_device = Device::from_pjrt(client.addressable_devices().unwrap()[1].clone()).unwrap();
        let mesh = DeviceMesh::new(
            LogicalMesh::new(vec![MeshAxis::new("x", 1, MeshAxisType::Auto).unwrap()]).unwrap(),
            vec![single_device],
        )
        .unwrap();
        let other_mesh = DeviceMesh::new(
            LogicalMesh::new(vec![MeshAxis::new("x", 1, MeshAxisType::Auto).unwrap()]).unwrap(),
            vec![other_device],
        )
        .unwrap();
        let ordinary_session = Session::builder().client(client).build().unwrap();
        let bypass_session = Session::builder()
            .client(client)
            .profile_guided_optimization(ProfileGuidedOptimizationOptions::default())
            .without_profile_guided_client_validation()
            .build()
            .unwrap();
        let foreign_session = Session::builder().client(other_cpu_client(1)).build().unwrap();
        let input_type = replicated_vector_type(&mesh, 2);
        let make_input = || {
            Array::from_host_buffer(
                &bypass_session,
                input_type.clone(),
                mesh.clone(),
                None,
                values_to_bytes::<f32>(&[0.5, 1.0]),
            )
            .unwrap()
        };
        let baseline: CompiledFunction<ArrayType, ArrayType> =
            compile(|x| x.sin().unwrap(), input_type.clone(), &bypass_session, CompilationOptions::new(mesh.clone()))
                .unwrap();

        // 1. Admission checks: foreign client, ordinary non-GPU client, guided function, already-profiled function,
        //    and multi-process mesh are all rejected before execution or input consumption.
        assert!(matches!(
            baseline.execute_with_profiling(&foreign_session, make_input()),
            Err(Error::Execution(ExecutionError::ExecutableClientMismatch)),
        ));
        assert!(matches!(
            baseline.execute_with_profiling(&ordinary_session, make_input()),
            Err(Error::Compilation(CompilationError::InvalidOptions { reason }))
                if reason == "profile-guided optimization requires a CUDA or ROCm PJRT platform, but found `cpu`",
        ));
        let guided = baseline
            .profile_guided(&bypass_session, ProfileGuidedOptimizationOptions::new(1, 2).unwrap())
            .unwrap();
        assert!(matches!(
            guided.execute_with_profiling(&bypass_session, make_input()),
            Err(Error::Compilation(CompilationError::InvalidOptions { reason }))
                if reason == "the function already follows a profile-guided optimization lifecycle",
        ));

        let mut cost_entry = Vec::new();
        prost::encoding::string::encode(1, &"sine.1".to_string(), &mut cost_entry);
        prost::encoding::double::encode(2, &1.0f64, &mut cost_entry);
        let mut proto = Vec::new();
        prost::encoding::bytes::encode(1, &cost_entry, &mut proto);
        let profiled: CompiledFunction<ArrayType, ArrayType> = compile(
            |x| x.sin().unwrap(),
            input_type.clone(),
            &bypass_session,
            CompilationOptions::new(mesh.clone()).with_feedback_directed_profile(FeedbackDirectedProfile::new(proto)),
        )
        .unwrap();
        assert!(profiled.executable().compiled_program().has_feedback_directed_profile());
        assert!(matches!(
            profiled.execute_with_profiling(&bypass_session, make_input()),
            Err(Error::Compilation(CompilationError::InvalidOptions { reason }))
                if reason == "profile-guided optimization requires an unprofiled baseline",
        ));

        // 2. Two-device independent pending execution non-blocking check: an unfulfilled deferred execution on
        //    `other_device` does not block `execute_with_profiling` on `single_device`.
        let other_type = replicated_vector_type(&other_mesh, 2);
        let other_compiled: CompiledFunction<ArrayType, ArrayType> = compile(
            |x| x.sin().unwrap(),
            other_type.clone(),
            &bypass_session,
            CompilationOptions::new(other_mesh.clone()),
        )
        .unwrap();
        let other_pjrt = client.addressable_devices().unwrap()[1].clone();
        let other_manager = client
            .host_to_device_transfer_manager(
                vec![BufferSpecification::new(BufferType::F32, [2])],
                other_pjrt.default_memory().unwrap(),
            )
            .unwrap();
        let other_deferred_buf = other_manager.retrieve_buffer(0).unwrap();
        let other_deferred_in =
            Array::from_addressable_buffers(&bypass_session, other_type, other_mesh, None, vec![other_deferred_buf])
                .unwrap();
        let other_pending = other_compiled.executable().execute_async(&bypass_session, other_deferred_in).unwrap();

        let (output, profile_result) = baseline.execute_with_profiling(&bypass_session, make_input()).unwrap();
        let actual = read_first_shard::<f32>(client, &output);
        assert!((actual[0] - 0.5f32.sin()).abs() < 1e-5);
        assert!(matches!(profile_result, Err(Error::Pjrt(PjrtError::Unimplemented { .. }))));

        other_manager
            .transfer_data(0, Arc::new(values_to_bytes::<f32>(&[0.5, 1.0])), 0, true)
            .unwrap()
            .r#await()
            .unwrap();
        let _ = other_pending.block_until_ready().unwrap();

        // 3. Zero-output deferred failure propagation: `execute_with_profiling` awaits `block_until_ready()` on every
        //    path, so a failed execution fence on a read input of a `()`-output function surfaces as `Err(...)`.
        let zero_out: CompiledFunction<ArrayType, ()> = compile(
            |x| {
                let _ = x.sin().unwrap();
            },
            input_type.clone(),
            &bypass_session,
            CompilationOptions::new(mesh.clone()).with_keep_unused(true),
        )
        .unwrap();
        let (fail_event, fail_promise) = client.event(()).unwrap();
        fail_promise.set(Some(PjrtError::internal("zero-output input fence failed"))).unwrap();
        let failed_input = make_input().with_execution_fence(ExecutionFence::new(vec![fail_event]));
        assert!(matches!(
            zero_out.execute_with_profiling(&bypass_session, failed_input),
            Err(Error::Pjrt(PjrtError::Internal { message, .. })) if message == "zero-output input fence failed",
        ));

        // 4. `collect_feedback_directed_profile` consumes at most one execution per yielded item: 2 warmups + 3
        //    profiled attempts = 5 items consumed, leaving trailing items untouched when attempts are exhausted.
        let yielded = AtomicUsize::new(0);
        let options = ProfileGuidedOptimizationOptions::new(2, 3).unwrap().with_warmup_executions(2);
        let stream = std::iter::from_fn(|| {
            yielded.fetch_add(1, Ordering::SeqCst);
            Some(make_input())
        })
        .take(10);
        assert!(matches!(
            baseline.collect_feedback_directed_profile(&bypass_session, options, stream),
            Err(Error::Compilation(CompilationError::ProfileCollectionFailed { reason }))
                if reason.starts_with(
                    "collected 0 successful profile(s), fewer than the required 2 after exhausting 3 attempt(s)",
                ),
        ));
        assert_eq!(yielded.load(Ordering::SeqCst), 5);

        // 5. The largest profile count reserves nothing before `inputs` yields, so empty `inputs` report an error.
        let options = ProfileGuidedOptimizationOptions::new(usize::MAX, usize::MAX).unwrap().with_warmup_executions(0);
        assert_eq!(
            baseline.collect_feedback_directed_profile(&bypass_session, options, std::iter::empty()).map(|_| ()),
            Err(Error::from(ProgramError::InvalidArgument {
                message: format!(
                    "`inputs` ended after collecting 0 of {} required feedback-directed profile(s)",
                    usize::MAX,
                ),
            })),
        );
    }

    #[cfg(feature = "cuda-13")]
    #[test]
    fn test_compiled_function_collect_feedback_directed_profile_aot_roundtrip_on_cuda() {
        let client = cuda_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let input_type = replicated_vector_type(&mesh, 8);
        let values = [0.25f32, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0];
        let make_input = || {
            Array::from_host_buffer(&session, input_type.clone(), mesh.clone(), None, values_to_bytes::<f32>(&values))
                .unwrap()
        };

        let baseline: CompiledFunction<ArrayType, ArrayType> = compile(
            |x| (x.clone() * x).sin().unwrap(),
            input_type.clone(),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        assert!(!baseline.executable().compiled_program().has_feedback_directed_profile());

        let options = ProfileGuidedOptimizationOptions::new(2, 4).unwrap().with_profile_version(9);
        let collected =
            baseline.collect_feedback_directed_profile(&session, options, (0..3).map(|_| make_input())).unwrap();
        assert!(!collected.bytes().is_empty());
        assert_eq!(collected.version(), 9);

        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("aot_profile.pb");
        collected.write_to_file(&path).unwrap();
        let restored = FeedbackDirectedProfile::from_file(&path).unwrap().with_version(9);
        assert_eq!(restored, collected);

        let optimized: CompiledFunction<ArrayType, ArrayType> = compile(
            |x| (x.clone() * x).sin().unwrap(),
            input_type.clone(),
            &session,
            CompilationOptions::new(mesh.clone()).with_feedback_directed_profile(restored),
        )
        .unwrap();
        assert!(optimized.executable().compiled_program().has_feedback_directed_profile());
        let actual = read_first_shard::<f32>(client, &optimized.executable().execute(&session, make_input()).unwrap());
        for (got, value) in actual.iter().zip(values) {
            assert!((got - (value * value).sin()).abs() < 1e-5);
        }
    }

    #[test]
    fn test_executable_function_clone() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let input_type = replicated_vector_type(&mesh, 2);
        let executable: ExecutableFunction<ArrayType, ArrayType> =
            compile(|input| input.sin().unwrap(), input_type.clone(), &session, CompilationOptions::new(mesh.clone()))
                .unwrap()
                .into_executable();
        let clone = executable.clone();
        let input =
            Array::from_host_buffer(&session, input_type, mesh, None, values_to_bytes::<f32>(&[0.0, 0.5]).as_slice())
                .unwrap();

        // A clone executes the same program as the original.
        assert_eq!(
            read_first_shard::<f32>(client, &clone.execute(&session, input.clone()).unwrap()),
            read_first_shard::<f32>(client, &executable.execute(&session, input).unwrap()),
        );
    }

    #[test]
    fn test_executable_function_from() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let input_type = replicated_vector_type(&mesh, 2);
        let compiled: CompiledFunction<ArrayType, ArrayType> = compile(
            |input: ArrayCompilationTracer| input.clone() + input,
            input_type.clone(),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let executable = ExecutableFunction::<ArrayType, ArrayType>::from(compiled.function.executable().clone());
        let input =
            Array::from_host_buffer(&session, input_type, mesh, None, values_to_bytes::<f32>(&[1.0, 2.0]).as_slice())
                .unwrap();
        assert_eq!(read_first_shard::<f32>(client, &executable.execute(&session, input).unwrap()), vec![2.0, 4.0]);
    }

    #[test]
    fn test_session_compile_staged_function() {
        // Staging alone must not build a PJRT executable, and compiling the staged handle afterwards must match a
        // direct `compile` of the same closure numerically.
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();

        let sharding = Sharding::replicated(mesh.logical_mesh().clone(), 0);
        let input_type = ArrayType::new(DataType::F32, Shape::new(Vec::new())).with_sharding(sharding).unwrap();

        let staged: StagedFunction<ArrayType, ArrayType> =
            stage(|x| x.sin().unwrap(), input_type.clone(), CompilationOptions::new(mesh.clone())).unwrap();
        assert_eq!(session.cached_program_count(), 0, "staging must not compile a PJRT executable");

        let staged_compiled = session.compile_staged_function(staged).unwrap();
        assert_eq!(
            session.cached_program_count(),
            1,
            "compiling the staged handle should build exactly one executable"
        );

        let direct: CompiledFunction<ArrayType, ArrayType> =
            compile(|x| x.sin().unwrap(), input_type.clone(), &session, CompilationOptions::new(mesh.clone())).unwrap();

        let input_value = 0.5f32;
        let make_input = || {
            Array::from_host_buffer(
                &session,
                input_type.clone(),
                mesh.clone(),
                None,
                values_to_bytes::<f32>([input_value].as_slice()).as_slice(),
            )
            .unwrap()
        };
        let staged_output =
            read_first_shard::<f32>(client, &staged_compiled.executable().execute(&session, make_input()).unwrap());
        let direct_output =
            read_first_shard::<f32>(client, &direct.executable().execute(&session, make_input()).unwrap());
        assert_eq!(staged_output, direct_output);
        assert!((staged_output[0] - input_value.sin()).abs() < 1e-6);
    }

    #[test]
    fn test_session_replace_executable_program() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let input_type = replicated_vector_type(&mesh, 1);
        let compiled: CompiledFunction<ArrayType, ArrayType> =
            compile(|input| input.sin().unwrap(), input_type.clone(), &session, CompilationOptions::new(mesh.clone()))
                .unwrap();
        let program = Arc::new(session.compile_program(compiled.function.lowered().lowered_program()).unwrap());
        let replaced = session.replace_executable_program(&compiled.executable(), program).unwrap();
        let input =
            Array::from_host_buffer(&session, input_type, mesh, None, values_to_bytes::<f32>(&[0.5]).as_slice())
                .unwrap();
        let output = replaced.execute(&session, input).unwrap();
        assert!((read_first_shard::<f32>(client, &output)[0] - 0.5f32.sin()).abs() < 1e-5);
    }

    #[test]
    fn test_session_replace_executable_program_rejects_programs_of_another_client() {
        let client = execution_client();
        let other_client = other_cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let other_mesh = domain_mesh(other_client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let other_session = Session::builder().client(other_client).build().unwrap();
        let input_type = replicated_vector_type(&mesh, 1);
        let executable: ExecutableFunction<ArrayType, ArrayType> =
            compile(|input| input.sin().unwrap(), input_type, &session, CompilationOptions::new(mesh))
                .unwrap()
                .into_executable();
        let other_input_type = replicated_vector_type(&other_mesh, 1);
        let other_executable: ExecutableFunction<ArrayType, ArrayType> = compile(
            |input| input.sin().unwrap(),
            other_input_type,
            &other_session,
            CompilationOptions::new(other_mesh),
        )
        .unwrap()
        .into_executable();

        assert!(matches!(
            session.replace_executable_program(
                &executable,
                Arc::new(other_executable.function.compiled_program().clone())
            ),
            Err(Error::Execution(ExecutionError::ExecutableClientMismatch)),
        ));
        assert!(matches!(
            other_session.replace_executable_program(
                &executable,
                Arc::new(other_executable.function.compiled_program().clone()),
            ),
            Err(Error::Execution(ExecutionError::ExecutableClientMismatch)),
        ));
    }

    #[test]
    fn test_session_replace_executable_program_rejects_incompatible_output_layouts() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let options = CompilationOptions::new(mesh)
            .with_automatic_input_layouts(vec![true])
            .with_automatic_output_layouts(vec![true]);
        let staged =
            stage::<ArrayType, ArrayType, _>(|input| input, ArrayType::new_static(DataType::F32, [2, 3]), options)
                .unwrap();
        let compiled = session.compile_staged_function(staged).unwrap();
        let lowered = compiled.function.lowered().lowered_program().clone();
        let compile_with_layout = |order: [usize; 2]| {
            let layout = Layout::Tiled(TiledLayout::new(order.to_vec(), Vec::new()));
            let shape = BufferSpecification::with_layout(BufferType::F32, [2, 3], layout.to_pjrt().unwrap())
                .proto()
                .unwrap();
            let mut options = lowered.invocation().pjrt_compilation_options().clone();
            options.argument_layouts = vec![shape.clone()];
            options.executable_build_options.as_mut().unwrap().result_shape = Some(shape);
            (
                layout,
                Arc::new(session.compile_program(&lowered.clone().with_pjrt_compilation_options(options)).unwrap()),
            )
        };
        let (row_major, current_program) = compile_with_layout([1, 0]);
        let (column_major, replacement_program) = compile_with_layout([0, 1]);
        assert_eq!(current_program.output_types()[0].layout(), Some(&row_major));
        assert_eq!(replacement_program.output_types()[0].layout(), Some(&column_major));

        let executable: ExecutableFunction<ArrayType, ArrayType> = ExecutableFunction {
            function: compiled.executable().function.with_compiled_program(Arc::clone(&current_program)),
        };

        // A replacement with matching invocation contract and output layouts is accepted.
        let replaced = session.replace_executable_program(&executable, current_program).unwrap();
        assert_eq!(replaced.output_types()[0].layout(), Some(&row_major));

        // A replacement with the same invocation contract but a different resolved output layout is rejected.
        assert!(matches!(
            session.replace_executable_program(&executable, replacement_program),
            Err(Error::Compilation(CompilationError::IncompatibleExecutable { reason }))
                if reason == "replacement executable has incompatible output layouts",
        ));
    }

    #[test]
    fn test_compiled_function_is_send_and_sync() {
        assert_send_sync::<CompiledFunction<ArrayType, ArrayType>>();
    }

    #[test]
    fn test_compiled_function_compile() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();

        let input_type = replicated_vector_type(&mesh, 4);
        let bias = Array::from_host_buffer(
            &session,
            input_type.clone(),
            mesh.clone(),
            None,
            values_to_bytes::<f32>(&[2.0, 2.0, 2.0, 2.0]).as_slice(),
        )
        .unwrap();

        let compiled: CompiledFunction<ArrayType, ArrayType> = CompiledFunction::compile(
            |_, captures, x| Ok(x + captures[0].clone()),
            vec![bias],
            input_type.clone(),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();

        assert_eq!(captured_arrays(&compiled), (0, 1));
        assert_eq!(
            compiled.source_program().to_program_with_lifted_captures().unwrap().to_string(),
            indoc! {"
                lambda %0:f32[4][sharding={mesh<['x'=1:auto]>, [{}]}] .
                let %1:f32[4] = const session:f32[4]
                    %2:f32[4][sharding={mesh<['x'=1:auto]>, [{}]}] = add %0 %1
                in (%2)"},
        );

        let input = Array::from_host_buffer(
            &session,
            input_type,
            mesh.clone(),
            None,
            values_to_bytes::<f32>(&[1.0, 2.0, 3.0, 4.0]).as_slice(),
        )
        .unwrap();
        let output = compiled.executable().execute(&session, input).unwrap();

        assert_eq!(read_first_shard::<f32>(client, &output), vec![3.0, 4.0, 5.0, 6.0]);
    }

    #[test]
    fn test_compiled_function_compile_propagates_function_errors() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let result: Result<CompiledFunction<ArrayType, ArrayType>, Error> = CompiledFunction::compile(
            |_, _, _| Err(ProgramError::InvalidArgument { message: "rejected input".to_owned() }.into()),
            Vec::new(),
            replicated_vector_type(&mesh, 2),
            &session,
            CompilationOptions::new(mesh),
        );
        assert!(matches!(
            result,
            Err(Error::Core(core_error)) if matches!(
                core_error.as_ref(),
                CoreError::Program(ProgramError::InvalidArgument { message }) if message == "rejected input",
            ),
        ));
    }

    #[test]
    fn test_compiled_function_compile_broadcasts_scalar_capture() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let scalar_type = replicated_scalar_type(&mesh, DataType::F32);
        let input_type = ArrayType::new_static(DataType::F32, [2, 3])
            .with_sharding(Sharding::replicated(mesh.logical_mesh().clone(), 2))
            .unwrap();
        let value =
            Array::from_host_buffer(&session, scalar_type, mesh.clone(), None, values_to_bytes(&[4f32]).as_slice())
                .unwrap();
        let compiled: CompiledFunction<ArrayType, ArrayType> = CompiledFunction::compile(
            |_, captures, exemplar| Ok(captures[0].broadcast(exemplar.r#type().into_owned(), &[]).unwrap()),
            vec![value],
            input_type.clone(),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        assert_eq!(captured_arrays(&compiled), (0, 1));
        assert_eq!(
            compiled.source_program().to_program_with_lifted_captures().unwrap().to_string(),
            indoc! {"
                lambda %0:f32[2, 3][sharding={mesh<['x'=1:auto]>, [{}, {}]}] .
                let %1:f32[] = const session:f32[]
                    %2:f32[2, 3][sharding={mesh<['x'=1:auto]>, [{}, {}]}] = \
                        broadcast [output_type=f32[2, 3][sharding={mesh<['x'=1:auto]>, [{}, {}]}], output_axes=[]] %1
                in (%2)"},
        );
        let input =
            Array::from_host_buffer(&session, input_type, mesh, None, values_to_bytes(&[9f32; 6]).as_slice()).unwrap();
        let output = compiled.executable().execute(&session, input).unwrap();
        assert_eq!(read_first_shard::<f32>(client, &output), vec![4f32; 6]);
    }

    #[test]
    fn test_compiled_function_compile_erases_zero_space_capture_input() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let sharding = Sharding::replicated(mesh.logical_mesh().clone(), 0);
        let input_type = replicated_scalar_type(&mesh, DataType::F32);
        let zero_type = ArrayType::new(DataType::Zero, Shape::new(Vec::new())).with_sharding(sharding).unwrap();
        let capture = Array::from_host_buffer(&session, zero_type.clone(), mesh.clone(), None, []).unwrap();
        let compiled: CompiledFunction<ArrayType, ArrayType> = CompiledFunction::compile(
            |_, captures, _| Ok(captures[0].clone()),
            vec![capture],
            input_type.clone(),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let input = Array::from_host_buffer(&session, input_type, mesh, None, values_to_bytes::<f32>(&[1.0])).unwrap();

        let output = compiled.executable().execute(&session, input).unwrap();

        assert_eq!(output.r#type().as_ref(), &zero_type);
        assert!(output.addressable_shards().next().unwrap().buffer().is_none());
        output.block_until_ready().unwrap();
    }

    #[test]
    fn test_compiled_function_compile_keeps_captured_array_placement_over_auto_axes() {
        let client = cpu_client(2);
        let mesh = two_device_mesh(client, MeshAxisType::Auto);
        let session = Session::builder().client(client).build().unwrap();
        let sharded = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let replicated = Sharding::replicated(mesh.logical_mesh().clone(), 1);
        let input_type = ArrayType::new_static(DataType::F32, [4]).with_sharding(replicated.clone()).unwrap();
        let bytes = values_to_bytes::<f32>(&[0.0, 0.5, 1.0, 1.5]);
        let captured = Array::from_host_buffer(
            &session,
            ArrayType::new_static(DataType::F32, [4]),
            mesh.clone(),
            Some(sharded.clone()),
            bytes.as_slice(),
        )
        .unwrap();
        let input =
            Array::from_host_buffer(&session, input_type.clone(), mesh.clone(), None, bytes.as_slice()).unwrap();

        // The captured array enters the executable at its runtime placement over the auto mesh axis rather than at
        // the replicated placement of its type, so it needs no gathering and the compiler shards the sum like it.
        let function: CompiledFunction<ArrayType, ArrayType> = CompiledFunction::compile(
            |_, captures, x| Ok(x.add(&captures[0]).unwrap()),
            vec![captured],
            input_type,
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let output = function.executable().execute(&session, input).unwrap();
        assert_eq!(output.r#type().sharding(), Some(&replicated));
        assert_eq!(output.sharding(), &sharded);
        assert_eq!(output.copy_to_host().unwrap().elements::<f32>().unwrap(), vec![0.0, 1.0, 2.0, 3.0]);
    }

    #[test]
    fn test_compiled_function_compile_places_captures_where_the_function_runs() {
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let first_device = Device::from_pjrt(&client.addressable_devices().unwrap()[0]).unwrap();
        let single_device_mesh = DeviceMesh::new(LogicalMesh::single_device(), vec![first_device]).unwrap();
        let vector_type = ArrayType::new_static(DataType::F32, [4]);
        let values = [0f32, 1.0, 2.0, 3.0];
        let input = Array::from_host_buffer(
            &session,
            vector_type.clone(),
            single_device_mesh.clone(),
            None,
            values_to_bytes(&values),
        )
        .unwrap();
        let compile_capturing = |axis_type: MeshAxisType| {
            let mesh = two_device_mesh(client, axis_type);
            let split = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
            let capture =
                Array::from_host_buffer(&session, vector_type.clone(), mesh, Some(split), values_to_bytes(&values))
                    .unwrap();
            CompiledFunction::compile(
                |_, captures, _: ArrayCompilationTracer| Ok(captures[0].clone()),
                vec![capture],
                vector_type.clone(),
                &session,
                CompilationOptions::new(single_device_mesh.clone()),
            )
        };

        // A capture that is split along the auto axis of a mesh of two devices, which its type does not record,
        // follows the function onto its single device, as JAX returns such a capture of a `jit` function on the
        // device of the function.
        let function: CompiledFunction<ArrayType, ArrayType> = compile_capturing(MeshAxisType::Auto).unwrap();
        let output = function.executable().execute(&session, input.clone()).unwrap();
        assert_eq!(output.mesh(), &single_device_mesh);
        assert_eq!(output.copy_to_host().unwrap().elements::<f32>().unwrap(), values);

        // A capture whose type records a split over such a mesh cannot keep it on a single device.
        assert_eq!(
            compile_capturing(MeshAxisType::Explicit)
                .map(|_: CompiledFunction<ArrayType, ArrayType>| ())
                .unwrap_err()
                .to_string(),
            "capture #0 has the type `f32[4][sharding={mesh<['x'=2:explicit]>, [{'x'}]}]` over a mesh of another \
             topology than the mesh `['device'=1:auto]` that the function is compiled for, whose placement it cannot \
             keep",
        );

        // A function that ignores such a capture compiles, because only the captures that survive the pruning of the
        // staged program are resolved against the mesh of the function.
        let mesh = two_device_mesh(client, MeshAxisType::Explicit);
        let split = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let capture =
            Array::from_host_buffer(&session, vector_type.clone(), mesh, Some(split), values_to_bytes(&values))
                .unwrap();
        let function: CompiledFunction<ArrayType, ArrayType> = CompiledFunction::compile(
            |_, _, x: ArrayCompilationTracer| Ok(x),
            vec![capture],
            vector_type.clone(),
            &session,
            CompilationOptions::new(single_device_mesh.clone()),
        )
        .unwrap();
        let output = function.executable().execute(&session, input.clone()).unwrap();
        assert_eq!(output.copy_to_host().unwrap().elements::<f32>().unwrap(), values);

        // A capture whose type leaves a dimension unconstrained is stored replicated, so it follows the function like
        // a replicated capture.
        let mesh = two_device_mesh(client, MeshAxisType::Auto);
        let unconstrained = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::Unconstrained]).unwrap();
        let capture = Array::from_host_buffer(
            &session,
            vector_type.clone(),
            mesh.clone(),
            Some(unconstrained),
            values_to_bytes(&values),
        )
        .unwrap();
        let function: CompiledFunction<ArrayType, ArrayType> = CompiledFunction::compile(
            |_, captures, _: ArrayCompilationTracer| Ok(captures[0].clone()),
            vec![capture],
            vector_type.clone(),
            &session,
            CompilationOptions::new(single_device_mesh.clone()),
        )
        .unwrap();
        let output = function.executable().execute(&session, input.clone()).unwrap();
        assert_eq!(output.mesh(), &single_device_mesh);
        assert_eq!(output.copy_to_host().unwrap().elements::<f32>().unwrap(), values);

        // A capture that the function ignores is never read, even when this process holds none of its buffers.
        let mesh = two_device_mesh(client, MeshAxisType::Auto);
        let split = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let capture =
            Array::from_addressable_buffers(&session, vector_type.clone(), mesh, Some(split), Vec::new()).unwrap();
        let function: CompiledFunction<ArrayType, ArrayType> = CompiledFunction::compile(
            |_, _, x: ArrayCompilationTracer| Ok(x),
            vec![capture],
            vector_type.clone(),
            &session,
            CompilationOptions::new(single_device_mesh.clone()),
        )
        .unwrap();
        let output = function.executable().execute(&session, input.clone()).unwrap();
        assert_eq!(output.copy_to_host().unwrap().elements::<f32>().unwrap(), values);

        // An array that a nested body imports follows the function as an explicit capture does, because the trace of
        // the function gives it the type with which the function receives it where it imports it, so the values that
        // the function computes from it are typed over the mesh of the function. Direct execution, an eager call, and
        // a nested call all return it on the device of the function, as JAX does. An imported array whose type records
        // a split over a mesh of another topology cannot keep it, as for a capture.
        let compile_importing = |axis_type: MeshAxisType| {
            let mesh = two_device_mesh(client, axis_type);
            let split = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
            let split_type = match axis_type {
                MeshAxisType::Explicit => vector_type.clone().with_sharding(split.clone()).unwrap(),
                _ => vector_type.clone(),
            };
            let capture =
                Array::from_host_buffer(&session, split_type, mesh, Some(split), values_to_bytes(&values)).unwrap();
            let body = rematerialize(move |x: Tracer<TracingContext<Constant, Operation>>| {
                ImportingContext::<Session, ThroughSession>::import(x.context(), Value::Array(capture.clone()))
            });
            compile::<ArrayType, ArrayType, _>(
                move |x: ArrayCompilationTracer| {
                    ValueProjection::<ArrayType>::into_projected(body.call(x.into_value()).unwrap()).unwrap()
                },
                vector_type.clone(),
                &session,
                CompilationOptions::new(single_device_mesh.clone()),
            )
        };
        let function = compile_importing(MeshAxisType::Auto).unwrap();
        let caller: CompiledFunction<ArrayType, ArrayType> = compile(
            |x| function.call(x).unwrap(),
            vector_type.clone(),
            &session,
            CompilationOptions::new(single_device_mesh.clone()),
        )
        .unwrap();
        for output in [
            function.executable().execute(&session, input.clone()).unwrap(),
            function.call(input.clone()).unwrap(),
            caller.executable().execute(&session, input.clone()).unwrap(),
        ] {
            assert_eq!(output.mesh(), &single_device_mesh);
            assert_eq!(output.copy_to_host().unwrap().elements::<f32>().unwrap(), values);
        }
        assert_eq!(
            compile_importing(MeshAxisType::Explicit).map(|_| ()).unwrap_err().to_string(),
            "retained array #0 has the type `f32[4][sharding={mesh<['x'=2:explicit]>, [{'x'}]}]` over a mesh of \
             another topology than the mesh `['device'=1:auto]` that the function is compiled for, whose placement it \
             cannot keep",
        );

        // A replicated array of two devices that the function combines with its input on one device enters with the
        // type of the function whether it is captured explicitly or imported inside a `rematerialize` body, and both
        // compute on the device of the function, as JAX computes `[0, 2, 4, 6]` on CPU 0.
        for axis_type in [MeshAxisType::Auto, MeshAxisType::Explicit] {
            let mesh = two_device_mesh(client, axis_type);
            let replicated = Sharding::replicated(mesh.logical_mesh().clone(), 1);
            let capture_type = vector_type.clone().with_sharding(replicated.clone()).unwrap();
            let capture =
                Array::from_host_buffer(&session, capture_type, mesh, Some(replicated), values_to_bytes(&values))
                    .unwrap();
            let input_type = vector_type.clone();
            let input = Array::from_host_buffer(
                &session,
                input_type.clone(),
                single_device_mesh.clone(),
                None,
                values_to_bytes(&values),
            )
            .unwrap();
            let imported = capture.clone();
            let body = rematerialize(move |x: Tracer<TracingContext<Constant, Operation>>| {
                ImportingContext::<Session, ThroughSession>::import(x.context(), Value::Array(imported.clone()))
            });
            let importing: CompiledFunction<ArrayType, ArrayType> = compile(
                move |x: ArrayCompilationTracer| {
                    x.clone()
                        + ValueProjection::<ArrayType>::into_projected(body.call(x.into_value()).unwrap()).unwrap()
                },
                input_type.clone(),
                &session,
                CompilationOptions::new(single_device_mesh.clone()),
            )
            .unwrap();
            let capturing: CompiledFunction<ArrayType, ArrayType> = CompiledFunction::compile(
                |_, mut captures, x: ArrayCompilationTracer| Ok(x + captures.remove(0)),
                vec![capture],
                input_type.clone(),
                &session,
                CompilationOptions::new(single_device_mesh.clone()),
            )
            .unwrap();
            for function in [&importing, &capturing] {
                for output in [
                    function.executable().execute(&session, input.clone()).unwrap(),
                    function.call(input.clone()).unwrap(),
                ] {
                    assert_eq!(output.mesh(), &single_device_mesh);
                    assert_eq!(output.copy_to_host().unwrap().elements::<f32>().unwrap(), vec![0.0, 2.0, 4.0, 6.0]);
                }
            }
        }

        // An import never changes the signature of the function. An identity whose input is declared over a mesh of
        // two devices fails to compile on one device with the same error whether or not the function also returns an
        // independently imported array of that mesh, which follows the function.
        let mesh = two_device_mesh(client, MeshAxisType::Auto);
        let replicated = Sharding::replicated(mesh.logical_mesh().clone(), 1);
        let declared_type = vector_type.clone().with_sharding(replicated.clone()).unwrap();
        let capture =
            Array::from_host_buffer(&session, declared_type.clone(), mesh, Some(replicated), values_to_bytes(&values))
                .unwrap();
        let body = rematerialize(move |x: Tracer<TracingContext<Constant, Operation>>| {
            ImportingContext::<Session, ThroughSession>::import(x.context(), Value::Array(capture.clone()))
        });
        let identity = compile::<ArrayType, ArrayType, _>(
            |x| x,
            declared_type.clone(),
            &session,
            CompilationOptions::new(single_device_mesh.clone()),
        );
        let importing = compile::<ArrayType, (ArrayType, ArrayType), _>(
            move |x: ArrayCompilationTracer| {
                let imported =
                    ValueProjection::<ArrayType>::into_projected(body.call(x.clone().into_value()).unwrap()).unwrap();
                (x, imported)
            },
            declared_type,
            &session,
            CompilationOptions::new(single_device_mesh.clone()),
        );
        let expected = "mesh mismatch; expected \
                        `LogicalMesh { axes: [MeshAxis { name: \"device\", size: 1, type: Auto }] }` \
                        but got `LogicalMesh { axes: [MeshAxis { name: \"x\", size: 2, type: Auto }] }`";
        assert_eq!(identity.map(|_| ()).unwrap_err().to_string(), expected);
        assert_eq!(importing.map(|_| ()).unwrap_err().to_string(), expected);
    }

    #[test]
    fn test_compiled_function_compile_types_imported_arrays_that_follow_the_call_at_every_entry_point() {
        // An array that a body nested in a compiled function imports from a mesh of another topology is typed as the
        // function receives it under `CapturePlacement::FollowCall` (refer to
        // `CapturePlacementContext::capture_placement`) wherever the body is traced, i.e., in a `rematerialize` body,
        // in a composite, in a `scan` body nested in such a body, under forward mode differentiation, and under
        // batching. Each combines it with the input of the function on its single device.
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let first_device = Device::from_pjrt(&client.addressable_devices().unwrap()[0]).unwrap();
        let single_device_mesh = DeviceMesh::new(LogicalMesh::single_device(), vec![first_device]).unwrap();
        let values = [0f32, 1.0, 2.0, 3.0];
        let mesh = two_device_mesh(client, MeshAxisType::Auto);
        let replicated = Sharding::replicated(mesh.logical_mesh().clone(), 1);
        let capture_type = ArrayType::new_static(DataType::F32, [4]).with_sharding(replicated.clone()).unwrap();
        let capture =
            Array::from_host_buffer(&session, capture_type.clone(), mesh, Some(replicated), values_to_bytes(&values))
                .unwrap();
        let project = |value: Body| ValueProjection::<ArrayType>::into_projected(value);
        let add_capture = {
            let capture = capture.clone();
            move |x: Body| -> Result<Body, ProgramError> {
                let imported =
                    ImportingContext::<Session, ThroughSession>::import(x.context(), Value::Array(capture.clone()))?;
                Ok((project(x)? + project(imported)?).into_value())
            }
        };
        let rematerialized = rematerialize(add_capture.clone());
        let composed = composite(add_capture.clone());
        let scanned_capture = capture.clone();
        let scanned = rematerialize(move |x: Body| {
            let capture = scanned_capture.clone();
            let (carry, ()) = scan(
                move |_, carry, _| {
                    let imported = ImportingContext::<Session, ThroughSession>::import(
                        carry.context(),
                        Value::Array(capture.clone()),
                    )?;
                    let carry = ValueProjection::<ArrayType>::into_projected(carry)?;
                    Ok(((carry + ValueProjection::<ArrayType>::into_projected(imported)?).into_value(), ()))
                },
                x.clone(),
                x,
                ScanOptions::new(),
            )?;
            Ok(carry)
        });
        let input_type = ArrayType::new_static(DataType::F32, [4]);
        let input = Array::from_host_buffer(
            &session,
            input_type.clone(),
            single_device_mesh.clone(),
            None,
            values_to_bytes(&values),
        )
        .unwrap();
        let run = |function: CompiledFunction<ArrayType, ArrayType>| {
            let output = function.executable().execute(&session, input.clone()).unwrap();
            assert_eq!(output.mesh(), &single_device_mesh);
            output.copy_to_host().unwrap().elements::<f32>().unwrap()
        };
        let compile_on_device = |function: &dyn Fn(CompilationTracer<Session>) -> CompilationTracer<Session>| {
            compile::<ArrayType, ArrayType, _>(
                |x: ArrayCompilationTracer| {
                    ValueProjection::<ArrayType>::into_projected(function(x.into_value())).unwrap()
                },
                input_type.clone(),
                &session,
                CompilationOptions::new(single_device_mesh.clone()),
            )
            .unwrap()
        };
        assert_eq!(run(compile_on_device(&|x| rematerialized.call(x).unwrap())), vec![0.0, 2.0, 4.0, 6.0]);
        assert_eq!(run(compile_on_device(&|x| composed.call(x).unwrap())), vec![0.0, 2.0, 4.0, 6.0]);
        assert_eq!(run(compile_on_device(&|x| scanned.call(x).unwrap())), vec![0.0, 5.0, 10.0, 15.0]);
        assert_eq!(
            run(compile_on_device(&|x| {
                differentiate_at(x.clone()).jvp(x, |x| Ok(rematerialized.call(x)?)).unwrap().0
            })),
            vec![0.0, 2.0, 4.0, 6.0],
        );
        assert_eq!(
            run(compile_on_device(&|x| {
                let extent = BatchAxisSpecification::default()
                    .with_extent(x.context().lift(Constant::Dimension(DimensionValue::constant(2).unwrap())).unwrap());
                batch(|x| rematerialized.call(x), x, BatchAxis::replicated(), BatchAxis::replicated(), extent).unwrap()
            })),
            vec![0.0, 2.0, 4.0, 6.0],
        );

        // A plain trace preserves the types of the arrays that enter it, so an import there keeps the type of its
        // array.
        let traced = trace_with_context::<_, ArrayType, ArrayTracer>(
            |context, _| {
                let imported =
                    ImportingContext::<Session, ThroughSession>::import(context, Value::Array(capture.clone()))?;
                Ok(ValueProjection::<ArrayType>::into_projected(imported)?)
            },
            input_type.clone(),
        )
        .unwrap();
        assert_eq!(traced.output_type().unwrap(), Type::Array(capture_type));
    }

    #[test]
    fn test_compiled_function_compile_shares_composite_definitions_across_meshes() {
        // The scope of a composite call records whether captures follow the call but not the mesh that the calling
        // function is compiled for, so one named composite called by functions compiled for meshes of different
        // topologies registers one definition and traces its body once. The array that the body imports is typed as
        // it follows the call, and lowering places it where each function runs.
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let first_device = Device::from_pjrt(&client.addressable_devices().unwrap()[0]).unwrap();
        let single_device_mesh = DeviceMesh::new(LogicalMesh::single_device(), vec![first_device]).unwrap();
        let mesh = two_device_mesh(client, MeshAxisType::Auto);
        let values = [0f32, 1.0, 2.0, 3.0];
        let replicated = Sharding::replicated(mesh.logical_mesh().clone(), 1);
        let capture_type = ArrayType::new_static(DataType::F32, [4]).with_sharding(replicated.clone()).unwrap();
        let capture =
            Array::from_host_buffer(&session, capture_type, mesh.clone(), Some(replicated), values_to_bytes(&values))
                .unwrap();
        let traces = Arc::new(AtomicUsize::new(0));
        let composed = {
            let traces = traces.clone();
            composite(move |x: Body| -> Result<Body, ProgramError> {
                traces.fetch_add(1, Ordering::SeqCst);
                let imported =
                    ImportingContext::<Session, ThroughSession>::import(x.context(), Value::Array(capture.clone()))?;
                let x = ValueProjection::<ArrayType>::into_projected(x)?;
                Ok((x + ValueProjection::<ArrayType>::into_projected(imported)?).into_value())
            })
            .with_named_composite(CompositeKey::new("ryft.tests.composite_follow_call_import", 1), |x: Type| Ok(x))
        };
        let input_type = ArrayType::new_static(DataType::F32, [4]);
        let compile_on = |device_mesh: DeviceMesh| {
            compile::<ArrayType, ArrayType, _>(
                |x: ArrayCompilationTracer| {
                    ValueProjection::<ArrayType>::into_projected(composed.call(x.into_value()).unwrap()).unwrap()
                },
                input_type.clone(),
                &session,
                CompilationOptions::new(device_mesh),
            )
            .unwrap()
        };
        let on_single_device = compile_on(single_device_mesh.clone());
        let on_two_devices = compile_on(mesh.clone());
        assert_eq!(traces.load(Ordering::SeqCst), 1);
        for (function, device_mesh) in [(on_single_device, single_device_mesh), (on_two_devices, mesh)] {
            let input = Array::from_host_buffer(
                &session,
                input_type.clone(),
                device_mesh.clone(),
                None,
                values_to_bytes(&values),
            )
            .unwrap();
            let output = function.executable().execute(&session, input).unwrap();
            assert_eq!(output.mesh(), &device_mesh);
            assert_eq!(output.copy_to_host().unwrap().elements::<f32>().unwrap(), vec![0.0, 2.0, 4.0, 6.0]);
        }
    }

    #[test]
    fn test_compiled_function_compile_resolves_automatic_layouts_per_leaf() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let plain = ArrayType::new_static(DataType::F32, [2, 3])
            .with_sharding(Sharding::replicated(mesh.logical_mesh().clone(), 2))
            .unwrap();
        let row_major = Layout::Tiled(TiledLayout::new(vec![1, 0], vec![]));
        let column_major = Layout::Tiled(TiledLayout::new(vec![0, 1], vec![]));
        let fixed = plain.clone().with_layout(column_major.clone());
        let inputs = vec![fixed.clone(), plain.clone(), plain.clone()];
        let outputs = vec![plain.clone(), plain.clone(), fixed.clone()];
        let options = CompilationOptions::new(mesh.clone())
            .with_automatic_input_layouts(vec![false, true, false])
            .with_automatic_output_layouts(vec![true, false, false]);
        let compiled: CompiledFunction<Vec<ArrayType>, Vec<ArrayType>> = compile(
            |mut values| {
                values.rotate_left(1);
                values
            },
            inputs.clone(),
            &session,
            options,
        )
        .unwrap();
        let executable = compiled.executable();
        let program = executable.function.compiled_program();
        let selected = compiled.output_types()[0].layout().unwrap().clone();
        let expected = vec![plain.clone().with_layout(selected), plain.clone(), fixed.clone()];
        assert_eq!(compiled.output_types(), expected.as_slice());

        // A call in another program uses the enclosing executable's output boundary.
        let caller: CompiledFunction<Vec<ArrayType>, Vec<ArrayType>> =
            compile(|x| compiled.call(x).unwrap(), inputs.clone(), &session, CompilationOptions::new(mesh.clone()))
                .unwrap();
        assert_eq!(caller.output_types(), outputs.as_slice());

        // Supply the automatic input in the opposite order to the executable so every invocation must relayout it.
        let native = program.executable().executable().unwrap();
        let selected_input = native.input_layouts().unwrap()[1].proto().unwrap();
        let selected_input = Layout::from_pjrt(ryft_pjrt::Layout::from_proto(selected_input).unwrap()).unwrap();
        let other = if selected_input == row_major { column_major } else { row_major };
        let elements = [[1f32, 2., 3., 4., 5., 6.], [7., 8., 9., 10., 11., 12.], [13., 14., 15., 16., 17., 18.]];
        let arrays = [fixed, plain.clone().with_layout(other), plain]
            .into_iter()
            .zip(&elements)
            .map(|(r#type, values)| {
                Array::from_host_buffer(&session, r#type, mesh.clone(), None, values_to_bytes(values)).unwrap()
            })
            .collect::<Vec<_>>();

        let lowered = compiled.function.lowered().lowered_program();
        let before = session.compilation_cache().statistics();
        let cached = session.compilation_cache().compile(&session, lowered).unwrap();
        let after = session.compilation_cache().statistics();
        assert_eq!(after.compilations, before.compilations);
        assert_eq!(after.memory_hits, before.memory_hits + 1);
        let bytes = session.serialize_program(program).unwrap().unwrap();
        let restored = session.deserialize_program(lowered, &bytes).unwrap().unwrap();
        let standalone = session.load_compiled_program(&bytes).unwrap().unwrap();
        assert!(standalone.matches_stateless_signature(&inputs, &outputs));

        let rebind = |program| session.replace_executable_program(&executable, program).unwrap();
        for handle in [executable.clone(), rebind(cached), rebind(Arc::new(restored)), rebind(Arc::new(standalone))] {
            assert_eq!(handle.output_types(), expected.as_slice());
            let results = handle.execute(&session, arrays.clone()).unwrap();
            assert_eq!(results.len(), 3);
            for ((result, expected_type), values) in
                results.iter().zip(&expected).zip([elements[1], elements[2], elements[0]])
            {
                assert_eq!(result.copy_to_host().unwrap().elements::<f32>().unwrap(), values);
                assert_eq!(result.r#type().as_ref(), expected_type);
                if let Some(layout) = expected_type.layout() {
                    let buffer = result.addressable_shards().next().unwrap().buffer().unwrap();
                    assert_eq!(Layout::from_pjrt(buffer.specification().unwrap().layout).as_ref(), Ok(layout));
                }
            }
        }
    }

    #[test]
    fn test_compiled_function_compile_resolves_automatic_layout_for_bounded_output() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let sharding = Sharding::replicated(mesh.logical_mesh().clone(), 1);
        let compile_for = |extent| {
            let declared = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(extent)]))
                .with_sharding(sharding.clone())
                .unwrap();
            let function: CompiledFunction<ArrayType, ArrayType> = compile(
                |x| x.clone() + x,
                declared.clone(),
                &session,
                CompilationOptions::new(mesh.clone()).with_automatic_output_layouts(vec![true]),
            )
            .unwrap();
            (declared, function)
        };
        let bounds = DimensionBounds::new(1, Some(5)).unwrap();
        let first = compile_for(DimensionVariable::new("length", bounds));
        let before = session.compilation_cache().statistics();
        let rebound = compile_for(DimensionVariable::new("length", bounds));
        let after = session.compilation_cache().statistics();
        assert_ne!(first.0, rebound.0);
        assert_eq!(after.compilations, before.compilations);
        assert_eq!(after.memory_hits, before.memory_hits + 1);

        for ((declared, function), values, expected) in
            [(first, &[3.0f32][..], &[6.0][..]), (rebound, &[1.0, -2.0, 3.0][..], &[2.0, -4.0, 6.0][..])]
        {
            let native = function.function.program().executable().executable().unwrap();
            let selected = native.output_layouts().unwrap()[0].proto().unwrap();
            let layout = Layout::from_pjrt(ryft_pjrt::Layout::from_proto(selected).unwrap()).unwrap();
            assert_eq!(function.output_types(), &[declared.with_layout(layout.clone())]);

            let actual = ArrayType::new_static(DataType::F32, [values.len()]).with_sharding(sharding.clone()).unwrap();
            let input = Array::from_host_buffer(&session, actual, mesh.clone(), None, values_to_bytes(values)).unwrap();
            let output = function.executable().execute(&session, input).unwrap();
            assert_eq!(output.shape().as_slice(), &[values.len()]);
            assert_eq!(output.copy_to_host().unwrap().elements::<f32>().unwrap(), expected);
            assert_eq!(output.layout(), Some(&layout));
            let buffer = output.addressable_shards().next().unwrap().buffer().unwrap();
            assert_eq!(Layout::from_pjrt(buffer.specification().unwrap().layout), Ok(layout));
        }
    }

    #[test]
    fn test_compiled_function_compile_donates_input() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let input_type = replicated_vector_type(&mesh, 3);
        let options = CompilationOptions::new(mesh.clone()).with_donation_flags(true);
        let compiled: CompiledFunction<ArrayType, ArrayType> =
            compile(|x| x.sin().unwrap(), input_type.clone(), &session, options).unwrap();

        let values = [0.0f32, 0.5, 1.0];
        let source = Array::from_host_buffer(
            &session,
            input_type,
            mesh.clone(),
            None,
            values_to_bytes::<f32>(&values).as_slice(),
        )
        .unwrap();
        assert_eq!(compiled.unusable_donations(), &[false]);
        assert_eq!(compiled.function.lowered().lowered_program().invocation().donation_flags(), &[true]);
        let output = compiled.executable().execute(&session, source).unwrap();

        // The output remains independently readable after the donating call returns. Donation is opaque from the host
        // side, because PJRT may reuse the input's device buffer for the output, but the public API only observes the
        // resulting `Array`.
        let observed = read_first_shard::<f32>(client, &output);
        assert_eq!(observed.len(), values.len());
        for (got, &input) in observed.iter().zip(values.iter()) {
            assert!((got - input.sin()).abs() < 1e-5, "got {got}, expected ~{}", input.sin());
        }
    }

    #[test]
    fn test_compiled_function_compile_ignores_unusable_donations() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let vector_type = replicated_vector_type(&mesh, 4);
        let other_type = replicated_vector_type(&mesh, 3);

        // The first input shares its buffers with the output of its type, the second finds no output of its type, and
        // the third is never read, so the executable has no input for it.
        let compiled: CompiledFunction<(ArrayType, ArrayType, ArrayType), (ArrayType, ArrayType)> = compile(
            |(x, y, _)| (x.clone() + x, y.reduce(&[0], ReductionKind::Sum).unwrap()),
            (vector_type.clone(), other_type, vector_type),
            &session,
            CompilationOptions::new(mesh).with_donation_flags((true, true, true)),
        )
        .unwrap();
        assert_eq!(compiled.unusable_donations(), &[false, true, true]);
        assert_eq!(compiled.function.lowered().lowered_program().invocation().donation_flags(), &[true, true, false]);

        // On two devices, the open output lets XLA choose reuse and a closed output gives it a known alias.
        let client = cpu_client(2);
        let mesh = two_device_mesh(client, MeshAxisType::Auto);
        let session = Session::builder().client(client).build().unwrap();
        let input_type = ArrayType::new_static(DataType::F32, [4]);
        let replicated = Sharding::replicated(mesh.logical_mesh().clone(), 1);
        for options in [
            CompilationOptions::new(mesh.clone()),
            CompilationOptions::new(mesh.clone())
                .with_input_shardings(vec![replicated.clone()])
                .with_output_shardings(vec![replicated]),
        ] {
            let compiled: CompiledFunction<ArrayType, ArrayType> =
                compile(|x| x.clone() + x, input_type.clone(), &session, options.with_donation_flags(true)).unwrap();
            assert_eq!(compiled.unusable_donations(), &[false]);
            let input = Array::from_host_buffer(
                &session,
                input_type.clone(),
                mesh.clone(),
                None,
                values_to_bytes(&[0f32, 1.0, 2.0, 3.0]),
            )
            .unwrap();
            let output = compiled.executable().execute(&session, input).unwrap();
            assert_eq!(output.copy_to_host().unwrap().elements::<f32>().unwrap(), vec![0.0, 2.0, 4.0, 6.0]);
        }
    }

    #[test]
    fn test_compiled_function_compile_rejects_donation_arity_mismatch() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let input_type = replicated_vector_type(&mesh, 2);
        // A tree of three donation flags does not match the one flat input of the function.
        let options = CompilationOptions::new(mesh.clone()).with_donation_flags((true, false, false));
        let result: Result<CompiledFunction<ArrayType, ArrayType>, Error> =
            compile(|x| x.sin().unwrap(), input_type, &session, options);
        assert!(matches!(
            result,
            Err(Error::Compilation(CompilationError::DonationFlagCountMismatch { expected: 1, actual: 3 })),
        ));
    }

    #[test]
    fn test_compiled_function_compile_input_shardings_override_replaces_input_sharding() {
        let client = cpu_client(2);
        let mesh = two_device_mesh(client, MeshAxisType::Auto);
        let session = Session::builder().client(client).build().unwrap();

        // `input_type` carries the abstract shape and data type but a replicated sharding, which the `input_shardings`
        // override replaces with a sharding along `x` before tracing, so the compiled program shards the input across
        // both devices of the mesh.
        let shape = Shape::new(vec![Dimension::Static(4)]);
        let abstract_input_type = replicated_vector_type(&mesh, 4);
        let sharded = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let options = CompilationOptions::new(mesh.clone()).with_input_shardings(vec![sharded.clone()]);
        let compiled: CompiledFunction<ArrayType, ArrayType> =
            compile(|x| x.sin().unwrap(), abstract_input_type, &session, options).unwrap();
        assert_eq!(compiled.input_shardings(), vec![Some(sharded.clone())]);

        // Build the input array under the overridden sharding, with which the executable receives it.
        let values = [0.0f32, 0.5, 1.0, 1.5];
        let source = Array::from_host_buffer(
            &session,
            ArrayType::new(DataType::F32, shape),
            mesh.clone(),
            Some(sharded),
            values_to_bytes::<f32>(&values).as_slice(),
        )
        .unwrap();
        let output = compiled.executable().execute(&session, source).unwrap();

        let observed = read_sharded_f32_array(&output);
        assert_eq!(observed.len(), values.len());
        for (got, &input) in observed.iter().zip(values.iter()) {
            assert!((got - input.sin()).abs() < 1e-5, "got {got}, expected ~{}", input.sin());
        }
    }

    #[test]
    fn test_compiled_function_compile_rejects_input_shardings_arity_mismatch() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let input_type = replicated_vector_type(&mesh, 2);
        let sharding = Sharding::replicated(mesh.logical_mesh().clone(), 1);
        // Two shardings for one flat input must fail.
        let options = CompilationOptions::new(mesh).with_input_shardings(vec![sharding.clone(), sharding]);
        let result: Result<CompiledFunction<ArrayType, ArrayType>, Error> =
            compile(|x| x.sin().unwrap(), input_type, &session, options);
        assert!(matches!(
            result,
            Err(Error::Compilation(CompilationError::ShardingCountMismatch {
                side: ProgramBoundarySide::Input,
                expected: 1,
                actual: 2,
            })),
        ));
    }

    #[test]
    fn test_compiled_function_compile_output_shardings_override_propagates_to_output_array() {
        let client = cpu_client(2);
        let mesh = two_device_mesh(client, MeshAxisType::Auto);
        let session = Session::builder().client(client).build().unwrap();

        let sharded = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let replicated = Sharding::replicated(mesh.logical_mesh().clone(), 1);
        let input_type = replicated_vector_type(&mesh, 4);
        // Override the output sharding to shard along `x` across both devices, so the partitioner emits a fully
        // sharded output and the sharding metadata of the `Array` matches.
        let options = CompilationOptions::new(mesh.clone()).with_output_shardings(vec![sharded.clone()]);
        let compiled: CompiledFunction<ArrayType, ArrayType> =
            compile(|x| x.sin().unwrap(), input_type.clone(), &session, options).unwrap();

        // Types record no placement over auto mesh axes, so the staged output type stays replicated while the returned
        // `Array` carries the overridden sharding.
        assert_eq!(compiled.output_types()[0].sharding(), Some(&replicated));

        let values = [0.0f32, 0.5, 1.0, 1.5];
        let source = Array::from_host_buffer(
            &session,
            input_type,
            mesh.clone(),
            None,
            values_to_bytes::<f32>(&values).as_slice(),
        )
        .unwrap();
        let output = compiled.executable().execute(&session, source).unwrap();
        assert_eq!(output.sharding(), &sharded);
        assert_eq!(output.r#type().sharding(), Some(&replicated));

        let observed = read_sharded_f32_array(&output);
        assert_eq!(observed.len(), values.len());
        for (got, &input) in observed.iter().zip(values.iter()) {
            assert!((got - input.sin()).abs() < 1e-5, "got {got}, expected ~{}", input.sin());
        }
    }

    #[test]
    fn test_compiled_function_compile_sharding_overrides_over_an_anonymous_single_device_mesh() {
        let client = cpu_client(1);
        let session = Session::builder().client(client).build().unwrap();
        let device = Device::from_pjrt(&client.addressable_devices().unwrap()[0]).unwrap();
        let mesh = DeviceMesh::new(LogicalMesh::single_device(), vec![device]).unwrap();
        let sharding = Sharding::replicated(mesh.logical_mesh().clone(), 1);
        let array_type = ArrayType::new_static(DataType::F32, [2]);
        let declared = array_type.clone().with_sharding(sharding.clone()).unwrap();
        assert_eq!(declared, array_type);

        let options = CompilationOptions::new(mesh.clone())
            .with_input_shardings(vec![sharding.clone()])
            .with_output_shardings(vec![sharding.clone()]);
        let function: CompiledFunction<ArrayType, ArrayType> =
            compile(|x: ArrayCompilationTracer| -x, declared, &session, options).unwrap();
        let input =
            Array::from_host_buffer(&session, array_type.clone(), mesh.clone(), None, values_to_bytes(&[2f32, -3.]))
                .unwrap();
        for output in [function.call(input.clone()).unwrap(), function.executable().execute(&session, input).unwrap()] {
            assert_eq!(output.r#type().as_ref(), &array_type);
            assert_eq!(output.mesh(), &mesh);
            assert_eq!(output.sharding(), &sharding);
            assert!(output.is_committed());
            assert_eq!(output.copy_to_host().unwrap().elements::<f32>().unwrap(), [-2., 3.]);
        }
    }

    #[test]
    fn test_compiled_function_compile_rejects_output_shardings_arity_mismatch() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let input_type = replicated_vector_type(&mesh, 2);
        let sharding = Sharding::replicated(mesh.logical_mesh().clone(), 1);
        // Two shardings for one flat output must fail.
        let options = CompilationOptions::new(mesh).with_output_shardings(vec![sharding.clone(), sharding]);
        let result: Result<CompiledFunction<ArrayType, ArrayType>, Error> =
            compile(|x| x.sin().unwrap(), input_type, &session, options);
        assert!(matches!(
            result,
            Err(Error::Compilation(CompilationError::ShardingCountMismatch {
                side: ProgramBoundarySide::Output,
                expected: 1,
                actual: 2,
            })),
        ));
    }

    #[test]
    fn test_compiled_function_mesh() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let input_type = replicated_scalar_type(&mesh, DataType::F32);
        let compiled: CompiledFunction<ArrayType, ArrayType> =
            compile(|input| input.sin().unwrap(), input_type, &session, CompilationOptions::new(mesh.clone())).unwrap();
        assert_eq!(compiled.mesh(), &mesh);
    }

    #[test]
    fn test_compiled_function_input_types() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let input_type = replicated_scalar_type(&mesh, DataType::F32);
        let unused_type = replicated_scalar_type(&mesh, DataType::I32);
        let compiled: CompiledFunction<(ArrayType, ArrayType), ArrayType> = compile(
            |(input, _)| input,
            (input_type.clone(), unused_type.clone()),
            &session,
            CompilationOptions::new(mesh),
        )
        .unwrap();

        // The types cover every public input, including the one that the executable never reads.
        assert_eq!(compiled.input_types(), &[input_type, unused_type]);
        assert_eq!(compiled.input_types(), compiled.executable().input_types());
    }

    #[test]
    fn test_compiled_function_output_types() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let input_type = replicated_scalar_type(&mesh, DataType::F32);
        let compiled: CompiledFunction<ArrayType, (ArrayType, ArrayType)> = compile(
            |input: ArrayCompilationTracer| (input.clone(), input.sin().unwrap()),
            input_type.clone(),
            &session,
            CompilationOptions::new(mesh),
        )
        .unwrap();

        assert_eq!(compiled.output_types(), &[input_type.clone(), input_type]);
        assert_eq!(compiled.output_types(), compiled.executable().output_types());
    }

    #[test]
    fn test_compiled_function_input_structure() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let input_type = replicated_scalar_type(&mesh, DataType::F32);
        let compiled: CompiledFunction<(ArrayType, ArrayType), ArrayType> = compile(
            |(input, _)| input,
            (input_type.clone(), input_type.clone()),
            &session,
            CompilationOptions::new(mesh),
        )
        .unwrap();

        assert_eq!(compiled.input_structure(), &(input_type.clone(), input_type).parameter_structure());
    }

    #[test]
    fn test_compiled_function_output_structure() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let input_type = replicated_scalar_type(&mesh, DataType::F32);
        let compiled: CompiledFunction<ArrayType, (ArrayType, ArrayType)> = compile(
            |input: ArrayCompilationTracer| (input.clone(), input.sin().unwrap()),
            input_type.clone(),
            &session,
            CompilationOptions::new(mesh),
        )
        .unwrap();

        assert_eq!(compiled.output_structure(), &(input_type.clone(), input_type).parameter_structure());
    }

    #[test]
    fn test_compiled_function_input_shardings() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let input_type = replicated_scalar_type(&mesh, DataType::F32);
        let unused_type = replicated_scalar_type(&mesh, DataType::I32);
        let compiled: CompiledFunction<(ArrayType, ArrayType), ArrayType> =
            compile(|(input, _)| input, (input_type, unused_type), &session, CompilationOptions::new(mesh.clone()))
                .unwrap();

        // The executable never reads the second input, so it receives it with no sharding.
        assert_eq!(compiled.input_shardings(), vec![Some(Sharding::replicated(mesh.logical_mesh().clone(), 0)), None]);
        assert_eq!(compiled.input_shardings(), compiled.executable().input_shardings());
    }

    #[test]
    fn test_compiled_function_output_shardings() {
        let client = cpu_client(2);
        let mesh = two_device_mesh(client, MeshAxisType::Explicit);
        let session = Session::builder().client(client).build().unwrap();
        let sharded = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let options = CompilationOptions::new(mesh.clone()).with_output_shardings(vec![sharded.clone()]);
        let compiled: CompiledFunction<ArrayType, ArrayType> =
            compile(|x| x.sin().unwrap(), replicated_vector_type(&mesh, 4), &session, options).unwrap();

        assert_eq!(compiled.output_shardings(), &[sharded]);
        assert_eq!(compiled.output_shardings(), compiled.executable().output_shardings());
    }

    #[test]
    fn test_compiled_function_unusable_donations() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let input_type = replicated_vector_type(&mesh, 4);

        // The first input shares its buffers with the output of its type, and the second is never read, so the
        // executable has no input to donate for it.
        let compiled: CompiledFunction<(ArrayType, ArrayType), ArrayType> = compile(
            |(x, _)| x.clone() + x,
            (input_type.clone(), input_type),
            &session,
            CompilationOptions::new(mesh).with_donation_flags((true, true)),
        )
        .unwrap();
        assert_eq!(compiled.unusable_donations(), &[false, true]);
    }

    #[test]
    fn test_compiled_function_source_program() {
        // After `compile` runs, the returned handle exposes the traced source program, which diagnostics (e.g.,
        // printing the IR) and transform composition through `CompiledFunction::call` build on.
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();

        let input_type = replicated_vector_type(&mesh, 4);
        let compiled: CompiledFunction<ArrayType, ArrayType> =
            compile(|x| x.sin().unwrap(), input_type.clone(), &session, CompilationOptions::new(mesh.clone())).unwrap();

        assert_eq!(
            compiled.source_program().program().to_string(),
            indoc! {"
                lambda %0:f32[4][sharding={mesh<['x'=1:auto]>, [{}]}] .
                let %1:f32[4][sharding={mesh<['x'=1:auto]>, [{}]}] = sin %0
                in (%1)"},
        );
    }

    #[test]
    fn test_compiled_function_staged() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let compiled: CompiledFunction<ArrayType, ArrayType> = compile(
            |x| x.sin().unwrap(),
            replicated_vector_type(&mesh, 4),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();

        let staged = compiled.staged();
        assert_eq!(staged.source_program().program().to_string(), compiled.source_program().program().to_string());
        assert_eq!(staged.input_structure(), compiled.input_structure());
        assert_eq!(staged.output_structure(), compiled.output_structure());
    }

    #[test]
    fn test_compiled_function_executable() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let input_type = replicated_vector_type(&mesh, 4);
        let compiled: CompiledFunction<ArrayType, ArrayType> =
            compile(|x| x.sin().unwrap(), input_type.clone(), &session, CompilationOptions::new(mesh.clone())).unwrap();
        let values = [0.0f32, 0.5, 1.0, 1.5];
        let input = Array::from_host_buffer(&session, input_type, mesh, None, values_to_bytes::<f32>(&values)).unwrap();

        let executable = compiled.executable();
        assert_eq!(executable.mesh(), compiled.mesh());
        assert_eq!(executable.input_types(), compiled.input_types());
        let executed = read_first_shard::<f32>(client, &executable.execute(&session, input.clone()).unwrap());
        assert_eq!(executed.len(), values.len());
        assert!(executed.iter().zip(values).all(|(executed, value)| (executed - value.sin()).abs() < 1e-5));

        // The compiled function stays usable after it hands out its executable.
        assert_eq!(read_first_shard::<f32>(client, &compiled.call(input).unwrap()), executed);
    }

    #[test]
    fn test_compiled_function_into_executable() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let input_type = replicated_vector_type(&mesh, 4);
        let compiled: CompiledFunction<ArrayType, ArrayType> =
            compile(|x| x.sin().unwrap(), input_type.clone(), &session, CompilationOptions::new(mesh.clone())).unwrap();
        let values = [0.0f32, 0.5, 1.0, 1.5];
        let input = Array::from_host_buffer(&session, input_type, mesh, None, values_to_bytes::<f32>(&values)).unwrap();

        let executable = compiled.into_executable();
        let executed = read_first_shard::<f32>(client, &executable.execute(&session, input).unwrap());
        assert_eq!(executed.len(), values.len());
        assert!(executed.iter().zip(values).all(|(executed, value)| (executed - value.sin()).abs() < 1e-5));
    }

    #[test]
    fn test_compiled_function_profile_guided_optimization() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder()
            .client(client)
            .profile_guided_optimization(ProfileGuidedOptimizationOptions::default())
            .without_profile_guided_client_validation()
            .build()
            .unwrap();
        let input_type = replicated_vector_type(&mesh, 2);
        let input = || {
            Array::from_host_buffer(
                &session,
                input_type.clone(),
                mesh.clone(),
                None,
                values_to_bytes::<f32>(&[0.5, 1.0]).as_slice(),
            )
            .unwrap()
        };
        let guided_options = CompilationOptions::new(mesh.clone())
            .with_profile_guided_optimization(ProfileGuidedOptimizationOptions::new(1, 2).unwrap());
        let compiled: CompiledFunction<ArrayType, ArrayType> =
            compile(|x| x.sin().unwrap(), input_type.clone(), &session, CompilationOptions::new(mesh.clone())).unwrap();
        assert!(compiled.profile_guided_optimization().is_none());

        // The executable of a function shares the lifecycle of the function. Call 0 warms up the baseline, and Call 1
        // attempts profiling.
        let compiled: CompiledFunction<ArrayType, ArrayType> =
            compile(|x| x.sin().unwrap(), input_type.clone(), &session, guided_options).unwrap();
        compiled.executable().execute(&session, input()).unwrap();
        compiled.executable().execute(&session, input()).unwrap();
        let (phase, statistics) = compiled.profile_guided_optimization().unwrap();
        assert!(matches!(phase, ProfileGuidedOptimizationPhase::Profiling { profile_attempts: 1, .. }));
        assert_eq!(
            (statistics.executions(), statistics.warmup_executions(), statistics.profiling_failures()),
            (2, 1, 1),
        );

        // The functions that a function derives keep its policy, and each of them follows a lifecycle of its own.
        let jvp = compiled.jvp(&session).unwrap();
        let (phase, statistics) = jvp.profile_guided_optimization().unwrap();
        assert!(matches!(phase, ProfileGuidedOptimizationPhase::Profiling { profile_attempts: 0, .. }));
        assert_eq!(statistics.executions(), 0);
        assert_eq!(compiled.profile_guided_optimization().unwrap().1.executions(), 2);
    }

    #[test]
    fn test_compiled_function_profile_guided() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let other_session = Session::builder().client(other_cpu_client(1)).build().unwrap();
        let input_type = replicated_vector_type(&mesh, 1);
        let compiled: CompiledFunction<ArrayType, ArrayType> =
            compile(|input| input.sin().unwrap(), input_type.clone(), &session, CompilationOptions::new(mesh.clone()))
                .unwrap();

        // The session must own the executable of the baseline.
        assert!(matches!(
            compiled.profile_guided(&other_session, ProfileGuidedOptimizationOptions::default()),
            Err(Error::Execution(ExecutionError::ExecutableClientMismatch)),
        ));

        // Only CUDA and ROCm profiles can guide recompilation.
        assert!(matches!(
            compiled.profile_guided(&session, ProfileGuidedOptimizationOptions::default()),
            Err(Error::Compilation(CompilationError::InvalidOptions { reason }))
                if reason == "profile-guided optimization requires a CUDA or ROCm PJRT platform, but found `cpu`",
        ));

        // A baseline that was already compiled with a profile cannot be recompiled with another one.
        let options =
            CompilationOptions::new(mesh).with_feedback_directed_profile(FeedbackDirectedProfile::new(vec![1, 2, 3]));
        let profiled: CompiledFunction<ArrayType, ArrayType> =
            compile(|input| input.sin().unwrap(), input_type, &session, options).unwrap();
        assert!(matches!(
            profiled.profile_guided(&session, ProfileGuidedOptimizationOptions::default()),
            Err(Error::Compilation(CompilationError::InvalidOptions { reason }))
                if reason == "profile-guided optimization requires an unprofiled baseline",
        ));

        // A function whose options have a policy already follows a lifecycle.
        let session = Session::builder()
            .client(client)
            .profile_guided_optimization(ProfileGuidedOptimizationOptions::default())
            .without_profile_guided_client_validation()
            .build()
            .unwrap();
        let mesh = domain_mesh(client, "x", 1);
        let guided: CompiledFunction<ArrayType, ArrayType> = compile(
            |input| input.sin().unwrap(),
            replicated_vector_type(&mesh, 1),
            &session,
            CompilationOptions::new(mesh.clone())
                .with_profile_guided_optimization(ProfileGuidedOptimizationOptions::default()),
        )
        .unwrap();
        assert!(matches!(
            guided.profile_guided(&session, ProfileGuidedOptimizationOptions::default()),
            Err(Error::Compilation(CompilationError::InvalidOptions { reason }))
                if reason == "the function already follows a profile-guided optimization lifecycle",
        ));
    }

    #[test]
    fn test_compiled_function_call() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let input_type = replicated_vector_type(&mesh, 2);
        let function: CompiledFunction<ArrayType, ArrayType> =
            compile(|x| x.sin().unwrap(), input_type.clone(), &session, CompilationOptions::new(mesh.clone())).unwrap();
        let input =
            Array::from_host_buffer(&session, input_type, mesh, None, values_to_bytes::<f32>(&[0.0, 0.5])).unwrap();

        // An eager call returns the output that an execution of the retained executable returns.
        let called = function.call(input.clone()).unwrap();
        let executed = function.executable().execute(&session, input).unwrap();
        assert_eq!(called.r#type(), executed.r#type());
        assert_eq!(read_first_shard::<f32>(client, &called), read_first_shard::<f32>(client, &executed));
    }

    #[test]
    fn test_compiled_function_call_inside_compile() {
        // A compiled function can be staged into another `compile` closure as a subroutine, which produces the same
        // result as if the whole computation were a single closure. This mirrors the JAX pattern
        // `jit(lambda x: jit(f)(x).cos())`. `CompiledFunction::call` stages the retained source program behind a
        // `call` boundary in the active outer trace.
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();

        let input_type = replicated_vector_type(&mesh, 4);

        let inner: CompiledFunction<ArrayType, ArrayType> =
            compile(|x| x.sin().unwrap(), input_type.clone(), &session, CompilationOptions::new(mesh.clone())).unwrap();

        let outer: CompiledFunction<ArrayType, ArrayType> = compile(
            move |x| inner.call(x).unwrap().cos().unwrap(),
            input_type.clone(),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        assert_eq!(
            outer.source_program().program().to_string(),
            indoc! {"
                lambda %0:f32[4][sharding={mesh<['x'=1:auto]>, [{}]}] .
                let %1:f32[4][sharding={mesh<['x'=1:auto]>, [{}]}] = call %0 [
                    callee={
                        lambda %0:f32[4][sharding={mesh<['x'=1:auto]>, [{}]}] .
                        let %1:f32[4][sharding={mesh<['x'=1:auto]>, [{}]}] = sin %0
                        in (%1)
                    },
                ]
                    %2:f32[4][sharding={mesh<['x'=1:auto]>, [{}]}] = cos %1
                in (%2)"},
        );

        let values = [0.0f32, 0.5, 1.0, 1.5];
        let source = Array::from_host_buffer(
            &session,
            input_type.clone(),
            mesh.clone(),
            None,
            values_to_bytes::<f32>(&values).as_slice(),
        )
        .unwrap();
        let output = outer.executable().execute(&session, source).unwrap();

        let observed = read_first_shard::<f32>(client, &output);
        for (got, &input) in observed.iter().zip(values.iter()) {
            let expected = input.sin().cos();
            assert!((got - expected).abs() < 1e-5, "got {got}, expected ~{expected}");
        }
    }

    #[test]
    fn test_compiled_function_call_imports_captures_into_compile() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();

        let input_type = replicated_vector_type(&mesh, 4);
        let bias = Array::from_host_buffer(
            &session,
            input_type.clone(),
            mesh.clone(),
            None,
            values_to_bytes::<f32>(&[2.0, 2.0, 2.0, 2.0]).as_slice(),
        )
        .unwrap();
        let inner: CompiledFunction<ArrayType, ArrayType> = CompiledFunction::compile(
            |_, captures, x| Ok(x + captures[0].clone()),
            vec![bias],
            input_type.clone(),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let outer: CompiledFunction<ArrayType, ArrayType> = compile(
            move |x| inner.call(x).unwrap().sin().unwrap(),
            input_type.clone(),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();

        assert_eq!(captured_arrays(&outer), (0, 1));

        let input = Array::from_host_buffer(
            &session,
            input_type,
            mesh.clone(),
            None,
            values_to_bytes::<f32>(&[1.0, 2.0, 3.0, 4.0]).as_slice(),
        )
        .unwrap();
        let output = outer.executable().execute(&session, input).unwrap();
        let observed = read_first_shard::<f32>(client, &output);
        for (got, expected) in observed.iter().zip([3.0f32.sin(), 4.0f32.sin(), 5.0f32.sin(), 6.0f32.sin()]) {
            assert!((got - expected).abs() < 1e-5, "got {got}, expected ~{expected}");
        }
    }

    #[test]
    fn test_compiled_function_call_imports_captures_of_multiple_functions_into_compile() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();

        let input_type = replicated_vector_type(&mesh, 4);
        let left_bias = Array::from_host_buffer(
            &session,
            input_type.clone(),
            mesh.clone(),
            None,
            values_to_bytes::<f32>(&[2.0, 2.0, 2.0, 2.0]).as_slice(),
        )
        .unwrap();
        let right_bias = Array::from_host_buffer(
            &session,
            input_type.clone(),
            mesh.clone(),
            None,
            values_to_bytes::<f32>(&[10.0, 10.0, 10.0, 10.0]).as_slice(),
        )
        .unwrap();
        let left: CompiledFunction<ArrayType, ArrayType> = CompiledFunction::compile(
            |_, captures, x| Ok(x + captures[0].clone()),
            vec![left_bias],
            input_type.clone(),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let right: CompiledFunction<ArrayType, ArrayType> = CompiledFunction::compile(
            |_, captures, x| Ok(x + captures[0].clone()),
            vec![right_bias],
            input_type.clone(),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let outer: CompiledFunction<ArrayType, ArrayType> = compile(
            move |x| left.call(x.clone()).unwrap() + right.call(x).unwrap(),
            input_type.clone(),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();

        assert_eq!(captured_arrays(&outer), (0, 2));

        let input = Array::from_host_buffer(
            &session,
            input_type,
            mesh.clone(),
            None,
            values_to_bytes::<f32>(&[1.0, 2.0, 3.0, 4.0]).as_slice(),
        )
        .unwrap();
        let output = outer.executable().execute(&session, input).unwrap();
        let observed = read_first_shard::<f32>(client, &output);
        for (got, expected) in observed.iter().zip([14.0, 16.0, 18.0, 20.0]) {
            assert!((got - expected).abs() < 1e-5, "got {got}, expected ~{expected}");
        }
    }

    #[test]
    fn test_compiled_function_call_imports_captures_into_compile_under_jvp() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();

        let input_type = replicated_scalar_type(&mesh, DataType::F32);
        let bias = Array::from_host_buffer(
            &session,
            input_type.clone(),
            mesh.clone(),
            None,
            values_to_bytes::<f32>(&[2.0]).as_slice(),
        )
        .unwrap();
        let inner: CompiledFunction<ArrayType, ArrayType> = CompiledFunction::compile(
            |_, captures, x| Ok(x + captures[0].clone()),
            vec![bias],
            input_type.clone(),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let jvp_compiled: CompiledFunction<(ArrayType, ArrayType), (ArrayType, ArrayType)> = compile(
            move |(primal, tangent)| {
                let primal = primal.into_value();
                let tangent = tangent.into_value();
                let context = primal.context().clone();
                let (primal_output, tangent_output) = context
                    .jvp(
                        move |x, ()| {
                            let x = ValueProjection::<ArrayType>::into_projected(x).map_err(ProgramError::from)?;
                            Ok(inner.call(x)?.into_value())
                        },
                        primal,
                        tangent,
                        (),
                    )
                    .unwrap();
                (
                    ValueProjection::<ArrayType>::into_projected(primal_output).unwrap(),
                    ValueProjection::<ArrayType>::into_projected(tangent_output).unwrap(),
                )
            },
            (input_type.clone(), input_type.clone()),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();

        assert_eq!(captured_arrays(&jvp_compiled), (0, 1));
        assert_eq!(
            jvp_compiled.source_program().to_program_with_lifted_captures().unwrap().to_string(),
            indoc! {"
                lambda %0:f32[][sharding={mesh<['x'=1:auto]>, []}], %1:f32[][sharding={mesh<['x'=1:auto]>, []}] .
                let %2:f32[][sharding={mesh<['x'=1:auto]>, []}], %3:f32[][sharding={mesh<['x'=1:auto]>, []}] = \
                        call [derived_input_shardings=[_, _]] %0 %1 [
                    callee={
                        lambda %0:f32[][sharding={mesh<['x'=1:auto]>, []}], %1:f32[][sharding={mesh<['x'=1:auto]>, []}] .
                        let %2:f32[] = const session:f32[]
                            %3:f32[][sharding={mesh<['x'=1:auto]>, []}] = add %0 %2
                        in (%3, %1)
                    },
                ]
                in (%2, %3)"},
        );

        let primal = Array::from_host_buffer(
            &session,
            input_type.clone(),
            mesh.clone(),
            None,
            values_to_bytes::<f32>(&[3.0]).as_slice(),
        )
        .unwrap();
        let tangent = Array::from_host_buffer(
            &session,
            input_type,
            mesh.clone(),
            None,
            values_to_bytes::<f32>(&[4.0]).as_slice(),
        )
        .unwrap();
        let (primal_output, tangent_output) = jvp_compiled.executable().execute(&session, (primal, tangent)).unwrap();

        assert_eq!(read_first_shard::<f32>(client, &primal_output), vec![5.0]);
        assert_eq!(read_first_shard::<f32>(client, &tangent_output), vec![4.0]);
    }

    #[test]
    fn test_compiled_function_call_constrains_inputs_to_input_sharding_overrides() {
        let client = cpu_client(2);
        let mesh = two_device_mesh(client, MeshAxisType::Explicit);
        let session = Session::builder().client(client).build().unwrap();
        let replicated = |rank| Sharding::replicated(mesh.logical_mesh().clone(), rank);
        let sharded = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let vector_type = ArrayType::new_static(DataType::F32, [4]).with_sharding(replicated(1)).unwrap();
        let matrix_type = ArrayType::new_static(DataType::F32, [2, 4]).with_sharding(replicated(2)).unwrap();
        let array = |r#type: &ArrayType, values: &[f32]| {
            Array::from_host_buffer(
                &session,
                r#type.clone(),
                mesh.clone(),
                None,
                values_to_bytes::<f32>(values).as_slice(),
            )
            .unwrap()
        };
        let assert_close = |actual: Vec<f32>, expected: Vec<f32>| {
            assert_eq!(actual.len(), expected.len());
            assert!(actual.iter().zip(&expected).all(|(actual, expected)| (actual - expected).abs() < 1e-6));
        };
        let values = [0.0f32, 0.5, 1.0, 1.5];
        let input = array(&vector_type, &values);
        let options = CompilationOptions::new(mesh.clone()).with_input_shardings(vec![sharded.clone()]);

        // Executions reshard the replicated input to the override, and calls constrain it to the override in the
        // calling context, eagerly, inside another compilation, and under transforms.
        let function: CompiledFunction<ArrayType, ArrayType> =
            compile(|x| x.sin().unwrap(), vector_type.clone(), &session, options.clone()).unwrap();
        let executed = function.executable().execute(&session, input.clone()).unwrap();
        assert_eq!(executed.sharding(), &sharded);
        let called = function.call(input.clone()).unwrap();
        assert_eq!(called.r#type(), executed.r#type());
        assert_eq!(read_sharded_f32_array(&called), read_sharded_f32_array(&executed));
        let outer: CompiledFunction<ArrayType, ArrayType> = compile(
            |x| function.call(x).unwrap(),
            vector_type.clone(),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        assert_eq!(outer.output_types(), function.output_types());
        let outer_output = outer.executable().execute(&session, input.clone()).unwrap();
        assert_eq!(read_sharded_f32_array(&outer_output), read_sharded_f32_array(&executed));

        // Batching reshards the batched input, whose batch dimension stays replicated. Each device holds the columns
        // that it owns of both rows.
        let batched = batch(
            |x| Ok(function.call(ValueProjection::<ArrayType>::into_projected(x)?)?.into_value()),
            Value::Array(array(&matrix_type, &[0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5])),
            BatchAxis::new(0),
            BatchAxis::new(0),
            BatchAxisSpecification::default(),
        )
        .unwrap();
        let batched = ValueProjection::<ArrayType>::into_projected(batched).unwrap();
        assert_eq!(
            batched.sharding(),
            &Sharding::new(
                mesh.logical_mesh().clone(),
                vec![ShardingDimension::replicated(), ShardingDimension::sharded(["x"])]
            )
            .unwrap(),
        );
        assert_close(
            read_sharded_f32_array(&batched),
            [0.0f32, 0.5, 2.0, 2.5, 1.0, 1.5, 3.0, 3.5].into_iter().map(f32::sin).collect(),
        );

        // Forward mode differentiation reshards the tangent along with the primal.
        let (primal, tangent) = session
            .differentiate_at(Value::Array(input.clone()))
            .jvp(Value::Array(array(&vector_type, &[1.0, 1.0, 2.0, 2.0])), |x| {
                Ok(function.call(ValueProjection::<ArrayType>::into_projected(x)?)?.into_value())
            })
            .unwrap();
        let primal = ValueProjection::<ArrayType>::into_projected(primal).unwrap();
        let tangent = ValueProjection::<ArrayType>::into_projected(tangent).unwrap();
        assert_eq!(primal.r#type(), executed.r#type());
        assert_eq!(tangent.r#type(), executed.r#type());
        assert_eq!(read_sharded_f32_array(&primal), read_sharded_f32_array(&executed));
        assert_close(
            read_sharded_f32_array(&tangent),
            values
                .iter()
                .zip([1.0f32, 1.0, 2.0, 2.0])
                .map(|(value, tangent)| f32::cos(*value) * tangent)
                .collect(),
        );

        // Dispatcher calls constrain their inputs to the input types of their staged specializations alike.
        let dispatcher: CompiledFunctionDispatcher<(), ArrayType, ArrayType, _> =
            jit(|(), x: ArrayCompilationTracer| Ok::<_, Error>(x.sin()?), &session, options);
        let executed = dispatcher.execute((), input.clone()).unwrap();
        let called = dispatcher.call((), input).unwrap();
        assert_eq!(called.r#type(), executed.r#type());
        assert_eq!(read_sharded_f32_array(&called), read_sharded_f32_array(&executed));
    }

    #[test]
    fn test_compiled_function_call_accepts_placed_inputs_without_input_shardings() {
        let client = cpu_client(2);
        let shapes = |array: &Array| array.shards().iter().map(|shard| shard.shape().to_string()).collect::<Vec<_>>();
        let values = |array: &Array| {
            array
                .shards()
                .iter()
                .map(|shard| values_from_bytes::<f32>(&shard.copy_to_host_bytes().unwrap()))
                .collect::<Vec<_>>()
        };
        let input_values = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        for axis_type in [MeshAxisType::Auto, MeshAxisType::Explicit] {
            let mesh = two_device_mesh(client, axis_type);
            let session = Session::builder().client(client).build().unwrap();
            let sharded = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
            let vector_type = ArrayType::new_static(DataType::F32, [6]);
            let input = Array::from_host_buffer(
                &session,
                vector_type.clone(),
                mesh.clone(),
                Some(sharded.clone()),
                values_to_bytes(&input_values),
            )
            .unwrap();

            // A function compiled over a type without a sharding accepts the same type with any sharding, both when it
            // is executed and when another compiled function calls it with its own placement of that type. The call
            // keeps its input where it is, and the caller computes the values that an execution of the callee does.
            let identity: CompiledFunction<ArrayType, ArrayType> =
                compile(|x| x, vector_type.clone(), &session, CompilationOptions::new(mesh.clone())).unwrap();
            let doubled: CompiledFunction<ArrayType, ArrayType> = compile(
                |x| identity.call(x.clone()).unwrap() + x,
                vector_type.clone(),
                &session,
                CompilationOptions::new(mesh.clone()).with_input_shardings(vec![sharded.clone()]),
            )
            .unwrap();
            let executed = identity.executable().execute(&session, input.clone()).unwrap();
            let called = identity.call(input.clone()).unwrap();
            let doubled = doubled.executable().execute(&session, input).unwrap();
            assert_eq!(shapes(&executed), vec!["[6]", "[6]"]);
            assert_eq!(values(&executed), vec![input_values.to_vec(); 2]);

            // An eager call accepts the input that the execution accepts and returns what the execution returns.
            assert_eq!(called.sharding(), executed.sharding());
            assert!(called.is_committed());
            assert_eq!(shapes(&called), vec!["[6]", "[6]"]);
            assert_eq!(values(&called), vec![input_values.to_vec(); 2]);
            assert_eq!(doubled.sharding(), &sharded);
            assert!(doubled.is_committed());
            assert_eq!(shapes(&doubled), vec!["[3]", "[3]"]);
            assert_eq!(values(&doubled), vec![vec![2.0f32, 4.0, 6.0], vec![8.0, 10.0, 12.0]]);
        }
    }

    #[test]
    fn test_compiled_function_call_returns_output_sharding_overrides() {
        let client = cpu_client(2);
        let mesh = two_device_mesh(client, MeshAxisType::Explicit);
        let session = Session::builder().client(client).build().unwrap();
        let sharded = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let input_type = replicated_vector_type(&mesh, 4);
        let input = Array::from_host_buffer(
            &session,
            input_type.clone(),
            mesh.clone(),
            None,
            values_to_bytes::<f32>(&[0.0, 0.5, 1.0, 1.5]).as_slice(),
        )
        .unwrap();
        let options = CompilationOptions::new(mesh.clone()).with_output_shardings(vec![sharded.clone()]);

        // The override is staged on the output of the traced function, so calls return the output types that
        // executions return, both eagerly and inside another compilation.
        let function: CompiledFunction<ArrayType, ArrayType> =
            compile(|x| x.sin().unwrap(), input_type.clone(), &session, options.clone()).unwrap();
        let executed = function.executable().execute(&session, input.clone()).unwrap();
        assert_eq!(executed.sharding(), &sharded);
        let called = function.call(input.clone()).unwrap();
        assert_eq!(called.r#type(), executed.r#type());
        assert_eq!(read_sharded_f32_array(&called), read_sharded_f32_array(&executed));
        let outer: CompiledFunction<ArrayType, ArrayType> =
            compile(|x| function.call(x).unwrap(), input_type.clone(), &session, CompilationOptions::new(mesh.clone()))
                .unwrap();
        assert_eq!(outer.output_types(), function.output_types());

        // Executable and staged specializations of a dispatcher stage the override alike.
        let dispatcher: CompiledFunctionDispatcher<(), ArrayType, ArrayType, _> =
            jit(|(), x: ArrayCompilationTracer| Ok::<_, Error>(x.sin()?), &session, options);
        let executed = dispatcher.execute((), input.clone()).unwrap();
        assert_eq!(executed.sharding(), &sharded);
        let called = dispatcher.call((), input).unwrap();
        assert_eq!(called.r#type(), executed.r#type());
        assert_eq!(read_sharded_f32_array(&called), read_sharded_f32_array(&executed));
        let outer: CompiledFunction<ArrayType, ArrayType> =
            compile(|x| dispatcher.call((), x).unwrap(), input_type, &session, CompilationOptions::new(mesh)).unwrap();
        assert_eq!(outer.output_types(), std::slice::from_ref(executed.r#type().as_ref()));
    }

    #[test]
    fn test_compiled_function_call_agrees_with_execution_for_auto_axis_overrides() {
        let client = cpu_client(2);
        let mesh = two_device_mesh(client, MeshAxisType::Auto);
        let session = Session::builder().client(client).build().unwrap();
        let sharded = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let replicated = Sharding::replicated(mesh.logical_mesh().clone(), 1);
        let vector_type = ArrayType::new_static(DataType::F32, [4]).with_sharding(replicated.clone()).unwrap();
        let read = |array: &Array| array.copy_to_host().unwrap().elements::<f32>().unwrap();
        let assert_close = |actual: Vec<f32>, expected: Vec<f32>| {
            assert_eq!(actual.len(), expected.len());
            assert!(actual.iter().zip(&expected).all(|(actual, expected)| (actual - expected).abs() < 1e-5));
        };
        let values = [0.0f32, 0.5, 1.0, 1.5];
        let input = Array::from_host_buffer(
            &session,
            vector_type.clone(),
            mesh.clone(),
            None,
            values_to_bytes::<f32>(&values).as_slice(),
        )
        .unwrap();
        let options = CompilationOptions::new(mesh.clone())
            .with_input_shardings(vec![sharded.clone()])
            .with_output_shardings(vec![sharded.clone()]);
        let function: CompiledFunction<ArrayType, ArrayType> =
            compile(|x| x.sin().unwrap(), vector_type.clone(), &session, options).unwrap();

        // Types record no placement over auto mesh axes, so calls and executions return the same replicated output
        // type, and the call no longer rejects the replicated input. The runtime placement of the executed and eagerly
        // called outputs is the override.
        let executed = function.executable().execute(&session, input.clone()).unwrap();
        assert_eq!(executed.r#type().sharding(), Some(&replicated));
        assert_eq!(executed.sharding(), &sharded);
        let called = function.call(input.clone()).unwrap();
        assert_eq!(called.r#type(), executed.r#type());
        assert_eq!(called.sharding(), &sharded);
        assert_close(read(&called), values.iter().copied().map(f32::sin).collect());
        let outer: CompiledFunction<ArrayType, ArrayType> = compile(
            |x| function.call(x).unwrap(),
            vector_type.clone(),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        assert_eq!(outer.output_types(), function.output_types());

        // Forward and reverse mode differentiation agree with the uncompiled derivatives.
        let (primal, tangent) = session
            .differentiate_at(Value::Array(input.clone()))
            .jvp(Value::Array(input.clone()), |x| {
                Ok(function.call(ValueProjection::<ArrayType>::into_projected(x)?)?.into_value())
            })
            .unwrap();
        let primal = ValueProjection::<ArrayType>::into_projected(primal).unwrap();
        let tangent = ValueProjection::<ArrayType>::into_projected(tangent).unwrap();
        assert_eq!(primal.r#type(), executed.r#type());
        assert_eq!(tangent.r#type(), executed.r#type());
        assert_close(read(&tangent), values.iter().map(|value| f32::cos(*value) * value).collect());
        let total: CompiledFunction<ArrayType, ArrayType> = compile(
            |x| function.call(x).unwrap().reduce(&[0], ReductionKind::Sum).unwrap(),
            vector_type.clone(),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let gradient: CompiledFunction<ArrayType, ArrayType> = total.gradient(&session).unwrap();
        let gradient = gradient.executable().execute(&session, input.clone()).unwrap();
        assert_eq!(gradient.r#type().as_ref(), &vector_type);
        assert_close(read(&gradient), values.iter().copied().map(f32::cos).collect());

        // Batching places the batched input over the override, with a replicated batch dimension.
        let matrix_type = ArrayType::new_static(DataType::F32, [2, 4])
            .with_sharding(Sharding::replicated(mesh.logical_mesh().clone(), 2))
            .unwrap();
        let matrix_values = [0.0f32, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5];
        let matrix = Array::from_host_buffer(
            &session,
            matrix_type.clone(),
            mesh.clone(),
            None,
            values_to_bytes::<f32>(&matrix_values),
        )
        .unwrap();
        let batched = batch(
            |x| Ok(function.call(ValueProjection::<ArrayType>::into_projected(x)?)?.into_value()),
            Value::Array(matrix),
            BatchAxis::new(0),
            BatchAxis::new(0),
            BatchAxisSpecification::default(),
        )
        .unwrap();
        let batched = ValueProjection::<ArrayType>::into_projected(batched).unwrap();
        assert_eq!(batched.r#type().as_ref(), &matrix_type);
        assert_close(read(&batched), matrix_values.iter().copied().map(f32::sin).collect());
    }

    #[test]
    fn test_compiled_function_call_agrees_with_execution_on_device_assignment_origin() {
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let devices = session.addressable_devices().unwrap();
        let target = devices[1];
        let default = session.with_default_device(target).unwrap();
        let rebound = session.with_default_device(devices[0]).unwrap();
        let mesh = DeviceMesh::new(LogicalMesh::single_device(), vec![target]).unwrap();
        let scalar_type = ArrayType::scalar(DataType::F32);
        let identity = |input: ArrayCompilationTracer| input;
        // The caller and committed inputs provide the assignment of an anonymous function mesh.
        // The handles that originally compiled the functions do not affect that decision.
        let shared = compile::<ArrayType, ArrayType, _>(
            identity,
            scalar_type.clone(),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let implicit = compile::<ArrayType, ArrayType, _>(
            identity,
            scalar_type.clone(),
            &default,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let explicit = compile::<ArrayType, ArrayType, _>(
            move |input: ArrayCompilationTracer| input.place(&target, None).unwrap(),
            scalar_type.clone(),
            &default,
            CompilationOptions::new(mesh),
        )
        .unwrap();

        for (caller, is_local_default) in [(&default, true), (&rebound, false)] {
            let upload =
                |handle| Array::from_host_buffer(handle, scalar_type.clone(), None, None, 5f32.to_ne_bytes()).unwrap();
            let uncommitted = upload(caller);
            let committed_shared = uncommitted.to_placement(caller, target).unwrap();
            let committed_local = upload(&default).with_session(caller).unwrap().with_committed(true);
            for (input, follows_caller) in
                [(uncommitted, is_local_default), (committed_shared, false), (committed_local, true)]
            {
                for (function, commits_output, locally_assigned) in
                    [(&shared, false, follows_caller), (&implicit, false, follows_caller), (&explicit, true, false)]
                {
                    let executable = function.executable();
                    let called = function.call(input.clone()).unwrap();
                    let executed = executable.execute(caller, input.clone()).unwrap();
                    let executed_async = executable.execute_async(caller, input.clone()).unwrap().into_output();
                    for output in [called, executed, executed_async] {
                        assert_eq!(output.mesh().devices(), [target]);
                        assert_eq!(output.is_committed(), commits_output || input.is_committed());
                        assert_eq!(output.is_locally_assigned(), locally_assigned);
                        assert_eq!(read_sharded_f32_array(&output), vec![5.0]);
                    }
                }
            }
        }
    }

    #[test]
    fn test_compiled_function_call_reuses_executable_across_output_device_assignments() {
        let session = Session::builder().client(cpu_client(2)).build().unwrap();
        let fixture = OutputAssignmentFixture::new(&session);
        for places_on_device in [true, false] {
            let function = fixture.shared().compile_staged_function(fixture.stage(places_on_device)).unwrap();
            let executable = function.executable();
            for (caller, locally_assigned) in [(fixture.local(), !places_on_device), (fixture.shared(), false)] {
                let input = OutputAssignmentFixture::upload(caller);
                let direct = if places_on_device {
                    input.place(&fixture.device(), None).unwrap()
                } else {
                    input.place(&Memory::Device, None).unwrap()
                };
                fixture.assert_output(&direct, locally_assigned);
                fixture.assert_output(&function.call(input.clone()).unwrap(), locally_assigned);
                fixture.assert_output(&executable.execute(caller, input.clone()).unwrap(), locally_assigned);
                fixture
                    .assert_output(&executable.execute_async(caller, input).unwrap().into_output(), locally_assigned);
            }
        }
        assert_eq!(session.compilation_cache().statistics().compilations, 1);
        assert_eq!(session.compilation_cache().program_count(), 1);
    }

    #[test]
    fn test_compiled_function_call_places_captures_on_input_devices() {
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let devices = client.addressable_devices().unwrap();
        let mesh = |index: usize| {
            let device = Device::from_pjrt(&devices[index]).unwrap();
            let logical_mesh = LogicalMesh::new(vec![MeshAxis::new("x", 1, MeshAxisType::Explicit).unwrap()]).unwrap();
            DeviceMesh::new(logical_mesh, vec![device]).unwrap()
        };
        let first = mesh(0);
        let second = mesh(1);
        let vector_type = ArrayType::new_static(DataType::F32, [2]);
        let upload = |mesh: Option<&DeviceMesh>, values: [f32; 2]| {
            Array::from_host_buffer(&session, vector_type.clone(), mesh.cloned(), None, values_to_bytes(&values))
                .unwrap()
        };
        let capture = upload(Some(&second), [2.0, 4.0]);
        let function: CompiledFunction<ArrayType, ArrayType> = CompiledFunction::compile(
            |_, captures, x| Ok(x + captures[0].clone()),
            vec![capture.clone()],
            vector_type.clone(),
            &session,
            CompilationOptions::new(second.clone()),
        )
        .unwrap();
        assert_eq!(captured_arrays(&function), (0, 1));

        let callee = Arc::new(function.source_program().to_program_with_lifted_captures().unwrap());
        let regions = AttachedRegions::Callees(std::slice::from_ref(&callee));
        let driver = EagerInterpretationDriver::new(&regions);
        for placement in [None, Some(&first), Some(&second)] {
            let input = upload(placement, [1.0, 3.0]);
            // The capture is replicated, so the function holds it as a session constant of a type that names no mesh,
            // which an eager call places on the devices of the call. A call that does not record the mesh of its
            // function (e.g., one built without `call_operation`) runs where its input runs.
            let mut interpreted =
                CallOperation::new(0).interpret(&session, &driver, &[Value::Array(input.clone())]).unwrap();
            let interpreted = ValueProjection::<ArrayType>::into_projected(interpreted.remove(0)).unwrap();
            assert_eq!(interpreted.mesh().devices(), input.mesh().devices());
            assert_eq!(interpreted.is_committed(), input.is_committed());
            assert_eq!(interpreted.is_locally_assigned(), input.is_locally_assigned());
            assert_eq!(interpreted.copy_to_host().unwrap().elements::<f32>().unwrap(), [3.0, 7.0]);

            // The function was compiled for a named mesh, so an eager call of it runs there and commits its output, as
            // its execution does, and both reject an input committed to other devices.
            let called = function.call(input.clone());
            let executed = function.executable().execute(&session, input.clone());
            if placement == Some(&first) {
                let message = "input 0 is committed to devices [0], but the executable requires [1]";
                assert_eq!(called.unwrap_err().to_string(), message);
                assert_eq!(executed.unwrap_err().to_string(), message);
                continue;
            }
            for output in [called.unwrap(), executed.unwrap()] {
                assert_eq!(output.mesh(), &second);
                assert!(output.is_committed());
                assert!(!output.is_locally_assigned());
                assert_eq!(output.copy_to_host().unwrap().elements::<f32>().unwrap(), [3.0, 7.0]);
            }
        }
        assert_eq!(capture.mesh(), &second);
        assert!(capture.is_committed());
    }

    #[test]
    fn test_compiled_function_call_checks_committed_public_input_devices() {
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let devices = two_device_mesh(client, MeshAxisType::Explicit);
        let single = |axis, index: usize| {
            let logical = LogicalMesh::new(vec![MeshAxis::new(axis, 1, MeshAxisType::Explicit).unwrap()]).unwrap();
            DeviceMesh::new(logical, vec![devices.devices()[index]]).unwrap()
        };
        let first = single("x", 0);
        let second = single("x", 1);
        let renamed = single("y", 1);
        let scalar_type = ArrayType::scalar(DataType::F32);
        let upload = |mesh: Option<&DeviceMesh>, x: f32| {
            Array::from_host_buffer(&session, scalar_type.clone(), mesh.cloned(), None, x.to_ne_bytes()).unwrap()
        };
        let capture = upload(Some(&first), 1.0);
        let uncommitted = upload(None, 2.0);
        let wrong = upload(Some(&first), 3.0);
        let compatible = upload(Some(&renamed), 3.0);
        let replicated = Sharding::replicated(second.logical_mesh().clone(), 0);
        let options = CompilationOptions::new(second.clone());
        for options in [
            options.clone().with_output_shardings(vec![replicated.clone()]),
            options.with_input_shardings(vec![replicated.clone(), replicated.clone()]),
        ] {
            let function: CompiledFunction<(ArrayType, ArrayType), ArrayType> = CompiledFunction::compile(
                |_, captures, (x, y)| Ok(x + y + captures[0].clone()),
                vec![capture.clone()],
                (scalar_type.clone(), scalar_type.clone()),
                &session,
                options,
            )
            .unwrap();
            let caller: StagedFunction<(ArrayType, ArrayType), ArrayType> = stage(
                |inputs| function.call(inputs).unwrap(),
                (scalar_type.clone(), scalar_type.clone()),
                CompilationOptions::new(second.clone()),
            )
            .unwrap();
            let program = caller.source_program().to_program_with_lifted_captures().unwrap();
            let invalid = (uncommitted.clone(), wrong.clone());
            let error = ExecutionError::CommittedInputDeviceMismatch {
                index: 1,
                actual: vec![first.devices()[0].id()],
                expected: vec![second.devices()[0].id()],
            };
            let interpret = |input: &Array| {
                let mut inputs = caller.source_program().captures().to_vec();
                inputs.extend([Value::Array(uncommitted.clone()), Value::Array(input.clone())]);
                program.interpret_in_context(&session, inputs)
            };
            assert_eq!(interpret(&wrong).unwrap_err(), ProgramError::InvalidArgument { message: error.to_string() });
            let called = function.call(invalid.clone()).unwrap_err();
            assert_eq!(called, ProgramError::InvalidArgument { message: error.to_string() });
            assert_eq!(
                function.executable().execute(&session, invalid.clone()).unwrap_err().to_string(),
                error.to_string()
            );
            assert_eq!(
                function.executable().execute_async(&session, invalid).err().unwrap().to_string(),
                error.to_string()
            );

            let valid = (uncommitted.clone(), compatible.clone());
            let interpreted =
                ValueProjection::<ArrayType>::into_projected(interpret(&compatible).unwrap().remove(0)).unwrap();
            for output in [
                interpreted,
                function.call(valid.clone()).unwrap(),
                function.executable().execute(&session, valid).unwrap(),
            ] {
                assert_eq!(output.mesh(), &second);
                assert_eq!(output.copy_to_host().unwrap().elements::<f32>().unwrap(), [6.0]);
            }
        }
    }

    #[test]
    fn test_compiled_function_call_preserves_declared_input_sharding() {
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let mesh = two_device_mesh(client, MeshAxisType::Explicit);
        let split = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let vector_type = ArrayType::new_static(DataType::F32, [4]);
        let declared = vector_type.clone().with_sharding(split.clone()).unwrap();
        let function: CompiledFunction<ArrayType, ArrayType> =
            compile(|x| x, declared, &session, CompilationOptions::new(mesh.clone())).unwrap();
        let input =
            Array::from_host_buffer(&session, vector_type, mesh, None, values_to_bytes(&[1f32, 2., 3., 4.])).unwrap();
        let callee = Arc::new(function.source_program().to_program_with_lifted_captures().unwrap());
        let regions = AttachedRegions::Callees(std::slice::from_ref(&callee));
        let driver = EagerInterpretationDriver::new(&regions);
        let interpreted = CallOperation::new(0)
            .interpret(&session, &driver, &[Value::Array(input.clone())])
            .unwrap()
            .remove(0);
        for output in [
            ValueProjection::<ArrayType>::into_projected(interpreted).unwrap(),
            function.call(input.clone()).unwrap(),
            function.executable().execute(&session, input).unwrap(),
        ] {
            assert_eq!(output.sharding(), &split);
            assert_eq!(output.copy_to_host().unwrap().elements::<f32>().unwrap(), [1.0, 2.0, 3.0, 4.0]);
        }
    }

    #[test]
    fn test_compiled_function_call_checks_device_order_for_bufferless_inputs() {
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let mesh = two_device_mesh(client, MeshAxisType::Auto);
        let reversed =
            DeviceMesh::new(mesh.logical_mesh().clone(), mesh.devices().iter().rev().copied().collect()).unwrap();
        let vector_type = ArrayType::new_static(DataType::Zero, [4]);
        let sharding = Sharding::replicated(mesh.logical_mesh().clone(), 1);
        let input = Array::from_host_buffer(&session, vector_type.clone(), reversed.clone(), None, []).unwrap();
        let options = CompilationOptions::new(mesh.clone()).with_output_shardings(vec![sharding]);
        let dispatcher: CompiledFunctionDispatcher<(), ArrayType, ArrayType, _> =
            jit(|(), x: ArrayCompilationTracer| Ok(x), &session, options.clone());
        let function: CompiledFunction<ArrayType, ArrayType> = compile(|x| x, vector_type, &session, options).unwrap();
        let error = ExecutionError::CommittedInputDeviceMismatch {
            index: 0,
            actual: reversed.devices().iter().map(Device::id).collect(),
            expected: mesh.devices().iter().map(Device::id).collect(),
        };
        assert_eq!(
            function.call(input.clone()).unwrap_err(),
            ProgramError::InvalidArgument { message: error.to_string() }
        );
        assert_eq!(dispatcher.call((), input.clone()).unwrap_err().to_string(), error.to_string());
        assert_eq!(dispatcher.execute((), input.clone()).unwrap_err().to_string(), error.to_string());
        assert_eq!(function.executable().execute(&session, input).unwrap_err().to_string(), error.to_string());
    }

    #[test]
    fn test_compiled_function_call_captures_follow_the_call() {
        // A capture whose type records nothing beyond replication names no mesh in the types of the function, so a
        // function that names no devices runs where its call runs whatever the devices of its captures, as JAX 0.12.0.1
        // returns `[11, 22]` on both devices, committed, for `jit(lambda x: x + c)(y)` with `y` on two devices and `c`
        // closed over, uncommitted or committed to those devices, directly and nested in another `jit` function.
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let first_device = Device::from_pjrt(&client.addressable_devices().unwrap()[0]).unwrap();
        let single_device_mesh = DeviceMesh::new(LogicalMesh::single_device(), vec![first_device]).unwrap();
        let pair_mesh = two_device_mesh(client, MeshAxisType::Auto);
        let vector_type = ArrayType::new_static(DataType::F32, [2]);
        let pair_type = vector_type
            .clone()
            .with_sharding(Sharding::replicated(pair_mesh.logical_mesh().clone(), 1))
            .unwrap();
        let upload = |r#type: &ArrayType, mesh: Option<&DeviceMesh>, values: [f32; 2]| {
            Array::from_host_buffer(&session, r#type.clone(), mesh.cloned(), None, values_to_bytes(&values)).unwrap()
        };
        let uncommitted = upload(&vector_type, None, [10.0, 20.0]);
        let committed = upload(&pair_type, Some(&pair_mesh), [10.0, 20.0]);
        let pair_input = upload(&pair_type, Some(&pair_mesh), [1.0, 2.0]);
        let single_input = upload(&vector_type, None, [1.0, 2.0]);
        let observe = |array: Array| {
            let devices = array.mesh().devices().iter().map(Device::id).collect::<Vec<_>>();
            (devices, array.is_committed(), array.copy_to_host().unwrap().elements::<f32>().unwrap())
        };
        let mut program_counts = Vec::new();
        for capture in [uncommitted.clone(), committed.clone()] {
            let function: CompiledFunction<ArrayType, ArrayType> = CompiledFunction::compile(
                |_, captures, x| Ok(x + captures[0].clone()),
                vec![capture],
                vector_type.clone(),
                &session,
                CompilationOptions::new(single_device_mesh.clone()),
            )
            .unwrap();
            assert_eq!(function.output_types(), [vector_type.clone()]);
            // The capture never changes the public signature of the executable.
            let lowered = function.function.lowered().lowered_program();
            assert_eq!(
                lowered.invocation().logical_input_types()[lowered.invocation().logical_input_types().len() - 1],
                vector_type
            );
            assert_eq!(lowered.session_constants().len(), 1);
            program_counts.push(session.cached_program_count());
            let callee = function.clone();
            let caller: CompiledFunction<ArrayType, ArrayType> = compile(
                move |y| callee.call(y).unwrap(),
                pair_type.clone(),
                &session,
                CompilationOptions::new(pair_mesh.clone()),
            )
            .unwrap();
            program_counts.push(session.cached_program_count());
            for output in [
                function.call(pair_input.clone()).unwrap(),
                function.call(pair_input.clone()).unwrap(),
                caller.executable().execute(&session, pair_input.clone()).unwrap(),
            ] {
                assert_eq!(observe(output), (vec![0, 1], true, vec![11.0, 22.0]));
            }
            program_counts.push(session.cached_program_count());
            for output in [
                function.call(single_input.clone()).unwrap(),
                function.call(single_input.clone()).unwrap(),
                function.executable().execute(&session, single_input.clone()).unwrap(),
            ] {
                assert_eq!(observe(output), (vec![0], false, vec![11.0, 22.0]));
            }
            program_counts.push(session.cached_program_count());
        }
        // The function, its caller, and its eager call on the two devices each compile once, an eager call on its own
        // device reuses the executable of the function, and the function and its caller with the committed capture
        // reuse the executables with the uncommitted one, whose modules and input placements are the same (each
        // request still passes its own array as the hidden input).
        assert_eq!(program_counts, [1, 2, 3, 3, 3, 3, 3, 3]);

        // The same array captured twice is one hidden input, and a capture that the function does not use is none.
        let function: CompiledFunction<ArrayType, ArrayType> = CompiledFunction::compile(
            |_, captures, x| Ok(x + captures[0].clone() + captures[1].clone()),
            vec![committed.clone(), committed.clone()],
            vector_type.clone(),
            &session,
            CompilationOptions::new(single_device_mesh.clone()),
        )
        .unwrap();
        assert_eq!(function.function.lowered().lowered_program().session_constants().len(), 1);
        assert_eq!(observe(function.executable().execute(&session, single_input.clone()).unwrap()).2, [21.0, 42.0]);
        let function: CompiledFunction<ArrayType, ArrayType> = CompiledFunction::compile(
            |_, _, x| Ok(x),
            vec![committed],
            vector_type.clone(),
            &session,
            CompilationOptions::new(single_device_mesh),
        )
        .unwrap();
        assert_eq!(function.function.lowered().lowered_program().session_constants().len(), 0);
    }

    #[test]
    fn test_compiled_function_call_releases_captures_with_the_function() {
        // A capture lives as long as a function or a program that holds it. The eager dispatch cache keeps the program
        // of every eager call, but its keys and entries hold captures without their storage, so it never keeps a
        // capture alive, whether the call runs on the device of the capture or on other devices, where the capture
        // is placed once for the array and released with the array and its retentions, which the function owns here.
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let first_device = Device::from_pjrt(&client.addressable_devices().unwrap()[0]).unwrap();
        let single_device_mesh = DeviceMesh::new(LogicalMesh::single_device(), vec![first_device]).unwrap();
        let pair_mesh = two_device_mesh(client, MeshAxisType::Auto);
        let vector_type = ArrayType::new_static(DataType::F32, [2]);
        let pair_type = vector_type
            .clone()
            .with_sharding(Sharding::replicated(pair_mesh.logical_mesh().clone(), 1))
            .unwrap();
        let upload = |r#type: &ArrayType, mesh: Option<&DeviceMesh>, values: [f32; 2]| {
            Array::from_host_buffer(&session, r#type.clone(), mesh.cloned(), None, values_to_bytes(&values)).unwrap()
        };
        let single_input = upload(&vector_type, None, [1.0, 2.0]);
        let pair_input = upload(&pair_type, Some(&pair_mesh), [1.0, 2.0]);
        for input in [single_input, pair_input] {
            let capture = upload(&vector_type, None, [10.0, 20.0]);
            let buffer = Arc::downgrade(capture.shards()[0].buffer().unwrap());
            let function: CompiledFunction<ArrayType, ArrayType> = CompiledFunction::compile(
                |_, captures, x| Ok(x + captures[0].clone()),
                vec![capture],
                vector_type.clone(),
                &session,
                CompilationOptions::new(single_device_mesh.clone()),
            )
            .unwrap();
            let output = function.call(input.clone()).unwrap();
            assert_eq!(output.copy_to_host().unwrap().elements::<f32>().unwrap(), [11.0, 22.0]);
            assert!(buffer.upgrade().is_some());
            drop((function, output));
            assert!(buffer.upgrade().is_none(), "the capture of a call on {:?} is still alive", input.mesh());
        }
    }

    #[test]
    fn test_compiled_function_call_places_captures_once_for_each_mesh() {
        // A capture that is not on the devices where a function receives it is placed there once for the array and
        // mesh (refer to `Session::place_constant`), whether it is on the same devices, on other devices of the same
        // mesh topology, or on a mesh of another topology, so that repeated executions, eager calls, and
        // interpretations of a call, after the first application of each path, create the same arrays wherever the
        // capture lives.
        let client = cpu_client(4);
        let session = Session::builder().client(client).build().unwrap();
        let devices = client
            .addressable_devices()
            .unwrap()
            .iter()
            .map(|device| Device::from_pjrt(device).unwrap())
            .collect::<Vec<_>>();
        let single = |device: Device| DeviceMesh::new(LogicalMesh::single_device(), vec![device]).unwrap();
        let pair_mesh = two_device_mesh(client, MeshAxisType::Auto);
        let vector_type = ArrayType::new_static(DataType::F32, [2]);
        let upload = |mesh: &DeviceMesh| {
            Array::from_host_buffer(&session, vector_type.clone(), mesh.clone(), None, values_to_bytes(&[10f32, 20.0]))
                .unwrap()
        };
        let input =
            Array::from_host_buffer(&session, vector_type.clone(), None, None, values_to_bytes(&[1f32, 2.0])).unwrap();
        let mut created = Vec::new();
        for capture in [upload(&single(devices[0])), upload(&single(devices[1])), upload(&pair_mesh)] {
            let function: CompiledFunction<ArrayType, ArrayType> = CompiledFunction::compile(
                |_, captures, x| Ok(x + captures[0].clone()),
                vec![capture],
                vector_type.clone(),
                &session,
                CompilationOptions::new(single(devices[0])),
            )
            .unwrap();
            let callee = Arc::new(function.source_program().to_program_with_lifted_captures().unwrap());
            let regions = AttachedRegions::Callees(std::slice::from_ref(&callee));
            let driver = EagerInterpretationDriver::new(&regions);
            let interpret = || {
                CallOperation::new(0).interpret(&session, &driver, &[Value::Array(input.clone())]).unwrap();
            };
            let paths: [&dyn Fn(); 3] = [
                &|| drop(function.executable().execute(&session, input.clone()).unwrap()),
                &|| drop(function.call(input.clone()).unwrap()),
                &interpret,
            ];
            for path in paths {
                path();
                let before = session.array_statistics().created_arrays;
                for _ in 0..3 {
                    path();
                }
                created.push(session.array_statistics().created_arrays - before);
            }
        }
        // An execution creates its output, and an eager call and an interpreted call also create a handle of the placed
        // capture that refers to its buffers, the same count wherever the capture lives, so none of them moves it
        // again.
        assert_eq!(created, [3, 6, 6, 3, 6, 6, 3, 6, 6]);
    }

    #[test]
    fn test_compiled_function_call_of_a_memory_placement_runs_where_its_caller_runs() {
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let devices = client
            .addressable_devices()
            .unwrap()
            .iter()
            .map(|device| Device::from_pjrt(device).unwrap())
            .collect::<Vec<_>>();
        let mesh = |device: Device| DeviceMesh::new(LogicalMesh::single_device(), vec![device]).unwrap();
        let vector_type = ArrayType::new_static(DataType::F32, [4]);
        let pinned_host = Memory::Host { pinned: true };
        let function: CompiledFunction<ArrayType, ArrayType> = compile(
            |x: ArrayCompilationTracer| x.place(&pinned_host, None).unwrap(),
            vector_type.clone(),
            &session,
            CompilationOptions::new(mesh(devices[0])),
        )
        .unwrap();
        let caller: CompiledFunction<ArrayType, ArrayType> = compile(
            |x| function.call(x).unwrap(),
            vector_type.clone(),
            &session,
            CompilationOptions::new(mesh(devices[1])),
        )
        .unwrap();
        let input = Array::from_host_buffer(
            &session,
            vector_type,
            mesh(devices[1]),
            None,
            values_to_bytes(&[1f32, 2.0, 3.0, 4.0]),
        )
        .unwrap()
        .with_committed(true);

        // A function whose body only moves its value to another memory names no devices, so a call of it runs where
        // its committed input or its caller runs and commits its output there, in the memory that it requests, as
        // JAX runs a `jit` function whose body only calls `jax.device_put(x, jax.memory.Space.Host)` where its argument
        // is, directly and nested in another `jit` function alike. Only a direct execution of the function runs on the
        // device that it was compiled for.
        for output in [function.call(input.clone()).unwrap(), caller.executable().execute(&session, input).unwrap()] {
            assert_eq!(output.mesh().devices(), [devices[1]]);
            assert_eq!(output.r#type().memory(), pinned_host);
            assert!(output.is_committed());
            assert_eq!(output.copy_to_host().unwrap().elements::<f32>().unwrap(), [1.0, 2.0, 3.0, 4.0]);
        }
    }

    #[test]
    fn test_compiled_function_call_names_no_devices_when_pruning_drops_its_requests() {
        // `g(x) = (sin(x), place(x, CPU 1))`, compiled for CPU 1, names that device, but `h(x) = g(x).0` drops the only
        // output that the placement computes, so its call of `g`, pruned to the first output, names no devices, as JAX
        // 0.12.0.1 lowers `jit(lambda x: g(x)[0])` without the dropped placement (`{CpuDevice(id=0)} False` for an
        // uncommitted `x`). `h` therefore runs on the device of the anonymous mesh that it was compiled for, eagerly
        // and when executed directly, as JAX runs it under `default_device`, without committing its output. An eager
        // call of `g` itself runs all of `g`, which names CPU 1, and commits its outputs there (refer to the departure
        // on devices inside a compiled function), whichever output its caller then uses.
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let devices = client
            .addressable_devices()
            .unwrap()
            .iter()
            .map(|device| Device::from_pjrt(device).unwrap())
            .collect::<Vec<_>>();
        let single = |device: Device| DeviceMesh::new(LogicalMesh::single_device(), vec![device]).unwrap();
        let vector_type = ArrayType::new_static(DataType::F32, [2]);
        let second = devices[1];
        let g: CompiledFunction<ArrayType, (ArrayType, ArrayType)> = compile(
            move |x: ArrayCompilationTracer| (x.sin().unwrap(), x.place(&second, None).unwrap()),
            vector_type.clone(),
            &session,
            CompilationOptions::new(single(devices[1])),
        )
        .unwrap();
        let input =
            Array::from_host_buffer(&session, vector_type.clone(), None, None, values_to_bytes(&[0f32, 0.0])).unwrap();
        let observe =
            |array: Array| (array.mesh().devices().iter().map(Device::id).collect::<Vec<_>>(), array.is_committed());
        let mut observed = Vec::new();
        for device in devices.clone() {
            let callee = g.clone();
            let h: CompiledFunction<ArrayType, ArrayType> = compile(
                move |x| callee.call(x).unwrap().0,
                vector_type.clone(),
                &session,
                CompilationOptions::new(single(device)),
            )
            .unwrap();
            observed.push(observe(h.executable().execute(&session, input.clone()).unwrap()));
            observed.push(observe(h.call(input.clone()).unwrap()));
        }
        observed.push(observe(g.call(input.clone()).unwrap().0));
        assert_eq!(observed, [(vec![0], false), (vec![0], false), (vec![1], false), (vec![1], false), (vec![1], true)]);
    }

    #[test]
    fn test_compiled_function_call_commits_outputs_only_for_live_placement_requests() {
        // `f(x) = (x, place(x, DeviceMemory))` commits both of its outputs, and a wrapper that returns only the first
        // one requests no placement, because no output of the wrapper depends on the placement, so an uncommitted
        // input leaves its output uncommitted, as JAX 0.12.0.1 returns `(True, True, False)` for the analogous
        // `jit` functions.
        let client = cpu_client(1);
        let session = Session::builder().client(client).build().unwrap();
        let device = Device::from_pjrt(&client.addressable_devices().unwrap()[0]).unwrap();
        let mesh = DeviceMesh::new(LogicalMesh::single_device(), vec![device]).unwrap();
        let vector_type = ArrayType::new_static(DataType::F32, [4]);
        let input = Array::from_host_buffer(&session, vector_type.clone(), None, None, [0u8; 16]).unwrap();
        let placing: CompiledFunction<ArrayType, (ArrayType, ArrayType)> = compile(
            |x: ArrayCompilationTracer| (x.clone(), x.place(&Memory::Device, None).unwrap()),
            vector_type.clone(),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let wrapper: CompiledFunction<ArrayType, ArrayType> = compile(
            |x| placing.call(x).unwrap().0,
            vector_type.clone(),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let (first, second) = placing.call(input.clone()).unwrap();
        assert_eq!(
            (
                first.is_committed(),
                second.is_committed(),
                wrapper.call(input.clone()).unwrap().is_committed(),
                wrapper.executable().execute(&session, input).unwrap().is_committed(),
            ),
            (true, true, false, false),
        );
    }

    #[test]
    fn test_compiled_function_call_without_outputs() {
        // A callee without outputs is called eagerly and inside another compiled function like any other callee, and
        // the call stages nothing that its caller would return.
        let client = cpu_client(2);
        let mesh = two_device_mesh(client, MeshAxisType::Auto);
        let session = Session::builder().client(client).build().unwrap();
        let vector_type = ArrayType::new_static(DataType::F32, [4]);
        let input =
            Array::from_host_buffer(&session, vector_type.clone(), mesh.clone(), None, values_to_bytes(&[1.0f32; 4]))
                .unwrap();
        let function: CompiledFunction<ArrayType, ()> = compile(
            |_: ArrayCompilationTracer| (),
            vector_type.clone(),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        assert_eq!(function.call(input.clone()), Ok(()));
        let caller: CompiledFunction<ArrayType, ArrayType> = compile(
            |x: ArrayCompilationTracer| {
                function.call(x.clone()).unwrap();
                x
            },
            vector_type,
            &session,
            CompilationOptions::new(mesh),
        )
        .unwrap();
        assert_eq!(
            caller.source_program().program().to_string(),
            indoc! {"
                lambda %0:f32[4] .
                in (%0)"},
        );
        let output = caller.executable().execute(&session, input).unwrap();
        assert_eq!(output.copy_to_host().unwrap().elements::<f32>().unwrap(), vec![1.0; 4]);
    }

    #[test]
    fn test_compiled_function_call_with_donated_input() {
        // Donation belongs to the executable of a function. An execution may reuse the buffer of a donated input,
        // while a call, eager or inside another compiled function, leaves its input readable and computes the same
        // values.
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let vector_type = replicated_vector_type(&mesh, 3);
        let function: CompiledFunction<ArrayType, ArrayType> = compile(
            |x| x.clone() + x,
            vector_type.clone(),
            &session,
            CompilationOptions::new(mesh.clone()).with_donation_flags(true),
        )
        .unwrap();
        let input = Array::from_host_buffer(
            &session,
            vector_type.clone(),
            mesh.clone(),
            None,
            values_to_bytes(&[1f32, 2., 3.]),
        )
        .unwrap();
        let read = |array: &Array| array.copy_to_host().unwrap().elements::<f32>().unwrap();
        let called = function.call(input.clone()).unwrap();
        assert_eq!(read(&called), vec![2., 4., 6.]);
        assert_eq!(read(&input), vec![1., 2., 3.]);
        let caller: CompiledFunction<ArrayType, ArrayType> =
            compile(|x| function.call(x).unwrap(), vector_type, &session, CompilationOptions::new(mesh)).unwrap();
        assert_eq!(read(&caller.executable().execute(&session, input.clone()).unwrap()), vec![2., 4., 6.]);
        assert_eq!(read(&input), vec![1., 2., 3.]);
        assert_eq!(read(&function.executable().execute(&session, input).unwrap()), vec![2., 4., 6.]);
    }

    #[test]
    fn test_compiled_function_call_accepts_inputs_that_refine_its_input_types() {
        // A call accepts every input whose type refines the callee input type up to the placement that its sharding
        // describes, in every context. A static input of a callee over a bounded dynamic extent refines the outputs
        // that name that extent, so a caller over the static extent returns static outputs.
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let length = DimensionVariable::new("length", DimensionBounds::new(1, Some(4)).unwrap());
        let dynamic_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(length)]));
        let static_type = ArrayType::new_static(DataType::F32, [3]);
        let function: CompiledFunction<ArrayType, ArrayType> =
            compile(|x| x.clone() + x, dynamic_type, &session, CompilationOptions::new(mesh.clone())).unwrap();
        let input =
            Array::from_host_buffer(&session, static_type.clone(), None, None, values_to_bytes(&[1f32, 2., 3.]))
                .unwrap();
        let read = |array: &Array| array.copy_to_host().unwrap().elements::<f32>().unwrap();
        assert_eq!(read(&function.call(input.clone()).unwrap()), vec![2., 4., 6.]);
        let caller: CompiledFunction<ArrayType, ArrayType> =
            compile(|x| function.call(x).unwrap(), static_type.clone(), &session, CompilationOptions::new(mesh))
                .unwrap();
        assert_eq!(caller.output_types(), &[static_type]);
        assert_eq!(read(&caller.executable().execute(&session, input.clone()).unwrap()), vec![2., 4., 6.]);
        let (primal, tangent) = session
            .differentiate_at(Value::Array(input.clone()))
            .jvp(Value::Array(input.clone()), |x| {
                Ok(function.call(ValueProjection::<ArrayType>::into_projected(x)?)?.into_value())
            })
            .unwrap();
        assert_eq!(read(&ValueProjection::<ArrayType>::into_projected(primal).unwrap()), vec![2., 4., 6.]);
        assert_eq!(read(&ValueProjection::<ArrayType>::into_projected(tangent).unwrap()), vec![2., 4., 6.]);
        let (output, pullback) = session
            .differentiate_at(Value::Array(input.clone()))
            .vjp(|x| Ok(function.call(ValueProjection::<ArrayType>::into_projected(x)?)?.into_value()))
            .unwrap();
        assert_eq!(read(&ValueProjection::<ArrayType>::into_projected(output).unwrap()), vec![2., 4., 6.]);
        let cotangent = pullback.apply_materialized(Value::Array(input)).unwrap();
        assert_eq!(read(&ValueProjection::<ArrayType>::into_projected(cotangent).unwrap()), vec![2., 4., 6.]);
    }

    #[test]
    fn test_compiled_function_call_rejects_inputs_that_its_input_types_forbid() {
        // A callee input type without a sharding describes a value that is invariant along manual mesh axes and fully
        // reduced. A call inside a `shard_map` body accepts a value that varies along the manual axes of the map, and
        // its outputs vary along them too, as a JAX `jit` function called on such a value does. A map that returns such
        // an output replicated is therefore rejected, as JAX rejects `out_specs` whose replication it cannot infer, and
        // one that returns it split assembles the shards.
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let mesh = two_device_mesh(client, MeshAxisType::Explicit);
        let single_device_mesh = DeviceMesh::new(
            LogicalMesh::new(vec![MeshAxis::new("x", 1, MeshAxisType::Auto).unwrap()]).unwrap(),
            mesh.devices()[..1].to_vec(),
        )
        .unwrap();
        let split = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let manual = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let manual_split = Sharding::new(manual.clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let manual_replicated = Sharding::replicated(manual.clone(), 1);
        let local_type = ArrayType::new_static(DataType::F32, [2]);
        let vector_type = ArrayType::new_static(DataType::F32, [4]);
        let split_type = vector_type.clone().with_sharding(split.clone()).unwrap();
        let inner: CompiledFunction<ArrayType, ArrayType> =
            compile(|x| x.clone() + x, local_type, &session, CompilationOptions::new(single_device_mesh)).unwrap();
        let input = Array::from_host_buffer(
            &session,
            split_type.clone(),
            mesh.clone(),
            None,
            values_to_bytes(&[1f32, 2., 3., 4.]),
        )
        .unwrap();
        let mapped = |output_sharding: &Sharding| {
            StagedFunction::stage(
                |_, _, x: ArrayCompilationTracer| {
                    Ok(shard_map(
                        |local| inner.call(local),
                        x,
                        manual.clone(),
                        manual_split.clone(),
                        output_sharding.clone(),
                        ShardMapOptions::new(),
                    )
                    .map_err(ProgramError::from)?)
                },
                Vec::new(),
                split_type.clone(),
                CompilationOptions::new(mesh.clone()),
            )
            .and_then(|caller: StagedFunction<ArrayType, ArrayType>| session.compile_staged_function(caller))
            .and_then(|caller| caller.executable().execute(&session, input.clone()))
            .map(|output| (output.r#type().to_string(), read_sharded_f32_array(&output)))
            .map_err(|error| error.to_string())
        };
        assert_eq!(
            mapped(&manual_replicated),
            Err("`shard_map` body output #0 varies along active manual axis `x`, which its output sharding does not \
                 tile"
                .to_string()),
        );
        assert_eq!(
            mapped(&manual_split),
            Ok(("f32[4][sharding={mesh<['x'=2:explicit]>, [{'x'}]}]".to_string(), vec![2., 4., 6., 8.])),
        );

        // The derivatives of such a call vary along the manual axes like its outputs.
        let outer: CompiledFunction<ArrayType, ArrayType> = compile(
            |x| {
                shard_map(
                    |local| inner.call(local),
                    x,
                    manual.clone(),
                    manual_split.clone(),
                    manual_split.clone(),
                    ShardMapOptions::new(),
                )
                .unwrap()
            },
            split_type.clone(),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let (_, tangent) =
            outer.jvp(&session).unwrap().executable().execute(&session, (input.clone(), input.clone())).unwrap();
        assert_eq!(read_sharded_f32_array(&tangent), vec![2., 4., 6., 8.]);
        let (output, pullback) = session
            .differentiate_at(Value::Array(input.clone()))
            .vjp(|x| Ok(outer.call(ValueProjection::<ArrayType>::into_projected(x)?)?.into_value()))
            .unwrap();
        let cotangent =
            ValueProjection::<ArrayType>::into_projected(pullback.apply_materialized(output).unwrap()).unwrap();
        assert_eq!(
            (cotangent.r#type().into_owned(), read_sharded_f32_array(&cotangent)),
            (split_type.clone(), vec![4., 8., 12., 16.])
        );

        // A call rejects an unreduced or a reduced input eagerly and inside a compiled caller alike, because it does
        // not reshard its inputs.
        let plain: CompiledFunction<ArrayType, ArrayType> =
            compile(|x| x.clone() + x, vector_type.clone(), &session, CompilationOptions::new(mesh.clone())).unwrap();
        let replicated = Sharding::replicated(mesh.logical_mesh().clone(), 1);
        for sharding in
            [replicated.clone().with_unreduced_axes(["x"]).unwrap(), replicated.with_reduced_axes(["x"]).unwrap()]
        {
            let input_type = vector_type.clone().with_sharding(sharding).unwrap();
            let input = Array::from_host_buffer(
                &session,
                input_type.clone(),
                mesh.clone(),
                None,
                values_to_bytes(&[1f32, 2., 3., 4.]),
            )
            .unwrap();
            let expected = Err(format!("`call` input #0 expected f32[4] but got {input_type}"));
            assert_eq!(
                plain
                    .call(input.clone())
                    .map(|output| output.r#type().to_string())
                    .map_err(|error| error.to_string()),
                expected
            );
            let nested = StagedFunction::stage(
                |_, _, x: ArrayCompilationTracer| Ok(plain.call(x)?),
                Vec::new(),
                input_type,
                CompilationOptions::new(mesh.clone()),
            )
            .and_then(|caller: StagedFunction<ArrayType, ArrayType>| session.compile_staged_function(caller))
            .and_then(|caller| caller.executable().execute(&session, input.clone()))
            .map(|output| output.r#type().to_string())
            .map_err(|error| error.to_string());
            assert_eq!(nested, expected);
        }

        // An execution reshards its inputs, so it accepts a reduced input, but no reshard can change a pending
        // reduction, so it rejects an unreduced one with a type error, over an explicit or a manual mesh alike.
        let manual_mesh = DeviceMesh::new(manual.clone(), mesh.devices().to_vec()).unwrap();
        let unreduced = |mesh: &DeviceMesh| {
            let sharding = Sharding::replicated(mesh.logical_mesh().clone(), 1).with_unreduced_axes(["x"]).unwrap();
            let input_type = vector_type.clone().with_sharding(sharding).unwrap();
            let input = Array::from_host_buffer(
                &session,
                input_type.clone(),
                mesh.clone(),
                None,
                values_to_bytes(&[1f32, 2., 3., 4.]),
            )
            .unwrap();
            let executed = plain.executable().execute(&session, input.clone()).map_err(|error| error.to_string());
            let called = plain.call(input).map_err(|error| error.to_string());
            (
                executed.map(|output| output.r#type().to_string()),
                called.map(|output| output.r#type().to_string()),
                input_type,
            )
        };
        for mesh in [&mesh, &manual_mesh] {
            let (executed, called, input_type) = unreduced(mesh);
            assert_eq!(
                executed,
                Err(format!("runtime input type `{input_type}` does not refine declared type `f32[4]`"))
            );
            assert_eq!(called, Err(format!("`call` input #0 expected f32[4] but got {input_type}")));
        }
        let reduced_type = vector_type
            .clone()
            .with_sharding(Sharding::replicated(mesh.logical_mesh().clone(), 1).with_reduced_axes(["x"]).unwrap())
            .unwrap();
        let reduced =
            Array::from_host_buffer(&session, reduced_type, mesh.clone(), None, values_to_bytes(&[1f32, 2., 3., 4.]))
                .unwrap();
        assert_eq!(
            read_sharded_f32_array(&plain.executable().execute(&session, reduced).unwrap()),
            vec![2., 4., 6., 8., 2., 4., 6., 8.],
        );
    }

    #[test]
    fn test_compiled_function_call_sums_cotangents_of_inputs_that_vary_along_fewer_manual_axes() {
        // A call inside a `shard_map` body whose inputs vary along different manual mesh axes runs its callee as if
        // every input varied along all of them, as JAX retraces a `jit` function with `pvary` inserted on the inputs
        // that vary along fewer axes. The cotangent of such an input sums the contributions of the shards along the
        // axes that it lacks, so every derivative of the call agrees with that of a body that calls no compiled
        // function, and with JAX (e.g., `jax.vjp` of `a * b` in a map with a replicated `a = [1, 2]` and a split
        // `b = [10, 20, 30, 40]` returns `([40, 60], [1, 2, 1, 2])` for a seed of ones).
        let client = cpu_client(4);
        let session = Session::builder().client(client).build().unwrap();
        let devices = client
            .addressable_devices()
            .unwrap()
            .iter()
            .map(|device| Device::from_pjrt(device).unwrap())
            .collect::<Vec<_>>();
        let logical_mesh = |axis_type: MeshAxisType, names: &[&str]| {
            LogicalMesh::new(names.iter().map(|name| MeshAxis::new(*name, 2, axis_type).unwrap()).collect()).unwrap()
        };
        let split = |mesh: &LogicalMesh, axes: &[&str]| {
            Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(axes.iter().copied())]).unwrap()
        };
        let upload = |r#type: &ArrayType, mesh: &DeviceMesh, values: &[f32]| {
            Array::from_host_buffer(&session, r#type.clone(), mesh.clone(), None, values_to_bytes(values)).unwrap()
        };
        let read =
            |array: Array| (array.r#type().to_string(), array.copy_to_host().unwrap().elements::<f32>().unwrap());
        let project = |value: Value| ValueProjection::<ArrayType>::into_projected(value).unwrap();
        let local_type = ArrayType::new_static(DataType::F32, [2]);
        let single_device_mesh = DeviceMesh::new(
            LogicalMesh::new(vec![MeshAxis::new("x", 1, MeshAxisType::Auto).unwrap()]).unwrap(),
            devices[..1].to_vec(),
        )
        .unwrap();

        // An invariant and a varying input of a map over one manual axis, which the derivatives of the call and of a
        // compiled caller, the forward pass, and batching treat alike.
        let mesh = DeviceMesh::new(logical_mesh(MeshAxisType::Explicit, &["x"]), devices[..2].to_vec()).unwrap();
        let manual = logical_mesh(MeshAxisType::Manual, &["x"]);
        let a_type = local_type.clone().with_sharding(Sharding::replicated(mesh.logical_mesh().clone(), 1)).unwrap();
        let b_type =
            ArrayType::new_static(DataType::F32, [4]).with_sharding(split(mesh.logical_mesh(), &["x"])).unwrap();
        let inner: CompiledFunction<(ArrayType, ArrayType), ArrayType> = compile(
            |(a, b)| a * b,
            (local_type.clone(), local_type.clone()),
            &session,
            CompilationOptions::new(single_device_mesh.clone()),
        )
        .unwrap();
        let mapped = |called: bool| -> CompiledFunction<(ArrayType, ArrayType), ArrayType> {
            compile(
                |(a, b)| {
                    shard_map(
                        |(a, b)| if called { inner.call((a, b)) } else { Ok(a * b) },
                        (a, b),
                        manual.clone(),
                        (Sharding::replicated(manual.clone(), 1), split(&manual, &["x"])),
                        split(&manual, &["x"]),
                        ShardMapOptions::new(),
                    )
                    .unwrap()
                },
                (a_type.clone(), b_type.clone()),
                &session,
                CompilationOptions::new(mesh.clone()),
            )
            .unwrap()
        };
        let a = upload(&a_type, &mesh, &[1., 2.]);
        let b = upload(&b_type, &mesh, &[10., 20., 30., 40.]);
        let rows_type = ArrayType::new_static(DataType::F32, [2, 2])
            .with_sharding(Sharding::replicated(mesh.logical_mesh().clone(), 2))
            .unwrap();
        let rows = upload(&rows_type, &mesh, &[1., 2., 3., 4.]);
        let seed = upload(&b_type, &mesh, &[1.; 4]);
        let derivatives = |function: &CompiledFunction<(ArrayType, ArrayType), ArrayType>| {
            let inputs = (Value::Array(a.clone()), Value::Array(b.clone()));
            macro_rules! apply {
                ($a:expr, $b:expr) => {{
                    let inputs =
                        (ValueProjection::<ArrayType>::into_projected($a)?, ValueProjection::into_projected($b)?);
                    Ok(function.call(inputs)?.into_value())
                }};
            }
            let output = function.executable().execute(&session, (a.clone(), b.clone())).unwrap();
            let (_, tangent) =
                session.differentiate_at(inputs.clone()).jvp(inputs.clone(), |(a, b)| apply!(a, b)).unwrap();
            let (_, pullback) = session.differentiate_at(inputs).vjp(|(a, b)| apply!(a, b)).unwrap();
            let (a_cotangent, b_cotangent) = pullback.apply_materialized(Value::Array(seed.clone())).unwrap();
            let total: CompiledFunction<(ArrayType, ArrayType), ArrayType> = compile(
                |(a, b)| function.call((a, b)).unwrap().reduce_sum(&[0], None).unwrap(),
                (a_type.clone(), b_type.clone()),
                &session,
                CompilationOptions::new(mesh.clone()),
            )
            .unwrap();
            let gradient = total.gradient(&session).unwrap();
            let (a_gradient, b_gradient) = gradient.executable().execute(&session, (a.clone(), b.clone())).unwrap();
            let batched = function
                .batch(
                    &session,
                    (BatchAxis::new(0), BatchAxis::replicated()),
                    BatchAxis::new(0),
                    BatchAxisSpecification::default().with_extent(2),
                )
                .unwrap();
            let batched = batched.executable().execute(&session, (rows.clone(), b.clone())).unwrap();
            [output, project(tangent), project(a_cotangent), project(b_cotangent), a_gradient, b_gradient, batched]
                .map(read)
        };
        let expected = derivatives(&mapped(false));
        assert_eq!(derivatives(&mapped(true)), expected);
        assert_eq!(
            expected.map(|(_, values)| values),
            [
                vec![10., 40., 30., 80.],
                vec![20., 80., 60., 160.],
                vec![40., 60.],
                vec![1., 2., 1., 2.],
                vec![40., 60.],
                vec![1., 2., 1., 2.],
                vec![10., 40., 30., 80., 30., 80., 90., 160.],
            ],
        );

        // Inputs that vary along different manual axes of a map over two of them, and one that varies along neither.
        let mesh = DeviceMesh::new(logical_mesh(MeshAxisType::Explicit, &["x", "y"]), devices.clone()).unwrap();
        let manual = logical_mesh(MeshAxisType::Manual, &["x", "y"]);
        let vector_type = ArrayType::new_static(DataType::F32, [4]);
        let a_type = vector_type.clone().with_sharding(split(mesh.logical_mesh(), &["x"])).unwrap();
        let b_type = vector_type.with_sharding(split(mesh.logical_mesh(), &["y"])).unwrap();
        let c_type = local_type.clone().with_sharding(Sharding::replicated(mesh.logical_mesh().clone(), 1)).unwrap();
        let output_type = ArrayType::new_static(DataType::F32, [8])
            .with_sharding(split(mesh.logical_mesh(), &["x", "y"]))
            .unwrap();
        let inner: CompiledFunction<(ArrayType, ArrayType, ArrayType), ArrayType> = compile(
            |(a, b, c)| a * b * c,
            (local_type.clone(), local_type.clone(), local_type.clone()),
            &session,
            CompilationOptions::new(single_device_mesh),
        )
        .unwrap();
        let mapped = |called: bool| -> CompiledFunction<(ArrayType, ArrayType, ArrayType), ArrayType> {
            compile(
                |(a, b, c)| {
                    shard_map(
                        |(a, b, c)| if called { inner.call((a, b, c)) } else { Ok(a * b * c) },
                        (a, b, c),
                        manual.clone(),
                        (split(&manual, &["x"]), split(&manual, &["y"]), Sharding::replicated(manual.clone(), 1)),
                        split(&manual, &["x", "y"]),
                        ShardMapOptions::new(),
                    )
                    .unwrap()
                },
                (a_type.clone(), b_type.clone(), c_type.clone()),
                &session,
                CompilationOptions::new(mesh.clone()),
            )
            .unwrap()
        };
        let a = upload(&a_type, &mesh, &[1., 2., 3., 4.]);
        let b = upload(&b_type, &mesh, &[5., 6., 7., 8.]);
        let c = upload(&c_type, &mesh, &[1., 2.]);
        let seed = upload(&output_type, &mesh, &[1.; 8]);
        let cotangents = |function: &CompiledFunction<(ArrayType, ArrayType, ArrayType), ArrayType>| {
            let inputs = (Value::Array(a.clone()), Value::Array(b.clone()), Value::Array(c.clone()));
            let (_, pullback) = session
                .differentiate_at(inputs)
                .vjp(|(a, b, c)| {
                    let a = ValueProjection::<ArrayType>::into_projected(a)?;
                    let inputs = (a, ValueProjection::into_projected(b)?, ValueProjection::into_projected(c)?);
                    Ok(function.call(inputs)?.into_value())
                })
                .unwrap();
            let (a_cotangent, b_cotangent, c_cotangent) =
                pullback.apply_materialized(Value::Array(seed.clone())).unwrap();
            let total: CompiledFunction<(ArrayType, ArrayType, ArrayType), ArrayType> = compile(
                |inputs| function.call(inputs).unwrap().reduce_sum(&[0], None).unwrap(),
                (a_type.clone(), b_type.clone(), c_type.clone()),
                &session,
                CompilationOptions::new(mesh.clone()),
            )
            .unwrap();
            let gradient = total.gradient(&session).unwrap();
            let (a_gradient, b_gradient, c_gradient) =
                gradient.executable().execute(&session, (a.clone(), b.clone(), c.clone())).unwrap();
            [project(a_cotangent), project(b_cotangent), project(c_cotangent), a_gradient, b_gradient, c_gradient]
                .map(read)
        };
        let expected = cotangents(&mapped(false));
        assert_eq!(cotangents(&mapped(true)), expected);
        assert_eq!(
            expected.map(|(_, values)| values),
            [
                vec![12., 28., 12., 28.],
                vec![4., 12., 4., 12.],
                vec![48., 84.],
                vec![12., 28., 12., 28.],
                vec![4., 12., 4., 12.],
                vec![48., 84.],
            ],
        );
    }

    #[test]
    fn test_compiled_function_call_runs_on_the_mesh_of_its_function_at_every_entry_point() {
        // An eager call of a function compiled for a named mesh runs on that mesh, as its execution does and as JAX
        // runs a `jit` function under `set_mesh`. An uncommitted input moves there, an input committed to other devices
        // is rejected, and the outputs are committed, on one device too, without being locally assigned. On the
        // anonymous mesh of one device, an uncommitted input moves to its device with an uncommitted output, as JAX
        // moves it under `default_device`, while a committed input selects the devices of a call and is rejected by an
        // execution, which runs one executable. The calls that eager JVP and `vmap` derive from the call (with an
        // unbatched and a batched input) and those of an eager VJP carry the mesh of its function, so they run and
        // commit as the call does, and the cotangent of the input comes back where the call puts the input, as JAX
        // returns it. An eager `condition` compiles the call into its own computation and a compiled caller compiles it
        // into its program, so the call runs where they run and commits only for a committed input. An execution of the
        // caller, which is compiled for the first device, rejects an input committed to other devices.
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let devices = client
            .addressable_devices()
            .unwrap()
            .iter()
            .map(|device| Device::from_pjrt(device).unwrap())
            .collect::<Vec<_>>();
        let vector_type = ArrayType::new_static(DataType::F32, [2]);
        let upload = |mesh: Option<DeviceMesh>| {
            Array::from_host_buffer(&session, vector_type.clone(), mesh, None, values_to_bytes(&[1f32, 2.0])).unwrap()
        };
        let named_logical_mesh =
            LogicalMesh::new(vec![MeshAxis::new("q", 1, MeshAxisType::Explicit).unwrap()]).unwrap();
        let two_devices = two_device_mesh(client, MeshAxisType::Auto);
        let anonymous = |device: Device| DeviceMesh::new(LogicalMesh::single_device(), vec![device]).unwrap();
        let uncommitted = upload(None);
        let on_device = |device: Device| uncommitted.to_placement(&session, device).unwrap();
        let predicate_type = ArrayType::scalar(DataType::Boolean);
        let predicate = Array::from_host_buffer(&session, predicate_type, None, None, [1u8]).unwrap();
        let observe = |result: Result<Array, String>| {
            result.map(|array| {
                let devices = array.mesh().devices().iter().map(|device| device.id()).collect::<Vec<_>>();
                let values = array.copy_to_host().unwrap().elements::<f32>().unwrap();
                (devices, array.is_committed(), array.is_locally_assigned(), values)
            })
        };
        let mut outcomes = Vec::new();
        for (mesh_name, mesh, own) in [
            (
                "named mesh of one device",
                DeviceMesh::new(named_logical_mesh, vec![devices[1]]).unwrap(),
                on_device(devices[1]),
            ),
            ("named mesh of two devices", two_devices.clone(), upload(Some(two_devices.clone()))),
            ("anonymous mesh", anonymous(devices[1]), on_device(devices[1])),
        ] {
            let function: CompiledFunction<ArrayType, ArrayType> = compile(
                |x: ArrayCompilationTracer| x.clone() + x,
                vector_type.clone(),
                &session,
                CompilationOptions::new(mesh.clone()),
            )
            .unwrap();
            let scalar_function: CompiledFunction<ArrayType, ArrayType> = compile(
                |x: ArrayCompilationTracer| x.clone() + x,
                ArrayType::scalar(DataType::F32),
                &session,
                CompilationOptions::new(mesh),
            )
            .unwrap();
            let caller: CompiledFunction<ArrayType, ArrayType> = compile(
                |x| function.call(x).unwrap(),
                vector_type.clone(),
                &session,
                CompilationOptions::new(anonymous(devices[0])),
            )
            .unwrap();
            for (input_name, input) in [
                ("uncommitted", uncommitted.clone()),
                ("committed to its devices", own),
                ("committed elsewhere", on_device(devices[0])),
            ] {
                let conditional = Value::Array(predicate.clone())
                    .condition(
                        |value| Ok(function.call(ValueProjection::<ArrayType>::into_projected(value)?)?.into_value()),
                        |value| Ok(function.call(ValueProjection::<ArrayType>::into_projected(value)?)?.into_value()),
                        Value::Array(input.clone()),
                    )
                    .and_then(|value| Ok(ValueProjection::<ArrayType>::into_projected(value)?));
                let project = |value: Value| {
                    ValueProjection::<ArrayType>::into_projected(value).map_err(|error| error.to_string())
                };
                let jvp = session
                    .differentiate_at(Value::Array(input.clone()))
                    .jvp(Value::Array(input.clone()), |x| {
                        Ok(function.call(ValueProjection::<ArrayType>::into_projected(x)?)?.into_value())
                    })
                    .map_err(|error| error.to_string());
                let (jvp_primal, jvp_tangent) = match jvp {
                    Ok((primal, tangent)) => (project(primal), project(tangent)),
                    Err(error) => (Err(error.clone()), Err(error)),
                };
                // The cotangent is seeded with the output, so it holds twice the values of the other outputs, and the
                // seeded cotangent with the uncommitted input, so it holds the values of the other outputs.
                let vjp = session
                    .differentiate_at(Value::Array(input.clone()))
                    .vjp(|x| Ok(function.call(ValueProjection::<ArrayType>::into_projected(x)?)?.into_value()))
                    .map_err(|error| error.to_string());
                let (vjp_output, vjp_cotangent, vjp_seeded_cotangent) = match vjp {
                    Ok((output, pullback)) => {
                        let cotangent = pullback.apply_materialized(output.clone()).map_err(|error| error.to_string());
                        let seeded = pullback
                            .apply_materialized(Value::Array(uncommitted.clone()))
                            .map_err(|error| error.to_string());
                        (project(output), cotangent.and_then(project), seeded.and_then(project))
                    }
                    Err(error) => (Err(error.clone()), Err(error.clone()), Err(error)),
                };
                // The unbatched input is batched beside an unused batched value, so that the call receives only
                // unbatched inputs, and the batched input is mapped along its only dimension.
                let unbatched = batch(
                    |(_, x)| Ok(function.call(ValueProjection::<ArrayType>::into_projected(x)?)?.into_value()),
                    (Value::Array(uncommitted.clone()), Value::Array(input.clone())),
                    (BatchAxis::new(0), BatchAxis::replicated()),
                    BatchAxis::replicated(),
                    BatchAxisSpecification::default(),
                )
                .map_err(|error| error.to_string())
                .and_then(project);
                let batched = batch(
                    |x| Ok(scalar_function.call(ValueProjection::<ArrayType>::into_projected(x)?)?.into_value()),
                    Value::Array(input.clone()),
                    BatchAxis::new(0),
                    BatchAxis::new(0),
                    BatchAxisSpecification::default(),
                )
                .map_err(|error| error.to_string())
                .and_then(project);
                let observations = vec![
                    observe(function.call(input.clone()).map_err(|error| error.to_string())),
                    observe(function.call_in_context(&session, input.clone()).map_err(|error| error.to_string())),
                    observe(function.executable().execute(&session, input.clone()).map_err(|error| error.to_string())),
                    observe(conditional.map_err(|error| error.to_string())),
                    observe(caller.executable().execute(&session, input.clone()).map_err(|error| error.to_string())),
                    observe(jvp_primal),
                    observe(jvp_tangent),
                    observe(unbatched),
                    observe(batched),
                    observe(vjp_output),
                    observe(vjp_cotangent).map(|(devices, committed, locally_assigned, values)| {
                        (devices, committed, locally_assigned, values.into_iter().map(|value| value / 2.0).collect())
                    }),
                    observe(vjp_seeded_cotangent),
                ];
                outcomes.push((mesh_name, input_name, observations));
            }
        }

        // The entry points are, in order, `call`, `call_in_context`, `execute`, a call in both branches of an eager
        // `condition`, an execution of a caller compiled for the anonymous mesh of the first device, the primal and the
        // tangent of an eager JVP, an eager `vmap` of the call with an unbatched and with a batched input, and the
        // output, the cotangent (halved), and the cotangent for an uncommitted seed on the first device of an eager
        // VJP.
        let on = |devices: &[usize], committed: bool, locally_assigned: bool| {
            Ok::<_, String>((devices.to_vec(), committed, locally_assigned, vec![2f32, 4.0]))
        };
        let rejected = |actual: &str, required: &str| {
            Err(format!("input 0 is committed to devices {actual}, but the executable requires {required}"))
        };
        let (first, second, both) = (&[0][..], &[1][..], &[0, 1][..]);
        // The derived calls of eager JVP, `vmap`, and eager VJP observe what `derived` states, which is what `call`
        // observes, in each of their six columns. The transposed call of an eager pullback also runs on the
        // function's mesh. A seed for a recorded named sharding must already carry it when a committed primal
        // fixes the pullback's type.
        let incompatible_seed = |mesh: &str| {
            Err(format!("type f32[2] does not refine declared type f32[2][sharding={{mesh<[{mesh}]>, [{{}}]}}]",))
        };
        let row = |mesh_name,
                   input_name,
                   entry_points: [Result<_, String>; 5],
                   derived: Result<_, String>,
                   seeded: Result<_, String>| {
            let observations = entry_points
                .into_iter()
                .chain(std::iter::repeat_n(derived, 6))
                .chain(std::iter::once(seeded))
                .collect::<Vec<_>>();
            (mesh_name, input_name, observations)
        };
        let expected = vec![
            row(
                "named mesh of one device",
                "uncommitted",
                [
                    on(second, true, false),
                    on(second, true, false),
                    on(second, true, false),
                    on(first, false, true),
                    on(first, false, false),
                ],
                on(second, true, false),
                on(second, true, false),
            ),
            row(
                "named mesh of one device",
                "committed to its devices",
                [
                    on(second, true, false),
                    on(second, true, false),
                    on(second, true, false),
                    on(second, true, false),
                    rejected("[1]", "[0]"),
                ],
                on(second, true, false),
                incompatible_seed("'q'=1:explicit"),
            ),
            row(
                "named mesh of one device",
                "committed elsewhere",
                [
                    rejected("[0]", "[1]"),
                    rejected("[0]", "[1]"),
                    rejected("[0]", "[1]"),
                    on(first, true, false),
                    on(first, true, false),
                ],
                rejected("[0]", "[1]"),
                rejected("[0]", "[1]"),
            ),
            row(
                "named mesh of two devices",
                "uncommitted",
                [
                    on(both, true, false),
                    on(both, true, false),
                    on(both, true, false),
                    on(first, false, true),
                    on(first, false, false),
                ],
                on(both, true, false),
                on(both, true, false),
            ),
            row(
                "named mesh of two devices",
                "committed to its devices",
                [
                    on(both, true, false),
                    on(both, true, false),
                    on(both, true, false),
                    on(both, true, false),
                    rejected("[0, 1]", "[0]"),
                ],
                on(both, true, false),
                incompatible_seed("'x'=2:auto"),
            ),
            row(
                "named mesh of two devices",
                "committed elsewhere",
                [
                    rejected("[0]", "[0, 1]"),
                    rejected("[0]", "[0, 1]"),
                    rejected("[0]", "[0, 1]"),
                    on(first, true, false),
                    on(first, true, false),
                ],
                rejected("[0]", "[0, 1]"),
                rejected("[0]", "[0, 1]"),
            ),
            row(
                "anonymous mesh",
                "uncommitted",
                [
                    on(second, false, false),
                    on(second, false, false),
                    on(second, false, false),
                    on(first, false, true),
                    on(first, false, false),
                ],
                on(second, false, false),
                on(second, false, false),
            ),
            row(
                "anonymous mesh",
                "committed to its devices",
                [
                    on(second, true, false),
                    on(second, true, false),
                    on(second, true, false),
                    on(second, true, false),
                    rejected("[1]", "[0]"),
                ],
                on(second, true, false),
                on(second, false, false),
            ),
            row(
                "anonymous mesh",
                "committed elsewhere",
                [
                    on(first, true, false),
                    on(first, true, false),
                    rejected("[0]", "[1]"),
                    on(first, true, false),
                    on(first, true, false),
                ],
                on(first, true, false),
                on(second, false, false),
            ),
        ];
        assert_eq!(outcomes, expected);
    }

    #[test]
    fn test_compiled_function_call_agrees_with_execution_at_every_entry_point() {
        // What an entry point observes of the output of a callee, including the facts that its type omits: whether it
        // is committed, whether this process alone chose its devices, and whether it belongs to the session's client.
        #[derive(Clone, Debug, PartialEq)]
        struct Observation {
            devices: Vec<Device>,
            shapes: Vec<String>,
            sharding: String,
            r#type: String,
            memory: Vec<String>,
            values: Vec<Vec<f32>>,
            committed: bool,
            locally_assigned: bool,
            owned_by_session: bool,
        }

        // Callee of a row, which is a function compiled ahead of time or a `jit` dispatcher.
        enum Callee<F> {
            Compiled(CompiledFunction<ArrayType, ArrayType>),
            Dispatcher(CompiledFunctionDispatcher<(), ArrayType, ArrayType, F>),
        }

        impl<F> Callee<F>
        where
            F: Fn(
                (),
                ProgramParameterValues<ArrayType, CompilationTracer<Session>>,
            ) -> Result<ProgramParameterValues<ArrayType, CompilationTracer<Session>>, Error>,
        {
            fn execute(&self, session: &Session, input: Array) -> Result<Array, Error> {
                match self {
                    Self::Compiled(function) => function.executable().execute(session, input),
                    Self::Dispatcher(dispatcher) => dispatcher.execute((), input),
                }
            }

            fn call<L, C, Path>(&self, input: L) -> Result<L, ProgramError>
            where
                L: CoreValue<Type = ArrayType, Domain = ProjectedContext<C, ArrayType>>,
                C: Context<Type = Type, Constant = Constant, Operation = Operation>
                    + ContextProjection<ArrayType>
                    + ImportingContext<Session, Path>
                    + NamedAxes
                    + MeshContext
                    + CapturePlacementContext,
                C::Value: ValueProjection<ArrayType, Projected = L> + Reshard + ConstrainSharding,
            {
                match self {
                    Self::Compiled(function) => function.call(input),
                    Self::Dispatcher(dispatcher) => dispatcher
                        .call((), input)
                        .map_err(|error| ProgramError::InvalidArgument { message: error.to_string() }),
                }
            }
        }

        // Callee with one kind of boundary, which every entry point calls on `input`, inside callers that are compiled
        // for `caller_mesh`.
        struct Row<F> {
            name: &'static str,
            input_type: ArrayType,
            callee: Callee<F>,
            input: Array,
            caller_mesh: DeviceMesh,
        }

        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let devices = client
            .addressable_devices()
            .unwrap()
            .iter()
            .map(|device| Device::from_pjrt(device).unwrap())
            .collect::<Vec<_>>();
        let mesh = two_device_mesh(client, MeshAxisType::Auto);
        let single_device_mesh = |device: Device, axis_type: MeshAxisType| {
            let logical_mesh = LogicalMesh::new(vec![MeshAxis::new("x", 1, axis_type).unwrap()]).unwrap();
            DeviceMesh::new(logical_mesh, vec![device]).unwrap()
        };
        let first_mesh = single_device_mesh(devices[0], MeshAxisType::Explicit);
        let second_mesh = single_device_mesh(devices[1], MeshAxisType::Explicit);
        let local_mesh = single_device_mesh(devices[0], MeshAxisType::Auto);
        let split = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let replicated = Sharding::replicated(mesh.logical_mesh().clone(), 1);
        let unconstrained = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::Unconstrained]).unwrap();
        let explicit_mesh = two_device_mesh(client, MeshAxisType::Explicit);
        let explicit_split =
            Sharding::new(explicit_mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let explicit_replicated = Sharding::replicated(explicit_mesh.logical_mesh().clone(), 1);
        let second_replicated = Sharding::replicated(second_mesh.logical_mesh().clone(), 1);
        let second_placement = Placement::new(second_mesh.clone(), second_replicated.clone()).unwrap();
        let unconstrained_placement = Placement::new(mesh.clone(), unconstrained.clone()).unwrap();
        let second_device = devices[1];
        let vector_type = ArrayType::new_static(DataType::F32, [4]);
        let short_vector_type = ArrayType::new_static(DataType::F32, [3]);
        let zero_type = ArrayType::new_static(DataType::Zero, [4]);
        let predicate_type = ArrayType::scalar(DataType::Boolean);
        let length = DimensionVariable::new("length", DimensionBounds::new(1, Some(4)).unwrap());
        let dynamic_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(length)]));
        let split_type = vector_type.clone().with_sharding(explicit_split.clone()).unwrap();
        let explicit_replicated_type = vector_type.clone().with_sharding(explicit_replicated.clone()).unwrap();
        let replicated_type = vector_type.clone().with_sharding(replicated.clone()).unwrap();
        let upload = |r#type: &ArrayType, mesh: Option<&DeviceMesh>, sharding: Option<&Sharding>, values: &[f32]| {
            Array::from_host_buffer(&session, r#type.clone(), mesh.cloned(), sharding.cloned(), values_to_bytes(values))
                .unwrap()
        };
        let compiled = |input_type: &ArrayType, options: CompilationOptions| {
            Callee::Compiled(compile(|x| x, input_type.clone(), &session, options).unwrap())
        };
        let inner: CompiledFunction<ArrayType, ArrayType> = compile(
            |x| x,
            vector_type.clone(),
            &session,
            CompilationOptions::new(second_mesh.clone()).with_output_shardings(vec![second_replicated.clone()]),
        )
        .unwrap();
        let middle: CompiledFunction<ArrayType, ArrayType> = compile(
            |x| inner.call(x).unwrap(),
            vector_type.clone(),
            &session,
            CompilationOptions::new(second_mesh.clone()),
        )
        .unwrap();
        let canonical_mesh = |device: Device| DeviceMesh::new(LogicalMesh::single_device(), vec![device]).unwrap();
        let (first_canonical_mesh, second_canonical_mesh) = (canonical_mesh(devices[0]), canonical_mesh(devices[1]));
        // A function whose body closes over a committed array on the second device, which its program keeps as a
        // constant of a nested region rather than as a capture of the function.
        let constant = upload(&vector_type, Some(&second_canonical_mesh), None, &[0.0; 4]);
        let body = rematerialize(|x: Tracer<TracingContext<Constant, Operation>>| {
            let constant =
                ImportingContext::<Session, ThroughSession>::import(x.context(), Value::Array(constant.clone()))?;
            let sum = ValueProjection::<ArrayType>::into_projected(x)? + ValueProjection::into_projected(constant)?;
            Ok(sum.into_value())
        });
        let closed_over = |mesh: &DeviceMesh| -> CompiledFunction<ArrayType, ArrayType> {
            let body = &body;
            compile(
                move |x: ArrayCompilationTracer| {
                    ValueProjection::into_projected(body.call(x.into_value()).unwrap()).unwrap()
                },
                vector_type.clone(),
                &session,
                CompilationOptions::new(mesh.clone()),
            )
            .unwrap()
        };
        // A function that places its input in device memory beside returning it, whose placement a wrapper that only
        // returns the first output drops, so that the wrapper requests no placement, as JAX lowers a nested `jit`
        // function pruned to the outputs that its caller uses.
        let placing: CompiledFunction<ArrayType, (ArrayType, ArrayType)> = compile(
            |x: ArrayCompilationTracer| (x.clone(), x.place(&Memory::Device, None).unwrap()),
            vector_type.clone(),
            &session,
            CompilationOptions::new(first_canonical_mesh.clone()),
        )
        .unwrap();
        let values = [1.0f32, 2.0, 3.0, 4.0];
        let identity = |(), x: ArrayCompilationTracer| Ok::<_, Error>(x);
        // An input that carries a pending sum over an auto mesh axis, which only an input override can state.
        let pending_sum = replicated.clone().with_unreduced_axes(["x"]).unwrap();
        let pending_sum_shards =
            mesh.devices().iter().map(|device| (device.id(), Arc::<[u8]>::from(values_to_bytes(&values))));
        let pending_sum_sharding = Some(pending_sum.clone());
        let pending_sum_input = Array::from_host_shards(
            &session,
            vector_type.clone(),
            mesh.clone(),
            pending_sum_sharding,
            pending_sum_shards,
        )
        .unwrap();
        // An input that carries a pending maximum over an auto mesh axis, one of whose contributions holds a NaN,
        // which the collective that completes the maximum in a compiled program drops (giving `[2, 3, 4, 5]`), while
        // the exact maximum that a placement computes on the host keeps it (giving `[NaN, 3, 4, 5]`).
        let pending_maximum = pending_sum.clone().with_unreduced_kind(UnreducedKind::Max).unwrap();
        let pending_maximum_shards = mesh
            .devices()
            .iter()
            .zip([[f32::NAN, 1.0, 2.0, 3.0], [2.0, 3.0, 4.0, 5.0]])
            .map(|(device, contribution)| (device.id(), Arc::<[u8]>::from(values_to_bytes(&contribution))));
        let pending_maximum_input = Array::from_host_shards(
            &session,
            vector_type.clone(),
            mesh.clone(),
            Some(pending_maximum.clone()),
            pending_maximum_shards,
        )
        .unwrap();
        let rows = vec![
            Row {
                name: "no overrides",
                input_type: vector_type.clone(),
                callee: compiled(&vector_type, CompilationOptions::new(mesh.clone())),
                input: upload(&vector_type, Some(&mesh), None, &values),
                caller_mesh: mesh.clone(),
            },
            Row {
                name: "replicated output override",
                input_type: vector_type.clone(),
                callee: compiled(
                    &vector_type,
                    CompilationOptions::new(mesh.clone()).with_output_shardings(vec![replicated.clone()]),
                ),
                input: upload(&vector_type, Some(&mesh), Some(&split), &values),
                caller_mesh: mesh.clone(),
            },
            Row {
                name: "split output override",
                input_type: vector_type.clone(),
                callee: compiled(
                    &vector_type,
                    CompilationOptions::new(mesh.clone()).with_output_shardings(vec![split.clone()]),
                ),
                input: upload(&vector_type, Some(&mesh), None, &values),
                caller_mesh: mesh.clone(),
            },
            Row {
                name: "unconstrained output override",
                input_type: vector_type.clone(),
                callee: compiled(
                    &vector_type,
                    CompilationOptions::new(mesh.clone()).with_output_shardings(vec![unconstrained.clone()]),
                ),
                input: upload(&vector_type, Some(&mesh), Some(&split), &values),
                caller_mesh: mesh.clone(),
            },
            Row {
                name: "input override",
                input_type: vector_type.clone(),
                callee: compiled(
                    &vector_type,
                    CompilationOptions::new(mesh.clone()).with_input_shardings(vec![replicated.clone()]),
                ),
                input: upload(&vector_type, Some(&mesh), Some(&split), &values),
                caller_mesh: mesh.clone(),
            },
            Row {
                name: "input override that states the pending reduction of an input",
                input_type: vector_type.clone(),
                callee: compiled(
                    &vector_type,
                    CompilationOptions::new(mesh.clone()).with_input_shardings(vec![pending_sum]),
                ),
                input: pending_sum_input,
                caller_mesh: mesh.clone(),
            },
            Row {
                name: "input override that states the pending maximum of an input",
                input_type: vector_type.clone(),
                callee: compiled(
                    &vector_type,
                    CompilationOptions::new(mesh.clone()).with_input_shardings(vec![pending_maximum]),
                ),
                input: pending_maximum_input,
                caller_mesh: mesh.clone(),
            },
            Row {
                name: "unconstrained input override",
                input_type: vector_type.clone(),
                callee: compiled(
                    &vector_type,
                    CompilationOptions::new(mesh.clone()).with_input_shardings(vec![unconstrained.clone()]),
                ),
                input: upload(&vector_type, Some(&mesh), Some(&split), &values),
                caller_mesh: mesh.clone(),
            },
            Row {
                name: "unconstrained input override of a replicated input",
                input_type: vector_type.clone(),
                callee: compiled(
                    &vector_type,
                    CompilationOptions::new(mesh.clone()).with_input_shardings(vec![unconstrained.clone()]),
                ),
                input: upload(&vector_type, Some(&mesh), None, &values),
                caller_mesh: mesh.clone(),
            },
            Row {
                name: "other single device",
                input_type: vector_type.clone(),
                callee: compiled(
                    &vector_type,
                    CompilationOptions::new(second_mesh.clone()).with_output_shardings(vec![second_replicated.clone()]),
                ),
                input: upload(&vector_type, None, None, &values),
                caller_mesh: first_mesh.clone(),
            },
            Row {
                name: "single device replicated output override",
                input_type: vector_type.clone(),
                callee: compiled(
                    &vector_type,
                    CompilationOptions::new(local_mesh.clone())
                        .with_output_shardings(vec![Sharding::replicated(local_mesh.logical_mesh().clone(), 1)]),
                ),
                input: upload(&vector_type, None, None, &values),
                caller_mesh: local_mesh,
            },
            Row {
                name: "bounded dynamic input",
                input_type: dynamic_type.clone(),
                callee: compiled(
                    &dynamic_type,
                    CompilationOptions::new(mesh.clone()).with_output_shardings(vec![replicated.clone()]),
                ),
                input: upload(&short_vector_type, Some(&mesh), None, &values[..3]),
                caller_mesh: mesh.clone(),
            },
            Row {
                name: "bufferless output",
                input_type: zero_type.clone(),
                callee: compiled(
                    &zero_type,
                    CompilationOptions::new(mesh.clone()).with_output_shardings(vec![split.clone()]),
                ),
                input: upload(&zero_type, Some(&mesh), None, &[]),
                caller_mesh: mesh.clone(),
            },
            Row {
                name: "placement in the body",
                input_type: vector_type.clone(),
                callee: Callee::Compiled(
                    compile(
                        |x: ArrayCompilationTracer| x.place(&second_placement, None).unwrap(),
                        vector_type.clone(),
                        &session,
                        CompilationOptions::new(second_mesh.clone()),
                    )
                    .unwrap(),
                ),
                input: upload(&vector_type, None, None, &values),
                caller_mesh: second_mesh.clone(),
            },
            Row {
                name: "device in the body",
                input_type: vector_type.clone(),
                callee: Callee::Compiled(
                    compile(
                        |x: ArrayCompilationTracer| x.place(&second_device, None).unwrap(),
                        vector_type.clone(),
                        &session,
                        CompilationOptions::new(second_mesh.clone()),
                    )
                    .unwrap(),
                ),
                input: upload(&vector_type, None, None, &values),
                caller_mesh: second_mesh.clone(),
            },
            Row {
                name: "unconstrained placement in the body",
                input_type: vector_type.clone(),
                callee: Callee::Compiled(
                    compile(
                        |x: ArrayCompilationTracer| x.place(&unconstrained_placement, None).unwrap(),
                        vector_type.clone(),
                        &session,
                        CompilationOptions::new(mesh.clone()),
                    )
                    .unwrap(),
                ),
                input: upload(&vector_type, Some(&mesh), Some(&split), &values),
                caller_mesh: mesh.clone(),
            },
            Row {
                name: "committed capture",
                input_type: vector_type.clone(),
                callee: Callee::Compiled(
                    CompiledFunction::compile(
                        |_, captures, x| Ok(x + captures[0].clone()),
                        vec![upload(&vector_type, Some(&second_mesh), None, &[0.0; 4])],
                        vector_type.clone(),
                        &session,
                        CompilationOptions::new(first_mesh.clone()),
                    )
                    .unwrap(),
                ),
                input: upload(&vector_type, Some(&first_mesh), None, &values),
                caller_mesh: first_mesh.clone(),
            },
            Row {
                name: "committed capture of an uncommitted input",
                input_type: vector_type.clone(),
                callee: Callee::Compiled(
                    CompiledFunction::compile(
                        |_, captures, x| Ok(x + captures[0].clone()),
                        vec![upload(&vector_type, Some(&second_canonical_mesh), None, &[0.0; 4])],
                        vector_type.clone(),
                        &session,
                        CompilationOptions::new(first_canonical_mesh.clone()),
                    )
                    .unwrap(),
                ),
                input: upload(&vector_type, None, None, &values),
                caller_mesh: first_canonical_mesh.clone(),
            },
            Row {
                name: "closed-over committed constant",
                input_type: vector_type.clone(),
                callee: Callee::Compiled(closed_over(&first_canonical_mesh)),
                input: upload(&vector_type, None, None, &values),
                caller_mesh: first_canonical_mesh.clone(),
            },
            Row {
                name: "closed-over committed constant of a committed input",
                input_type: vector_type.clone(),
                callee: Callee::Compiled(closed_over(&first_canonical_mesh)),
                input: upload(&vector_type, Some(&first_canonical_mesh), None, &values),
                caller_mesh: first_canonical_mesh.clone(),
            },
            Row {
                name: "three levels of nesting",
                input_type: vector_type.clone(),
                callee: Callee::Compiled(
                    compile(
                        |x| middle.call(x).unwrap(),
                        vector_type.clone(),
                        &session,
                        CompilationOptions::new(second_mesh.clone()),
                    )
                    .unwrap(),
                ),
                input: upload(&vector_type, None, None, &values),
                caller_mesh: second_mesh.clone(),
            },
            Row {
                name: "placement whose output the caller drops",
                input_type: vector_type.clone(),
                callee: Callee::Compiled(
                    compile(
                        |x| placing.call(x).unwrap().0,
                        vector_type.clone(),
                        &session,
                        CompilationOptions::new(first_canonical_mesh.clone()),
                    )
                    .unwrap(),
                ),
                input: upload(&vector_type, None, None, &values),
                caller_mesh: first_canonical_mesh.clone(),
            },
            Row {
                name: "declared split input of a replicated argument",
                input_type: explicit_replicated_type.clone(),
                callee: compiled(&split_type, CompilationOptions::new(explicit_mesh.clone())),
                input: upload(&explicit_replicated_type, Some(&explicit_mesh), None, &values),
                caller_mesh: explicit_mesh.clone(),
            },
            Row {
                name: "declared split input of a split argument",
                input_type: split_type.clone(),
                callee: compiled(&split_type, CompilationOptions::new(explicit_mesh.clone())),
                input: upload(&split_type, Some(&explicit_mesh), None, &values),
                caller_mesh: explicit_mesh.clone(),
            },
            Row {
                name: "declared replicated input over auto axes of a split argument",
                input_type: vector_type.clone(),
                callee: compiled(&replicated_type, CompilationOptions::new(mesh.clone())),
                input: upload(&vector_type, Some(&mesh), Some(&split), &values),
                caller_mesh: mesh.clone(),
            },
            Row {
                name: "declared replicated input over auto axes of a replicated argument",
                input_type: vector_type.clone(),
                callee: compiled(&replicated_type, CompilationOptions::new(mesh.clone())),
                input: upload(&vector_type, Some(&mesh), None, &values),
                caller_mesh: mesh.clone(),
            },
            // A declared input type without a sharding over auto axes of a replicated argument is the row without
            // overrides.
            Row {
                name: "declared unsharded input over auto axes of a split argument",
                input_type: vector_type.clone(),
                callee: compiled(&vector_type, CompilationOptions::new(mesh.clone())),
                input: upload(&vector_type, Some(&mesh), Some(&split), &values),
                caller_mesh: mesh.clone(),
            },
            Row {
                name: "declared unsharded input over explicit axes of a split argument",
                input_type: split_type.clone(),
                callee: compiled(&vector_type, CompilationOptions::new(explicit_mesh.clone())),
                input: upload(&split_type, Some(&explicit_mesh), None, &values),
                caller_mesh: explicit_mesh.clone(),
            },
            Row {
                name: "declared unsharded input over explicit axes of a replicated argument",
                input_type: explicit_replicated_type.clone(),
                callee: compiled(&vector_type, CompilationOptions::new(explicit_mesh.clone())),
                input: upload(&explicit_replicated_type, Some(&explicit_mesh), None, &values),
                caller_mesh: explicit_mesh.clone(),
            },
            Row {
                name: "dispatcher with an unconstrained input override",
                input_type: vector_type.clone(),
                callee: Callee::Dispatcher(jit(
                    identity,
                    &session,
                    CompilationOptions::new(mesh.clone()).with_input_shardings(vec![unconstrained.clone()]),
                )),
                input: upload(&vector_type, Some(&mesh), Some(&split), &values),
                caller_mesh: mesh.clone(),
            },
            Row {
                name: "dispatcher with an unconstrained input override of a replicated input",
                input_type: vector_type.clone(),
                callee: Callee::Dispatcher(jit(
                    identity,
                    &session,
                    CompilationOptions::new(mesh.clone()).with_input_shardings(vec![unconstrained.clone()]),
                )),
                input: upload(&vector_type, Some(&mesh), None, &values),
                caller_mesh: mesh.clone(),
            },
            Row {
                name: "dispatcher over auto axes",
                input_type: vector_type.clone(),
                callee: Callee::Dispatcher(jit(identity, &session, CompilationOptions::new(mesh.clone()))),
                input: upload(&vector_type, Some(&mesh), Some(&split), &values),
                caller_mesh: mesh.clone(),
            },
        ];

        // A function whose declared input type is replicated over auto mesh axes, and a placement that splits a value
        // along them, which the type of the value does not record.
        let replicated_callee: CompiledFunction<ArrayType, ArrayType> =
            compile(|x| x, replicated_type.clone(), &session, CompilationOptions::new(mesh.clone())).unwrap();
        let split_placement = Placement::new(mesh.clone(), split.clone()).unwrap();
        let split_input = upload(&vector_type, Some(&mesh), Some(&split), &values);

        let observe = |array: &Array, negated: bool| {
            array.block_until_ready().unwrap();
            Observation {
                devices: array.shards().iter().map(ArrayShard::device).collect(),
                shapes: array.shards().iter().map(|shard| shard.shape().to_string()).collect(),
                sharding: array.sharding().to_string(),
                r#type: array.r#type().to_string(),
                memory: array
                    .shards()
                    .iter()
                    .map(|shard| match shard.buffer() {
                        Some(buffer) => buffer.memory().unwrap().kind().unwrap().into_owned(),
                        None => String::new(),
                    })
                    .collect(),
                values: array
                    .shards()
                    .iter()
                    .map(|shard| match shard.buffer() {
                        Some(_) => values_from_bytes::<f32>(&shard.copy_to_host_bytes().unwrap())
                            .into_iter()
                            .map(|value| if negated { -value } else { value })
                            .collect(),
                        None => Vec::new(),
                    })
                    .collect(),
                committed: array.is_committed(),
                locally_assigned: array.is_locally_assigned(),
                owned_by_session: std::ptr::eq(array.client(), session.client()),
            }
        };
        let observe_derivative = |array: &Array| {
            array.block_until_ready().unwrap();
            let memory_kind = |shard: &ArrayShard| match shard.buffer() {
                Some(buffer) => buffer.memory().unwrap().kind().unwrap().into_owned(),
                None => String::new(),
            };
            let values = match array.r#type().data_type() {
                DataType::Zero => Vec::new(),
                _ => array.copy_to_host().unwrap().elements::<f32>().unwrap(),
            };
            [
                ("values", format!("{values:?}")),
                (
                    "devices",
                    format!("{:?}", array.shards().iter().map(|shard| shard.device().id()).collect::<Vec<_>>()),
                ),
                ("sharding", array.sharding().to_string()),
                ("type", array.r#type().to_string()),
                ("memory", format!("{:?}", array.shards().iter().map(memory_kind).collect::<Vec<_>>())),
                ("committed", array.is_committed().to_string()),
            ]
        };
        let observe_value = |value: Value| match value {
            Value::Array(array) => Ok(observe(&array, false)),
            value => Err(format!("expected an array but got `{}`", value.r#type())),
        };
        let evaluate_partition = |partition: PartitionedProgram<Constant, Operation>, inputs: &[Value]| {
            let known_inputs = partition.known_input_indices().iter().map(|&index| inputs[index].clone()).collect();
            let known_outputs = partition.known_program().interpret_in_context(&session, known_inputs)?;
            let known_output_count = partition.outputs().iter().filter(|output| output.is_known()).count();
            let residual_inputs = partition
                .residual_inputs()
                .iter()
                .map(|source| match *source {
                    ResidualInputSource::UnknownInput(index) | ResidualInputSource::KnownInput(index) => {
                        inputs[index].clone()
                    }
                    ResidualInputSource::KnownOutput(index) => known_outputs[index].clone(),
                    ResidualInputSource::ResidualEdge(edge) => known_outputs[known_output_count + edge].clone(),
                })
                .collect();
            let residual_outputs = partition.residual_program().interpret_in_context(&session, residual_inputs)?;
            Ok::<_, ProgramError>(match partition.outputs()[0] {
                PartialEvaluationOutput::Known(index) => known_outputs[index].clone(),
                PartialEvaluationOutput::Unknown(index) => residual_outputs[index].clone(),
            })
        };
        let columns = [
            "eager call",
            "nested call",
            "nested call consumed by arithmetic",
            "interpretation of the staged caller",
            "nested interpretation",
            "partial evaluation with a known input",
            "partial evaluation with an unknown input",
            "caller with a bounded dynamic input",
            "eager JVP",
            "eager VJP",
            "caller with a scan",
            "caller with a condition",
            "caller with a while loop",
        ];
        let derivative_columns = ["eager JVP tangent", "eager VJP cotangent", "compiled gradient"];
        let follows_its_caller = ["partial evaluation with a known input", "partial evaluation with an unknown input"];
        let runs_where_its_inputs_are = [
            "committed capture of an uncommitted input",
            "closed-over committed constant",
            "placement whose output the caller drops",
        ];

        let mut outcomes = Vec::new();
        for row in &rows {
            let callee = &row.callee;
            let executed = callee.execute(&session, row.input.clone()).unwrap();
            let expected = observe(&executed, false);

            // The staged caller takes the captures of the callee as leading inputs, which its call receives first.
            let staged: StagedFunction<ArrayType, ArrayType> = stage(
                |x| callee.call(x).unwrap(),
                row.input_type.clone(),
                CompilationOptions::new(row.caller_mesh.clone()),
            )
            .unwrap();
            let program = staged.source_program().to_program_with_lifted_captures().unwrap();
            let mut inputs = staged.source_program().captures().to_vec();
            inputs.push(Value::Array(row.input.clone()));
            let known = |input_known: bool| {
                let mut known = vec![true; inputs.len()];
                known[inputs.len() - 1] = input_known;
                known
            };
            let call = program
                .instructions()
                .iter()
                .find(|instruction| matches!(instruction.operation(), Operation::Call(_)))
                .unwrap();
            let Operation::Call(operation) = call.operation() else { unreachable!("selected a `call`") };
            let call_callee = Arc::new(program.entry_region_ref().with_id(call.regions()[0]).unwrap().to_program());
            let call_regions = AttachedRegions::Callees(std::slice::from_ref(&call_callee));
            let policy = ResidualPolicyReference::new(NothingSavable);
            let caller_upload = |r#type: &ArrayType, values: &[f32]| match row.caller_mesh.devices() {
                [_] => upload(r#type, None, None, values),
                _ => upload(r#type, Some(&row.caller_mesh), None, values),
            };
            let dynamic_input = caller_upload(&short_vector_type, &values[..3]);
            let predicate = match row.caller_mesh.devices() {
                [_] => Array::from_host_buffer(&session, predicate_type.clone(), None, None, [1u8]).unwrap(),
                _ => Array::from_host_buffer(&session, predicate_type.clone(), row.caller_mesh.clone(), None, [1u8])
                    .unwrap(),
            };
            let observations: [Result<Observation, String>; 13] = [
                callee
                    .call(row.input.clone())
                    .map(|output| observe(&output, false))
                    .map_err(|error| error.to_string()),
                compile(
                    |x| callee.call(x).unwrap(),
                    row.input_type.clone(),
                    &session,
                    CompilationOptions::new(row.caller_mesh.clone()),
                )
                .and_then(|caller: CompiledFunction<ArrayType, ArrayType>| {
                    caller.executable().execute(&session, row.input.clone())
                })
                .map(|output| observe(&output, false))
                .map_err(|error| error.to_string()),
                StagedFunction::stage(
                    |_, _, x: ArrayCompilationTracer| Ok(Neg::neg(&callee.call(x)?)?),
                    Vec::new(),
                    row.input_type.clone(),
                    CompilationOptions::new(row.caller_mesh.clone()),
                )
                .and_then(|caller: StagedFunction<ArrayType, ArrayType>| session.compile_staged_function(caller))
                .and_then(|caller| caller.executable().execute(&session, row.input.clone()))
                .map(|output| observe(&output, true))
                .map_err(|error| error.to_string()),
                program
                    .interpret_in_context(&session, inputs.clone())
                    .map_err(|error| error.to_string())
                    .and_then(|mut outputs| observe_value(outputs.remove(0))),
                operation
                    .interpret(&session, &EagerInterpretationDriver::new(&call_regions), &inputs)
                    .map_err(|error| error.to_string())
                    .and_then(|mut outputs| observe_value(outputs.remove(0))),
                program
                    .partition_with_residual_policy(&known(true), &policy)
                    .and_then(|partition| evaluate_partition(partition, &inputs))
                    .map_err(|error| error.to_string())
                    .and_then(observe_value),
                program
                    .partition_with_residual_policy(&known(false), &policy)
                    .and_then(|partition| evaluate_partition(partition, &inputs))
                    .map_err(|error| error.to_string())
                    .and_then(observe_value),
                compile(
                    |(x, length): (ArrayCompilationTracer, ArrayCompilationTracer)| (callee.call(x).unwrap(), length),
                    (row.input_type.clone(), dynamic_type.clone()),
                    &session,
                    CompilationOptions::new(row.caller_mesh.clone()),
                )
                .and_then(|caller: CompiledFunction<(ArrayType, ArrayType), (ArrayType, ArrayType)>| {
                    caller.executable().execute(&session, (row.input.clone(), dynamic_input))
                })
                .map(|(output, _)| observe(&output, false))
                .map_err(|error| error.to_string()),
                session
                    .differentiate_at(Value::Array(row.input.clone()))
                    .jvp(Value::Array(row.input.clone()), |x| {
                        Ok(callee.call(ValueProjection::<ArrayType>::into_projected(x)?)?.into_value())
                    })
                    .map_err(|error| error.to_string())
                    .and_then(|(output, _)| observe_value(output)),
                session
                    .differentiate_at(Value::Array(row.input.clone()))
                    .vjp(|x| Ok(callee.call(ValueProjection::<ArrayType>::into_projected(x)?)?.into_value()))
                    .and_then(|(output, pullback)| Ok((pullback.apply_materialized(output.clone())?, output)))
                    .map_err(|error| error.to_string())
                    .and_then(|(_, output)| observe_value(output)),
                StagedFunction::stage(
                    |_, _, x: ArrayCompilationTracer| {
                        // The loop carries the output of a call, whose type the calls in its body return.
                        let carry = callee.call(x)?.into_value();
                        let (carry, ()) = scan(
                            |_, carry, ()| {
                                Ok((
                                    callee.call(ValueProjection::<ArrayType>::into_projected(carry)?)?.into_value(),
                                    (),
                                ))
                            },
                            carry,
                            (),
                            ScanOptions::new().with_iteration_count(2usize),
                        )?;
                        Ok(ValueProjection::<ArrayType>::into_projected(carry)?)
                    },
                    Vec::new(),
                    row.input_type.clone(),
                    CompilationOptions::new(row.caller_mesh.clone()),
                )
                .and_then(|caller: StagedFunction<ArrayType, ArrayType>| session.compile_staged_function(caller))
                .and_then(|caller| caller.executable().execute(&session, row.input.clone()))
                .map(|output| observe(&output, false))
                .map_err(|error| error.to_string()),
                StagedFunction::stage(
                    |_, _, (x, predicate): (ArrayCompilationTracer, ArrayCompilationTracer)| {
                        let output = predicate.into_value().condition(
                            |x| Ok(callee.call(ValueProjection::<ArrayType>::into_projected(x)?)?.into_value()),
                            |x| Ok(callee.call(ValueProjection::<ArrayType>::into_projected(x)?)?.into_value()),
                            x.into_value(),
                        )?;
                        Ok(ValueProjection::<ArrayType>::into_projected(output)?)
                    },
                    Vec::new(),
                    (row.input_type.clone(), predicate_type.clone()),
                    CompilationOptions::new(row.caller_mesh.clone()),
                )
                .and_then(|caller: StagedFunction<(ArrayType, ArrayType), ArrayType>| {
                    session.compile_staged_function(caller)
                })
                .and_then(|caller| caller.executable().execute(&session, (row.input.clone(), predicate.clone())))
                .map(|output| observe(&output, false))
                .map_err(|error| error.to_string()),
                StagedFunction::stage(
                    |_, _, (x, predicate): (ArrayCompilationTracer, ArrayCompilationTracer)| {
                        // The loop carries the output of a call, whose type the calls in its body return.
                        let state = (predicate.into_value(), callee.call(x)?.into_value());
                        let (_, output) = r#while(
                            |(predicate, _)| Ok(predicate.clone()),
                            |(predicate, x)| {
                                let output = callee.call(ValueProjection::<ArrayType>::into_projected(x)?)?;
                                Ok((predicate.not_equal(&predicate)?, output.into_value()))
                            },
                            state,
                            WhileOptions::new(),
                        )?;
                        Ok(ValueProjection::<ArrayType>::into_projected(output)?)
                    },
                    Vec::new(),
                    (row.input_type.clone(), predicate_type.clone()),
                    CompilationOptions::new(row.caller_mesh.clone()),
                )
                .and_then(|caller: StagedFunction<(ArrayType, ArrayType), ArrayType>| {
                    session.compile_staged_function(caller)
                })
                .and_then(|caller| caller.executable().execute(&session, (row.input.clone(), predicate)))
                .map(|output| observe(&output, false))
                .map_err(|error| error.to_string()),
            ];
            for (column, observation) in columns.iter().zip(observations) {
                // The calls that eager JVP and eager VJP derive from the call carry the mesh of its function, so they
                // run and commit as an execution does. The calls that partial evaluation places into a known or a
                // residual program do not (refer to `CallOperation::function_mesh`), so they run where the
                // uncommitted input is, whose devices this process alone chose, for a callee that names no devices.
                let expected = Observation {
                    locally_assigned: expected.locally_assigned
                        || (runs_where_its_inputs_are.contains(&row.name) && follows_its_caller.contains(column)),
                    ..expected.clone()
                };
                let outcome = match observation {
                    Ok(observation) if observation == expected => "agrees".to_string(),
                    Ok(observation)
                        if (
                            &observation.devices,
                            &observation.memory,
                            observation.committed,
                            observation.locally_assigned,
                            observation.owned_by_session,
                        ) == (
                            &expected.devices,
                            &expected.memory,
                            expected.committed,
                            expected.locally_assigned,
                            expected.owned_by_session,
                        ) =>
                    {
                        format!("is placed as `{}` instead of `{}`", observation.sharding, expected.sharding)
                    }
                    Ok(observation) => format!("disagrees with {expected:?} as {observation:?}"),
                    Err(error) => format!("fails with `{error}`"),
                };
                outcomes.push(format!("{}, {column}: {outcome}", row.name));
            }

            // Eager derivatives of the call agree with those of the function that the callee was compiled from, which
            // is the identity for every row except those that place their input in their body, in values, devices,
            // sharding, type, memory, and commitment. The tangent is seeded with the input and the cotangent with the
            // output, and the compiled gradient is that of the sum of the output, compiled for the caller mesh. The
            // capture of its row is zero and takes no part in where a call runs.
            macro_rules! apply {
                ($compiled:expr, $x:expr) => {{
                    let x = ValueProjection::<ArrayType>::into_projected($x)?;
                    let y = match ($compiled, row.name) {
                        (true, _) => callee.call(x)?,
                        (false, "placement in the body") => x.place(&second_placement, None)?,
                        (false, "device in the body") => x.place(&second_device, None)?,
                        (false, "unconstrained placement in the body") => x.place(&unconstrained_placement, None)?,
                        (false, _) => x,
                    };
                    Ok(y.into_value())
                }};
            }
            let differentiate = |compiled: bool| {
                let tangent = session
                    .differentiate_at(Value::Array(row.input.clone()))
                    .jvp(Value::Array(row.input.clone()), |x| apply!(compiled, x))
                    .map(|(_, tangent)| tangent);
                let cotangent = session
                    .differentiate_at(Value::Array(row.input.clone()))
                    .vjp(|x| apply!(compiled, x))
                    .and_then(|(output, pullback)| Ok(pullback.apply_materialized(output)?));
                let [tangent, cotangent] = [tangent, cotangent].map(|derivative| {
                    let array = derivative.and_then(|value| Ok(ValueProjection::<ArrayType>::into_projected(value)?));
                    array.map(|array| observe_derivative(&array)).map_err(|error| error.to_string())
                });
                let gradient = StagedFunction::stage(
                    |_, _, x: ArrayCompilationTracer| {
                        let output: Result<_, ProgramError> = (|| apply!(compiled, x.into_value()))();
                        Ok(ValueProjection::<ArrayType>::into_projected(output?)?.reduce_sum(&[0], None)?)
                    },
                    Vec::new(),
                    row.input_type.clone(),
                    CompilationOptions::new(row.caller_mesh.clone()),
                )
                .and_then(|total: StagedFunction<ArrayType, ArrayType>| session.compile_staged_function(total))
                .and_then(|total| total.gradient(&session))
                .and_then(|gradient| gradient.executable().execute(&session, row.input.clone()))
                .map(|gradient| observe_derivative(&gradient))
                .map_err(|error| error.to_string());
                [tangent, cotangent, gradient]
            };
            for ((column, observation), reference) in
                derivative_columns.iter().zip(differentiate(true)).zip(differentiate(false))
            {
                let outcome = match (observation, reference) {
                    (Ok(observation), Ok(reference)) if observation == reference => "agrees".to_string(),
                    (Ok(observation), Ok(reference)) => {
                        let differences = observation
                            .iter()
                            .zip(&reference)
                            .filter(|(observed, referenced)| observed != referenced)
                            .map(|((field, observed), (_, referenced))| {
                                format!("{field} `{observed}` instead of `{referenced}`")
                            })
                            .collect::<Vec<_>>();
                        format!("has {}", differences.join(", "))
                    }
                    (Err(error), _) => format!("fails with `{error}`"),
                    (_, Err(error)) => format!("has a reference that fails with `{error}`"),
                };
                outcomes.push(format!("{}, {column}: {outcome}", row.name));
            }
        }

        // Every entry point agrees with the execution of the callee, except where a caller compiled for other devices
        // calls it, where a caller that runs as replicas because of a bounded dynamic input calls a callee whose
        // boundary splits a value, which that caller cannot enforce, and where a caller negates a bufferless value.
        // Control flow uses the declared output sharding for bufferless outputs, so a split over auto mesh axes
        // selected inside its regions requires an enclosing output override. A caller compiled ahead of time places
        // its input as its type records, which replicates the split input of the dispatcher before the call. A
        // caller that runs as replicas rejects an input whose type records a split.
        // Every entry point that applies the call itself admits an input with a pending sum or maximum over an auto
        // mesh axis when the callee's input override states it, except that an eager VJP of a pending maximum fails
        // because a maximum has no cotangent. The callee completes the reduction at entry with a collective, which
        // drops the NaN of one contribution of the maximum.
        // A compiled caller, including one that runs as replicas, receives its own input without such a reduction,
        // because it has no override that states one, so it rejects the input where it enters, as an execution of
        // the caller does.
        let unreduced_input = "fails with `input 0 is unreduced along the mesh axes [\"x\"], which the executable \
                               cannot receive because a staged type does not record a pending reduction over auto \
                               mesh axes; reduce it (e.g., with `Array::to_placement` onto a sharding without \
                               unreduced axes), or place it over explicit mesh axes, before a compiled function or \
                               an eager operation receives it`";
        let no_maximum_cotangent = "fails with `a value that is unreduced with kind `max` has no cotangent, because \
                                    reverse mode supports only `sum` unreduced axes`";
        let pending = "input override that states the pending reduction of an input";
        let maximum = "input override that states the pending maximum of an input";
        let other_devices = "fails with `\
            cannot `call` a function compiled for the devices [1] of mesh `['x'=1:explicit]` inside a program \
            compiled for the devices [0] of mesh `['x'=1:explicit]``";
        let split_replicas = "fails with `cannot lower `call`: bounded dynamic multi-device programs currently \
                              require fully replicated boundary shardings of called functions because Shardy rejects \
                              dynamic tensors`";
        let replicated = "is placed as `{mesh<['x'=2:auto]>, [{}]}` instead of `{mesh<['x'=2:auto]>, [{'x'}]}`";
        let split_inputs_of_replicas = "fails with `invalid compilation options: bounded dynamic multi-device \
                                        programs currently require fully replicated shardings because Shardy \
                                        rejects dynamic tensors`";
        let exceptions = [
            ("split output override", "caller with a bounded dynamic input", split_replicas),
            ("other single device", "nested call", other_devices),
            ("other single device", "nested call consumed by arithmetic", other_devices),
            ("other single device", "caller with a bounded dynamic input", other_devices),
            ("other single device", "caller with a scan", other_devices),
            ("other single device", "caller with a condition", other_devices),
            ("other single device", "caller with a while loop", other_devices),
            (
                "bufferless output",
                "nested call consumed by arithmetic",
                "fails with ``neg` does not support input data type `zero``",
            ),
            ("bufferless output", "caller with a bounded dynamic input", split_replicas),
            ("bufferless output", "caller with a scan", replicated),
            ("bufferless output", "caller with a condition", replicated),
            ("bufferless output", "caller with a while loop", replicated),
            ("declared split input of a replicated argument", "caller with a bounded dynamic input", split_replicas),
            ("declared split input of a split argument", "caller with a bounded dynamic input", split_replicas),
            ("dispatcher over auto axes", "nested call", replicated),
            ("dispatcher over auto axes", "nested call consumed by arithmetic", replicated),
            ("dispatcher over auto axes", "caller with a bounded dynamic input", replicated),
            ("dispatcher over auto axes", "caller with a scan", replicated),
            ("dispatcher over auto axes", "caller with a condition", replicated),
            ("dispatcher over auto axes", "caller with a while loop", replicated),
            (
                "declared unsharded input over explicit axes of a split argument",
                "caller with a bounded dynamic input",
                split_inputs_of_replicas,
            ),
            (pending, "nested call", unreduced_input),
            (pending, "nested call consumed by arithmetic", unreduced_input),
            (pending, "caller with a bounded dynamic input", unreduced_input),
            (pending, "caller with a scan", unreduced_input),
            (pending, "caller with a condition", unreduced_input),
            (pending, "caller with a while loop", unreduced_input),
            (maximum, "nested call", unreduced_input),
            (maximum, "nested call consumed by arithmetic", unreduced_input),
            (maximum, "caller with a bounded dynamic input", unreduced_input),
            (maximum, "eager VJP", no_maximum_cotangent),
            (maximum, "caller with a scan", unreduced_input),
            (maximum, "caller with a condition", unreduced_input),
            (maximum, "caller with a while loop", unreduced_input),
        ];

        // The derivatives of a call agree in values with those of the function that the callee was compiled from, and
        // they are placed as executions of the derived calls place them, which follows the boundary of the callee as
        // JAX places the tangents and cotangents of a `jit` call. A tangent takes the output override and the devices
        // of the callee, and so does a cotangent that the call moves onto those devices, committed there. An eager
        // uncommitted input enters the VJP without a sharding (refer to `Value::relocatable_type`), so it gets its
        // cotangent back on the mesh of the call, as JAX returns the cotangent of a `jit` call under `set_mesh`. A
        // placement in the body sends the cotangent to the devices of the call, which moved the input there, as JAX
        // returns the cotangent of a `jit` call to the devices of the call, whereas the function that the callee was
        // compiled from, an uncompiled `place`, transposes it back to the device of the input. Likewise, a placement
        // onto an unconstrained target in the body returns the cotangent replicated, as the callee places it, whereas
        // an uncompiled `place` transposes it back to the split placement of the input. The tangent of a call whose
        // boundary leaves a dimension unconstrained keeps that dimension unconstrained in its sharding and type, as the
        // output of the call does, and stores it replicated, while the cotangent of its input takes the type of that
        // input, as a cotangent of a replicated input override does, because both store the dimension replicated. The
        // tangent of a call whose callee declares a split input that it returns is split like the output of the call,
        // and the cotangent of the replicated input is resharded back to the placement of that input, as JAX returns
        // the cotangent of a `jit` argument with the sharding of the argument. A callee that declares a replicated
        // input over auto axes, or an input without a sharding on a mesh of several devices, replicates the tangent and
        // the cotangent of a split input, as an input override does, except that the cotangent of an input whose type
        // records its split is resharded back to that split. A compiled gradient agrees with that of the function that
        // the callee was compiled from, except that a split output override splits it, a pending maximum has no
        // cotangent, a caller compiled for other devices cannot call the callee, and the sum of a bufferless value does
        // not lower. The tangent of an input with a pending sum or maximum over an auto mesh axis that the input
        // override of the callee states is completed at the boundary like the input (the maximum by the collective,
        // which drops a NaN), and so is the cotangent of a pending sum, which carries no reduction state over the auto
        // axis either (refer to `Sharding::without_auto_reduction_axes`), whereas the function that the callee was
        // compiled from returns both with the pending reduction of the input. The compiled gradient of the identity
        // never reads its input, so its executable does not take the input with a pending sum and it agrees. A pending
        // maximum has no cotangent.
        let differences = |fields: &[(&str, &str, &str)]| {
            let fields = fields
                .iter()
                .map(|(field, observed, referenced)| format!("{field} `{observed}` instead of `{referenced}`"));
            format!("has {}", fields.collect::<Vec<_>>().join(", "))
        };
        let typed = |sharding: &str| format!("f32[4][sharding={sharding}]");
        let (replicated, split) = ("{mesh<['x'=2:auto]>, [{}]}", "{mesh<['x'=2:auto]>, [{'x'}]}");
        let canonical = "{mesh<['device'=1:auto]>, [{}]}";
        let unreduced = "{mesh<['x'=2:auto]>, [{}], unreduced={'x'}}";
        let unreduced_maximum = "{mesh<['x'=2:auto]>, [{}], unreduced={'x'}, unreduced_kind=max}";
        let (second, local) = ("{mesh<['x'=1:explicit]>, [{}]}", "{mesh<['x'=1:auto]>, [{}]}");
        let moved = |sharding: &str| {
            let r#type = typed(sharding);
            let canonical_type = "f32[4]".to_string();
            differences(&[
                ("devices", "[1]", "[0]"),
                ("sharding", sharding, canonical),
                ("type", &r#type, &canonical_type),
                ("committed", "true", "false"),
            ])
        };
        let moved_without_commitment = |sharding: &str| {
            differences(&[
                ("devices", "[1]", "[0]"),
                ("sharding", sharding, canonical),
                ("type", &typed(sharding), "f32[4]"),
            ])
        };
        let unconstrained = "{mesh<['x'=2:auto]>, [{?}]}";
        let (explicit_replicated_text, explicit_split_text) =
            ("{mesh<['x'=2:explicit]>, [{}]}", "{mesh<['x'=2:explicit]>, [{'x'}]}");
        let unconstrained_tangent = |input: &str| {
            differences(&[("sharding", unconstrained, input), ("type", &typed(unconstrained), &typed(replicated))])
        };
        let derivative_exceptions = [
            ("replicated output override", "eager JVP tangent", differences(&[("sharding", replicated, split)])),
            ("replicated output override", "eager VJP cotangent", differences(&[("sharding", replicated, split)])),
            ("unconstrained output override", "eager JVP tangent", unconstrained_tangent(split)),
            ("unconstrained output override", "eager VJP cotangent", differences(&[("sharding", replicated, split)])),
            ("unconstrained input override", "eager JVP tangent", unconstrained_tangent(split)),
            ("unconstrained input override", "eager VJP cotangent", differences(&[("sharding", replicated, split)])),
            (
                "unconstrained input override of a replicated input",
                "eager JVP tangent",
                unconstrained_tangent(replicated),
            ),
            ("dispatcher with an unconstrained input override", "eager JVP tangent", unconstrained_tangent(split)),
            (
                "dispatcher with an unconstrained input override",
                "eager VJP cotangent",
                differences(&[("sharding", replicated, split)]),
            ),
            (
                "dispatcher with an unconstrained input override of a replicated input",
                "eager JVP tangent",
                unconstrained_tangent(replicated),
            ),
            ("split output override", "eager JVP tangent", differences(&[("sharding", split, replicated)])),
            ("split output override", "eager VJP cotangent", differences(&[("sharding", split, replicated)])),
            ("split output override", "compiled gradient", differences(&[("sharding", split, replicated)])),
            ("input override", "eager JVP tangent", differences(&[("sharding", replicated, split)])),
            (
                "declared split input of a replicated argument",
                "eager JVP tangent",
                differences(&[
                    ("sharding", explicit_split_text, explicit_replicated_text),
                    ("type", &typed(explicit_split_text), &typed(explicit_replicated_text)),
                ]),
            ),
            (
                "declared replicated input over auto axes of a split argument",
                "eager JVP tangent",
                differences(&[("sharding", replicated, split)]),
            ),
            (
                "declared replicated input over auto axes of a split argument",
                "eager VJP cotangent",
                differences(&[("sharding", replicated, split)]),
            ),
            (
                "declared unsharded input over auto axes of a split argument",
                "eager JVP tangent",
                differences(&[("sharding", replicated, split)]),
            ),
            (
                "declared unsharded input over auto axes of a split argument",
                "eager VJP cotangent",
                differences(&[("sharding", replicated, split)]),
            ),
            (
                "declared unsharded input over explicit axes of a split argument",
                "eager JVP tangent",
                differences(&[
                    ("sharding", explicit_replicated_text, explicit_split_text),
                    ("type", &typed(explicit_replicated_text), &typed(explicit_split_text)),
                ]),
            ),
            ("input override", "eager VJP cotangent", differences(&[("sharding", replicated, split)])),
            (pending, "eager JVP tangent", differences(&[("sharding", replicated, unreduced)])),
            (pending, "eager VJP cotangent", differences(&[("sharding", replicated, unreduced)])),
            (
                maximum,
                "eager JVP tangent",
                differences(&[
                    ("values", "[2.0, 3.0, 4.0, 5.0]", "[NaN, 3.0, 4.0, 5.0]"),
                    ("sharding", replicated, unreduced_maximum),
                ]),
            ),
            (maximum, "eager VJP cotangent", no_maximum_cotangent.to_string()),
            (maximum, "compiled gradient", no_maximum_cotangent.to_string()),
            ("other single device", "eager JVP tangent", moved(second)),
            ("other single device", "eager VJP cotangent", moved(second)),
            ("other single device", "compiled gradient", other_devices.to_string()),
            (
                "single device replicated output override",
                "eager JVP tangent",
                differences(&[
                    ("sharding", local, canonical),
                    ("type", &typed(local), "f32[4]"),
                    ("committed", "true", "false"),
                ]),
            ),
            (
                "single device replicated output override",
                "eager VJP cotangent",
                differences(&[
                    ("sharding", local, canonical),
                    ("type", &typed(local), "f32[4]"),
                    ("committed", "true", "false"),
                ]),
            ),
            (
                "bufferless output",
                "compiled gradient",
                "fails with `cannot lower data type `zero` for sum reduction identity`".to_string(),
            ),
            ("placement in the body", "eager VJP cotangent", moved_without_commitment(second)),
            (
                "device in the body",
                "eager JVP tangent",
                differences(&[("sharding", second, canonical), ("type", &typed(second), "f32[4]")]),
            ),
            ("device in the body", "eager VJP cotangent", moved_without_commitment(second)),
            (
                "unconstrained placement in the body",
                "eager VJP cotangent",
                differences(&[("sharding", replicated, split)]),
            ),
            ("three levels of nesting", "eager JVP tangent", moved(second)),
            ("three levels of nesting", "eager VJP cotangent", moved(second)),
        ];
        let expected_outcomes = rows
            .iter()
            .flat_map(|row| columns.iter().chain(&derivative_columns).map(move |column| (row.name, *column)))
            .map(|(row, column)| {
                let outcome = exceptions
                    .iter()
                    .find(|exception| exception.0 == row && exception.1 == column)
                    .map(|exception| exception.2)
                    .or_else(|| {
                        derivative_exceptions
                            .iter()
                            .find(|exception| exception.0 == row && exception.1 == column)
                            .map(|exception| exception.2.as_str())
                    })
                    .unwrap_or("agrees");
                format!("{row}, {column}: {outcome}")
            })
            .collect::<Vec<_>>();
        assert_eq!(outcomes.join("\n"), expected_outcomes.join("\n"));

        // A `jit` caller of the dispatcher is specialized for the split input itself, so the call inside it keeps that
        // placement, as a JAX `jit` function nested in another one does.
        let Row { callee: Callee::Dispatcher(dispatcher), input, .. } = rows.last().unwrap() else {
            unreachable!("the last row calls a dispatcher");
        };
        let caller: CompiledFunctionDispatcher<(), ArrayType, ArrayType, _> = jit(
            |(), x: ArrayCompilationTracer| dispatcher.call((), x),
            &session,
            CompilationOptions::new(mesh.clone()),
        );
        assert_eq!(
            observe(&caller.execute((), input.clone()).unwrap(), false),
            observe(&dispatcher.execute((), input.clone()).unwrap(), false),
        );

        // A caller that splits a value along auto mesh axes before it calls a function whose declared input type is
        // replicated gets the replicated output that an execution of the function returns, because the call places its
        // input as the declared input type of the callee does, along the auto axes that the type does not record.
        let caller: CompiledFunction<ArrayType, ArrayType> = compile(
            |x: ArrayCompilationTracer| replicated_callee.call(x.place(&split_placement, None).unwrap()).unwrap(),
            vector_type.clone(),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        assert_eq!(
            observe(&caller.executable().execute(&session, split_input.clone()).unwrap(), false),
            observe(&replicated_callee.executable().execute(&session, split_input).unwrap(), false),
        );

        // Rows of a callee with two inputs, the sibling of each of which can decide where the other runs, whether
        // the outputs are committed, and whether the call is admitted at all, which the types of the inputs do not
        // record. Every entry point that runs the call on the inputs themselves agrees with an execution of the
        // callee, which rejects inputs committed to different devices and inputs of another client, including
        // partial evaluation, which may forward an input through the call only where the call provably returns it
        // unchanged.
        let pair_type = vector_type.clone();
        let pair_callee: CompiledFunction<(ArrayType, ArrayType), (ArrayType, ArrayType)> = compile(
            |pair| pair,
            (pair_type.clone(), pair_type.clone()),
            &session,
            CompilationOptions::new(second_canonical_mesh.clone()),
        )
        .unwrap();
        let other_session = Session::builder().client(other_cpu_client(3)).build().unwrap();
        let pair_upload = |session: &Session, mesh: Option<&DeviceMesh>| {
            Array::from_host_buffer(session, pair_type.clone(), mesh.cloned(), None, values_to_bytes(&values)).unwrap()
        };
        let pair_rows = [
            (
                "uncommitted and committed inputs",
                pair_upload(&session, None),
                pair_upload(&session, Some(&second_canonical_mesh)),
            ),
            (
                "inputs committed to different devices",
                pair_upload(&session, Some(&first_canonical_mesh)),
                pair_upload(&session, Some(&second_canonical_mesh)),
            ),
            ("input of another client", pair_upload(&other_session, None), pair_upload(&session, None)),
        ];
        let pair_columns = [
            "eager call",
            "interpretation of the staged caller",
            "nested interpretation",
            "partial evaluation with known inputs",
        ];
        let observe_pair = |outputs: Result<Vec<Value>, String>| {
            outputs.and_then(|outputs| outputs.into_iter().map(observe_value).collect::<Result<Vec<_>, _>>())
        };
        let mut pair_outcomes = Vec::new();
        for (name, first, second) in &pair_rows {
            let expected = pair_callee
                .executable()
                .execute(&session, (first.clone(), second.clone()))
                .map(|(first, second)| vec![observe(&first, false), observe(&second, false)])
                .map_err(|error| error.to_string());
            let staged: StagedFunction<(ArrayType, ArrayType), (ArrayType, ArrayType)> = stage(
                |pair| pair_callee.call(pair).unwrap(),
                (pair_type.clone(), pair_type.clone()),
                CompilationOptions::new(second_canonical_mesh.clone()),
            )
            .unwrap();
            let program = staged.source_program().to_program_with_lifted_captures().unwrap();
            let inputs = vec![Value::Array(first.clone()), Value::Array(second.clone())];
            let call = program
                .instructions()
                .iter()
                .find(|instruction| matches!(instruction.operation(), Operation::Call(_)))
                .unwrap();
            let Operation::Call(operation) = call.operation() else { unreachable!("selected a `call`") };
            let call_callee = Arc::new(program.entry_region_ref().with_id(call.regions()[0]).unwrap().to_program());
            let call_regions = AttachedRegions::Callees(std::slice::from_ref(&call_callee));
            let observations = [
                pair_callee
                    .call((first.clone(), second.clone()))
                    .map(|(first, second)| vec![Value::Array(first), Value::Array(second)])
                    .map_err(|error| error.to_string()),
                program.interpret_in_context(&session, inputs.clone()).map_err(|error| error.to_string()),
                operation
                    .interpret(&session, &EagerInterpretationDriver::new(&call_regions), &inputs)
                    .map_err(|error| error.to_string()),
                program
                    .partition_with_residual_policy(&[true, true], &ResidualPolicyReference::new(NothingSavable))
                    .and_then(|partition| partition.known_program().interpret_in_context(&session, inputs.clone()))
                    .map_err(|error| error.to_string()),
            ]
            .map(observe_pair);
            for (column, observation) in pair_columns.iter().zip(observations) {
                let outcome = match (&observation, &expected) {
                    (Ok(observation), Ok(expected)) if observation == expected => "agrees".to_string(),
                    (Err(error), Err(expected)) if error == expected => "agrees".to_string(),
                    (Err(error), Err(_)) => format!("fails with `{error}`"),
                    _ => format!("disagrees with {expected:?} as {observation:?}"),
                };
                pair_outcomes.push(format!("{name}, {column}: {outcome}"));
            }
        }
        // Every entry point fails where an execution fails, but some report another error. An execution checks each
        // committed input against the devices of its executable, while a call first checks that its committed inputs
        // agree with one another, so it names both inputs. An eager call recovers the session that runs it from its
        // first input, which belongs to the other client, so it names the second input as the foreign one.
        let different_devices = "fails with `public input #1 is committed to devices [1], but public input #0 is \
                                 committed to devices [0]`";
        let pair_exceptions = [
            ("inputs committed to different devices", "eager call", different_devices),
            ("inputs committed to different devices", "interpretation of the staged caller", different_devices),
            ("inputs committed to different devices", "nested interpretation", different_devices),
            ("inputs committed to different devices", "partial evaluation with known inputs", different_devices),
            (
                "input of another client",
                "eager call",
                "fails with `input 1 belongs to a different PJRT client than the execution`",
            ),
        ];
        let expected_pair_outcomes = pair_rows
            .iter()
            .flat_map(|(name, _, _)| pair_columns.iter().map(move |column| (*name, *column)))
            .map(|(name, column)| {
                let outcome = pair_exceptions
                    .iter()
                    .find(|exception| exception.0 == name && exception.1 == column)
                    .map(|exception| exception.2)
                    .unwrap_or("agrees");
                format!("{name}, {column}: {outcome}")
            })
            .collect::<Vec<_>>();
        assert_eq!(pair_outcomes.join("\n"), expected_pair_outcomes.join("\n"));

        // Rows of an input that an execution of the callee rejects, because it carries a pending reduction that the
        // boundary of the callee cannot receive, which is a pending sum over an auto mesh axis, which no type records,
        // or one over an explicit mesh axis that the callee input type does not declare. Every entry point that applies
        // the call to that input rejects it too, including those that never run the executable of the callee (i.e., the
        // interpretation rule of the call, partial evaluation, which may forward the input through the call, and a
        // `jit` caller, which is specialized for the input), because a call admits its inputs before, and independently
        // of, any decision to move one of them.
        let pending_sum = |mesh: &DeviceMesh| {
            let sharding = Sharding::replicated(mesh.logical_mesh().clone(), 1).with_unreduced_axes(["x"]).unwrap();
            let r#type = vector_type.clone().with_sharding(sharding.without_auto_axes()).unwrap();
            let shards = mesh.devices().iter().map(|device| (device.id(), Arc::<[u8]>::from(values_to_bytes(&values))));
            let input =
                Array::from_host_shards(&session, r#type.clone(), mesh.clone(), Some(sharding), shards).unwrap();
            (r#type, input)
        };
        let single_auto_mesh = single_device_mesh(devices[0], MeshAxisType::Auto);
        let unreduced_over_auto_axis = "input 0 is unreduced along the mesh axes [\"x\"], which the executable cannot \
                                        receive because a staged type does not record a pending reduction over auto \
                                        mesh axes; reduce it (e.g., with `Array::to_placement` onto a sharding \
                                        without unreduced axes), or place it over explicit mesh axes, before a \
                                        compiled function or an eager operation receives it";
        // Each rejected row pairs its row with the message of the error that an execution of its callee reports.
        let rejected_row = |name, callee, (input_type, input), caller_mesh: &DeviceMesh, message: &'static str| {
            (Row { name, input_type, callee, input, caller_mesh: caller_mesh.clone() }, message)
        };
        let rejected_rows = [
            rejected_row(
                "input unreduced over an auto axis",
                compiled(&vector_type, CompilationOptions::new(mesh.clone())),
                pending_sum(&mesh),
                &mesh,
                unreduced_over_auto_axis,
            ),
            rejected_row(
                "dispatcher input unreduced over an auto axis",
                Callee::Dispatcher(jit(identity, &session, CompilationOptions::new(mesh.clone()))),
                pending_sum(&mesh),
                &mesh,
                unreduced_over_auto_axis,
            ),
            rejected_row(
                "input unreduced over an auto axis of one device",
                compiled(&vector_type, CompilationOptions::new(single_auto_mesh.clone())),
                pending_sum(&single_auto_mesh),
                &single_auto_mesh,
                unreduced_over_auto_axis,
            ),
            rejected_row(
                "dispatcher input unreduced over an auto axis of one device",
                Callee::Dispatcher(jit(identity, &session, CompilationOptions::new(single_auto_mesh.clone()))),
                pending_sum(&single_auto_mesh),
                &single_auto_mesh,
                unreduced_over_auto_axis,
            ),
            rejected_row(
                "input unreduced over an explicit axis that the callee does not declare",
                compiled(&vector_type, CompilationOptions::new(explicit_mesh.clone())),
                pending_sum(&explicit_mesh),
                &explicit_mesh,
                "runtime input type `f32[4][sharding={mesh<['x'=2:explicit]>, [{}], unreduced={'x'}}]` does not refine \
                 declared type `f32[4]`",
            ),
            rejected_row(
                "dispatcher input unreduced over an explicit axis that the callee does not declare",
                Callee::Dispatcher(jit(
                    identity,
                    &session,
                    CompilationOptions::new(explicit_mesh.clone())
                        .with_input_shardings(vec![explicit_replicated.clone()]),
                )),
                pending_sum(&explicit_mesh),
                &explicit_mesh,
                "runtime input type `f32[4][sharding={mesh<['x'=2:explicit]>, [{}], unreduced={'x'}}]` does not refine \
                 declared type `f32[4][sharding={mesh<['x'=2:explicit]>, [{}]}]`",
            ),
        ];
        let rejected_columns = [
            "eager call",
            "nested call",
            "interpretation of the staged caller",
            "nested interpretation",
            "partial evaluation with a known input",
            "partial evaluation with an unknown input",
            "eager JVP",
            "eager VJP",
            "`jit` caller",
            "interpretation of a caller that drops the output",
        ];
        let mut rejected_outcomes = Vec::new();
        for (row, message) in &rejected_rows {
            let callee = &row.callee;
            let expected = callee
                .execute(&session, row.input.clone())
                .map(|output| observe(&output, false))
                .map_err(|error| error.to_string());
            let staged = |drops_output: bool| {
                StagedFunction::stage(
                    |_, _, x: ArrayCompilationTracer| {
                        let output = callee.call(x.clone())?;
                        Ok(if drops_output { x } else { output })
                    },
                    Vec::new(),
                    row.input_type.clone(),
                    CompilationOptions::new(row.caller_mesh.clone()),
                )
            };
            // The staged caller, with the captures of the callee as leading inputs, and its inputs.
            let lifted = |drops_output: bool| {
                staged(drops_output).and_then(|caller: StagedFunction<ArrayType, ArrayType>| {
                    let program = caller.source_program().to_program_with_lifted_captures()?;
                    let mut inputs = caller.source_program().captures().to_vec();
                    inputs.push(Value::Array(row.input.clone()));
                    Ok((program, inputs))
                })
            };
            let partially_evaluated = |input_known: bool| {
                let (program, inputs) = lifted(false).map_err(|error| error.to_string())?;
                let mut known = vec![true; inputs.len()];
                known[inputs.len() - 1] = input_known;
                program
                    .partition_with_residual_policy(&known, &ResidualPolicyReference::new(NothingSavable))
                    .and_then(|partition| evaluate_partition(partition, &inputs))
                    .map_err(|error| error.to_string())
                    .and_then(observe_value)
            };
            let interpreted = |drops_output: bool| {
                let (program, inputs) = lifted(drops_output).map_err(|error| error.to_string())?;
                program
                    .interpret_in_context(&session, inputs)
                    .map_err(|error| error.to_string())
                    .and_then(|mut outputs| observe_value(outputs.remove(0)))
            };
            let applied = || {
                let (program, inputs) = lifted(false).map_err(|error| error.to_string())?;
                let call = program
                    .instructions()
                    .iter()
                    .find(|instruction| matches!(instruction.operation(), Operation::Call(_)))
                    .unwrap();
                let Operation::Call(operation) = call.operation() else { unreachable!("selected a `call`") };
                let callee = Arc::new(program.entry_region_ref().with_id(call.regions()[0]).unwrap().to_program());
                operation
                    .interpret(&session, &EagerInterpretationDriver::new(&AttachedRegions::Callees(&[callee])), &inputs)
                    .map_err(|error| error.to_string())
                    .and_then(|mut outputs| observe_value(outputs.remove(0)))
            };
            let caller: CompiledFunctionDispatcher<(), ArrayType, ArrayType, _> = jit(
                |(), x: ArrayCompilationTracer| Ok::<_, Error>(callee.call(x)?),
                &session,
                CompilationOptions::new(row.caller_mesh.clone()),
            );
            let observations: [Result<Observation, String>; 10] = [
                callee
                    .call(row.input.clone())
                    .map(|output| observe(&output, false))
                    .map_err(|error| error.to_string()),
                staged(false)
                    .and_then(|caller| session.compile_staged_function(caller))
                    .and_then(|caller| caller.executable().execute(&session, row.input.clone()))
                    .map(|output| observe(&output, false))
                    .map_err(|error| error.to_string()),
                interpreted(false),
                applied(),
                partially_evaluated(true),
                partially_evaluated(false),
                session
                    .differentiate_at(Value::Array(row.input.clone()))
                    .jvp(Value::Array(row.input.clone()), |x| {
                        Ok(callee.call(ValueProjection::<ArrayType>::into_projected(x)?)?.into_value())
                    })
                    .map_err(|error| error.to_string())
                    .and_then(|(output, _)| observe_value(output)),
                session
                    .differentiate_at(Value::Array(row.input.clone()))
                    .vjp(|x| Ok(callee.call(ValueProjection::<ArrayType>::into_projected(x)?)?.into_value()))
                    .map_err(|error| error.to_string())
                    .and_then(|(output, _)| observe_value(output)),
                caller
                    .execute((), row.input.clone())
                    .map(|output| observe(&output, false))
                    .map_err(|error| error.to_string()),
                interpreted(true),
            ];
            for (column, observation) in rejected_columns.iter().zip(observations) {
                let outcome = match (&observation, &expected) {
                    (Ok(observation), Ok(expected)) if observation == expected => "agrees".to_string(),
                    (Err(error), Err(expected)) if error == expected => "agrees".to_string(),
                    (Err(error), Err(_)) => format!("fails with `{error}`"),
                    (Ok(observation), Err(_)) if observation == &observe(&row.input, false) => {
                        "accepts the input".to_string()
                    }
                    _ => format!("disagrees with {expected:?} as {observation:?}"),
                };
                rejected_outcomes.push(format!("{}, {column}: {outcome}", row.name));
            }
            // Every row is an input that an execution rejects.
            assert_eq!(expected, Err(message.to_string()), "{}", row.name);
        }
        // A caller whose output does not depend on the call never applies it, so the interpretation of such a caller
        // returns an input with a pending sum over an auto mesh axis as an execution of the caller without the call
        // does. An input whose type records the pending reduction is rejected by the type rule of the call when the
        // caller is staged.
        let accepted_when_dropped = [
            "input unreduced over an auto axis",
            "dispatcher input unreduced over an auto axis",
            "input unreduced over an auto axis of one device",
            "dispatcher input unreduced over an auto axis of one device",
        ];
        let dropped = |row: &str, column: &str| {
            column == "interpretation of a caller that drops the output" && accepted_when_dropped.contains(&row)
        };
        // Every entry point rejects an input whose type records a pending reduction over an explicit axis that the
        // callee does not declare by the type rule of the call, which reports the input type that the call expects,
        // while an execution rejects it when it admits its inputs, which reports the declared type that the input type
        // does not refine.
        let explicit = "input unreduced over an explicit axis that the callee does not declare";
        let dispatcher_explicit = "dispatcher input unreduced over an explicit axis that the callee does not declare";
        let undeclared = "fails with ``call` input #0 expected f32[4] but got \
                          f32[4][sharding={mesh<['x'=2:explicit]>, [{}], unreduced={'x'}}]`";
        let dispatcher_undeclared = "fails with ``call` input #0 expected f32[4][sharding={mesh<['x'=2:explicit]>, \
                                     [{}]}] but got f32[4][sharding={mesh<['x'=2:explicit]>, [{}], unreduced={'x'}}]`";
        let rejected_exceptions = [
            (explicit, "eager call", undeclared),
            (explicit, "nested call", undeclared),
            (explicit, "interpretation of the staged caller", undeclared),
            (explicit, "nested interpretation", undeclared),
            (explicit, "partial evaluation with a known input", undeclared),
            (explicit, "partial evaluation with an unknown input", undeclared),
            (explicit, "eager JVP", undeclared),
            (explicit, "eager VJP", undeclared),
            (explicit, "`jit` caller", undeclared),
            (explicit, "interpretation of a caller that drops the output", undeclared),
            (dispatcher_explicit, "eager call", dispatcher_undeclared),
            (dispatcher_explicit, "nested call", dispatcher_undeclared),
            (dispatcher_explicit, "interpretation of the staged caller", dispatcher_undeclared),
            (dispatcher_explicit, "nested interpretation", dispatcher_undeclared),
            (dispatcher_explicit, "partial evaluation with a known input", dispatcher_undeclared),
            (dispatcher_explicit, "partial evaluation with an unknown input", dispatcher_undeclared),
            (dispatcher_explicit, "eager JVP", dispatcher_undeclared),
            (dispatcher_explicit, "eager VJP", dispatcher_undeclared),
            (dispatcher_explicit, "`jit` caller", dispatcher_undeclared),
            (dispatcher_explicit, "interpretation of a caller that drops the output", dispatcher_undeclared),
        ];
        let expected_rejected_outcomes = rejected_rows
            .iter()
            .flat_map(|(row, _)| {
                rejected_columns.iter().map(move |column| {
                    let outcome = rejected_exceptions
                        .iter()
                        .find(|exception| exception.0 == row.name && exception.1 == *column)
                        .map(|exception| exception.2)
                        .unwrap_or(if dropped(row.name, column) { "accepts the input" } else { "agrees" });
                    format!("{}, {column}: {outcome}", row.name)
                })
            })
            .collect::<Vec<_>>();
        assert_eq!(rejected_outcomes.join("\n"), expected_rejected_outcomes.join("\n"));

        // An eager operation with regions whose regions or whose committed capture select devices that a placement
        // names gives its output the facts of a direct placement onto those devices, including that this process did
        // not choose them alone, so that a later transfer to another process is planned as a shared transfer (refer to
        // `Session::assigns_placement_locally`).
        let scalar_type = ArrayType::scalar(DataType::F32);
        let scalar = Array::from_host_buffer(&session, scalar_type, None, None, 7f32.to_ne_bytes()).unwrap();
        let true_predicate = Array::from_host_buffer(&session, predicate_type.clone(), None, None, [1u8]).unwrap();
        let direct = scalar.place(&second_device, None).unwrap();
        let conditional = Value::Array(true_predicate)
            .condition(
                |value| value.place(&second_device, None),
                |value| value.place(&second_device, None),
                Value::Array(scalar.clone()),
            )
            .unwrap();
        let captured = direct.clone();
        let doubled = rematerialize(|input: Tracer<TracingContext<Constant, Operation>>| {
            let captured =
                ImportingContext::<Session, ThroughSession>::import(input.context(), Value::Array(captured.clone()))?;
            let sum = ValueProjection::<ArrayType>::into_projected(input)? + ValueProjection::into_projected(captured)?;
            Ok(sum.into_value())
        })
        .call(Value::Array(scalar))
        .unwrap();
        let facts = |array: &Array| {
            let observation = observe(array, false);
            (observation.devices, observation.committed, observation.locally_assigned, observation.owned_by_session)
        };
        assert_eq!(facts(&ValueProjection::<ArrayType>::into_projected(conditional).unwrap()), facts(&direct));
        assert_eq!(facts(&ValueProjection::<ArrayType>::into_projected(doubled).unwrap()), facts(&direct));
    }

    #[test]
    fn test_compiled_function_call_pullback_runs_on_the_mesh_of_its_residuals() {
        // The pullback of a call of `x * x` on a named mesh of the second device at an uncommitted input keeps the
        // residual that the call committed to that mesh, so a seed uncommitted on the first device moves there and
        // the cotangent comes back on the mesh of the function, committed, as it does for the output as the seed.
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let second_device = Device::from_pjrt(&client.addressable_devices().unwrap()[1]).unwrap();
        let vector_type = ArrayType::new_static(DataType::F32, [2]);
        let upload = |values: &[f32]| {
            Array::from_host_buffer(&session, vector_type.clone(), None, None, values_to_bytes(values)).unwrap()
        };
        let logical_mesh = LogicalMesh::new(vec![MeshAxis::new("q", 1, MeshAxisType::Explicit).unwrap()]).unwrap();
        let mesh = DeviceMesh::new(logical_mesh, vec![second_device]).unwrap();
        let function: CompiledFunction<ArrayType, ArrayType> = compile(
            |x: ArrayCompilationTracer| x.clone() * x,
            vector_type.clone(),
            &session,
            CompilationOptions::new(mesh),
        )
        .unwrap();
        let (output, pullback) = session
            .differentiate_at(Value::Array(upload(&[1.0, 2.0])))
            .vjp(|x| Ok(function.call(ValueProjection::<ArrayType>::into_projected(x)?)?.into_value()))
            .unwrap();
        let observe = |seed: Value| {
            let cotangent = ValueProjection::<ArrayType>::into_projected(pullback.apply_materialized(seed).unwrap());
            let cotangent = cotangent.unwrap();
            let devices = cotangent.mesh().devices().iter().map(|device| device.id()).collect::<Vec<_>>();
            let values = cotangent.copy_to_host().unwrap().elements::<f32>().unwrap();
            (devices, cotangent.is_committed(), values)
        };
        assert_eq!(observe(output), (vec![1], true, vec![2.0, 16.0]));
        assert_eq!(observe(Value::Array(upload(&[1.0, 1.0]))), (vec![1], true, vec![2.0, 4.0]));
    }

    #[test]
    fn test_compiled_function_call_pullback_admits_seeds_on_the_call_boundary() {
        // The pullback of a call of a function compiled for a named mesh admits a seed on the mesh of the function and
        // rejects one on a mesh with other axis names, while the compiled call inside it requires its named input type.
        let client = cpu_client(3);
        let session = Session::builder().client(client).build().unwrap();
        let devices = client
            .addressable_devices()
            .unwrap()
            .iter()
            .map(Device::from_pjrt)
            .collect::<Result<Vec<_>, _>>()
            .unwrap();
        let vector_type = ArrayType::new_static(DataType::F32, [2]);
        let upload = |mesh: Option<DeviceMesh>| {
            Array::from_host_buffer(&session, vector_type.clone(), mesh, None, values_to_bytes(&[1f32, 2.])).unwrap()
        };
        let observe = |array: Value| {
            let array = ValueProjection::<ArrayType>::into_projected(array).unwrap();
            (
                array.mesh().devices().to_vec(),
                array.is_committed(),
                array.copy_to_host().unwrap().elements::<f32>().unwrap(),
            )
        };

        for count in [1, 2] {
            let logical = LogicalMesh::new(vec![MeshAxis::new("x", count, MeshAxisType::Explicit).unwrap()]).unwrap();
            let mesh = DeviceMesh::new(logical, devices[1..=count].to_vec()).unwrap();
            let function: CompiledFunction<ArrayType, ArrayType> = compile(
                |x: ArrayCompilationTracer| x.clone() + x,
                vector_type.clone(),
                &session,
                CompilationOptions::new(mesh.clone()),
            )
            .unwrap();
            let (_, pullback) = session
                .differentiate_at(Value::Array(upload(Some(mesh.clone()))))
                .vjp(|x| Ok(function.call(ValueProjection::<ArrayType>::into_projected(x)?)?.into_value()))
                .unwrap();
            let movable = upload(None);
            let member = movable.to_placement(&session, devices[1]).unwrap();
            let off_mesh = movable.to_placement(&session, devices[0]).unwrap();
            let expected = (mesh.devices().to_vec(), true, vec![2., 4.]);
            let declared = format!("f32[2][sharding={{mesh<['x'={count}:explicit]>, [{{}}]}}]");
            let peer_type = format!("f32[2][sharding={{mesh<['peer'={count}:explicit]>, [{{}}]}}]");
            let error = |seed| pullback.apply_materialized(Value::Array(seed)).unwrap_err();
            // Each anonymous seed passes pullback admission. The compiled call still requires its named input type.
            for seed in [movable, member, off_mesh] {
                assert_eq!(
                    error(seed),
                    ProgramError::Type(TypeError::invalid(format!(
                        "type f32[2] does not refine declared type {declared}"
                    ))),
                );
            }

            // A seed on a mesh with other axis names fails pullback admission, because its type differs from the
            // cotangent type of the primal boundary.
            let peer = LogicalMesh::new(vec![MeshAxis::new("peer", count, MeshAxisType::Explicit).unwrap()]).unwrap();
            let peer = DeviceMesh::new(peer, mesh.devices().to_vec()).unwrap();
            assert_eq!(
                error(upload(Some(peer))),
                ProgramError::MalformedProgram(format!(
                    "pullback cotangent 0 has type {peer_type} but its primal boundary requires cotangent type \
                     {declared}",
                )),
            );

            // A seed on the mesh of the function is admitted, also by a pullback applied inside another VJP, and its
            // cotangent comes back committed to that mesh.
            let seed = Value::Array(upload(Some(mesh)));
            assert_eq!(observe(pullback.apply_materialized(seed.clone()).unwrap()), expected);
            let (_, nested) = session
                .differentiate_at(seed.clone())
                .vjp(|seed| pullback.apply_materialized_in_context(&seed.domain(), seed))
                .unwrap();
            assert_eq!(observe(nested.apply_materialized(seed).unwrap()), expected);
        }
    }

    #[test]
    fn test_compiled_function_call_vjp_returns_cotangents_of_moved_inputs() {
        // A call that moves an uncommitted input onto the devices of its callee returns the cotangent of that input on
        // the mesh of the callee, where JAX returns it, on one device and on several, because the input enters the VJP
        // without the placement that it happens to have (refer to `Value::relocatable_type`).
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let vector_type = ArrayType::new_static(DataType::F32, [4]);
        let devices = client
            .addressable_devices()
            .unwrap()
            .iter()
            .map(|device| Device::from_pjrt(device).unwrap())
            .collect::<Vec<_>>();
        let second_mesh = DeviceMesh::new(
            LogicalMesh::new(vec![MeshAxis::new("x", 1, MeshAxisType::Explicit).unwrap()]).unwrap(),
            vec![devices[1]],
        )
        .unwrap();
        let wide_mesh = two_device_mesh(client, MeshAxisType::Auto);
        let input =
            Array::from_host_buffer(&session, vector_type.clone(), None, None, values_to_bytes(&[1f32, 2., 3., 4.]))
                .unwrap();
        let cotangent = |mesh: &DeviceMesh| {
            let replicated = Sharding::replicated(mesh.logical_mesh().clone(), 1);
            let function: CompiledFunction<ArrayType, ArrayType> = compile(
                |x| x.clone() + x,
                vector_type.clone(),
                &session,
                CompilationOptions::new(mesh.clone()).with_output_shardings(vec![replicated]),
            )
            .unwrap();
            session
                .differentiate_at(Value::Array(input.clone()))
                .vjp(|x| Ok(function.call(ValueProjection::<ArrayType>::into_projected(x)?)?.into_value()))
                .and_then(|(output, pullback)| Ok(pullback.apply_materialized(output)?))
                .map(|cotangent| {
                    let cotangent = ValueProjection::<ArrayType>::into_projected(cotangent).unwrap();
                    (
                        cotangent.mesh().devices().to_vec(),
                        cotangent.r#type().to_string(),
                        cotangent.copy_to_host().unwrap().elements::<f32>().unwrap(),
                    )
                })
                .map_err(|error| error.to_string())
        };
        assert_eq!(
            cotangent(&second_mesh),
            Ok((
                vec![devices[1]],
                "f32[4][sharding={mesh<['x'=1:explicit]>, [{}]}]".to_string(),
                vec![4., 8., 12., 16.],
            )),
        );
        assert_eq!(
            cotangent(&wide_mesh),
            Ok((devices.clone(), "f32[4][sharding={mesh<['x'=2:auto]>, [{}]}]".to_string(), vec![4., 8., 12., 16.])),
        );
    }

    #[test]
    fn test_compiled_function_call_keeps_replicated_output_override_inside_compile() {
        let client = cpu_client(2);
        let mesh = two_device_mesh(client, MeshAxisType::Auto);
        let session = Session::builder().client(client).build().unwrap();
        let sharded = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let replicated = Sharding::replicated(mesh.logical_mesh().clone(), 1);
        let shapes = |array: &Array| array.shards().iter().map(|shard| shard.shape().to_string()).collect::<Vec<_>>();
        let values =
            |array: &Array| array.shards().iter().map(|shard| shard.copy_to_host_bytes().unwrap()).collect::<Vec<_>>();

        // The callee splits its value along `x` but requests a replicated output, which stages nothing in its body.
        // Executed directly or called inside another compiled function, it returns two replicas.
        let vector_type = ArrayType::new_static(DataType::I32, [4]);
        let vector = Array::from_host_buffer(
            &session,
            vector_type.clone(),
            mesh.clone(),
            None,
            values_to_bytes(&[1i32, 2, 3, 4]),
        )
        .unwrap();
        let target = Placement::new(mesh.clone(), sharded.clone()).unwrap();
        let placing: CompiledFunction<ArrayType, ArrayType> = compile(
            move |x| x.place(&target, None).unwrap(),
            vector_type.clone(),
            &session,
            CompilationOptions::new(mesh.clone()).with_output_shardings(vec![replicated.clone()]),
        )
        .unwrap();
        let wrapped: CompiledFunction<ArrayType, ArrayType> =
            compile(|x| placing.call(x).unwrap(), vector_type.clone(), &session, CompilationOptions::new(mesh.clone()))
                .unwrap();
        for output in [
            placing.executable().execute(&session, vector.clone()).unwrap(),
            wrapped.executable().execute(&session, vector.clone()).unwrap(),
        ] {
            output.block_until_ready().unwrap();
            assert_eq!(output.sharding(), &replicated);
            assert!(output.is_committed());
            assert_eq!(shapes(&output), vec!["[4]", "[4]"]);
            assert_eq!(values(&output), vec![values_to_bytes(&[1i32, 2, 3, 4]), values_to_bytes(&[1i32, 2, 3, 4])]);
        }
    }

    #[test]
    fn test_compiled_function_call_keeps_replicated_output_override_of_consumed_outputs_inside_compile() {
        let client = cpu_client(2);
        let mesh = two_device_mesh(client, MeshAxisType::Auto);
        let session = Session::builder().client(client).build().unwrap();
        let sharded = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let replicated = Sharding::replicated(mesh.logical_mesh().clone(), 1);
        let shapes = |array: &Array| array.shards().iter().map(|shard| shard.shape().to_string()).collect::<Vec<_>>();
        let values =
            |array: &Array| array.shards().iter().map(|shard| shard.copy_to_host_bytes().unwrap()).collect::<Vec<_>>();

        // An identity with a replicated output override returns two replicas of a split input, and so does every call
        // of it inside another compiled function whose outputs that function consumes rather than returns. The call
        // constrains its output to the override, which the body of the identity cannot show, and its input
        // replicated, as an execution of the identity, whose input type has no sharding, places its input.
        let vector_type = ArrayType::new_static(DataType::I32, [4]);
        let vector = Array::from_host_buffer(
            &session,
            vector_type.clone(),
            mesh.clone(),
            Some(sharded.clone()),
            values_to_bytes(&[1i32, 2, 3, 4]),
        )
        .unwrap();
        let identity: CompiledFunction<ArrayType, ArrayType> = compile(
            |x| x,
            vector_type.clone(),
            &session,
            CompilationOptions::new(mesh.clone()).with_output_shardings(vec![replicated.clone()]),
        )
        .unwrap();
        let doubled: CompiledFunction<ArrayType, ArrayType> = compile(
            |x| identity.call(x.clone()).unwrap() + identity.call(x).unwrap(),
            vector_type,
            &session,
            CompilationOptions::new(mesh.clone()).with_input_shardings(vec![sharded.clone()]),
        )
        .unwrap();
        assert_eq!(
            doubled.function.lowered().lowered_program().stable_hlo(),
            indoc! {r#"
                module {
                  sdy.mesh @mesh = <["x"=2]>
                  func.func private @callee_0(%arg0: tensor<4xi32>) -> tensor<4xi32> {
                    %0 = sdy.sharding_constraint %arg0 <@mesh, [{?}]> : tensor<4xi32>
                    return %0 : tensor<4xi32>
                  }
                  func.func @main(%arg0: tensor<4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> (tensor<4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{?}]>}) {
                    %0 = sdy.sharding_constraint %arg0 <@mesh, [{}]> : tensor<4xi32>
                    %1 = call @callee_0(%0) : (tensor<4xi32>) -> tensor<4xi32>
                    %2 = sdy.sharding_constraint %1 <@mesh, [{}]> : tensor<4xi32>
                    %3 = sdy.sharding_constraint %arg0 <@mesh, [{}]> : tensor<4xi32>
                    %4 = call @callee_0(%3) : (tensor<4xi32>) -> tensor<4xi32>
                    %5 = sdy.sharding_constraint %4 <@mesh, [{}]> : tensor<4xi32>
                    %6 = stablehlo.add %2, %5 : tensor<4xi32>
                    return %6 : tensor<4xi32>
                  }
                }
            "#},
        );
        let identity_output = identity.executable().execute(&session, vector.clone()).unwrap();
        let doubled_output = doubled.executable().execute(&session, vector).unwrap();
        identity_output.block_until_ready().unwrap();
        doubled_output.block_until_ready().unwrap();
        assert_eq!(identity_output.sharding(), &replicated);
        assert!(identity_output.is_committed());
        assert_eq!(shapes(&identity_output), vec!["[4]", "[4]"]);
        assert_eq!(values(&identity_output), vec![values_to_bytes(&[1i32, 2, 3, 4]); 2]);
        assert_eq!(doubled_output.sharding(), &replicated);
        assert!(doubled_output.is_committed());
        assert_eq!(shapes(&doubled_output), vec!["[4]", "[4]"]);
        assert_eq!(values(&doubled_output), vec![values_to_bytes(&[2i32, 4, 6, 8]); 2]);
    }

    #[test]
    fn test_compiled_function_call_keeps_unconstrained_output_override_inside_compile() {
        let client = cpu_client(2);
        let mesh = two_device_mesh(client, MeshAxisType::Auto);
        let session = Session::builder().client(client).build().unwrap();
        let shapes = |array: &Array| array.shards().iter().map(|shard| shard.shape().to_string()).collect::<Vec<_>>();
        let values =
            |array: &Array| array.shards().iter().map(|shard| shard.copy_to_host_bytes().unwrap()).collect::<Vec<_>>();

        // An identity with an output override that leaves a dimension unconstrained returns that dimension whole,
        // whose runtime placement records it as unconstrained, directly and inside another compiled function.
        let unconstrained = Sharding::new(
            mesh.logical_mesh().clone(),
            vec![ShardingDimension::sharded(["x"]), ShardingDimension::Unconstrained],
        )
        .unwrap();
        let matrix_type = ArrayType::new_static(DataType::I32, [4, 4]);
        let matrix_values = (0..16).collect::<Vec<i32>>();
        let matrix =
            Array::from_host_buffer(&session, matrix_type.clone(), mesh.clone(), None, values_to_bytes(&matrix_values))
                .unwrap();
        let identity: CompiledFunction<ArrayType, ArrayType> = compile(
            |x| x,
            matrix_type.clone(),
            &session,
            CompilationOptions::new(mesh.clone()).with_output_shardings(vec![unconstrained.clone()]),
        )
        .unwrap();
        let wrapped: CompiledFunction<ArrayType, ArrayType> =
            compile(|x| identity.call(x).unwrap(), matrix_type, &session, CompilationOptions::new(mesh.clone()))
                .unwrap();
        for output in [
            identity.executable().execute(&session, matrix.clone()).unwrap(),
            wrapped.executable().execute(&session, matrix.clone()).unwrap(),
        ] {
            output.block_until_ready().unwrap();
            assert_eq!(output.sharding(), &unconstrained);
            assert_eq!(shapes(&output), vec!["[2, 4]", "[2, 4]"]);
            assert_eq!(
                values(&output),
                vec![values_to_bytes(&matrix_values[..8]), values_to_bytes(&matrix_values[8..])],
            );
        }
    }

    #[test]
    fn test_compiled_function_call_keeps_split_output_override_of_zero_arrays_inside_compile() {
        let client = cpu_client(2);
        let mesh = two_device_mesh(client, MeshAxisType::Auto);
        let session = Session::builder().client(client).build().unwrap();
        let sharded = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let shapes = |array: &Array| array.shards().iter().map(|shard| shard.shape().to_string()).collect::<Vec<_>>();

        // An identity over a bufferless array with a split output override keeps the split, which no buffer could
        // report, directly and inside another compiled function.
        let zero_type = ArrayType::new_static(DataType::Zero, [4]);
        let zero = Array::from_host_buffer(&session, zero_type.clone(), mesh.clone(), None, []).unwrap();
        let identity: CompiledFunction<ArrayType, ArrayType> = compile(
            |x| x,
            zero_type.clone(),
            &session,
            CompilationOptions::new(mesh.clone()).with_output_shardings(vec![sharded.clone()]),
        )
        .unwrap();
        let wrapped: CompiledFunction<ArrayType, ArrayType> =
            compile(|x| identity.call(x).unwrap(), zero_type, &session, CompilationOptions::new(mesh.clone())).unwrap();
        for output in [
            identity.executable().execute(&session, zero.clone()).unwrap(),
            wrapped.executable().execute(&session, zero.clone()).unwrap(),
        ] {
            output.block_until_ready().unwrap();
            assert_eq!(output.sharding(), &sharded);
            assert_eq!(shapes(&output), vec!["[2]", "[2]"]);
            assert!(output.shards().iter().all(|shard| shard.buffer().is_none()));
        }
    }

    #[test]
    fn test_compiled_function_call_keeps_replicated_input_override_inside_compile() {
        let client = cpu_client(2);
        let mesh = two_device_mesh(client, MeshAxisType::Auto);
        let session = Session::builder().client(client).build().unwrap();
        let sharded = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let replicated = Sharding::replicated(mesh.logical_mesh().clone(), 1);
        let shapes = |array: &Array| array.shards().iter().map(|shard| shard.shape().to_string()).collect::<Vec<_>>();
        let values =
            |array: &Array| array.shards().iter().map(|shard| shard.copy_to_host_bytes().unwrap()).collect::<Vec<_>>();

        // An identity with a replicated input override gathers a split input and returns it, and so does every call of
        // it inside another compiled function, which constrains the input of the call to the override.
        let vector_type = ArrayType::new_static(DataType::I32, [4]);
        let vector = Array::from_host_buffer(
            &session,
            vector_type.clone(),
            mesh.clone(),
            Some(sharded.clone()),
            values_to_bytes(&[1i32, 2, 3, 4]),
        )
        .unwrap();
        let identity: CompiledFunction<ArrayType, ArrayType> = compile(
            |x| x,
            vector_type.clone(),
            &session,
            CompilationOptions::new(mesh.clone()).with_input_shardings(vec![replicated.clone()]),
        )
        .unwrap();
        let doubled: CompiledFunction<ArrayType, ArrayType> = compile(
            |x| identity.call(x.clone()).unwrap() + identity.call(x).unwrap(),
            vector_type,
            &session,
            CompilationOptions::new(mesh.clone()).with_input_shardings(vec![sharded.clone()]),
        )
        .unwrap();
        assert_eq!(
            doubled.function.lowered().lowered_program().stable_hlo(),
            indoc! {r#"
                module {
                  sdy.mesh @mesh = <["x"=2]>
                  func.func private @callee_0(%arg0: tensor<4xi32>) -> tensor<4xi32> {
                    return %arg0 : tensor<4xi32>
                  }
                  func.func @main(%arg0: tensor<4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> (tensor<4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{?}]>}) {
                    %0 = sdy.sharding_constraint %arg0 <@mesh, [{}]> : tensor<4xi32>
                    %1 = call @callee_0(%0) : (tensor<4xi32>) -> tensor<4xi32>
                    %2 = sdy.sharding_constraint %arg0 <@mesh, [{}]> : tensor<4xi32>
                    %3 = call @callee_0(%2) : (tensor<4xi32>) -> tensor<4xi32>
                    %4 = stablehlo.add %1, %3 : tensor<4xi32>
                    return %4 : tensor<4xi32>
                  }
                }
            "#},
        );
        let identity_output = identity.executable().execute(&session, vector.clone()).unwrap();
        let doubled_output = doubled.executable().execute(&session, vector).unwrap();
        identity_output.block_until_ready().unwrap();
        doubled_output.block_until_ready().unwrap();
        assert_eq!(identity_output.sharding(), &replicated);
        assert!(identity_output.is_committed());
        assert_eq!(shapes(&identity_output), vec!["[4]", "[4]"]);
        assert_eq!(values(&identity_output), vec![values_to_bytes(&[1i32, 2, 3, 4]); 2]);
        assert_eq!(doubled_output.sharding(), &replicated);
        assert!(doubled_output.is_committed());
        assert_eq!(shapes(&doubled_output), vec!["[4]", "[4]"]);
        assert_eq!(values(&doubled_output), vec![values_to_bytes(&[2i32, 4, 6, 8]); 2]);
    }

    #[test]
    fn test_compiled_function_call_under_eager_parents() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let vector_type = replicated_vector_type(&mesh, 3);
        let matrix_type = ArrayType::new_static(DataType::F32, [2, 3])
            .with_sharding(Sharding::replicated(mesh.logical_mesh().clone(), 2))
            .unwrap();
        let array = |r#type: &ArrayType, values: &[f32]| {
            Array::from_host_buffer(
                &session,
                r#type.clone(),
                mesh.clone(),
                None,
                values_to_bytes::<f32>(values).as_slice(),
            )
            .unwrap()
        };
        let read = |value: Value| {
            read_first_shard::<f32>(client, &ValueProjection::<ArrayType>::into_projected(value).unwrap())
        };

        // `f(x) = x * c` captures the runtime array `c`, so every call below also imports a capture into its parent.
        let function: CompiledFunction<ArrayType, ArrayType> = CompiledFunction::compile(
            |_, captures, x| Ok(x * captures[0].clone()),
            vec![array(&vector_type, &[2.0, -1.0, 0.5])],
            vector_type.clone(),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();

        // An eager parent executes the call immediately on concrete arrays.
        let output = function.call(array(&vector_type, &[1.0, 2.0, 3.0])).unwrap();
        assert_eq!(read_first_shard::<f32>(client, &output), vec![2.0, -2.0, 1.5]);

        // Eager forward mode differentiation treats the capture as a constant, so the tangent of `x * c` is `t * c`.
        let (primal, tangent) = session
            .differentiate_at(Value::Array(array(&vector_type, &[1.0, 2.0, 3.0])))
            .jvp(Value::Array(array(&vector_type, &[1.0, 1.0, 2.0])), |x| {
                Ok(function.call(ValueProjection::<ArrayType>::into_projected(x)?)?.into_value())
            })
            .unwrap();
        assert_eq!(read(primal), vec![2.0, -2.0, 1.5]);
        assert_eq!(read(tangent), vec![2.0, -1.0, 1.0]);

        // Eager batching treats the capture as replicated and batches the call itself.
        let batched = batch(
            |x| Ok(function.call(ValueProjection::<ArrayType>::into_projected(x)?)?.into_value()),
            Value::Array(array(&matrix_type, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])),
            BatchAxis::new(0),
            BatchAxis::new(0),
            BatchAxisSpecification::default(),
        )
        .unwrap();
        assert_eq!(read(batched), vec![2.0, -2.0, 1.5, 8.0, -5.0, 3.0]);
    }

    #[test]
    fn test_compiled_function_call_inside_rematerialize_follows_the_body_under_eager_vjp() {
        // A call in a `rematerialize` body is nested in the body, so it runs where the body runs, eagerly and under an
        // eager VJP alike, whatever mesh its function was compiled for (a named mesh of another device, or the
        // anonymous mesh of the device of the input), and the calls that partial evaluation places into the known
        // and residual programs of the body follow the body too, under every residual policy, so the output and the
        // cotangent of the VJP are on the device of the input and uncommitted. The uncommitted input enters the
        // VJP without a sharding (refer to `Value::relocatable_type`), so the tangent of the call, which has the type
        // that the callee declares, matches the declaration of its primal.
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let devices = client
            .addressable_devices()
            .unwrap()
            .iter()
            .map(|device| Device::from_pjrt(device).unwrap())
            .collect::<Vec<_>>();
        let vector_type = ArrayType::new_static(DataType::F32, [2]);
        let logical_mesh = LogicalMesh::new(vec![MeshAxis::new("q", 1, MeshAxisType::Explicit).unwrap()]).unwrap();
        let input =
            Array::from_host_buffer(&session, vector_type.clone(), None, None, values_to_bytes(&[1f32, 2.0])).unwrap();
        let facts = |value: Result<Value, String>| {
            value.map(|value| {
                let array = ValueProjection::<ArrayType>::into_projected(value).unwrap();
                let values = array.copy_to_host().unwrap().elements::<f32>().unwrap();
                (array.mesh().devices().to_vec(), array.is_committed(), values)
            })
        };
        let mut outcomes = Vec::new();
        for mesh in [
            DeviceMesh::new(logical_mesh, vec![devices[1]]).unwrap(),
            DeviceMesh::new(LogicalMesh::single_device(), vec![devices[0]]).unwrap(),
        ] {
            let function: CompiledFunction<ArrayType, ArrayType> = compile(
                |x: ArrayCompilationTracer| x.clone() * x,
                vector_type.clone(),
                &session,
                CompilationOptions::new(mesh),
            )
            .unwrap();
            let body = |x: Body| Ok(function.call(ValueProjection::<ArrayType>::into_projected(x)?)?.into_value());
            for everything in [false, true] {
                let nothing = rematerialize(body);
                let all = rematerialize(body).with_policy(EverythingSavable);
                let input_value = Value::Array(input.clone());
                let primal = if everything { all.call(input_value) } else { nothing.call(input_value) };
                let vjp = session
                    .differentiate_at(Value::Array(input.clone()))
                    .vjp(|x| if everything { all.call(x) } else { nothing.call(x) })
                    .map_err(|error| error.to_string());
                let (output, cotangent) = match vjp {
                    Ok((output, pullback)) => {
                        let cotangent = pullback.apply_materialized(output.clone()).map_err(|error| error.to_string());
                        (Ok(output), cotangent)
                    }
                    Err(error) => (Err(error.clone()), Err(error)),
                };
                outcomes.push((facts(primal.map_err(|error| error.to_string())), facts(output), facts(cotangent)));
            }
        }
        // The cotangent is seeded with the output `x * x`, so it is `2 * x * x * x`.
        let expected = (
            Ok((vec![devices[0]], false, vec![1.0, 4.0])),
            Ok((vec![devices[0]], false, vec![1.0, 4.0])),
            Ok((vec![devices[0]], false, vec![2.0, 16.0])),
        );
        assert_eq!(outcomes, vec![expected.clone(), expected.clone(), expected.clone(), expected]);
    }

    #[test]
    fn test_compiled_function_call_inside_rematerialize_and_composite() {
        // Composite rules must be `'static`, and so the compiled function that they call must outlive every borrow.
        let client = Box::leak(Box::new(execution_client()));
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let vector_type = replicated_vector_type(&mesh, 3);
        let array = |values: &[f32]| {
            Array::from_host_buffer(
                &session,
                vector_type.clone(),
                mesh.clone(),
                None,
                values_to_bytes::<f32>(values).as_slice(),
            )
            .unwrap()
        };

        // `f(x) = x * c` captures the runtime array `c`. Rematerialized and composite bodies are traced over constants
        // alone, so calling `f` inside them imports `c` as a session constant.
        let function: CompiledFunction<ArrayType, ArrayType> = CompiledFunction::compile(
            |_, captures, x| Ok(x * captures[0].clone()),
            vec![array(&[2.0, -1.0, 0.5])],
            vector_type.clone(),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let rematerialized =
            rematerialize(|x: Body| Ok(function.call(ValueProjection::<ArrayType>::into_projected(x)?)?.into_value()));
        let composed = composite({
            let function = function.clone();
            move |x: Body| Ok(function.call(ValueProjection::<ArrayType>::into_projected(x)?)?.into_value())
        });

        // The pullbacks of both bodies scale the cotangent by `c`, which reaches the outer executable as a hidden
        // input rather than as a literal.
        let outer: CompiledFunction<(ArrayType, ArrayType), (ArrayType, ArrayType, ArrayType)> = compile(
            |(x, cotangent)| {
                let x = x.into_value();
                let cotangent = cotangent.into_value();
                let context = x.context().clone();
                let (output, pullback) = context.differentiate_at(x.clone()).vjp(|x| rematerialized.call(x)).unwrap();
                let rematerialized_gradient = pullback.apply_materialized(cotangent.clone()).unwrap();
                let (_, pullback) = context.differentiate_at(x).vjp(|x| composed.call(x)).unwrap();
                let composed_gradient = pullback.apply_materialized(cotangent).unwrap();
                (
                    ValueProjection::<ArrayType>::into_projected(output).unwrap(),
                    ValueProjection::<ArrayType>::into_projected(rematerialized_gradient).unwrap(),
                    ValueProjection::<ArrayType>::into_projected(composed_gradient).unwrap(),
                )
            },
            (vector_type.clone(), vector_type.clone()),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let (output, rematerialized_gradient, composed_gradient) =
            outer.executable().execute(&session, (array(&[1.0, 2.0, 3.0]), array(&[1.0, 1.0, 2.0]))).unwrap();
        assert_eq!(read_first_shard::<f32>(client, &output), vec![2.0, -2.0, 1.5]);
        assert_eq!(read_first_shard::<f32>(client, &rematerialized_gradient), vec![2.0, -1.0, 1.0]);
        assert_eq!(read_first_shard::<f32>(client, &composed_gradient), vec![2.0, -1.0, 1.0]);

        // Eager parents resolve the session constant when lifting it, and eager dispatch passes its array to the
        // executables of the rematerialized and composite applications.
        let read = |value: Value| {
            read_first_shard::<f32>(client, &ValueProjection::<ArrayType>::into_projected(value).unwrap())
        };
        assert_eq!(read(rematerialized.call(Value::Array(array(&[1.0, 2.0, 3.0]))).unwrap()), vec![2.0, -2.0, 1.5]);
        assert_eq!(read(composed.call(Value::Array(array(&[1.0, 2.0, 3.0]))).unwrap()), vec![2.0, -2.0, 1.5]);
    }

    #[test]
    fn test_compiled_function_call_inside_nested_body_regions_and_custom_rules() {
        let client = Box::leak(Box::new(execution_client()));
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let vector_type = replicated_vector_type(&mesh, 3);
        let array = |values: &[f32]| {
            Array::from_host_buffer(
                &session,
                vector_type.clone(),
                mesh.clone(),
                None,
                values_to_bytes::<f32>(values).as_slice(),
            )
            .unwrap()
        };
        let function: CompiledFunction<ArrayType, ArrayType> = CompiledFunction::compile(
            |_, captures, x| Ok(x * captures[0].clone()),
            vec![array(&[2.0, -1.0, 0.5])],
            vector_type.clone(),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();

        // A `scan` nested in a rematerialized body imports the capture of `f` through its own trace, so its session
        // constant lives in a region attached to the rematerialized body, which computes `x ↦ x * c³`.
        let rematerialized = rematerialize(|x: Body| {
            let (carry, ()) = scan(
                |_, carry, _| {
                    Ok((function.call(ValueProjection::<ArrayType>::into_projected(carry)?)?.into_value(), ()))
                },
                x.clone(),
                x,
                ScanOptions::new(),
            )?;
            Ok(carry)
        });

        // A custom forward mode rule that calls `f` on the tangent is traced lazily, after the primal body.
        let composed = composite({
            let function = function.clone();
            move |x: Body| Ok(function.call(ValueProjection::<ArrayType>::into_projected(x)?)?.into_value())
        })
        .with_jvp({
            let function = function.clone();
            move |x: Body, tangent: Body| {
                let call = |value: Body| -> Result<Body, ProgramError> {
                    Ok(function.call(ValueProjection::<ArrayType>::into_projected(value)?)?.into_value())
                };
                Ok((call(x)?, call(tangent)?))
            }
        });

        let outer: CompiledFunction<(ArrayType, ArrayType), (ArrayType, ArrayType)> = compile(
            |(x, tangent)| {
                let x = x.into_value();
                let tangent = tangent.into_value();
                let context = x.context().clone();
                let (_, pullback) = context.differentiate_at(x.clone()).vjp(|x| rematerialized.call(x)).unwrap();
                let gradient = pullback.apply_materialized(tangent.clone()).unwrap();
                let (_, tangent) = context.differentiate_at(x).jvp(tangent, |x| composed.call(x)).unwrap();
                (
                    ValueProjection::<ArrayType>::into_projected(gradient).unwrap(),
                    ValueProjection::<ArrayType>::into_projected(tangent).unwrap(),
                )
            },
            (vector_type.clone(), vector_type.clone()),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let (gradient, tangent) =
            outer.executable().execute(&session, (array(&[1.0, 2.0, 3.0]), array(&[1.0, 1.0, 2.0]))).unwrap();
        assert_eq!(read_first_shard::<f32>(client, &gradient), vec![8.0, -1.0, 0.25]);
        assert_eq!(read_first_shard::<f32>(client, &tangent), vec![2.0, -1.0, 1.0]);
    }

    #[test]
    fn test_compiled_function_call_inside_batch_in_parent() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let vector_type = replicated_vector_type(&mesh, 3);
        let matrix_type = ArrayType::new_static(DataType::F32, [2, 3])
            .with_sharding(Sharding::replicated(mesh.logical_mesh().clone(), 2))
            .unwrap();
        let array = |r#type: &ArrayType, values: &[f32]| {
            Array::from_host_buffer(
                &session,
                r#type.clone(),
                mesh.clone(),
                None,
                values_to_bytes::<f32>(values).as_slice(),
            )
            .unwrap()
        };
        let function: CompiledFunction<ArrayType, ArrayType> = CompiledFunction::compile(
            |_, captures, x| Ok(x * captures[0].clone()),
            vec![array(&vector_type, &[2.0, -1.0, 0.5])],
            vector_type.clone(),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();

        // Batching array leaves in their array IR parent lets the batched closure call compiled functions, both on
        // eager arrays and on the array leaves of an enclosing compilation.
        let batched = batch_in_parent(
            |x| function.call(x),
            array(&matrix_type, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
            BatchAxis::new(0),
            BatchAxis::new(0),
            BatchAxisSpecification::default(),
        )
        .unwrap();
        assert_eq!(read_first_shard::<f32>(client, &batched), vec![2.0, -2.0, 1.5, 8.0, -5.0, 3.0]);
        let outer: CompiledFunction<ArrayType, ArrayType> = compile(
            |xs| {
                batch_in_parent(
                    |x| function.call(x),
                    xs,
                    BatchAxis::new(0),
                    BatchAxis::new(1),
                    BatchAxisSpecification::default(),
                )
                .unwrap()
            },
            matrix_type.clone(),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let output =
            outer.executable().execute(&session, array(&matrix_type, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])).unwrap();
        assert_eq!(read_first_shard::<f32>(client, &output), vec![2.0, 8.0, -2.0, -5.0, 1.5, 3.0]);
    }

    #[test]
    fn test_compiled_function_call_inside_differentiate_in_parent_at() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let vector_type = replicated_vector_type(&mesh, 3);
        let array = |values: &[f32]| {
            Array::from_host_buffer(
                &session,
                vector_type.clone(),
                mesh.clone(),
                None,
                values_to_bytes::<f32>(values).as_slice(),
            )
            .unwrap()
        };
        let read = |array: &Array| read_first_shard::<f32>(client, array);
        let dimensions = DotDimensionNumbers::new(vec![0], vec![0], vec![], vec![]);
        let function: CompiledFunction<ArrayType, ArrayType> = CompiledFunction::compile(
            |_, captures, x| Ok(x * captures[0].clone()),
            vec![array(&[2.0, -1.0, 0.5])],
            vector_type.clone(),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();

        // Differentiating array leaves in their array IR parent lets the differentiated closures call compiled
        // functions, and every derivative result keeps arrays at its boundary. `f(x) = x * c` has the Jacobian
        // `diag(c)`, and `x ↦ f(x) · x` has the gradient `2 * c * x`.
        let (output, tangent) = differentiate_in_parent_at(array(&[1.0, 2.0, 3.0]))
            .jvp(array(&[1.0, 1.0, 2.0]), |x| function.call(x))
            .unwrap();
        assert_eq!((read(&output), read(&tangent)), (vec![2.0, -2.0, 1.5], vec![2.0, -1.0, 1.0]));
        let (_, pushforward) =
            differentiate_in_parent_at(array(&[1.0, 2.0, 3.0])).linearize(|x| function.call(x)).unwrap();
        assert_eq!(read(&pushforward.apply(array(&[1.0, 1.0, 2.0])).unwrap()), vec![2.0, -1.0, 1.0]);
        let (_, pullback) = differentiate_in_parent_at(array(&[1.0, 2.0, 3.0])).vjp(|x| function.call(x)).unwrap();
        assert_eq!(read(&pullback.apply_materialized(array(&[1.0, 1.0, 2.0])).unwrap()), vec![2.0, -1.0, 1.0]);
        let MaybeZero::Value(cotangent) = pullback.apply(array(&[1.0, 1.0, 2.0])).unwrap() else {
            panic!("the cotangent of a connected input should not be a structural zero");
        };
        assert_eq!(read(&cotangent), vec![2.0, -1.0, 1.0]);

        // Derivative results apply in descendant contexts too, such as a batching level over their own context.
        let matrix_type = ArrayType::new_static(DataType::F32, [2, 3])
            .with_sharding(Sharding::replicated(mesh.logical_mesh().clone(), 2))
            .unwrap();
        let matrix = |values: &[f32]| {
            Array::from_host_buffer(
                &session,
                matrix_type.clone(),
                mesh.clone(),
                None,
                values_to_bytes::<f32>(values).as_slice(),
            )
            .unwrap()
        };
        let tangents = batch_in_parent(
            |tangent| pushforward.apply_in_context(&tangent.domain().parent().clone(), tangent),
            matrix(&[1.0, 1.0, 2.0, 2.0, 2.0, 2.0]),
            BatchAxis::new(0),
            BatchAxis::new(0),
            BatchAxisSpecification::default(),
        )
        .unwrap();
        assert_eq!(read(&tangents), vec![2.0, -1.0, 1.0, 4.0, -2.0, 1.0]);
        let cotangents = batch_in_parent(
            |cotangent| pullback.apply_materialized_in_context(&cotangent.domain().parent().clone(), cotangent),
            matrix(&[1.0, 1.0, 2.0, 2.0, 2.0, 2.0]),
            BatchAxis::new(0),
            BatchAxis::new(0),
            BatchAxisSpecification::default(),
        )
        .unwrap();
        assert_eq!(read(&cotangents), vec![2.0, -1.0, 1.0, 4.0, -2.0, 1.0]);
        let gradient = differentiate_in_parent_at(array(&[1.0, 2.0, 3.0]))
            .gradient(|x| function.call(x.clone())?.dot(&x, &dimensions))
            .unwrap();
        assert_eq!(read(&gradient), vec![4.0, -4.0, 3.0]);
        let jacobian =
            differentiate_in_parent_at(array(&[1.0, 2.0, 3.0])).jacobian_forward(|x| function.call(x)).unwrap();
        assert_eq!(read(&jacobian.values()[0]), vec![2.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.5]);

        // The same entry point serves the array leaves of an enclosing compilation.
        let outer: CompiledFunction<ArrayType, (ArrayType, ArrayType)> = compile(
            |x| {
                let jacobian = differentiate_in_parent_at(x.clone()).jacobian_reverse(|x| function.call(x)).unwrap();
                let hessian =
                    differentiate_in_parent_at(x).hessian(|x| function.call(x.clone())?.dot(&x, &dimensions)).unwrap();
                (jacobian.into_values().remove(0), hessian.into_values().remove(0))
            },
            vector_type.clone(),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let (jacobian, hessian) = outer.executable().execute(&session, array(&[1.0, 2.0, 3.0])).unwrap();
        assert_eq!(read(&jacobian), vec![2.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.5]);
        assert_eq!(read(&hessian), vec![4.0, 0.0, 0.0, 0.0, -2.0, 0.0, 0.0, 0.0, 1.0]);
    }

    #[test]
    fn test_compiled_function_call_in_context() {
        // `call_in_context` calls the function like `call` in an explicit context, which also serves a function
        // without inputs, whose `call` has no input from which to recover a context.
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let vector_type = replicated_vector_type(&mesh, 3);
        let function: CompiledFunction<ArrayType, ArrayType> =
            compile(|x| x.clone() + x, vector_type.clone(), &session, CompilationOptions::new(mesh.clone())).unwrap();
        let input = Array::from_host_buffer(
            &session,
            vector_type.clone(),
            mesh.clone(),
            None,
            values_to_bytes(&[1f32, 2., 3.]),
        )
        .unwrap();
        assert_eq!(
            read_first_shard::<f32>(client, &function.call_in_context(&session, input.clone()).unwrap()),
            vec![2., 4., 6.],
        );
        let caller: CompiledFunction<ArrayType, ArrayType> = compile(
            |x: ArrayCompilationTracer| {
                let context = x.domain();
                function.call_in_context(context.parent(), x).unwrap()
            },
            vector_type,
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        assert_eq!(
            caller.source_program().program().to_string(),
            indoc! {"
                lambda %0:f32[3][sharding={mesh<['x'=1:auto]>, [{}]}] .
                let %1:f32[3][sharding={mesh<['x'=1:auto]>, [{}]}] = call %0 [
                    callee={
                        lambda %0:f32[3][sharding={mesh<['x'=1:auto]>, [{}]}] .
                        let %1:f32[3][sharding={mesh<['x'=1:auto]>, [{}]}] = add %0 %0
                        in (%1)
                    },
                ]
                in (%1)"},
        );
        assert_eq!(
            read_first_shard::<f32>(client, &caller.executable().execute(&session, input).unwrap()),
            vec![2., 4., 6.],
        );

        // A function without inputs is called in the session context and returns its capture.
        let capture =
            Array::from_host_buffer(&session, ArrayType::scalar(DataType::F32), mesh.clone(), None, 7f32.to_ne_bytes())
                .unwrap();
        let constant = CompiledFunction::<(), ArrayType>::compile(
            |_, mut captures, ()| Ok(captures.remove(0)),
            vec![capture],
            (),
            &session,
            CompilationOptions::new(mesh),
        )
        .unwrap();
        assert_eq!(read_first_shard::<f32>(client, &constant.call_in_context(&session, ()).unwrap()), vec![7.0]);
    }

    #[test]
    fn test_compiled_function_jvp() {
        // For `f = |x| x.sin()`, the JVP stages one fused `call`, and executing it at `(primal, tangent)` returns
        // `(sin(primal), cos(primal) * tangent)` up to the rounding of the backend.
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();

        let sharding = Sharding::replicated(mesh.logical_mesh().clone(), 0);
        let input_type = ArrayType::new(DataType::F32, Shape::new(Vec::new())).with_sharding(sharding).unwrap();

        let inner: CompiledFunction<ArrayType, ArrayType> =
            compile(|x| x.sin().unwrap(), input_type.clone(), &session, CompilationOptions::new(mesh.clone())).unwrap();
        let jvp_compiled: CompiledFunction<(ArrayType, ArrayType), (ArrayType, ArrayType)> =
            inner.jvp(&session).unwrap();
        assert_eq!(
            jvp_compiled.source_program().program().to_string(),
            indoc! {"
                lambda %0:f32[][sharding={mesh<['x'=1:auto]>, []}], %1:f32[][sharding={mesh<['x'=1:auto]>, []}] .
                let %2:f32[][sharding={mesh<['x'=1:auto]>, []}], %3:f32[][sharding={mesh<['x'=1:auto]>, []}] = \
                        call [derived_input_shardings=[_, _]] %0 %1 [
                    callee={
                        lambda %0:f32[][sharding={mesh<['x'=1:auto]>, []}], %1:f32[][sharding={mesh<['x'=1:auto]>, []}] .
                        let %2:f32[][sharding={mesh<['x'=1:auto]>, []}] = sin %0
                            %3:f32[][sharding={mesh<['x'=1:auto]>, []}] = cos %0
                            %4:f32[][sharding={mesh<['x'=1:auto]>, []}] = mul %3 %1
                        in (%2, %4)
                    },
                ]
                in (%2, %3)"},
        );

        for &(primal, tangent) in &[(0.0f32, 1.0f32), (0.25, 2.0), (0.5, -0.5), (1.0, 0.7)] {
            let primal_array = Array::from_host_buffer(
                &session,
                input_type.clone(),
                mesh.clone(),
                None,
                values_to_bytes::<f32>([primal].as_slice()).as_slice(),
            )
            .unwrap();
            let tangent_array = Array::from_host_buffer(
                &session,
                input_type.clone(),
                mesh.clone(),
                None,
                values_to_bytes::<f32>([tangent].as_slice()).as_slice(),
            )
            .unwrap();
            let (primal_output, tangent_output) =
                jvp_compiled.executable().execute(&session, (primal_array, tangent_array)).unwrap();
            let primal_observed = read_first_shard::<f32>(client, &primal_output)[0];
            let tangent_observed = read_first_shard::<f32>(client, &tangent_output)[0];
            assert!((primal_observed - primal.sin()).abs() < 1e-5, "primal output at {primal}: {primal_observed}");
            assert!(
                (tangent_observed - primal.cos() * tangent).abs() < 1e-5,
                "tangent output at ({primal}, {tangent}): {tangent_observed}",
            );
        }
    }

    #[test]
    fn test_compiled_function_jvp_preserves_captures() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();

        let sharding = Sharding::replicated(mesh.logical_mesh().clone(), 0);
        let input_type = ArrayType::new(DataType::F32, Shape::new(Vec::new())).with_sharding(sharding).unwrap();
        let bias = Array::from_host_buffer(
            &session,
            input_type.clone(),
            mesh.clone(),
            None,
            values_to_bytes::<f32>(&[2.0]).as_slice(),
        )
        .unwrap();
        let inner: CompiledFunction<ArrayType, ArrayType> = CompiledFunction::compile(
            |_, captures, x| Ok(x + captures[0].clone()),
            vec![bias],
            input_type.clone(),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let jvp_compiled: CompiledFunction<(ArrayType, ArrayType), (ArrayType, ArrayType)> =
            inner.jvp(&session).unwrap();

        // The derived function calls the function, so it imports its capture, which it holds as a session constant
        // rather than as a runtime capture because its type records nothing beyond replication.
        assert_eq!(captured_arrays(&jvp_compiled), (0, 1));

        let primal = Array::from_host_buffer(
            &session,
            input_type.clone(),
            mesh.clone(),
            None,
            values_to_bytes::<f32>(&[3.0]).as_slice(),
        )
        .unwrap();
        let tangent = Array::from_host_buffer(
            &session,
            input_type,
            mesh.clone(),
            None,
            values_to_bytes::<f32>(&[4.0]).as_slice(),
        )
        .unwrap();
        let (primal_output, tangent_output) = jvp_compiled.executable().execute(&session, (primal, tangent)).unwrap();

        assert_eq!(read_first_shard::<f32>(client, &primal_output), vec![5.0]);
        assert_eq!(read_first_shard::<f32>(client, &tangent_output), vec![4.0]);
    }

    #[test]
    fn test_compiled_function_jvp_shares_backend_compilation_across_calls() {
        // For `f = |x| x * x`, repeated `f.jvp(&session)` calls with one session derive the JVP again but share one
        // backend compilation, and the shared executable computes the JVP of the runtime primals and tangents.
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();

        let sharding = Sharding::replicated(mesh.logical_mesh().clone(), 0);
        let input_type = ArrayType::new(DataType::F32, Shape::new(Vec::new())).with_sharding(sharding).unwrap();
        let compiled: CompiledFunction<ArrayType, ArrayType> =
            compile(|x| x.clone() * x, input_type.clone(), &session, CompilationOptions::new(mesh.clone())).unwrap();

        let first: CompiledFunction<(ArrayType, ArrayType), (ArrayType, ArrayType)> = compiled.jvp(&session).unwrap();
        let statistics = session.compilation_cache().statistics();
        let second = compiled.jvp(&session).unwrap();

        assert!(std::ptr::eq(first.function.program(), second.function.program()));
        assert_eq!(session.compilation_cache().statistics().compilations, statistics.compilations);

        // The JVP computes `(x * x, 2 * x * t)` for runtime `(x, t)` supplied per call.
        let primal = Array::from_host_buffer(
            &session,
            input_type.clone(),
            mesh.clone(),
            None,
            values_to_bytes::<f32>(&[3.0]).as_slice(),
        )
        .unwrap();
        let tangent =
            Array::from_host_buffer(&session, input_type, mesh, None, values_to_bytes::<f32>(&[4.0]).as_slice())
                .unwrap();
        let (primal_output, tangent_output) = second.executable().execute(&session, (primal, tangent)).unwrap();
        assert_eq!(read_first_shard::<f32>(client, &primal_output), vec![9.0]);
        assert_eq!(read_first_shard::<f32>(client, &tangent_output), vec![24.0]);
    }

    #[test]
    fn test_compiled_function_jvp_executes_zero_space_boundaries() {
        // The tangent of a boolean is a bufferless zero array, which the JVP returns and another compiled function
        // accepts without a buffer.
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();

        let sharding = Sharding::replicated(mesh.logical_mesh().clone(), 0);
        let primal_type = ArrayType::new(DataType::Boolean, Shape::new(Vec::new())).with_sharding(sharding).unwrap();
        let tangent_type = primal_type.tangent().unwrap();
        let primal: CompiledFunction<ArrayType, ArrayType> =
            compile(|value| value, primal_type.clone(), &session, CompilationOptions::new(mesh.clone())).unwrap();
        let jvp: CompiledFunction<(ArrayType, ArrayType), (ArrayType, ArrayType)> = primal.jvp(&session).unwrap();
        let zero_identity: CompiledFunction<ArrayType, ArrayType> =
            compile(|value| value, tangent_type.clone(), &session, CompilationOptions::new(mesh.clone())).unwrap();

        let primal_input = Array::from_host_buffer(&session, primal_type.clone(), mesh.clone(), None, [1u8]).unwrap();
        let tangent_input = Array::from_host_buffer(&session, tangent_type.clone(), mesh, None, []).unwrap();
        let (primal_output, tangent_output) =
            jvp.executable().execute(&session, (primal_input, tangent_input)).unwrap();

        assert_eq!(primal_output.r#type().as_ref(), &primal_type);
        assert_eq!(tangent_output.r#type().as_ref(), &tangent_type);
        assert!(tangent_output.addressable_shards().next().unwrap().buffer().is_none());

        let chained_tangent = zero_identity.executable().execute(&session, tangent_output).unwrap();
        assert_eq!(chained_tangent.r#type().as_ref(), &tangent_type);
        assert!(chained_tangent.addressable_shards().next().unwrap().buffer().is_none());
    }

    #[test]
    fn test_compiled_function_jvp_keeps_replicated_output_override() {
        let client = cpu_client(2);
        let mesh = two_device_mesh(client, MeshAxisType::Auto);
        let session = Session::builder().client(client).build().unwrap();
        let sharded = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let replicated = Sharding::replicated(mesh.logical_mesh().clone(), 1);
        let vector_type = ArrayType::new_static(DataType::F32, [4]);
        let primals = Array::from_host_buffer(
            &session,
            vector_type.clone(),
            mesh.clone(),
            None,
            values_to_bytes(&[1f32, 2., 3., 4.]),
        )
        .unwrap();
        let tangents = Array::from_host_buffer(
            &session,
            vector_type.clone(),
            mesh.clone(),
            None,
            values_to_bytes(&[5f32, 6., 7., 8.]),
        )
        .unwrap();

        // The function splits its value along `x` but requests a replicated output, which stages nothing in its body.
        // The call in the JVP trace carries that override, so the primal and tangent outputs of the JVP are replicated,
        // whether it is executed directly or called inside another compiled function.
        let target = Placement::new(mesh.clone(), sharded).unwrap();
        let function: CompiledFunction<ArrayType, ArrayType> = compile(
            move |x| x.place(&target, None).unwrap(),
            vector_type.clone(),
            &session,
            CompilationOptions::new(mesh.clone()).with_output_shardings(vec![replicated.clone()]),
        )
        .unwrap();
        let jvp: CompiledFunction<(ArrayType, ArrayType), (ArrayType, ArrayType)> = function.jvp(&session).unwrap();
        let wrapped: CompiledFunction<(ArrayType, ArrayType), (ArrayType, ArrayType)> = compile(
            |inputs| jvp.call(inputs).unwrap(),
            (vector_type.clone(), vector_type),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        for (primal_output, tangent_output) in [
            jvp.executable().execute(&session, (primals.clone(), tangents.clone())).unwrap(),
            wrapped.executable().execute(&session, (primals, tangents)).unwrap(),
        ] {
            for (output, values) in [(primal_output, [1f32, 2., 3., 4.]), (tangent_output, [5f32, 6., 7., 8.])] {
                output.block_until_ready().unwrap();
                assert_eq!(output.sharding(), &replicated);
                assert!(output.is_committed());
                assert_eq!(
                    output.shards().iter().map(|shard| shard.shape().to_string()).collect::<Vec<_>>(),
                    ["[4]", "[4]"],
                );
                assert_eq!(
                    output.shards().iter().map(|shard| shard.copy_to_host_bytes().unwrap()).collect::<Vec<_>>(),
                    [values_to_bytes(&values), values_to_bytes(&values)],
                );
            }
        }
    }

    #[test]
    fn test_compiled_function_gradient() {
        // For `f(x, y) = sum(x * y)`, the gradient stages a `call` of the function that also returns its residuals and
        // a `call` of its transpose, and returns `(y, x)`, with the tree structure and the types of the inputs.
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let vector_type = replicated_vector_type(&mesh, 3);
        let function: CompiledFunction<(ArrayType, ArrayType), ArrayType> = compile(
            |(x, y)| (x * y).reduce(&[0], ReductionKind::Sum).unwrap(),
            (vector_type.clone(), vector_type.clone()),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let gradient: CompiledFunction<(ArrayType, ArrayType), (ArrayType, ArrayType)> =
            function.gradient(&session).unwrap();
        assert_eq!(gradient.output_types(), &[vector_type.clone(), vector_type.clone()]);
        assert_eq!(
            gradient.source_program().program().to_string(),
            indoc! {"
                lambda %0:f32[3][sharding={mesh<['x'=1:auto]>, [{}]}], %1:f32[3][sharding={mesh<['x'=1:auto]>, [{}]}] .
                let %2:f32[][sharding={mesh<['x'=1:auto]>, []}] = one [type=f32[][sharding={mesh<['x'=1:auto]>, []}]]
                    %3:f32[][sharding={mesh<['x'=1:auto]>, []}], %4:f32[3][sharding={mesh<['x'=1:auto]>, [{}]}], \
                    %5:f32[3][sharding={mesh<['x'=1:auto]>, [{}]}] = call [derived_input_shardings=[_, _]] %0 %1 [
                        callee={
                            lambda %0:f32[3][sharding={mesh<['x'=1:auto]>, [{}]}], %1:f32[3][sharding={mesh<['x'=1:auto]>, [{}]}] .
                            let %2:f32[3][sharding={mesh<['x'=1:auto]>, [{}]}] = mul %0 %1
                                %3:f32[][sharding={mesh<['x'=1:auto]>, []}] = reduce [kind=sum, axes=[0]] %2
                            in (%3, %1, %0)
                        },
                    ]
                    %6:f32[3][sharding={mesh<['x'=1:auto]>, [{}]}], %7:f32[3][sharding={mesh<['x'=1:auto]>, [{}]}] = \
                        call [derived_input_shardings=[_, _, _]] %2 %4 %5 [
                        callee={
                            lambda %0:f32[][sharding={mesh<['x'=1:auto]>, []}], %1:f32[3][sharding={mesh<['x'=1:auto]>, [{}]}], %2:f32[3][sharding={mesh<['x'=1:auto]>, [{}]}] .
                            let %3:f32[3][sharding={mesh<['x'=1:auto]>, [{}]}] = \
                                    broadcast [output_type=f32[3][sharding={mesh<['x'=1:auto]>, [{}]}], output_axes=[]] %0
                                %4:f32[3][sharding={mesh<['x'=1:auto]>, [{}]}] = mul %1 %3
                                %5:f32[3][sharding={mesh<['x'=1:auto]>, [{}]}] = mul %2 %3
                            in (%4, %5)
                        },
                    ]
                in (%6, %7)"},
        );
        let array = |values: &[f32]| {
            Array::from_host_buffer(&session, vector_type.clone(), mesh.clone(), None, values_to_bytes(values)).unwrap()
        };
        let (x_gradient, y_gradient) =
            gradient.executable().execute(&session, (array(&[1.0, 2.0, 3.0]), array(&[4.0, 5.0, 6.0]))).unwrap();
        assert_eq!(read_first_shard::<f32>(client, &x_gradient), vec![4.0, 5.0, 6.0]);
        assert_eq!(read_first_shard::<f32>(client, &y_gradient), vec![1.0, 2.0, 3.0]);
    }

    #[test]
    fn test_compiled_function_gradient_materializes_disconnected_symbolic_input() {
        // The gradient for an input that the output does not depend on is a materialized zero of its type, whose
        // dynamic extent the gradient reads from that input.
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let extent = DimensionVariable::new("extent", DimensionBounds::new(1, Some(5)).unwrap());
        let dynamic_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(extent)]))
            .with_sharding(Sharding::replicated(mesh.logical_mesh().clone(), 1))
            .unwrap();
        let scalar_type = replicated_scalar_type(&mesh, DataType::F32);
        let compiled: CompiledFunction<(ArrayType, ArrayType), ArrayType> = compile(
            |(_, live)| live,
            (dynamic_type, scalar_type.clone()),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let gradient: CompiledFunction<(ArrayType, ArrayType), (ArrayType, ArrayType)> =
            compiled.gradient(&session).unwrap();
        let dynamic = "f32[extent][sharding={mesh<['x'=1:auto]>, [{}]}]";
        let scalar = "f32[][sharding={mesh<['x'=1:auto]>, []}]";
        assert_eq!(
            gradient.source_program().program().to_string(),
            formatdoc! {"
                lambda %0:{dynamic}, %1:{scalar} .
                let %2:dimension<extent ∈ [1, 5)> = dimension_size [axis=0] %0
                    %3:{dynamic} = \
                        zero [type={dynamic}] %2
                    %4:{scalar} = one [type={scalar}]
                    %5:{scalar} = call [derived_input_shardings=[_]] %4 [
                        callee={{
                            lambda %0:{scalar} .
                            in (%0)
                        }},
                    ]
                in (%3, %5)"},
        );
        let concrete_type = ArrayType::new(DataType::F32, Shape::new(vec![3.into()]))
            .with_sharding(Sharding::replicated(mesh.logical_mesh().clone(), 1))
            .unwrap();
        let disconnected = Array::from_host_buffer(
            &session,
            concrete_type,
            mesh.clone(),
            None,
            values_to_bytes::<f32>(&[2.0, 3.0, 4.0]).as_slice(),
        )
        .unwrap();
        let live =
            Array::from_host_buffer(&session, scalar_type, mesh, None, values_to_bytes::<f32>(&[7.0]).as_slice())
                .unwrap();
        let (zero, one) = gradient.executable().execute(&session, (disconnected, live)).unwrap();
        assert_eq!(read_first_shard::<f32>(client, &zero), vec![0.0; 3]);
        assert_eq!(read_first_shard::<f32>(client, &one), vec![1.0]);
    }

    #[test]
    fn test_compiled_function_gradient_materializes_disconnected_condition_input() {
        // A `condition` that passes an input through unread leaves its gradient disconnected, so the gradient is a
        // materialized zero of the input type, and the gradient of the live input follows the selected branch.
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let extent = DimensionVariable::new("extent", DimensionBounds::new(1, Some(5)).unwrap());
        let dynamic_type = ArrayType::new(DataType::F32, Shape::new(vec![extent.into()]))
            .with_sharding(Sharding::replicated(mesh.logical_mesh().clone(), 1))
            .unwrap();
        let scalar_type = replicated_scalar_type(&mesh, DataType::F32);
        let compiled: CompiledFunction<(ArrayType, ArrayType), ArrayType> = compile(
            |(dead, live)| {
                let predicate = live.compare(&(-live.clone()), ComparisonDirection::GreaterThan).unwrap();
                predicate
                    .condition(|(_, live)| Ok(live.clone() * live), |(_, live)| Ok(live), (dead, live))
                    .unwrap()
            },
            (dynamic_type, scalar_type.clone()),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let gradient: CompiledFunction<(ArrayType, ArrayType), (ArrayType, ArrayType)> =
            compiled.gradient(&session).unwrap();
        let dynamic = "f32[extent][sharding={mesh<['x'=1:auto]>, [{}]}]";
        let scalar = "f32[][sharding={mesh<['x'=1:auto]>, []}]";
        let predicate = "bool[][sharding={mesh<['x'=1:auto]>, []}]";
        assert_eq!(
            gradient.source_program().program().to_string(),
            formatdoc! {"
                lambda %0:{dynamic}, %1:{scalar} .
                let %2:dimension<extent ∈ [1, 5)> = dimension_size [axis=0] %0
                    %3:{dynamic} = \
                        zero [type={dynamic}] %2
                    %4:{scalar} = one [type={scalar}]
                    %5:{scalar}, %6:{predicate}, %7:{scalar} = \
                        call [derived_input_shardings=[_, _]] %0 %1 [
                        callee={{
                            lambda %0:{dynamic}, %1:{scalar} .
                            let %2:{scalar} = neg %1
                                %3:{predicate} = compare [direction=GreaterThan] %1 %2
                                %4:{scalar}, %5:{scalar} = \
                                    condition %3 %0 %1 [
                                    true={{
                                        lambda %0:{dynamic}, %1:{scalar} .
                                        let %2:{scalar} = mul %1 %1
                                        in (%2, %1)
                                    }},
                                    false={{
                                        lambda %0:{dynamic}, %1:{scalar} .
                                        let %2:{scalar} = \
                                                zero [type={scalar}]
                                        in (%1, %2)
                                    }},
                                ]
                            in (%4, %3, %5)
                        }},
                    ]
                    %8:{scalar} = call [derived_input_shardings=[_, _, _]] %4 %6 %7 [
                        callee={{
                            lambda %0:{scalar}, %1:{predicate}, %2:{scalar} .
                            let %3:{scalar} = condition %1 %0 %2 [
                                true={{
                                    lambda %0:{scalar}, %1:{scalar} .
                                    let %2:{scalar} = mul %1 %0
                                        %3:{scalar} = mul %1 %0
                                        %4:{scalar} = add %2 %3
                                    in (%4)
                                }},
                                false={{
                                    lambda %0:{scalar}, %1:{scalar} .
                                    in (%0)
                                }},
                            ]
                            in (%3)
                        }},
                    ]
                in (%3, %8)"},
        );
        let concrete_type = replicated_vector_type(&mesh, 3);
        let dead = Array::from_host_buffer(
            &session,
            concrete_type,
            mesh.clone(),
            None,
            values_to_bytes::<f32>(&[2.0, 3.0, 4.0]).as_slice(),
        )
        .unwrap();
        for (value, expected_derivative) in [(7.0, 14.0), (-7.0, 1.0)] {
            let live = Array::from_host_buffer(
                &session,
                scalar_type.clone(),
                mesh.clone(),
                None,
                values_to_bytes::<f32>(&[value]).as_slice(),
            )
            .unwrap();
            let (zero, derivative) = gradient.executable().execute(&session, (dead.clone(), live)).unwrap();
            assert_eq!(read_first_shard::<f32>(client, &zero), vec![0.0; 3]);
            assert_eq!(read_first_shard::<f32>(client, &derivative), vec![expected_derivative]);
        }
    }

    #[test]
    fn test_compiled_function_gradient_materializes_disconnected_scanned_input() {
        // A `scan` that never reads its stacked input leaves its gradient disconnected, so the gradient is a
        // materialized zero of the input type, and the reverse scan carries only the gradient of the carry.
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let extent = DimensionVariable::new("extent", DimensionBounds::new(1, Some(5)).unwrap());
        let scalar_type = replicated_scalar_type(&mesh, DataType::F32);
        let slice_type = scalar_type.clone();
        let stacked_type = ArrayType::new(DataType::F32, Shape::new(vec![extent.clone().into()]))
            .with_sharding(Sharding::replicated(mesh.logical_mesh().clone(), 1))
            .unwrap();
        let mut body = ProgramBuilder::<Constant, Operation>::new();
        body.add_input(ArrayType::scalar(DataType::I64).into());
        let carry = body.add_input(scalar_type.clone().into());
        body.add_input(slice_type.into());
        let doubled = body
            .add_instruction(AddOperation::<ArrayType>::new(), Vec::new(), vec![carry, carry], None)
            .unwrap()[0];
        let body = Arc::new(
            body.build::<Vec<Constant>, Vec<Constant>>(vec![doubled], vec![Placeholder; 3], vec![Placeholder])
                .unwrap(),
        );
        let compiled: CompiledFunction<(ArrayType, ArrayType), ArrayType> = compile(
            |(elements, initial)| {
                let size = DimensionSizeOperation::new(elements.r#type().as_ref(), 0).unwrap();
                let elements = elements.into_value();
                let context = elements.context().clone();
                let length = context
                    .bind(Operation::DimensionSize(size), Vec::new(), std::slice::from_ref(&elements))
                    .unwrap()
                    .remove(0);
                let inputs = vec![initial.into_value(), elements, length];
                let outputs = context
                    .bind(
                        Operation::Scan(ScanOperation::new(1, Dimension::Dynamic(extent.clone()))),
                        AttachedRegions::Callees(std::slice::from_ref(&body)),
                        &inputs,
                    )
                    .unwrap();
                ValueProjection::<ArrayType>::into_projected(outputs.into_iter().next().unwrap()).unwrap()
            },
            (stacked_type, scalar_type.clone()),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let gradient: CompiledFunction<(ArrayType, ArrayType), (ArrayType, ArrayType)> =
            compiled.gradient(&session).unwrap();
        let dynamic = "f32[extent][sharding={mesh<['x'=1:auto]>, [{}]}]";
        let scalar = "f32[][sharding={mesh<['x'=1:auto]>, []}]";
        assert_eq!(
            gradient.source_program().program().to_string(),
            formatdoc! {"
                lambda %0:{dynamic}, %1:{scalar} .
                let %2:dimension<extent ∈ [1, 5)> = dimension_size [axis=0] %0
                    %3:{dynamic} = \
                        zero [type={dynamic}] %2
                    %4:{scalar} = one [type={scalar}]
                    %5:{scalar}, %6:dimension<extent ∈ [1, 5)> = \
                        call [derived_input_shardings=[_, _]] %0 %1 [
                        callee={{
                            lambda %0:{dynamic}, %1:{scalar} .
                            let %2:dimension<extent ∈ [1, 5)> = dimension_size [axis=0] %0
                                %3:{scalar} = \
                                    scan [carry_count=1, iteration_count=extent, reverse=false] %1 %0 %2 [
                                    body={{
                                        lambda %0:i64[], %1:{scalar}, %2:{scalar} .
                                        let %3:{scalar} = add %1 %1
                                        in (%3)
                                    }},
                                ]
                            in (%3, %2)
                        }},
                    ]
                    %7:{scalar} = call [derived_input_shardings=[_, _]] %4 %6 [
                        callee={{
                            lambda %0:{scalar}, %1:dimension<extent ∈ [1, 5)> .
                            let %2:{scalar} = \
                                    scan [carry_count=1, iteration_count=extent, reverse=true] %0 %1 [
                                body={{
                                    lambda %0:i64[], %1:{scalar} .
                                    let %2:{scalar} = add %1 %1
                                    in (%2)
                                }},
                            ]
                            in (%2)
                        }},
                    ]
                in (%3, %7)"},
        );
        let concrete_type = replicated_vector_type(&mesh, 3);
        let elements = Array::from_host_buffer(
            &session,
            concrete_type,
            mesh.clone(),
            None,
            values_to_bytes::<f32>(&[1.0, 2.0, 3.0]).as_slice(),
        )
        .unwrap();
        let initial =
            Array::from_host_buffer(&session, scalar_type, mesh, None, values_to_bytes::<f32>(&[7.0]).as_slice())
                .unwrap();
        let (zero, derivative) = gradient.executable().execute(&session, (elements, initial)).unwrap();
        assert_eq!(read_first_shard::<f32>(client, &zero), vec![0.0; 3]);
        assert_eq!(read_first_shard::<f32>(client, &derivative), vec![8.0]);
    }

    #[test]
    fn test_compiled_function_gradient_omits_dead_seeds_of_staged_compiled_functions() {
        // `inner(x, s) = (x · x, s · s)` has a dynamically shaped output that `outer(x, s) = inner(x, s).1` discards.
        // The pullback of the staged `inner` call receives a structural zero seed for `x · x`, so the transposed call
        // has no input for it and the pullback reads no `extent` for it. The only `f32[extent]` zero is the gradient
        // for `x`, which the outer boundary builds. Forward mode over the gradient and the gradient of `∂outer/∂s` both
        // differentiate through that transposed call again.
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let extent = DimensionVariable::new("extent", DimensionBounds::new(1, Some(5)).unwrap());
        let dynamic_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(extent)]))
            .with_sharding(Sharding::replicated(mesh.logical_mesh().clone(), 1))
            .unwrap();
        let scalar_type = replicated_scalar_type(&mesh, DataType::F32);
        let input_types = (dynamic_type, scalar_type.clone());
        let inner: CompiledFunction<(ArrayType, ArrayType), (ArrayType, ArrayType)> = compile(
            |(x, s)| (x.clone() * x, s.clone() * s),
            input_types.clone(),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let outer: CompiledFunction<(ArrayType, ArrayType), ArrayType> = compile(
            move |inputs| inner.call(inputs).unwrap().1,
            input_types.clone(),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let gradient: CompiledFunction<(ArrayType, ArrayType), (ArrayType, ArrayType)> =
            outer.gradient(&session).unwrap();
        let dynamic = "f32[extent][sharding={mesh<['x'=1:auto]>, [{}]}]";
        let scalar = "f32[][sharding={mesh<['x'=1:auto]>, []}]";
        assert_eq!(
            gradient.source_program().program().to_string(),
            formatdoc! {"
                lambda %0:{dynamic}, %1:{scalar} .
                let %2:dimension<extent ∈ [1, 5)> = dimension_size [axis=0] %0
                    %3:{dynamic} = \
                        zero [type={dynamic}] %2
                    %4:{scalar} = one [type={scalar}]
                    %5:{scalar}, %6:{dynamic}, %7:{scalar} = \
                        call [derived_input_shardings=[_, _]] %0 %1 [
                        callee={{
                            lambda %0:{dynamic}, %1:{scalar} .
                            let %2:{dynamic}, %3:{scalar}, %4:{dynamic}, %5:{scalar} = \
                                    call [derived_input_shardings=[_, _]] %0 %1 [
                                callee={{
                                    lambda %0:{dynamic}, %1:{scalar} .
                                    let %2:{dynamic} = mul %0 %0
                                        %3:{scalar} = mul %1 %1
                                    in (%2, %3, %0, %1)
                                }},
                            ]
                            in (%3, %4, %5)
                        }},
                    ]
                    %8:{scalar} = call [derived_input_shardings=[_, _, _]] %4 %6 %7 [
                        callee={{
                            lambda %0:{scalar}, %1:{dynamic}, %2:{scalar} .
                            let %3:{scalar} = \
                                    call [derived_input_shardings=[_, _, _]] %0 %1 %2 [
                                callee={{
                                    lambda %0:{scalar}, %1:{dynamic}, %2:{scalar} .
                                    let %3:{scalar} = mul %2 %0
                                        %4:{scalar} = mul %2 %0
                                        %5:{scalar} = add %3 %4
                                    in (%5)
                                }},
                            ]
                            in (%3)
                        }},
                    ]
                in (%3, %8)"},
        );

        let concrete_type = replicated_vector_type(&mesh, 3);
        let array = |r#type: &ArrayType, values: &[f32]| {
            Array::from_host_buffer(
                &session,
                r#type.clone(),
                mesh.clone(),
                None,
                values_to_bytes::<f32>(values).as_slice(),
            )
            .unwrap()
        };
        let x = array(&concrete_type, &[2.0, 3.0, 4.0]);
        let s = array(&scalar_type, &[3.0]);
        let (x_gradient, s_gradient) = gradient.executable().execute(&session, (x.clone(), s.clone())).unwrap();
        assert_eq!(read_first_shard::<f32>(client, &x_gradient), vec![0.0; 3]);
        assert_eq!(read_first_shard::<f32>(client, &s_gradient), vec![6.0]);

        // Under forward over reverse mode, the tangent of the gradient `(0, 2s)` along `(ẋ, ṡ)` is `(0, 2ṡ)`.
        let forward_over_reverse = gradient.jvp(&session).unwrap();
        let ((x_gradient, s_gradient), (x_gradient_tangent, s_gradient_tangent)) = forward_over_reverse
            .executable()
            .execute(
                &session,
                ((x.clone(), s.clone()), (array(&concrete_type, &[1.0, 1.0, 1.0]), array(&scalar_type, &[1.0]))),
            )
            .unwrap();
        assert_eq!(read_first_shard::<f32>(client, &x_gradient), vec![0.0; 3]);
        assert_eq!(read_first_shard::<f32>(client, &s_gradient), vec![6.0]);
        assert_eq!(read_first_shard::<f32>(client, &x_gradient_tangent), vec![0.0; 3]);
        assert_eq!(read_first_shard::<f32>(client, &s_gradient_tangent), vec![2.0]);

        // Under reverse over reverse mode, the gradient of `∂outer/∂s = 2s` is `(0, 2)`.
        let s_derivative: CompiledFunction<(ArrayType, ArrayType), ArrayType> = compile(
            move |inputs| gradient.call(inputs).unwrap().1,
            input_types,
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let reverse_over_reverse = s_derivative.gradient(&session).unwrap();
        let (x_second, s_second) = reverse_over_reverse.executable().execute(&session, (x, s)).unwrap();
        assert_eq!(read_first_shard::<f32>(client, &x_second), vec![0.0; 3]);
        assert_eq!(read_first_shard::<f32>(client, &s_second), vec![2.0]);
    }

    #[test]
    fn test_compiled_function_gradient_preserves_captures() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();

        let sharding = Sharding::replicated(mesh.logical_mesh().clone(), 0);
        let input_type = ArrayType::new(DataType::F32, Shape::new(Vec::new())).with_sharding(sharding).unwrap();
        let scale = Array::from_host_buffer(
            &session,
            input_type.clone(),
            mesh.clone(),
            None,
            values_to_bytes::<f32>(&[2.0]).as_slice(),
        )
        .unwrap();
        let inner: CompiledFunction<ArrayType, ArrayType> = CompiledFunction::compile(
            |_, captures, x| Ok(x * captures[0].clone()),
            vec![scale],
            input_type.clone(),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let gradient: CompiledFunction<ArrayType, ArrayType> = inner.gradient(&session).unwrap();

        // The derived function calls the function, so it imports its capture, which it holds as a session constant
        // rather than as a runtime capture because its type records nothing beyond replication.
        assert_eq!(captured_arrays(&gradient), (0, 1));

        let input =
            Array::from_host_buffer(&session, input_type, mesh, None, values_to_bytes::<f32>(&[3.0]).as_slice())
                .unwrap();
        let output = gradient.executable().execute(&session, input).unwrap();

        assert_eq!(read_first_shard::<f32>(client, &output), vec![2.0]);
    }

    #[test]
    fn test_compiled_function_gradient_shares_backend_compilation_across_calls() {
        // For `f = |x| x * x`, repeated `f.gradient(&session)` calls with one session derive the gradient again but
        // share one backend compilation, while different runtime inputs to one derived function must still produce
        // their own correct gradients, which depend on those inputs.
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();

        let sharding = Sharding::replicated(mesh.logical_mesh().clone(), 0);
        let input_type = ArrayType::new(DataType::F32, Shape::new(Vec::new())).with_sharding(sharding).unwrap();
        let compiled: CompiledFunction<ArrayType, ArrayType> =
            compile(|x| x.clone() * x, input_type.clone(), &session, CompilationOptions::new(mesh.clone())).unwrap();

        let first: CompiledFunction<ArrayType, ArrayType> = compiled.gradient(&session).unwrap();
        let statistics = session.compilation_cache().statistics();
        let second = compiled.gradient(&session).unwrap();

        // The second call finds the program of the first one in the shared compilation cache.
        assert!(std::ptr::eq(first.function.program(), second.function.program()));
        assert_eq!(session.compilation_cache().statistics().compilations, statistics.compilations);

        // The derived function keeps residuals as runtime values. Different primals through one executable produce
        // different, correct gradients, which depend on those primals (i.e., `d(x*x)/dx = 2x`).
        for point in [3.0f32, -5.0f32] {
            let input = Array::from_host_buffer(
                &session,
                input_type.clone(),
                mesh.clone(),
                None,
                values_to_bytes::<f32>([point].as_slice()).as_slice(),
            )
            .unwrap();
            let output = second.executable().execute(&session, input).unwrap();
            assert_eq!(read_first_shard::<f32>(client, &output), vec![2.0 * point]);
        }

        // Another session has its own compilation cache, so it compiles its own program.
        let other_session = Session::builder().client(client).build().unwrap();
        let third = compiled.gradient(&other_session).unwrap();
        assert!(!std::ptr::eq(first.function.program(), third.function.program()));
    }

    #[test]
    fn test_compiled_function_gradient_rejects_non_scalar_output() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let input_type = replicated_vector_type(&mesh, 2);
        let compiled: CompiledFunction<ArrayType, ArrayType> =
            compile(|input| input.sin().unwrap(), input_type, &session, CompilationOptions::new(mesh)).unwrap();
        let expected = DifferentiationError::NonScalarGradientOutput {
            output_type: "f32[2][sharding={mesh<['x'=1:auto]>, [{}]}]".to_string(),
        };
        assert!(matches!(
            compiled.gradient(&session),
            Err(Error::Core(core_error)) if matches!(
                core_error.as_ref(),
                CoreError::Program(error) if error.downcast_custom::<DifferentiationError>() == Some(&expected),
            ),
        ));
    }

    #[test]
    fn test_compiled_function_gradient_keeps_sharding_overrides() {
        let client = cpu_client(2);
        let mesh = two_device_mesh(client, MeshAxisType::Auto);
        let session = Session::builder().client(client).build().unwrap();
        let sharded = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let vector_type = ArrayType::new_static(DataType::F32, [4]);
        let input = Array::from_host_buffer(
            &session,
            vector_type.clone(),
            mesh.clone(),
            None,
            values_to_bytes(&[1f32, 2., 3., 4.]),
        )
        .unwrap();

        // The function requests an input split along `x` and a replicated output, neither of which its body shows, as
        // types record no placement over auto mesh axes. The call in the gradient trace carries those overrides, and
        // transposing it places the gradient as the input override, as JAX places the gradient of a `jit` function
        // with `in_shardings`, whether the gradient is executed directly or called inside another compiled function.
        let function: CompiledFunction<ArrayType, ArrayType> = compile(
            |x| (x.clone() * x).reduce(&[0], ReductionKind::Sum).unwrap(),
            vector_type.clone(),
            &session,
            CompilationOptions::new(mesh.clone())
                .with_input_shardings(vec![sharded.clone()])
                .with_output_shardings(vec![Sharding::replicated(mesh.logical_mesh().clone(), 0)]),
        )
        .unwrap();
        let gradient = function.gradient(&session).unwrap();
        let wrapped: CompiledFunction<ArrayType, ArrayType> =
            compile(|x| gradient.call(x).unwrap(), vector_type, &session, CompilationOptions::new(mesh.clone()))
                .unwrap();
        for output in [
            gradient.executable().execute(&session, input.clone()).unwrap(),
            wrapped.executable().execute(&session, input).unwrap(),
        ] {
            output.block_until_ready().unwrap();
            assert_eq!(output.sharding(), &sharded);
            assert!(output.is_committed());
            assert_eq!(
                output.shards().iter().map(|shard| shard.shape().to_string()).collect::<Vec<_>>(),
                ["[2]", "[2]"],
            );
            assert_eq!(
                output.shards().iter().map(|shard| shard.copy_to_host_bytes().unwrap()).collect::<Vec<_>>(),
                [values_to_bytes(&[2f32, 4.]), values_to_bytes(&[6f32, 8.])],
            );
        }
    }

    #[test]
    fn test_compiled_function_gradient_leaves_split_residuals_of_calls_where_they_are() {
        // The residual `cos(x)` of `sum(sin(place(x, split)))` stays split over the auto mesh axis in the gradient of
        // the function and in the gradient of a caller of the function. The calls that differentiation derives from a
        // call place the inputs of the original call at its boundary (here, the replicated placement of the input
        // without a sharding) and leave every residual where it is, because their declared input types are only traced
        // types, which do not record splits over auto mesh axes.
        let client = cpu_client(2);
        let mesh = two_device_mesh(client, MeshAxisType::Auto);
        let session = Session::builder().client(client).build().unwrap();
        let split = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let placement = Placement::new(mesh.clone(), split.clone()).unwrap();
        let vector_type = ArrayType::new_static(DataType::F32, [4]);
        let function: CompiledFunction<ArrayType, ArrayType> = compile(
            |x: ArrayCompilationTracer| {
                x.place(&placement, None).unwrap().sin().unwrap().reduce_sum(&[0], None).unwrap()
            },
            vector_type.clone(),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let caller: CompiledFunction<ArrayType, ArrayType> = compile(
            |x| function.call(x).unwrap(),
            vector_type.clone(),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let input = Array::from_host_buffer(
            &session,
            vector_type,
            mesh.clone(),
            Some(split.clone()),
            values_to_bytes(&[0.0f32, 1.0, 2.0, 3.0]),
        )
        .unwrap();
        // The gradient of the caller constrains the input to the boundary of its call of the function as well, which
        // is replicated too. Neither gradient constrains the residual `%3` (respectively `%4`), and neither lowers the
        // primal output of the function that differentiation drops (refer to
        // `ProgramLoweringAnalysisExtension::pruned_for_lowering`).
        let direct = indoc! {r#"
            module {
              sdy.mesh @mesh = <["x"=2]>
              func.func @main(%arg0: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}) -> (tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{?}]>}) {
                %cst = stablehlo.constant dense<1.000000e+00> : tensor<f32>
                %0 = sdy.sharding_constraint %cst <@mesh, []> : tensor<f32>
                %1 = sdy.sharding_constraint %arg0 <@mesh, [{}]> : tensor<4xf32>
                %2 = sdy.sharding_constraint %1 <@mesh, [{"x"}]> : tensor<4xf32>
                %3 = stablehlo.cosine %2 : tensor<4xf32>
                %4 = stablehlo.broadcast_in_dim %0, dims = [] : (tensor<f32>) -> tensor<4xf32>
                %5 = stablehlo.multiply %3, %4 : tensor<4xf32>
                %6 = sdy.sharding_constraint %5 <@mesh, [{"x"}]> : tensor<4xf32>
                %7 = stablehlo.broadcast_in_dim %6, dims = [0] : (tensor<4xf32>) -> tensor<4xf32>
                return %7 : tensor<4xf32>
              }
            }
        "#};
        let nested = indoc! {r#"
            module {
              sdy.mesh @mesh = <["x"=2]>
              func.func @main(%arg0: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}) -> (tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{?}]>}) {
                %cst = stablehlo.constant dense<1.000000e+00> : tensor<f32>
                %0 = sdy.sharding_constraint %cst <@mesh, []> : tensor<f32>
                %1 = sdy.sharding_constraint %arg0 <@mesh, [{}]> : tensor<4xf32>
                %2 = sdy.sharding_constraint %1 <@mesh, [{}]> : tensor<4xf32>
                %3 = sdy.sharding_constraint %2 <@mesh, [{"x"}]> : tensor<4xf32>
                %4 = stablehlo.cosine %3 : tensor<4xf32>
                %5 = stablehlo.broadcast_in_dim %0, dims = [] : (tensor<f32>) -> tensor<4xf32>
                %6 = stablehlo.multiply %4, %5 : tensor<4xf32>
                %7 = sdy.sharding_constraint %6 <@mesh, [{"x"}]> : tensor<4xf32>
                %8 = stablehlo.broadcast_in_dim %7, dims = [0] : (tensor<4xf32>) -> tensor<4xf32>
                return %8 : tensor<4xf32>
              }
            }
        "#};
        for (function, expected) in [(&function, direct), (&caller, nested)] {
            let gradient = function.gradient(&session).unwrap();
            assert_eq!(gradient.function.lowered().lowered_program().stable_hlo(), expected);
            let output = gradient.executable().execute(&session, input.clone()).unwrap();
            assert_eq!(output.sharding(), &split);
            assert_eq!(
                output.copy_to_host().unwrap().elements::<f32>().unwrap(),
                [0.0f32, 1.0, 2.0, 3.0].map(f32::cos).to_vec(),
            );
        }
    }

    #[test]
    fn test_compiled_function_gradient_keeps_pjrt_compilation_option_overrides() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let input_type = replicated_scalar_type(&mesh, DataType::F32);

        // The gradient is compiled with the PJRT compilation option overrides of the function that it differentiates.
        let function: CompiledFunction<ArrayType, ArrayType> = compile(
            |x| x.clone() * x,
            input_type,
            &session,
            CompilationOptions::new(mesh)
                .with_pjrt_compilation_option_override("xla_cpu_enable_fast_math", OptionValue::BoolField(false)),
        )
        .unwrap();
        let gradient = function.gradient(&session).unwrap();
        assert_eq!(
            gradient.function.staged().options().pjrt_compilation_option_overrides().collect::<Vec<_>>(),
            vec![("xla_cpu_enable_fast_math", &OptionValue::BoolField(false))],
        );
        assert_eq!(
            gradient
                .function
                .lowered()
                .lowered_program()
                .invocation()
                .pjrt_compilation_options()
                .environment_option_overrides
                .get("xla_cpu_enable_fast_math"),
            Some(&OptionOverride { value: Some(OptionValue::BoolField(false)) }),
        );
    }

    #[test]
    fn test_compiled_function_jvp_and_gradient_of_deep_callee_chain_on_default_stack() {
        // Transforming and compiling a function whose `call` callee contains a long elementwise chain used to
        // overflow the default libtest thread stack in debug builds (around 150 chained operations aborted), because
        // linearization and transposition rebuilt programs by recursing along use-def chains. The rebuilds are driven
        // by worklists now, so deriving `jvp` and `gradient` functions across a callee chain well past that threshold
        // must succeed on a test thread with the default stack size.
        const CALLEE_OPERATIONS: usize = 600;
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();

        let sharding = Sharding::replicated(mesh.logical_mesh().clone(), 0);
        let input_type = ArrayType::new(DataType::F32, Shape::new(Vec::new())).with_sharding(sharding).unwrap();
        let callee: CompiledFunction<ArrayType, ArrayType> = compile(
            |x| {
                let mut value = x;
                for index in 0..CALLEE_OPERATIONS {
                    value = if index % 2 == 0 { value.sin().unwrap() } else { value.cos().unwrap() };
                }
                value
            },
            input_type.clone(),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let outer: CompiledFunction<ArrayType, ArrayType> = compile(
            move |x| callee.call(x).unwrap().sin().unwrap(),
            input_type.clone(),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();

        let jvp: CompiledFunction<(ArrayType, ArrayType), (ArrayType, ArrayType)> = outer.jvp(&session).unwrap();
        assert_eq!(jvp.output_types(), &[input_type.clone(), input_type.clone()]);
        let gradient: CompiledFunction<ArrayType, ArrayType> = outer.gradient(&session).unwrap();
        assert_eq!(gradient.output_types(), std::slice::from_ref(&input_type));

        // A reference chain evaluated in `f64` pins the gradient's value. Each step contributes its local derivative
        // at the value before the step, and the appended outer `sin` contributes the final `cos` factor.
        let (mut expected_value, mut expected_gradient) = (0.5f64, 1.0f64);
        for index in 0..CALLEE_OPERATIONS {
            let (next, derivative) = if index % 2 == 0 {
                (expected_value.sin(), expected_value.cos())
            } else {
                (expected_value.cos(), -expected_value.sin())
            };
            expected_value = next;
            expected_gradient *= derivative;
        }
        expected_gradient *= expected_value.cos();
        let input =
            Array::from_host_buffer(&session, input_type, mesh, None, values_to_bytes::<f32>(&[0.5]).as_slice())
                .unwrap();
        let output = gradient.executable().execute(&session, input).unwrap();
        assert!((read_first_shard::<f32>(client, &output)[0] as f64 - expected_gradient).abs() < 1e-3);
    }

    #[test]
    fn test_compiled_function_batch() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let replicated = |rank| Sharding::replicated(mesh.logical_mesh().clone(), rank);
        let vector_type = ArrayType::new_static(DataType::F32, [2]).with_sharding(replicated(1)).unwrap();
        let array = |r#type: ArrayType, values: &[f32]| {
            Array::from_host_buffer(&session, r#type, mesh.clone(), None, values_to_bytes::<f32>(values).as_slice())
                .unwrap()
        };

        // `f(x, y) = x * y + c` with a captured `c`, so the batched function also inherits a capture.
        let function: CompiledFunction<(ArrayType, ArrayType), ArrayType> = CompiledFunction::compile(
            |_, captures, (x, y)| Ok(x * y + captures[0].clone()),
            vec![array(vector_type.clone(), &[10.0, 20.0])],
            (vector_type.clone(), vector_type.clone()),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();

        // `x` is mapped along its leading axis and `y` is replicated, so the batched function takes a `[3, 2]` array
        // and a `[2]` array, and its output gains the batch axis at the requested trailing position.
        let batched = function
            .batch(
                &session,
                (BatchAxis::new(0), BatchAxis::replicated()),
                BatchAxis::new(-1),
                BatchAxisSpecification::default().with_extent(3),
            )
            .unwrap();
        assert_eq!(captured_arrays(&batched), (0, 1));
        let matrix_sharding = "{mesh<['x'=1:auto]>, [{}, {}]}";
        let vector = "f32[2][sharding={mesh<['x'=1:auto]>, [{}]}]";
        assert_eq!(
            batched.source_program().program().to_string(),
            formatdoc! {"
                lambda %0:f32[3, 2][sharding={matrix_sharding}], %1:{vector} .
                let %2:dimension<3> = const 3
                    %3:f32[3, 2][sharding={matrix_sharding}] = \
                        call [capture_count=1, derived_input_shardings=[_, _, _]] %2 %0 %1 [
                        callee={{
                            lambda %0:dimension<3>, %1:f32[3, 2][sharding={matrix_sharding}], %2:{vector} .
                            let %3:dimension<2> = constant [value=2]
                                %4:f32[3, 2][sharding={matrix_sharding}] = \
                                    broadcast [output_axes=[1], output_sharding={matrix_sharding}] %2 %0 %3
                                %5:f32[3, 2][sharding={matrix_sharding}] = mul %1 %4
                                %6:f32[2] = const session:f32[2]
                                %7:dimension<2> = constant [value=2]
                                %8:f32[3, 2][sharding={matrix_sharding}] = \
                                    broadcast [output_axes=[1], output_sharding={matrix_sharding}] %6 %0 %7
                                %9:f32[3, 2][sharding={matrix_sharding}] = add %5 %8
                            in (%9)
                        }},
                    ]
                    %4:f32[2, 3][sharding={matrix_sharding}] = transpose [permutation=[1, 0]] %3
                in (%4)"},
        );
        let matrix_type = ArrayType::new_static(DataType::F32, [3, 2]).with_sharding(replicated(2)).unwrap();
        let output = batched
            .executable()
            .execute(
                &session,
                (array(matrix_type.clone(), &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]), array(vector_type.clone(), &[1.0, -1.0])),
            )
            .unwrap();
        assert_eq!(output.shape().dimensions(), &[2, 3]);
        assert_eq!(read_first_shard::<f32>(client, &output), vec![11.0, 13.0, 15.0, 18.0, 16.0, 14.0]);

        // The batched function is ordinary staged source, so it can be differentiated in turn.
        let jvp = batched.jvp(&session).unwrap();
        let (primal, tangent) = jvp
            .executable()
            .execute(
                &session,
                (
                    (
                        array(matrix_type.clone(), &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
                        array(vector_type.clone(), &[1.0, -1.0]),
                    ),
                    (array(matrix_type, &[1.0; 6]), array(vector_type, &[0.0, 0.0])),
                ),
            )
            .unwrap();
        assert_eq!(read_first_shard::<f32>(client, &primal), vec![11.0, 13.0, 15.0, 18.0, 16.0, 14.0]);
        assert_eq!(read_first_shard::<f32>(client, &tangent), vec![1.0, 1.0, 1.0, -1.0, -1.0, -1.0]);
    }

    #[test]
    fn test_compiled_function_batch_places_batch_dimension() {
        let client = cpu_client(2);
        let mesh = two_device_mesh(client, MeshAxisType::Explicit);
        let session = Session::builder().client(client).build().unwrap();
        let vector_type = replicated_vector_type(&mesh, 3);
        let matrix_sharding = Sharding::new(
            mesh.logical_mesh().clone(),
            vec![ShardingDimension::sharded(["x"]), ShardingDimension::replicated()],
        )
        .unwrap();
        let matrix_type = ArrayType::new_static(DataType::F32, [2, 3]).with_sharding(matrix_sharding.clone()).unwrap();
        let matrix = Array::from_host_buffer(
            &session,
            matrix_type.clone(),
            mesh.clone(),
            None,
            values_to_bytes::<f32>(&[0.0, 0.5, 1.0, 1.5, 2.0, 2.5]).as_slice(),
        )
        .unwrap();
        let uncompiled = batch(
            |x| x.sin(),
            Value::Array(matrix.clone()),
            BatchAxis::new(0),
            BatchAxis::new(0),
            BatchAxisSpecification::default(),
        )
        .unwrap();
        let uncompiled = ValueProjection::<ArrayType>::into_projected(uncompiled).unwrap();

        // The requested placement splits the batch items across `x`, exactly like uncompiled batching of an input
        // whose batch dimension is sharded along `x`, whether or not the item type records a sharding, because an item
        // type without one is first refined by the placement with which the function receives it, as the batching rule
        // of a call refines it (refer to `CallOperation::boundary_input_type`), and as JAX splits the batch of
        // `jit(vmap(jit(sin), spmd_axis_name='x'))`. A replicated input or output override of the function places each
        // batch item as its replicated type does and says nothing about the batch dimension, so it changes nothing.
        let replicated = Sharding::replicated(mesh.logical_mesh().clone(), 1);
        let options = CompilationOptions::new(mesh.clone());
        let item_types = [vector_type.clone(), ArrayType::new_static(DataType::F32, [3])];
        for (item_type, options) in item_types.iter().flat_map(|item_type| {
            [
                options.clone(),
                options.clone().with_output_shardings(vec![replicated.clone()]),
                options.clone().with_input_shardings(vec![replicated.clone()]),
            ]
            .map(|options| (item_type.clone(), options))
        }) {
            let function: CompiledFunction<ArrayType, ArrayType> =
                compile(|x| x.sin().unwrap(), item_type, &session, options).unwrap();
            let batched = function
                .batch(
                    &session,
                    BatchAxis::new(0),
                    BatchAxis::new(0),
                    BatchAxisSpecification::default().with_extent(2).with_sharding(ShardingDimension::sharded(["x"])),
                )
                .unwrap();
            assert_eq!(batched.output_types(), std::slice::from_ref(&matrix_type));
            let executed = batched.executable().execute(&session, matrix.clone()).unwrap();
            assert_eq!(executed.r#type(), uncompiled.r#type());
            assert_eq!(read_sharded_f32_array(&executed), read_sharded_f32_array(&uncompiled));
        }
    }

    #[test]
    fn test_compiled_function_batch_shard_slices_after_memory_only_placement() {
        // A memory placement leaves the placement of each batch item as it is, so the batch of a function whose body
        // only moves its input to device memory is split along an explicit mesh axis as the batch axis requests, and
        // stays replicated along an auto mesh axis, which no type can record, while the input stays split.
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let values = values_to_bytes(&[0.0f32, 0.5, 1.0, 1.5, 2.0, 2.5]);
        let cases = [
            (MeshAxisType::Auto, [[0..2, 0..3], [0..2, 0..3]]),
            (MeshAxisType::Explicit, [[0..1, 0..3], [1..2, 0..3]]),
        ];
        for (axis_type, expected_slices) in cases {
            let mesh = two_device_mesh(client, axis_type);
            let function: CompiledFunction<ArrayType, ArrayType> = compile(
                |x| x.place(&Memory::Device, None).unwrap(),
                ArrayType::new_static(DataType::F32, [3]),
                &session,
                CompilationOptions::new(mesh.clone()),
            )
            .unwrap();
            let batched = function
                .batch(
                    &session,
                    BatchAxis::new(0),
                    BatchAxis::new(0),
                    BatchAxisSpecification::default().with_extent(2).with_sharding(ShardingDimension::sharded(["x"])),
                )
                .unwrap();
            let sharding = Sharding::new(
                mesh.logical_mesh().clone(),
                vec![ShardingDimension::sharded(["x"]), ShardingDimension::replicated()],
            )
            .unwrap();
            let input = Array::from_host_buffer(
                &session,
                ArrayType::new_static(DataType::F32, [2, 3]),
                mesh,
                Some(sharding),
                &values,
            )
            .unwrap();
            assert_eq!(
                input.addressable_shards().map(|shard| shard.slice()).collect::<Vec<_>>(),
                [&[0..1, 0..3][..], &[1..2, 0..3][..]],
            );

            let output = batched.executable().execute(&session, input).unwrap();
            output.block_until_ready().unwrap();
            assert_eq!(
                output.addressable_shards().map(|shard| shard.slice()).collect::<Vec<_>>(),
                expected_slices.each_ref().map(|slice| slice.as_slice()),
            );
            assert_eq!(output.copy_to_host_bytes().unwrap(), values);
        }
    }

    #[test]
    fn test_compiled_function_batch_rejects_invalid_batch_shardings() {
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let item_type = ArrayType::new_static(DataType::F32, [4]);
        let batch_type = ArrayType::new_static(DataType::F32, [2, 4]);
        let batch_axis =
            |sharding: ShardingDimension| BatchAxisSpecification::default().with_extent(2).with_sharding(sharding);
        let batched = |function: &CompiledFunction<ArrayType, ArrayType>, sharding: ShardingDimension| {
            function
                .batch(&session, BatchAxis::new(0), BatchAxis::new(0), batch_axis(sharding))
                .map(|batched| batched.input_types().to_vec())
                .map_err(|error| error.to_string())
        };

        // A batch placement that names a mesh axis that the mesh of the function does not have, or one that the
        // placement of each item already uses, is invalid whatever the item type records, so it is rejected whether the
        // function infers the boundary of its input or states it as an override, as `Sharding::batched` rejects it for
        // an item type that records a sharding.
        let mesh = two_device_mesh(client, MeshAxisType::Explicit);
        let replicated = Sharding::replicated(mesh.logical_mesh().clone(), 1);
        let split = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let options = CompilationOptions::new(mesh.clone());
        for options in [
            options.clone(),
            options.clone().with_output_shardings(vec![replicated.clone()]),
            options.clone().with_input_shardings(vec![replicated.clone()]),
        ] {
            let function: CompiledFunction<ArrayType, ArrayType> =
                compile(|x| x.place(&Memory::Device, None).unwrap(), item_type.clone(), &session, options).unwrap();
            assert_eq!(
                batched(&function, ShardingDimension::sharded(["missing"])),
                Err("unknown mesh axis name: `missing`".to_string()),
            );
            assert_eq!(
                batched(&function, ShardingDimension::sharded(["x", "x"])),
                Err("mesh axis name `x` appears more than once".to_string()),
            );
        }
        let function: CompiledFunction<ArrayType, ArrayType> = compile(
            |x| x.place(&Memory::Device, None).unwrap(),
            item_type.clone(),
            &session,
            CompilationOptions::new(mesh.clone()).with_input_shardings(vec![split.clone()]),
        )
        .unwrap();
        assert_eq!(
            batched(&function, ShardingDimension::sharded(["x"])),
            Err("mesh axis name `x` appears more than once".to_string()),
        );

        // The batching rule of a call of the function applies the same validation, so it rejects a batch that the
        // placement of each item already splits along the same axis instead of dropping the boundary of the call.
        let batch_split = Sharding::new(
            mesh.logical_mesh().clone(),
            vec![ShardingDimension::sharded(["x"]), ShardingDimension::replicated()],
        )
        .unwrap();
        let caller = StagedFunction::stage(
            |_, _, x: ArrayCompilationTracer| {
                let output = batch(
                    |x| Ok(function.call(ValueProjection::<ArrayType>::into_projected(x)?)?.into_value()),
                    x.into_value(),
                    BatchAxis::new(0),
                    BatchAxis::new(0),
                    BatchAxisSpecification::default(),
                )
                .map_err(ProgramError::from)?;
                Ok(ValueProjection::<ArrayType>::into_projected(output)?)
            },
            Vec::new(),
            batch_type.clone().with_sharding(batch_split).unwrap(),
            CompilationOptions::new(mesh.clone()),
        );
        assert_eq!(
            caller.map(|_: StagedFunction<ArrayType, ArrayType>| ()).map_err(|error| error.to_string()),
            Err("mesh axis name `x` appears more than once".to_string()),
        );

        // A placement along an auto mesh axis is valid, but no type can record it, so the item type is left as it is.
        let mesh = two_device_mesh(client, MeshAxisType::Auto);
        let function: CompiledFunction<ArrayType, ArrayType> = compile(
            |x| x.place(&Memory::Device, None).unwrap(),
            item_type.clone(),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        assert_eq!(batched(&function, ShardingDimension::sharded(["x"])), Ok(vec![batch_type]));
        assert_eq!(
            batched(&function, ShardingDimension::sharded(["missing"])),
            Err("unknown mesh axis name: `missing`".to_string()),
        );
    }

    #[test]
    fn test_compiled_function_batch_keeps_replicated_output_override() {
        let client = cpu_client(2);
        let mesh = two_device_mesh(client, MeshAxisType::Auto);
        let session = Session::builder().client(client).build().unwrap();
        let sharded = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let replicated = Sharding::replicated(mesh.logical_mesh().clone(), 2);
        let matrix = Array::from_host_buffer(
            &session,
            ArrayType::new_static(DataType::I32, [2, 2]),
            mesh.clone(),
            None,
            values_to_bytes(&[1i32, 2, 3, 4]),
        )
        .unwrap();

        // The function splits its value along `x` but requests a replicated output, which stages nothing in its body.
        // The batched call carries that override, so the batched function returns two replicas as well.
        let target = Placement::new(mesh.clone(), sharded).unwrap();
        let function: CompiledFunction<ArrayType, ArrayType> = compile(
            move |x| x.place(&target, None).unwrap(),
            ArrayType::new_static(DataType::I32, [2]),
            &session,
            CompilationOptions::new(mesh.clone())
                .with_output_shardings(vec![Sharding::replicated(mesh.logical_mesh().clone(), 1)]),
        )
        .unwrap();
        let batched = function
            .batch(&session, BatchAxis::new(0), BatchAxis::new(0), BatchAxisSpecification::default().with_extent(2))
            .unwrap();
        let output = batched.executable().execute(&session, matrix).unwrap();
        output.block_until_ready().unwrap();
        assert_eq!(output.sharding(), &replicated);
        assert!(output.is_committed());
        assert_eq!(
            output.shards().iter().map(|shard| shard.shape().to_string()).collect::<Vec<_>>(),
            ["[2, 2]", "[2, 2]"],
        );
        assert_eq!(
            output.shards().iter().map(|shard| shard.copy_to_host_bytes().unwrap()).collect::<Vec<_>>(),
            [values_to_bytes(&[1i32, 2, 3, 4]), values_to_bytes(&[1i32, 2, 3, 4])],
        );
    }

    #[test]
    fn test_compiled_function_batch_requires_static_extent() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let scalar_type = replicated_scalar_type(&mesh, DataType::F32);
        let function: CompiledFunction<ArrayType, ArrayType> =
            compile(|x| x.sin().unwrap(), scalar_type, &session, CompilationOptions::new(mesh)).unwrap();
        assert!(matches!(
            function.batch(&session, BatchAxis::new(0), BatchAxis::new(0), BatchAxisSpecification::named("i")),
            Err(Error::Core(core_error)) if matches!(
                core_error.as_ref(),
                CoreError::Program(ProgramError::InvalidArgument { message })
                    if *message == "compiled function batching requires an explicit static batch extent",
            ),
        ));
    }

    #[test]
    fn test_compiled_function_jvp_gradient_and_batch_keep_lowering_options() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let scalar_type = replicated_scalar_type(&mesh, DataType::F32);
        let strategy = RaggedDotLoweringStrategy::Instruction;
        let function: CompiledFunction<ArrayType, ArrayType> = compile(
            |x| x.clone() * x,
            scalar_type,
            &session,
            CompilationOptions::new(mesh).with_ragged_dot_lowering_strategy(strategy),
        )
        .unwrap();

        // Derived functions lower like their source, so they keep the options that select how programs lower.
        let gradient = function.gradient(&session).unwrap();
        let jvp = function.jvp(&session).unwrap();
        let batched = function
            .batch(&session, BatchAxis::new(0), BatchAxis::new(0), BatchAxisSpecification::default().with_extent(2))
            .unwrap();
        assert_eq!(gradient.function.staged().options().ragged_dot_lowering_strategy(), Some(strategy));
        assert_eq!(jvp.function.staged().options().ragged_dot_lowering_strategy(), Some(strategy));
        assert_eq!(batched.function.staged().options().ragged_dot_lowering_strategy(), Some(strategy));
    }

    #[test]
    fn test_compiled_function_jvp_gradient_and_batch_keep_sharding_overrides() {
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let mesh = two_device_mesh(client, MeshAxisType::Auto);
        let split = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let replicated = Sharding::replicated(mesh.logical_mesh().clone(), 0);
        let vector_type = ArrayType::new_static(DataType::F32, [4]);
        let options = CompilationOptions::new(mesh.clone())
            .with_input_shardings(vec![split.clone()])
            .with_output_shardings(vec![replicated.clone()]);
        let function: CompiledFunction<ArrayType, ArrayType> = compile(
            |x: ArrayCompilationTracer| x.sin().unwrap().reduce_sum(&[0], None).unwrap(),
            vector_type.clone(),
            &session,
            options,
        )
        .unwrap();
        let overrides = |options: &CompilationOptions| {
            (options.input_shardings().map(<[_]>::to_vec), options.output_shardings().map(<[_]>::to_vec))
        };

        // The executables of the gradient and of the JVP receive the inputs that they share with the function where an
        // execution of the function receives them, rather than gathering a split input at their entry, as JAX keeps
        // the shardings of a `jit` function for its JVP (with the tangents placed as their primals) and its gradient.
        // The JVP also returns the outputs that it shares with the function, and their tangents, as the function does.
        let gradient = function.gradient(&session).unwrap();
        assert_eq!(overrides(gradient.function.staged().options()), (Some(vec![split.clone()]), None));
        let jvp = function.jvp(&session).unwrap();
        assert_eq!(
            overrides(jvp.function.staged().options()),
            (Some(vec![split.clone(), split.clone()]), Some(vec![replicated.clone(); 2])),
        );

        // A batched function applies the overrides to each batch item, and the batch dimension takes the placement of
        // the batch axis.
        let batched = function
            .batch(&session, BatchAxis::new(0), BatchAxis::new(0), BatchAxisSpecification::default().with_extent(2))
            .unwrap();
        let batched_split = Sharding::new(
            mesh.logical_mesh().clone(),
            vec![ShardingDimension::Replicated, ShardingDimension::sharded(["x"])],
        )
        .unwrap();
        assert_eq!(
            overrides(batched.function.staged().options()),
            (Some(vec![batched_split]), Some(vec![Sharding::replicated(mesh.logical_mesh().clone(), 1)])),
        );
        let values = [0f32, 1.0, 2.0, 3.0];
        let input = Array::from_host_buffer(&session, vector_type, mesh, Some(split.clone()), values_to_bytes(&values))
            .unwrap();
        let output = gradient.executable().execute(&session, input).unwrap();
        assert_eq!(output.sharding(), &split);
        assert_eq!(output.copy_to_host().unwrap().elements::<f32>().unwrap(), values.map(f32::cos));
    }

    #[test]
    fn test_compiled_function_jvp_gradient_and_batch_require_an_input_leaf() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let capture =
            Array::from_host_buffer(&session, ArrayType::scalar(DataType::F32), mesh.clone(), None, 7f32.to_ne_bytes())
                .unwrap();
        let function = CompiledFunction::<(), ArrayType>::compile(
            |_, mut captures, ()| Ok(captures.remove(0)),
            vec![capture],
            (),
            &session,
            CompilationOptions::new(mesh),
        )
        .unwrap();

        let expected = Err(Error::from(ProgramError::InvalidInputCount { expected: 1, actual: 0 }));
        assert_eq!(function.jvp(&session).map(drop), expected);
        assert_eq!(function.gradient(&session).map(drop), expected);
        assert_eq!(
            function
                .batch(&session, (), BatchAxis::new(0), BatchAxisSpecification::default().with_extent(2))
                .map(drop),
            expected,
        );
    }

    #[test]
    fn test_compiled_function_clone() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let input_type = replicated_vector_type(&mesh, 2);
        let compiled: CompiledFunction<ArrayType, ArrayType> =
            compile(|input| input.sin().unwrap(), input_type.clone(), &session, CompilationOptions::new(mesh.clone()))
                .unwrap();
        let clone = compiled.clone();
        let input =
            Array::from_host_buffer(&session, input_type, mesh, None, values_to_bytes::<f32>(&[0.0, 0.5]).as_slice())
                .unwrap();

        // A clone shares the compiled program of the original, so it executes to the same output.
        assert!(std::ptr::eq(compiled.function.program(), clone.function.program()));
        assert_eq!(
            read_first_shard::<f32>(client, &clone.executable().execute(&session, input.clone()).unwrap()),
            read_first_shard::<f32>(client, &compiled.executable().execute(&session, input).unwrap()),
        );
    }

    #[test]
    fn test_infer_output_types() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let input_type = replicated_vector_type(&mesh, 7);

        let output_type: ArrayType = infer_output_types(|x| x.sin().unwrap(), input_type.clone()).unwrap();
        assert_eq!(output_type, input_type);
    }

    #[test]
    fn test_stage() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let input_type = replicated_vector_type(&mesh, 4);
        let staged: StagedFunction<ArrayType, ArrayType> =
            stage(|x| x.clone() + x, input_type, CompilationOptions::new(mesh)).unwrap();
        assert_eq!(
            staged.source_program().program().to_string(),
            indoc! {"
                lambda %0:f32[4][sharding={mesh<['x'=1:auto]>, [{}]}] .
                let %1:f32[4][sharding={mesh<['x'=1:auto]>, [{}]}] = add %0 %0
                in (%1)"},
        );
    }

    #[test]
    fn test_stage_applies_input_shardings() {
        // Input sharding overrides change the input types before tracing begins.
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);

        // The input type declares no sharding, so the sharding of the staged input can only come from the override.
        let sharding = Sharding::replicated(mesh.logical_mesh().clone(), 0);
        let input_type = ArrayType::new(DataType::F32, Shape::new(Vec::new()));

        let options = CompilationOptions::new(mesh).with_input_shardings(vec![sharding]);
        let staged: StagedFunction<ArrayType, ArrayType> = stage(|x| x.sin().unwrap(), input_type, options).unwrap();
        assert_eq!(
            staged.source_program().program().to_string(),
            indoc! {"
                lambda %0:f32[][sharding={mesh<['x'=1:auto]>, []}] .
                let %1:f32[][sharding={mesh<['x'=1:auto]>, []}] = sin %0
                in (%1)"},
        );
    }

    #[test]
    fn test_compile() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();

        let input_type = replicated_vector_type(&mesh, 4);
        let compiled: CompiledFunction<ArrayType, ArrayType> =
            compile(|x| x.sin().unwrap(), input_type.clone(), &session, CompilationOptions::new(mesh.clone())).unwrap();
        assert_eq!(
            compiled.source_program().program().to_string(),
            indoc! {"
                lambda %0:f32[4][sharding={mesh<['x'=1:auto]>, [{}]}] .
                let %1:f32[4][sharding={mesh<['x'=1:auto]>, [{}]}] = sin %0
                in (%1)"},
        );

        let values = [0.0f32, 0.5, 1.0, 1.5];
        let source = Array::from_host_buffer(
            &session,
            input_type,
            mesh.clone(),
            None,
            values_to_bytes::<f32>(&values).as_slice(),
        )
        .unwrap();
        let output = compiled.executable().execute(&session, source).unwrap();

        let observed = read_first_shard::<f32>(client, &output);
        assert_eq!(observed.len(), values.len());
        for (got, &input) in observed.iter().zip(values.iter()) {
            assert!((got - input.sin()).abs() < 1e-5, "got {got}, expected ~{}", input.sin());
        }
    }

    #[test]
    fn test_compile_binary_function_with_tuple_input() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();

        let input_type = replicated_vector_type(&mesh, 3);
        let compiled: CompiledFunction<(ArrayType, ArrayType), ArrayType> = compile(
            |(a, b)| a + b,
            (input_type.clone(), input_type.clone()),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();

        let a_values = [10.0f32, 20.0, 30.0];
        let b_values = [1.0f32, 2.0, 3.0];
        let a = Array::from_host_buffer(
            &session,
            input_type.clone(),
            mesh.clone(),
            None,
            values_to_bytes::<f32>(&a_values).as_slice(),
        )
        .unwrap();
        let b = Array::from_host_buffer(
            &session,
            input_type,
            mesh.clone(),
            None,
            values_to_bytes::<f32>(&b_values).as_slice(),
        )
        .unwrap();
        let output = compiled.executable().execute(&session, (a, b)).unwrap();

        let observed = read_first_shard::<f32>(client, &output);
        assert_eq!(observed, vec![11.0, 22.0, 33.0]);
    }

    #[test]
    fn test_compile_shares_cache_across_call_sites_for_equivalent_lowerings() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let input_type = replicated_vector_type(&mesh, 4);

        assert_eq!(session.cached_program_count(), 0);
        // Cache identity is the complete lowering plus options and target, not the Rust source location.
        let _: CompiledFunction<ArrayType, ArrayType> =
            compile(|x| x.sin().unwrap(), input_type.clone(), &session, CompilationOptions::new(mesh.clone())).unwrap();
        let _: CompiledFunction<ArrayType, ArrayType> =
            compile(|x| x.sin().unwrap(), input_type, &session, CompilationOptions::new(mesh)).unwrap();
        assert_eq!(session.cached_program_count(), 1);
    }

    #[test]
    fn test_compile_reuses_lowering_when_unused_input_metadata_differs() {
        // Unused input metadata that is not a parameter does not partition compilation when the complete lowering is
        // identical.
        #[derive(Parameterized, Debug, Clone, PartialEq, Eq, Hash)]
        #[ryft(crate = "ryft_core")]
        struct HyperparameterInput<P: Parameter> {
            array: P,
            batch_size: usize,
        }

        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let array_type = replicated_vector_type(&mesh, 4);

        for batch_size in [32usize, 64usize] {
            let input = HyperparameterInput { array: array_type.clone(), batch_size };
            let _: CompiledFunction<HyperparameterInput<ArrayType>, ArrayType> =
                compile(|input| input.array.sin().unwrap(), input, &session, CompilationOptions::new(mesh.clone()))
                    .unwrap();
        }
        assert_eq!(session.cached_program_count(), 1);
    }

    #[test]
    fn test_compile_discharges_local_reference_state_without_changing_the_array_abi() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let input_type = replicated_scalar_type(&mesh, DataType::F32);

        let compiled: CompiledFunction<ArrayType, ArrayType> = compile(
            |input| {
                let input = input.into_value();
                let reference = input.reference_new().unwrap();
                reference.add_update(&input).unwrap();
                ValueProjection::<ArrayType>::into_projected(reference.freeze().unwrap()).unwrap()
            },
            input_type.clone(),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let executable = compiled.executable();
        assert_eq!(executable.function.input_types(), &[Type::Array(input_type.clone())]);
        assert_eq!(executable.output_types(), std::slice::from_ref(&input_type));

        let input =
            Array::from_host_buffer(&session, input_type, mesh, None, values_to_bytes::<f32>(&[3.0]).as_slice())
                .unwrap();
        let output = executable.execute(&session, input).unwrap();
        assert_eq!(read_first_shard::<f32>(client, &output), vec![6.0]);
    }

    #[test]
    fn test_compile_local_reference_value_and_gradient() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let input_type = replicated_scalar_type(&mesh, DataType::F32);

        // The inner gradient differentiates reference contents at entry, while the outer compiled function returns
        // the scalar objective, the mutated primal state, and an ordinary gradient. Both local references discharge
        // before lowering, so the public executable retains its ordinary array boundary and placement metadata.
        let compiled: CompiledFunction<ArrayType, (ArrayType, ArrayType, ArrayType)> = compile(
            |input| {
                let reference = input.into_value().reference_new().unwrap();
                let (value, gradient) = differentiate_at(reference.clone())
                    .value_and_gradient(|reference| {
                        let current = reference.read()?;
                        reference.add_update(&current)?;
                        let current = ValueProjection::<ArrayType>::into_projected(reference.read()?)?;
                        current.mul(&current).map(|value| value.into_value())
                    })
                    .unwrap();
                (
                    ValueProjection::<ArrayType>::into_projected(value).unwrap(),
                    ValueProjection::<ArrayType>::into_projected(reference.freeze().unwrap()).unwrap(),
                    ValueProjection::<ArrayType>::into_projected(gradient).unwrap(),
                )
            },
            input_type.clone(),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let executable = compiled.executable();
        assert_eq!(executable.function.input_types(), &[Type::Array(input_type.clone())]);
        assert_eq!(executable.output_types(), &[input_type.clone(), input_type.clone(), input_type.clone()]);

        // Reusing one executable must start each invocation's cotangent state at zero. In particular, returning to
        // the first input after another call must recover the same derivative instead of accumulating prior results.
        for (initial, expected_value, expected_state, expected_gradient) in
            [(3.0f32, 36.0, 6.0, 24.0), (5.0, 100.0, 10.0, 40.0), (3.0, 36.0, 6.0, 24.0)]
        {
            let input = Array::from_host_buffer(
                &session,
                input_type.clone(),
                mesh.clone(),
                None,
                values_to_bytes::<f32>(&[initial]).as_slice(),
            )
            .unwrap();
            let (value, state, gradient) = executable.execute(&session, input).unwrap();
            assert_eq!(read_first_shard::<f32>(client, &value), vec![expected_value]);
            assert_eq!(read_first_shard::<f32>(client, &state), vec![expected_state]);
            assert_eq!(read_first_shard::<f32>(client, &gradient), vec![expected_gradient]);
        }
    }

    #[test]
    fn test_compile_dense_differentiation_as_part_of_the_enclosing_program() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let input_type = replicated_scalar_type(&mesh, DataType::F32);

        let forward: CompiledFunction<ArrayType, Jacobian<ArrayType, ArrayType, ArrayType, ArrayType>> = compile(
            |input| input.domain().differentiate_at(input).jacobian_forward(|value| Mul::mul(&value, &value)).unwrap(),
            input_type.clone(),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let reverse: CompiledFunction<ArrayType, Jacobian<ArrayType, ArrayType, ArrayType, ArrayType>> = compile(
            |input| input.domain().differentiate_at(input).jacobian_reverse(|value| Mul::mul(&value, &value)).unwrap(),
            input_type.clone(),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let second: CompiledFunction<ArrayType, Hessian<ArrayType, ArrayType, ArrayType, ArrayType>> = compile(
            |input| input.domain().differentiate_at(input).hessian(|value| Mul::mul(&value, &value)).unwrap(),
            input_type.clone(),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();

        assert_eq!(session.cached_program_count(), 2);
        let _: CompiledFunction<ArrayType, Jacobian<ArrayType, ArrayType, ArrayType, ArrayType>> = compile(
            |input| input.domain().differentiate_at(input).jacobian_forward(|value| Mul::mul(&value, &value)).unwrap(),
            input_type.clone(),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        assert_eq!(
            session.cached_program_count(),
            2,
            "an equivalent dense transform should reuse its enclosing compilation",
        );

        assert_eq!(
            forward.source_program().program().to_string(),
            indoc! {"
                lambda %0:f32[][sharding={mesh<['x'=1:auto]>, []}] .
                let %1:f32[1][sharding={mesh<['x'=1:auto]>, [{}]}] = \
                        broadcast [output_type=f32[1][sharding={mesh<['x'=1:auto]>, [{}]}], output_axes=[]] %0
                    %2:u64[1, 1][sharding={mesh<['x'=1:auto]>, [{}, {}]}] = \
                        iota [type=u64[1, 1][sharding={mesh<['x'=1:auto]>, [{}, {}]}], dimension=0]
                    %3:u64[1, 1][sharding={mesh<['x'=1:auto]>, [{}, {}]}] = \
                        iota [type=u64[1, 1][sharding={mesh<['x'=1:auto]>, [{}, {}]}], dimension=1]
                    %4:bool[1, 1][sharding={mesh<['x'=1:auto]>, [{}, {}]}] = compare [direction=Equal] %2 %3
                    %5:f32[1, 1][sharding={mesh<['x'=1:auto]>, [{}, {}]}] = \
                        one [type=f32[1, 1][sharding={mesh<['x'=1:auto]>, [{}, {}]}]]
                    %6:f32[1, 1][sharding={mesh<['x'=1:auto]>, [{}, {}]}] = \
                        zero [type=f32[1, 1][sharding={mesh<['x'=1:auto]>, [{}, {}]}]]
                    %7:f32[1, 1][sharding={mesh<['x'=1:auto]>, [{}, {}]}] = select %4 %5 %6
                    %8:f32[1][sharding={mesh<['x'=1:auto]>, [{}]}] = \
                        reshape [shape=[1], output_sharding={mesh<['x'=1:auto]>, [{}]}] %7
                    %9:f32[1][sharding={mesh<['x'=1:auto]>, [{}]}] = mul %1 %8
                    %10:f32[1][sharding={mesh<['x'=1:auto]>, [{}]}] = \
                        broadcast [output_type=f32[1][sharding={mesh<['x'=1:auto]>, [{}]}], output_axes=[]] %0
                    %11:f32[1][sharding={mesh<['x'=1:auto]>, [{}]}] = mul %10 %8
                    %12:f32[1][sharding={mesh<['x'=1:auto]>, [{}]}] = add %9 %11
                    %13:f32[][sharding={mesh<['x'=1:auto]>, []}] = reshape [shape=[]] %12
                in (%13)"},
        );
        assert_eq!(
            reverse.source_program().program().to_string(),
            indoc! {"
                lambda %0:f32[][sharding={mesh<['x'=1:auto]>, []}] .
                let %1:f32[1][sharding={mesh<['x'=1:auto]>, [{}]}] = \
                        broadcast [output_type=f32[1][sharding={mesh<['x'=1:auto]>, [{}]}], output_axes=[]] %0
                    %2:u64[1, 1][sharding={mesh<['x'=1:auto]>, [{}, {}]}] = \
                        iota [type=u64[1, 1][sharding={mesh<['x'=1:auto]>, [{}, {}]}], dimension=0]
                    %3:u64[1, 1][sharding={mesh<['x'=1:auto]>, [{}, {}]}] = \
                        iota [type=u64[1, 1][sharding={mesh<['x'=1:auto]>, [{}, {}]}], dimension=1]
                    %4:bool[1, 1][sharding={mesh<['x'=1:auto]>, [{}, {}]}] = compare [direction=Equal] %2 %3
                    %5:f32[1, 1][sharding={mesh<['x'=1:auto]>, [{}, {}]}] = \
                        one [type=f32[1, 1][sharding={mesh<['x'=1:auto]>, [{}, {}]}]]
                    %6:f32[1, 1][sharding={mesh<['x'=1:auto]>, [{}, {}]}] = \
                        zero [type=f32[1, 1][sharding={mesh<['x'=1:auto]>, [{}, {}]}]]
                    %7:f32[1, 1][sharding={mesh<['x'=1:auto]>, [{}, {}]}] = select %4 %5 %6
                    %8:f32[1][sharding={mesh<['x'=1:auto]>, [{}]}] = \
                        reshape [shape=[1], output_sharding={mesh<['x'=1:auto]>, [{}]}] %7
                    %9:f32[1][sharding={mesh<['x'=1:auto]>, [{}]}] = mul %1 %8
                    %10:f32[1][sharding={mesh<['x'=1:auto]>, [{}]}] = \
                        broadcast [output_type=f32[1][sharding={mesh<['x'=1:auto]>, [{}]}], output_axes=[]] %0
                    %11:f32[1][sharding={mesh<['x'=1:auto]>, [{}]}] = mul %10 %8
                    %12:f32[1][sharding={mesh<['x'=1:auto]>, [{}]}] = add %9 %11
                    %13:f32[][sharding={mesh<['x'=1:auto]>, []}] = reshape [shape=[]] %12
                in (%13)"},
        );
        assert_eq!(
            second.source_program().program().to_string(),
            indoc! {"
                lambda %0:f32[][sharding={mesh<['x'=1:auto]>, []}] .
                let %1:u64[1, 1][sharding={mesh<['x'=1:auto]>, [{}, {}]}] = \
                        iota [type=u64[1, 1][sharding={mesh<['x'=1:auto]>, [{}, {}]}], dimension=0]
                    %2:u64[1, 1][sharding={mesh<['x'=1:auto]>, [{}, {}]}] = \
                        iota [type=u64[1, 1][sharding={mesh<['x'=1:auto]>, [{}, {}]}], dimension=1]
                    %3:bool[1, 1][sharding={mesh<['x'=1:auto]>, [{}, {}]}] = compare [direction=Equal] %1 %2
                    %4:f32[1, 1][sharding={mesh<['x'=1:auto]>, [{}, {}]}] = \
                        one [type=f32[1, 1][sharding={mesh<['x'=1:auto]>, [{}, {}]}]]
                    %5:f32[1, 1][sharding={mesh<['x'=1:auto]>, [{}, {}]}] = \
                        zero [type=f32[1, 1][sharding={mesh<['x'=1:auto]>, [{}, {}]}]]
                    %6:f32[1, 1][sharding={mesh<['x'=1:auto]>, [{}, {}]}] = select %3 %4 %5
                    %7:f32[1][sharding={mesh<['x'=1:auto]>, [{}]}] = \
                        reshape [shape=[1], output_sharding={mesh<['x'=1:auto]>, [{}]}] %6
                    %8:f32[1, 1][sharding={mesh<['x'=1:auto]>, [{}, {}]}] = \
                        broadcast [output_type=f32[1, 1][sharding={mesh<['x'=1:auto]>, [{}, {}]}], output_axes=[1]] %7
                    %9:u64[1, 1][sharding={mesh<['x'=1:auto]>, [{}, {}]}] = \
                        iota [type=u64[1, 1][sharding={mesh<['x'=1:auto]>, [{}, {}]}], dimension=0]
                    %10:u64[1, 1][sharding={mesh<['x'=1:auto]>, [{}, {}]}] = \
                        iota [type=u64[1, 1][sharding={mesh<['x'=1:auto]>, [{}, {}]}], dimension=1]
                    %11:bool[1, 1][sharding={mesh<['x'=1:auto]>, [{}, {}]}] = compare [direction=Equal] %9 %10
                    %12:f32[1, 1][sharding={mesh<['x'=1:auto]>, [{}, {}]}] = \
                        one [type=f32[1, 1][sharding={mesh<['x'=1:auto]>, [{}, {}]}]]
                    %13:f32[1, 1][sharding={mesh<['x'=1:auto]>, [{}, {}]}] = \
                        zero [type=f32[1, 1][sharding={mesh<['x'=1:auto]>, [{}, {}]}]]
                    %14:f32[1, 1][sharding={mesh<['x'=1:auto]>, [{}, {}]}] = select %11 %12 %13
                    %15:f32[1][sharding={mesh<['x'=1:auto]>, [{}]}] = \
                        reshape [shape=[1], output_sharding={mesh<['x'=1:auto]>, [{}]}] %14
                    %16:f32[1, 1][sharding={mesh<['x'=1:auto]>, [{}, {}]}] = \
                        broadcast [output_type=f32[1, 1][sharding={mesh<['x'=1:auto]>, [{}, {}]}], output_axes=[0]] %15
                    %17:f32[1, 1][sharding={mesh<['x'=1:auto]>, [{}, {}]}] = mul %8 %16
                    %18:f32[1, 1][sharding={mesh<['x'=1:auto]>, [{}, {}]}] = \
                        broadcast [output_type=f32[1, 1][sharding={mesh<['x'=1:auto]>, [{}, {}]}], output_axes=[1]] %7
                    %19:f32[1, 1][sharding={mesh<['x'=1:auto]>, [{}, {}]}] = \
                        broadcast [output_type=f32[1, 1][sharding={mesh<['x'=1:auto]>, [{}, {}]}], output_axes=[0]] %15
                    %20:f32[1, 1][sharding={mesh<['x'=1:auto]>, [{}, {}]}] = mul %18 %19
                    %21:f32[1, 1][sharding={mesh<['x'=1:auto]>, [{}, {}]}] = add %17 %20
                    %22:f32[1][sharding={mesh<['x'=1:auto]>, [{}]}] = reshape [shape=[1]] %21
                    %23:f32[][sharding={mesh<['x'=1:auto]>, []}] = reshape [shape=[]] %22
                in (%23)"},
        );

        for (compiled, expected) in [(forward, 6.0), (reverse, 6.0)] {
            let input = Array::from_host_buffer(
                &session,
                input_type.clone(),
                mesh.clone(),
                None,
                values_to_bytes::<f32>(&[3.0]).as_slice(),
            )
            .unwrap();
            let jacobian: Jacobian<ArrayType, Array, ArrayType, ArrayType> =
                compiled.executable().execute(&session, input).unwrap();
            assert_eq!(read_first_shard::<f32>(client, jacobian.iter_blocks().next().unwrap().value()), vec![expected]);
        }

        let input =
            Array::from_host_buffer(&session, input_type, mesh, None, values_to_bytes::<f32>(&[3.0]).as_slice())
                .unwrap();
        let hessian: Hessian<ArrayType, Array, ArrayType, ArrayType> =
            second.executable().execute(&session, input).unwrap();
        assert_eq!(read_first_shard::<f32>(client, hessian.iter_blocks().next().unwrap().value()), vec![2.0]);
    }

    #[test]
    fn test_compile_dense_differentiation_of_array_ir_values() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let vector_type = replicated_vector_type(&mesh, 2);

        // The dense builders run directly on array IR values rather than on their array projections, so their packed
        // replay batches the derivative program in the array IR universe.
        let function: CompiledFunction<ArrayType, (ArrayType, ArrayType, ArrayType)> = compile(
            |x| {
                let x = x.into_value();
                let context = x.context().clone();
                // Both cube closures differentiate `x ↦ x³`, and the Hessian differentiates `x ↦ x²`, elementwise.
                let forward = context
                    .differentiate_at(x.clone())
                    .jacobian_forward(|x| {
                        let x = ValueProjection::<ArrayType>::into_projected(x)?;
                        Ok(x.mul(&x)?.mul(&x)?.into_value())
                    })
                    .unwrap();
                let reverse = context
                    .differentiate_at(x.clone())
                    .jacobian_reverse(|x| {
                        let x = ValueProjection::<ArrayType>::into_projected(x)?;
                        Ok(x.mul(&x)?.mul(&x)?.into_value())
                    })
                    .unwrap();
                let hessian = context
                    .differentiate_at(x)
                    .hessian(|x| {
                        let x = ValueProjection::<ArrayType>::into_projected(x)?;
                        Ok(x.mul(&x)?.into_value())
                    })
                    .unwrap();
                (
                    ValueProjection::<ArrayType>::into_projected(forward.values()[0].clone()).unwrap(),
                    ValueProjection::<ArrayType>::into_projected(reverse.values()[0].clone()).unwrap(),
                    ValueProjection::<ArrayType>::into_projected(hessian.values()[0].clone()).unwrap(),
                )
            },
            vector_type.clone(),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let x =
            Array::from_host_buffer(&session, vector_type, mesh, None, values_to_bytes::<f32>(&[1.0, -2.0]).as_slice())
                .unwrap();
        let (forward, reverse, hessian) = function.executable().execute(&session, x).unwrap();
        assert_eq!(read_first_shard::<f32>(client, &forward), vec![3.0, 0.0, 0.0, 12.0]);
        assert_eq!(read_first_shard::<f32>(client, &reverse), vec![3.0, 0.0, 0.0, 12.0]);
        assert_eq!(read_first_shard::<f32>(client, &hessian), vec![2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0]);
    }

    #[test]
    fn test_compile_dense_differentiation_of_promoted_broadcast() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let scalar_type = replicated_scalar_type(&mesh, DataType::F32);
        let vector_type = ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Static(2)]))
            .with_sharding(Sharding::replicated(mesh.logical_mesh().clone(), 1))
            .unwrap();

        let forward: CompiledFunction<
            (ArrayType, ArrayType),
            Jacobian<ArrayType, ArrayType, (ArrayType, ArrayType), ArrayType>,
        > = compile(
            |inputs| {
                inputs
                    .0
                    .domain()
                    .differentiate_at(inputs)
                    .jacobian_forward(|(scalar, vector)| scalar.atan2(&vector))
                    .unwrap()
            },
            (scalar_type.clone(), vector_type.clone()),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();

        let scalar = Array::from_host_buffer(
            &session,
            scalar_type,
            mesh.clone(),
            None,
            values_to_bytes::<f32>(&[2.0]).as_slice(),
        )
        .unwrap();
        let vector =
            Array::from_host_buffer(&session, vector_type, mesh, None, values_to_bytes::<f64>(&[1.0, 4.0]).as_slice())
                .unwrap();
        let jacobian: Jacobian<ArrayType, Array, (ArrayType, ArrayType), ArrayType> =
            forward.executable().execute(&session, (scalar, vector)).unwrap();
        let blocks = jacobian.iter_blocks().collect::<Vec<_>>();
        assert_eq!(blocks.len(), 2);
        assert_eq!(blocks[0].value().r#type().data_type(), DataType::F64);
        assert_eq!(blocks[1].value().r#type().data_type(), DataType::F64);
        for (actual, expected) in read_first_shard::<f64>(client, blocks[0].value()).into_iter().zip([0.2, 0.2]) {
            assert!((actual - expected).abs() < 1e-12, "got {actual}, expected {expected}");
        }
        for (actual, expected) in
            read_first_shard::<f64>(client, blocks[1].value()).into_iter().zip([-0.4, 0.0, 0.0, -0.1])
        {
            assert!((actual - expected).abs() < 1e-12, "got {actual}, expected {expected}");
        }
    }

    #[test]
    fn test_compile_applies_trace_local_pushforward_under_batch() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let vector_type = replicated_vector_type(&mesh, 2);
        let matrix_type = ArrayType::new_static(DataType::F32, [3, 2])
            .with_sharding(Sharding::replicated(mesh.logical_mesh().clone(), 2))
            .unwrap();

        // `x ↦ sin(x) * x` is linearized inside the compilation, so its residuals are tracers of that trace. Applying
        // the pushforward under a batching level of the same trace imports them as replicated values of that level.
        let function: CompiledFunction<(ArrayType, ArrayType), ArrayType> = compile(
            |(x, tangents)| {
                let x = x.into_value();
                let context = x.context().clone();
                let (_, pushforward) = context
                    .differentiate_at(x)
                    .linearize(|x| {
                        let x = ValueProjection::<ArrayType>::into_projected(x)?;
                        Ok(x.sin()?.mul(&x)?.into_value())
                    })
                    .unwrap();
                let output = batch(
                    |tangent| {
                        let context = tangent.context().clone();
                        pushforward.apply_in_context(&context, tangent)
                    },
                    tangents.into_value(),
                    BatchAxis::new(0),
                    BatchAxis::new(0),
                    BatchAxisSpecification::default(),
                )
                .unwrap();
                ValueProjection::<ArrayType>::into_projected(output).unwrap()
            },
            (vector_type.clone(), matrix_type.clone()),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let x = [0.5f32, -1.0];
        let tangents = [1.0f32, 0.0, 0.0, 1.0, 2.0, -1.0];
        let output = function
            .executable()
            .execute(
                &session,
                (
                    Array::from_host_buffer(
                        &session,
                        vector_type,
                        mesh.clone(),
                        None,
                        values_to_bytes::<f32>(&x).as_slice(),
                    )
                    .unwrap(),
                    Array::from_host_buffer(
                        &session,
                        matrix_type,
                        mesh,
                        None,
                        values_to_bytes::<f32>(&tangents).as_slice(),
                    )
                    .unwrap(),
                ),
            )
            .unwrap();
        let derivative = x.map(|x| x.cos() * x + x.sin());
        let expected = tangents.iter().enumerate().map(|(index, tangent)| tangent * derivative[index % 2]);
        let observed = read_first_shard::<f32>(client, &output);
        let expected = expected.collect::<Vec<_>>();
        assert_eq!(observed.len(), expected.len());
        for (observed, expected) in observed.iter().zip(&expected) {
            assert!((observed - expected).abs() < 1e-5, "{observed} differs from {expected}");
        }
    }

    #[test]
    fn test_compile_prunes_unread_inputs() {
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let devices = client.addressable_devices().unwrap();
        let single_device_mesh = |index: usize| {
            DeviceMesh::new(LogicalMesh::single_device(), vec![Device::from_pjrt(&devices[index]).unwrap()]).unwrap()
        };
        let (mesh, other_mesh) = (single_device_mesh(0), single_device_mesh(1));
        let input_type = ArrayType::new_static(DataType::F32, [3]);
        let compiled: CompiledFunction<(ArrayType, ArrayType), ArrayType> = compile(
            |(x, _)| x.clone() + x,
            (input_type.clone(), input_type.clone()),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();

        // The executable takes only the input that the function reads, as `jax.jit` drops unused arguments.
        let lowered = compiled.function.lowered().lowered_program();
        assert_eq!(lowered.invocation().boundary_mapping().input_mapping(), &[Some(0), None]);
        let native = compiled.function.program().executable().executable().unwrap();
        assert_eq!(native.input_layouts().unwrap().len(), 1);
        assert_eq!(lowered.invocation().boundary_mapping().unread_inputs(), &[false, true]);
        assert_eq!(compiled.input_shardings(), vec![Some(Sharding::replicated(mesh.logical_mesh().clone(), 1)), None]);

        // An execution neither moves nor checks the unread input, which is committed to another device, and that
        // input does not commit the output.
        let x = Array::from_host_buffer(&session, input_type.clone(), None, None, values_to_bytes(&[1f32, 2., 3.]))
            .unwrap();
        let unread =
            Array::from_host_buffer(&session, input_type, other_mesh, None, values_to_bytes(&[0f32; 3])).unwrap();
        assert!(!x.is_committed());
        assert!(unread.is_committed());
        let output = compiled.executable().execute(&session, (x, unread)).unwrap();
        assert!(!output.is_committed());
        assert_eq!(output.copy_to_host().unwrap().elements::<f32>().unwrap(), vec![2.0, 4.0, 6.0]);
    }

    #[test]
    fn test_compile_prunes_stacked_inputs_of_a_scan_without_iterations() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let initial_type = replicated_scalar_type(&mesh, DataType::F32);
        let initial =
            Array::from_host_buffer(&session, initial_type.clone(), mesh.clone(), None, values_to_bytes(&[3f32]))
                .unwrap();
        for (items, keep_unused, slots, expected_carry) in [
            (&[][..], false, [Some(0), None], 3.0),
            (&[5f32][..], false, [Some(0), Some(1)], 8.0),
            (&[][..], true, [Some(0), Some(1)], 3.0),
        ] {
            let stacked_type = replicated_vector_type(&mesh, items.len());
            let compiled: CompiledFunction<(ArrayType, ArrayType), (ArrayType, ArrayType)> = compile(
                |(initial, items)| {
                    let (carry, stacked) = scan(
                        |_, carry, item| {
                            let carry = ValueProjection::<ArrayType>::into_projected(carry)?;
                            let item = ValueProjection::<ArrayType>::into_projected(item)?;
                            Ok(((carry + item.clone()).into_value(), item.into_value()))
                        },
                        initial.into_value(),
                        items.into_value(),
                        ScanOptions::new(),
                    )
                    .unwrap();
                    (
                        ValueProjection::<ArrayType>::into_projected(carry).unwrap(),
                        ValueProjection::<ArrayType>::into_projected(stacked).unwrap(),
                    )
                },
                (initial_type.clone(), stacked_type.clone()),
                &session,
                CompilationOptions::new(mesh.clone()).with_keep_unused(keep_unused),
            )
            .unwrap();
            let lowered = compiled.function.lowered().lowered_program();
            assert_eq!(lowered.invocation().boundary_mapping().input_mapping(), slots);
            let native = compiled.function.program().executable().executable().unwrap();
            assert_eq!(native.input_layouts().unwrap().len(), slots.iter().flatten().count());

            let input =
                Array::from_host_buffer(&session, stacked_type, mesh.clone(), None, values_to_bytes(items)).unwrap();
            let (carry, stacked) = compiled.executable().execute(&session, (initial.clone(), input)).unwrap();
            assert_eq!(carry.copy_to_host().unwrap().elements::<f32>().unwrap(), [expected_carry]);
            assert_eq!(stacked.shape().as_slice(), &[items.len()]);
            assert_eq!(stacked.copy_to_host().unwrap().elements::<f32>().unwrap(), items);
        }
    }

    #[test]
    fn test_compile_keeps_unread_inputs_with_keep_unused() {
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let devices = client.addressable_devices().unwrap();
        let single_device_mesh = |index: usize| {
            DeviceMesh::new(LogicalMesh::single_device(), vec![Device::from_pjrt(&devices[index]).unwrap()]).unwrap()
        };
        let (mesh, other_mesh) = (single_device_mesh(0), single_device_mesh(1));
        let input_type = ArrayType::new_static(DataType::F32, [3]);
        let compiled: CompiledFunction<(ArrayType, ArrayType), ArrayType> = compile(
            |(x, _)| x.clone() + x,
            (input_type.clone(), input_type.clone()),
            &session,
            CompilationOptions::new(mesh.clone()).with_keep_unused(true),
        )
        .unwrap();

        // The executable takes every input, so an execution checks the devices of the unread input too.
        let lowered = compiled.function.lowered().lowered_program();
        assert_eq!(lowered.invocation().boundary_mapping().input_mapping(), &[Some(0), Some(1)]);
        let native = compiled.function.program().executable().executable().unwrap();
        assert_eq!(native.input_layouts().unwrap().len(), 2);
        assert_eq!(lowered.invocation().boundary_mapping().unread_inputs(), &[] as &[bool]);
        let replicated = Sharding::replicated(mesh.logical_mesh().clone(), 1);
        assert_eq!(compiled.input_shardings(), vec![Some(replicated.clone()), Some(replicated)]);
        let x = Array::from_host_buffer(&session, input_type.clone(), None, None, values_to_bytes(&[1f32, 2., 3.]))
            .unwrap();
        let unread =
            Array::from_host_buffer(&session, input_type, other_mesh, None, values_to_bytes(&[0f32; 3])).unwrap();
        assert!(matches!(
            compiled.executable().execute(&session, (x, unread)),
            Err(Error::Execution(ExecutionError::CommittedInputDeviceMismatch { index: 1, actual, expected }))
                if actual == [1] && expected == [0],
        ));
    }

    #[test]
    fn test_compile_keeps_unread_dynamic_inputs() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let static_type = replicated_vector_type(&mesh, 3);
        let extent = DimensionVariable::new("n", DimensionBounds::new(0, Some(4)).unwrap());
        let dynamic_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(extent)]))
            .with_sharding(Sharding::replicated(mesh.logical_mesh().clone(), 1))
            .unwrap();

        // The executable keeps an unread input of a dynamic shape, whose padded buffer carries its runtime extent.
        let compiled: CompiledFunction<(ArrayType, ArrayType), ArrayType> = compile(
            |(x, _)| x.clone() + x,
            (static_type, dynamic_type),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let mapping = compiled.function.lowered().lowered_program().invocation().boundary_mapping().clone();
        assert_eq!(mapping.unread_inputs(), &[] as &[bool]);
        assert_eq!(mapping.input_mapping(), &[Some(0), Some(1)]);
        let replicated = Sharding::replicated(mesh.logical_mesh().clone(), 1);
        assert_eq!(compiled.input_shardings(), vec![Some(replicated.clone()), Some(replicated)]);
    }

    #[test]
    fn test_compile_does_not_consume_donated_unread_inputs() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let input_type = replicated_vector_type(&mesh, 3);
        let compiled: CompiledFunction<(ArrayType, ArrayType), ArrayType> = compile(
            |(x, _)| x.clone() + x,
            (input_type.clone(), input_type.clone()),
            &session,
            CompilationOptions::new(mesh.clone()).with_donation_flags((false, true)),
        )
        .unwrap();

        // A donation of an input that the executable does not take is ignored, so the donated array stays readable.
        assert_eq!(compiled.function.lowered().lowered_program().invocation().donation_flags(), &[false, false]);
        let x =
            Array::from_host_buffer(&session, input_type.clone(), mesh.clone(), None, values_to_bytes(&[1f32, 2., 3.]))
                .unwrap();
        let unread =
            Array::from_host_buffer(&session, input_type, mesh, None, values_to_bytes(&[4f32, 5., 6.])).unwrap();
        let output = compiled.executable().execute(&session, (x, unread.clone())).unwrap();
        assert_eq!(output.copy_to_host().unwrap().elements::<f32>().unwrap(), vec![2.0, 4.0, 6.0]);
        assert_eq!(unread.copy_to_host().unwrap().elements::<f32>().unwrap(), vec![4.0, 5.0, 6.0]);
    }

    #[test]
    fn test_compile_statefully() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let array_type = replicated_scalar_type(&mesh, DataType::F32);
        let compiled = compile_statefully::<(Type, Type), Type, _>(
            |(reference, update)| {
                reference.add_update(&update)?;
                reference.read().map_err(Into::into)
            },
            (Type::Reference(ReferenceType::new(array_type.clone())), Type::Array(array_type.clone())),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let reference = ArrayReference::new(
            Array::from_host_buffer(&session, array_type.clone(), mesh.clone(), None, 1.0f32.to_ne_bytes().as_slice())
                .unwrap(),
        );
        let update =
            Array::from_host_buffer(&session, array_type, mesh, None, 2.0f32.to_ne_bytes().as_slice()).unwrap();
        let output = compiled
            .execute_statefully_and_wait(
                &session,
                (Value::Reference(Reference::new(reference.clone(), session.clone())), Value::Array(update)),
            )
            .unwrap();
        let Value::Array(output) = output else { panic!("stateful public output must be an array") };
        assert_eq!(read_first_shard::<f32>(client, &output), vec![3.0]);
        assert_eq!(read_first_shard::<f32>(client, &reference.read().unwrap()), vec![3.0]);
    }

    #[test]
    fn test_compile_statefully_prunes_unread_inputs() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let array_type = replicated_vector_type(&mesh, 2);
        let upload = |values: &[f32]| {
            Array::from_host_buffer(&session, array_type.clone(), mesh.clone(), None, values_to_bytes(values)).unwrap()
        };

        // The unread array is not an input of the executable, while the external reference state, which the function
        // does not read either, keeps its input.
        let compiled = compile_statefully::<(Type, Type, Type), Type, _>(
            |(_, _, update)| Ok(update),
            (
                Type::Reference(ReferenceType::new(array_type.clone())),
                Type::Array(array_type.clone()),
                Type::Array(array_type.clone()),
            ),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let program = compiled.executable().compiled_program();
        assert_eq!(program.invocation().boundary_mapping().unread_inputs(), &[false, true, false]);
        assert_eq!(program.invocation().boundary_mapping().input_mapping(), &[Some(0), None, Some(1)]);

        let reference = ArrayReference::new(upload(&[1.0, 2.0]));
        let Value::Array(output) = compiled
            .execute_statefully_and_wait(
                &session,
                (
                    Value::Reference(Reference::new(reference.clone(), session.clone())),
                    Value::Array(upload(&[3.0, 4.0])),
                    Value::Array(upload(&[5.0, 6.0])),
                ),
            )
            .unwrap()
        else {
            panic!("the function returns an array")
        };
        assert_eq!(output.copy_to_host().unwrap().elements::<f32>().unwrap(), vec![5.0, 6.0]);
        assert_eq!(reference.read().unwrap().copy_to_host().unwrap().elements::<f32>().unwrap(), vec![1.0, 2.0]);
    }

    #[test]
    fn test_compile_statefully_agrees_with_eager_transforms_of_references() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let scalar_type = ArrayType::scalar(DataType::F32);
        let vector_type = ArrayType::new_static(DataType::F32, [3]);
        let reference_type = Type::Reference(ReferenceType::new(scalar_type.clone()));
        let array = |r#type: &ArrayType, values: &[f32]| {
            Array::from_host_buffer(
                &session,
                r#type.clone(),
                mesh.clone(),
                None,
                values_to_bytes::<f32>(values).as_slice(),
            )
            .unwrap()
        };
        let bind = |reference: &ArrayReference<_>| Value::Reference(Reference::new(reference.clone(), session.clone()));
        let read = |value: Value| {
            let Value::Array(array) = value else { panic!("expected an array output") };
            read_first_shard::<f32>(client, &array)
        };

        // `r ↦ { r += read(r); read(r)² }` mutates its reference, and its gradient is taken with respect to the
        // contents of the reference at entry. Differentiating it inside a stateful compilation matches doing so
        // eagerly.
        macro_rules! square_after_doubling {
            ($reference:expr) => {{
                let reference = $reference;
                let current = reference.read()?;
                reference.add_update(&current)?;
                let current = ValueProjection::<ArrayType>::into_projected(reference.read()?)?;
                current.mul(&current).map(|value| value.into_value())
            }};
        }
        let eager_reference = ArrayReference::new(array(&scalar_type, &[3.0]));
        let (value, gradient) = differentiate_at(bind(&eager_reference))
            .value_and_gradient(|reference| square_after_doubling!(reference))
            .unwrap();
        let compiled = compile_statefully::<Type, (Type, Type), _>(
            |reference| {
                Ok(differentiate_at(reference)
                    .value_and_gradient(|reference| square_after_doubling!(reference))
                    .map_err(ProgramError::from)?)
            },
            reference_type.clone(),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let compiled_reference = ArrayReference::new(array(&scalar_type, &[3.0]));
        let (compiled_value, compiled_gradient) =
            compiled.execute_statefully_and_wait(&session, bind(&compiled_reference)).unwrap();
        assert_eq!((read(value), read(gradient)), (vec![36.0], vec![24.0]));
        assert_eq!((read(compiled_value), read(compiled_gradient)), (vec![36.0], vec![24.0]));
        assert_eq!(read_first_shard::<f32>(client, &eager_reference.read().unwrap()), vec![6.0]);
        assert_eq!(read_first_shard::<f32>(client, &compiled_reference.read().unwrap()), vec![6.0]);

        // Storing batched values into a shared reference is rejected with the same error on both paths.
        let shared_reference = ArrayReference::new(array(&scalar_type, &[1.0]));
        let eager_error = batch(
            |(reference, update)| {
                reference.add_update(&update)?;
                reference.read()
            },
            (bind(&shared_reference), Value::Array(array(&vector_type, &[1.0, 2.0, 3.0]))),
            (BatchAxis::replicated(), BatchAxis::new(0)),
            BatchAxis::new(0),
            BatchAxisSpecification::default(),
        )
        .unwrap_err();
        let compiled_error = compile_statefully::<(Type, Type), Type, _>(
            |(reference, updates)| {
                Ok(batch(
                    |(reference, update)| {
                        reference.add_update(&update)?;
                        reference.read()
                    },
                    (reference, updates),
                    (BatchAxis::replicated(), BatchAxis::new(0)),
                    BatchAxis::new(0),
                    BatchAxisSpecification::default(),
                )
                .map_err(ProgramError::from)?)
            },
            (reference_type, Type::Array(vector_type)),
            &session,
            CompilationOptions::new(mesh),
        )
        .err()
        .unwrap();
        let expected = BatchingError::UnsupportedOperation {
            message: "`reference_add_update` cannot store a batched value into an unbatched reference; pass the \
                      reference as a batched input instead"
                .to_string(),
        };
        assert_eq!(eager_error, expected);
        assert!(matches!(
            compiled_error,
            Error::Core(core_error) if matches!(
                core_error.as_ref(),
                CoreError::Program(error) if error.downcast_custom::<BatchingError>() == Some(&expected),
            ),
        ));
        assert_eq!(read_first_shard::<f32>(client, &shared_reference.read().unwrap()), vec![1.0]);
    }

    #[test]
    fn test_compile_statefully_commits_accumulating_custom_backward_buffers() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let array_type = ArrayType::new_static(DataType::F32, [4]);

        // `x ↦ x[1]`, whose accumulating backward rule adds its seed to only the affected entry of the caller buffer.
        // The compiled pullback therefore updates the buffer in place, without a cotangent temporary of full size.
        type ProgramTracer = DomainTracer<Session>;
        let element = |x: &ProgramTracer| -> Result<ProgramTracer, ProgramError> {
            Ok(ValueProjection::<ArrayType>::into_projected(x.clone())?.slice(&[1], &[2usize], &[1])?.into_value())
        };
        let function = composite(move |x: ProgramTracer| element(&x)).with_accumulating_vjp(
            move |x: ProgramTracer| Ok((element(&x)?, ())),
            |context: &mut TranspositionContext<Constant, Operation>,
             (): (),
             seed: MaybeZero<ProgramTracer>,
             accumulator: CotangentAccumulator| {
                let (MaybeZero::Value(seed), Some(buffer)) = (seed, accumulator.reference(context)?) else {
                    return Err(ProgramError::InvalidArgument { message: "expected a caller buffer".to_string() });
                };
                let slice = ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(1, 1, 1)] };
                buffer.add_update_through(&seed, &[slice], &[])?;
                Ok(())
            },
        );
        let array = |r#type: &ArrayType, values: &[f32]| {
            Array::from_host_buffer(&session, r#type.clone(), mesh.clone(), None, values_to_bytes::<f32>(values))
                .unwrap()
        };
        let input = Value::Array(array(&array_type, &[1.0, 2.0, 3.0, 4.0]));
        let (_, pullback) = session.differentiate_at(input).vjp(|x| function.call(x)).unwrap();
        assert!(pullback.residuals().is_empty());
        let pullback = pullback.transposed_program(&[CotangentDestinationKind::Reference]).unwrap().into_program();
        let [seed_type, buffer_type] = <[Type; 2]>::try_from(pullback.input_types().into_owned()).unwrap();
        assert_eq!(
            pullback.to_string(),
            indoc! {"
                lambda %0:f32[1][sharding={mesh<['x'=1:auto]>, [{}]}], \
                %1:ref<f32[4][sharding={mesh<['x'=1:auto]>, [{}]}]> .
                let () = reference_add_update [transforms=[slice(axes=[1:2])]] %1 %0
                in ()
            "}
            .trim_end(),
        );
        let compiled = compile_statefully::<(Type, Type), (), _>(
            |(buffer, seed)| {
                let context = buffer.context().clone();
                pullback.interpret_in_context(&context, vec![seed, buffer])?;
                Ok(())
            },
            (buffer_type, seed_type),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let buffer = ArrayReference::new(array(&array_type, &[1.0, 1.0, 1.0, 1.0]));
        compiled
            .execute_statefully_and_wait(
                &session,
                (
                    Value::Reference(Reference::new(buffer.clone(), session.clone())),
                    Value::Array(array(&ArrayType::new_static(DataType::F32, [1]), &[5.0])),
                ),
            )
            .unwrap();
        assert_eq!(read_first_shard::<f32>(client, &buffer.read().unwrap()), vec![1.0, 6.0, 1.0, 1.0]);
    }

    #[test]
    fn test_compile_statefully_rejects_escaping_reference_outputs() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let array_type = ArrayType::scalar(DataType::F32);

        // A reference allocated inside the program has no host identity the ABI could hand back.
        let error = compile_statefully::<Type, Type, _>(
            |input| input.reference_new().map_err(Into::into),
            Type::Array(array_type.clone()),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .err()
        .unwrap();
        assert!(matches!(
            error,
            Error::Compilation(CompilationError::UnsupportedReferenceAbi { reason })
                if reason == "output 0 is a reference allocated inside the program and cannot be returned through the \
                              stateful XLA ABI, which has no protocol to turn a backend array into a host reference",
        ));

        // A forwarded external reference is rejected as well, because the ABI commits holders in place and returns no
        // reference outputs.
        let error = compile_statefully::<Type, Type, _>(
            Ok,
            Type::Reference(ReferenceType::new(array_type)),
            &session,
            CompilationOptions::new(mesh),
        )
        .err()
        .unwrap();
        assert!(matches!(
            error,
            Error::Compilation(CompilationError::UnsupportedReferenceAbi { reason })
                if reason == "output 0 forwards the external reference bound at input 0, and the stateful XLA ABI \
                              does not return forwarded references; read the reference after the call instead",
        ));
    }

    #[test]
    fn test_compile_statefully_forwards_references_through_nested_calls() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let array_type = replicated_scalar_type(&mesh, DataType::F32);
        let reference_type = Type::Reference(ReferenceType::new(array_type.clone()));

        fn forward(
            _: Vec<Constant>,
            _: Vec<CompilationTracer<Session>>,
            input: CompilationTracer<Session>,
        ) -> Result<CompilationTracer<Session>, Error> {
            Ok(input)
        }

        // A nested call may return the external reference that it receives, because that reference never crosses the
        // ABI as an output of the enclosing program.
        let inner = CoreStagedFunction::<Session, Type, Type>::stage(
            forward,
            Vec::new(),
            reference_type.clone(),
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let outer = compile_statefully::<Type, Type, _>(
            move |reference| inner.call(reference)?.read().map_err(Into::into),
            reference_type,
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let reference = ArrayReference::new(
            Array::from_host_buffer(&session, array_type, mesh, None, 7.0f32.to_ne_bytes().as_slice()).unwrap(),
        );
        let output = outer
            .execute_statefully_and_wait(&session, Value::Reference(Reference::new(reference.clone(), session.clone())))
            .unwrap();
        let Value::Array(output) = output else { panic!("stateful public output must be an array") };
        assert_eq!(read_first_shard::<f32>(client, &output), vec![7.0]);
        assert_eq!(read_first_shard::<f32>(client, &reference.read().unwrap()), vec![7.0]);
    }

    #[test]
    fn test_compile_statefully_rejects_nested_calls_that_return_allocated_references() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let array_type = replicated_scalar_type(&mesh, DataType::F32);

        fn allocate_reference(
            _: Vec<Constant>,
            _: Vec<CompilationTracer<Session>>,
            input: CompilationTracer<Session>,
        ) -> Result<CompilationTracer<Session>, Error> {
            input.reference_new().map_err(Into::into)
        }

        // A reference that a nested call allocates has no caller allocation that could receive it, so embedding the
        // call is rejected with a diagnostic that names the offending output.
        let inner = CoreStagedFunction::<Session, Type, Type>::stage(
            allocate_reference,
            Vec::new(),
            Type::Array(array_type.clone()),
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let error = compile_statefully::<Type, Type, _>(
            move |input| inner.call(input)?.freeze().map_err(Into::into),
            Type::Array(array_type),
            &session,
            CompilationOptions::new(mesh),
        )
        .err()
        .unwrap();
        assert!(matches!(
            error,
            Error::Core(core_error) if matches!(
                core_error.as_ref(),
                CoreError::Program(ProgramError::UnsupportedOperation { message })
                    if *message == "output 0 of the called function is a reference that the function allocates itself, \
                        which a nested call cannot return; allocate the reference in the caller and pass it to \
                        the function instead",
            ),
        ));
    }

    #[test]
    fn test_compile_statefully_reads_bounded_dynamic_state_and_rejects_mutation() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let extent = DimensionVariable::new("state_extent", DimensionBounds::new(1, Some(5)).unwrap());
        let declared_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(extent)]))
            .with_sharding(Sharding::replicated(mesh.logical_mesh().clone(), 1))
            .unwrap();
        let read = compile_statefully::<Type, Type, _>(
            |reference| reference.read().map_err(Into::into),
            Type::Reference(ReferenceType::new(declared_type.clone())),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let mutation = compile_statefully::<(Type, Type), (), _>(
            |(reference, update)| reference.add_update(&update).map_err(Into::into),
            (Type::Reference(ReferenceType::new(declared_type.clone())), Type::Array(declared_type)),
            &session,
            CompilationOptions::new(mesh.clone()),
        );
        assert!(matches!(
            mutation,
            Err(Error::Compilation(CompilationError::UnsupportedReferenceAbi { reason }))
                if reason == "mutated bounded dynamic external state input 0 is unsupported because backend alias \
                              compatibility has not been verified",
        ));

        for expected in [vec![1.0f32, 2.0], vec![1.0f32, 2.0, 3.0, 4.0]] {
            let actual_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(expected.len())]))
                .with_sharding(Sharding::replicated(mesh.logical_mesh().clone(), 1))
                .unwrap();
            let reference = ArrayReference::new(
                Array::from_host_buffer(
                    &session,
                    actual_type,
                    mesh.clone(),
                    None,
                    values_to_bytes(expected.as_slice()).as_slice(),
                )
                .unwrap(),
            );
            let Value::Array(output) = read
                .execute_statefully_and_wait(
                    &session,
                    Value::Reference(Reference::new(reference.clone(), session.clone())),
                )
                .unwrap()
            else {
                panic!("stateful bounded dynamic output must be an array")
            };
            assert_eq!(read_first_shard::<f32>(client, &output), expected);
            assert_eq!(read_first_shard::<f32>(client, &reference.read().unwrap()), expected);
        }
    }

    #[test]
    fn test_jit() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let function: CompiledFunctionDispatcher<(), ArrayType, ArrayType, _> = jit(
            |(), x: ArrayCompilationTracer| Ok::<_, Error>(x.clone() + x),
            &session,
            CompilationOptions::new(mesh.clone()),
        );

        // Constructing the dispatcher traces nothing.
        assert_eq!(function.statistics(), DispatcherStatistics::default());
        let input = Array::from_host_buffer(
            &session,
            replicated_vector_type(&mesh, 2),
            mesh,
            None,
            values_to_bytes(&[1f32, 2.]),
        )
        .unwrap();
        assert_eq!(
            function.execute((), input).unwrap().copy_to_host().unwrap().elements::<f32>().unwrap(),
            vec![2.0, 4.0],
        );
    }

    #[test]
    fn test_jit_prunes_unread_inputs() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let input_type = replicated_vector_type(&mesh, 3);
        let x =
            Array::from_host_buffer(&session, input_type.clone(), mesh.clone(), None, values_to_bytes(&[1f32, 2., 3.]))
                .unwrap();
        let unread =
            Array::from_host_buffer(&session, input_type, mesh.clone(), None, values_to_bytes(&[4f32, 5., 6.]))
                .unwrap();

        // The executable of a retained specialization does not take the unread input, so its donation is ignored and
        // the array stays readable.
        let dispatcher: CompiledFunctionDispatcher<(), (ArrayType, ArrayType), ArrayType, _> = jit(
            |(), (x, _): (ArrayCompilationTracer, ArrayCompilationTracer)| Ok::<_, Error>(x.clone() + x),
            &session,
            CompilationOptions::new(mesh).with_donation_flags((false, true)),
        );
        let output = dispatcher.execute((), (x, unread.clone())).unwrap();
        assert_eq!(output.copy_to_host().unwrap().elements::<f32>().unwrap(), vec![2.0, 4.0, 6.0]);
        assert_eq!(unread.copy_to_host().unwrap().elements::<f32>().unwrap(), vec![4.0, 5.0, 6.0]);
    }

    #[test]
    fn test_jit_statefully() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let function = jit_statefully::<(), Type, Type, _>(
            |(), reference| Ok(reference.read()?),
            &session,
            CompilationOptions::new(mesh.clone()),
        );

        // Constructing the dispatcher traces nothing.
        assert_eq!(function.statistics(), DispatcherStatistics::default());
        let reference = ArrayReference::new(
            Array::from_host_buffer(
                &session,
                replicated_scalar_type(&mesh, DataType::F32),
                mesh.clone(),
                None,
                7.0f32.to_ne_bytes().as_slice(),
            )
            .unwrap(),
        );
        let output = function
            .execute_statefully_and_wait((), Value::Reference(Reference::new(reference.clone(), session.clone())))
            .unwrap();
        let Value::Array(output) = output else { panic!("stateful public output must be an array") };
        assert_eq!(read_first_shard::<f32>(client, &output), vec![7.0]);

        // A stateful dispatcher inherits or accepts a profile-guided optimization policy and exposes specialization
        // snapshots through `profile_guided_specializations()`.
        let bypass_session = Session::builder()
            .client(cpu_client(1))
            .profile_guided_optimization(ProfileGuidedOptimizationOptions::new(1, 2).unwrap())
            .without_profile_guided_client_validation()
            .build()
            .unwrap();
        let cpu_mesh = domain_mesh(cpu_client(1), "x", 1);
        let cpu_reference = ArrayReference::new(
            Array::from_host_buffer(
                &bypass_session,
                replicated_scalar_type(&cpu_mesh, DataType::F32),
                cpu_mesh.clone(),
                None,
                7.0f32.to_ne_bytes().as_slice(),
            )
            .unwrap(),
        );
        let guided_dispatcher = jit_statefully::<(), Type, Type, _>(
            |(), reference| Ok(reference.read()?),
            &bypass_session,
            CompilationOptions::new(cpu_mesh),
        );
        assert_eq!(guided_dispatcher.profile_guided_specializations(), Vec::new());
        let first_out = guided_dispatcher
            .execute_statefully_and_wait(
                (),
                Value::Reference(Reference::new(cpu_reference.clone(), bypass_session.clone())),
            )
            .unwrap();
        let Value::Array(first_out) = first_out else { panic!("stateful public output must be an array") };
        assert_eq!(read_first_shard::<f32>(cpu_client(1), &first_out), vec![7.0]);
        let second_out = guided_dispatcher
            .execute_statefully_and_wait((), Value::Reference(Reference::new(cpu_reference, bypass_session)))
            .unwrap();
        let Value::Array(second_out) = second_out else { panic!("stateful public output must be an array") };
        assert_eq!(read_first_shard::<f32>(cpu_client(1), &second_out), vec![7.0]);
        let specializations = guided_dispatcher.profile_guided_specializations();
        let [(phase, statistics)] = specializations.as_slice() else {
            panic!("expected one guided stateful specialization");
        };
        assert!(matches!(phase, ProfileGuidedOptimizationPhase::Profiling { profile_attempts: 1, .. }));
        assert_eq!(statistics.executions(), 2);
        assert_eq!(statistics.warmup_executions(), 1);
        assert_eq!(statistics.profile_attempts(), 1);
    }
}
