//! Compilation of staged programs for the XLA [`Session`](crate::Session).
//!
//! This module mirrors [`ryft_core::compilation`] with XLA array projections, boundary placement rules, caching,
//! serialization, compiler diagnostics, and profile-guided recompilation. Compilation and StableHLO export share
//! placement preparation and analysis through the [`lowering`](crate::lowering) module.
//!
//! # Entry Points and Function Handles
//!
//! [`functions`] wraps the lifecycle from [`ryft_core::compilation`] with XLA array projections and
//! [`CompilationOptions`]. [`jit`] creates a [`CompiledFunctionDispatcher`] that selects specializations from runtime
//! inputs. Its first execution of a specialization stages, lowers, and requests compilation, while warm executions
//! reuse the retained executable. [`compile`] stages and obtains a [`CompiledFunction`] for one explicit abstract
//! signature immediately. Both paths share the session's [`CompilationCache`](ryft_core::CompilationCache).
//!
//! [`stage`] returns a [`StagedFunction`] for functions that are composed into larger programs before compilation.
//! Staged functions register runtime captures in their retained capture table instead of embedding runtime arrays in
//! the IR. Runtime invocation uses [`CompiledFunctionDispatcher::execute`] or an [`ExecutableFunction`] obtained
//! through [`CompiledFunction::executable`]. [`ExecutableFunction::execute`] returns structured array outputs, and
//! [`ExecutableFunction::execute_async`] also retains the completion of the whole invocation. Staged functions,
//! compiled functions, and dispatchers can also be called from any context, which is how they compose with transforms
//! and with other compilations.
//!
//! [`jit_statefully`] and [`compile_statefully`] expose the heterogeneous boundary used by external array
//! references. Calls that bind references atomically publish read leases and pending mutation generations immediately
//! after submission, commit hidden final states without holding host mutexes through device execution, and report
//! completion failures through an [`Execution`](ryft_core::Execution).
//! [`StatefulCompiledFunctionDispatcher::execute_async`] returns that completion, and
//! [`StatefulCompiledFunctionDispatcher::execute`] waits for it before returning public outputs.
//! [`StatefulCompiledFunction`] supplies the corresponding entry points with a fixed signature.
//!
//! # Compilation Lifecycle, Placement, Caching, and Diagnostics
//!
//!   - **Domain Lifecycle (i.e., [`domains`] and [`programs`]):** [`domains`] implements
//!     [`CompilationDomain`](ryft_core::CompilationDomain) and
//!     [`CompilationCacheDomain`](ryft_core::CompilationCacheDomain) for [`Session`](crate::Session). Lowering
//!     validates the target mesh, prunes dead instructions, selects kernel custom calls, discharges references, checks
//!     data-derived dimension use, selects the Shardy partitioner or replicated execution, resolves the logical input
//!     and output boundaries, and lowers to StableHLO and Shardy MLIR as a [`LoweredProgram`]. Compilation builds a
//!     [`CompiledProgram`] through PJRT, retaining the shared [`InvocationMetadata`] contract, and integrates
//!     compilation keys, executable reuse validation, persistent caching, and multi-process artifact exchange.
//!   - **Boundary Placement Rules and Options (i.e., [`domains`] and [`options`]):** [`options`] configures compilation
//!     via [`CompilationOptions`], [`SessionCompilationOptions`], [`InputExtentBucketing`], and
//!     [`FeedbackDirectedProfile`]. [`domains`] also defines where inputs, captures, session constants, and outputs of
//!     an executable live and when executions commit their outputs. [`with_input_shardings`] applies input sharding
//!     overrides to input types before staging, lowering places captured arrays and validates placement requests
//!     against the compilation mesh, and compilation recovers compiler-chosen placements for outputs that lowering left
//!     open over auto mesh axes.
//!   - **Dispatch and Cache Keys (i.e., [`keys`]):** Three keys identify work at different levels. A [`DispatchKey`]
//!     selects a retained specialization of a dispatcher from the types and placements of its inputs. A
//!     [`CompilationKey`] is the complete canonical compilation contract of a [`LoweredProgram`], so equal keys mean
//!     that compiled artifacts are interchangeable in both in-memory and persistent caches. Eager dispatch keys map one
//!     eager operation application directly to its compiled program.
//!   - **Persistent Executable Serialization (i.e., [`persistence`]):** Serialization writes a versioned envelope
//!     consisting of a fixed magic header, the little-endian length of a JSON metadata record, that record, and the
//!     serialized PJRT executable bytes. The metadata records everything that executions need besides the native
//!     executable (i.e., the logical signature with its shared dynamic dimension variables, the mapping between logical
//!     values and executable slots, external reference states, effects, runtime requirements, shardings, the device
//!     mesh and assignment, and the identity of the target and the compiler) in stable explicit encodings rather than
//!     Rust enum discriminants. Restoration validates that metadata against the loading session and requesting lowered
//!     program before loading native bytes, rebinding the executable to the requesting program's devices when the
//!     platform identifies devices by position. Envelopes from other schemas, targets, compilers, meshes, or device
//!     assignments load as [`None`] so callers can recompile, while malformed metadata of a supported schema is an
//!     error. Canonical array signatures from persistence also feed compilation keys without diagnostic dimension
//!     variable names.
//!   - **Disk Authentication (i.e., [`authentication`]):** A private key authenticates each locally compiled executable
//!     and [kernel artifact](crate::kernels::caching) for its intended purpose and compilation key. Verification
//!     precedes decoding. Only the live compiler binding can supply a private launcher. External imports and peer
//!     exchange require a trusted source and cannot supply code to that launcher.
//!   - **Compiler Diagnostics (i.e., [`analysis`]):** [`CompilationAnalysis`] normalizes the cost and memory properties
//!     reported by PJRT for a [`CompiledProgram`] into typed fields while retaining every raw property as an
//!     [`AnalysisValue`], and [`MemoryAnalysis`] holds executable and allocator memory statistics. The
//!     [`AnalyzableCompilationDomain`](ryft_core::AnalyzableCompilationDomain) implementation of
//!     [`Session`](crate::Session) caches each analysis on its program, and [`OptimizedProgram`] exposes the backend's
//!     optimized program on explicit inspection.
//!   - **Profile-Guided Recompilation (i.e., [`profiling`]):** [`ExecutableFunction`]s returned by
//!     [`CompiledFunction::profile_guided`] mirror JAX's automatic Profile-Guided Latency Estimator flow while keeping
//!     its policy (i.e., [`ProfileGuidedOptimizationOptions`]) and its [`ProfileGuidedOptimizationPhase`] explicit.
//!     One caller at a time profiles the baseline executable while other callers keep executing without waiting,
//!     compilation runs without holding the lifecycle lock, a compatible optimized executable is installed only after
//!     compilation succeeds, and failure paths are bounded and observable through
//!     [`ProfileGuidedOptimizationStatistics`]. When the mesh of a program includes devices of several processes, every
//!     one of them profiles, and they agree through an artifact exchange (i.e., that of the distributed runtime of the
//!     session or, without one, that of the compilation cache) on the merge of their profiles and on one call at which
//!     all of them switch to the optimized executable, or all keep the baseline, because processes that executed
//!     different executables for one call could hang. Every executable specialization of a function that [`jit`]
//!     creates follows the same lifecycle on its own when the options of the function have a policy (i.e., through
//!     [`CompilationOptions::with_profile_guided_optimization`]), which [`jit`] takes from the session when they have
//!     none (i.e., one set using
//!     [`SessionBuilder::profile_guided_optimization`](crate::SessionBuilder::profile_guided_optimization)).
//!     A function that [`compile`] creates follows the lifecycle when its own options have a policy.
//!
//! # Where Compiled Functions Run
//!
//! Every function is compiled for a [`DeviceMesh`]. A *named* mesh is any mesh other than
//! [`LogicalMesh::single_device`](ryft_core::LogicalMesh::single_device) and the mesh without axes, the analogue of a
//! mesh that JAX's `set_mesh` makes current. The *anonymous* mesh of one device is the analogue of JAX's
//! `default_device`. This section is the one statement of where a call of a compiled function runs, which depends on
//! what applies the call:
//!
//!   - **Applied by a session.** This covers `call` and `call_in_context` in a session, `execute`, and the calls that
//!     eager JVP, `vmap`, and eager VJP derive from a call. On a named mesh the function runs on that mesh. Uncommitted
//!     public inputs move there, a public input committed to other devices is rejected, and the outputs are
//!     committed to that mesh, on one device too, and are not locally assigned. Combining such an output with a value
//!     committed to other devices is therefore an error, as under `jax.set_mesh`. On the anonymous mesh, uncommitted
//!     public inputs move to its device, and a committed public input selects the devices of a `call` (`execute`
//!     rejects one on another device, because it runs one executable). The outputs are committed only when a public
//!     input is or when the function requests a placement. A function compiled for the lowering session's
//!     process-local default device retains that assignment when it uses its anonymous mesh. Placement requests
//!     that name devices use a shared assignment.
//!   - **Nested.** A call inside another compiled function or inside a region of an eager operation (e.g.,
//!     `condition`) is compiled into the computation of its caller and follows it. It runs where that function or
//!     operation runs, and its outputs are committed as theirs are.
//!   - **Pullbacks.** The transposed call of the pullback of an eager VJP carries the function's mesh, with or
//!     without residuals (e.g., of `x * x` and of `x + x`). The cotangent follows the placement and commitment of
//!     the transposed call. When the recorded primal output has a named sharding, place the seed on that sharding
//!     before applying the pullback. A seed with a different logical mesh can fail type refinement before the reverse
//!     call applies its placement, even when the seed is movable or already on the same physical devices.
//!   - **Eager operations under a session mesh.** A session handle given a named mesh through
//!     [`Session::with_device_mesh`](crate::Session::with_device_mesh) places eager operations by the same rule as a
//!     call that a session applies on that mesh. Uncommitted inputs move onto the mesh, an input committed to other
//!     devices is rejected, and the outputs are committed and are not locally assigned. Calls, placements, `shard_map`,
//!     and operations whose regions request devices keep their own rules, and a region operation whose input would
//!     change the type at which its regions were traced is rejected with the remedy of placing that input on the
//!     session mesh first.
//!
//! These rules concern the public inputs that a function reads. By default, its executable does not take a public input
//! of a static shape that the function never reads (refer to [`CompilationOptions::with_keep_unused`]), so an execution
//! of it does not move such an input, does not check it against the devices of the function, and does not commit its
//! outputs because of it, whatever the placement of that input. A `call` of the function that a session applies still
//! admits and moves every public input as stated above.
//!
//! # Calling Compiled Functions
//!
//! [`StagedFunction::call`], [`CompiledFunction::call`], and [`CompiledFunctionDispatcher::call`] bind a `call`
//! operation, which carries the retained source program of the called function, in the context that their inputs belong
//! to. These inputs and outputs are the `ArrayType` leaves of a [`ProjectedContext`](ryft_core::ProjectedContext) over
//! an array IR context, which the call recovers from the first input. They are [`Array`](crate::Array)s under a
//! [`Session`](crate::Session) and [`ProjectedValue`](ryft_core::ProjectedValue)s of tracers under a trace or a
//! transform (e.g., the [`ArrayCompilationTracer`]s of an enclosing compilation). The `call_in_context` variants take
//! the array IR context explicitly, which also serves nullary functions. Every parent context is supported:
//!
//!   - An eager parent lowers the retained source on first use. When the callee requests placement, the call honors
//!     its mesh and sharding overrides. Otherwise it runs and commits its outputs as stated in
//!     [Where Compiled Functions Run](#where-compiled-functions-run). Captured arrays follow the call.
//!     [`ExecutableFunction::execute`] and [`CompiledFunctionDispatcher::execute`] run a retained executable
//!     on the devices it was compiled for. Both fixed execution and a device-pinned call require committed public
//!     inputs on the same ordered physical devices. Captures and uncommitted inputs can move to those devices.
//!     Refer to [`CallOperation`](ryft_core::CallOperation).
//!   - A staging parent (e.g., the trace of an enclosing [`compile`] or [`stage`]) records the call, and the enclosing
//!     program lowers it as part of its own computation.
//!   - Batching, differentiation, and partial evaluation parents rewrite the call through the ordinary rules of the
//!     `call` operation, so a compilation boundary does not change the meaning of these transforms. Transforms
//!     nest in any order, and a transformed call can itself be staged and compiled again.
//!
//! A call validates public inputs before applying the callee's sharding overrides. Inputs can therefore arrive
//! with different shardings on compatible devices. The call records the overrides for lowering and for transforms,
//! including overrides over auto mesh axes, which the array types alone do not record. A declared input sharding
//! also supplies its tracked placement when a public input arrives with a different one.
//!
//! A bufferless output (i.e., one of data type `Zero`) that a compiled `condition`, `scan`, or `while` returns
//! uses the sharding recorded in its type, with replication along untracked auto mesh axes. Use
//! [`CompilationOptions::with_output_shardings`] on the enclosing function to place it along those axes. The executable
//! has no output buffer from which to recover an auto sharding selected inside a branch or loop body.
//!
//! The captured runtime arrays of the called function enter the calling context through
//! [`ImportingContext`](ryft_core::ImportingContext) and become leading inputs of the call. An eager parent uses the
//! arrays directly. A root trace registers them in its own capture table, so they become captures of the enclosing
//! program rather than literals, except that the trace of a compiled function, whose captures follow its call, holds an
//! array whose type records nothing beyond replication as a session constant instead (refer to
//! `Session::capture_constant`), which its executable receives among its hidden inputs when its program uses it, so
//! that such an array takes no entry in the capture table. Transform contexts import them through their parent and then
//! treat them like constants (i.e., as replicated under batching, with a structurally zero tangent under
//! differentiation, and as known under partial evaluation).
//!
//! Lowering places captured arrays on the devices of the program, so it can communicate before the first execution.
//! Each captured array whose type records nothing beyond replication (i.e., a session constant) is placed once for each
//! destination, also when it lives on the devices of the program but lacks a local replica that another local replica
//! can supply, and every program, signature, and retention that captures it shares that copy until the array and every
//! retention of it are gone (refer to the ownership of [`RetainedArray`](crate::RetainedArray)). A capture whose type
//! records more (e.g., a split over explicit mesh axes) stays an ordinary capture of the executable, which receives it
//! as it is, so an execution on other devices than those of that capture moves it again every time, and one on its
//! devices moves nothing. A capture is placed with device work, except that a capture whose devices this process chose
//! on its own is read back whole and uploaded, and a shard whose storage the PJRT plugin cannot change on its device is
//! copied through host memory on its own. It never takes the other host round trip to which
//! [`Array::to_placement`](crate::Array::to_placement) can fall back, which only a process that owns every destination
//! device can take, so a placement that only that round trip can make (e.g., of uneven column shards that a compiled
//! reshard cannot produce) is an error for a capture. The CUDA plugin pairs the transfers between two devices by the
//! order in which they are issued (refer to
//! [`CrossHostTransferKey`](ryft_pjrt::extensions::cross_host_transfers::CrossHostTransferKey)), so processes must
//! lower functions that capture arrays on other hosts in the same order, as they must issue direct placements of arrays
//! across hosts in the same order (refer to [`Array::to_placement`](crate::Array::to_placement)).
//!
//! Some bodies are traced over constants alone (i.e., in a `TracingContext<Constant, Operation>`), such as the bodies
//! of [`rematerialize`](ryft_core::rematerialize) and [`composite`](ryft_core::composite), the custom rules of
//! composites, and the regions nested in them. Their capture tables cannot hold runtime arrays, so calls in them
//! import captures through [`ThroughSession`](crate::ThroughSession) instead. The body stages a
//! [`RetainedArray`](crate::RetainedArray) handle to each such array, which retains the array for as long as the
//! handle exists and keeps the callee closed. An eager parent resolves the handle when it lifts it, and lowering passes
//! every distinct handle of a program as a hidden input of the entry function after its captures, so the executable
//! depends only on the types of these arrays.
//!
//! A dispatcher retains only executables for its runtime specializations, so [`CompiledFunctionDispatcher::call`]
//! traces its closure again on demand into a staged specialization, which it retains in a separate cache (refer to
//! [`CompiledFunctionDispatcher::call_in_context`](ryft_core::CompiledFunctionDispatcher::call_in_context)). The
//! closure is traced with the named axes and default mesh of the calling context, which also key the staged
//! specialization, so that it resolves named batch and mesh axes (e.g., through [`AxisIndex`](ryft_core::AxisIndex))
//! as it would if it were inlined. A call neither lowers nor compiles anything itself.
//!
//! # Transforming Compiled Functions
//!
//! [`CompiledFunction::batch`], [`CompiledFunction::gradient`], and [`CompiledFunction::jvp`] are thin conveniences.
//! Each stages the corresponding [`ryft_core`] transform around a `call` of the function and compiles the result
//! through the ordinary lifecycle, so the derived function is itself transformable and the captures of the original
//! function become its captures. [`CompiledFunction::batch`] requires an explicit static batch extent. Runtime extents
//! are available by calling [`batch`](ryft_core::batch) inside a function that is staged with the extent as an
//! input.
//!
//! General transforms call compiled functions from their closures. Over array IR [`Value`](crate::Value)s, the ordinary
//! [`batch`](ryft_core::batch) and [`differentiate_at`](ryft_core::differentiate_at) entry points apply directly, and
//! their closures pass the `ArrayType` projections of their leaves (refer to
//! [`ValueProjection`](ryft_core::ValueProjection)) to the call. Over [`Array`](crate::Array)
//! or [`ArrayCompilationTracer`] leaves, those entry points transform the
//! [`ProjectedContext`](ryft_core::ProjectedContext) itself, whose operation family has no call operation, so their
//! closures cannot call compiled functions. [`batch_in_parent`](ryft_core::batch_in_parent) and
//! [`differentiate_in_parent_at`](ryft_core::differentiate_in_parent_at) instead run the transform in the array IR
//! parent of those leaves, hand the closure projected leaves, and project the results back. The reusable
//! [`ParentPushforward`](ryft_core::ParentPushforward) and [`ParentPullback`](ryft_core::ParentPullback) results
//! project at every application as well. Jacobians and Hessians are available on both routes. Reusable derivative
//! results also apply in descendant contexts of the context that built them through their `apply_in_context`
//! functions (e.g., under [`batch`](ryft_core::batch) inside the same compilation), which import their residuals the
//! way calls import captures.
//!
//! # Limitations
//!
//!   - A compiled function called inside a [`shard_map`](fn@ryft_core::shard_map) body cannot capture runtime arrays,
//!     because the body is traced as a fresh program whose captures `shard_map` rejects with
//!     [`ProgramError::DiscardedCaptures`](ryft_core::ProgramError::DiscardedCaptures). Session constants cannot
//!     appear in a `shard_map` body either, because `sdy.manual_computation` bodies are isolated from the arguments of
//!     the entry function. The `shard_map` operation also rejects batching with a dynamic batch extent, with or without
//!     a compilation boundary.
//!   - Batching that stores batched values into a shared (i.e., unbatched) external reference is rejected, exactly as
//!     it is without a compilation boundary. The external reference section below describes the rest of the stateful
//!     surface.
//!
//! # External Reference ABI
//!
//! Reference lowering opens each external reference as an ordinary array input. A read-only reference has no hidden
//! output. A mutated reference gains one hidden final state output after the public output prefix, and the runtime
//! commits that value atomically into the same reference after execution. The entry argument also receives a
//! `tf.aliasing_output` relation to the hidden output. That relation is a non-semantic may-alias hint. It permits, but
//! never requires, backend buffer reuse, and it never promises physical in-place mutation. Reference state inputs are
//! themselves never donated, so each reference retains the snapshot it passed in, and correctness always comes from
//! committing the returned final value. Read snapshots and retained initializers consequently remain immutable even
//! when a backend chooses to reuse storage.
//!
//! Calls reject unsupported state before launch. The admitted boundary is device memory state on a mesh in which the
//! calling process participates (i.e., every device is visible to its client under the process that owns it, and at
//! least one is addressable by this process). Static references may be replicated or sharded with identical input and
//! final state sharding. Finite bounded dynamic references must be read-only and replicated, and they are admitted only
//! on a fully addressable, single-process mesh. Over a mesh that spans processes (i.e., multi-host execution), every
//! process calls with its own reference over the same mesh, binds and commits only its addressable shards, and so each
//! process commits its own part of the final state. As for any multi-controller output, a failure on one process does
//! not roll back the commits of the others. Zero space, host memory, unbounded dynamic, dynamic non-replicated, input
//! bucketed, foreign or unknown device, non-participating mesh, and bounded dynamic mutation cases are rejected.
//! Reference inputs must be distinct root handles. Internal accesses carry transform paths and dynamic indices,
//! which discharge rewrites as array operations before compilation. Views are not separate program values and cannot
//! cross this boundary.
//!
//! # Stateful Call Shape
//!
//! ```text
//! compile_statefully(|(state, update)| {
//!     old = state.swap(update)
//!     return old
//! })
//!
//! execute((reference, update))
//!     -> execute(array(reference), update)
//!     -> receive(old, hidden_final_state)
//!     -> commit hidden_final_state into reference
//!     -> return old
//!
//! StatefulCompiledFunction::compile(
//!     |_, captures, input| captures[0].add_update(input),
//!     captures = [reference],
//! )
//! execute(input)
//!     -> lift reference as the leading executable input
//!     -> commit its hidden final state through the same transaction
//! ```
//!
//! Captured references use the same protocol after capture lifting and cannot also appear as public inputs. Calls
//! that use the same mutable reference chain their generations through dependencies, while read-only calls publish
//! leases and may overlap. Dropping an [`Execution`](ryft_core::Execution) does not cancel work. Awaiting
//! it reports a failure of the whole invocation. A failure between the submission handoff and the commit of the hidden
//! state replacements poisons the complete affected mutation group, so later reference access cannot silently observe
//! stale state. Poisoning is terminal there because no buffer can be proven current after that boundary, and recovery
//! requires constructing a new reference from independently trusted state. Once the hidden final state replacements are
//! committed, the pending generations are disarmed, so a later failure (e.g., in public output reconstruction) surfaces
//! as an ordinary error while the committed reference state stays valid.
//!
//! Local references, including local views and references inside supported conditions, bounded loops, scans, and
//! nested calls, use the ordinary [`jit`] or [`compile`] surface. They are discharged to array SSA before StableHLO
//! lowering and do not change the public ABI. Batching and automatic differentiation of local references likewise
//! discharge first. Rematerialization recomputes local reference lifecycles inside its body, saves reads of external
//! references, and never recomputes their mutations. Automatic differentiation of external references (e.g.,
//! `value_and_gradient`, `linearize`, or `jvp` with reference tangents) and batching over mapped references, or over
//! shared references that are only read, behave inside [`compile_statefully`] and [`jit_statefully`] exactly as they
//! do without a compilation boundary, including around nested calls of functions that take references. Batching that
//! stores batched values into a shared reference is rejected on both paths. References in custom derivative rules and
//! preserved references outside the experimental kernel boundary are rejected explicitly.

use std::fmt::{Display, Formatter};

use ryft_core::{CALL_OPERATION_NAME, Device, DeviceMesh, PLACE_OPERATION_NAME};

pub mod analysis;
pub mod authentication;
pub mod domains;
pub mod functions;
pub mod keys;
pub mod options;
pub mod persistence;
pub mod profiling;
pub mod programs;

pub use analysis::{AnalysisValue, CompilationAnalysis, MemoryAnalysis};
pub use domains::with_input_shardings;
pub use functions::{
    ArrayCompilationTracer, CompiledFunction, CompiledFunctionDispatcher, ExecutableFunction, StagedFunction,
    StatefulCompiledFunction, StatefulCompiledFunctionDispatcher, compile, compile_statefully, infer_output_types, jit,
    jit_statefully, stage,
};
pub use keys::{CompilationKey, DispatchKey};
pub use options::{
    CompilationOptions, ExtentBucketing, FeedbackDirectedProfile, InputExtentBucketing, SessionCompilationOptions,
};
pub use profiling::{
    ProfileGuidedOptimizationOptions, ProfileGuidedOptimizationPhase, ProfileGuidedOptimizationStatistics,
};
pub use programs::{CompiledProgram, InvocationMetadata, LoweredProgram, OptimizedProgram, OptimizedProgramFormat};

/// Errors from validating compilation [`CompilationOptions`] and program boundaries, checking executable compatibility,
/// encoding or restoring compilation artifacts, and interpreting [`CompilationAnalysis`].
#[derive(Clone, Debug, PartialEq, Eq, Hash, thiserror::Error)]
pub enum CompilationError {
    #[error("invalid compilation options: {reason}")]
    InvalidOptions { reason: String },

    #[error("unsupported XLA reference ABI: {reason}")]
    UnsupportedReferenceAbi { reason: String },

    #[error("invalid {side} sharding count; expected {expected} but got {actual}")]
    ShardingCountMismatch { side: BoundarySide, expected: usize, actual: usize },

    #[error("invalid donation flag count; expected {expected} but got {actual}")]
    DonationFlagCountMismatch { expected: usize, actual: usize },

    #[error(
        "the sharding of {position} splits dimension {dimension} of extent {extent} into {shard_count} shards, but \
         the boundary of an executable requires shards of equal extent, while XLA pads the last shards of an uneven \
         split"
    )]
    UnevenBoundarySharding { position: BoundaryPosition, dimension: usize, extent: usize, shard_count: usize },

    #[error("device {device} is not visible to the compilation target")]
    UnknownTargetDevice { device: Device },

    #[error(
        "cannot `{}` a value on the devices [{}] of mesh `{}` inside a program compiled for the devices [{}] of mesh \
         `{}`",
        PLACE_OPERATION_NAME,
        .target.devices().iter().map(ToString::to_string).collect::<Vec<_>>().join(", "),
        .target.logical_mesh(),
        .program_mesh.devices().iter().map(ToString::to_string).collect::<Vec<_>>().join(", "),
        .program_mesh.logical_mesh(),
    )]
    PlacementMeshMismatch { target: DeviceMesh, program_mesh: DeviceMesh },

    #[error(
        "cannot `{}` a value on the device {} inside a program compiled for the devices [{}] of mesh `{}`",
        PLACE_OPERATION_NAME,
        .device,
        .program_mesh.devices().iter().map(ToString::to_string).collect::<Vec<_>>().join(", "),
        .program_mesh.logical_mesh(),
    )]
    PlacementDeviceMismatch { device: Device, program_mesh: DeviceMesh },

    #[error(
        "cannot `{}` a function compiled for the devices [{}] of mesh `{}` inside a program compiled for the devices \
         [{}] of mesh `{}`",
        CALL_OPERATION_NAME,
        .callee.devices().iter().map(ToString::to_string).collect::<Vec<_>>().join(", "),
        .callee.logical_mesh(),
        .program_mesh.devices().iter().map(ToString::to_string).collect::<Vec<_>>().join(", "),
        .program_mesh.logical_mesh(),
    )]
    CalleeMeshMismatch { callee: DeviceMesh, program_mesh: DeviceMesh },

    #[error("incompatible XLA executable: {reason}")]
    IncompatibleExecutable { reason: String },

    #[error(
        "incompatible XLA executable: executable {side} {index} uses memory kind `{actual}` but its type declares \
         `{expected}`"
    )]
    ExecutableMemoryKindMismatch { side: BoundarySide, index: usize, expected: String, actual: String },

    #[error("feedback-directed profile collection failed: {reason}")]
    ProfileCollectionFailed { reason: String },

    #[error("failed to encode compilation data: {reason}")]
    EncodingFailed { reason: String },

    #[error("invalid persistent XLA executable: {reason}")]
    InvalidPersistentExecutable { reason: String },

    #[error("invalid XLA compilation analysis: {reason}")]
    InvalidAnalysis { reason: String },
}

/// The input or output side of a compiled program's boundary.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum BoundarySide {
    /// Inputs to the program.
    Input,

    /// Outputs from the program.
    Output,
}

impl Display for BoundarySide {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Input => formatter.write_str("input"),
            Self::Output => formatter.write_str("output"),
        }
    }
}

/// A value whose sharding is checked at the program boundary. Each index is zero-based within its own group.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum BoundaryPosition {
    /// An input in the public signature.
    Input(usize),

    /// An output in the public signature.
    Output(usize),

    /// An explicit capture of the program.
    Capture(usize),

    /// An array retained as a session constant.
    RetainedArray(usize),
}

impl BoundaryPosition {
    /// Classifies the logical input at `index` in a signature whose first `capture_count` entries are captures.
    /// Public input indices start at zero after the capture prefix.
    #[inline]
    pub(crate) fn from_logical_input(index: usize, capture_count: usize) -> Self {
        match index.checked_sub(capture_count) {
            Some(index) => Self::Input(index),
            None => Self::Capture(index),
        }
    }
}

impl Display for BoundaryPosition {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Input(index) => write!(formatter, "input {index}"),
            Self::Output(index) => write!(formatter, "output {index}"),
            Self::Capture(index) => write!(formatter, "capture {index}"),
            Self::RetainedArray(index) => write!(formatter, "retained array {index}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use ryft_core::{
        ArrayType, CompilationDomain, DataType, Device, FlatProgram, Memory, Place, Placeholder, ProgramBuilder,
        ReferenceReadOperation, ReferenceType,
    };

    use crate::compilation::functions::{StagedFunction, stage};
    use crate::compilation::options::CompilationOptions;
    use crate::compilation::programs::CompiledProgram;
    use crate::sessions::tests::program_array;
    use crate::{Array, Constant, Operation, Session, Type, Value};

    use super::*;

    /// Sessions that share native code on the same device while differing in whether they assign that device locally
    /// or as a shared mesh.
    pub(super) struct OutputAssignmentFixture {
        /// Second addressable device selected by both session handles.
        device: Device,

        /// Session handle whose default device is [`Self::device`], so outputs without fixed placement are locally
        /// assigned.
        local: Session,

        /// Session handle whose explicit device mesh is [`Self::device`], so outputs are shared across processes.
        shared: Session,
    }

    impl OutputAssignmentFixture {
        /// Creates a fixture on the second addressable device of `session`.
        pub(super) fn new(session: &Session) -> Self {
            let device = session.addressable_devices().unwrap()[1];
            let local = session.with_default_device(device).unwrap();
            let shared = session.with_device_mesh(local.device_mesh().unwrap().clone());
            Self { device, local, shared }
        }

        /// Returns the device that both session handles target.
        pub(super) fn device(&self) -> Device {
            self.device
        }

        /// Returns the session handle that assigns [`Self::device`] locally as its default device.
        pub(super) fn local(&self) -> &Session {
            &self.local
        }

        /// Returns the session handle that shares [`Self::device`] as its explicit device mesh.
        pub(super) fn shared(&self) -> &Session {
            &self.shared
        }

        /// Stages a scalar placement that either names [`Self::device`] explicitly or only names device memory. Both
        /// lower to the same module and commit their output while differing in [`OutputDeviceAssignment`](super::programs::OutputDeviceAssignment).
        pub(super) fn stage(&self, places_on_device: bool) -> StagedFunction<ArrayType, ArrayType> {
            let device = self.device;
            stage::<ArrayType, ArrayType, _>(
                move |input| {
                    if places_on_device {
                        input.place(&device, None).unwrap()
                    } else {
                        input.place(&Memory::Device, None).unwrap()
                    }
                },
                ArrayType::scalar(DataType::F32),
                CompilationOptions::new(self.local.device_mesh().unwrap().clone()),
            )
            .unwrap()
        }

        /// Uploads an uncommitted `4.0f32` scalar through `caller`.
        pub(super) fn upload(caller: &Session) -> Array {
            Array::from_host_buffer(caller, ArrayType::scalar(DataType::F32), None, None, 4.0f32.to_ne_bytes()).unwrap()
        }

        /// Asserts that `output` lives committed on [`Self::device`] with the expected `locally_assigned` flag and
        /// `4.0f32` value.
        pub(super) fn assert_output(&self, output: &Array, locally_assigned: bool) {
            assert_eq!(output.mesh().devices(), &[self.device]);
            assert!(output.is_committed());
            assert_eq!(output.is_locally_assigned(), locally_assigned);
            assert_eq!(output.copy_to_host_bytes().unwrap(), 4.0f32.to_ne_bytes());
        }

        /// Executes `program` through `caller` on a freshly uploaded scalar and checks the output assignment.
        pub(super) fn execute(&self, caller: &Session, program: &CompiledProgram, locally_assigned: bool) {
            let outputs = caller.execute(program, vec![Value::Array(Self::upload(caller))]).unwrap();
            self.assert_output(program_array(&outputs[0]), locally_assigned);
        }
    }

    /// Builds a flat program that reads and returns one externally supplied reference.
    pub(super) fn external_reference_read_program(referent_type: ArrayType) -> FlatProgram<Session> {
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let reference = builder.add_input(Type::Reference(ReferenceType::new(referent_type)));
        let output =
            builder.add_instruction(ReferenceReadOperation::new(), Vec::new(), vec![reference], None).unwrap()[0];
        builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])
            .unwrap()
    }

    #[test]
    fn test_boundary_position_from_logical_input() {
        assert_eq!(BoundaryPosition::from_logical_input(1, 2), BoundaryPosition::Capture(1));
        assert_eq!(BoundaryPosition::from_logical_input(2, 2), BoundaryPosition::Input(0));
        assert_eq!(BoundaryPosition::from_logical_input(4, 2), BoundaryPosition::Input(2));
    }
}
