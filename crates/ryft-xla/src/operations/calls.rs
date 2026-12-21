//! Lowering and eager application of the calls of other functions inside programs. A call of a staged program is a
//! [`CallOperation`], and a call of an exported function is an [`ExportedCallOperation`] of this crate.
//!
//! # Calls of Staged Programs
//!
//! Lowering and eager application of [`CallOperation`], the staged call of a flat program, whose payload, boundary,
//! type rule, and transform rules `ryft-core` owns (refer to the documentation of [`CallOperation`] for the boundary
//! of a call and how program transforms keep it). A call whose callee names no devices runs where
//! [Where Compiled Functions Run](crate::compilation#where-compiled-functions-run) states, which is that an
//! application by a session reads the mesh of its function (refer to [`CallOperation::function_mesh`]) and that a
//! nested call follows its caller. Each entry point of this crate honors the boundary of a call as follows:
//!
//!   - Lowering constrains the inputs and the outputs that have overrides where the call executes, as an execution of
//!     the function annotates its inputs and outputs, and the module declares the mesh of these constraints. Compiling
//!     a caller for other devices than those of a call that names devices, or for the replicas of a bounded dynamic
//!     program while an override splits a value, fails with an exact error. Lowering emits each callee inline or, when
//!     it occurs more than once, as a call of one shared private `func.func`.
//!   - Eager dispatch and eager interpretation prepare each application once. Preparation admits its inputs as an
//!     execution does (their client, their committed devices, and their reduction state), selects the devices, moves
//!     captures and uncommitted inputs to them, and applies the input and output sharding overrides. It records whether
//!     the inputs commit the outputs and whether this process alone chose their devices. Every other input is placed as
//!     the executable of the callee places it, which is as the callee input type records for a function compiled for
//!     its input types (replicated for a type without a sharding), and as the input is for a call of a `jit`
//!     dispatcher, whose executables are specialized for the placements of their inputs.
//!   - A call commits its outputs when it names devices, when its callee requests any placement (including one that
//!     only moves a value to another memory), runs on multiple devices, has a committed public input, or is applied by
//!     a session on the named mesh of its function.
//!
//! # Calls of Exported Functions
//!
//! Calls of exported functions inside traces, which are the Ryft analogue of calling a deserialized
//! [`jax.export.Exported`](https://docs.jax.dev/en/latest/export/export.html) function inside another function.
//!
//! [`ExportedFunction::call`] binds an [`ExportedCallOperation`] in the context of its inputs, so an exported function
//! runs eagerly on the arrays of a [`Session`], is staged into a function that a session compiles, and composes with
//! the transforms that the operation supports. The operation carries the [`ExportedFunction`] itself, and its lowering
//! imports the StableHLO module of that function into the module of the caller:
//!
//!   - Each function of the exported module becomes a private function of the module of the caller, under the symbol
//!     `exported` for the entry function `main` and `exported.<name>` for the others, with a numeric suffix when the
//!     module of the caller already holds that symbol. The calls of one exported function in a module share these
//!     private functions, which lowering keys by the digest of the exported function, and the entry function `main` of
//!     the exported module is validated against the contract of the exported function before it is imported. The mesh
//!     of the exported module is not imported, because the shardings of its functions refer to the mesh of the caller,
//!     which must have the topology of the logical mesh of the exported function.
//!   - The call passes the hidden inputs of the exported function, followed by the public inputs that the exported
//!     module reads, the `i32` extent of each bounded dynamic dimension of these inputs, the ordered I/O token of the
//!     caller when the exported function has ordered effects, and the index of the platform that the caller is lowered
//!     for when the exported function was exported for several platforms. When Shardy partitions the exported module,
//!     the inputs and the outputs of the call are constrained to the shardings that the exported function records.
//!   - The operation takes the hidden inputs as its leading inputs, which [`ExportedFunction::call`] lifts as
//!     [`HostConstant`](crate::HostConstant)s. Lowering passes every host constant of a program to its executable as a
//!     hidden input, as it passes a retained array, so the data of a hidden input never becomes a literal of the module
//!     of the caller. Compiling the caller uploads each host constant onto the mesh of the caller with its recorded
//!     sharding, once for every function compiled on that mesh, an eager call uploads it once onto the default mesh of
//!     its session (or onto the recorded logical mesh over the first devices of the session when the session has no
//!     default mesh of that topology), a function that the module shares between calls receives it as a trailing
//!     argument, the body of a manual region receives it as a replicated operand of its manual computation, and
//!     exporting the caller records its host value as a hidden input of the caller without reading it back.
//!   - A public input with bounded dynamic dimensions is cast to its exported input type and passed at the static shape
//!     of its bounds, with its padding set to zeros, as an execution of the exported function receives it. The call
//!     returns the `i64` extent of each bounded dynamic dimension of the outputs after their arrays, which is set on
//!     each output again before the output is cast to the output type of the call. A caller whose own types are static
//!     but that calls a bounded dynamic exported function is a bounded dynamic program, which Shardy does not
//!     partition, because the module of the exported function becomes part of its module.
//!   - The ordered I/O token that the call returns becomes the ordered I/O token of the caller, so the ordered effects
//!     of the exported function stay in program order with those of the caller.
//!
//! An eager call lowers and compiles the one instruction program of the call like any other eager operation.
//!
//! ## Transforms
//!
//! An exported function is opaque, so the operation has only the rules that hold for any function. Partial evaluation
//! folds a call whose inputs are all known when its parent can execute it and residualizes it otherwise, batching binds
//! a call whose inputs are all replicated unchanged and rejects a mapped input, and forward mode replays a call whose
//! tangents are all zero and rejects a live tangent. The operation is not linear, so it has no transposition rule.
//! Reverse mode differentiation is supported for the functions that were exported with a positive Vector-Jacobian
//! Product (VJP) order, because [`ExportedFunction::call`] then binds the operation inside a
//! [`composite`](ryft_core::composite) whose reverse mode rule calls the exported VJP.
//!
//! ## Limitations
//!
//! A call inside a manual region (e.g., the body of a `shard_map`) runs the exported module once per device on the
//! local shards of the region, through the import that a call outside the region uses, and its boundary constraints
//! name only the free mesh axes of the region. Lowering accepts such a call only when Shardy partitions the exported
//! module, when no sharding that the exported function records for its inputs, outputs, and hidden inputs and no
//! sharding in its module names a mesh axis that the region binds, when the module holds no manual computation, and
//! when the function has no I/O effects and no assertions, whose host callbacks a partitioned export wraps in manual
//! computations of its own. Every other call inside a manual region is rejected with the reason. A function exported
//! for one device cannot be called once per shard of a region over another mesh either, because the mesh of an
//! exported function must have the topology of the mesh of its caller, inside a region as outside of it.
//!
//! The uploads of a hidden input live as long as the exported function or a program that holds it, and an eager call
//! whose public inputs are committed to other devices than those of the upload moves the hidden input to them on every
//! call. A call inside a manual region receives the whole hidden input on every device, as the hidden input of a
//! function that the region calls is replicated over the manual axes of the region. The assertions of an exported
//! function are ordered among themselves but not with the assertions of the caller. A module that Shardy partitions can
//! only be called from a module that Shardy partitions too, which lowering does not check, so such a call from a plugin
//! without Shardy fails when the caller is compiled. A function exported with a positive Vector-Jacobian Product (VJP)
//! order is called through a composite, whose interaction with the ordered effects of the function is not verified.
//! Each call of a function that defines dimensions in its outputs has its own fresh dimensions, so the eager calls
//! of such a function miss the eager dispatch cache of their session.

use std::borrow::Cow;
use std::collections::hash_map::Entry;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::fmt::Display;
use std::hash::{Hash, Hasher};
use std::rc::Rc;
use std::sync::Arc;

use ryft_core::macros::{check_count, impl_differentiable_operation, impl_reference_dischargeable_operation};
use ryft_core::{
    Array as CoreArray, ArrayIrBatch, ArrayIrBatchingPolicy, ArrayType, ArrayTypeRefinements, AtomId, AttachedRegions,
    BatchableOperation, BatchingContext, BatchingDriver, BatchingError, CALL_OPERATION_NAME, CallOperation,
    CallTypeBindings, CompositeKey, ConstantOperation, Context, CustomCallOperation, DataType, Device, DeviceMesh,
    DifferentiationDual, EagerContext, EffectClass, EffectClasses, Effects, FillLikeOperation, FlatProgram, GatherMode,
    GatherOperation, InterpretableOperation, InterpretationDriver, LogicalMesh, Operation as CoreOperation,
    OperationFormatter, Parameterized, PartiallyEvaluatableOperation, Program, ProgramError, Region as CoreRegion,
    RegionId, RegionInterface, RegionPlacementRequests, RegionRef, RegionRole, ShardMapOperation, Sharding, Transform,
    TransformArtifact, Type as CoreType, TypeError, TypeIdentityRenaming, TypeRefinements, Typed, TypedProgram,
    Value as CoreValue,
};
use ryft_mlir::dialects::{func, stable_hlo};
use ryft_mlir::{
    Block, BlockRef, Context as MlirContext, DialectHandle, LocationRef, Operation as MlirOperation, SymbolTable,
    SymbolVisibility, Type as MlirType, TypeAndAttributes, Value as MlirValue, ValueAndAttributes, ValueRef,
};

use crate::compilation::domains::commits_public_outputs;
use crate::execution::{validate_committed_input_devices, validate_input_reduction};
use crate::lowering::contexts::{PrivateFunctionBody, PrivateFunctionProgram, ProgramLoweringContext};
use crate::lowering::programs::{
    CallTraversal, ProgramInlineLoweringExtension, ProgramLoweringAnalysisExtension, ProgramSessionConstants,
    RegionLoweringExtension, RegionPlacementRequestsExtension, RegionReadAnalysis,
};
use crate::lowering::rules::LoweringRules;
use crate::operations::control_flow::lowered_effect_classes;
use crate::operations::sharding::constrain_sharding::lower_declared_sharding_constraint;
use crate::{
    Array, ArrayTypeLoweringExtension, Constant, Error, ExportError, ExportedFunction, LowerableOperation,
    LoweringContext, LoweringError, OpenDimensions, Operation, PhysicalStoragePadding, ProgramLoweringOperation,
    Session, Type, TypeLoweringExtension, Value,
};

impl InterpretableOperation<Session> for CallOperation<Type> {
    #[inline]
    fn interpret<D: InterpretationDriver<Session>>(
        &self,
        context: &Session,
        driver: &D,
        inputs: &[Value],
    ) -> Result<Vec<Value>, ProgramError> {
        // Eager interpretation of a staged `call` operation over concrete `Array`s. Every route that runs a call on
        // a session reaches `Session::bind`, which compiles the callee whole through the eager dispatch cache of the
        // session and executes it on its PJRT client. Interpreting a program on a session (e.g., the pullbacks of eager
        // `vjp` and `grad`, partial evaluation with an eager known side, or the body of a composite whose inputs refine
        // its traced types) binds each of its instructions, nested calls included, through `Context::bind`. This rule
        // only runs when a caller applies the operation directly, and it hands the call to the bind channel of the
        // driver, so that it runs exactly as a call that the session binds itself (i.e., with the same placement
        // decision, compiled program, and outputs). The callee is copied into an owned program for that bind,
        // because the driver only lends a view of it.
        let regions = AttachedRegions::Owned(driver.region_programs());
        driver.bind(context, Operation::Call(self.clone()), regions, inputs)
    }
}

impl LowerableOperation for CallOperation<Type> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[Type],
        output_types: &[Type],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        // A call of a compiled function places the values that cross the boundary of its callee as
        // the effective boundary shardings of that boundary request (i.e., its sharding overrides,
        // refer to `CallOperation::with_boundary`, and the placements of the inputs without one, refer to
        // `CallOperation::boundary_input_sharding`), as an execution of the function places its inputs and outputs.
        // The overrides are applied at the call site, as constraints on the inputs and on the outputs of the call,
        // rather than as annotations of the callee, because the callee may be inlined or shared with calls that carry
        // other overrides. Each constraint is the sharding with which the function annotates its own boundary, and it
        // is closed over auto mesh axes, so that a replicated override stops the compiler from splitting the value,
        // like the replicated output of an execution. An effective input sharding without an override that the input
        // type already has is not constrained again, unless the mesh has auto axes, along which the input type cannot
        // show where the input is.
        self.validate_region_count(context.regions().len())?;

        let callee_interface = context.regions()[0].interface();

        check_count!("input", input_values, input_types.len(), ProgramError);
        check_count!("input", input_types, callee_interface.input_types().len(), ProgramError);
        check_count!("output", output_types, callee_interface.output_types().len(), ProgramError);

        // An unread callee input receives a local placeholder. This also bypasses its input sharding constraint.
        let unread = if self.capture_count() != 0 || self.prunes_unused_inputs() {
            context.regions()[0].entry_region_ref().unread_call_inputs(
                self.capture_count(),
                self.prunes_unused_inputs(),
                &mut context.program().read_analysis(),
            )
        } else {
            None
        };

        let input_values = input_values
            .iter()
            .zip(input_types)
            .enumerate()
            .map(|(index, (&value, r#type))| {
                let Type::Array(actual) = r#type else { return Ok(value) };
                if unread.as_deref().is_some_and(|unread| unread.get(index).copied().unwrap_or(false)) {
                    return actual.lower_i64_splat(0, &mut context.block(), context.location());
                }

                let declared = &context.regions()[0].interface().input_types()[index];

                // The callee receives the input as its entry function holds an argument that arrives at the boundary
                // sharding, with the reduction state over auto mesh axes that an override may state completed. An input
                // is a value of the caller, which never carries such a state, because the entry of the outermost
                // program completes it or admission rejects it, so the constraint neither introduces nor completes
                // a reduction over auto mesh axes, of any kind. Only the outputs of a call can still introduce one.
                let Some(sharding) =
                    self.boundary_input_sharding_constraint(index, actual, declared).map(Cow::into_owned)
                else {
                    return Ok(value);
                };

                lower_boundary_constraint(context, value, r#type, &sharding.without_auto_reduction_axes())
            })
            .collect::<Result<Vec<_>, Error>>()?;

        let (mut block, mlir_context, location) = (context.block(), context.mlir_context(), context.location());
        let regions = context.replace_regions(Vec::new());
        let [callee] = regions.as_slice() else { unreachable!("validated call region count") };

        // An input whose type refines the callee input type (e.g., with a static extent for a bounded dynamic one)
        // enters the callee at the type of the callee input, and an output leaves it at the refined type of the call.
        // Neither conversion checks anything, because the call has accepted its inputs and the callee computes its
        // outputs from them. Only shapes are converted. A difference in sharding alone (i.e., in placement, or in
        // manual variation that a call in a `shard_map` body passes on to its outputs) lowers to nothing, because
        // the call accepts only inputs whose values the callee input types describe.
        let callee_input_types = callee.input_types();
        let input_values = input_values
            .iter()
            .zip(input_types.iter().zip(callee_input_types.iter()))
            .map(|(&value, (r#type, declared))| match r#type == declared {
                true => Ok(value),
                false => r#type.lower_cast(value, declared, &mut block, mlir_context, location),
            })
            .collect::<Result<Vec<_>, Error>>()?;

        // Pure callees can share a private function. Effectful callees inline and thread the caller's tokens.
        let capture_count = self.capture_count();
        let output_values = if let Some(outputs) = lower_shared_call(context, callee, capture_count, &input_values)? {
            outputs
        } else {
            if input_values.len() < capture_count {
                // The first missing capture is the next unbound input in the lifted prefix.
                return Err(Error::Lowering(LoweringError::MissingCapturedConstant { index: input_values.len() }));
            }

            // The call's lifted capture count identifies its prefix independently of nested capture namespaces.
            // The callee binds those inputs and inherits the caller's session constants.
            let mut captured_values = input_values[..capture_count].to_vec();
            captured_values.extend_from_slice(context.session_constant_values());
            let caller_captured_values = context.replace_captured_values(captured_values.into());
            let outputs = callee.lower_inline(context, &input_values);
            context.replace_captured_values(caller_captured_values);
            outputs?
        };

        output_values
            .into_iter()
            .zip(callee.output_types().iter().zip(output_types))
            .map(|(value, (declared, r#type))| match declared == r#type {
                true => Ok(value),
                false => declared.lower_cast(value, r#type, &mut block, mlir_context, location),
            })
            .collect::<Result<Vec<_>, Error>>()?
            .into_iter()
            .zip(output_types)
            .enumerate()
            .map(|(index, (value, r#type))| match self.output_sharding(index) {
                Some(sharding) => lower_boundary_constraint(context, value, r#type, sharding),
                None => Ok(value),
            })
            .collect()
    }
}

/// Resolves the executable input placement of a [`CallOperation`] during eager dispatch.
pub(crate) trait CallOperationExtension {
    /// Returns the placement that the executable of an eager call must give callee input `index`, which receives
    /// `array` for a callee input of type `declared`. This is the effective boundary sharding of the input when the
    /// call has one. Otherwise, for a call that a program transform created or that keeps its input placements, it is
    /// the runtime sharding of `array`, because such a call leaves that input where it is and its executable must not
    /// move it to the placement that its traced input type would give it. A `jit` dispatcher lets a relocatable input
    /// follow the call, because its executions also ignore that input's placement when specializing. Returns [`None`]
    /// for any other input, whose placement the executable chooses by its own rule.
    fn eager_input_placement(&self, index: usize, array: &Array, declared: &Type) -> Option<Sharding>;
}

impl CallOperationExtension for CallOperation<Type> {
    fn eager_input_placement(&self, index: usize, array: &Array, declared: &Type) -> Option<Sharding> {
        if let Some(sharding) = self.boundary_input_sharding(index, &array.r#type(), declared) {
            return Some(sharding.into_owned());
        }
        let keeps_placement = self.keeps_input_placements() && array.relocatable_type().is_none();
        (self.derived_input_shardings().is_some() || keeps_placement).then(|| array.sharding().clone())
    }
}

/// Inputs and placement prepared for one eager call by [`PreparedEagerCall::for_call`].
/// [`Session::bind`] uses the prepared inputs and placement to match an execution of the callee. Partial evaluation
/// sees only types, so it forwards an input through the call only when eager preparation would leave it unchanged
/// for every input consistent with those types.
pub(crate) struct PreparedEagerCall<'o> {
    /// Logical inputs, with the inputs retained by the executable admitted and placed on [`Self::mesh`] as an
    /// execution of the callee places them. Omitted inputs keep their original values and placement.
    inputs: Cow<'o, [Value]>,

    /// Devices on which the application runs, borrowed from the input that selected them when one did. An eager call
    /// compiles its callee for these devices.
    mesh: Cow<'o, DeviceMesh>,

    /// Whether every output of the application is committed, which is when a public input is committed or when the
    /// callee commits its public outputs on [`Self::mesh`] (i.e., when the call requests a placement, runs on more than
    /// one device, or runs on the named mesh of its function, refer to [`commits_public_outputs`]), as the executable
    /// of the callee commits them.
    committed: bool,

    /// Whether this process alone chose [`Self::mesh`], which every output of the application states.
    locally_assigned: bool,

    /// One flag for each callee input that the executable omits, or [`None`] when every input is retained.
    unread_inputs: Option<Arc<[bool]>>,
}

impl<'o> PreparedEagerCall<'o> {
    /// Prepares `inputs` for `call` of `callee` by `session`. This admits and places the inputs that the executable
    /// retains and records the selected mesh, whether the outputs are committed, and whether this process alone chose
    /// the devices. The placement rules below apply to retained inputs.
    ///
    ///   - Every retained input must belong to the client of `session`.
    ///   - A call whose callee names devices runs on them. Its committed public inputs must already be on them, and
    ///     every input is placed there as its effective boundary sharding requests, or keeps its sharding when the mesh
    ///     topologies agree and is replicated otherwise. Its devices are named for every process, so they are not
    ///     locally assigned.
    ///   - A call runs on the mesh of its function (refer to [`CallOperation::with_function_mesh`]) in the same way
    ///     when that mesh is named and commits its outputs. On the anonymous mesh of one device, it does so only when
    ///     no public input is committed, as JAX runs a `jit` function under `default_device`, with uncommitted outputs,
    ///     and a committed public input selects the devices as below. The session prepares the call it applies. A call
    ///     nested in its callee, or in a region of another eager operation (e.g., `condition`), is compiled into the
    ///     computation of that call or operation and runs where it runs, as a nested call runs where its compiled
    ///     caller runs.
    ///   - Any other call runs where its public inputs are, as JAX runs a `jit` function without shardings. Committed
    ///     public inputs must agree on their devices, and they select the devices. Without one, uncommitted public
    ///     inputs on the same devices keep them, and otherwise the session default supplies them, which, for a call
    ///     without public array inputs, is where the session places a value without array inputs over the logical mesh
    ///     of the outputs of the callee, as for any other eager operation without array inputs. The lifted captures
    ///     move there, and so do the uncommitted public inputs that live elsewhere, through the one rule by which
    ///     uncommitted inputs follow committed ones. Each input with an effective boundary sharding is then placed as
    ///     it requests, as is an input on one device whose callee input declares another logical mesh of one device.
    ///
    /// The inputs are admitted before anything moves, and whether or not anything moves: an input that carries a
    /// pending reduction that the executable of the callee cannot receive is rejected wherever it is, because a reshard
    /// never completes a pending reduction, so an eager call rejects what an execution rejects, regardless of the
    /// selected placement. The outputs are committed when a public input is committed or when the callee commits its
    /// public outputs on the selected devices, which includes every application that runs on the named mesh of its
    /// function, and excludes an application that runs where its inputs are, whatever logical mesh they record.
    ///
    /// # Errors
    ///
    /// Returns the error of pruning the callee for lowering, of admitting an input, of selecting the default devices,
    /// or of moving an input.
    pub(crate) fn for_call(
        call: &CallOperation<Type>,
        session: &Session,
        inputs: &'o [Value],
        callee: RegionRef<'_, Constant, Operation>,
    ) -> Result<Self, Error> {
        /// [`Transform`] marker under which [`PreparedEagerCall::for_call`] retains the unread input mask of a callee
        /// with it, for the capture count, the public-input pruning policy, and the target key (refer to
        /// [`LoweringRules::target_key`]) that its arguments name. The key is held as a [`String`] because the
        /// region-owned cache only retains owned arguments.
        struct UnreadCallInputsAnalysis;

        impl Transform<CoreRegion<Constant, Operation>> for UnreadCallInputsAnalysis {
            type Arguments = (usize, bool, String);
            type Artifact = TransformArtifact<Constant, Operation, Option<Arc<[bool]>>>;

            const DEFAULT_CACHE_CAPACITY: usize = 1;
        }

        // The physical calling convention can omit unread static inputs. Keep their logical positions while excluding
        // them from admission and placement.
        let target_platform = session.target()?.platform_name();
        let rules = session.lowering_rules();
        let prunes_unused_inputs = call.prunes_unused_inputs() && rules.get(call.name()).is_none();

        let unread_inputs = if call.capture_count() != 0 || prunes_unused_inputs {
            // Every application reads the mask before anything else, so the callee retains it. The mask comes from the
            // same read analysis as call lowering.
            let capture_count = call.capture_count();
            let arguments = (capture_count, prunes_unused_inputs, rules.target_key(target_platform).into_owned());
            let artifact = callee.transform::<UnreadCallInputsAnalysis, _, ProgramError>(arguments, |callee, _| {
                // A compiled callee can discard uses of a public input when it prunes nested operation boundaries.
                let pruned = prunes_unused_inputs
                    .then(|| callee.to_shared_program().pruned_for_lowering(Some(target_platform), rules))
                    .transpose()?;
                let callee = pruned.as_ref().map_or(callee, |program| program.entry_region_ref());
                let mut analysis = RegionReadAnalysis::new(Some(target_platform), rules);
                let unread = callee.unread_call_inputs(capture_count, prunes_unused_inputs, &mut analysis);
                Ok(TransformArtifact::new(Vec::new(), unread))
            })?;
            artifact.metadata().clone()
        } else {
            None
        };

        let unread = unread_inputs.as_deref();
        let read_arrays = inputs.iter().enumerate().map(|(index, input)| read_array(unread, index, input));

        session.validate_input_clients(read_arrays, call.capture_count())?;

        let interface = callee.interface();
        let declared = interface.input_types();

        // Admission is decided here, once, from the inputs as they arrive and before any of them moves, whether or not
        // the application moves it, so that an eager call, which runs a program of its own rather than the executable
        // of the callee, still rejects what that executable rejects. A pending reduction that a type records is judged
        // by the type rule of the call first, as when the call is staged, and the common case of inputs without one
        // costs one branch for each input.
        if inputs.iter().enumerate().any(|(index, input)| {
            read_array(unread, index, input).is_some_and(|array| !array.sharding().unreduced_axes().is_empty())
        }) {
            let types = inputs.iter().map(|input| input.r#type().into_owned()).collect::<Vec<_>>();
            call.validate_input_types(declared, &types)?;
            for (index, (input, declared)) in inputs.iter().zip(declared.iter()).enumerate() {
                let Some(array) = read_array(unread, index, input) else { continue };
                if array.sharding().unreduced_axes().is_empty() {
                    continue;
                }

                // The executable of the callee receives the input at its eager placement, or else as `declared` places
                // it. An input override of the callee is the input sharding of that executable as stated, including a
                // pending reduction over auto mesh axes that it states, which the executable completes where the input
                // enters, as a direct execution of the callee does. Any other placement is received without the pending
                // reductions over auto mesh axes, which no type records, so such an input is rejected.
                let expected = match (call.eager_input_placement(index, array, declared), declared) {
                    (Some(placement), _) if call.input_sharding(index).is_some() => placement,
                    (Some(placement), _) => placement.without_auto_axes(),
                    (None, Type::Array(declared)) => {
                        CallOperation::declared_input_sharding(declared, array.sharding().mesh())
                    }
                    (None, Type::Dimension(_) | Type::Reference(_)) => continue,
                };

                validate_input_reduction(array.sharding(), &expected, index, call.capture_count())?;
            }
        }

        let public_arrays = inputs
            .iter()
            .enumerate()
            .skip(call.capture_count())
            .filter_map(|(index, input)| read_array(unread, index, input));
        let has_committed_public_input = public_arrays.clone().any(Array::is_committed);

        // The call records its mesh when it is staged, for no target, so whether it still names devices is read for the
        // platform of this session, as the pruning of a compiled caller reads it.
        let assignment = call
            .names_devices(|| {
                RegionPlacementRequests::for_lowering(callee, Some(target_platform), rules).has_requests(false)
            })
            .map(|mesh| (mesh, false))
            .or_else(|| {
                let mesh = call.function_mesh()?;
                if mesh.logical_mesh().is_named() {
                    Some((mesh, false))
                } else if !has_committed_public_input {
                    Some((mesh, session.uses_local_default_device(mesh)))
                } else {
                    None
                }
            });

        if let Some((mesh, locally_assigned)) = assignment {
            for (index, input) in inputs.iter().enumerate().skip(call.capture_count()) {
                if let Some(array) = read_array(unread, index, input) {
                    validate_committed_input_devices(array, index - call.capture_count(), mesh)?;
                }
            }

            // Check the values' types before an override changes their sharding, including any reduction state.
            let types = inputs.iter().map(|input| input.r#type().into_owned()).collect::<Vec<_>>();

            call.validate_input_types(declared, &types)?;

            // Each retained input is placed on the selected devices as its effective boundary sharding requests. An
            // input without one keeps its sharding when the mesh topologies agree and is replicated when they differ.
            // The input keeps its commitment.
            let placed = inputs
                .iter()
                .enumerate()
                .map(|(index, input)| {
                    let Some(array) = read_array(unread, index, input) else {
                        return Ok(input.clone());
                    };

                    let sharding = match call.boundary_input_sharding(index, &array.r#type(), &declared[index]) {
                        Some(sharding) => sharding.into_owned(),
                        None if array.sharding().mesh().has_same_topology(mesh.logical_mesh()) => {
                            array.sharding().clone()
                        }
                        None => Sharding::replicated(mesh.logical_mesh().clone(), array.r#type().shape().rank()),
                    };

                    if array.mesh() == mesh && array.sharding() == &sharding {
                        return Ok(input.clone());
                    }

                    array.clone().reshard_on_devices(session, mesh, &sharding, false).map(Value::Array)
                })
                .collect::<Result<Vec<_>, Error>>()?;

            return Ok(Self {
                inputs: Cow::Owned(placed),
                mesh: Cow::Owned(mesh.clone()),
                // A named mesh commits the outputs when it is the function's selected placement.
                committed: has_committed_public_input
                    || commits_public_outputs(
                        mesh,
                        true,
                        call.has_placement_requests(|| {
                            RegionPlacementRequests::for_lowering(callee, Some(target_platform), rules)
                        }),
                    ),
                locally_assigned,
                unread_inputs,
            });
        }

        let mut committed_inputs = inputs.iter().enumerate().skip(call.capture_count()).filter_map(|(index, input)| {
            let array = read_array(unread, index, input)?;
            array.is_committed().then_some((index - call.capture_count(), array))
        });

        let first_committed = committed_inputs.next();
        if let Some((first_index, first)) = first_committed {
            for (index, array) in committed_inputs {
                if array.mesh().devices() != first.mesh().devices() {
                    // Each device is rendered by its `Display` implementation, which names its process when it is not
                    // process zero.
                    return Err(ProgramError::InvalidArgument {
                        message: format!(
                            "public input #{} is committed to devices [{}], but public input #{} \
                             is committed to devices [{}]",
                            index,
                            array.mesh().devices().iter().map(Device::to_string).collect::<Vec<_>>().join(", "),
                            first_index,
                            first.mesh().devices().iter().map(Device::to_string).collect::<Vec<_>>().join(", "),
                        ),
                    }
                    .into());
                }
            }
        }

        let mesh = match first_committed {
            Some((_, committed)) => Cow::Borrowed(committed.mesh()),
            None => match public_arrays.clone().next() {
                Some(first) if public_arrays.clone().all(|other| other.mesh().devices() == first.mesh().devices()) => {
                    Cow::Borrowed(first.mesh())
                }
                Some(_) => Cow::Owned(session.device_mesh_for(&[], None)?),
                None => {
                    let logical_mesh = interface.output_types().iter().find_map(|r#type| match r#type {
                        Type::Array(r#type) => r#type.sharding().map(Sharding::mesh),
                        _ => None,
                    });
                    Cow::Owned(session.device_mesh_for(&[], logical_mesh)?)
                }
            },
        };

        // The arrays of the lifted capture prefix move to the selected devices. A capture keeps its logical mesh and
        // sharding when the device count matches, and is replicated otherwise.
        let mut prepared = Cow::Borrowed(inputs);
        if call.capture_count() != 0 && inputs.len() >= call.capture_count() {
            for (index, input) in inputs[..call.capture_count()].iter().enumerate() {
                let Some(array) = read_array(unread, index, input) else { continue };

                // The callee can name the capture's logical mesh in its types while running on the caller's devices.
                let logical_mesh = array.sharding().mesh();
                let (capture_mesh, sharding) = if logical_mesh.has_same_topology(mesh.logical_mesh()) {
                    (mesh.as_ref().clone(), array.sharding().clone())
                } else if logical_mesh.device_count() == mesh.device_count() {
                    (DeviceMesh::new(logical_mesh.clone(), mesh.devices().to_vec())?, array.sharding().clone())
                } else {
                    (
                        mesh.as_ref().clone(),
                        Sharding::replicated(mesh.logical_mesh().clone(), array.r#type().shape().rank()),
                    )
                };

                let capture = if array.mesh() == &capture_mesh && array.sharding() == &sharding {
                    if !array.is_committed() {
                        continue;
                    }

                    array.clone()
                } else {
                    array.clone().reshard_on_devices(session, &capture_mesh, &sharding, false)?
                };

                // The temporary handle contributes no commitment to the call.
                prepared.to_mut()[index] = Value::Array(capture.with_committed(false));
            }

            // Eager dispatch compiles the callee on the logical mesh of its first array input, which is a capture
            // here. A replicated public input on the devices of the captures is given that logical mesh too, which
            // moves no data, so that the array inputs of the call name the logical mesh on which its callee runs.
            let callee_mesh = prepared[..call.capture_count()]
                .iter()
                .enumerate()
                .find_map(|(index, input)| read_array(unread, index, input).map(|array| array.mesh().clone()));
            if let Some(callee_mesh) = callee_mesh {
                for (index, input) in inputs.iter().enumerate().skip(call.capture_count()) {
                    if let Some(array) = read_array(unread, index, input)
                        && array.mesh().devices() == callee_mesh.devices()
                        && array.mesh().logical_mesh() != callee_mesh.logical_mesh()
                        && array.sharding().is_replicated()
                    {
                        let sharding =
                            Sharding::replicated(callee_mesh.logical_mesh().clone(), array.sharding().rank());
                        prepared.to_mut()[index] =
                            Value::Array(array.clone().reshard_on_devices(session, &callee_mesh, &sharding, false)?);
                    }
                }
            }
        }

        // Uncommitted public inputs that live elsewhere follow the committed ones, or move to the default devices,
        // exactly as the inputs of any other eager operation do, so that every input of the callee is on the devices
        // where it runs, including an input that the callee returns as it is. Arrays produced by the same program, or
        // cloned from one array, share their mesh allocation, so the common case of inputs on one mesh only compares
        // pointers, as the inputs of other eager operations do.
        let prepared_arrays = prepared.iter().enumerate().filter_map(|(index, input)| read_array(unread, index, input));
        let mut remaining_arrays = prepared_arrays.clone();
        let first_mesh = remaining_arrays.next().map(Array::mesh);
        let moves = match first_mesh {
            Some(first_mesh)
                if !remaining_arrays
                    .all(|other| std::ptr::eq(first_mesh, other.mesh()) || first_mesh == other.mesh()) =>
            {
                let arrays = prepared_arrays.cloned().collect::<Vec<_>>();
                let moved = session.place_uncommitted_inputs(&arrays, &[], None)?;
                let moves = moved.is_some();
                let arrays = match moved {
                    Some(moved) => {
                        let mut replacements = moved.iter();
                        for (index, input) in prepared.to_mut().iter_mut().enumerate() {
                            if read_array(unread, index, input).is_some()
                                && let Value::Array(array) = input
                            {
                                *array = replacements.next().expect("one replacement for each array input").clone();
                            }
                        }

                        moved
                    }
                    None => arrays,
                };
                session.validate_input_placement(&arrays, &[])?;
                moves
            }
            _ => false,
        };

        let public_arrays = prepared
            .iter()
            .enumerate()
            .skip(call.capture_count())
            .filter_map(|(index, input)| read_array(unread, index, input));
        let locally_assigned = session.assigns_placement_locally(public_arrays, &[], false, moves);

        for (index, declared) in declared.iter().enumerate().skip(call.capture_count()) {
            let Some(array) = prepared.get(index).and_then(|input| read_array(unread, index, input)) else {
                continue;
            };

            if let Some(sharding) = call.eager_boundary_input_sharding(index, &array.r#type(), declared)
                && array.sharding() != sharding.as_ref()
            {
                let mesh = DeviceMesh::new(sharding.mesh().clone(), array.mesh().devices().to_vec())?;
                let placed = array.clone().reshard_on_devices(session, &mesh, &sharding, false)?;
                prepared.to_mut()[index] = Value::Array(placed);
            }
        }

        let committed = has_committed_public_input
            || commits_public_outputs(
                &mesh,
                false,
                call.has_placement_requests(|| {
                    RegionPlacementRequests::for_lowering(callee, Some(target_platform), rules)
                }),
            );

        Ok(Self { inputs: prepared, mesh, committed, locally_assigned, unread_inputs })
    }

    /// Returns the inputs as the application receives them (refer to [`PreparedEagerCall`]).
    #[inline]
    pub(crate) fn inputs(&self) -> &[Value] {
        &self.inputs
    }

    /// Returns the devices on which the application runs.
    #[inline]
    pub(crate) fn mesh(&self) -> &DeviceMesh {
        &self.mesh
    }

    /// Returns whether every output of the application is committed.
    #[inline]
    pub(crate) fn committed(&self) -> bool {
        self.committed
    }

    /// Returns whether this process alone chose the devices of the application.
    #[inline]
    pub(crate) fn locally_assigned(&self) -> bool {
        self.locally_assigned
    }

    /// Returns the unread input mask, or [`None`] when every logical input is retained.
    #[inline]
    pub(crate) fn unread_inputs(&self) -> Option<&[bool]> {
        self.unread_inputs.as_deref()
    }
}

/// Structural identity of a flat callee program attached behind a `call`, used to deduplicate repeated nested programs
/// into shared private `func.func`s at lowering time. Eligible programs are keyed by their canonical rendering, their
/// complete flat input/output signature, and the payloads whose rendering does not identify them, which the key
/// compares by value. Type inference is deterministic and attached regions (i.e., control flow bodies, composite
/// programs, and nested `call` callees) render contextually inside their instructions, so the rendering identifies the
/// structure of a program, and the operations of every payload that it does not identify are compared by value. Two
/// programs with equal keys therefore compute the same function and may share one emitted function. This holds even
/// when separate transform passes produce distinct staged programs, such as the primal and pullback programs that
/// [`CompiledFunction::gradient`](crate::CompiledFunction::gradient) produces for repeated blocks.
#[derive(Clone, PartialEq, Eq, Hash)]
pub(crate) struct CallProgramKey {
    /// Canonical [`Program`] rendering (i.e., operation names, all bracketed attributes, and attached region bodies).
    rendered: String,

    /// Flat input types, which together with the rendering pin the full callee signature.
    input_types: Vec<Type>,

    /// Flat output types, completing the callee signature when output-only placement metadata is not visible
    /// in the rendered body.
    output_types: Vec<Type>,

    /// Payloads of the instructions of the callee and of the regions that it reaches that the rendering does not
    /// identify, in the order of a depth-first walk of its instructions, compared by value.
    payloads: Vec<CallProgramKeyPayload>,

    /// Number of leading inputs of the callee that are its lifted captures, which its captured constants refer to
    /// by position, or zero when the callee has no captured constant. The rendering shows the position of a captured
    /// constant, and this count states which inputs those positions name. Calls that lift different numbers of captures
    /// therefore still share the function of a callee that reads none of them through a captured constant.
    capture_count: usize,

    /// For each session constant of the callee, in the order of its regions and of their atoms, the position of the
    /// first constant that refers to the same array. The rendering shows only the type of a session constant, and a
    /// shared function receives the arrays as inputs, so callees that read different arrays share a function as long
    /// as they repeat their arrays in the same pattern.
    session_constants: Vec<usize>,
}

impl CallProgramKey {
    /// Returns the key of `program`, an eligible callee whose first `capture_count` inputs are its lifted captures.
    fn new<O: ProgramLoweringOperation>(
        program: &FlatProgram<EagerContext<Constant, O>>,
        capture_count: usize,
    ) -> Self {
        fn walk<O: ProgramLoweringOperation>(
            region: RegionRef<'_, Constant, O>,
            visited: &mut HashSet<RegionId>,
            payloads: &mut Vec<CallProgramKeyPayload>,
        ) {
            if !visited.insert(region.id()) {
                return;
            }

            for instruction in region.instructions() {
                let operation = instruction.operation();

                if let Some(call) = operation.projected_payload::<CallOperation<Type>>() {
                    payloads.push(CallProgramKeyPayload::Call(call.clone()));
                }

                if let Some(constant) = operation.projected_payload::<ConstantOperation<CoreArray>>() {
                    payloads.push(CallProgramKeyPayload::Literal(constant.clone()));
                }

                if let Some(fill) = operation.projected_payload::<FillLikeOperation<ArrayType>>() {
                    payloads.push(CallProgramKeyPayload::Literal(ConstantOperation::new(fill.value().clone())));
                }

                if let Some(GatherMode::Fill { value: Some(value) }) =
                    operation.projected_payload::<GatherOperation>().map(GatherOperation::mode)
                {
                    payloads.push(CallProgramKeyPayload::Literal(ConstantOperation::new(value.as_ref().clone())));
                }

                if let Some(custom_call) = operation.projected_payload::<CustomCallOperation>() {
                    payloads.push(CallProgramKeyPayload::CustomCall(custom_call.clone()));
                }

                if let Some(exported_call) = operation.projected_payload::<ExportedCallOperation>() {
                    payloads.push(CallProgramKeyPayload::ExportedCall(exported_call.clone()));
                }

                for &nested in instruction.regions() {
                    if let Ok(nested) = RegionRef::new(region.arena(), nested) {
                        walk(nested, visited, payloads);
                    }
                }
            }
        }

        let mut payloads = Vec::new();
        walk(program.entry_region_ref(), &mut HashSet::new(), &mut payloads);

        let mut has_captured_constants = false;
        let mut first_positions = HashMap::new();
        let mut session_constants = Vec::new();
        for region in program.regions() {
            for atom in region.atoms() {
                let Some(constant) = atom.as_constant() else {
                    continue;
                };
                if let Constant::Captured(_) = constant {
                    has_captured_constants = true;
                } else if let Some(constant) = constant.session_constant() {
                    let position = session_constants.len();
                    session_constants.push(*first_positions.entry(constant).or_insert(position));
                }
            }
        }

        Self {
            rendered: program.to_string(),
            input_types: program.input_types().into_owned(),
            output_types: program.output_types().into_owned(),
            payloads,
            capture_count: if has_captured_constants { capture_count } else { 0 },
            session_constants,
        }
    }

    /// Returns the key of `program`, a flat callee whose first `capture_count` inputs are its lifted captures, or
    /// [`None`] when `program` is not eligible for structural deduplication and therefore always inlines. A program is
    /// eligible only when its key captures the full semantics needed to safely share a private function. That holds for
    /// programs with constants and for programs with any of the operations whose payloads the key compares by value. A
    /// [`CaptureReference`](ryft_core::CaptureReference) renders its position among the lifted captures of the callee,
    /// which are leading inputs of the shared function. A session constant is an input of the shared function as well.
    /// `shard_map` remains outside this deduplication path because its lowering owns a separate outlined boundary.
    fn for_program<O: ProgramLoweringOperation>(
        program: &FlatProgram<EagerContext<Constant, O>>,
        capture_count: usize,
    ) -> Option<Self> {
        program
            .regions()
            .iter()
            .all(|region| {
                region
                    .instructions()
                    .iter()
                    .all(|instruction| instruction.operation().projected_payload::<ShardMapOperation>().is_none())
            })
            .then(|| Self::new(program, capture_count))
    }

    /// Returns the key of the callee rooted at the borrowed `region`, whose first `capture_count` inputs are its lifted
    /// captures, or [`None`] when that callee is not eligible for structural deduplication. The callee is materialized
    /// only after the eligibility check, which reads the borrowed regions.
    fn for_region<O: ProgramLoweringOperation>(
        region: RegionRef<'_, Constant, O>,
        capture_count: usize,
    ) -> Option<Self> {
        fn walk<O: ProgramLoweringOperation>(
            region: RegionRef<'_, Constant, O>,
            visited: &mut HashSet<RegionId>,
        ) -> bool {
            if !visited.insert(region.id()) {
                return true;
            }

            region.instructions().iter().all(|instruction| {
                instruction.operation().projected_payload::<ShardMapOperation>().is_none()
                    && instruction
                        .regions()
                        .iter()
                        .copied()
                        .all(|nested| RegionRef::new(region.arena(), nested).is_ok_and(|nested| walk(nested, visited)))
            })
        }

        walk(region, &mut HashSet::new()).then(|| Self::new(&region.to_program(), capture_count))
    }
}

/// Payload of an instruction of a callee that [`CallProgramKey`] compares by value, because the rendering of the callee
/// does not identify it.
#[derive(Clone, PartialEq, Eq, Hash)]
enum CallProgramKeyPayload {
    /// Nested call, whose boundary lowers inside the shared function. Everything that the equality of [`CallOperation`]
    /// compares (e.g., a mesh, an override, a kept input placement, or a derived input boundary) must distinguish
    /// callees, including what the rendering of a call does not show.
    Call(CallOperation<Type>),

    /// Literal of a constant, of a `fill_like`, or of a filling `gather`, compared by its bits (i.e., via
    /// [`LiteralIdentity`](ryft_core::LiteralIdentity)). The rendering shows a literal by its value, which does not
    /// distinguish the sign and payload of a NaN.
    Literal(ConstantOperation<CoreArray>),

    /// Custom call, whose rendering shows its float attributes without the sign and payload of a NaN and does not
    /// escape its target and attribute names, while its equality compares them exactly.
    CustomCall(CustomCallOperation),

    /// Call of an exported function, whose rendering shows only a prefix of the digest that identifies the function.
    ExportedCall(ExportedCallOperation),
}

/// Semantic identity and boundary of the named composite calls that one shared function implements, by which those
/// calls find their function without rendering or hashing their body. The lookup assumes that named composite calls
/// with equal keys and equal boundaries carry equal bodies, which the contract of
/// [`NamedComposite`](ryft_core::NamedComposite) requires but cannot verify (and which does not hold across definitions
/// with equal keys under different named axes, or in different operation families). [`register_shared_call_functions`]
/// enforces it by registering no function under a key and boundary whose calls carry different bodies, so those calls
/// look up their shared function by their own body.
#[derive(Clone, PartialEq, Eq, Hash)]
pub(crate) struct NamedFunctionKey {
    /// Semantic identity of the calls.
    key: CompositeKey,

    /// Input types of the calls.
    input_types: Vec<Type>,

    /// Output types of the calls.
    output_types: Vec<Type>,
}

impl NamedFunctionKey {
    /// Creates the key of the named composite calls of `key` at the boundary with the provided types.
    #[inline]
    pub(crate) fn new(key: CompositeKey, input_types: Vec<Type>, output_types: Vec<Type>) -> Self {
        Self { key, input_types, output_types }
    }
}

/// Named composite calls that [`register_shared_call_functions`] finds, grouped by the interned body region, the key,
/// and the boundary that they share.
#[derive(Default)]
struct NamedRegionCalls {
    /// Positions in [`Self::calls`] of the groups of each body region, one per key and boundary that call it.
    index: HashMap<RegionId, Vec<usize>>,

    /// Body regions in first-occurrence order.
    calls: Vec<NamedRegionCall>,
}

/// Named composite calls that share one interned body region, one key, and one boundary.
struct NamedRegionCall {
    /// Body region of the calls.
    region: RegionId,

    /// Semantic identity of the calls.
    composite: CompositeKey,

    /// Input types of the calls.
    input_types: Vec<Type>,

    /// Output types of the calls.
    output_types: Vec<Type>,

    /// Number of calls.
    count: usize,
}

/// Registers the shared private functions of `program` with `context` before lowering the program. A callee gets a
/// function when it occurs at least twice (per [`CallProgramKey`] identity) and lowering introduces no effects. This
/// also applies to a named composite whose body is emitted for the target platform. The pass walks the whole program
/// to count these occurrences. A call to a registered callee emits a `func.call`, and every other call inlines its
/// callee.
///
/// A function that named composite calls reach is named after the name and version of the first such definition (e.g.,
/// `ryft.example.v1`, with a numeric suffix for other specializations), even when a `call` also reaches it, and the
/// other functions are named `callee_N`, where `N` counts the functions that were planned before them. The calls of a
/// named composite also find their function by their key and boundary, but only when that boundary equals the boundary
/// of the function, so that the emitted call signature matches the function.
///
/// # Errors
///
/// Returns an error when the effects that lowering a callee introduces cannot be determined.
pub(crate) fn register_shared_call_functions<Input, Output, O: ProgramLoweringOperation>(
    program: &Program<Constant, O, Input, Output>,
    context: &ProgramLoweringContext,
) -> Result<(), Error>
where
    Input: Parameterized<Constant>,
    Output: Parameterized<Constant>,
{
    /// Adds `occurrences` to the count of the callee identified by `key`, recording the callee `region` as the
    /// representative of that identity when the identity first occurs.
    fn count<Input, Output, O: ProgramLoweringOperation>(
        program: &Program<Constant, O, Input, Output>,
        key: CallProgramKey,
        region: RegionId,
        occurrences: usize,
        positions: &mut HashMap<CallProgramKey, usize>,
        callees: &mut Vec<(CallProgramKey, usize, RegionId, FlatProgram<EagerContext<Constant, O>>)>,
    ) -> Result<(), Error>
    where
        Input: Parameterized<Constant>,
        Output: Parameterized<Constant>,
    {
        match positions.entry(key) {
            Entry::Occupied(entry) => callees[*entry.get()].1 += occurrences,
            Entry::Vacant(entry) => {
                callees.push((entry.key().clone(), occurrences, region, program.region_ref(region)?.to_program()));
                entry.insert(callees.len() - 1);
            }
        }
        Ok(())
    }

    /// Counts the `call` callee occurrences of `region` and of the computations nested in it at every depth. Attached
    /// regions (i.e., control flow bodies, composite programs, and callee bodies) all live in the one canonical region
    /// arena of the program, so the walk descends region edges without materializing nested programs. `shard_map` body
    /// regions are intentionally skipped, because their `call`s lower with shard-local types and always inline. The
    /// bodies of named composite calls count like callees, unless a rule of `lowering_rules` replaces the call on
    /// `target_platform`, so that each specialization lowers to one shared function. Their calls share one interned
    /// body region per specialization, so each body is rendered once.
    #[allow(clippy::too_many_arguments)]
    fn walk<Input, Output, O: ProgramLoweringOperation>(
        program: &Program<Constant, O, Input, Output>,
        region: RegionId,
        target_platform: Option<&str>,
        lowering_rules: &LoweringRules,
        positions: &mut HashMap<CallProgramKey, usize>,
        callees: &mut Vec<(CallProgramKey, usize, RegionId, FlatProgram<EagerContext<Constant, O>>)>,
        memo: &mut HashMap<(RegionId, usize), Option<CallProgramKey>>,
        named_calls: &mut NamedRegionCalls,
        visited: &mut HashSet<RegionId>,
    ) -> Result<(), Error>
    where
        Input: Parameterized<Constant>,
        Output: Parameterized<Constant>,
    {
        // Interned shared callees repeat their root region id. Each region's instructions are walked once while
        // every referencing `call` instruction still contributes one occurrence to the counts below.
        if !visited.insert(region) {
            return Ok(());
        }

        let region_ref = program.region_ref(region)?;
        for instruction in region_ref.instructions() {
            if instruction.operation().projected_payload::<ShardMapOperation>().is_some() {
                continue;
            }

            if instruction
                .operation()
                .omits_regions(target_platform, lowering_rules, || region_ref.instruction_boundary_types(instruction))
            {
                continue;
            }

            for (index, &nested) in instruction.regions().iter().enumerate() {
                if instruction.operation().region_role(index) == Some(RegionRole::Computation) {
                    walk(
                        program,
                        nested,
                        target_platform,
                        lowering_rules,
                        positions,
                        callees,
                        memo,
                        named_calls,
                        visited,
                    )?;
                }
            }

            // Calls that share an interned body region, a key, and a boundary share a function. Calls of different
            // keys (e.g., of different versions) or boundaries are grouped separately because their definitions may
            // require different backend implementations or emitted signatures.
            if let Some(composite_key) = instruction.operation().composite_key() {
                let Some(&body_region) = instruction.regions().first() else {
                    continue;
                };

                let atom_type = |atom: &AtomId| region_ref.atoms()[atom.index()].r#type();
                let has_boundary = |call: &NamedRegionCall| {
                    call.input_types.len() == instruction.inputs().len()
                        && call.output_types.len() == instruction.outputs().len()
                        && instruction
                            .inputs()
                            .iter()
                            .zip(&call.input_types)
                            .all(|(atom, r#type)| *atom_type(atom) == *r#type)
                        && instruction
                            .outputs()
                            .iter()
                            .zip(&call.output_types)
                            .all(|(atom, r#type)| *atom_type(atom) == *r#type)
                };

                let grouped = named_calls.index.get(&body_region).and_then(|indices| {
                    indices.iter().copied().find(|index| {
                        let call = &named_calls.calls[*index];
                        &call.composite == composite_key && has_boundary(call)
                    })
                });

                if let Some(index) = grouped {
                    named_calls.calls[index].count += 1;
                    continue;
                }

                let (input_types, output_types) = region_ref.instruction_boundary_types(instruction);
                named_calls.index.entry(body_region).or_default().push(named_calls.calls.len());
                named_calls.calls.push(NamedRegionCall {
                    region: body_region,
                    composite: composite_key.clone(),
                    input_types,
                    output_types,
                    count: 1,
                });

                continue;
            }

            if let Some(call) = instruction.operation().projected_payload::<CallOperation<Type>>() {
                let Some(&callee_region) = instruction.regions().first() else {
                    continue;
                };

                let capture_count = call.capture_count();
                let key = match memo.entry((callee_region, capture_count)) {
                    Entry::Occupied(entry) => entry.get().clone(),
                    Entry::Vacant(entry) => entry
                        .insert(CallProgramKey::for_region(program.region_ref(callee_region)?, capture_count))
                        .clone(),
                };

                let Some(key) = key else {
                    continue;
                };

                count(program, key, callee_region, 1, positions, callees)?;
            }
        }

        Ok(())
    }

    let target_platform = context.target_platform();
    let lowering_rules = context.lowering_rules();

    // `callees` accumulates, in first-occurrence order, the identity, the occurrence count, and a representative callee
    // region with its materialized program of each counted callee, `positions` maps each identity to its position in
    // `callees`, and `memo` caches the (possibly expensive) key computation per callee root region. Interned shared
    // callees repeat their root region id, so each shared callee is rendered once.
    let mut positions = HashMap::new();
    let mut callees = Vec::new();
    let mut memo = HashMap::new();
    let mut visited = HashSet::new();
    let mut named_calls = NamedRegionCalls::default();

    walk(
        program,
        program.entry(),
        target_platform,
        lowering_rules,
        &mut positions,
        &mut callees,
        &mut memo,
        &mut named_calls,
        &mut visited,
    )?;

    // Each named composite body region is rendered and counted once, with the number of calls that share it. `named`
    // records the semantic identity and boundary of the calls that each counted body implements, and `names` the name
    // of their definition.
    let mut named = HashMap::new();
    let mut names = HashMap::new();
    for call in named_calls.calls {
        let named_key =
            NamedFunctionKey { key: call.composite, input_types: call.input_types, output_types: call.output_types };

        // The body of a named composite call has no captures.
        let key = match memo.entry((call.region, 0)) {
            Entry::Occupied(entry) => entry.get().clone(),
            Entry::Vacant(entry) => {
                entry.insert(CallProgramKey::for_region(program.region_ref(call.region)?, 0)).clone()
            }
        };

        // A body that structural deduplication cannot key (e.g., one that holds a `shard_map`) has no shared function,
        // and it marks its key and boundary as conflicting, so that its calls never resolve to another body's function.
        let Some(key) = key else {
            named.insert(named_key, None);
            continue;
        };

        count(program, key.clone(), call.region, call.count, &mut positions, &mut callees)?;
        names
            .entry(key.clone())
            .or_insert_with(|| format!("{}.v{}", named_key.key.name(), named_key.key.version()));

        // Calls with equal keys and boundaries but different bodies must not share an index entry, because lowering
        // would then call one body's function for the other's calls. Such a conflict is recorded as `None` and left
        // out of the index.
        match named.entry(named_key) {
            Entry::Vacant(entry) => {
                entry.insert(Some(key));
            }
            Entry::Occupied(mut entry) => {
                if entry.get().as_ref() != Some(&key) {
                    entry.insert(None);
                }
            }
        }
    }

    let mut function_count = 0;
    let mut boundaries = HashMap::<CallProgramKey, (Vec<Type>, Vec<Type>)>::new();
    for (key, count, region, program) in callees {
        // Effectful callees always inline (even when repeated) so their effectful instructions chain onto the caller's
        // effect token in program order, which a shared token-free function could not preserve. That includes the entry
        // guards that lowering synthesizes for the callee's nested control flow.
        if count < 2 || !lowered_effect_classes(&program)?.is_empty() {
            continue;
        }

        let name = match names.get(&key) {
            Some(name) => Cow::Borrowed(name.as_str()),
            None => Cow::Owned(format!("callee_{}", function_count)),
        };

        let body = PrivateFunctionBody::Region { region, capture_count: key.capture_count };
        context.require_function(key.clone(), &name, || Ok(body))?;
        function_count += 1;

        // A function that receives session constants is found by the body of each of its calls, which states the arrays
        // that the call passes, and never by a key and boundary alone.
        if key.session_constants.is_empty() {
            boundaries.insert(key, (program.input_types().into_owned(), program.output_types().into_owned()));
        }
    }

    for (named_key, key) in named {
        let Some((key, (input_types, output_types))) =
            key.and_then(|key| boundaries.get(&key).map(|boundary| (key, boundary)))
        else {
            continue;
        };

        if *input_types == named_key.input_types && *output_types == named_key.output_types {
            context.alias_function(named_key, &key);
        }
    }

    Ok(())
}

/// Emits a `func.call` to the shared private function of `callee` in the block of `context` and returns its results.
/// The first `capture_count` inputs of `callee` are its lifted captures. Returns [`None`] without emitting anything
/// when the module holds no function for the identity of `callee`, when the scope of `context` inlines its calls,
/// or when `input_values` are not the inputs of `callee`. The function takes the inputs of `callee` followed by the
/// session constants that `callee` reads, so the call passes `input_values` followed by the values that the scope of
/// `context` binds for those constants.
///
/// # Errors
///
/// Returns [`LoweringError::UnboundSessionConstant`] when the calling scope binds no value for a session constant
/// that `callee` reads.
pub(crate) fn lower_shared_call<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
    context: &LoweringContext<'b, 'c, 't, O>,
    callee: &FlatProgram<EagerContext<Constant, O>>,
    capture_count: usize,
    input_values: &[ValueRef<'b, 'c, 't>],
) -> Result<Option<Vec<ValueRef<'b, 'c, 't>>>, Error> {
    // The `call` operation's type inference already pins its inputs to the callee input types, so a matching arity
    // is the only guard needed before emitting the symbol call. Anything else inlines.
    if input_values.len() != callee.input_count() {
        return Ok(None);
    }

    let function = CallProgramKey::for_program(callee, capture_count).and_then(|key| context.shared_function(&key));
    let Some(function) = function else {
        return Ok(None);
    };

    let analysis = context.program().read_analysis();
    let regions = analysis.emitted_regions(callee.entry_region_ref(), CallTraversal::Enter);
    let session_constants = ProgramSessionConstants::from_regions(regions, analysis);
    let mut arguments = input_values.to_vec();
    for constant in session_constants.inputs() {
        arguments.push(context.lower_session_constant(constant)?);
    }

    let output_types = callee.output_types();
    let (mut block, mlir_context, location) = (context.block(), context.mlir_context(), context.location());
    lower_private_function_call(function.symbol(), &output_types, &arguments, &mut block, mlir_context, location)
        .map(Some)
}

/// Emits a call to the private `func.func` named `symbol` with the provided operands, which must match its inputs,
/// and returns its results, typed by `output_types`.
pub(crate) fn lower_private_function_call<'b, 'c: 'b, 't: 'c>(
    symbol: &str,
    output_types: &[Type],
    input_values: &[ValueRef<'b, 'c, 't>],
    block: &mut BlockRef<'b, 'c, 't>,
    mlir_context: &'c MlirContext<'t>,
    location: LocationRef<'c, 't>,
) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
    let result_tensor_types = output_types
        .iter()
        .map(|r#type| r#type.lower(mlir_context, location))
        .collect::<Result<Vec<_>, _>>()?;

    let operation = block.append_operation(func::call(
        symbol,
        func::CallProperties {
            arguments: input_values
                .iter()
                .map(|value| ValueAndAttributes { value: *value, attributes: None })
                .collect(),
            results: result_tensor_types
                .iter()
                .map(|tensor_type| TypeAndAttributes { r#type: tensor_type.as_ref(), attributes: None })
                .collect(),
            no_inline: false,
        },
        location,
    )?)?;

    (0..output_types.len()).map(|index| Ok(operation.result(index)?.as_ref())).collect()
}

/// Returns the array at logical input `index` when the executable takes that input.
fn read_array<'v>(unread_inputs: Option<&[bool]>, index: usize, input: &'v Value) -> Option<&'v Array> {
    input.as_array().filter(|_| !unread_inputs.is_some_and(|unread| unread.get(index) == Some(&true)))
}

/// Constrains `value`, an input or an output of type `r#type` of a `call`, to `sharding`, the effective boundary
/// sharding of the corresponding position of the boundary of its callee (i.e., its override, or the declared sharding
/// of an input without one, refer to [`CallOperation::boundary_input_sharding`]), and returns the constrained value.
/// The constraint is the sharding with which the called function annotates that position of its own boundary, closed
/// over auto mesh axes. Values that are not arrays are returned unchanged.
///
/// # Errors
///
/// Returns [`LoweringError::UnsupportedOperation`] when the boundary sharding declares a pending maximum or minimum
/// that `r#type` does not record (refer to [`lower_declared_sharding_constraint`]), which XLA cannot introduce.
fn lower_boundary_constraint<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
    context: &LoweringContext<'b, 'c, 't, O>,
    value: ValueRef<'b, 'c, 't>,
    r#type: &Type,
    sharding: &Sharding,
) -> Result<ValueRef<'b, 'c, 't>, Error> {
    let Type::Array(array_type) = r#type else {
        return Ok(value);
    };

    // The boundary states the whole placement. Its reduction transition starts from the value's original type.
    let declared = sharding.with_unconstrained_dimensions_replicated();
    lower_declared_sharding_constraint(context, value, array_type, &declared, CALL_OPERATION_NAME)
}

/// Name of the [`ExportedCallOperation`].
pub const EXPORTED_CALL_OPERATION_NAME: &str = "exported_call";

/// Call of an [`ExportedFunction`] inside a trace, which [`ExportedFunction::call`] binds. Refer to the
/// [module documentation](self#calls-of-exported-functions) for its lowering, its transforms, and its limitations.
/// The call takes the hidden inputs of the exported function, which [`ExportedFunction::call`] passes as host
/// constants, followed by its public inputs. Each input must have the data type of the corresponding exported input
/// type and a shape that instantiates its shape (i.e., the same static extents, and for each bounded dynamic dimension,
/// an extent or a dimension within its bounds, consistently across the inputs that share it). It returns values of the
/// exported output types, whose dimensions shared with the inputs are those of the inputs and whose other bounded
/// dynamic dimensions are fresh dimensions of the call, as for a [`CallOperation`]. When inputs vary along manual mesh
/// axes (e.g., inside the body of a `shard_map`), every output varies along all of these axes, with its sharding
/// re-expressed over the mesh of these inputs, as the outputs of a [`CallOperation`] do (refer to
/// [`CallOperation::vary_output_types`]). Its effects are those that the exported function records.
///
/// Two calls are equal, and hash equally, when the SHA-256 digests of the records of their exported functions are
/// equal, and these records include the digests of the modules and of the hidden inputs of the functions, and when they
/// define the same fresh dimensions. The calls of one exported function in a module share the private functions that
/// lowering imports for it, which are keyed by the digest alone.
#[derive(Clone, Debug)]
pub struct ExportedCallOperation {
    /// Exported function that this operation calls.
    function: Arc<ExportedFunction>,

    /// SHA-256 digest of the record of [`Self::function`], which identifies it.
    digest: [u8; 32],

    /// Fresh caller identities of the dimensions that the exported function defines in its outputs, or [`None`] when
    /// its outputs only forward the identities of its public inputs.
    bindings: Option<CallTypeBindings<ArrayType>>,
}

impl ExportedCallOperation {
    /// Creates a new [`ExportedCallOperation`] for `function`. The dimensions that `function` defines in its outputs
    /// (i.e., the bounded dynamic dimensions of its outputs that none of its public inputs has) receive fresh
    /// identities here, so that every call has its own, as every call of a staged program has.
    ///
    /// # Errors
    ///
    /// Returns the errors of computing the digest of the record of `function` and of renaming the identities of its
    /// output types.
    pub fn new(function: Arc<ExportedFunction>) -> Result<Self, Error> {
        let digest = function.record_digest()?;
        let bindings = CallTypeBindings::fresh(function.input_types(), function.output_types())?;
        Ok(Self { function, digest, bindings })
    }

    /// Returns the [`ExportedFunction`] that this operation calls.
    #[inline]
    pub fn function(&self) -> &ExportedFunction {
        &self.function
    }
}

impl PartialEq for ExportedCallOperation {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.digest == other.digest && self.bindings == other.bindings
    }
}

impl Eq for ExportedCallOperation {}

impl Hash for ExportedCallOperation {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.digest.hash(state);
        self.bindings.hash(state);
    }
}

impl Display for ExportedCallOperation {
    #[inline]
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.render(formatter, 0)
    }
}

impl CoreOperation for ExportedCallOperation {
    type Type = Type;

    #[inline]
    fn name(&self) -> &'static str {
        EXPORTED_CALL_OPERATION_NAME
    }

    #[inline]
    fn defined_type_identities(&self) -> Cow<'_, [<Type as CoreType>::Identity]> {
        self.bindings.as_ref().map_or(Cow::Borrowed(&[]), |bindings| Cow::Owned(bindings.definitions()))
    }

    fn infer_output_types(
        &self,
        input_types: &[Type],
        region_interfaces: &[RegionInterface<Type>],
    ) -> Result<Vec<Type>, TypeError> {
        check_count!("region", region_interfaces, 0, TypeError);
        let logical_input_count = self.function.hidden_input_count() + self.function.input_types().len();
        if input_types.len() != logical_input_count {
            return Err(TypeError::invalid(format!(
                "`{EXPORTED_CALL_OPERATION_NAME}` takes {logical_input_count} input(s), but it received {}",
                input_types.len(),
            )));
        }

        // The inputs are the hidden inputs of the exported function, which `ExportedFunction::call` passes as host
        // constants, followed by its public inputs. Only the data type and the shape of an input are compared with the
        // exported input type, because lowering constrains each input to the sharding with which the exported function
        // receives it. Each input must instantiate the exported input type (e.g., with an extent within the bounds of
        // a bounded dynamic dimension), and the inputs together must instantiate the shared dimensions of the exported
        // input types consistently.
        let mut actual_types = Vec::with_capacity(input_types.len());
        for (index, (input_type, exported_type)) in
            input_types.iter().zip(self.function.logical_input_types()).enumerate()
        {
            let input_type = <&ArrayType>::try_from(input_type)?;
            let exported_type = exported_type.as_ref();
            let actual_type = exported_type.clone().with_shape(input_type.shape().clone());
            if input_type.data_type() != exported_type.data_type()
                || input_type.rank() != exported_type.rank()
                || ArrayType::derive_identity_renaming([exported_type], [&actual_type]).is_err()
            {
                return Err(TypeError::invalid(format!(
                    "input {index} of `{EXPORTED_CALL_OPERATION_NAME}` has the type `{input_type}`, \
                     but the exported function takes `{exported_type}`",
                )));
            }
            actual_types.push(actual_type);
        }

        // The outputs forward the dimensions of the public inputs that they share with them, and the dimensions that
        // the exported function defines in its outputs receive the fresh identities of this call. Hidden inputs are
        // static.
        let hidden_input_count = self.function.hidden_input_count();
        let exported_input_types = self.function.input_types();
        let actual_types = &actual_types[hidden_input_count..];
        let output_types = match &self.bindings {
            Some(bindings) => bindings.instantiated(actual_types)?,
            None => {
                let renaming = ArrayType::derive_identity_renaming(exported_input_types, actual_types)?;
                let refinements = ArrayTypeRefinements::from_local_declarations(exported_input_types, actual_types)?;
                self.function
                    .output_types()
                    .iter()
                    .map(|r#type| refinements.refine_declared(r#type, &[])?.rename_identities(&renaming))
                    .collect::<Result<Vec<_>, _>>()?
            }
        };

        // Inside a manual region (e.g., the body of a `shard_map`), the outputs vary along every manual mesh axis along
        // which an input varies, as those of a `call` do, because the exported function receives a different local
        // shard on each device. Their shardings are re-expressed over the mesh of the inputs for that, which has the
        // topology of the mesh of the exported function when lowering accepts the call.
        let mut variation = None::<(LogicalMesh, BTreeSet<String>)>;
        for (index, input_type) in input_types.iter().enumerate() {
            let input_type = <&ArrayType>::try_from(input_type)?;
            let Some(sharding) = input_type.sharding().filter(|sharding| !sharding.varying_manual_axes().is_empty())
            else {
                continue;
            };
            let axes = sharding.varying_manual_axes();
            match &mut variation {
                None => variation = Some((sharding.mesh().clone(), axes.clone())),
                Some((mesh, variation_axes)) if mesh == sharding.mesh() => variation_axes.extend(axes.iter().cloned()),
                Some((mesh, _)) => {
                    return Err(TypeError::invalid(format!(
                        "input {} of `{}` varies along manual mesh axes of mesh \
                         `{}`, but an earlier input varies along those of mesh `{}`",
                        index,
                        EXPORTED_CALL_OPERATION_NAME,
                        sharding.mesh(),
                        mesh,
                    )));
                }
            }
        }

        let output_types = match &variation {
            None => output_types.into_iter().map(Type::from).collect(),
            Some((mesh, _)) => output_types
                .into_iter()
                .map(|r#type| match r#type.sharding() {
                    Some(sharding) => {
                        let sharding = sharding.with_mesh(mesh.clone())?;
                        Ok(Type::from(r#type.with_sharding(sharding)?))
                    }
                    None => Ok(Type::from(r#type)),
                })
                .collect::<Result<Vec<_>, TypeError>>()?,
        };

        CallOperation::<Type>::vary_output_types(output_types, variation)
    }

    fn effects(&self) -> Cow<'_, Effects> {
        let boundary_mapping = self.function.boundary_mapping();
        let mut classes = EffectClasses::NONE;

        if boundary_mapping.has_ordered_io() {
            let class = if boundary_mapping.has_device_ordered_io() {
                EffectClass::DeviceOrderedIo
            } else {
                EffectClass::OrderedIo
            };
            classes = classes.union(EffectClasses::single(class));
        }

        if boundary_mapping.has_unordered_io() {
            classes = classes.union(EffectClasses::single(EffectClass::UnorderedIo));
        }

        if boundary_mapping.requires_assertion_handler() {
            classes = classes.union(EffectClasses::single(EffectClass::OrderedAssertion));
        }

        Cow::Owned(Effects::explicit(classes))
    }

    #[inline]
    fn rename_type_identities(
        &self,
        renaming: &TypeIdentityRenaming<<Type as CoreType>::Identity>,
    ) -> Result<Self, TypeError> {
        // Only the identities that this call defines in its outputs belong to the caller. The identities of the
        // exported types belong to the exported function.
        let mut renamed = self.clone();
        renamed.bindings = self.bindings.as_ref().map(|bindings| bindings.renamed(renaming)).transpose()?;
        Ok(renamed)
    }

    fn render(&self, formatter: &mut std::fmt::Formatter<'_>, indentation: usize) -> std::fmt::Result {
        OperationFormatter::new(formatter, indentation, EXPORTED_CALL_OPERATION_NAME)?.bracketed(|operation| {
            operation.list("platforms", self.function.platforms())?;
            operation.field("digest", hex::encode(&self.digest[..8]))
        })
    }
}

impl_reference_dischargeable_operation!(@reference_free ExportedCallOperation);

impl InterpretableOperation<Session> for ExportedCallOperation {
    #[inline]
    fn interpret<D: InterpretationDriver<Session>>(
        &self,
        context: &Session,
        driver: &D,
        inputs: &[Value],
    ) -> Result<Vec<Value>, ProgramError> {
        // Every route that runs an exported call on a session reaches `Session::bind`, which lowers the exported
        // module into the one instruction program of the call and executes it. This rule only runs when a caller
        // applies the operation directly, and it hands the call to the bind channel of the driver, so that it runs
        // exactly as a call that the session binds itself.
        driver.bind(context, Operation::ExportedCall(self.clone()), AttachedRegions::Empty, inputs)
    }
}

impl<C: Context<Type = Type, Operation: From<ExportedCallOperation>>> PartiallyEvaluatableOperation<C>
    for ExportedCallOperation
{
    // Partial evaluation uses the default fold-or-residualize policy. A call whose inputs are all known executes
    // or stages through the parent context when it can, and a pure call remains residual when an eager parent cannot
    // execute it.
}

impl<C: Context<Type = Type, Operation: From<ExportedCallOperation>>> BatchableOperation<C, ArrayIrBatchingPolicy>
    for ExportedCallOperation
{
    fn batch<D: BatchingDriver<C, ArrayIrBatchingPolicy>>(
        &self,
        context: &BatchingContext<C, ArrayIrBatchingPolicy>,
        driver: &D,
        inputs: &[ArrayIrBatch<C::Value>],
    ) -> Result<Vec<ArrayIrBatch<C::Value>>, BatchingError> {
        // An exported function is opaque and region free, so a call whose inputs are all replicated computes what each
        // batch item computes on its own, and it is bound unchanged. A mapped input has no rule.
        let _ = driver;
        if let Some((index, mapped)) = inputs.iter().enumerate().find(|(_, input)| !input.batch_axis().is_replicated())
        {
            return Err(BatchingError::UnsupportedOperation {
                message: format!(
                    "`{}` has no batching rule for input {} mapped at batch {}, because exported functions are opaque; \
                     export the batched function instead",
                    EXPORTED_CALL_OPERATION_NAME,
                    index,
                    mapped.batch_axis(),
                ),
            });
        }
        let values = inputs.iter().map(|input| input.value().clone()).collect::<Vec<_>>();
        let outputs = context.parent().bind(self.clone(), Vec::new(), values.as_slice())?;
        Ok(outputs.into_iter().map(ArrayIrBatch::replicated).collect())
    }
}

impl_differentiable_operation! {
    ExportedCallOperation,
    jvp<C>
    where
        C: Context<Type = Type, Operation: From<ExportedCallOperation>>,
    {
        |operation, context, _driver, inputs| {
            // An exported function carries no forward mode rule, so only calls whose tangents are all zero
            // are differentiable in forward mode.
            if inputs.iter().any(|input| !input.tangent().is_zero()) {
                return Err(ProgramError::UnsupportedOperation {
                    message: format!(
                        "`{EXPORTED_CALL_OPERATION_NAME}` has no forward mode differentiation rule; export the \
                         function with a VJP order (refer to `ExportOptions::with_vjp_order`) to differentiate calls \
                         of it in reverse mode",
                    ),
                }
                .into());
            }

            // The primal call is replayed with zero output tangents, including when the call has no inputs and the
            // driver's usual zero tangent shortcut does not apply.
            let primals = inputs.iter().map(|input| input.primal().clone()).collect::<Vec<_>>();
            context
                .primal()
                .bind(operation.clone(), Vec::new(), primals.as_slice())?
                .into_iter()
                .map(DifferentiationDual::new_with_zero_tangent)
                .collect()
        }
    },
    transpose = @non_linear,
}

impl LowerableOperation for ExportedCallOperation {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[Type],
        output_types: &[Type],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let function = self.function.as_ref();

        let logical_input_count = function.hidden_input_count() + function.input_types().len();
        check_count!("input", input_values, logical_input_count, ProgramError);
        check_count!("input", input_types, logical_input_count, ProgramError);
        check_count!("output", output_types, function.output_types().len(), ProgramError);

        // The platform index selects the body of the platform that the caller is lowered for, which the exported
        // function must have been exported for. Each target platform of a module is lowered as a whole, so the index
        // is a constant.
        let platform_index = match context.target_platform() {
            Some(platform) => {
                function.platforms().iter().position(|candidate| candidate == platform).ok_or_else(|| {
                    ExportError::UnsupportedPlatform {
                        platform: platform.to_string(),
                        exported_platforms: function.platforms().to_vec(),
                    }
                })?
            }
            None if function.platforms().len() == 1 => 0,
            None => {
                return Err(LoweringError::UnsupportedOperation {
                    operation: EXPORTED_CALL_OPERATION_NAME.to_string(),
                    reason: "a lowering without a target platform cannot select among the platforms \
                             of the exported function"
                        .to_string(),
                }
                .into());
            }
        };

        // The shardings of the imported functions refer to the mesh of the module of the caller, which must therefore
        // have the topology of the logical mesh of the exported function.
        let shardy_partitioner = function.uses_shardy_partitioner();
        if shardy_partitioner {
            context.require_mesh(function.mesh()).map_err(|error| match error {
                Error::Lowering(LoweringError::MeshTopologyMismatch { expected, .. }) => {
                    Error::from(ExportError::MeshMismatch { expected: function.mesh().clone(), actual: expected })
                }
                error => error,
            })?;
        }

        // A call inside a manual region (e.g., the body of a `shard_map`) runs the exported module on the local shards
        // of the region, through the import that a call outside of it uses, and its boundary constraints already name
        // only the free axes of the region. That is only well-defined when nothing at the boundary or in the module
        // names a manual axis of the region, which a nested sharding would bind twice, and when the module has no host
        // callbacks, which a partitioned export wraps in manual computations of its own.
        let bound_manual_axes = context.bound_manual_axes();
        if !bound_manual_axes.is_empty() {
            if !shardy_partitioner {
                return Err(LoweringError::UnsupportedOperation {
                    operation: EXPORTED_CALL_OPERATION_NAME.to_string(),
                    reason: "an exported function that Shardy does not partition (e.g., one with bounded dynamic \
                             shapes) cannot be called inside a manual region"
                        .to_string(),
                }
                .into());
            }

            let boundary_mapping = function.boundary_mapping();
            if boundary_mapping.has_ordered_io()
                || boundary_mapping.has_unordered_io()
                || boundary_mapping.requires_assertion_handler()
            {
                return Err(LoweringError::UnsupportedOperation {
                    operation: EXPORTED_CALL_OPERATION_NAME.to_string(),
                    reason: "an exported function with I/O effects or assertions cannot be called inside a manual \
                             region"
                        .to_string(),
                }
                .into());
            }

            let hidden_input_shardings =
                function.hidden_inputs().iter().map(|input| input.sharding().clone()).collect::<Vec<_>>();
            for (kind, shardings) in [
                ("array argument", function.executable_input_shardings()),
                ("output", function.output_shardings()),
                ("hidden input", hidden_input_shardings.as_slice()),
            ] {
                for (index, sharding) in shardings.iter().enumerate() {
                    let Some(axis) = bound_manual_axes.iter().find(|axis| {
                        sharding.splits_along(axis)
                            || sharding.unreduced_axes().contains(*axis)
                            || sharding.reduced_axes().contains(*axis)
                    }) else {
                        continue;
                    };
                    return Err(LoweringError::UnsupportedOperation {
                        operation: EXPORTED_CALL_OPERATION_NAME.to_string(),
                        reason: format!(
                            "the exported function records a sharding of {kind} {index} over the mesh axis \
                             `{axis}`, which the manual region binds",
                        ),
                    }
                    .into());
                }
            }

            let module_shardings = function.module_shardings()?;
            if module_shardings.has_manual_computation() {
                return Err(LoweringError::UnsupportedOperation {
                    operation: EXPORTED_CALL_OPERATION_NAME.to_string(),
                    reason: "the module of the exported function holds a manual computation, which cannot be nested \
                             in a manual region"
                        .to_string(),
                }
                .into());
            }

            if let Some(axis) = bound_manual_axes.iter().find(|axis| module_shardings.axes().contains(*axis)) {
                return Err(LoweringError::UnsupportedOperation {
                    operation: EXPORTED_CALL_OPERATION_NAME.to_string(),
                    reason: format!(
                        "the module of the exported function holds a sharding over the mesh axis `{axis}`, which \
                         the manual region binds",
                    ),
                }
                .into());
            }
        }

        for requirement in function.runtime_requirements() {
            context.add_runtime_requirement(requirement.clone())?;
        }

        let symbol = ExportedModuleFunction::require("main", &self.function, self.digest, context.program())?;

        // The entry function of the exported module takes its hidden inputs and the public inputs that it reads,
        // in logical order, then the `i32` extent of each bounded dynamic dimension of these inputs, then the ordered
        // I/O token, and then the platform index. The operation receives the hidden inputs as its leading inputs,
        // which lower to hidden inputs of the caller (refer to `HostConstant`), so their data never becomes a literal
        // of the module of the caller. A bounded dynamic input is first cast to its exported input type and then
        // passed at the static shape of its bounds, padded with zeros, as an execution of the exported function
        // receives it. Hidden inputs are static.
        let (mut block, mlir_context, location) = (context.block(), context.mlir_context(), context.location());
        let boundary_mapping = function.boundary_mapping();
        let mut arguments = Vec::with_capacity(boundary_mapping.input_array_count() + 2);
        let mut logical_values = vec![None; boundary_mapping.input_mapping().len()];
        for (index, (slot, exported_type)) in
            boundary_mapping.input_mapping().iter().zip(function.logical_input_types()).enumerate()
        {
            let Some(slot) = slot else {
                continue;
            };

            let exported_type = exported_type.as_ref();
            let (value, input_type) = (input_values[index], &input_types[index]);
            let value = match input_type {
                Type::Array(array_type) if array_type.shape() != exported_type.shape() => {
                    let exported_type = Type::from(exported_type.clone());
                    input_type.lower_cast(value, &exported_type, &mut block, mlir_context, location)?
                }
                _ => value,
            };
            logical_values[index] = Some(value);

            let value = exported_type.lower_padded_physical_storage(
                value,
                PhysicalStoragePadding::Constant(0.0),
                &mut block,
                mlir_context,
                location,
            )?;

            let value = match shardy_partitioner {
                true => context.lower_sharding_constraint(
                    &function.executable_input_shardings()[*slot].with_unconstrained_dimensions_replicated(),
                    value,
                    OpenDimensions::None,
                    &mut block,
                    location,
                )?,
                false => value,
            };

            arguments.push(value);
        }

        for input_dimension in boundary_mapping.input_dimensions() {
            let value = logical_values[input_dimension.logical_input_index()].unwrap();
            let extent =
                block.append_operation(stable_hlo::get_dimension_size(value, input_dimension.axis(), location)?)?;
            arguments.push(extent.result(0)?.as_ref());
        }

        if boundary_mapping.has_ordered_io() {
            arguments.push(context.effect_token(EffectClass::OrderedIo)?);
        }

        if boundary_mapping.platform_index_input_index().is_some() {
            let platform_index = i64::try_from(platform_index).map_err(|_| LoweringError::UnsupportedOperation {
                operation: EXPORTED_CALL_OPERATION_NAME.to_string(),
                reason: format!("the platform index {platform_index} does not fit in a 64-bit integer"),
            })?;
            arguments.push(ArrayType::scalar(DataType::I32).lower_i64_splat(platform_index, &mut block, location)?);
        }

        // The entry function returns the arrays of the outputs that have slots, then the ordered I/O token.
        let mut result_types = boundary_mapping
            .executable_output_types(function.output_types())?
            .iter()
            .map(|r#type| Ok(r#type.lower(mlir_context, location)?.as_ref()))
            .collect::<Result<Vec<_>, Error>>()?;
        if boundary_mapping.has_ordered_io() {
            result_types.push(mlir_context.stable_hlo_token_type()?.as_ref());
        }

        let call = block.append_operation(func::call(
            symbol.as_ref(),
            func::CallProperties {
                arguments: arguments
                    .iter()
                    .map(|value| ValueAndAttributes { value: *value, attributes: None })
                    .collect(),
                results: result_types
                    .iter()
                    .map(|r#type| TypeAndAttributes { r#type: *r#type, attributes: None })
                    .collect(),
                no_inline: false,
            },
            location,
        )?)?;

        let mut results = (0..result_types.len())
            .map(|index| Ok(call.result(index)?.as_ref()))
            .collect::<Result<Vec<_>, Error>>()?;

        if boundary_mapping.has_ordered_io()
            && let Some(token) = results.pop()
        {
            context.set_effect_token(EffectClass::OrderedIo, token);
        }

        // The entry function returns the `i64` extent of each bounded dynamic dimension of its outputs after their
        // arrays, and each extent is set on its output again, so that the extents of the outputs do not depend on how
        // XLA propagates them out of the call.
        let extent_type = ArrayType::scalar(DataType::I32).lower(mlir_context, location)?;
        for output_dimension in boundary_mapping.output_dimensions() {
            let index = output_dimension.logical_output_index();
            let slot = boundary_mapping.output_mapping()[index].unwrap();
            let extent = results[output_dimension.executable_output_index()];
            let extent = block.append_operation(stable_hlo::convert(extent, extent_type, location)?)?;
            let output = block.append_operation(stable_hlo::set_dimension_size(
                results[slot],
                extent.result(0)?.as_ref(),
                function.output_types()[index].lower(mlir_context, location)?,
                output_dimension.axis(),
                location,
            )?)?;
            results[slot] = output.result(0)?.as_ref();
        }

        // Outputs without slots are statically shaped arrays of the zero data type, which need no data. An output
        // whose type refines its exported output type (e.g., with a static extent that the inputs determine) is cast
        // to that type.
        let mut outputs = Vec::with_capacity(output_types.len());
        for (index, slot) in boundary_mapping.output_mapping().iter().enumerate() {
            let exported_type = &function.output_types()[index];
            let output = match slot {
                Some(slot) => results[*slot],
                None => exported_type.lower_i64_splat(0, &mut block, location)?,
            };
            let output = match &output_types[index] {
                Type::Array(output_type) if output_type.shape() != exported_type.shape() => {
                    let exported_type = Type::from(exported_type.clone());
                    exported_type.lower_cast(output, &output_types[index], &mut block, mlir_context, location)?
                }
                _ => output,
            };
            let output = match shardy_partitioner && !function.open_outputs()[index] {
                true => context.lower_sharding_constraint(
                    &function.output_shardings()[index].with_unconstrained_dimensions_replicated(),
                    output,
                    OpenDimensions::None,
                    &mut block,
                    location,
                )?,
                false => output,
            };
            outputs.push(output);
        }

        Ok(outputs)
    }
}

/// Key of the private function that lowering imports for a function of the module of an exported function.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct ExportedModuleFunctionKey {
    /// Symbol of the function in the exported module.
    name: String,

    /// SHA-256 digest of the record of the exported function.
    digest: [u8; 32],
}

/// Function of the module of an exported function, which lowering imports as a private function of the module of a
/// caller. Every function of the exported module is imported this way, and each import renames the references to the
/// other functions to the symbols that the module of the caller holds them under.
struct ExportedModuleFunction {
    /// Symbol of the function in the exported module.
    name: String,

    /// Exported function whose module holds the function.
    function: Arc<ExportedFunction>,

    /// SHA-256 digest of the record of [`Self::function`].
    digest: [u8; 32],
}

impl ExportedModuleFunction {
    /// Returns the symbol of the private function that the module of `context` holds for the function named `name` of
    /// the module of `function`, whose record has the SHA-256 digest `digest`, and registers that private function when
    /// the module holds none yet.
    fn require(
        name: &str,
        function: &Arc<ExportedFunction>,
        digest: [u8; 32],
        context: &ProgramLoweringContext,
    ) -> Result<Rc<str>, Error> {
        let key = ExportedModuleFunctionKey { name: name.to_string(), digest };

        // The symbols of the private functions that lowering imports from exported modules derive from `exported`.
        let symbol = match name {
            "main" => "exported".to_string(),
            name => format!("exported.{name}"),
        };

        let body = || {
            let program = Self { name: name.to_string(), function: function.clone(), digest };
            Ok(PrivateFunctionBody::Program(Rc::new(program)))
        };

        Ok(Rc::clone(context.require_function(key, &symbol, body)?.symbol()))
    }
}

impl PrivateFunctionProgram for ExportedModuleFunction {
    fn lower_private_function<'c, 't: 'c>(
        &self,
        symbol: &str,
        lowering_context: &ProgramLoweringContext,
        mlir_context: &'c MlirContext<'t>,
        location: LocationRef<'c, 't>,
    ) -> Result<func::DetachedFuncOperation<'c, 't>, Error> {
        let _ = location;

        mlir_context.load_dialect(DialectHandle::func()?)?;
        mlir_context.load_dialect(DialectHandle::stable_hlo()?)?;
        mlir_context.load_dialect(DialectHandle::shardy()?)?;

        let module = self.function.deserialize_module(mlir_context)?;
        if self.name == "main" {
            self.function.validate_module(&module)?;
        }

        // The module holds functions and the mesh that their shardings refer to, which is not imported.
        let body = module.body()?;
        let mut names = Vec::new();
        for operation in body.operations()? {
            let operation = operation?;
            let operation_name = operation.name();
            let operation_name = operation_name
                .as_str()
                .map_err(|_| ExportError::MalformedArtifact {
                    reason: "an operation name is not valid UTF-8".to_string(),
                })?
                .to_string();
            match operation_name.as_str() {
                "func.func" => {
                    let name = operation.string_attribute("sym_name")?.string();
                    let name = name.as_str().map_err(|_| ExportError::MalformedArtifact {
                        reason: "a symbol name is not valid UTF-8".to_string(),
                    })?;
                    names.push(name.to_string());
                }
                "sdy.mesh" => {}
                _ => {
                    return Err(ExportError::MalformedArtifact {
                        reason: format!(
                            "the module holds `{operation_name}` at its top level, which \
                             `{EXPORTED_CALL_OPERATION_NAME}` cannot import",
                        ),
                    }
                    .into());
                }
            }
        }

        let symbols = names
            .iter()
            .map(|name| Ok(Self::require(name, &self.function, self.digest, lowering_context)?.to_string()))
            .collect::<Result<Vec<_>, Error>>()?;

        // The functions are renamed in two steps, through symbols that neither the exported module nor the module
        // of the caller can hold, so that renaming one function never captures the references to another.
        let module_operation = module.as_operation()?;
        let temporary_symbols =
            (0..names.len()).map(|index| format!("ryft.exported.import.{index}")).collect::<Vec<_>>();
        for (old_symbols, new_symbols) in [(&names, &temporary_symbols), (&temporary_symbols, &symbols)] {
            for (old_symbol, new_symbol) in old_symbols.iter().zip(new_symbols) {
                if !module_operation.replace_symbol(old_symbol.as_str(), new_symbol.as_str()).is_success() {
                    return Err(ExportError::MalformedArtifact {
                        reason: format!("the references to `@{old_symbol}` cannot be renamed"),
                    }
                    .into());
                }
            }

            for operation in body.operations()? {
                let mut operation = operation?;
                if operation.name().as_str() != Ok("func.func") {
                    continue;
                }

                let name = operation.string_attribute("sym_name")?.string();
                let name = name.as_str().map_err(|_| ExportError::MalformedArtifact {
                    reason: "a symbol name is not valid UTF-8".to_string(),
                })?;
                if let Some(index) = old_symbols.iter().position(|old_symbol| old_symbol == name) {
                    operation.set_attribute("sym_name", mlir_context.string_attribute(new_symbols[index].as_str()));
                }
            }
        }

        // The function is detached from the exported module, which is dropped afterwards, and becomes private.
        let mut function = None;
        for operation in body.operations()? {
            let operation = operation?;
            if operation.name().as_str() == Ok("func.func")
                && operation.string_attribute("sym_name")?.string().as_str() == Ok(symbol)
            {
                function = Some(operation);
            }
        }

        let function = function.ok_or_else(|| ExportError::MalformedArtifact {
            reason: format!("the module has no function `@{}`", self.name),
        })?;

        // SAFETY: The results of a `func.func` are not referenced, so removing it leaves no dangling reference, and
        // its handle is transferred to the returned operation, whose drop destroys it, so the detached operation that
        // `remove_operation` returns is forgotten rather than dropped.
        let function = unsafe {
            let (_, detached) = body.remove_operation(function)?;
            let detached = detached.ok_or_else(|| ExportError::MalformedArtifact {
                reason: format!("the function `@{}` cannot be detached", self.name),
            })?;
            let handle = detached.to_c_api();
            std::mem::forget(detached);
            func::DetachedFuncOperation::from_c_api(handle, mlir_context)?
        };

        let mut function = function;
        function.set_attribute("sym_visibility", mlir_context.symbol_visibility_attribute(SymbolVisibility::Private));
        Ok(function)
    }
}

#[cfg(test)]
mod tests {
    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use ryft_core::macros::check_operation_transposition;
    use ryft_core::{
        AddOperation, Assert, AssertOperation, BatchAxis, BatchAxisSpecification, CaptureReference, Compare,
        CompositeJvpRule, CompositeOperation, CompositeTransposeOperation, Concatenate, Condition, ConditionOperation,
        ConstrainSharding, ConvertElementType, ConvertElementTypeOperation, Cos, CustomRuleDefinition,
        CustomRuleRegistration, Differentiate, DifferentiationTracer, Dimension as CoreDimension, DimensionBounds,
        DimensionFromScalarOperation, DimensionType, DimensionValue, DimensionVariable, DomainTracingContext,
        DotDimensionNumbers, DotOperation, DotsSavable, EagerInterpretationDriver, EmptyRegionDriver, Fill,
        GatherDimensionNumbers, ImportingContext, IotaOperation, Layout, Maximum, Memory, MeshAxis, MeshAxisType,
        MulOperation, NamedComposite, NothingSavable, PartialEvaluationContext, PartialEvaluationValue, PartialTracer,
        Place, Placeholder, Placement, Print, PrintOperation, ProgramBuilder as CoreProgramBuilder, Reduce,
        ReductionKind, ReferenceNewOperation, ReferenceReadOperation, RegionDriver, RematerializeOperation,
        ResidualInputSource, ResidualPolicyReference, SaveOnlyTheseNames, ScanOptions, Shape, ShardMapBoundary,
        ShardMapError, ShardMapOptions, ShardingDimension, Sin, SinOperation, StagingContext, StopGradient,
        TagOperation, ThroughCapture, TiledLayout, UnreducedKind, ValueProjection, ZeroOperation, batch, rematerialize,
        scan, shard_map,
    };
    use ryft_mlir::Location;
    use ryft_pjrt::{
        BufferSpecification, BufferType, ExecutionDeviceInputs, ExecutionFence, ExecutionInput, Program as PjrtProgram,
    };

    use crate::arrays::retained::SessionConstant;
    use crate::lowering::rules::tests::test_lowering_rules;
    use crate::lowering::tests::{
        ProgramBuilder, add_call, execute_mixed_program, identity_branch, lower_replicated_shard_map_body, neg_branch,
        test_manual_mesh, test_vector_type, unproject_plain_program,
    };
    use crate::operations::debugging::PrintCapture;
    use crate::sessions::tests::{
        domain_mesh, f32_scalar, f32_vector, program_array, read_sharded_f32_array, two_device_mesh,
    };
    use crate::tests::{
        PrintCaptureExecution, cpu_client, execution_client, logical_mesh_2x2, read_addressable_f32s,
        session_with_print_capture, test_compilation_options, values_from_bytes, values_to_bytes,
    };
    use crate::{
        ArrayCompilationTracer, CompilationOptions, CompiledFunction, CustomCallOperationExtension, Dimension,
        ExportOptions, FromPjrt, LogicalMeshExtension, LoweringOptions, ProgramLoweringExtension, RetainedArray,
        RuntimeRequirement, StagedFunction, ToPjrt, Tracer, compile, ensure_print_handler_is_registered, stage,
    };

    use super::*;

    /// Compiles and executes an array-only `f32` fixture using its declared unsharded program signature. With
    /// `prints`, the program's prints write to it instead of standard error.
    fn execute_f32_program(
        client: &'static ryft_pjrt::Client<'static>,
        program: &FlatProgram<Session>,
        values: Vec<Vec<f32>>,
        prints: Option<&PrintCapture>,
    ) -> Result<Vec<Vec<f32>>, Error> {
        for r#type in program.input_types().iter() {
            assert!(matches!(r#type, Type::Array(r#type) if r#type.data_type() == DataType::F32));
        }
        let values = values.iter().map(|values| values_to_bytes(values)).collect();
        Ok(execute_array_program(client, program, values, prints)?
            .iter()
            .map(|bytes| values_from_bytes::<f32>(bytes))
            .collect())
    }

    /// Compiles and executes an array-only fixture using its declared unsharded program signature, with each input
    /// and output given as the native-endian bytes of its elements. With `prints`, the program's prints write to it
    /// instead of standard error.
    fn execute_array_program(
        client: &'static ryft_pjrt::Client<'static>,
        program: &FlatProgram<Session>,
        values: Vec<Vec<u8>>,
        prints: Option<&PrintCapture>,
    ) -> Result<Vec<Vec<u8>>, Error> {
        let array_type = |r#type: &Type| match r#type {
            Type::Array(r#type) => r#type.clone(),
            _ => panic!("expected an array signature"),
        };
        let input_types = program.input_types().iter().map(array_type).collect::<Vec<_>>();
        let output_types = program.output_types().iter().map(array_type).collect::<Vec<_>>();
        let module = program.to_rendered_mlir(
            "main",
            &LoweringOptions::new()
                .without_pruning()
                .with_input_types(&input_types)
                .with_output_types(&output_types)
                .without_boundary_shardings(),
        )?;
        let executable = client
            .compile(&PjrtProgram::Mlir { bytecode: module.into_bytes() }, &test_compilation_options(client, None))?;
        let device = executable.addressable_devices()?.remove(0);
        assert_eq!(values.len(), program.input_count());
        let inputs = values
            .into_iter()
            .zip(program.input_types().into_owned())
            .map(|(values, r#type)| {
                let Type::Array(r#type) = r#type else {
                    panic!("expected an array input");
                };
                let shape = r#type.static_shape().ok_or_else(|| ProgramError::InvalidArgument {
                    message: format!("the input type `{}` has no static shape", r#type),
                })?;
                let dimensions = shape.dimensions().iter().map(|value| *value as u64).collect::<Vec<_>>();
                let buffer = client.buffer(
                    values.as_slice(),
                    r#type.data_type().to_pjrt(),
                    &dimensions,
                    None,
                    device.clone(),
                    None,
                )?;
                Ok(ExecutionInput { buffer: Arc::new(buffer), donatable: false })
            })
            .collect::<Result<Vec<_>, Error>>()?;
        let capture = prints.map(|prints| PrintCaptureExecution::new(client, prints)).transpose()?;
        executable
            .execute(
                vec![ExecutionDeviceInputs { inputs: &inputs, ..Default::default() }],
                Vec::new(),
                0,
                capture.as_ref().map(PrintCaptureExecution::context).transpose()?,
                Some(file!()),
                None,
                None,
                capture.as_ref().map_or(&[], PrintCaptureExecution::options),
            )?
            .block_until_ready()?
            .remove(0)
            .outputs
            .iter()
            .map(|output| Ok(output.copy_to_host(None)?.r#await()?))
            .collect()
    }

    /// Builds the flat callee `f(x) = x + x` over a vector type, returned behind an [`Arc`] so callers control
    /// whether `call` sites share one program (i.e., by pointer identity) or use structurally identical distinct
    /// programs.
    fn add_self_callee(input_type: ArrayType) -> Result<Arc<FlatProgram<Session>>, Error> {
        let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(input_type.into());
        let output = builder.add_instruction(AddOperation::new(), Vec::new(), vec![input, input], None)?[0];
        Ok(Arc::new(builder.build(vec![output], vec![Placeholder], vec![Placeholder])?))
    }

    /// Lowers an outer program that calls each of `callees` once on its input and sums the call outputs, returning the
    /// module text.
    fn lower_call_sum_module(callees: Vec<Arc<FlatProgram<Session>>>) -> Result<String, Error> {
        let array_type = test_vector_type(4);
        let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(array_type.clone().into());
        let mut accumulator: Option<AtomId> = None;
        for callee in callees {
            let call_output = add_call(&mut builder, &callee, vec![input]);
            accumulator = Some(match accumulator {
                None => call_output,
                Some(previous) => {
                    builder.add_instruction(AddOperation::new(), Vec::new(), vec![previous, call_output], None)?[0]
                }
            });
        }
        let program = builder.build::<Vec<Constant>, Vec<Constant>>(
            accumulator.into_iter().collect(),
            vec![Placeholder],
            vec![Placeholder],
        )?;
        let input_types = vec![array_type.clone()];
        let output_types = vec![array_type];
        program.to_rendered_mlir(
            "main",
            &LoweringOptions::new()
                .without_pruning()
                .with_input_types(&input_types)
                .with_output_types(&output_types)
                .without_boundary_shardings(),
        )
    }

    /// Returns the first `call` of the entry region of `program`, which a caller stages for a compiled function, and
    /// its callee.
    fn first_call<Input, Output>(
        program: &Program<Constant, Operation, Input, Output>,
    ) -> Result<(CallOperation<Type>, Arc<FlatProgram<Session>>), Error>
    where
        Input: Parameterized<Constant>,
        Output: Parameterized<Constant>,
    {
        let region = program.entry_region_ref();
        for instruction in region.instructions() {
            if let Operation::Call(operation) = instruction.operation() {
                let callee = Arc::new(region.with_id(instruction.regions()[0])?.to_program());
                return Ok((operation.clone(), callee));
            }
        }
        Err(ProgramError::InvalidArgument { message: "the program has no `call`".to_string() }.into())
    }

    /// Returns the number of shared private functions that [`register_shared_call_functions`] registers for
    /// `program`.
    fn planned_function_count(program: &FlatProgram<Session>) -> Result<usize, Error> {
        let lowering_context = ProgramLoweringContext::new();
        register_shared_call_functions(program, &lowering_context)?;
        Ok((0..).take_while(|index| lowering_context.function(*index).is_some()).count())
    }

    /// Builds the flat callee `f(x) = c` over a scalar `f32` input `x`, whose output is the constant `c` (i.e.,
    /// `literal`), or an array like `x` that `fill_like` fills with `c` when `fills` is true.
    fn literal_callee(literal: f32, fills: bool) -> Result<Arc<FlatProgram<Session>>, Error> {
        let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(ArrayType::scalar(DataType::F32).into());
        let literal = CoreArray::scalar(literal)?;
        let output = match fills {
            false => builder.add_instruction(ConstantOperation::new(literal), Vec::new(), Vec::new(), None)?[0],
            true => {
                let fill = FillLikeOperation::<ArrayType>::new(literal)?;
                builder.add_instruction(fill, Vec::new(), vec![input], None)?[0]
            }
        };
        Ok(Arc::new(builder.build(vec![output], vec![Placeholder], vec![Placeholder])?))
    }

    /// Builds the flat callee over a scalar input of type `scalar_type` that adds the session constant of each of
    /// `constants` to its input, in order.
    fn session_constant_callee(
        scalar_type: &Type,
        constants: &[&RetainedArray],
    ) -> Result<Arc<FlatProgram<Session>>, Error> {
        let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
        let mut value = builder.add_input(scalar_type.clone());
        for constant in constants {
            let constant = builder.add_constant(Constant::Session((*constant).clone()));
            value = builder.add_instruction(AddOperation::new(), Vec::new(), vec![value, constant], None)?[0];
        }
        Ok(Arc::new(builder.build(vec![value], vec![Placeholder], vec![Placeholder])?))
    }

    /// Builds a program over a scalar input of type `scalar_type` that calls each of `callees` in order, on the output
    /// of the previous call, and returns the output of the last one.
    fn call_chain(scalar_type: &Type, callees: &[&Arc<FlatProgram<Session>>]) -> Result<FlatProgram<Session>, Error> {
        let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
        let mut value = builder.add_input(scalar_type.clone());
        for callee in callees {
            value = add_call(&mut builder, callee, vec![value]);
        }
        Ok(builder.build(vec![value], vec![Placeholder], vec![Placeholder])?)
    }

    /// Builds a program whose one instruction is a replicated manual `shard_map` of the identity over a vector.
    fn shard_map_program() -> Result<FlatProgram<Session>, Error> {
        let vector_type = test_vector_type(4);
        let body = {
            let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
            let input = builder.add_input(vector_type.clone().into());
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![input], vec![Placeholder], vec![Placeholder])?
        };
        let mesh = test_manual_mesh("x", 1);
        let sharding = Sharding::replicated(mesh.clone(), 1);
        let boundary = ShardMapBoundary::new(mesh, vec![sharding.clone()], vec![sharding], vec!["x".to_string()])
            .map_err(ProgramError::from)?;
        let operation = ShardMapOperation::from_program(&body, vec![vector_type.clone().into()], boundary)
            .map_err(ProgramError::from)?;
        let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(vector_type.into());
        let body = builder.import_program(body);
        let shard_map = Operation::ShardMap(Box::new(operation));
        let output = builder.add_instruction(shard_map, vec![body], vec![input], None)?[0];
        Ok(builder.build(vec![output], vec![Placeholder], vec![Placeholder])?)
    }

    /// Returns a session of a CPU client with `device_count` devices, the mesh `x` of all of them, and the function
    /// that computes the elementwise sine of an `f32` vector with four elements on that mesh, exported for the platform
    /// of the session and passed through a serialization round trip.
    fn exported_sine(device_count: usize) -> Result<(Session, DeviceMesh, ExportedFunction), Error> {
        let client = cpu_client(device_count);
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", device_count);
        let staged = StagedFunction::<ArrayType, ArrayType>::stage(
            |_, _, input| Ok(input.sin()?),
            Vec::new(),
            ArrayType::new_static(DataType::F32, [4]),
            CompilationOptions::new(mesh.clone()),
        )?;
        let exported = session.export_staged_function(&staged, &ExportOptions::new())?;
        Ok((session, mesh, ExportedFunction::deserialize(&exported.serialize()?)?))
    }

    /// Returns the function that adds `capture` to an `f32` vector input of its type, staged on `mesh` and exported for
    /// the platform of `session` with a serialization round trip, so that `capture` is its one hidden input.
    fn exported_add_capture(session: &Session, mesh: &DeviceMesh, capture: Array) -> Result<ExportedFunction, Error> {
        let input_type = ArrayType::new(capture.r#type().data_type(), capture.r#type().shape().clone());
        let staged = StagedFunction::<ArrayType, ArrayType>::stage(
            |_, captures, input| Ok(captures[0].clone() + input),
            vec![capture],
            input_type,
            CompilationOptions::new(mesh.clone()),
        )?;
        let exported = session.export_staged_function(&staged, &ExportOptions::new())?;
        ExportedFunction::deserialize(&exported.serialize()?)
    }

    /// Stages the function over an `f32` vector of `4 * extent` elements on the mesh `x` of four devices (i.e.,
    /// `mesh`) that calls `exported` on each local shard of `extent` elements inside a `shard_map` that is manual over
    /// `x` and that assembles its output from the local outputs as it splits its input.
    fn call_in_manual_region(
        exported: &ExportedFunction,
        mesh: &DeviceMesh,
        extent: usize,
    ) -> Result<StagedFunction<ArrayType, ArrayType>, Error> {
        let manual_mesh = LogicalMesh::new(vec![MeshAxis::new("x", 4, MeshAxisType::Manual)?])?;
        let manual_sharding = Sharding::new(manual_mesh.clone(), vec![ShardingDimension::sharded(["x"])])?;
        StagedFunction::<ArrayType, ArrayType>::stage(
            |_, _, input| {
                Ok(shard_map(
                    |local_input| Ok(exported.call(vec![local_input])?.remove(0)),
                    input,
                    manual_mesh.clone(),
                    manual_sharding.clone(),
                    manual_sharding.clone(),
                    ShardMapOptions::new(),
                )
                .map_err(ProgramError::from)?)
            },
            Vec::new(),
            ArrayType::new_static(DataType::F32, [4 * extent]),
            CompilationOptions::new(mesh.clone()),
        )
    }

    /// Returns a session of a CPU client with one device, the mesh `x` of that device, and the function `f(x) = x + x`
    /// over an `f32[2, n]` array whose extent `n` is in `[1, 8)`, both staged and exported for the platform of the
    /// session and passed through a serialization round trip.
    fn exported_bounded_dynamic_double()
    -> Result<(Session, DeviceMesh, StagedFunction<ArrayType, ArrayType>, ExportedFunction), Error> {
        let client = cpu_client(1);
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let extent = DimensionVariable::new("n", DimensionBounds::new(1, Some(8))?);
        let staged = StagedFunction::<ArrayType, ArrayType>::stage(
            |_, _, input| Ok(input.clone() + input),
            Vec::new(),
            ArrayType::new(DataType::F32, Shape::new(vec![CoreDimension::Static(2), CoreDimension::Dynamic(extent)])),
            CompilationOptions::new(mesh.clone()),
        )?;
        let exported = session.export_staged_function(&staged, &ExportOptions::new())?;
        let exported = ExportedFunction::deserialize(&exported.serialize()?)?;
        Ok((session, mesh, staged, exported))
    }

    /// Returns the `f32[2, extent]` array of `session` on `mesh` whose elements are `0, 1, 2, ...` in row-major order.
    fn f32_matrix(session: &Session, mesh: &DeviceMesh, extent: usize) -> Result<Array, Error> {
        let values = (0..2 * extent).map(|value| value as f32).collect::<Vec<_>>();
        Array::from_host_buffer(
            session,
            ArrayType::new_static(DataType::F32, [2, extent]),
            mesh.clone(),
            None,
            values_to_bytes(&values).as_slice(),
        )
    }

    #[test]
    fn test_call_operation_interpretation() -> Result<(), Error> {
        /// Test-only interpretation driver that rejects every operation that it is asked to bind, naming the operation
        /// and the number of its regions, and interprets regions as the eager driver that it wraps interprets them.
        struct RejectingBindDriver<'r>(EagerInterpretationDriver<'r, Constant, Operation>);

        impl RegionDriver<Constant, Operation> for RejectingBindDriver<'_> {
            fn regions<'r>(&'r self) -> impl Iterator<Item = RegionRef<'r, Constant, Operation>>
            where
                Constant: 'r,
                Operation: 'r,
            {
                self.0.regions()
            }
        }

        impl InterpretationDriver<Session> for RejectingBindDriver<'_> {
            fn interpret_region(
                &self,
                context: &Session,
                index: usize,
                inputs: Vec<Value>,
            ) -> Result<Vec<Value>, ProgramError> {
                self.0.interpret_region(context, index, inputs)
            }

            fn bind(
                &self,
                context: &Session,
                operation: Operation,
                regions: AttachedRegions<'_, Constant, Operation>,
                inputs: &[Value],
            ) -> Result<Vec<Value>, ProgramError> {
                let _ = (context, inputs);
                let message =
                    format!("the driver rejects `{}` with region count {}", operation.name(), regions.region_count());
                Err(ProgramError::InvalidArgument { message })
            }
        }

        // The interpretation rule of a call binds the call, with its whole callee as its one region, through the driver
        // that it receives, which here rejects it, whether or not the body of a scan in the callee reads a capture of
        // the callee.
        let session = Session::builder().client(cpu_client(2)).build()?;
        let mesh = two_device_mesh(session.client(), MeshAxisType::Explicit);
        let split = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])])?;
        let bytes = values_to_bytes(&[1f32, 2.0, 3.0, 4.0]);
        let vector_type = ArrayType::new_static(DataType::F32, [4]);
        let capture = Array::from_host_buffer(&session, vector_type, mesh.clone(), Some(split), bytes)?;
        let input_type = ArrayType::new_static(DataType::F32, [1, 4]);
        for reads_capture in [false, true] {
            let function: CompiledFunction<ArrayType, ArrayType> = compile(
                |stack: ArrayCompilationTracer| {
                    if !reads_capture {
                        return stack;
                    }
                    let scanned = scan(
                        |_, (), slice| {
                            let capture = ImportingContext::<Session, ThroughCapture>::import(
                                slice.context(),
                                Value::Array(capture.clone()),
                            )?;
                            let slice = ValueProjection::<ArrayType>::into_projected(slice)?;
                            let capture = ValueProjection::<ArrayType>::into_projected(capture)?;
                            Ok(((), (slice + capture).into_value()))
                        },
                        (),
                        stack.into_value(),
                        ScanOptions::new(),
                    );
                    ValueProjection::<ArrayType>::into_projected(scanned.unwrap().1).unwrap()
                },
                input_type.clone(),
                &session,
                CompilationOptions::new(mesh.clone()),
            )?;
            let caller: StagedFunction<ArrayType, ArrayType> =
                stage(|x| function.call(x).unwrap(), input_type.clone(), CompilationOptions::new(mesh.clone()))?;
            let program = caller.source_program().to_program_with_lifted_captures()?;
            let (operation, callee) = first_call(&program)?;
            let regions = AttachedRegions::Callees(std::slice::from_ref(&callee));
            let bytes = values_to_bytes(&[0f32; 4]);
            let input = Array::from_host_buffer(&session, input_type.clone(), mesh.clone(), None, bytes)?;
            let mut inputs = caller.source_program().captures().to_vec();
            inputs.push(Value::Array(input));
            let driver = RejectingBindDriver(EagerInterpretationDriver::new(&regions));
            let bound = operation.interpret(&session, &driver, &inputs).map_err(|error| error.to_string());
            let expected = Err("the driver rejects `call` with region count 1".to_string());
            assert_eq!(
                (inputs.len(), bound.map(|outputs| outputs.len())),
                (if reads_capture { 2 } else { 1 }, expected),
            );
        }
        Ok(())
    }

    #[test]
    fn test_call_operation_interpretation_receives_inputs_and_returns_outputs_as_an_execution() -> Result<(), Error> {
        let client = cpu_client(2);
        let mesh = two_device_mesh(client, MeshAxisType::Auto);
        let session = Session::builder().client(client).build()?;
        let matrix_type = ArrayType::new_static(DataType::F32, [4, 2]);
        let values = (1..=8).map(|value| value as f32).collect::<Vec<_>>();
        let replicated = Sharding::replicated(mesh.logical_mesh().clone(), 2);
        let split = Sharding::new(
            mesh.logical_mesh().clone(),
            vec![ShardingDimension::sharded(["x"]), ShardingDimension::Replicated],
        )?;
        let column_major = Layout::Tiled(TiledLayout::new(vec![0, 1], vec![]));
        type Observation = Result<(usize, Option<Layout>, Vec<f32>), String>;
        let observe = |array: Array| -> Observation {
            let values = array.copy_to_host_bytes().map_err(|error| error.to_string())?;
            Ok((array.addressable_shards().count(), array.layout().cloned(), values_from_bytes::<f32>(&values)))
        };

        // An identity whose input override is the sharding of its input is applied directly, through a call, and
        // through the interpretation rule of its call in a caller, to an input that holds the buffers of only some of
        // its local devices. The rule supplies a missing buffer from a local replica of the same contribution, rejects
        // an input with a contribution that no local replica holds with the error of the execution, and returns an
        // output without the layout of its input, which the declaration of the output omits, as an execution of the
        // callee does.
        for sharding in [&replicated, &split] {
            let options = CompilationOptions::new(mesh.clone()).with_input_shardings(vec![sharding.clone()]);
            let callee: CompiledFunction<ArrayType, ArrayType> =
                compile(|x: ArrayCompilationTracer| x, matrix_type.clone(), &session, options)?;
            let caller: StagedFunction<ArrayType, ArrayType> =
                stage(|x| callee.call(x).unwrap(), matrix_type.clone(), CompilationOptions::new(mesh.clone()))?;
            let program = caller.source_program().to_program_with_lifted_captures()?;
            let (operation, nested) = first_call(&program)?;
            let regions = AttachedRegions::Callees(std::slice::from_ref(&nested));
            for layout in [None, Some(column_major.clone())] {
                let input_type = matrix_type.clone().with_layout(layout.clone());
                let input = Array::from_host_buffer(
                    &session,
                    input_type.clone(),
                    mesh.clone(),
                    Some(sharding.clone()),
                    values_to_bytes(&values),
                )?;
                for buffer_count in [2, 1, 0] {
                    let buffers = input
                        .addressable_shards()
                        .take(buffer_count)
                        .map(|shard| {
                            let buffer = shard.buffer().ok_or_else(|| ProgramError::InvalidArgument {
                                message: "the shard holds no buffer".to_string(),
                            })?;
                            Ok(buffer.copy_to_memory(buffer.memory()?)?)
                        })
                        .collect::<Result<_, Error>>()?;
                    let partial = Array::from_addressable_buffers(
                        &session,
                        input_type.clone(),
                        mesh.clone(),
                        Some(sharding.clone()),
                        buffers,
                    )?;
                    let mut inputs = caller.source_program().captures().to_vec();
                    inputs.push(Value::Array(partial.clone()));
                    let executed = callee.executable().execute(&session, partial.clone());
                    let executed = executed.map_err(|error| error.to_string()).and_then(observe);
                    let called = callee.call(partial).map_err(|error| error.to_string()).and_then(observe);
                    let interpreted = operation
                        .interpret(&session, &EagerInterpretationDriver::new(&regions), &inputs)
                        .map_err(|error| error.to_string())
                        .and_then(|mut outputs| match outputs.remove(0) {
                            Value::Array(array) => observe(array),
                            _ => panic!("expected an array"),
                        });
                    let expected: Observation = match (sharding == &split, buffer_count) {
                        (_, 0) => Err("input array #0 has no addressable shard for device 0".to_string()),
                        (true, 1) => Err("input array #0 has no addressable shard for device 1".to_string()),
                        _ => Ok((2, None, values.clone())),
                    };
                    assert_eq!(
                        (executed, called, interpreted),
                        (expected.clone(), expected.clone(), expected),
                        "{sharding} {layout:?} {buffer_count}",
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn test_call_operation_interpretation_returns_outputs_with_the_reduction_state_of_output_overrides()
    -> Result<(), Error> {
        // An output override can state reduction state over an auto mesh axis, which no type records, and a direct
        // execution returns its output with that runtime placement. An eager call, the interpretation of a staged
        // caller, and the interpretation rule of the call return the same placement and the same shards, because the
        // program of an eager call returns each output with the override of the callee rather than as its own exit
        // would place it.
        let client = cpu_client(2);
        let session = Session::builder().client(client).build()?;
        let mesh = two_device_mesh(client, MeshAxisType::Auto);
        let r#type = ArrayType::new_static(DataType::F32, [2]);
        let replicated = Sharding::replicated(mesh.logical_mesh().clone(), 1);
        let input = Array::from_host_buffer(
            &session,
            r#type.clone(),
            mesh.clone(),
            Some(replicated.clone()),
            values_to_bytes(&[2f32, 3.]),
        )?;
        let observe =
            |array: Array| (array.sharding().to_string(), read_addressable_f32s(&array), array.is_committed());
        for (sharding, shards) in [
            (replicated.clone().with_unreduced_axes(["x"])?, vec![vec![2f32, 3.], vec![0., 0.]]),
            (replicated.clone().with_reduced_axes(["x"])?, vec![vec![2., 3.], vec![2., 3.]]),
            (replicated.clone(), vec![vec![2., 3.], vec![2., 3.]]),
        ] {
            let function: CompiledFunction<ArrayType, ArrayType> = compile(
                |input: ArrayCompilationTracer| input,
                r#type.clone(),
                &session,
                CompilationOptions::new(mesh.clone()).with_output_shardings(vec![sharding.clone()]),
            )?;
            let expected = (sharding.to_string(), shards, true);
            assert_eq!(observe(function.executable().execute(&session, input.clone())?), expected);
            assert_eq!(observe(function.call(input.clone())?), expected);

            let staged: StagedFunction<ArrayType, ArrayType> =
                stage(|input| function.call(input).unwrap(), r#type.clone(), CompilationOptions::new(mesh.clone()))?;
            let program = staged.source_program().to_program_with_lifted_captures()?;
            let interpreted = program.interpret_in_context(&session, vec![Value::Array(input.clone())])?;
            assert_eq!(observe(program_array(&interpreted[0]).clone()), expected);

            let (operation, callee) = first_call(staged.source_program().program())?;
            let regions = AttachedRegions::Callees(std::slice::from_ref(&callee));
            let applied = operation.interpret(
                &session,
                &EagerInterpretationDriver::new(&regions),
                &[Value::Array(input.clone())],
            )?;
            assert_eq!(observe(program_array(&applied[0]).clone()), expected);
        }
        Ok(())
    }

    #[test]
    fn test_call_operation_interpretation_binds_the_captures_that_nested_regions_read() -> Result<(), Error> {
        // The body of a scan in the callee of a call reads a capture of the callee through a capture constant (refer to
        // `used_captures`), which the lowering of the whole callee binds to the input that the call receives
        // for the capture. The interpretation rule of the call returns what `.call` and an execution of the callee
        // return, on the same devices and with the same commitment, also for a capture that lives on another mesh of
        // the same devices in the opposite order.
        let session = Session::builder().client(cpu_client(2)).build()?;
        let mesh = two_device_mesh(session.client(), MeshAxisType::Explicit);
        let reversed_mesh =
            DeviceMesh::new(mesh.logical_mesh().clone(), mesh.devices().iter().rev().copied().collect())?;
        let vector_type = ArrayType::new_static(DataType::F32, [4]);
        let observe = |output: Array| -> Result<_, Error> {
            let values = values_from_bytes::<f32>(&output.copy_to_host_bytes()?);
            Ok((output.r#type().into_owned(), output.mesh().devices().to_vec(), output.is_committed(), values))
        };
        for (capture_mesh, length) in [(&mesh, 1), (&mesh, 3), (&reversed_mesh, 1)] {
            let split = vec![ShardingDimension::sharded(["x"])];
            let sharding = Some(Sharding::new(capture_mesh.logical_mesh().clone(), split)?);
            let bytes = values_to_bytes(&[1f32, 2.0, 3.0, 4.0]);
            let capture =
                Array::from_host_buffer(&session, vector_type.clone(), capture_mesh.clone(), sharding, bytes)?;
            let input_type = ArrayType::new_static(DataType::F32, [length, 4]);
            let function: CompiledFunction<ArrayType, ArrayType> = compile(
                |stack: ArrayCompilationTracer| {
                    let scanned = scan(
                        |_, (), slice| {
                            let capture = ImportingContext::<Session, ThroughCapture>::import(
                                slice.context(),
                                Value::Array(capture.clone()),
                            )?;
                            let slice = ValueProjection::<ArrayType>::into_projected(slice)?;
                            let capture = ValueProjection::<ArrayType>::into_projected(capture)?;
                            Ok(((), (slice + capture).into_value()))
                        },
                        (),
                        stack.into_value(),
                        ScanOptions::new(),
                    );
                    ValueProjection::<ArrayType>::into_projected(scanned.unwrap().1).unwrap()
                },
                input_type.clone(),
                &session,
                CompilationOptions::new(mesh.clone()),
            )?;
            let bytes = values_to_bytes(&vec![0f32; 4 * length]);
            let input = Array::from_host_buffer(&session, input_type.clone(), mesh.clone(), None, bytes)?;
            let executed = function.executable().execute(&session, input.clone());
            let executed = executed.and_then(observe);
            let called = function.call(input.clone()).map_err(Error::from).and_then(observe);
            let caller: StagedFunction<ArrayType, ArrayType> =
                stage(|x| function.call(x).unwrap(), input_type, CompilationOptions::new(mesh.clone()))?;
            let program = caller.source_program().to_program_with_lifted_captures()?;
            let mut inputs = caller.source_program().captures().to_vec();
            inputs.push(Value::Array(input));
            let (operation, callee) = first_call(&program)?;
            let regions = AttachedRegions::Callees(std::slice::from_ref(&callee));
            let interpreted = operation
                .interpret(&session, &EagerInterpretationDriver::new(&regions), &inputs)
                .map_err(Error::from)
                .and_then(|mut outputs| match outputs.remove(0) {
                    Value::Array(output) => observe(output),
                    _ => panic!("expected an array"),
                });
            let executed = executed.map_err(|error| error.to_string());
            let observed = executed.as_ref().map(|(_, devices, committed, values)| (devices, *committed, values));
            let values = [1f32, 2.0, 3.0, 4.0].repeat(length);
            assert_eq!(observed, Ok((&mesh.devices().to_vec(), true, &values)), "{length}");
            assert_eq!(
                (called.map_err(|error| error.to_string()), interpreted.map_err(|error| error.to_string())),
                (executed.clone(), executed),
                "{length} {:?}",
                capture_mesh.devices(),
            );
        }
        Ok(())
    }

    #[test]
    fn test_call_operation_interpretation_rejects_callees_with_reference_state() -> Result<(), Error> {
        // A callee that allocates a reference and reads it carries reference state that the program of an eager call
        // cannot lower, so the interpretation rule of the call rejects it with the error of an eager call.
        let session = Session::builder().client(cpu_client(1)).build()?;
        let scalar_type = ArrayType::scalar(DataType::F32);
        let callee = {
            let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
            let input = builder.add_input(Type::Array(scalar_type.clone()));
            let operation = Operation::ReferenceNew(ReferenceNewOperation::new());
            let reference = builder.add_instruction(operation, Vec::new(), vec![input], None)?[0];
            let operation = Operation::ReferenceRead(ReferenceReadOperation::new());
            let value = builder.add_instruction(operation, Vec::new(), vec![reference], None)?[0];
            Arc::new(builder.build::<Vec<Constant>, Vec<Constant>>(
                vec![value],
                vec![Placeholder],
                vec![Placeholder],
            )?)
        };
        let input = Array::from_host_buffer(&session, scalar_type, None, None, 2f32.to_ne_bytes())?;
        let inputs = [Value::Array(input)];
        let call = CallOperation::new(0);
        let expected = "`call` carries reference state that XLA eager execution cannot lower; discharge references \
                        before lowering";
        let bound = session.bind(
            Operation::Call(call.clone()),
            AttachedRegions::Callees(std::slice::from_ref(&callee)),
            &inputs,
        );
        assert!(matches!(bound, Err(ProgramError::UnsupportedOperation { message }) if message == expected));
        let regions = AttachedRegions::Callees(std::slice::from_ref(&callee));
        let interpreted = call.interpret(&session, &EagerInterpretationDriver::new(&regions), &inputs);
        assert!(matches!(interpreted, Err(ProgramError::UnsupportedOperation { message }) if message == expected));
        Ok(())
    }

    #[test]
    fn test_call_operation_interpretation_fails_every_output_of_a_call_with_a_failed_input() -> Result<(), Error> {
        // A compiled identity of two inputs receives a failed first input and a healthy second one. Every output of an
        // execution carries the completion of the whole execution, so reading the healthy second output fails with the
        // failure of the first input on direct execution, on `.call`, and through the interpretation rule of a call of
        // the function. The first input is either of the zero data type, without buffers, with a failed producer, or an
        // ordinary `f32` produced by an execution whose input upload failed.
        let client = cpu_client(1);
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let device = client.addressable_devices()?[0].clone();
        let (zero_type, scalar_type) = (ArrayType::scalar(DataType::Zero), ArrayType::scalar(DataType::F32));
        let (event, promise) = client.event(())?;
        promise.set(Some(ryft_pjrt::Error::aborted("producer failed")))?;
        let zero = Array::from_host_buffer(&session, zero_type.clone(), mesh.clone(), None, [])?
            .with_execution_fence(ExecutionFence::new(vec![event]));
        let specification = BufferSpecification::new(BufferType::F32, Vec::<u64>::new());
        let manager = client.host_to_device_transfer_manager(vec![specification], device.default_memory()?)?;
        let buffer = manager.retrieve_buffer(0)?;
        let pending = Array::from_addressable_buffers(&session, scalar_type.clone(), mesh.clone(), None, vec![buffer])?;
        let double: CompiledFunction<ArrayType, ArrayType> = compile(
            |x: ArrayCompilationTracer| x.clone() + x,
            scalar_type.clone(),
            &session,
            CompilationOptions::new(mesh.clone()),
        )?;
        let failed = double.executable().execute_async(&session, pending).into_output()?;
        manager.set_error(0, ryft_pjrt::Error::aborted("upload failed"))?;
        let scalar = Array::from_host_buffer(&session, scalar_type.clone(), mesh.clone(), None, 4f32.to_ne_bytes())?;
        // XLA prefixes the failure of an input with "Error dispatching computation: " once for each dispatch that reads
        // it, and whether a dispatch reads the failed input or the failure of the dispatch that produced it depends on
        // which of the two completes first, so the prefixes of XLA are removed and the failure itself is compared.
        let observe = |result: Result<Array, String>| {
            result
                .and_then(|result| result.copy_to_host_bytes().map_err(|error| error.to_string()))
                .map(|bytes| values_from_bytes::<f32>(&bytes))
                .map_err(|error| {
                    let failure = error.rsplit_once("Error dispatching computation: ").map(|(_, failure)| failure);
                    failure.unwrap_or(&error).to_string()
                })
        };
        let mut observations = Vec::new();
        for (failed, failed_type) in [(zero, zero_type), (failed, scalar_type.clone())] {
            let types = (failed_type, scalar_type.clone());
            let identity = |inputs: (ArrayCompilationTracer, ArrayCompilationTracer)| inputs;
            let function: CompiledFunction<(ArrayType, ArrayType), (ArrayType, ArrayType)> =
                compile(identity, types.clone(), &session, CompilationOptions::new(mesh.clone()))?;
            let inputs = (failed.clone(), scalar.clone());
            let executed = function.executable().execute(&session, inputs.clone());
            let executed = observe(executed.map(|(_, output)| output).map_err(|error| error.to_string()));
            let called = observe(function.call(inputs).map(|(_, output)| output).map_err(|error| error.to_string()));
            let caller: StagedFunction<(ArrayType, ArrayType), (ArrayType, ArrayType)> =
                stage(|inputs| function.call(inputs).unwrap(), types, CompilationOptions::new(mesh.clone()))?;
            let program = caller.source_program().to_program_with_lifted_captures()?;
            let (operation, callee) = first_call(&program)?;
            let regions = AttachedRegions::Callees(std::slice::from_ref(&callee));
            let inputs = [Value::Array(failed), Value::Array(scalar.clone())];
            let interpreted = operation
                .interpret(&session, &EagerInterpretationDriver::new(&regions), &inputs)
                .map_err(|error| error.to_string())
                .map(|mut outputs| match outputs.remove(1) {
                    Value::Array(output) => output,
                    _ => panic!("expected an array"),
                });
            observations.push((executed, called, observe(interpreted)));
        }
        let (zero_failure, upload_failure) = (Err("producer failed".to_string()), Err("upload failed".to_string()));
        assert_eq!(
            observations,
            vec![
                (zero_failure.clone(), zero_failure.clone(), zero_failure),
                (upload_failure.clone(), upload_failure.clone(), upload_failure),
            ],
        );
        Ok(())
    }

    #[test]
    fn test_call_operation_partial_evaluation_keeps_callees_with_capture_constants_whole() -> Result<(), Error> {
        // A call whose callee returns a retained capture constant, with every input known, stays whole in the known
        // program, which is then the whole program, and leaves an empty residual program. A callee that returns its
        // input instead is partitioned the same way, so this pins the partition of such a call rather than showing
        // that the capture constant decides it. Only the constants of this crate can retain a capture (the array
        // values of `ryft-core` report no capture index), so this case is tested here.
        let predicate_type = Type::from(ArrayType::scalar(DataType::Boolean));
        let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
        builder.add_input(predicate_type.clone());
        let captured = builder.add_constant(Constant::Captured(CaptureReference::new(0, predicate_type.clone())));
        let callee =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![captured], vec![Placeholder], vec![Placeholder])?;
        let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(predicate_type);
        let callee = builder.import_program(callee);
        let outputs = builder
            .add_instruction(Operation::Call(CallOperation::new(1)), vec![callee], vec![input], None)?
            .to_vec();
        let program = builder.build::<Vec<Constant>, Vec<Constant>>(outputs, vec![Placeholder], vec![Placeholder])?;
        let partition =
            program.partition_with_residual_policy(&[true], &ResidualPolicyReference::new(NothingSavable))?;
        assert_eq!(partition.known_program().to_string(), program.to_string());
        assert_eq!(
            partition.residual_program().to_string(),
            indoc! {"
                lambda  .
                in ()"},
        );
        Ok(())
    }

    #[test]
    fn test_call_operation_partial_evaluation_saves_demanded_outputs_of_callees_with_capture_constants()
    -> Result<(), Error> {
        // The callee computes a matrix product that `DotsSavable` saves, so replaying its call would recompute a saved
        // value. A capture constant keeps the boundary of the call, so the residual planner saves the demanded output
        // of the call instead of splitting it. Only the constants of this crate can retain a capture (the array values
        // of `ryft-core` report no capture index), so this case is tested here.
        let matrix_type = Type::from(ArrayType::new_static(DataType::F32, [2, 2]));
        let caller = |reads_capture: bool| -> Result<FlatProgram<Session>, Error> {
            let dot = DotOperation::new(DotDimensionNumbers::new(vec![1], vec![0], vec![], vec![]));
            let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
            let first = builder.add_input(matrix_type.clone());
            let input = builder.add_input(matrix_type.clone());
            let factor = match reads_capture {
                true => builder.add_constant(Constant::Captured(CaptureReference::new(0, matrix_type.clone()))),
                false => first,
            };
            let product = builder.add_instruction(dot, Vec::new(), vec![input, factor], None)?[0];
            let output = builder.add_instruction(SinOperation::new(), Vec::new(), vec![product], None)?[0];
            let callee =
                builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder; 2], vec![Placeholder])?;
            let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
            let inputs = vec![builder.add_input(matrix_type.clone()), builder.add_input(matrix_type.clone())];
            let tangent = builder.add_input(matrix_type.clone());
            let callee = builder.import_program(callee);
            let call = Operation::Call(CallOperation::new(1));
            let called = builder.add_instruction(call, vec![callee], inputs, None)?[0];
            let output = builder.add_instruction(MulOperation::new(), Vec::new(), vec![called, tangent], None)?[0];
            Ok(builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder; 3], vec![Placeholder])?)
        };
        let policy = ResidualPolicyReference::new(DotsSavable);
        let partition = caller(true)?.partition_with_residual_policy(&[true, true, false], &policy)?;
        assert_eq!(
            format!("{}\n{}", partition.known_program(), partition.residual_program()),
            indoc! {"
                lambda %0:f32[2, 2], %1:f32[2, 2] .
                let %2:f32[2, 2] = call [capture_count=1] %0 %1 [
                    callee={
                        lambda %0:f32[2, 2], %1:f32[2, 2] .
                        let %2:f32[2, 2] = const capture#0:f32[2, 2]
                            %3:f32[2, 2] = dot [
                                dimensions=(lhs_contracting=[1], rhs_contracting=[0], lhs_batching=[], \
                                      rhs_batching=[]),
                            ] %1 %2
                            %4:f32[2, 2] = sin %3
                        in (%4)
                    },
                ]
                in (%2)
                lambda %0:f32[2, 2], %1:f32[2, 2] .
                let %2:f32[2, 2] = mul %1 %0
                in (%2)"},
        );

        // Without the capture constant, the residual planner splits the call, saving the product and replaying `sin`.
        let partition = caller(false)?.partition_with_residual_policy(&[true, true, false], &policy)?;
        assert_eq!(
            format!("{}\n{}", partition.known_program(), partition.residual_program()),
            indoc! {"
                lambda %0:f32[2, 2], %1:f32[2, 2] .
                let %2:f32[2, 2] = call [capture_count=1, derived_input_shardings=[_, _]] %0 %1 [
                    callee={
                        lambda %0:f32[2, 2], %1:f32[2, 2] .
                        let %2:f32[2, 2] = dot [
                            dimensions=(lhs_contracting=[1], rhs_contracting=[0], lhs_batching=[], rhs_batching=[]),
                        ] %1 %0
                        in (%2)
                    },
                ]
                in (%2)
                lambda %0:f32[2, 2], %1:f32[2, 2] .
                let %2:f32[2, 2] = call [derived_input_shardings=[_]] %1 [
                    callee={
                        lambda %0:f32[2, 2] .
                        let %1:f32[2, 2] = sin %0
                        in (%1)
                    },
                ]
                    %3:f32[2, 2] = mul %2 %0
                in (%3)"},
        );
        Ok(())
    }

    #[test]
    fn test_call_operation_partial_evaluation_keeps_known_calls_whole_in_rematerialized_bodies() -> Result<(), Error> {
        // A rematerialized body squares its input inside a `call` operation and squares the output of the call
        // outside of it. Linearizing it with `NothingSavable` saves only the input. Its pure primal call, whose inputs
        // are all known, keeps its boundary, and the residual body replays that call to recompute the multiplication.
        let scalar_type = Type::from(ArrayType::scalar(DataType::F64));
        let callee = {
            let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
            let input = builder.add_input(scalar_type.clone());
            let squared = builder.add_instruction(MulOperation::new(), Vec::new(), vec![input, input], None)?[0];
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![squared], vec![Placeholder], vec![Placeholder])?
        };
        let function = rematerialize(move |x: Tracer| -> Result<Tracer, ProgramError> {
            let context = x.context().clone();
            let called = context.bind(Operation::Call(CallOperation::new(0)), vec![callee.clone()], &[x])?;
            let mut outputs = context.bind(MulOperation::new(), Vec::new(), &[called[0].clone(), called[0].clone()])?;
            Ok(outputs.remove(0))
        })
        .with_policy(NothingSavable);
        let (_, program) = DomainTracingContext::<Session>::trace(|x: Tracer| function.call(x), scalar_type)?;
        let linearization = program.into_flat_program().linearize()?;
        assert_eq!(
            format!("{}\n{}", linearization.primal(), linearization.tangent()),
            indoc! {"
                lambda %0:f64[] .
                let %1:f64[] = call [derived_input_shardings=[_]] %0 [
                    callee={
                        lambda %0:f64[] .
                        let %1:f64[] = mul %0 %0
                        in (%1)
                    },
                ]
                    %2:f64[] = mul %1 %1
                in (%2, %0)
                lambda %0:f64[], %1:f64[] .
                let %2:f64[] = rematerialize [differentiated=true] %0 %1 [
                    body={
                        lambda %0:f64[], %1:f64[] .
                        let %2:f64[] = call [derived_input_shardings=[_]] %1 [
                            callee={
                                lambda %0:f64[] .
                                let %1:f64[] = mul %0 %0
                                in (%1)
                            },
                        ]
                            %3:f64[] = call [derived_input_shardings=[_, _]] %0 %1 [
                                callee={
                                    lambda %0:f64[], %1:f64[] .
                                    let %2:f64[] = mul %1 %0
                                        %3:f64[] = mul %1 %0
                                        %4:f64[] = add %2 %3
                                    in (%4)
                                },
                            ]
                            %4:f64[] = mul %2 %3
                            %5:f64[] = mul %2 %3
                            %6:f64[] = add %4 %5
                        in (%6)
                    },
                ]
                in (%2)"},
        );
        Ok(())
    }

    #[test]
    fn test_call_operation_lower() -> Result<(), Error> {
        // A callee that occurs once stays below the threshold of function sharing and inlines, so the module holds no
        // private function, the body of the callee appears directly in `@main`, and the call computes its callee.
        let vector_type = test_vector_type(4);
        let callee = add_self_callee(vector_type.clone())?;
        let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(vector_type.into());
        let output = add_call(&mut builder, &callee, vec![input]);
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])?;
        assert_eq!(
            program.to_rendered_mlir("main", &LoweringOptions::new().without_pruning())?,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
                    %0 = stablehlo.add %arg0, %arg0 : tensor<4xf32>
                    return %0 : tensor<4xf32>
                  }
                }
            "#},
        );
        assert_eq!(
            execute_f32_program(execution_client(), &program, vec![vec![1f32, -2.0, 0.5, 3.0]], None)?,
            vec![vec![2f32, -4.0, 1.0, 6.0]],
        );
        Ok(())
    }

    #[test]
    fn test_call_operation_lower_constrains_boundary_shardings() -> Result<(), Error> {
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Auto)?])?;
        let sharded = Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x"])])?;
        let unconstrained = Sharding::new(mesh.clone(), vec![ShardingDimension::Unconstrained])?;
        let replicated = Sharding::replicated(mesh.clone(), 1);
        let device_mesh = DeviceMesh::new(mesh.clone(), vec![Device::new(0, 0), Device::new(1, 0)])?;
        let array_type = test_vector_type(4).with_sharding(replicated.clone())?;
        let callee = {
            let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
            let input = builder.add_input(array_type.clone().into());
            let output = builder.add_instruction(SinOperation::new(), Vec::new(), vec![input], None)?[0];
            Arc::new(builder.build::<Vec<Constant>, Vec<Constant>>(
                vec![output],
                vec![Placeholder],
                vec![Placeholder],
            )?)
        };
        let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(array_type.clone().into());
        let callee_region = builder.intern_callee(&callee, None)?;
        let call = CallOperation::new(0).with_boundary(
            Some(&device_mesh),
            vec![Some(sharded.clone())],
            vec![Some(replicated.clone())],
        );
        let called = builder.add_instruction(Operation::Call(call), vec![callee_region], vec![input], None)?[0];
        let call = CallOperation::new(0).with_boundary(Some(&device_mesh), Vec::new(), vec![Some(unconstrained)]);
        let output = builder.add_instruction(Operation::Call(call), vec![callee_region], vec![called], None)?[0];
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])?;

        // Each input and output of a call that its callee boundary overrides is constrained to the override where the
        // call executes, closed over auto mesh axes and with unconstrained dimensions replicated, as an execution of
        // the called function annotates its own boundary. An input without an input override is constrained to
        // the replicated sharding that the callee declares for it, because its type cannot show its placement along
        // the auto axis (refer to `CallOperation::boundary_input_sharding`). The shared callee itself carries no
        // override.
        let input_types = vec![array_type.clone()];
        let output_types = vec![array_type];
        let shardings = [replicated];
        let stablehlo = program.to_rendered_mlir(
            "main",
            &LoweringOptions::new()
                .without_pruning()
                .with_input_types(&input_types)
                .with_output_types(&output_types)
                .without_boundary_shardings()
                .with_exact_input_shardings(shardings.iter().cloned().map(Some).collect())
                .with_exact_output_shardings(shardings.iter().cloned().map(Some).collect()),
        )?;
        assert_eq!(
            stablehlo,
            indoc! {r#"
                module {
                  sdy.mesh @mesh = <["x"=2]>
                  func.func private @callee_0(%arg0: tensor<4xf32>) -> tensor<4xf32> {
                    %0 = stablehlo.sine %arg0 : tensor<4xf32>
                    %cst = stablehlo.constant dense<1.17549435E-38> : tensor<f32>
                    %1 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<4xf32>
                    %2 = stablehlo.abs %arg0 : tensor<4xf32>
                    %3 = stablehlo.compare LT, %2, %1, FLOAT : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
                    %4 = stablehlo.select %3, %arg0, %0 : tensor<4xi1>, tensor<4xf32>
                    return %4 : tensor<4xf32>
                  }
                  func.func @main(%arg0: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}) -> (tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}) {
                    %0 = sdy.sharding_constraint %arg0 <@mesh, [{"x"}]> : tensor<4xf32>
                    %1 = call @callee_0(%0) : (tensor<4xf32>) -> tensor<4xf32>
                    %2 = sdy.sharding_constraint %1 <@mesh, [{}]> : tensor<4xf32>
                    %3 = sdy.sharding_constraint %2 <@mesh, [{}]> : tensor<4xf32>
                    %4 = call @callee_0(%3) : (tensor<4xf32>) -> tensor<4xf32>
                    %5 = sdy.sharding_constraint %4 <@mesh, [{}]> : tensor<4xf32>
                    return %5 : tensor<4xf32>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_call_operation_lower_passes_placeholders_for_unread_inputs() -> Result<(), Error> {
        // A call that prunes the inputs that its callee never reads passes a local placeholder for each of them,
        // without the sharding constraint that its input override requests, while the input that the callee reads is
        // still constrained to the replicated sharding that the callee declares for it.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Auto)?])?;
        let sharded = Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x"])])?;
        let replicated = Sharding::replicated(mesh.clone(), 1);
        let device_mesh = DeviceMesh::new(mesh, vec![Device::new(0, 0), Device::new(1, 0)])?;
        let array_type = test_vector_type(4).with_sharding(replicated.clone())?;
        let callee = {
            let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
            let input = builder.add_input(array_type.clone().into());
            builder.add_input(array_type.clone().into());
            let output = builder.add_instruction(AddOperation::new(), Vec::new(), vec![input, input], None)?[0];
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder; 2], vec![Placeholder])?
        };
        let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
        let inputs = vec![builder.add_input(array_type.clone().into()), builder.add_input(array_type.clone().into())];
        let callee = builder.import_program(callee);
        let call = CallOperation::new(0).with_pruned_unused_inputs().with_boundary(
            Some(&device_mesh),
            vec![None, Some(sharded)],
            vec![None],
        );
        let output = builder.add_instruction(Operation::Call(call), vec![callee], inputs, None)?[0];
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder; 2], vec![Placeholder])?;

        let input_types = vec![array_type.clone(), array_type.clone()];
        let output_types = vec![array_type];
        let stablehlo = program.to_rendered_mlir(
            "main",
            &LoweringOptions::new()
                .without_pruning()
                .with_input_types(&input_types)
                .with_output_types(&output_types)
                .without_boundary_shardings()
                .with_exact_input_shardings(vec![Some(replicated.clone()), Some(replicated.clone())])
                .with_exact_output_shardings(vec![Some(replicated)]),
        )?;
        assert_eq!(
            stablehlo,
            indoc! {r#"
                module {
                  sdy.mesh @mesh = <["x"=2]>
                  func.func @main(%arg0: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}, %arg1: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}) -> (tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}) {
                    %0 = sdy.sharding_constraint %arg0 <@mesh, [{}]> : tensor<4xf32>
                    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
                    %1 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<4xf32>
                    %2 = stablehlo.add %0, %0 : tensor<4xf32>
                    return %2 : tensor<4xf32>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_call_operation_lower_casts_refined_inputs_and_outputs() -> Result<(), Error> {
        // A static input of a callee whose input is bounded dynamic enters the callee padded to the largest extent of
        // that input, with its own extent as the dynamic size. Type inference refines the output of the call to the
        // static type of the input, so the output leaves the callee sliced back to that type.
        let extent = DimensionVariable::new("extent", DimensionBounds::new(1, Some(8))?);
        let dynamic_type = ArrayType::new(DataType::F32, Shape::new(vec![CoreDimension::Dynamic(extent)]));
        let callee = add_self_callee(dynamic_type)?;
        let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(test_vector_type(4).into());
        let output = add_call(&mut builder, &callee, vec![input]);
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])?;
        assert_eq!(
            program.to_rendered_mlir("main", &LoweringOptions::new().without_pruning())?,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
                    %c = stablehlo.constant dense<4> : tensor<i32>
                    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
                    %0 = stablehlo.pad %arg0, %cst, low = [0], high = [3], interior = [0] : (tensor<4xf32>, tensor<f32>) -> tensor<7xf32>
                    %1 = stablehlo.set_dimension_size %0, %c, dim = 0 : (tensor<7xf32>, tensor<i32>) -> tensor<?xf32, #stablehlo.bounds<7>>
                    %2 = stablehlo.add %1, %1 : tensor<?xf32, #stablehlo.bounds<7>>
                    %c_0 = stablehlo.constant dense<7> : tensor<i32>
                    %3 = stablehlo.set_dimension_size %2, %c_0, dim = 0 : (tensor<?xf32, #stablehlo.bounds<7>>, tensor<i32>) -> tensor<7xf32>
                    %4 = stablehlo.slice %3 [0:4] : (tensor<7xf32>) -> tensor<4xf32>
                    return %4 : tensor<4xf32>
                  }
                }
            "#},
        );
        assert_eq!(
            execute_f32_program(execution_client(), &program, vec![vec![1f32, -2.0, 0.5, 3.0]], None)?,
            vec![vec![2f32, -4.0, 1.0, 6.0]],
        );
        Ok(())
    }

    #[test]
    fn test_call_operation_lower_constrains_returned_cotangents_to_input_overrides() -> Result<(), Error> {
        let client = cpu_client(2);
        let session = Session::builder().client(client).build()?;
        let mesh = two_device_mesh(client, MeshAxisType::Auto);
        let split = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])])?;
        let replicated = Sharding::replicated(mesh.logical_mesh().clone(), 1);
        let vector_type = ArrayType::new_static(DataType::F32, [4]);
        let types = (vector_type.clone(), vector_type.clone());
        let options =
            CompilationOptions::new(mesh.clone()).with_input_shardings(vec![split.clone(), replicated.clone()]);
        let inner: CompiledFunction<(ArrayType, ArrayType), (ArrayType, ArrayType)> =
            compile(|(x, y)| (x, y), types.clone(), &session, options)?;
        let input = Array::from_host_buffer(
            &session,
            vector_type,
            mesh.clone(),
            Some(replicated.clone()),
            values_to_bytes(&[1f32, 2.0, 3.0, 4.0]),
        )?;

        // The cotangent of the first input of the call keeps the split of its input override, as JAX keeps the input
        // sharding of a `jit` function on the cotangent of that input, whether the second input has a cotangent or a
        // structurally zero one, which the transposed callee does not return. No type records a split over auto mesh
        // axes, so only the runtime sharding of the executed gradient shows it.
        for sums_both_outputs in [false, true] {
            let outer: CompiledFunction<(ArrayType, ArrayType), ArrayType> = compile(
                |(x, y): (ArrayCompilationTracer, ArrayCompilationTracer)| {
                    let (x, y) = inner.call((x, y)).unwrap();
                    let output = if sums_both_outputs { x + y } else { x };
                    output.reduce_sum(&[0], None).unwrap()
                },
                types.clone(),
                &session,
                CompilationOptions::new(mesh.clone()),
            )?;
            let gradient = outer.gradient(&session)?;
            let (first, _) = gradient.executable().execute(&session, (input.clone(), input.clone()))?;
            assert_eq!(first.sharding(), &split);
        }
        Ok(())
    }

    #[test]
    fn test_call_operation_lower_places_cotangents_at_the_cotangent_shardings_of_overrides() -> Result<(), Error> {
        // A function that moves its scalar input to device memory and returns it, compiled with an inferred boundary,
        // has the same derivatives when that boundary is stated as an input override, an output override, or both,
        // for every reduction state of its input. Each derivative is compared with that of the function without
        // overrides, so the matrix shows that stating the inferred boundary changes no derivative, not where the
        // derivatives are placed. The inferred boundary of an input is the sharding of its type, which records
        // reduction state over explicit axes only, so over auto axes only the runtime shardings and values that the
        // session-level derivative paths return show it.
        let client = cpu_client(2);
        let session = Session::builder().client(client).build()?;
        let describe = |array: Array| -> Result<String, Error> {
            let values = array.copy_to_host()?.elements::<f32>()?;
            Ok(format!("{} {values:?}", array.sharding()))
        };
        let columns = ["JVP", "eager VJP", "gradient", "gradient of a caller", "second order gradient"];
        let mut outcomes = Vec::new();
        for axis_type in [MeshAxisType::Auto, MeshAxisType::Explicit] {
            let mesh = two_device_mesh(client, axis_type);
            let replicated = Sharding::replicated(mesh.logical_mesh().clone(), 0);
            let pending = replicated.clone().with_unreduced_axes(["x"])?;
            let states = [
                ("no state", replicated.clone()),
                ("pending sum", pending.clone()),
                ("completed sum", replicated.clone().with_reduced_axes(["x"])?),
                ("pending maximum", pending.with_unreduced_kind(UnreducedKind::Max)?),
            ];
            for (state, sharding) in states {
                let inferred = sharding.without_auto_axes();
                let r#type = ArrayType::scalar(DataType::F32).with_sharding(inferred.clone())?;
                let shards =
                    mesh.devices().iter().map(|device| (device.id(), Arc::<[u8]>::from(1f32.to_ne_bytes().as_slice())));
                let input = Array::from_host_shards(&session, r#type.clone(), mesh.clone(), Some(sharding), shards)?;
                let derivatives = |options: CompilationOptions| -> Result<_, Error> {
                    let function: CompiledFunction<ArrayType, ArrayType> = compile(
                        |x: ArrayCompilationTracer| x.place(&Memory::Device, None).unwrap(),
                        r#type.clone(),
                        &session,
                        options,
                    )?;
                    let caller = || -> Result<CompiledFunction<ArrayType, ArrayType>, Error> {
                        compile(
                            |x| function.call(x).unwrap(),
                            r#type.clone(),
                            &session,
                            CompilationOptions::new(mesh.clone()),
                        )
                    };
                    Ok([
                        function
                            .jvp(&session)
                            .and_then(|jvp| jvp.executable().execute(&session, (input.clone(), input.clone())))
                            .and_then(|(_, tangent)| describe(tangent)),
                        session
                            .differentiate_at(Value::Array(input.clone()))
                            .vjp(|x| Ok(function.call(ValueProjection::<ArrayType>::into_projected(x)?)?.into_value()))
                            .and_then(|(output, pullback)| Ok(pullback.apply_materialized(output)?))
                            .map_err(Error::from)
                            .and_then(|cotangent| describe(ValueProjection::<ArrayType>::into_projected(cotangent)?)),
                        function
                            .gradient(&session)
                            .and_then(|gradient| gradient.executable().execute(&session, input.clone()))
                            .and_then(describe),
                        caller()
                            .and_then(|caller| caller.gradient(&session))
                            .and_then(|gradient| gradient.executable().execute(&session, input.clone()))
                            .and_then(describe),
                        caller()
                            .and_then(|caller| caller.gradient(&session))
                            .and_then(|gradient| gradient.gradient(&session))
                            .and_then(|gradient| gradient.executable().execute(&session, input.clone()))
                            .and_then(describe),
                    ]
                    .map(|derivative| derivative.map_err(|error| error.to_string())))
                };
                let options = CompilationOptions::new(mesh.clone());
                let references = derivatives(options.clone())?;
                let boundaries = [
                    ("input override", options.clone().with_input_shardings(vec![inferred.clone()])),
                    ("output override", options.clone().with_output_shardings(vec![inferred.clone()])),
                    (
                        "input and output overrides",
                        options.with_input_shardings(vec![inferred.clone()]).with_output_shardings(vec![inferred]),
                    ),
                ];
                for (boundary, options) in boundaries {
                    for ((column, derivative), reference) in columns.iter().zip(derivatives(options)?).zip(&references)
                    {
                        let outcome = match derivative == *reference {
                            true => "agrees".to_string(),
                            false => format!("has {derivative:?} instead of {reference:?}"),
                        };
                        outcomes.push(format!("{axis_type:?} {state}, {boundary}, {column}: {outcome}"));
                    }
                }
            }
        }
        let mut expected = Vec::new();
        for axis_type in [MeshAxisType::Auto, MeshAxisType::Explicit] {
            for state in ["no state", "pending sum", "completed sum", "pending maximum"] {
                for boundary in ["input override", "output override", "input and output overrides"] {
                    for column in columns {
                        expected.push(format!("{axis_type:?} {state}, {boundary}, {column}: agrees"));
                    }
                }
            }
        }
        assert_eq!(outcomes.join("\n"), expected.join("\n"));
        Ok(())
    }

    #[test]
    fn test_call_operation_lower_rejects_boundaries_that_introduce_pending_extrema() -> Result<(), Error> {
        // XLA aborts the process when it exports a sharding that introduces a pending maximum or minimum, so the
        // boundary of a nested call rejects one that its output does not carry, as the result shardings of an entry
        // function do. The caller uses the output of the call, so the override does not reach its own result shardings.
        // An input override introduces nothing, because the callee holds its input as it has entered, with the pending
        // reduction over auto mesh axes that the override states completed (refer to
        // `Sharding::without_auto_reduction_axes`), and the input of the call is a completed value of the caller, so
        // the call lowers and constrains the input replicated. Lowering alone is checked here, so that a missing
        // rejection cannot abort the test process.
        let client = cpu_client(2);
        let session = Session::builder().client(client).build()?;
        let vector_type = ArrayType::new_static(DataType::F32, [4]);
        let pending = |mesh: &DeviceMesh, kind: UnreducedKind| -> Result<Sharding, Error> {
            Ok(Sharding::replicated(mesh.logical_mesh().clone(), 1)
                .with_unreduced_axes(["x"])?
                .with_unreduced_kind(kind)?)
        };
        let lower = |inner: StagedFunction<ArrayType, ArrayType>, options: CompilationOptions, adds: bool| {
            let outer: StagedFunction<ArrayType, ArrayType> = stage(
                move |x: ArrayCompilationTracer| {
                    let y = inner.call(x).unwrap();
                    if adds { y.clone() + y } else { y }
                },
                vector_type.clone(),
                options,
            )?;
            outer.into_inner().lower(&session).map(|lowered| lowered.lowered_program().stable_hlo().to_string())
        };

        // A type never records reduction state over an auto mesh axis, so no value carries one there.
        let mesh = two_device_mesh(client, MeshAxisType::Auto);
        let replicated = Sharding::replicated(mesh.logical_mesh().clone(), 1);
        for kind in [UnreducedKind::Max, UnreducedKind::Min] {
            for overrides_output in [true, false] {
                let options = CompilationOptions::new(mesh.clone());
                let options = match overrides_output {
                    true => options.with_output_shardings(vec![pending(&mesh, kind)?]),
                    false => options.with_input_shardings(vec![pending(&mesh, kind)?]),
                };
                let inner = stage(|x| x, vector_type.clone(), options)?;
                let options = CompilationOptions::new(mesh.clone()).with_input_shardings(vec![replicated.clone()]);
                let lowered = lower(inner, options, true).map_err(|error| error.to_string());
                match overrides_output {
                    true => assert_eq!(
                        lowered,
                        Err(format!(
                            "cannot lower `call`: the sharding `{{mesh<['x'=2:auto]>, [{{}}], unreduced={{'x'}}, \
                             unreduced_kind={kind}}}` declares a pending `{kind}` reduction over mesh axes (i.e., \
                             `x`) along which the value does not carry one, and XLA can only introduce a pending \
                             `sum` reduction (types never record reduction state over auto mesh axes, so a pending \
                             `{kind}` reduction over them is never carried)",
                        )),
                    ),
                    false => assert_eq!(
                        lowered.as_deref(),
                        Ok(indoc! {r#"
                            module {
                              sdy.mesh @mesh = <["x"=2]>
                              func.func @main(%arg0: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}) -> (tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{?}]>}) {
                                %0 = sdy.sharding_constraint %arg0 <@mesh, [{}]> : tensor<4xf32>
                                %1 = stablehlo.add %0, %0 : tensor<4xf32>
                                return %1 : tensor<4xf32>
                              }
                            }
                        "#}),
                    ),
                }
            }
        }

        // A boundary that keeps the pending maximum that its input and its output carry over an explicit mesh axis
        // introduces nothing (the caller returns the output as it is, because `add` takes no pending maximum).
        let mesh = two_device_mesh(client, MeshAxisType::Explicit);
        let maximum = pending(&mesh, UnreducedKind::Max)?;
        let typed = vector_type.clone().with_sharding(maximum.clone())?;
        let options = CompilationOptions::new(mesh.clone()).with_output_shardings(vec![maximum.clone()]);
        let inner = stage(|x| x, typed, options)?;
        let options = CompilationOptions::new(mesh.clone()).with_input_shardings(vec![maximum]);
        assert_eq!(
            lower(inner, options, false)?,
            indoc! {r#"
                module {
                  sdy.mesh @mesh = <["x"=2]>
                  func.func @main(%arg0: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}], unreduced=max{"x"}>}) -> (tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}], unreduced=max{"x"}>}) {
                    %0 = sdy.sharding_constraint %arg0 <@mesh, [{}], unreduced=max{"x"}> : tensor<4xf32>
                    return %0 : tensor<4xf32>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_call_operation_lower_ignores_nested_call_capture_namespaces() -> Result<(), Error> {
        // The inner callee establishes its own two-slot capture namespace. Its first two inputs are its lifted
        // captures, and its body resolves the constant `Captured(1)` against that prefix. Deriving the capture prefix
        // of the outer call from capture constant indices anywhere in the callee arena would conflate the namespaces
        // and reject this program with a false missing capture error. The capture count of the call operation is
        // authoritative.
        let array_type = test_vector_type(4);
        let inner = {
            let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
            let first_capture = builder.add_input(array_type.clone().into());
            let _second_capture = builder.add_input(array_type.clone().into());
            let second = builder.add_constant(Constant::Captured(CaptureReference::new(1, array_type.clone().into())));
            let output =
                builder.add_instruction(AddOperation::new(), Vec::new(), vec![first_capture, second], None)?[0];
            Arc::new(builder.build::<Vec<Constant>, Vec<Constant>>(
                vec![output],
                vec![Placeholder; 2],
                vec![Placeholder],
            )?)
        };
        let outer = {
            let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
            let input = builder.add_input(array_type.clone().into());
            let callee_region = builder.intern_callee(&inner, None)?;
            let output = builder.add_instruction(
                Operation::Call(CallOperation::new(2)),
                vec![callee_region],
                vec![input, input],
                None,
            )?[0];
            Arc::new(builder.build::<Vec<Constant>, Vec<Constant>>(
                vec![output],
                vec![Placeholder],
                vec![Placeholder],
            )?)
        };
        let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(array_type.clone().into());
        let callee_region = builder.intern_callee(&outer, None)?;
        let output =
            builder.add_instruction(Operation::Call(CallOperation::new(0)), vec![callee_region], vec![input], None)?[0];
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])?;
        let stablehlo = program.to_rendered_mlir("main", &LoweringOptions::new())?;
        assert_eq!(
            stablehlo,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
                    %0 = stablehlo.add %arg0, %arg0 : tensor<4xf32>
                    return %0 : tensor<4xf32>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_call_operation_lower_executes_the_halves_of_a_linearized_call() -> Result<(), Error> {
        // The linearization of a program that holds one `call` of `f = |x| x.sin()` keeps a primal `call`, which
        // returns the primal output followed by the residuals, and a tangent `call`, which consumes the input tangent
        // followed by the residuals. Staging both calls into a compiled `(x, dx) -> (primal, tangent)` function and
        // executing it on XLA returns `(sin(x), cos(x) * dx)` within `1e-5`, which only the lowering and execution of
        // the two call boundaries show.
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build()?;

        let sharding = Sharding::replicated(mesh.logical_mesh().clone(), 0);
        let input_type = ArrayType::scalar(DataType::F32).with_sharding(sharding)?;
        let inner: CompiledFunction<ArrayType, ArrayType> =
            compile(|x| x.sin().unwrap(), input_type.clone(), &session, CompilationOptions::new(mesh.clone()))?;
        let outer: StagedFunction<ArrayType, ArrayType> =
            stage(move |x| inner.call(x).unwrap(), input_type.clone(), CompilationOptions::new(mesh.clone()))?;
        let linearization = outer.source_program().program().to_flat_program().linearize()?;
        let (primal_half, tangent_half, _, _) = linearization.into_parts();
        let jvp_compiled: CompiledFunction<(ArrayType, ArrayType), (ArrayType, ArrayType)> = compile(
            move |(primal_input, tangent_input)| {
                let context = primal_input.value().context().clone();
                let mut primal_outputs = context
                    .stage_operation(
                        Operation::Call(CallOperation::new(0)),
                        AttachedRegions::Callees(std::slice::from_ref(&primal_half)),
                        &[primal_input.into_value()],
                    )
                    .unwrap();
                let residuals = primal_outputs.split_off(1);
                let primal_output = primal_outputs.remove(0);
                let mut tangent_inputs = vec![tangent_input.into_value()];
                tangent_inputs.extend(residuals);
                let tangent_output = context
                    .stage_operation(
                        Operation::Call(CallOperation::new(0)),
                        AttachedRegions::Callees(std::slice::from_ref(&tangent_half)),
                        tangent_inputs.as_slice(),
                    )
                    .unwrap()
                    .remove(0);
                (
                    ValueProjection::<ArrayType>::into_projected(primal_output).unwrap(),
                    ValueProjection::<ArrayType>::into_projected(tangent_output).unwrap(),
                )
            },
            (input_type.clone(), input_type.clone()),
            &session,
            CompilationOptions::new(mesh.clone()),
        )?;

        for &(primal, tangent) in &[(0.0f32, 1.0f32), (0.25, 2.0), (0.5, -0.5), (1.0, 0.7)] {
            let primal_array =
                Array::from_host_buffer(&session, input_type.clone(), mesh.clone(), None, values_to_bytes(&[primal]))?;
            let tangent_array =
                Array::from_host_buffer(&session, input_type.clone(), mesh.clone(), None, values_to_bytes(&[tangent]))?;
            let (jvp_primal, jvp_tangent) =
                jvp_compiled.executable().execute(&session, (primal_array, tangent_array))?;
            let jvp_primal_value = jvp_primal.copy_to_host()?.elements::<f32>()?[0];
            let jvp_tangent_value = jvp_tangent.copy_to_host()?.elements::<f32>()?[0];
            let expected_primal = primal.sin();
            let expected_tangent = primal.cos() * tangent;

            assert!(
                (jvp_primal_value - expected_primal).abs() < 1e-5,
                "primal at (primal={primal}, tangent={tangent}): expected ~{expected_primal}, \
                 got {jvp_primal_value}",
            );
            assert!(
                (jvp_tangent_value - expected_tangent).abs() < 1e-5,
                "tangent at (primal={primal}, tangent={tangent}): expected ~{expected_tangent}, \
                 got {jvp_tangent_value}",
            );
        }
        Ok(())
    }

    #[test]
    fn test_call_operation_lower_rounds_values_saved_on_residual_demand() -> Result<(), Error> {
        // The function `(x, s) ↦ w · s` calls `w = f32(t)` for `t = tag(bf16(x) · bf16(x), "t")`, rematerialized under
        // a policy that saves `t`. Its linearization with respect to `s` splits the call into a known call that saves
        // `t` and a replay call that computes `w` from the saved `t`, and the known callee rounds `t` right after its
        // producer, so the output and its derivative with respect to `s` (both `w` for `s = 1`) agree. XLA computes the
        // `bf16` product in `f32`, so only an execution through XLA shows that rounding. Without it, the output would
        // use `t` at `f32` precision (1.21343994 for `x = 1.1`) while the derivative used the saved `bf16` value
        // (1.2109375).
        let scalar_type = Type::from(ArrayType::scalar(DataType::F32));
        let callee = {
            let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
            let x = builder.add_input(scalar_type.clone());
            let to_bf16 = ConvertElementTypeOperation::<ArrayType>::new(DataType::BF16, false);
            let x = builder.add_instruction(to_bf16, Vec::new(), vec![x], None)?[0];
            let t = builder.add_instruction(MulOperation::new(), Vec::new(), vec![x, x], None)?[0];
            let t = builder.add_instruction(TagOperation::<ArrayType>::new("t"), Vec::new(), vec![t], None)?[0];
            let to_f32 = ConvertElementTypeOperation::<ArrayType>::new(DataType::F32, false);
            let w = builder.add_instruction(to_f32, Vec::new(), vec![t], None)?[0];
            Arc::new(builder.build::<Vec<Constant>, Vec<Constant>>(vec![w], vec![Placeholder], vec![Placeholder])?)
        };
        let body = {
            let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
            let x = builder.add_input(scalar_type.clone());
            let s = builder.add_input(scalar_type.clone());
            let w = add_call(&mut builder, &callee, vec![x]);
            let y = builder.add_instruction(MulOperation::new(), Vec::new(), vec![w, s], None)?[0];
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![y], vec![Placeholder; 2], vec![Placeholder])?
        };
        let policy = ResidualPolicyReference::new(SaveOnlyTheseNames::new(["t"]));
        let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
        let inputs = vec![builder.add_input(scalar_type.clone()), builder.add_input(scalar_type)];
        let body = builder.import_program(body);
        let output = builder.add_instruction(RematerializeOperation::new(policy), vec![body], inputs, None)?[0];
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder; 2], vec![Placeholder])?;
        let linearization = program.linearize_with_respect_to(&[1])?;

        let client = execution_client();
        let inputs = vec![values_to_bytes(&[1.1f32]), values_to_bytes(&[1f32])];
        let mut primal = execute_array_program(client, linearization.primal(), inputs, None)?;
        let value = values_from_bytes::<f32>(&primal.remove(0));
        let pullback = linearization.pullback()?;
        let pullback_inputs = std::iter::once(values_to_bytes(&[1f32])).chain(primal).collect();
        let gradient = execute_array_program(client, pullback.program(), pullback_inputs, None)?;
        assert_eq!(value, vec![1.2109375f32]);
        assert_eq!(values_from_bytes::<f32>(&gradient[0]), vec![1.2109375f32]);
        Ok(())
    }

    #[test]
    fn test_call_operation_lower_orders_the_effects_of_split_callees() -> Result<(), Error> {
        // The callee `(k, x) ↦ print(x · print(k · k))` has an ordered print in each partition. Executing the known
        // program of its split prints the known print, and executing its residual program prints the residual print.
        // A prefix print of the unknown input keeps the known print in the residual program, which then prints all
        // three in program order. Print order is observable only through the print handler of an XLA execution.
        let scalar_type: Type = ArrayType::scalar(DataType::F32).into();
        let callee = {
            let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
            let known = builder.add_input(scalar_type.clone());
            let unknown = builder.add_input(scalar_type.clone());
            let squared = builder.add_instruction(MulOperation::new(), Vec::new(), vec![known, known], None)?[0];
            let print = PrintOperation::<ArrayType>::new("known").with_effect_class(EffectClass::OrderedIo);
            let coefficient = builder.add_instruction(print, Vec::new(), vec![squared], None)?[0];
            let product =
                builder.add_instruction(MulOperation::new(), Vec::new(), vec![unknown, coefficient], None)?[0];
            let print = PrintOperation::<ArrayType>::new("residual").with_effect_class(EffectClass::OrderedIo);
            let output = builder.add_instruction(print, Vec::new(), vec![product], None)?[0];
            Arc::new(builder.build::<Vec<Constant>, Vec<Constant>>(
                vec![output],
                vec![Placeholder; 2],
                vec![Placeholder],
            )?)
        };
        let program = |prefix: bool| -> Result<FlatProgram<Session>, Error> {
            let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
            let known = builder.add_input(scalar_type.clone());
            let unknown = builder.add_input(scalar_type.clone());
            if prefix {
                builder.add_instruction(PrintOperation::<ArrayType>::new("before"), Vec::new(), vec![unknown], None)?;
            }
            let output = add_call(&mut builder, &callee, vec![known, unknown]);
            Ok(builder.build(vec![output], vec![Placeholder; 2], vec![Placeholder])?)
        };
        let policy = ResidualPolicyReference::new(NothingSavable);
        let without_prefix = program(false)?.partition_with_residual_policy(&[true, false], &policy)?;
        let with_prefix = program(true)?.partition_with_residual_policy(&[true, false], &policy)?;

        let client = execution_client();
        ensure_print_handler_is_registered(client)?;
        let prints = PrintCapture::new();
        let known = execute_f32_program(client, without_prefix.known_program(), vec![vec![2.0]], Some(&prints));
        let lines = prints.take_lines();
        let known = known?;
        assert_eq!(lines, vec!["known: 4.0"]);
        let known_output_count = without_prefix.outputs().iter().filter(|output| output.is_known()).count();
        for unknown in [3.0, 5.0] {
            let product = unknown * 4.0;
            let inputs = without_prefix
                .residual_inputs()
                .iter()
                .map(|source| match *source {
                    ResidualInputSource::UnknownInput(1) => vec![unknown],
                    ResidualInputSource::KnownInput(0) => vec![2.0],
                    ResidualInputSource::KnownOutput(index) => known[index].clone(),
                    ResidualInputSource::ResidualEdge(index) => known[known_output_count + index].clone(),
                    source => panic!("unexpected residual input {source:?}"),
                })
                .collect();
            let outputs = execute_f32_program(client, without_prefix.residual_program(), inputs, Some(&prints));
            let lines = prints.take_lines();
            assert_eq!(outputs?, vec![vec![product]]);
            assert_eq!(lines, vec![format!("residual: {product:?}")]);

            let inputs = with_prefix
                .residual_inputs()
                .iter()
                .map(|source| match *source {
                    ResidualInputSource::UnknownInput(1) => vec![unknown],
                    ResidualInputSource::KnownInput(0) | ResidualInputSource::ResidualEdge(_) => vec![2.0],
                    source => panic!("unexpected residual input {source:?}"),
                })
                .collect();
            let outputs = execute_f32_program(client, with_prefix.residual_program(), inputs, Some(&prints));
            let lines = prints.take_lines();
            assert_eq!(outputs?, vec![vec![product]]);
            assert_eq!(
                lines,
                vec![format!("before: {unknown:?}"), "known: 4.0".to_string(), format!("residual: {product:?}")],
            );
        }
        Ok(())
    }

    #[test]
    fn test_call_operation_lower_runs_the_effects_of_outputless_callees() -> Result<(), Error> {
        // The split of a call whose callee prints its unknown input has a residual program without outputs, and each
        // execution of that program runs the print. Prints are observable only through the print handler of an XLA
        // execution.
        let scalar_type: Type = ArrayType::scalar(DataType::F32).into();
        let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
        let known = builder.add_input(scalar_type.clone());
        let unknown = builder.add_input(scalar_type.clone());
        let squared = builder.add_instruction(MulOperation::new(), Vec::new(), vec![known, known], None)?[0];
        builder.add_instruction(PrintOperation::<ArrayType>::new("residual"), Vec::new(), vec![unknown], None)?;
        let callee = Arc::new(builder.build::<Vec<Constant>, Vec<Constant>>(
            vec![squared],
            vec![Placeholder; 2],
            vec![Placeholder],
        )?);
        let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
        let known = builder.add_input(scalar_type.clone());
        let unknown = builder.add_input(scalar_type);
        let output = add_call(&mut builder, &callee, vec![known, unknown]);
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder; 2], vec![Placeholder])?;
        let partition = program.partition(&[true, false])?;
        let client = execution_client();
        ensure_print_handler_is_registered(client)?;
        for unknown in [3.0, 5.0] {
            let prints = PrintCapture::new();
            let outputs = execute_f32_program(client, partition.residual_program(), vec![vec![unknown]], Some(&prints));
            let lines = prints.take_lines();
            assert_eq!(outputs?, Vec::<Vec<f32>>::new());
            assert_eq!(lines, vec![format!("residual: {unknown:?}")]);
        }
        Ok(())
    }

    #[test]
    fn test_call_operation_lower_runs_the_backward_effects_of_transposed_callees() -> Result<(), Error> {
        // The callee maps its input through a reverse mode carrier whose backward rule prints its seed and returns a
        // zero. With the output of the call dead, its only seed is a structural zero, and executing the pullback still
        // runs the backward print on a materialized zero seed. Prints are observable only through the print handler of
        // an XLA execution.
        let scalar_type = Type::Array(ArrayType::scalar(DataType::F64));
        let backward = {
            let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
            let seed = builder.add_input(scalar_type.clone());
            builder.add_instruction(PrintOperation::<ArrayType>::new("backward"), Vec::new(), vec![seed], None)?;
            let zero = builder.add_instruction(
                ZeroOperation::new(ArrayType::scalar(DataType::F64)),
                Vec::new(),
                Vec::new(),
                None,
            )?[0];
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![zero], vec![Placeholder], vec![Placeholder])?
        };
        let callee = {
            let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
            let backward = builder.import_region(backward.entry_region_ref());
            let input = builder.add_input(scalar_type.clone());
            let output = builder.add_instruction(
                CompositeTransposeOperation::<Constant, Operation>::from_backward_region(
                    0,
                    vec![scalar_type.clone()],
                    vec![scalar_type.clone()],
                ),
                vec![backward],
                vec![input],
                None,
            )?[0];
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])?
        };
        let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
        let callee = builder.import_region(callee.entry_region_ref());
        let input = builder.add_input(scalar_type);
        builder.add_instruction(Operation::Call(CallOperation::new(0)), vec![callee], vec![input], None)?;
        let program = builder.build::<Vec<Constant>, Vec<Constant>>(Vec::new(), vec![Placeholder], Vec::new())?;
        let pullback = program.entry_region_ref().transpose(&[0], &[], &[])?.into_program();
        let client = execution_client();
        ensure_print_handler_is_registered(client)?;
        let prints = PrintCapture::new();
        let outputs = execute_mixed_program(client, &pullback, &[], &[], Some(&prints));
        let lines = prints.take_lines();
        outputs?;
        assert_eq!(lines, vec!["backward: 0.0"]);
        Ok(())
    }

    #[test]
    fn test_call_operation_eager_input_placement() -> Result<(), Error> {
        let client = cpu_client(2);
        let mesh = two_device_mesh(client, MeshAxisType::Auto);
        let session = Session::builder().client(client).build()?;
        let sharded = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])])?;
        let replicated = Sharding::replicated(mesh.logical_mesh().clone(), 1);
        let vector_type = ArrayType::new_static(DataType::I32, [4]);
        let array = Array::from_host_buffer(
            &session,
            vector_type.clone(),
            mesh.clone(),
            Some(sharded.clone()),
            values_to_bytes(&[1i32, 2, 3, 4]),
        )?;
        let declared = Type::Array(vector_type.clone());
        let derived = |shardings| CallOperation::<Type>::new(0).with_derived_input_shardings(shardings);

        // A call of a function compiled for an input type without a sharding places the input replicated, and an
        // override places it as it says. A call of a `jit` dispatcher and a call that a transform created without a
        // boundary for the input keep the input where it is, and a derived call with a boundary places it there.
        let placement = |call: &CallOperation<Type>, index| call.eager_input_placement(index, &array, &declared);
        assert_eq!(placement(&CallOperation::new(0), 0), Some(replicated.clone()));
        assert_eq!(
            placement(&CallOperation::new(0).with_boundary(Some(&mesh), vec![Some(sharded.clone())], Vec::new()), 0),
            Some(sharded.clone()),
        );
        assert_eq!(placement(&CallOperation::new(0).with_kept_input_placements(), 0), Some(sharded.clone()));
        assert_eq!(placement(&derived(vec![None]), 0), Some(sharded.clone()));
        assert_eq!(placement(&derived(vec![Some(replicated.clone())]), 0), Some(replicated));

        // A relocatable input (i.e., an uncommitted one) of a call of a `jit` dispatcher follows the call, because the
        // executions of the dispatcher also ignore its placement, while a derived call still keeps it where it is.
        let uncommitted =
            Array::from_host_buffer(&session, vector_type, None, None, values_to_bytes(&[1i32, 2, 3, 4]))?;
        assert!(uncommitted.relocatable_type().is_some());
        let kept = CallOperation::new(0).with_kept_input_placements();
        assert_eq!(kept.eager_input_placement(0, &uncommitted, &declared), None);
        assert_eq!(
            derived(vec![None]).eager_input_placement(0, &uncommitted, &declared),
            Some(uncommitted.sharding().clone()),
        );

        // A lifted capture of a call of a compiled function is placed by the executable's own rule.
        assert_eq!(placement(&CallOperation::new(1), 0), None);
        Ok(())
    }

    #[test]
    fn test_prepared_eager_call_for_call() -> Result<(), Error> {
        // Interpretation uses `Session::bind`, so the output of an interpreted identity shows where call preparation
        // places its input.
        let client = cpu_client(2);
        let mesh = two_device_mesh(client, MeshAxisType::Auto);
        let session = Session::builder().client(client).build()?;
        let sharded = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])])?;
        let replicated = Sharding::replicated(mesh.logical_mesh().clone(), 1);
        let shapes = |array: &Array| array.shards().iter().map(|shard| shard.shape().to_string()).collect::<Vec<_>>();
        let values = |array: &Array| {
            array
                .shards()
                .iter()
                .map(|shard| Ok(values_from_bytes::<i32>(&shard.copy_to_host_bytes()?)))
                .collect::<Result<Vec<_>, Error>>()
        };
        let input = Array::from_host_buffer(
            &session,
            ArrayType::new_static(DataType::I32, [4]),
            mesh.clone(),
            Some(sharded.clone()),
            values_to_bytes(&[1i32, 2, 3, 4]),
        )?;
        // The callee declares no sharding for its input, so its executable places that input replicated over the mesh
        // of the call (refer to `CallOperation::boundary_input_sharding`).
        let callee = {
            let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
            let input = builder.add_input(Type::Array(ArrayType::new_static(DataType::I32, [4])));
            Arc::new(builder.build::<Vec<Constant>, Vec<Constant>>(
                vec![input],
                vec![Placeholder],
                vec![Placeholder],
            )?)
        };
        let regions = AttachedRegions::Callees(std::slice::from_ref(&callee));
        let driver = EagerInterpretationDriver::new(&regions);
        let interpret = |call: CallOperation<Type>| -> Result<Array, Error> {
            let outputs = call.interpret(&session, &driver, &[Value::Array(input.clone())])?;
            let [Value::Array(output)] = outputs.as_slice() else {
                panic!("expected one array output");
            };
            output.block_until_ready()?;
            Ok(output.clone())
        };

        // Without boundary shardings, the identity callee returns its input replicated, as an execution of a function
        // compiled for that input type places its input, while a call of a `jit` dispatcher returns its input where
        // it is, as the executables of the dispatcher do.
        let output = interpret(CallOperation::new(0))?;
        assert_eq!(output.sharding(), &replicated);
        assert_eq!(shapes(&output), vec!["[4]", "[4]"]);
        assert_eq!(values(&output)?, vec![vec![1, 2, 3, 4]; 2]);
        let output = interpret(CallOperation::new(0).with_kept_input_placements())?;
        assert_eq!(output.sharding(), &sharded);
        assert_eq!(shapes(&output), vec!["[2]", "[2]"]);
        assert_eq!(values(&output)?, vec![vec![1, 2], vec![3, 4]]);

        // A replicated output override places the output of the callee, and a replicated input override places the
        // input that the callee returns, as executions of the called function place their outputs and inputs.
        for call in [
            CallOperation::new(0).with_boundary(Some(&mesh), Vec::new(), vec![Some(replicated.clone())]),
            CallOperation::new(0).with_boundary(Some(&mesh), vec![Some(replicated.clone())], Vec::new()),
        ] {
            let output = interpret(call)?;
            assert_eq!(output.sharding(), &replicated);
            assert!(output.is_committed());
            assert_eq!(shapes(&output), vec!["[4]", "[4]"]);
            assert_eq!(values(&output)?, vec![vec![1, 2, 3, 4]; 2]);
        }

        // A call whose boundary is on another single device moves an uncommitted input there, as an execution of its
        // callee moves its input, and commits the output, as that execution does, although the input already has
        // the sharding that the override requests.
        let second_mesh = DeviceMesh::new(
            LogicalMesh::new(vec![MeshAxis::new("x", 1, MeshAxisType::Auto)?])?,
            vec![mesh.devices()[1]],
        )?;
        let second_replicated = Sharding::replicated(second_mesh.logical_mesh().clone(), 1);
        let vector_type = ArrayType::new_static(DataType::I32, [4]);
        let uncommitted =
            Array::from_host_buffer(&session, vector_type, None, None, values_to_bytes(&[1i32, 2, 3, 4]))?;
        assert!(!uncommitted.is_committed());
        let call =
            CallOperation::new(0).with_boundary(Some(&second_mesh), Vec::new(), vec![Some(second_replicated.clone())]);
        let outputs = call.interpret(&session, &driver, &[Value::Array(uncommitted)])?;
        let [Value::Array(output)] = outputs.as_slice() else {
            panic!("expected one array output");
        };
        output.block_until_ready()?;
        assert_eq!(output.mesh(), &second_mesh);
        assert_eq!(output.sharding(), &second_replicated);
        assert!(output.is_committed());
        assert_eq!(shapes(output), vec!["[4]"]);
        assert_eq!(values(output)?, vec![vec![1, 2, 3, 4]]);
        Ok(())
    }

    #[test]
    fn test_prepared_eager_call_for_call_rejects_reduction_state_over_auto_axes() -> Result<(), Error> {
        let client = cpu_client(2);
        let mesh = two_device_mesh(client, MeshAxisType::Auto);
        let session = Session::builder().client(client).build()?;
        let scalar_type = ArrayType::scalar(DataType::F32);
        let replicated = Sharding::replicated(mesh.logical_mesh().clone(), 0);
        let input = |sharding: &Sharding| -> Result<Array, Error> {
            let buffers = client
                .addressable_devices()?
                .into_iter()
                .zip([1.0f32, 2.0])
                .map(|(device, value)| {
                    client.buffer(value.to_ne_bytes().as_slice(), BufferType::F32, [], None, device, None)
                })
                .collect::<Result<_, _>>()?;
            Array::from_addressable_buffers(
                &session,
                scalar_type.clone(),
                mesh.clone(),
                Some(sharding.clone()),
                buffers,
            )
        };
        let plain: CompiledFunction<ArrayType, ArrayType> = compile(
            |x: ArrayCompilationTracer| x,
            scalar_type.clone(),
            &session,
            CompilationOptions::new(mesh.clone()),
        )?;
        let overridden: CompiledFunction<ArrayType, ArrayType> = compile(
            |x: ArrayCompilationTracer| x,
            scalar_type.clone(),
            &session,
            CompilationOptions::new(mesh.clone()).with_input_shardings(vec![replicated.clone()]),
        )?;

        // An eager call places its input at the boundary of its callee, which expects it reduced, and a reshard never
        // completes a pending sum over an auto axis, so the call rejects the input as an execution of the callee does,
        // whether or not the callee names devices. A reduced input passes.
        let expected = "input 0 is unreduced along the mesh axes [\"x\"], which the executable cannot receive because \
                        a staged type does not record a pending reduction over auto mesh axes; reduce it (e.g., with \
                        `Array::to_placement` onto a sharding without unreduced axes), or place it over explicit mesh \
                        axes, before a compiled function or an eager operation receives it";
        for function in [&plain, &overridden] {
            assert_eq!(
                function.call(input(&replicated.clone().with_unreduced_axes(["x"])?)?).unwrap_err().to_string(),
                expected,
            );
            assert!(function.call(input(&replicated)?).is_ok());
        }

        // A callee compiled for a mesh of another topology (here, one device) runs on the devices of the input, so the
        // call rejects the input for its reduction as well.
        let single_device_mesh = DeviceMesh::new(LogicalMesh::single_device(), vec![mesh.devices()[0]])?;
        let other_topology: CompiledFunction<ArrayType, ArrayType> = compile(
            |input: ArrayCompilationTracer| input.place(&None::<Placement>, None).unwrap(),
            scalar_type.clone(),
            &session,
            CompilationOptions::new(single_device_mesh),
        )?;
        assert_eq!(
            other_topology
                .call(input(&replicated.clone().with_unreduced_axes(["x"])?)?)
                .unwrap_err()
                .to_string(),
            expected,
        );

        // A call that keeps the placement of its input receives it at its own sharding without the pending reductions
        // over auto mesh axes, which no type records, so it rejects the input as well.
        let callee = {
            let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
            let input = builder.add_input(scalar_type.clone().into());
            Arc::new(builder.build::<Vec<Constant>, Vec<Constant>>(
                vec![input],
                vec![Placeholder],
                vec![Placeholder],
            )?)
        };
        let regions = AttachedRegions::Callees(std::slice::from_ref(&callee));
        let driver = EagerInterpretationDriver::new(&regions);
        let kept = CallOperation::new(0).with_kept_input_placements();
        let unreduced = Value::Array(input(&replicated.clone().with_unreduced_axes(["x"])?)?);
        assert_eq!(kept.interpret(&session, &driver, &[unreduced]).unwrap_err().to_string(), expected);
        assert!(kept.interpret(&session, &driver, &[Value::Array(input(&replicated)?)]).is_ok());
        Ok(())
    }

    #[test]
    fn test_prepared_eager_call_for_call_completes_the_pending_reductions_that_input_overrides_admit()
    -> Result<(), Error> {
        // An input override is the placement with which an input arrives, so a direct execution of a function whose
        // override states a pending sum over an auto mesh axis admits an input that carries that sum and completes it
        // where the input enters. An output that returns the input is the completed value, as an output computed from
        // it is, so its runtime sharding states no pending reduction and its consumers accept it. An eager call and the
        // interpretation of a staged caller return the same.
        let client = cpu_client(2);
        let session = Session::builder().client(client).build()?;
        let mesh = two_device_mesh(client, MeshAxisType::Auto);
        let replicated = Sharding::replicated(mesh.logical_mesh().clone(), 1);
        let sharding = replicated.clone().with_unreduced_axes(["x"])?;
        let r#type = ArrayType::new_static(DataType::F32, [2]);
        let shards = mesh.devices().iter().map(|device| (device.id(), Arc::<[u8]>::from(values_to_bytes(&[1f32, 2.]))));
        let input = Array::from_host_shards(&session, r#type.clone(), mesh.clone(), Some(sharding.clone()), shards)?;
        let read = |array: Result<Array, String>| {
            let array = array?;
            let sine = array.sin().map_err(|error| error.to_string())?;
            Ok::<_, String>((array.sharding().to_string(), read_addressable_f32s(&array), sine.sharding().to_string()))
        };
        let read_value = |value: Result<Value, ProgramError>| {
            let array = value.and_then(|value| Ok(ValueProjection::<ArrayType>::into_projected(value)?));
            read(array.map_err(|error| error.to_string()))
        };
        for (doubled, values) in [(false, [2f32, 4.]), (true, [4., 8.])] {
            let function: CompiledFunction<ArrayType, ArrayType> = compile(
                move |input: ArrayCompilationTracer| if doubled { input.clone() + input } else { input },
                r#type.clone(),
                &session,
                CompilationOptions::new(mesh.clone()).with_input_shardings(vec![sharding.clone()]),
            )?;
            let expected = Ok((replicated.to_string(), vec![values.to_vec(); 2], replicated.to_string()));
            let executed = function.executable().execute(&session, input.clone()).map_err(|error| error.to_string());
            assert_eq!(read(executed), expected);
            assert_eq!(read(function.call(input.clone()).map_err(|error| error.to_string())), expected);
            let staged: StagedFunction<ArrayType, ArrayType> =
                stage(|input| function.call(input).unwrap(), r#type.clone(), CompilationOptions::new(mesh.clone()))?;
            let program = staged.source_program().to_program_with_lifted_captures()?;
            let interpreted = program.interpret_in_context(&session, vec![Value::Array(input.clone())]);
            assert_eq!(read_value(interpreted.map(|mut outputs| outputs.remove(0))), expected);
        }
        Ok(())
    }

    #[test]
    fn test_prepared_eager_call_for_call_gives_inputs_the_declared_logical_mesh() -> Result<(), Error> {
        // A compiled identity declares its input replicated over the mesh `q`. An input replicated over another
        // logical mesh of the same devices (e.g., `p`, or the default mesh of an upload) only needs the logical mesh of
        // the declared input, which a direct execution and a call both give it, on one device as on two.
        let session = Session::builder().client(cpu_client(2)).build()?;
        let devices = session.addressable_devices()?;
        let values = [1f32, 2., 3., 4.];
        let vector_type = ArrayType::new_static(DataType::F32, [4]);
        for device_count in [1, 2] {
            let mesh = |name: &str, axis_type| -> Result<DeviceMesh, Error> {
                let axes = vec![MeshAxis::new(name, device_count, axis_type)?];
                Ok(DeviceMesh::new(LogicalMesh::new(axes)?, devices[..device_count].to_vec())?)
            };
            for declared_axis_type in [MeshAxisType::Explicit, MeshAxisType::Auto] {
                let target = mesh("q", declared_axis_type)?;
                let replicated = Sharding::replicated(target.logical_mesh().clone(), 1);
                let declared = vector_type.clone().with_sharding(replicated)?;
                let identity: CompiledFunction<ArrayType, ArrayType> = compile(
                    |x: ArrayCompilationTracer| x,
                    declared.clone(),
                    &session,
                    CompilationOptions::new(target),
                )?;
                let sources = [
                    ("q", declared_axis_type),
                    ("p", declared_axis_type),
                    ("p", MeshAxisType::Explicit),
                    ("device", MeshAxisType::Auto),
                ];
                for (name, axis_type) in sources {
                    let input = Array::from_host_buffer(
                        &session,
                        vector_type.clone(),
                        Some(mesh(name, axis_type)?),
                        None,
                        values_to_bytes(&values),
                    )?;
                    let observe = |output: Array| -> Result<(ArrayType, Vec<f32>), Error> {
                        Ok((output.r#type().into_owned(), values_from_bytes::<f32>(&output.copy_to_host_bytes()?)))
                    };
                    let executed = identity.executable().execute(&session, input.clone());
                    let executed = executed.and_then(observe);
                    let called = identity.call(input).map_err(Error::from).and_then(observe);
                    let expected = Ok((declared.clone(), values.to_vec()));
                    assert_eq!(
                        (executed.map_err(|error| error.to_string()), called.map_err(|error| error.to_string())),
                        (expected.clone(), expected),
                        "{device_count} {declared_axis_type:?} {name} {axis_type:?}",
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn test_prepared_eager_call_for_call_without_array_inputs() -> Result<(), Error> {
        let session = Session::builder().client(cpu_client(2)).build()?;
        let devices = session.addressable_devices()?;
        let observe = |outputs: Result<Vec<Value>, ProgramError>| -> Result<_, Error> {
            let outputs = outputs?;
            let [Value::Array(output)] = outputs.as_slice() else {
                panic!("expected one array output");
            };
            let values = output.copy_to_host()?.elements::<i32>()?;
            Ok((output.mesh().clone(), output.is_committed(), output.is_locally_assigned(), values))
        };

        // A call of a callee without inputs that names no devices runs where the session places a value without array
        // inputs over the logical mesh of its outputs (refer to `Session::device_mesh_for`), which is the first device
        // of the client for a named mesh of one device and the first two devices for a mesh of two devices, and the
        // outputs are committed exactly when they live on more than one device. An eager call and the interpretation
        // rule of the call run it on the same devices and give its outputs the same facts.
        for (axis, size) in [("a", 1), ("x", 2)] {
            let logical_mesh = LogicalMesh::new(vec![MeshAxis::new(axis, size, MeshAxisType::Explicit)?])?;
            let r#type = ArrayType::new_static(DataType::I32, [2])
                .with_sharding(Sharding::replicated(logical_mesh.clone(), 1))?;
            let callee = {
                let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
                let iota = IotaOperation::<ArrayType>::new(r#type, 0)?;
                let output = builder.add_instruction(iota, Vec::new(), Vec::new(), None)?[0];
                Arc::new(builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], Vec::new(), vec![Placeholder])?)
            };
            let regions = AttachedRegions::Callees(std::slice::from_ref(&callee));
            let call = CallOperation::new(0);
            let mesh = DeviceMesh::new(logical_mesh, devices[..size].to_vec())?;
            let expected = (mesh, size > 1, true, vec![0, 1]);
            let bound = session.bind(
                Operation::Call(call.clone()),
                AttachedRegions::Callees(std::slice::from_ref(&callee)),
                &[],
            );
            assert_eq!(observe(bound)?, expected);
            assert_eq!(observe(call.interpret(&session, &EagerInterpretationDriver::new(&regions), &[]))?, expected);
        }
        Ok(())
    }

    #[test]
    fn test_prepared_eager_call_for_call_moves_uncommitted_inputs_to_committed_ones() -> Result<(), Error> {
        // A call that names no devices and runs on no function mesh runs where its public inputs are. An uncommitted
        // input follows a committed one to its devices, and the outputs are committed. Uncommitted inputs on different
        // devices move to the default device of the session instead, and the outputs stay uncommitted.
        let session = Session::builder().client(cpu_client(2)).build()?;
        let devices = session.addressable_devices()?;
        let second_mesh = DeviceMesh::new(LogicalMesh::single_device(), vec![devices[1]])?;
        let vector_type = ArrayType::new_static(DataType::F32, [2]);
        let upload = |mesh: Option<&DeviceMesh>, values: [f32; 2]| {
            Array::from_host_buffer(&session, vector_type.clone(), mesh.cloned(), None, values_to_bytes(&values))
        };
        let callee = {
            let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
            let inputs =
                vec![builder.add_input(vector_type.clone().into()), builder.add_input(vector_type.clone().into())];
            Arc::new(builder.build::<Vec<Constant>, Vec<Constant>>(
                inputs,
                vec![Placeholder; 2],
                vec![Placeholder; 2],
            )?)
        };
        let regions = AttachedRegions::Callees(std::slice::from_ref(&callee));
        let driver = EagerInterpretationDriver::new(&regions);
        let interpret = |inputs: [Array; 2]| -> Result<Vec<(Vec<Device>, bool, Vec<f32>)>, Error> {
            let outputs = CallOperation::new(0).interpret(&session, &driver, &inputs.map(Value::Array))?;
            outputs
                .iter()
                .map(|output| {
                    let array = program_array(output);
                    let values = array.copy_to_host()?.elements::<f32>()?;
                    Ok((array.mesh().devices().to_vec(), array.is_committed(), values))
                })
                .collect()
        };

        let committed = upload(Some(&second_mesh), [1., 2.])?;
        let uncommitted = upload(None, [3., 4.])?;
        assert!(committed.is_committed() && !uncommitted.is_committed());
        assert_eq!(
            interpret([committed, uncommitted])?,
            vec![(vec![devices[1]], true, vec![1., 2.]), (vec![devices[1]], true, vec![3., 4.])],
        );

        let elsewhere = upload(Some(&second_mesh), [3., 4.])?.with_committed(false);
        assert_eq!(
            interpret([upload(None, [1., 2.])?, elsewhere])?,
            vec![(vec![devices[0]], false, vec![1., 2.]), (vec![devices[0]], false, vec![3., 4.])],
        );
        Ok(())
    }

    #[test]
    fn test_prepared_eager_call_for_call_runs_known_calls_on_the_function_mesh() -> Result<(), Error> {
        // A call of a function compiled for a named mesh of the second device runs there and commits its output, whose
        // devices are named for every process and so are not locally assigned, when an uncommitted input on the first
        // device is applied directly, when partial evaluation applies the call on the eager known side (with and
        // without a residual policy), and when it applies the known call of a split.
        let client = cpu_client(2);
        let session = Session::builder().client(client).build()?;
        let devices = session.addressable_devices()?;
        let mesh =
            DeviceMesh::new(LogicalMesh::new(vec![MeshAxis::new("q", 1, MeshAxisType::Explicit)?])?, vec![devices[1]])?;
        let scalar_type = ArrayType::scalar(DataType::F32).replicated(&mesh)?;
        let input = Array::from_host_buffer(&session, scalar_type.clone(), None, None, 4f32.to_ne_bytes())?;
        assert!(!input.is_committed());
        assert_ne!(input.mesh().devices(), mesh.devices());

        let function: CompiledFunction<ArrayType, ArrayType> = compile(
            |input: ArrayCompilationTracer| input,
            scalar_type.clone(),
            &session,
            CompilationOptions::new(mesh.clone()),
        )?;
        let observe = |output: &Array| {
            let values = read_sharded_f32_array(output);
            (output.mesh().devices().to_vec(), output.is_committed(), output.is_locally_assigned(), values)
        };
        let expected = (mesh.devices().to_vec(), true, false, vec![4.0]);
        assert_eq!(observe(&function.call(input.clone())?), expected);

        let policy = ResidualPolicyReference::new(NothingSavable);
        let context = PartialEvaluationContext::new(session.clone());
        for context in [context.clone(), context.with_residual_policy(&policy)] {
            let input = ValueProjection::<ArrayType>::into_projected(PartialTracer::new(
                context.clone(),
                PartialEvaluationValue::known(Value::Array(input.clone())),
            ))?;
            let output = function.call_in_context(&context, input)?.into_value().into_value()?;
            let Some(Value::Array(output)) = output.as_known() else { panic!("expected a known array") };
            assert_eq!(observe(output), expected);
        }

        // A non-trivial split has separate calls for its known and residual outputs. The known call runs on the
        // function's named mesh even though the unknown input will only enter the residual call.
        let split = compile::<(ArrayType, ArrayType), (ArrayType, ArrayType), _>(
            |(left, right): (ArrayCompilationTracer, ArrayCompilationTracer)| {
                (left.clone() + left, right.clone() + right)
            },
            (scalar_type.clone(), scalar_type.clone()),
            &session,
            CompilationOptions::new(mesh.clone()),
        )?;
        let context = PartialEvaluationContext::new(session);
        let partial = |value| ValueProjection::<ArrayType>::into_projected(PartialTracer::new(context.clone(), value));
        let known = partial(PartialEvaluationValue::known(Value::Array(input)))?;
        let unknown = partial(context.unknown_input(scalar_type.into(), 1))?;
        let (known, unknown) = split.call_in_context(&context, (known, unknown))?;
        let known = known.into_value().into_value()?;
        let Some(Value::Array(known)) = known.as_known() else { panic!("expected the known output of the split") };
        assert_eq!(observe(known), (mesh.devices().to_vec(), true, false, vec![8.0]));
        assert!(unknown.into_value().into_value()?.is_unknown());
        Ok(())
    }

    #[test]
    fn test_prepared_eager_call_for_call_runs_the_callee_on_the_devices_of_the_call() -> Result<(), Error> {
        // Interpretation runs on the devices selected during call preparation.
        let client = cpu_client(2);
        let session = Session::builder().client(client).build()?;
        let second_device = Device::from_pjrt(&client.addressable_devices()?[1])?;
        let second_mesh = DeviceMesh::new(LogicalMesh::single_device(), vec![second_device])?;
        let vector_type = ArrayType::new_static(DataType::F32, [4]);
        let upload = |mesh: Option<&DeviceMesh>| {
            Array::from_host_buffer(&session, vector_type.clone(), mesh.cloned(), None, values_to_bytes(&[0f32; 4]))
        };
        let interpret = |function: &CompiledFunction<_, _>, inputs: &[Value]| -> Result<Vec<Value>, Error> {
            let caller: CompiledFunction<ArrayType, (ArrayType, ArrayType)> = compile(
                |x| function.call(x).unwrap(),
                vector_type.clone(),
                &session,
                CompilationOptions::new(second_mesh.clone()),
            )?;
            let (operation, callee) = first_call(caller.source_program().program())?;
            let regions = AttachedRegions::Callees(std::slice::from_ref(&callee));
            Ok(operation.interpret(&session, &EagerInterpretationDriver::new(&regions), inputs)?)
        };
        let placements = |outputs: Vec<Value>| {
            outputs
                .iter()
                .map(|output| match output {
                    Value::Array(array) => {
                        (array.mesh().devices().to_vec(), array.is_committed(), array.is_locally_assigned())
                    }
                    _ => panic!("expected an array"),
                })
                .collect::<Vec<_>>()
        };

        // A callee compiled for the second device that places its input there and fills a value that depends on no
        // input returns both on that device, committed, when the call is interpreted, as an execution of the callee
        // returns them, rather than filling the value on the default device of the session.
        let function: CompiledFunction<ArrayType, (ArrayType, ArrayType)> = compile(
            |x: ArrayCompilationTracer| {
                (x.place(&second_device, None).unwrap(), x.domain().fill(&vector_type, 17f32).unwrap())
            },
            vector_type.clone(),
            &session,
            CompilationOptions::new(second_mesh.clone()),
        )?;
        let input = upload(None)?;
        let executed = function.executable().execute(&session, input.clone())?;
        let outputs = interpret(&function, &[Value::Array(input)])?;
        assert_eq!(placements(outputs), vec![(vec![second_device], true, false); 2]);
        assert_eq!(
            [executed.0.mesh().devices(), executed.1.mesh().devices()],
            [std::slice::from_ref(&second_device); 2],
        );

        // A callee that only moves its input to another memory names no devices. A committed input selects the devices
        // of its call, while the call of an uncommitted input runs on the anonymous mesh of the function, even when the
        // input lives on another device. Neither is locally assigned, because that mesh was given when the function
        // was compiled rather than chosen as the default device of the session. The interpreted call fills the value
        // on those devices too, rather than on the default device of the session, and commits both outputs whatever
        // the commitment of the input, because the callee requests a placement, as an execution of the callee on those
        // devices does.
        let first_device = Device::from_pjrt(&client.addressable_devices()?[0])?;
        let first_mesh = DeviceMesh::new(LogicalMesh::single_device(), vec![first_device])?;
        let memory: CompiledFunction<ArrayType, (ArrayType, ArrayType)> = compile(
            |x: ArrayCompilationTracer| {
                (x.place(&Memory::Device, None).unwrap(), x.domain().fill(&vector_type, 17f32).unwrap())
            },
            vector_type.clone(),
            &session,
            CompilationOptions::new(first_mesh.clone()),
        )?;
        let executed = memory.executable().execute(&session, upload(None)?)?;
        assert_eq!(
            [
                (executed.0.mesh().devices(), executed.0.is_committed()),
                (executed.1.mesh().devices(), executed.1.is_committed())
            ],
            [(std::slice::from_ref(&first_device), true); 2],
        );
        let outputs = interpret(&memory, &[Value::Array(upload(Some(&second_mesh))?)])?;
        assert_eq!(placements(outputs), vec![(vec![second_device], true, false); 2]);
        let uncommitted = upload(Some(&second_mesh))?.with_committed(false);
        let outputs = interpret(&memory, &[Value::Array(uncommitted)])?;
        assert_eq!(placements(outputs), vec![(vec![first_device], true, false); 2]);

        // A call of a callee that names no devices rejects committed inputs on different devices from one another
        // before it runs its callee.
        let pair: CompiledFunction<(ArrayType, ArrayType), (ArrayType, ArrayType)> = compile(
            |(x, y)| (x, y),
            (vector_type.clone(), vector_type.clone()),
            &session,
            CompilationOptions::new(second_mesh.clone()),
        )?;
        let (first, second) = (upload(Some(&first_mesh))?, upload(Some(&second_mesh))?);
        let caller: CompiledFunction<(ArrayType, ArrayType), (ArrayType, ArrayType)> = compile(
            |(x, y)| pair.call((x, y)).unwrap(),
            (vector_type.clone(), vector_type.clone()),
            &session,
            CompilationOptions::new(second_mesh.clone()),
        )?;
        let (operation, callee) = first_call(caller.source_program().program())?;
        let regions = AttachedRegions::Callees(std::slice::from_ref(&callee));
        let interpreted = operation.interpret(
            &session,
            &EagerInterpretationDriver::new(&regions),
            &[Value::Array(first), Value::Array(second)],
        );
        let expected = format!(
            "public input #1 is committed to devices [{}], but public input #0 is committed to devices [{}]",
            second_device.id(),
            first_device.id(),
        );
        assert!(matches!(interpreted, Err(ProgramError::InvalidArgument { ref message }) if message == &expected));
        Ok(())
    }

    #[test]
    fn test_prepared_eager_call_for_call_prunes_unread_public_inputs() -> Result<(), Error> {
        let client = cpu_client(2);
        let session = Session::builder().client(client).build()?;
        let foreign_session = Session::builder().client(cpu_client(1)).build()?;
        let devices = client.addressable_devices()?;
        let mesh = DeviceMesh::new(LogicalMesh::single_device(), vec![Device::from_pjrt(&devices[0])?])?;
        let other_mesh = DeviceMesh::new(LogicalMesh::single_device(), vec![Device::from_pjrt(&devices[1])?])?;
        let vector_type = ArrayType::new_static(DataType::F32, [3]);
        let upload = |session: &Session, mesh: Option<DeviceMesh>| {
            Array::from_host_buffer(session, vector_type.clone(), mesh, None, values_to_bytes(&[1f32, 2., 3.]))
        };
        let compile_function = |keep_unused| -> Result<CompiledFunction<(ArrayType, ArrayType), ArrayType>, Error> {
            compile(
                |(_, x)| x.clone() + x,
                (vector_type.clone(), vector_type.clone()),
                &session,
                CompilationOptions::new(mesh.clone()).with_keep_unused(keep_unused),
            )
        };

        let pruned = compile_function(false)?;
        let kept = compile_function(true)?;
        // The outer executable can also omit an input used only by the pruned boundary of a nested call.
        let nested = CompiledFunction::<(ArrayType, ArrayType), ArrayType>::compile(
            |_, _, inputs| Ok(kept.call(inputs)?),
            Vec::new(),
            (vector_type.clone(), vector_type.clone()),
            &session,
            CompilationOptions::new(mesh.clone()),
        )?;
        let local = upload(&session, None)?;
        let on_other_device = upload(&session, Some(other_mesh.clone()))?;
        let on_other_client = upload(&foreign_session, None)?;
        for function in [&pruned, &nested] {
            for unread in [&on_other_device, &on_other_client] {
                let output = function.call_in_context(&session, (unread.clone(), local.clone()))?;
                assert_eq!(output.mesh().devices(), mesh.devices());
                assert!(!output.is_committed());
                assert_eq!(output.copy_to_host()?.elements::<f32>()?, [2., 4., 6.]);
            }
        }

        // Retaining the same unused input makes its device commitment and client part of eager admission.
        let output = kept.call_in_context(&session, (on_other_device, local.clone()))?;
        assert_eq!(output.mesh().devices(), other_mesh.devices());
        assert!(output.is_committed());
        let result = kept.call_in_context(&session, (on_other_client, local));
        assert!(
            matches!(
                result,
                Err(ProgramError::InvalidArgument { ref message })
                    if message == "input 0 belongs to a different PJRT client than the execution",
            ),
            "{result:?}",
        );
        Ok(())
    }

    #[test]
    fn test_call_program_key_new() -> Result<(), Error> {
        // Separately built callees that compute the same function have equal keys, and the capture count of a callee
        // without captured constants does not enter its key. Callees whose literals are NaNs that differ only in sign
        // and payload render alike but have different keys.
        let key = |literal: u32, capture_count| -> Result<CallProgramKey, Error> {
            Ok(CallProgramKey::new(&*literal_callee(f32::from_bits(literal), false)?, capture_count))
        };
        assert!(key(0x7fc00001, 0)? == key(0x7fc00001, 0)?);
        assert!(key(0x7fc00001, 0)? == key(0x7fc00001, 1)?);
        assert!(key(0x7fc00001, 0)? != key(0xffc00002, 0)?);
        assert!(key(0x7fc00001, 0)? != key(0x7fc00002, 0)?);

        // The capture count of a callee with a captured constant enters its key, because it states which inputs the
        // position of that constant names.
        let scalar_type = Type::from(ArrayType::scalar(DataType::F32));
        let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
        builder.add_input(scalar_type.clone());
        builder.add_input(scalar_type.clone());
        let captured = builder.add_constant(Constant::Captured(CaptureReference::new(0, scalar_type)));
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![captured], vec![Placeholder; 2], vec![Placeholder])?;
        assert!(CallProgramKey::new(&program, 1) != CallProgramKey::new(&program, 2));

        // The fill value of a `gather` is compared by its bits as well.
        let gather = |literal: u32| -> Result<CallProgramKey, Error> {
            let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
            let operand = builder.add_input(ArrayType::new_static(DataType::F32, [4]).into());
            let indices = builder.add_input(ArrayType::new_static(DataType::I64, [2, 1]).into());
            let fill = Some(Box::new(CoreArray::scalar(f32::from_bits(literal))?));
            let gather = GatherOperation::new(GatherDimensionNumbers::new(vec![1], vec![], vec![0]), vec![3])
                .with_mode(GatherMode::Fill { value: fill });
            let output = builder.add_instruction(gather, Vec::new(), vec![operand, indices], None)?[0];
            let program =
                builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder; 2], vec![Placeholder])?;
            Ok(CallProgramKey::new(&program, 0))
        };
        assert!(gather(0x7fc00001)? == gather(0x7fc00001)?);
        assert!(gather(0x7fc00001)? != gather(0xffc00002)?);
        Ok(())
    }

    #[test]
    fn test_call_program_key_for_program() -> Result<(), Error> {
        // A program is eligible unless one of its regions holds a `shard_map`, whose lowering owns a separate boundary.
        assert!(CallProgramKey::for_program(&*add_self_callee(test_vector_type(4))?, 0).is_some());
        assert!(CallProgramKey::for_program(&shard_map_program()?, 0).is_none());
        Ok(())
    }

    #[test]
    fn test_call_program_key_for_region() -> Result<(), Error> {
        // A region is eligible unless a region that it reaches holds a `shard_map`, including through a nested `call`.
        let callee = add_self_callee(test_vector_type(4))?;
        assert!(CallProgramKey::for_region(callee.entry_region_ref(), 0).is_some());
        let shard_map = Arc::new(shard_map_program()?);
        assert!(CallProgramKey::for_region(shard_map.entry_region_ref(), 0).is_none());
        let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(test_vector_type(4).into());
        let output = add_call(&mut builder, &shard_map, vec![input]);
        let caller =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])?;
        assert!(CallProgramKey::for_region(caller.entry_region_ref(), 0).is_none());
        Ok(())
    }

    #[test]
    fn test_register_shared_call_functions() -> Result<(), Error> {
        let callee = add_self_callee(test_vector_type(4))?;
        let module = lower_call_sum_module(vec![callee.clone(), callee])?;

        // Both calls of the one shared program collapse to a single private `func.func` plus two `func.call`s.
        assert_eq!(
            module,
            indoc! {r#"
                module {
                  func.func private @callee_0(%arg0: tensor<4xf32>) -> tensor<4xf32> {
                    %0 = stablehlo.add %arg0, %arg0 : tensor<4xf32>
                    return %0 : tensor<4xf32>
                  }
                  func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
                    %0 = call @callee_0(%arg0) : (tensor<4xf32>) -> tensor<4xf32>
                    %1 = call @callee_0(%arg0) : (tensor<4xf32>) -> tensor<4xf32>
                    %2 = stablehlo.add %0, %1 : tensor<4xf32>
                    return %2 : tensor<4xf32>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_register_shared_call_functions_shares_structurally_identical_programs() -> Result<(), Error> {
        // Separately allocated programs with identical structure still lower to a single shared function. For example,
        // `CompiledFunction::gradient` can stage separate copies of the same primal and pullback programs for repeated
        // blocks.
        let module =
            lower_call_sum_module(vec![add_self_callee(test_vector_type(4))?, add_self_callee(test_vector_type(4))?])?;

        assert_eq!(
            module,
            indoc! {r#"
                module {
                  func.func private @callee_0(%arg0: tensor<4xf32>) -> tensor<4xf32> {
                    %0 = stablehlo.add %arg0, %arg0 : tensor<4xf32>
                    return %0 : tensor<4xf32>
                  }
                  func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
                    %0 = call @callee_0(%arg0) : (tensor<4xf32>) -> tensor<4xf32>
                    %1 = call @callee_0(%arg0) : (tensor<4xf32>) -> tensor<4xf32>
                    %2 = stablehlo.add %0, %1 : tensor<4xf32>
                    return %2 : tensor<4xf32>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_register_shared_call_functions_shares_programs_with_nested_bodies() -> Result<(), Error> {
        /// Builds the flat callee `f(p, x) = if p { -x } else { x }`, whose body contains a `condition` instruction.
        /// Its nested branch bodies render contextually into the callee's canonical program text, so separately
        /// constructed copies of this callee remain eligible for structural `call` deduplication.
        fn condition_callee() -> Result<Arc<FlatProgram<Session>>, Error> {
            let vector_type = test_vector_type(4);
            let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
            let true_region = builder.import_program(unproject_plain_program(neg_branch(vector_type.clone())));
            let false_region = builder.import_program(unproject_plain_program(identity_branch(vector_type.clone())));
            let predicate = builder.add_input(ArrayType::scalar(DataType::Boolean).into());
            let input = builder.add_input(vector_type.into());
            let output = builder.add_instruction(
                Operation::Condition(ConditionOperation::new()),
                vec![true_region, false_region],
                vec![predicate, input],
                None,
            )?[0];
            Ok(Arc::new(builder.build(vec![output], vec![Placeholder, Placeholder], vec![Placeholder])?))
        }

        // With nested computations attached as regions, a callee's `condition` bodies render contextually inside its
        // canonical rendering, so two structurally identical but separately constructed callees share one structural
        // identity and merge into a single emitted function, exactly like the body-free callees of
        // `test_register_shared_call_functions_shares_structurally_identical_programs`.
        let first = condition_callee()?;
        let second = condition_callee()?;
        let vector_type = test_vector_type(4);
        let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
        let predicate = builder.add_input(ArrayType::scalar(DataType::Boolean).into());
        let input = builder.add_input(vector_type.clone().into());
        let mut accumulator: Option<AtomId> = None;
        for callee in [first.clone(), first, second.clone(), second] {
            let call_output = add_call(&mut builder, &callee, vec![predicate, input]);
            accumulator = Some(match accumulator {
                None => call_output,
                Some(previous) => {
                    builder.add_instruction(AddOperation::new(), Vec::new(), vec![previous, call_output], None)?[0]
                }
            });
        }
        let program = builder.build::<Vec<Constant>, Vec<Constant>>(
            accumulator.into_iter().collect(),
            vec![Placeholder, Placeholder],
            vec![Placeholder],
        )?;

        let module = program.to_rendered_mlir("main", &LoweringOptions::new())?;
        assert_eq!(
            module,
            indoc! {r#"
                module {
                  func.func private @callee_0(%arg0: tensor<i1>, %arg1: tensor<4xf32>) -> tensor<4xf32> {
                    %0 = "stablehlo.if"(%arg0) ({
                      %1 = stablehlo.negate %arg1 : tensor<4xf32>
                      stablehlo.return %1 : tensor<4xf32>
                    }, {
                      stablehlo.return %arg1 : tensor<4xf32>
                    }) : (tensor<i1>) -> tensor<4xf32>
                    return %0 : tensor<4xf32>
                  }
                  func.func @main(%arg0: tensor<i1>, %arg1: tensor<4xf32>) -> tensor<4xf32> {
                    %0 = call @callee_0(%arg0, %arg1) : (tensor<i1>, tensor<4xf32>) -> tensor<4xf32>
                    %1 = call @callee_0(%arg0, %arg1) : (tensor<i1>, tensor<4xf32>) -> tensor<4xf32>
                    %2 = stablehlo.add %0, %1 : tensor<4xf32>
                    %3 = call @callee_0(%arg0, %arg1) : (tensor<i1>, tensor<4xf32>) -> tensor<4xf32>
                    %4 = stablehlo.add %2, %3 : tensor<4xf32>
                    %5 = call @callee_0(%arg0, %arg1) : (tensor<i1>, tensor<4xf32>) -> tensor<4xf32>
                    %6 = stablehlo.add %4, %5 : tensor<4xf32>
                    return %6 : tensor<4xf32>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_register_shared_call_functions_shares_callees_with_constants() -> Result<(), Error> {
        // An immediate constant is part of the rendering of its callee, even an unread one, and a captured constant
        // names a leading input of its callee, so a repeated callee that holds either is shared like any other.
        let vector_type = test_vector_type(4);
        let callee = {
            let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
            builder.add_input(vector_type.clone().into());
            let input = builder.add_input(vector_type.clone().into());
            let capture =
                builder.add_constant(Constant::Captured(CaptureReference::new(0, vector_type.clone().into())));
            builder.add_constant(Constant::Boolean(true));
            let output = builder.add_instruction(AddOperation::new(), Vec::new(), vec![input, capture], None)?[0];
            Arc::new(builder.build::<Vec<Constant>, Vec<Constant>>(
                vec![output],
                vec![Placeholder; 2],
                vec![Placeholder],
            )?)
        };
        let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
        let capture = builder.add_input(vector_type.clone().into());
        let mut value = builder.add_input(vector_type.into());
        for _ in 0..2 {
            let region = builder.intern_callee(&callee, None)?;
            let call = Operation::Call(CallOperation::new(1));
            value = builder.add_instruction(call, vec![region], vec![capture, value], None)?[0];
        }
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![value], vec![Placeholder; 2], vec![Placeholder])?;

        assert_eq!(
            program.to_rendered_mlir("main", &LoweringOptions::new().without_pruning())?,
            indoc! {r#"
                module {
                  func.func private @callee_0(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>) -> tensor<4xf32> {
                    %0 = stablehlo.add %arg1, %arg0 : tensor<4xf32>
                    return %0 : tensor<4xf32>
                  }
                  func.func @main(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>) -> tensor<4xf32> {
                    %0 = call @callee_0(%arg0, %arg1) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
                    %1 = call @callee_0(%arg0, %0) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
                    return %1 : tensor<4xf32>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_register_shared_call_functions_distinguishes_callees_whose_session_constant_patterns_differ()
    -> Result<(), Error> {
        // Callees share a function only when they repeat their arrays in the same pattern, because a function has
        // one input for each distinct array.
        let client = cpu_client(1);
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let [first, second] = [1.0, 2.0].map(|value| RetainedArray::new(&f32_scalar(&session, &mesh, value)));
        let scalar_type = Type::Array(first.r#type().into_owned());
        let repeated = session_constant_callee(&scalar_type, &[&first, &first])?;
        let distinct = session_constant_callee(&scalar_type, &[&first, &second])?;
        let repeated_second = session_constant_callee(&scalar_type, &[&second, &second])?;
        let distinct_reversed = session_constant_callee(&scalar_type, &[&second, &first])?;
        assert_eq!(planned_function_count(&call_chain(&scalar_type, &[&repeated, &repeated_second])?)?, 1);
        assert_eq!(planned_function_count(&call_chain(&scalar_type, &[&distinct, &distinct_reversed])?)?, 1);
        assert_eq!(planned_function_count(&call_chain(&scalar_type, &[&repeated, &distinct])?)?, 0);
        Ok(())
    }

    #[test]
    fn test_register_shared_call_functions_distinguishes_callees_whose_calls_differ() -> Result<(), Error> {
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Auto)?])?;
        let device_mesh = DeviceMesh::new(mesh.clone(), vec![Device::new(0, 0), Device::new(1, 0)])?;
        let sharded = Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x"])])?;
        let replicated = Sharding::replicated(mesh.clone(), 1);
        let array_type = test_vector_type(4).with_sharding(replicated.clone())?;
        let inner = {
            let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
            let input = builder.add_input(array_type.clone().into());
            Arc::new(builder.build::<Vec<Constant>, Vec<Constant>>(
                vec![input],
                vec![Placeholder],
                vec![Placeholder],
            )?)
        };
        let outer = |call: &CallOperation<Type>| -> Result<Arc<FlatProgram<Session>>, Error> {
            let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
            let input = builder.add_input(array_type.clone().into());
            let region = builder.intern_callee(&inner, None)?;
            let output = builder.add_instruction(Operation::Call(call.clone()), vec![region], vec![input], None)?[0];
            Ok(Arc::new(builder.build(vec![output], vec![Placeholder], vec![Placeholder])?))
        };
        let program =
            |first: &CallOperation<Type>, second: &CallOperation<Type>| -> Result<FlatProgram<Session>, Error> {
                let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
                let input = builder.add_input(array_type.clone().into());
                let first = add_call(&mut builder, &outer(first)?, vec![input]);
                let second = add_call(&mut builder, &outer(second)?, vec![input]);
                Ok(builder.build(vec![first, second], vec![Placeholder], vec![Placeholder, Placeholder])?)
            };
        let base = CallOperation::<Type>::new(0);

        // Two structurally identical callees whose calls differ in any field of the call that lowering uses share no
        // function, so that each call lowers its own boundary. Only the shared innermost callee gets a function.
        // Lowering never reads the mesh of the called function, which only an application by a session reads.
        let derived = |shardings| CallOperation::<Type>::new(0).with_derived_input_shardings(shardings);
        let variants = [
            CallOperation::new(1),
            CallOperation::new(0).with_boundary(Some(&device_mesh), vec![Some(sharded.clone())], Vec::new()),
            CallOperation::new(0).with_boundary(Some(&device_mesh), Vec::new(), vec![Some(replicated.clone())]),
            CallOperation::new(0).with_boundary(Some(&device_mesh), Vec::new(), Vec::new()),
            CallOperation::new(0).with_kept_input_placements(),
            derived(vec![None]),
            derived(vec![Some(sharded)]),
        ];
        assert_eq!(planned_function_count(&program(&base, &base)?)?, 2);
        for variant in &variants {
            assert_eq!(planned_function_count(&program(&base, variant)?)?, 1, "{variant:?}");
        }

        // A call that a transform derives without a boundary for its input renders as a call of a compiled function,
        // which constrains its input to the replicated sharding of the declared type, but the two lower differently.
        let input_types = vec![array_type.clone()];
        let output_types = vec![array_type.clone(), array_type.clone()];
        let module = program(&base, &derived(vec![None]))?.to_rendered_mlir(
            "main",
            &LoweringOptions::new()
                .with_input_types(&input_types)
                .with_output_types(&output_types)
                .without_boundary_shardings(),
        )?;
        assert_eq!(
            module,
            indoc! {r#"
                module {
                  sdy.mesh @mesh = <["x"=2]>
                  func.func private @callee_0(%arg0: tensor<4xf32>) -> tensor<4xf32> {
                    return %arg0 : tensor<4xf32>
                  }
                  func.func @main(%arg0: tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>) {
                    %0 = sdy.sharding_constraint %arg0 <@mesh, [{}]> : tensor<4xf32>
                    %1 = sdy.sharding_constraint %0 <@mesh, [{}]> : tensor<4xf32>
                    %2 = call @callee_0(%1) : (tensor<4xf32>) -> tensor<4xf32>
                    %3 = sdy.sharding_constraint %arg0 <@mesh, [{}]> : tensor<4xf32>
                    %4 = call @callee_0(%3) : (tensor<4xf32>) -> tensor<4xf32>
                    return %2, %4 : tensor<4xf32>, tensor<4xf32>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_register_shared_call_functions_distinguishes_callees_whose_literals_differ() -> Result<(), Error> {
        // Callees whose constant or `fill_like` literals are NaNs that differ only in sign and payload render alike,
        // so only the bits of their literals keep them from sharing one function. Each callee is called twice, and
        // every call returns the bits of the NaN of its own callee.
        let [first, second] = [0x7fc00001u32, 0xffc00002].map(f32::from_bits);
        assert_eq!(literal_callee(first, false)?.to_string(), literal_callee(second, false)?.to_string());
        assert_eq!(literal_callee(first, true)?.to_string(), literal_callee(second, true)?.to_string());

        let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(ArrayType::scalar(DataType::F32).into());
        let mut outputs = Vec::new();
        for fills in [false, true] {
            for literal in [first, second] {
                let callee = literal_callee(literal, fills)?;
                outputs.push(add_call(&mut builder, &callee, vec![input]));
                outputs.push(add_call(&mut builder, &callee, vec![input]));
            }
        }
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(outputs, vec![Placeholder], vec![Placeholder; 8])?;

        assert_eq!(planned_function_count(&program)?, 4);

        let outputs = execute_f32_program(execution_client(), &program, vec![vec![0f32]], None)?;
        let bits = outputs.iter().flatten().map(|value| value.to_bits()).collect::<Vec<_>>();
        let [first_bits, second_bits] = [first.to_bits(), second.to_bits()];
        assert_eq!(
            bits,
            vec![first_bits, first_bits, second_bits, second_bits, first_bits, first_bits, second_bits, second_bits]
        );

        // Separately built callees whose literals have equal bits still share one function.
        let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(ArrayType::scalar(DataType::F32).into());
        let outputs = (0..2)
            .map(|_| Ok(add_call(&mut builder, &literal_callee(first, false)?, vec![input])))
            .collect::<Result<Vec<_>, Error>>()?;
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(outputs, vec![Placeholder], vec![Placeholder; 2])?;
        assert_eq!(planned_function_count(&program)?, 1);
        Ok(())
    }

    #[test]
    fn test_register_shared_call_functions_distinguishes_callees_whose_custom_calls_differ() -> Result<(), Error> {
        // A custom call renders a NaN attribute without its sign and payload, and it does not escape its target and
        // attribute names, so pure custom calls that differ only there render alike. Only the custom calls themselves
        // keep their callees from sharing one function, which would pass the attributes of one callee to the target of
        // the other.
        let vector_type = test_vector_type(4);
        let callee = |operation: CustomCallOperation| -> Result<Arc<FlatProgram<Session>>, Error> {
            let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
            let input = builder.add_input(vector_type.clone().into());
            let output = builder.add_instruction(operation, Vec::new(), vec![input], None)?[0];
            Ok(Arc::new(builder.build(vec![output], vec![Placeholder], vec![Placeholder])?))
        };
        let scaled = |bits: u32| {
            CustomCallOperation::new("test.scale", vec![vector_type.clone()])
                .with_attribute("scale", f32::from_bits(bits))
        };
        let pairs = [
            (scaled(0x7fc00001), scaled(0xffc00002)),
            (
                CustomCallOperation::new("test.a", vec![vector_type.clone()]).with_attribute("b", 1i64),
                CustomCallOperation::new("test.a, b=1", vec![vector_type.clone()]),
            ),
        ];
        for (first, second) in pairs {
            let (first, second) = (callee(first)?, callee(second)?);
            assert_eq!(first.to_string(), second.to_string());
            let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
            let input = builder.add_input(vector_type.clone().into());
            let mut outputs = Vec::new();
            for callee in [&first, &first, &second, &second] {
                outputs.push(add_call(&mut builder, callee, vec![input]));
            }
            let program =
                builder.build::<Vec<Constant>, Vec<Constant>>(outputs, vec![Placeholder], vec![Placeholder; 4])?;
            assert_eq!(planned_function_count(&program)?, 2);
        }
        Ok(())
    }

    #[test]
    fn test_register_shared_call_functions_excludes_dormant_regions() -> Result<(), Error> {
        // The explicit JVP region of a `composite` is not a computation that lowering emits, so its repeated callee
        // gets no function and adds no runtime requirement, while the repeated callee of the primal region does.
        let array_type = test_vector_type(4);
        let callee = |identifier| -> Result<Arc<FlatProgram<Session>>, Error> {
            let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
            let input = builder.add_input(array_type.clone().into());
            let operation = CustomCallOperation::new(identifier, vec![array_type.clone()])
                .with_runtime_requirements([RuntimeRequirement::builtin(identifier)])?;
            let output = builder.add_instruction(operation, Vec::new(), vec![input], None)?[0];
            Ok(Arc::new(builder.build(vec![output], vec![Placeholder], vec![Placeholder])?))
        };
        let active = callee("test.active")?;
        let dormant = callee("test.dormant")?;
        let primal = {
            let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
            let input = builder.add_input(array_type.clone().into());
            let first = add_call(&mut builder, &active, vec![input]);
            let second = add_call(&mut builder, &active, vec![input]);
            let output = builder.add_instruction(AddOperation::new(), Vec::new(), vec![first, second], None)?[0];
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])?
        };
        let jvp = {
            let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
            let input = builder.add_input(array_type.clone().into());
            let tangent = builder.add_input(array_type.clone().into());
            let first = add_call(&mut builder, &dormant, vec![tangent]);
            let second = add_call(&mut builder, &dormant, vec![tangent]);
            let output_tangent =
                builder.add_instruction(AddOperation::new(), Vec::new(), vec![first, second], None)?[0];
            builder.build::<Vec<Constant>, Vec<Constant>>(
                vec![input, output_tangent],
                vec![Placeholder; 2],
                vec![Placeholder; 2],
            )?
        };
        let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(array_type.clone().into());
        let primal_region = builder.import_region(primal.entry_region_ref());
        let jvp = builder.import_region(jvp.entry_region_ref());
        let output = builder.add_instruction(
            Operation::Composite(CompositeOperation::from_rule_regions(CompositeJvpRule::Explicit, false)),
            vec![primal_region, jvp],
            vec![input],
            None,
        )?[0];
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])?;
        let lowered = program.to_mlir("main", &LoweringOptions::new())?;

        let (stable_hlo, _, runtime_requirements) = lowered.into_parts();
        assert_eq!(runtime_requirements.as_ref(), &[RuntimeRequirement::builtin("test.active")]);
        assert_eq!(
            stable_hlo,
            indoc! {r#"
                module {
                  func.func private @callee_0(%arg0: tensor<4xf32>) -> tensor<4xf32> {
                    %0 = stablehlo.custom_call @test.active(%arg0) {api_version = 4 : i32, backend_config = {}, operand_layouts = [dense<0> : tensor<1xindex>], result_layouts = [dense<0> : tensor<1xindex>]} : (tensor<4xf32>) -> tensor<4xf32>
                    return %0 : tensor<4xf32>
                  }
                  func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
                    %0 = call @callee_0(%arg0) : (tensor<4xf32>) -> tensor<4xf32>
                    %1 = call @callee_0(%arg0) : (tensor<4xf32>) -> tensor<4xf32>
                    %2 = stablehlo.add %0, %1 : tensor<4xf32>
                    return %2 : tensor<4xf32>
                  }
                }
            "#},
        );

        // Backend replacement also makes a source region dormant, so `register_shared_call_functions` must not register
        // its callees.
        let named = NamedComposite::new(
            CompositeKey::new("ryft.tests.xla_named_square", 1),
            |types: &[Type]| Ok(types.to_vec()),
            |inputs| Ok(vec![inputs[0].clone() + inputs[0].clone()]),
        );
        let rules: CustomRuleRegistration<Constant, Operation> =
            CustomRuleRegistration::new(CustomRuleDefinition::new("replaced").with_named_composite(named));
        let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(array_type.clone().into());
        let body = builder.import_region(primal.entry_region_ref());
        let output = builder.add_instruction(
            Operation::Composite(CompositeOperation::new(rules.reference())),
            vec![body],
            vec![input],
            None,
        )?[0];
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])?;
        let options =
            LoweringOptions::new().with_target_platform(Some("cuda")).with_lowering_rules(test_lowering_rules());
        let lowered = program.to_mlir("main", &options)?;

        let (stable_hlo, _, runtime_requirements) = lowered.into_parts();
        assert!(runtime_requirements.is_empty());
        assert_eq!(
            stable_hlo,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
                    %0 = stablehlo.multiply %arg0, %arg0 : tensor<4xf32>
                    return %0 : tensor<4xf32>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_register_shared_call_functions_skips_shard_map_bodies() -> Result<(), Error> {
        // `register_shared_call_functions` skips `shard_map` bodies, whose `call`s lower with shard-local types, so a
        // callee that occurs twice inside one never gets a shared function and both occurrences inline into the
        // `sdy.manual_computation` region.
        let vector_type = test_vector_type(4);
        let callee = add_self_callee(vector_type.clone())?;
        let body_program = {
            let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
            let input = builder.add_input(vector_type.clone().into());
            let first = add_call(&mut builder, &callee, vec![input]);
            let second = add_call(&mut builder, &callee, vec![input]);
            let output = builder.add_instruction(AddOperation::new(), Vec::new(), vec![first, second], None)?[0];
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])?
        };
        let module = lower_replicated_shard_map_body(body_program, 1)?;

        assert_eq!(
            module,
            indoc! {r#"
                module {
                  sdy.mesh @mesh = <["x"=1]>
                  func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
                    %0 = sdy.manual_computation(%arg0) in_shardings=[<@mesh, [{}], replicated={"x"}>] out_shardings=[<@mesh, [{}], replicated={"x"}>] manual_axes={"x"} (%arg1: tensor<4xf32>) {
                      %1 = stablehlo.add %arg1, %arg1 : tensor<4xf32>
                      %2 = stablehlo.add %arg1, %arg1 : tensor<4xf32>
                      %3 = stablehlo.add %1, %2 : tensor<4xf32>
                      sdy.return %3 : tensor<4xf32>
                    } : (tensor<4xf32>) -> tensor<4xf32>
                    return %0 : tensor<4xf32>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_register_shared_call_functions_inlines_effectful_callees() -> Result<(), Error> {
        // A repeated `call` callee that prints is excluded from function deduplication and inlines at every
        // call site, so both inlined prints chain onto the caller's ordered I/O token in program order, which a shared
        // token-free `func.func` could not preserve.
        let array_type = test_vector_type(4);
        let mut callee_builder = ProgramBuilder::new();
        let callee_input = callee_builder.add_input(array_type.clone());
        let printed = callee_builder.add_instruction(
            PrintOperation::<ArrayType>::new("callee"),
            Vec::new(),
            vec![callee_input],
            None,
        )?[0];
        let callee_output =
            callee_builder.add_instruction(AddOperation::new(), Vec::new(), vec![printed, printed], None)?[0];
        let callee = Arc::new(unproject_plain_program(callee_builder.build(
            vec![callee_output],
            vec![Placeholder],
            vec![Placeholder],
        )?));
        let module = lower_call_sum_module(vec![callee.clone(), callee])?;

        assert_eq!(
            module,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
                    %0 = stablehlo.after_all  : !stablehlo.token
                    %1 = stablehlo.custom_call @ryft.print(%arg0, %0) {api_version = 4 : i32, backend_config = {label = "callee"}, has_side_effect = true, operand_layouts = [dense<0> : tensor<1xindex>, dense<> : tensor<0xindex>], result_layouts = [dense<> : tensor<0xindex>]} : (tensor<4xf32>, !stablehlo.token) -> !stablehlo.token
                    %2 = stablehlo.add %arg0, %arg0 : tensor<4xf32>
                    %3 = stablehlo.custom_call @ryft.print(%arg0, %1) {api_version = 4 : i32, backend_config = {label = "callee"}, has_side_effect = true, operand_layouts = [dense<0> : tensor<1xindex>, dense<> : tensor<0xindex>], result_layouts = [dense<> : tensor<0xindex>]} : (tensor<4xf32>, !stablehlo.token) -> !stablehlo.token
                    %4 = stablehlo.add %arg0, %arg0 : tensor<4xf32>
                    %5 = stablehlo.add %2, %4 : tensor<4xf32>
                    return %5 : tensor<4xf32>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_register_shared_call_functions_inlines_callees_with_synthesized_guards() -> Result<(), Error> {
        // The repeated callee is pure in the source program, but its inner conditional's mixed entry (a symbolic
        // `dimension<m>` and an exact `f64[2]` entering `[dimension<n>, f64[n]]`) gains an entry guard during lowering.
        // A shared token-free function could not order that guard, so the callee inlines at both call sites, and the
        // print after them consumes a token that the guards produce.
        let n = DimensionType::new("n", DimensionBounds::positive(Some(8))?);
        let m = DimensionType::new("m", DimensionBounds::positive(Some(8))?);
        let array_type = ArrayType::new_static(DataType::F64, [2]);
        let branch = || -> Result<FlatProgram<Session>, Error> {
            let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
            builder.add_input(n.clone().into());
            let array =
                builder.add_input(ArrayType::new(DataType::F64, Shape::new(vec![n.simplified_dimension()])).into());
            Ok(builder.build(vec![array], vec![Placeholder; 2], vec![Placeholder])?)
        };
        let callee = {
            let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
            let true_region = builder.import_region(branch()?.entry_region_ref());
            let false_region = builder.import_region(branch()?.entry_region_ref());
            let predicate = builder.add_input(ArrayType::scalar(DataType::Boolean).into());
            let dimension = builder.add_input(m.clone().into());
            let array = builder.add_input(array_type.clone().into());
            let selected = builder.add_instruction(
                Operation::Condition(ConditionOperation::new()),
                vec![true_region, false_region],
                vec![predicate, dimension, array],
                None,
            )?[0];
            Arc::new(builder.build::<Vec<Constant>, Vec<Constant>>(
                vec![selected],
                vec![Placeholder; 3],
                vec![Placeholder],
            )?)
        };

        assert!(callee.effects().classes().is_empty());

        let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
        let predicate = builder.add_input(ArrayType::scalar(DataType::Boolean).into());
        let dimension = builder.add_input(m.clone().into());
        let array = builder.add_input(array_type.clone().into());
        add_call(&mut builder, &callee, vec![predicate, dimension, array]);
        let selected = add_call(&mut builder, &callee, vec![predicate, dimension, array]);
        let printed =
            builder.add_instruction(PrintOperation::<ArrayType>::new("after"), Vec::new(), vec![selected], None)?[0];
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![printed], vec![Placeholder; 3], vec![Placeholder])?;

        let module = program.to_rendered_mlir(
            "main",
            &LoweringOptions::new()
                .without_pruning()
                .with_input_types(&[
                    ArrayType::scalar(DataType::Boolean),
                    ArrayType::scalar(DataType::I64),
                    array_type.clone(),
                ])
                .with_output_types(&[array_type]),
        )?;
        assert_eq!(
            module,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<i1>, %arg1: tensor<i64>, %arg2: tensor<2xf64>) -> tensor<2xf64> {
                    %c = stablehlo.constant dense<2> : tensor<i32>
                    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f64>
                    %0 = stablehlo.pad %arg2, %cst, low = [0], high = [5], interior = [0] : (tensor<2xf64>, tensor<f64>) -> tensor<7xf64>
                    %1 = stablehlo.set_dimension_size %0, %c, dim = 0 : (tensor<7xf64>, tensor<i32>) -> tensor<?xf64, #stablehlo.bounds<7>>
                    %c_0 = stablehlo.constant dense<2> : tensor<i64>
                    %2 = stablehlo.compare EQ, %c_0, %arg1, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
                    %3 = stablehlo.after_all  : !stablehlo.token
                    %4 = stablehlo.custom_call @ryft.assert(%2, %arg1, %c_0, %3) {api_version = 4 : i32, backend_config = {kind = "generic", label_0 = "expected", label_1 = "actual", label_count = 2 : i64, message = "input dimension `n` must have one extent at the entry of `condition`"}, has_side_effect = true} : (tensor<i1>, tensor<i64>, tensor<i64>, !stablehlo.token) -> !stablehlo.token
                    %5 = "stablehlo.if"(%arg0) ({
                      %c_4 = stablehlo.constant dense<7> : tensor<i32>
                      %13 = stablehlo.set_dimension_size %1, %c_4, dim = 0 : (tensor<?xf64, #stablehlo.bounds<7>>, tensor<i32>) -> tensor<7xf64>
                      %14 = stablehlo.slice %13 [0:2] : (tensor<7xf64>) -> tensor<2xf64>
                      stablehlo.return %14 : tensor<2xf64>
                    }, {
                      %c_4 = stablehlo.constant dense<7> : tensor<i32>
                      %13 = stablehlo.set_dimension_size %1, %c_4, dim = 0 : (tensor<?xf64, #stablehlo.bounds<7>>, tensor<i32>) -> tensor<7xf64>
                      %14 = stablehlo.slice %13 [0:2] : (tensor<7xf64>) -> tensor<2xf64>
                      stablehlo.return %14 : tensor<2xf64>
                    }) : (tensor<i1>) -> tensor<2xf64>
                    %c_1 = stablehlo.constant dense<2> : tensor<i32>
                    %cst_2 = stablehlo.constant dense<0.000000e+00> : tensor<f64>
                    %6 = stablehlo.pad %arg2, %cst_2, low = [0], high = [5], interior = [0] : (tensor<2xf64>, tensor<f64>) -> tensor<7xf64>
                    %7 = stablehlo.set_dimension_size %6, %c_1, dim = 0 : (tensor<7xf64>, tensor<i32>) -> tensor<?xf64, #stablehlo.bounds<7>>
                    %c_3 = stablehlo.constant dense<2> : tensor<i64>
                    %8 = stablehlo.compare EQ, %c_3, %arg1, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
                    %9 = stablehlo.custom_call @ryft.assert(%8, %arg1, %c_3, %4) {api_version = 4 : i32, backend_config = {kind = "generic", label_0 = "expected", label_1 = "actual", label_count = 2 : i64, message = "input dimension `n` must have one extent at the entry of `condition`"}, has_side_effect = true} : (tensor<i1>, tensor<i64>, tensor<i64>, !stablehlo.token) -> !stablehlo.token
                    %10 = stablehlo.after_all %4, %9 : !stablehlo.token
                    %11 = "stablehlo.if"(%arg0) ({
                      %c_4 = stablehlo.constant dense<7> : tensor<i32>
                      %13 = stablehlo.set_dimension_size %7, %c_4, dim = 0 : (tensor<?xf64, #stablehlo.bounds<7>>, tensor<i32>) -> tensor<7xf64>
                      %14 = stablehlo.slice %13 [0:2] : (tensor<7xf64>) -> tensor<2xf64>
                      stablehlo.return %14 : tensor<2xf64>
                    }, {
                      %c_4 = stablehlo.constant dense<7> : tensor<i32>
                      %13 = stablehlo.set_dimension_size %7, %c_4, dim = 0 : (tensor<?xf64, #stablehlo.bounds<7>>, tensor<i32>) -> tensor<7xf64>
                      %14 = stablehlo.slice %13 [0:2] : (tensor<7xf64>) -> tensor<2xf64>
                      stablehlo.return %14 : tensor<2xf64>
                    }) : (tensor<i1>) -> tensor<2xf64>
                    %12 = stablehlo.custom_call @ryft.print(%11, %10) {api_version = 4 : i32, backend_config = {label = "after"}, has_side_effect = true, operand_layouts = [dense<0> : tensor<1xindex>, dense<> : tensor<0xindex>], result_layouts = [dense<> : tensor<0xindex>]} : (tensor<2xf64>, !stablehlo.token) -> !stablehlo.token
                    return %11 : tensor<2xf64>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_register_shared_call_functions_inlines_callees_with_extent_validations() -> Result<(), Error> {
        // The repeated callee is pure in the source program, but its `zero[n, n]` constructor consumes a symbolic
        // `dimension<n>` and an exact `dimension<2>`, so type inference refines it to `f64[2, 2]` and lowering
        // validates that `n = 2` at runtime. A shared token-free function could not order those validations, so the
        // callee inlines at both call sites, and the explicit assertion after them continues their assertion chain.
        let n = DimensionType::new("n", DimensionBounds::positive(Some(8))?);
        let callee = {
            let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
            let symbolic = builder.add_input(n.clone().into());
            let exact = builder.add_input(DimensionType::from(CoreDimension::Static(2)).into());
            let zero = builder.add_instruction(
                Operation::Zero(ZeroOperation::new(ArrayType::new(
                    DataType::F64,
                    Shape::new(vec![n.simplified_dimension(), n.simplified_dimension()]),
                ))),
                Vec::new(),
                vec![symbolic, exact],
                None,
            )?[0];
            Arc::new(builder.build::<Vec<Constant>, Vec<Constant>>(
                vec![zero],
                vec![Placeholder; 2],
                vec![Placeholder],
            )?)
        };

        assert!(callee.effects().classes().is_empty());

        let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
        let symbolic = builder.add_input(n.clone().into());
        let exact = builder.add_input(DimensionType::from(CoreDimension::Static(2)).into());
        let predicate = builder.add_input(ArrayType::scalar(DataType::Boolean).into());
        add_call(&mut builder, &callee, vec![symbolic, exact]);
        let zero = add_call(&mut builder, &callee, vec![symbolic, exact]);
        builder.add_instruction(
            AssertOperation::<ArrayType>::new("required predicate"),
            Vec::new(),
            vec![predicate],
            None,
        )?;
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![zero], vec![Placeholder; 3], vec![Placeholder])?;

        let output_type = ArrayType::new_static(DataType::F64, [2, 2]);
        let module = program.to_rendered_mlir(
            "main",
            &LoweringOptions::new()
                .without_pruning()
                .with_input_types(&[
                    ArrayType::scalar(DataType::I64),
                    ArrayType::scalar(DataType::I64),
                    ArrayType::scalar(DataType::Boolean),
                ])
                .with_output_types(&[output_type]),
        )?;
        assert_eq!(
            module,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<i64>, %arg1: tensor<i64>, %arg2: tensor<i1>) -> tensor<2x2xf64> {
                    %c = stablehlo.constant dense<2> : tensor<i64>
                    %0 = stablehlo.compare EQ, %arg0, %c, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
                    %1 = stablehlo.after_all  : !stablehlo.token
                    %2 = stablehlo.custom_call @ryft.assert(%0, %arg0, %1) {api_version = 4 : i32, backend_config = {kind = "generic", label_0 = "n", label_count = 1 : i64, message = "input dimension `n` expected 2"}, has_side_effect = true} : (tensor<i1>, tensor<i64>, !stablehlo.token) -> !stablehlo.token
                    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f64>
                    %3 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f64>) -> tensor<2x2xf64>
                    %c_0 = stablehlo.constant dense<2> : tensor<i64>
                    %4 = stablehlo.compare EQ, %arg0, %c_0, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
                    %5 = stablehlo.custom_call @ryft.assert(%4, %arg0, %2) {api_version = 4 : i32, backend_config = {kind = "generic", label_0 = "n", label_count = 1 : i64, message = "input dimension `n` expected 2"}, has_side_effect = true} : (tensor<i1>, tensor<i64>, !stablehlo.token) -> !stablehlo.token
                    %cst_1 = stablehlo.constant dense<0.000000e+00> : tensor<f64>
                    %6 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f64>) -> tensor<2x2xf64>
                    %7 = stablehlo.custom_call @ryft.assert(%arg2, %5) {api_version = 4 : i32, backend_config = {kind = "generic", label_count = 0 : i64, message = "required predicate"}, has_side_effect = true} : (tensor<i1>, !stablehlo.token) -> !stablehlo.token
                    return %6 : tensor<2x2xf64>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_lower_shared_call() -> Result<(), Error> {
        let client = cpu_client(1);
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let [first, second] = [1.0, 2.0].map(|value| RetainedArray::new(&f32_scalar(&session, &mesh, value)));
        let scalar_type = Type::Array(first.r#type().into_owned());
        let options = LoweringOptions::new().without_pruning().without_boundary_shardings();

        // Structurally identical callees that read different arrays share one function, which receives the array of
        // each call as its last input. The entry function receives both arrays as hidden inputs and passes them on.
        let first_callee = session_constant_callee(&scalar_type, &[&first])?;
        let second_callee = session_constant_callee(&scalar_type, &[&second])?;
        let program = call_chain(&scalar_type, &[&first_callee, &second_callee])?;
        assert_eq!(
            program.to_rendered_mlir("main", &options)?,
            indoc! {r#"
                module {
                  func.func private @callee_0(%arg0: tensor<f32>, %arg1: tensor<f32>) -> tensor<f32> {
                    %0 = stablehlo.add %arg0, %arg1 : tensor<f32>
                    return %0 : tensor<f32>
                  }
                  func.func @main(%arg0: tensor<f32>, %arg1: tensor<f32>, %arg2: tensor<f32>) -> tensor<f32> {
                    %0 = call @callee_0(%arg2, %arg1) : (tensor<f32>, tensor<f32>) -> tensor<f32>
                    %1 = call @callee_0(%0, %arg0) : (tensor<f32>, tensor<f32>) -> tensor<f32>
                    return %1 : tensor<f32>
                  }
                }
            "#},
        );

        // A shared function receives the arrays that the functions which it calls read, and passes them on.
        let inner = session_constant_callee(&scalar_type, &[&first])?;
        let outer = Arc::new(call_chain(&scalar_type, &[&inner, &inner])?);
        assert_eq!(
            call_chain(&scalar_type, &[&outer, &outer])?.to_rendered_mlir("main", &options)?,
            indoc! {r#"
                module {
                  func.func private @callee_0(%arg0: tensor<f32>, %arg1: tensor<f32>) -> tensor<f32> {
                    %0 = stablehlo.add %arg0, %arg1 : tensor<f32>
                    return %0 : tensor<f32>
                  }
                  func.func private @callee_1(%arg0: tensor<f32>, %arg1: tensor<f32>) -> tensor<f32> {
                    %0 = call @callee_0(%arg0, %arg1) : (tensor<f32>, tensor<f32>) -> tensor<f32>
                    %1 = call @callee_0(%0, %arg1) : (tensor<f32>, tensor<f32>) -> tensor<f32>
                    return %1 : tensor<f32>
                  }
                  func.func @main(%arg0: tensor<f32>, %arg1: tensor<f32>) -> tensor<f32> {
                    %0 = call @callee_1(%arg1, %arg0) : (tensor<f32>, tensor<f32>) -> tensor<f32>
                    %1 = call @callee_1(%0, %arg0) : (tensor<f32>, tensor<f32>) -> tensor<f32>
                    return %1 : tensor<f32>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_read_array() -> Result<(), Error> {
        // An eager application reads every array input except a capture that its callee never reads, and never reads
        // an input that is not an array.
        let session = Session::builder().client(cpu_client(1)).build()?;
        let scalar_type = ArrayType::scalar(DataType::F32);
        let array = Value::Array(Array::from_host_buffer(&session, scalar_type, None, None, 1f32.to_ne_bytes())?);
        let dimension = Value::Dimension(Dimension::new(DimensionValue::constant(1)?, session.clone()));
        let unread = [false, true];
        assert!(read_array(None, 0, &array).is_some());
        assert!(read_array(Some(&unread), 0, &array).is_some());
        assert!(read_array(Some(&unread), 1, &array).is_none());
        assert!(read_array(Some(&unread), 2, &array).is_some());
        assert!(read_array(None, 0, &dimension).is_none());
        Ok(())
    }

    #[test]
    fn test_exported_call_operation() -> Result<(), Error> {
        let (session, mesh, exported) = exported_sine(1)?;
        let operation = ExportedCallOperation::new(Arc::new(exported.clone()))?;
        let digest = exported.record_digest()?;
        assert_eq!(operation.name(), EXPORTED_CALL_OPERATION_NAME);
        assert_eq!(operation.function().platforms(), ["cpu".to_string()]);
        assert_eq!(
            operation.to_string(),
            format!("exported_call [platforms=[cpu], digest={}]", hex::encode(&digest[..8])),
        );

        // Calls are equal and hash equally when their exported functions have equal records, including after another
        // serialization round trip, and calls of different functions differ.
        let same = ExportedCallOperation::new(Arc::new(ExportedFunction::deserialize(&exported.serialize()?)?))?;
        let other = StagedFunction::<ArrayType, ArrayType>::stage(
            |_, _, input| Ok(input.clone() + input),
            Vec::new(),
            ArrayType::new_static(DataType::F32, [4]),
            CompilationOptions::new(mesh),
        )?;
        let other =
            ExportedCallOperation::new(Arc::new(session.export_staged_function(&other, &ExportOptions::new())?))?;
        assert_eq!(operation, operation.clone());
        assert_eq!(operation, same);
        assert_ne!(operation, other);
        let operations = HashMap::from([(operation, "sine"), (other.clone(), "double")]);
        assert_eq!(operations.get(&same), Some(&"sine"));
        assert_eq!(operations.get(&other), Some(&"double"));
        Ok(())
    }

    #[test]
    fn test_exported_call_operation_type_inference() -> Result<(), Error> {
        let (_, _, exported) = exported_sine(1)?;
        let operation = ExportedCallOperation::new(Arc::new(exported))?;
        let vector_type = ArrayType::new_static(DataType::F32, [4]);
        assert_eq!(
            operation.infer_output_types(&[Type::from(vector_type.clone())], &[]),
            Ok(vec![Type::from(vector_type.clone())]),
        );
        assert_eq!(
            operation.infer_output_types(&[], &[]),
            Err(TypeError::invalid(format!("`{EXPORTED_CALL_OPERATION_NAME}` takes 1 input(s), but it received 0"))),
        );
        assert_eq!(
            operation.infer_output_types(
                &[Type::from(vector_type.clone())],
                &[RegionInterface::new(Vec::new(), Vec::new(), EffectClasses::NONE)],
            ),
            Err(TypeError::invalid("expected 0 regions but got 1")),
        );

        // An input must have the data type and the static shape of the exported input, so a dynamic input does not
        // match even when its bound is the exported extent.
        let other_type = ArrayType::new_static(DataType::F64, [4]);
        assert_eq!(
            operation.infer_output_types(&[Type::from(other_type.clone())], &[]),
            Err(TypeError::invalid(format!(
                "input 0 of `{EXPORTED_CALL_OPERATION_NAME}` has the type `{other_type}`, but the exported function \
                 takes `{vector_type}`",
            ))),
        );
        let extent = DimensionVariable::new("extent", DimensionBounds::new(1, Some(4))?);
        let dynamic_type = ArrayType::new(DataType::F32, Shape::new(vec![CoreDimension::Dynamic(extent)]));
        assert_eq!(
            operation.infer_output_types(&[Type::from(dynamic_type.clone())], &[]),
            Err(TypeError::invalid(format!(
                "input 0 of `{EXPORTED_CALL_OPERATION_NAME}` has the type `{dynamic_type}`, but the exported function \
                 takes `{vector_type}`",
            ))),
        );

        // An input of a bounded dynamic exported input type can have an extent within its bounds, which the outputs
        // that share its dimension then have, or a dimension whose bounds are within its bounds, which these outputs
        // then forward.
        let (session, mesh, _, exported) = exported_bounded_dynamic_double()?;
        let operation = ExportedCallOperation::new(Arc::new(exported.clone()))?;
        let matrix_type = |dimension: CoreDimension| {
            ArrayType::new(DataType::F32, Shape::new(vec![CoreDimension::Static(2), dimension]))
        };
        let static_type = matrix_type(CoreDimension::Static(3));
        assert_eq!(
            operation.infer_output_types(&[Type::from(static_type.clone())], &[]),
            Ok(vec![Type::from(static_type)]),
        );
        let narrow_type =
            matrix_type(CoreDimension::Dynamic(DimensionVariable::new("m", DimensionBounds::new(1, Some(6))?)));
        assert_eq!(
            operation.infer_output_types(&[Type::from(narrow_type.clone())], &[]),
            Ok(vec![Type::from(narrow_type)]),
        );
        for input_type in [
            matrix_type(CoreDimension::Dynamic(DimensionVariable::new("w", DimensionBounds::new(1, Some(9))?))),
            matrix_type(CoreDimension::Static(8)),
        ] {
            assert_eq!(
                operation.infer_output_types(&[Type::from(input_type.clone())], &[]),
                Err(TypeError::invalid(format!(
                    "input 0 of `{EXPORTED_CALL_OPERATION_NAME}` has the type `{input_type}`, but the exported \
                     function takes `{}`",
                    exported.input_types()[0],
                ))),
            );
        }

        // Inputs that share a dimension of the exported input types must instantiate it consistently.
        let extent = DimensionVariable::new("n", DimensionBounds::new(1, Some(8))?);
        let vector_type = ArrayType::new(DataType::F32, Shape::new(vec![CoreDimension::Dynamic(extent)]));
        let sum = StagedFunction::<(ArrayType, ArrayType), ArrayType>::stage(
            |_, _, (left, right)| Ok(left + right),
            Vec::new(),
            (vector_type.clone(), vector_type),
            CompilationOptions::new(mesh.clone()),
        )?;
        let operation =
            ExportedCallOperation::new(Arc::new(session.export_staged_function(&sum, &ExportOptions::new())?))?;
        let bounds = DimensionBounds::new(1, Some(8))?;
        let vector_type = |name: &str| {
            let dimension = CoreDimension::Dynamic(DimensionVariable::new(name, bounds));
            Type::from(ArrayType::new(DataType::F32, Shape::new(vec![dimension])))
        };
        assert_eq!(
            operation.infer_output_types(&[vector_type("p"), vector_type("q")], &[]),
            Err(TypeError::invalid("type identity `n` is renamed to both `p` and `q`")),
        );

        // The dimensions that the exported function defines in its outputs receive fresh identities, which differ
        // between calls, stay the same for repeated inference of one call, and which renaming renames.
        let concatenation = StagedFunction::<ArrayType, ArrayType>::stage(
            |_, _, input| {
                let input = input.into_value();
                Ok(Concatenate::concatenate([&input, &input], 1)?.into_projected()?)
            },
            Vec::new(),
            exported.input_types()[0].clone(),
            CompilationOptions::new(mesh.clone()),
        )?;
        let concatenation = Arc::new(session.export_staged_function(&concatenation, &ExportOptions::new())?);
        let output_type = concatenation.output_types()[0].clone();
        let first = ExportedCallOperation::new(concatenation.clone())?;
        let second = ExportedCallOperation::new(concatenation.clone())?;
        let input_types = [Type::from(concatenation.input_types()[0].clone())];
        let first_types = first.infer_output_types(&input_types, &[])?;
        let second_types = second.infer_output_types(&input_types, &[])?;
        assert_ne!(first, second);
        assert_ne!(first_types, second_types);
        assert_ne!(first_types, vec![Type::from(output_type.clone())]);
        assert_eq!(first.infer_output_types(&input_types, &[])?, first_types);
        let defined = first.defined_type_identities();
        assert_eq!(defined.len(), 1);
        let mut renaming = TypeIdentityRenaming::new();
        let renamed = renaming.insert_fresh(defined[0].clone(), &defined)?;
        let renamed_operation = first.rename_type_identities(&renaming)?;
        assert_eq!(renamed_operation.defined_type_identities().as_ref(), [renamed]);
        assert_eq!(
            renamed_operation.infer_output_types(&input_types, &[])?,
            first_types
                .iter()
                .map(|r#type| r#type.rename_identities(&renaming))
                .collect::<Result<Vec<_>, _>>()?,
        );
        Ok(())
    }

    #[test]
    fn test_exported_call_operation_type_inference_in_manual_regions() -> Result<(), Error> {
        // Inside a manual region, the output of a call computed from an input that varies along a manual axis varies
        // along it too, over the mesh of the input.
        let (_, mesh, exported) = exported_sine(4)?;
        let operation = ExportedCallOperation::new(Arc::new(exported.clone()))?;
        let manual_mesh = LogicalMesh::new(vec![MeshAxis::new("x", 4, MeshAxisType::Manual)?])?;
        let varying_type = ArrayType::new_static(DataType::F32, [4])
            .with_sharding(Sharding::replicated(manual_mesh.clone(), 1).with_varying_manual_axes(["x"])?)?;
        assert_eq!(
            operation.infer_output_types(&[Type::from(varying_type.clone())], &[]),
            Ok(vec![Type::from(varying_type)]),
        );

        // A checked `shard_map` therefore rejects an output that it declares replicated.
        let manual_sharding = Sharding::new(manual_mesh.clone(), vec![ShardingDimension::sharded(["x"])])?;
        let caller = StagedFunction::<ArrayType, ArrayType>::stage(
            |_, _, input| {
                Ok(shard_map(
                    |local_input| Ok(exported.call(vec![local_input])?.remove(0)),
                    input,
                    manual_mesh.clone(),
                    manual_sharding.clone(),
                    Sharding::replicated(manual_mesh.clone(), 1),
                    ShardMapOptions::new(),
                )
                .map_err(ProgramError::from)?)
            },
            Vec::new(),
            ArrayType::new_static(DataType::F32, [16]),
            CompilationOptions::new(mesh),
        );
        assert_eq!(
            caller.map(|_| ()),
            Err(Error::from(ProgramError::from(ShardMapError::OutputVaryingAlongUntiledManualAxis {
                output_index: 0,
                axis_name: "x".to_string(),
            }))),
        );
        Ok(())
    }

    #[test]
    fn test_exported_call_operation_effects() -> Result<(), Error> {
        // The effects of a call are those that its exported function records. Ordered I/O is ordered per device when
        // every ordered I/O effect of the function is.
        let client = cpu_client(1);
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let effects =
            |function: fn(ArrayCompilationTracer) -> Result<ArrayCompilationTracer, Error>| -> Result<Effects, Error> {
                let staged = StagedFunction::<ArrayType, ArrayType>::stage(
                    |_, _, input| function(input),
                    Vec::new(),
                    ArrayType::scalar(DataType::F32),
                    CompilationOptions::new(mesh.clone()),
                )?;
                let exported = session.export_staged_function(&staged, &ExportOptions::new())?;
                Ok(ExportedCallOperation::new(Arc::new(exported))?.effects().into_owned())
            };
        assert_eq!(effects(|input| Ok(input.sin()?))?, Effects::explicit(EffectClasses::NONE));
        assert_eq!(
            effects(|input| Ok(input.print("input")?))?,
            Effects::explicit(EffectClasses::single(EffectClass::OrderedIo)),
        );
        assert_eq!(
            effects(|input| Ok(input.print_with_effect_class("input", EffectClass::DeviceOrderedIo)?))?,
            Effects::explicit(EffectClasses::single(EffectClass::DeviceOrderedIo)),
        );
        assert_eq!(
            effects(|input| Ok(input.print("a")?.print_with_effect_class("b", EffectClass::DeviceOrderedIo)?))?,
            Effects::explicit(EffectClasses::single(EffectClass::OrderedIo)),
        );
        assert_eq!(
            effects(|input| Ok(input.print_with_effect_class("input", EffectClass::UnorderedIo)?))?,
            Effects::explicit(EffectClasses::single(EffectClass::UnorderedIo)),
        );
        assert_eq!(
            effects(|input| {
                input.equal(&input)?.assert("the input must be a number", &[])?;
                Ok(input)
            })?,
            Effects::explicit(EffectClasses::single(EffectClass::OrderedAssertion)),
        );
        assert_eq!(
            effects(|input| {
                input.equal(&input)?.assert("the input must be a number", &[])?;
                Ok(input.print("input")?)
            })?,
            Effects::explicit(
                EffectClasses::single(EffectClass::OrderedIo)
                    .union(EffectClasses::single(EffectClass::OrderedAssertion)),
            ),
        );
        Ok(())
    }

    #[test]
    fn test_exported_call_operation_interpretation() -> Result<(), Error> {
        // The interpretation rule hands the call to the bind channel of its driver, so a call that is interpreted
        // directly computes what a call that the session binds computes.
        let (session, mesh, exported) = exported_sine(1)?;
        let operation = ExportedCallOperation::new(Arc::new(exported.clone()))?;
        let input = f32_vector(&session, &mesh, &[0.0, 0.5, 1.0, 2.0]);
        let inputs = [Value::Array(input.clone())];
        let regions = AttachedRegions::Empty;
        let interpreted = operation.interpret(&session, &EagerInterpretationDriver::new(&regions), &inputs)?;
        let [Value::Array(interpreted)] = interpreted.as_slice() else { panic!("expected one array") };
        let bound = exported.call(vec![input])?;
        assert_eq!(bound.len(), 1);
        assert_eq!(interpreted.r#type(), bound[0].r#type());
        assert_eq!(interpreted.copy_to_host()?.elements::<f32>()?, bound[0].copy_to_host()?.elements::<f32>()?);

        // A driver without an active context has nothing to bind the call through.
        assert_eq!(
            operation.interpret(&session, &EmptyRegionDriver, &inputs),
            Err(ProgramError::UnsupportedOperation {
                message: format!(
                    "cannot bind `{EXPORTED_CALL_OPERATION_NAME}` through an empty region driver, which has no active \
                     interpretation context",
                ),
            }),
        );
        Ok(())
    }

    #[test]
    fn test_exported_call_operation_partial_evaluation() -> Result<(), Error> {
        // Reverse mode differentiation partially evaluates the function with known primal inputs, which here include
        // every input of the call, and the gradient of `sum(sin(stop_gradient(x)) * x)` is `sin(x)`.
        let (session, mesh, exported) = exported_sine(1)?;
        let caller = StagedFunction::<ArrayType, ArrayType>::stage(
            |_, _, input| {
                let sine = exported.call(vec![input.stop_gradient()?])?.remove(0);
                Ok((sine * input).reduce(&[0], ReductionKind::Sum)?)
            },
            Vec::new(),
            ArrayType::new_static(DataType::F32, [4]),
            CompilationOptions::new(mesh.clone()),
        )?;
        let input = f32_vector(&session, &mesh, &[0.0, 0.5, 1.0, 2.0]);
        let gradient = session
            .compile_staged_function(caller)?
            .gradient(&session)?
            .executable()
            .execute(&session, input.clone())?;
        let sine = exported.call(vec![input])?.remove(0);
        assert_eq!(gradient.copy_to_host()?.elements::<f32>()?, sine.copy_to_host()?.elements::<f32>()?);
        Ok(())
    }

    #[test]
    fn test_exported_call_operation_batching() -> Result<(), Error> {
        // A call whose inputs are all replicated is bound unchanged and its outputs are replicated, so each batch item
        // receives the output of the one call.
        let (session, mesh, exported) = exported_sine(1)?;
        let rows = Array::from_host_buffer(
            &session,
            ArrayType::new_static(DataType::F32, [3, 4]),
            mesh.clone(),
            None,
            values_to_bytes::<f32>(&[0.0; 12]),
        )?;
        let vector = f32_vector(&session, &mesh, &[0.0, 0.5, 1.0, 2.0]);
        let output = batch(
            |(_, vector)| {
                Ok(exported.call(vec![ValueProjection::<ArrayType>::into_projected(vector)?])?.remove(0).into_value())
            },
            (Value::Array(rows), Value::Array(vector.clone())),
            (BatchAxis::new(0), BatchAxis::replicated()),
            BatchAxis::new(0),
            BatchAxisSpecification::default(),
        )?;
        let Value::Array(output) = output else {
            panic!("unexpected output `{output:?}`");
        };
        let sine = exported.call(vec![vector])?.remove(0).copy_to_host()?.elements::<f32>()?;
        assert_eq!(output.copy_to_host()?.elements::<f32>()?, [sine.as_slice(); 3].concat());
        Ok(())
    }

    #[test]
    fn test_exported_call_operation_batching_rejects_mapped_inputs() -> Result<(), Error> {
        // A mapped input has no batching rule, as in JAX.
        let (session, mesh, exported) = exported_sine(1)?;
        let rows = Array::from_host_buffer(
            &session,
            ArrayType::new_static(DataType::F32, [3, 4]),
            mesh,
            None,
            values_to_bytes::<f32>(&[0.0; 12]),
        )?;
        let error = batch(
            |x| Ok(exported.call(vec![ValueProjection::<ArrayType>::into_projected(x)?])?.remove(0).into_value()),
            Value::Array(rows),
            BatchAxis::new(0),
            BatchAxis::new(0),
            BatchAxisSpecification::default(),
        )
        .map(|_| ());
        assert_eq!(
            error.map_err(|error| error.to_string()),
            Err(format!(
                "`{EXPORTED_CALL_OPERATION_NAME}` has no batching rule for input 0 mapped at batch axis 0, because \
                 exported functions are opaque; export the batched function instead",
            )),
        );
        Ok(())
    }

    #[test]
    fn test_exported_call_operation_differentiation() -> Result<(), Error> {
        // A call whose tangents are all zero has zero output tangents, so forward mode differentiates functions whose
        // calls do not depend on the differentiated input, as in JAX.
        let (session, mesh, exported) = exported_sine(1)?;
        let values = [0.0f32, 0.5, 1.0, 2.0];
        let input = Value::Array(f32_vector(&session, &mesh, &values));
        let (primal, tangent) =
            session.differentiate_at(input.clone()).jvp(input, |x: DifferentiationTracer<Session>| {
                let x = ValueProjection::<ArrayType>::into_projected(x)?;
                let sine = exported.call(vec![x.stop_gradient()?])?.remove(0);
                Ok((sine * x).into_value())
            })?;
        let (Value::Array(primal), Value::Array(tangent)) = (primal, tangent) else {
            panic!("unexpected primal or tangent");
        };
        let sine = exported
            .call(vec![f32_vector(&session, &mesh, &values)])?
            .remove(0)
            .copy_to_host()?
            .elements::<f32>()?;
        let expected = sine.iter().zip(values).map(|(sine, value)| sine * value).collect::<Vec<_>>();
        assert_eq!(primal.copy_to_host()?.elements::<f32>()?, expected);
        assert_eq!(tangent.copy_to_host()?.elements::<f32>()?, expected);
        Ok(())
    }

    #[test]
    fn test_exported_call_operation_differentiation_rejects_live_tangents() -> Result<(), Error> {
        // An exported function carries no forward mode rule, as in JAX.
        let (session, mesh, exported) = exported_sine(1)?;
        let input = Value::Array(f32_vector(&session, &mesh, &[0.0, 0.5, 1.0, 2.0]));
        let error = session
            .differentiate_at(input.clone())
            .jvp(input, |x: DifferentiationTracer<Session>| {
                Ok(exported.call(vec![ValueProjection::<ArrayType>::into_projected(x)?])?.remove(0).into_value())
            })
            .map(|_| ());
        assert_eq!(
            error.map_err(|error| error.to_string()),
            Err(format!(
                "`{EXPORTED_CALL_OPERATION_NAME}` has no forward mode differentiation rule; export the function with \
                 a VJP order (refer to `ExportOptions::with_vjp_order`) to differentiate calls of it in reverse mode",
            )),
        );
        Ok(())
    }

    #[test]
    fn test_exported_call_operation_differentiation_in_reverse_mode() -> Result<(), Error> {
        // The gradient of a call of a function exported with a VJP order of 1 is computed by the exported VJP, and it
        // equals the gradient of the original function, in a compiled caller and eagerly. Forward mode differentiation
        // of such a call remains rejected.
        let client = cpu_client(1);
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let vector_type = ArrayType::new_static(DataType::F32, [4]);
        let original = StagedFunction::<ArrayType, ArrayType>::stage(
            |_, _, input| Ok((input.sin()? * input).reduce(&[0], ReductionKind::Sum)?),
            Vec::new(),
            vector_type.clone(),
            CompilationOptions::new(mesh.clone()),
        )?;
        let exported = session.export_staged_function(&original, &ExportOptions::new().with_vjp_order(1))?;
        let exported = ExportedFunction::deserialize(&exported.serialize()?)?;
        let caller = StagedFunction::<ArrayType, ArrayType>::stage(
            |_, _, input| Ok(exported.call(vec![input])?.remove(0)),
            Vec::new(),
            vector_type,
            CompilationOptions::new(mesh.clone()),
        )?;
        let input = f32_vector(&session, &mesh, &[0.0, 0.5, 1.0, 2.0]);
        let expected = session
            .compile_staged_function(original)?
            .gradient(&session)?
            .executable()
            .execute(&session, input.clone())?
            .copy_to_host()?
            .elements::<f32>()?;
        let gradient = session
            .compile_staged_function(caller)?
            .gradient(&session)?
            .executable()
            .execute(&session, input.clone())?;
        assert_eq!(gradient.copy_to_host()?.elements::<f32>()?, expected);
        let (_, gradient) = session.differentiate_at(Value::Array(input.clone())).value_and_gradient(|x| {
            Ok(exported.call(vec![ValueProjection::<ArrayType>::into_projected(x)?])?.remove(0).into_value())
        })?;
        let Value::Array(gradient) = gradient else {
            panic!("unexpected gradient `{gradient:?}`");
        };
        assert_eq!(gradient.copy_to_host()?.elements::<f32>()?, expected);

        let input = Value::Array(input);
        let error = session
            .differentiate_at(input.clone())
            .jvp(input, |x: DifferentiationTracer<Session>| {
                Ok(exported.call(vec![ValueProjection::<ArrayType>::into_projected(x)?])?.remove(0).into_value())
            })
            .map(|_| ());
        assert_eq!(
            error.map_err(|error| error.to_string()),
            Err(format!(
                "cannot apply forward mode differentiation to a `composite` call of `{EXPORTED_CALL_OPERATION_NAME}` \
                 that has only reverse mode rules; it supports only reverse mode differentiation (e.g., `vjp`, \
                 `value_and_gradient`, or `jacobian_reverse`)",
            )),
        );
        Ok(())
    }

    #[test]
    fn test_exported_call_operation_differentiation_in_reverse_mode_of_second_order() -> Result<(), Error> {
        // The second derivative of `x³` is `6x`. A call of a function exported with a VJP order of 2 has it, while a
        // call of a function exported with a VJP order of 1 reaches the forward mode rule of the exported VJP.
        let client = cpu_client(1);
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let scalar_type = ArrayType::scalar(DataType::F32);
        let cube = StagedFunction::<ArrayType, ArrayType>::stage(
            |_, _, input| Ok(input.clone() * input.clone() * input),
            Vec::new(),
            scalar_type.clone(),
            CompilationOptions::new(mesh.clone()),
        )?;
        let input = Array::from_host_buffer(&session, scalar_type.clone(), mesh.clone(), None, 2f32.to_ne_bytes())?;
        let second_derivative = |vjp_order: usize| -> Result<Array, Error> {
            let exported = session.export_staged_function(&cube, &ExportOptions::new().with_vjp_order(vjp_order))?;
            let exported = ExportedFunction::deserialize(&exported.serialize()?)?;
            let caller = StagedFunction::<ArrayType, ArrayType>::stage(
                |_, _, input| Ok(exported.call(vec![input])?.remove(0)),
                Vec::new(),
                scalar_type.clone(),
                CompilationOptions::new(mesh.clone()),
            )?;
            session
                .compile_staged_function(caller)?
                .gradient(&session)?
                .gradient(&session)?
                .executable()
                .execute(&session, input.clone())
        };
        assert_eq!(second_derivative(2)?.copy_to_host()?.elements::<f32>()?, vec![12f32]);
        assert_eq!(
            second_derivative(1).map(|_| ()).map_err(|error| error.to_string()),
            Err(format!(
                "`{EXPORTED_CALL_OPERATION_NAME}` has no forward mode differentiation rule; export the function with \
                 a VJP order (refer to `ExportOptions::with_vjp_order`) to differentiate calls of it in reverse mode",
            )),
        );
        Ok(())
    }

    #[test]
    fn test_exported_call_operation_differentiation_in_reverse_mode_with_zero_cotangents() -> Result<(), Error> {
        // The second input does not affect the output, so its cotangent is zero, and the exported module does not even
        // read it.
        let client = cpu_client(1);
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let vector_type = ArrayType::new_static(DataType::F32, [4]);
        let original = StagedFunction::<(ArrayType, ArrayType), ArrayType>::stage(
            |_, _, (left, _)| Ok(left.sin()?.reduce(&[0], ReductionKind::Sum)?),
            Vec::new(),
            (vector_type.clone(), vector_type.clone()),
            CompilationOptions::new(mesh.clone()),
        )?;
        let exported = session.export_staged_function(&original, &ExportOptions::new().with_vjp_order(1))?;
        assert_eq!(exported.input_shardings()[1], None);
        let left = f32_vector(&session, &mesh, &[0.0, 0.5, 1.0, 2.0]);
        let right = f32_vector(&session, &mesh, &[1.0, 1.0, 1.0, 1.0]);
        let (_, (left_gradient, right_gradient)) = session
            .differentiate_at((Value::Array(left.clone()), Value::Array(right)))
            .value_and_gradient(|(left, right)| {
                let inputs = vec![
                    ValueProjection::<ArrayType>::into_projected(left)?,
                    ValueProjection::<ArrayType>::into_projected(right)?,
                ];
                Ok(exported.call(inputs)?.remove(0).into_value())
            })?;
        let (Value::Array(left_gradient), Value::Array(right_gradient)) = (left_gradient, right_gradient) else {
            panic!("unexpected gradients");
        };
        let cosine = StagedFunction::<ArrayType, ArrayType>::stage(
            |_, _, input| Ok(input.cos()?),
            Vec::new(),
            vector_type,
            CompilationOptions::new(mesh.clone()),
        )?;
        let expected = session.compile_staged_function(cosine)?.executable().execute(&session, left)?;
        assert_eq!(left_gradient.copy_to_host()?.elements::<f32>()?, expected.copy_to_host()?.elements::<f32>()?);
        assert_eq!(right_gradient.copy_to_host()?.elements::<f32>()?, vec![0f32; 4]);
        Ok(())
    }

    #[test]
    fn test_exported_call_operation_differentiation_in_reverse_mode_with_bounded_dynamic_shapes() -> Result<(), Error> {
        // The gradient of `sum(2x * x)` is `4x`, which the exported VJP of `2x` computes for each extent of `x`. The
        // serialization round trip gives the dimensions of the VJP other identities than those of the function.
        let (session, mesh, original, _) = exported_bounded_dynamic_double()?;
        let exported = session.export_staged_function(&original, &ExportOptions::new().with_vjp_order(1))?;
        let exported = ExportedFunction::deserialize(&exported.serialize()?)?;
        let caller = StagedFunction::<ArrayType, ArrayType>::stage(
            |_, _, input| {
                Ok((exported.call(vec![input.clone()])?.remove(0) * input).reduce(&[0, 1], ReductionKind::Sum)?)
            },
            Vec::new(),
            exported.input_types()[0].clone(),
            CompilationOptions::new(mesh.clone()),
        )?;
        let gradient = session.compile_staged_function(caller)?.gradient(&session)?;
        for extent in [3, 5] {
            let input = f32_matrix(&session, &mesh, extent)?;
            let output = gradient.executable().execute(&session, input.clone())?;
            let expected = (0..2 * extent).map(|value| 4.0 * value as f32).collect::<Vec<_>>();
            assert_eq!(output.shape().as_slice(), [2, extent]);
            assert_eq!(output.copy_to_host()?.elements::<f32>()?, expected);
        }
        Ok(())
    }

    #[test]
    fn test_exported_call_operation_transposition() -> Result<(), Error> {
        // An exported function is not linear, so its calls have no transposition rule.
        let (_, _, exported) = exported_sine(1)?;
        check_operation_transposition!(
            @rejected,
            backend = (Constant, Operation),
            operation = ExportedCallOperation::new(Arc::new(exported))?,
            input_types = [Type::from(ArrayType::new_static(DataType::F32, [4]))],
        );
        Ok(())
    }

    #[test]
    fn test_exported_call_operation_lower() -> Result<(), Error> {
        // The call passes its input to the imported entry function, constrained to the exported input sharding, and
        // constrains the result to the exported output sharding. A call inside a compiled function and an eager call
        // compute what the original function computes.
        let (session, mesh, exported) = exported_sine(1)?;
        let vector_type = ArrayType::new_static(DataType::F32, [4]);
        let caller = StagedFunction::<ArrayType, ArrayType>::stage(
            |_, _, input| Ok(exported.call(vec![input.clone()])?.remove(0) + input),
            Vec::new(),
            vector_type.clone(),
            CompilationOptions::new(mesh.clone()),
        )?;
        assert_eq!(
            session.lower_staged_program(caller.staged_program(), None)?.stable_hlo(),
            indoc! {"
                module {
                  sdy.mesh @mesh = <[\"x\"=1]>
                  func.func private @exported(%arg0: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}) -> \
                        (tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}) {
                    %0 = stablehlo.sine %arg0 : tensor<4xf32>
                    %cst = stablehlo.constant dense<1.17549435E-38> : tensor<f32>
                    %1 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<4xf32>
                    %2 = stablehlo.abs %arg0 : tensor<4xf32>
                    %3 = stablehlo.compare LT, %2, %1, FLOAT : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
                    %4 = stablehlo.select %3, %arg0, %0 : tensor<4xi1>, tensor<4xf32>
                    return %4 : tensor<4xf32>
                  }
                  func.func @main(%arg0: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}) -> \
                        (tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}) {
                    %0 = sdy.sharding_constraint %arg0 <@mesh, [{}]> : tensor<4xf32>
                    %1 = call @exported(%0) : (tensor<4xf32>) -> tensor<4xf32>
                    %2 = sdy.sharding_constraint %1 <@mesh, [{}]> : tensor<4xf32>
                    %3 = stablehlo.add %2, %arg0 : tensor<4xf32>
                    return %3 : tensor<4xf32>
                  }
                }
            "},
        );

        let original = StagedFunction::<ArrayType, ArrayType>::stage(
            |_, _, input| Ok(input.sin()? + input),
            Vec::new(),
            vector_type.clone(),
            CompilationOptions::new(mesh.clone()),
        )?;
        let input = f32_vector(&session, &mesh, &[0.0, 0.5, 1.0, 2.0]);
        let expected = session.compile_staged_function(original)?.executable().execute(&session, input.clone())?;
        let output = session.compile_staged_function(caller)?.executable().execute(&session, input.clone())?;
        assert_eq!(output.r#type(), expected.r#type());
        assert_eq!(output.copy_to_host()?.elements::<f32>()?, expected.copy_to_host()?.elements::<f32>()?);
        let sine = StagedFunction::<ArrayType, ArrayType>::stage(
            |_, _, input| Ok(input.sin()?),
            Vec::new(),
            vector_type,
            CompilationOptions::new(mesh.clone()),
        )?;
        let expected = session.compile_staged_function(sine)?.executable().execute(&session, input.clone())?;
        let outputs = exported.call(vec![input])?;
        assert_eq!(outputs.len(), 1);
        assert_eq!(outputs[0].r#type(), expected.r#type());
        assert_eq!(outputs[0].copy_to_host()?.elements::<f32>()?, expected.copy_to_host()?.elements::<f32>()?);
        Ok(())
    }

    #[test]
    fn test_exported_call_operation_lower_shares_imported_functions() -> Result<(), Error> {
        // The calls of one exported function share its imported functions, and another exported function is imported
        // under another symbol.
        let (session, mesh, exported) = exported_sine(1)?;
        let vector_type = ArrayType::new_static(DataType::F32, [4]);
        let cosine = StagedFunction::<ArrayType, ArrayType>::stage(
            |_, _, input| Ok(input.cos()?),
            Vec::new(),
            vector_type.clone(),
            CompilationOptions::new(mesh.clone()),
        )?;
        let cosine = session.export_staged_function(&cosine, &ExportOptions::new())?;
        let caller = StagedFunction::<ArrayType, ArrayType>::stage(
            |_, _, input| {
                let sine = exported.call(vec![input])?.remove(0);
                let sine = exported.call(vec![sine])?.remove(0);
                Ok(cosine.call(vec![sine])?.remove(0))
            },
            Vec::new(),
            vector_type,
            CompilationOptions::new(mesh.clone()),
        )?;
        assert_eq!(
            session.lower_staged_program(caller.staged_program(), None)?.stable_hlo(),
            indoc! {"
                module {
                  sdy.mesh @mesh = <[\"x\"=1]>
                  func.func private @exported(%arg0: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}) -> \
                        (tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}) {
                    %0 = stablehlo.sine %arg0 : tensor<4xf32>
                    %cst = stablehlo.constant dense<1.17549435E-38> : tensor<f32>
                    %1 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<4xf32>
                    %2 = stablehlo.abs %arg0 : tensor<4xf32>
                    %3 = stablehlo.compare LT, %2, %1, FLOAT : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
                    %4 = stablehlo.select %3, %arg0, %0 : tensor<4xi1>, tensor<4xf32>
                    return %4 : tensor<4xf32>
                  }
                  func.func private @exported_1(%arg0: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}) -> \
                        (tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}) {
                    %0 = stablehlo.cosine %arg0 : tensor<4xf32>
                    return %0 : tensor<4xf32>
                  }
                  func.func @main(%arg0: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}) -> \
                        (tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}) {
                    %0 = sdy.sharding_constraint %arg0 <@mesh, [{}]> : tensor<4xf32>
                    %1 = call @exported(%0) : (tensor<4xf32>) -> tensor<4xf32>
                    %2 = sdy.sharding_constraint %1 <@mesh, [{}]> : tensor<4xf32>
                    %3 = sdy.sharding_constraint %2 <@mesh, [{}]> : tensor<4xf32>
                    %4 = call @exported(%3) : (tensor<4xf32>) -> tensor<4xf32>
                    %5 = sdy.sharding_constraint %4 <@mesh, [{}]> : tensor<4xf32>
                    %6 = sdy.sharding_constraint %5 <@mesh, [{}]> : tensor<4xf32>
                    %7 = call @exported_1(%6) : (tensor<4xf32>) -> tensor<4xf32>
                    %8 = sdy.sharding_constraint %7 <@mesh, [{}]> : tensor<4xf32>
                    return %8 : tensor<4xf32>
                  }
                }
            "},
        );
        let input = f32_vector(&session, &mesh, &[0.0, 0.5, 1.0, 2.0]);
        let output = session.compile_staged_function(caller)?.executable().execute(&session, input.clone())?;
        let sine = exported.call(vec![input])?.remove(0);
        let sine = exported.call(vec![sine])?.remove(0);
        let expected = cosine.call(vec![sine])?.remove(0);
        assert_eq!(output.copy_to_host()?.elements::<f32>()?, expected.copy_to_host()?.elements::<f32>()?);
        Ok(())
    }

    #[test]
    fn test_exported_call_operation_lower_on_four_devices() -> Result<(), Error> {
        // A function whose input and output are split over four devices is called with its sharding, both inside a
        // compiled function on the same devices and eagerly.
        let client = cpu_client(4);
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 4);
        let sharding = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])])?;
        let vector_type = ArrayType::new_static(DataType::F32, [8]);
        let options = CompilationOptions::new(mesh.clone())
            .with_input_shardings(vec![sharding.clone()])
            .with_output_shardings(vec![sharding.clone()]);
        let square = StagedFunction::<ArrayType, ArrayType>::stage(
            |_, _, input| Ok(input.clone() * input),
            Vec::new(),
            vector_type.clone(),
            options.clone(),
        )?;
        let exported = session.export_staged_function(&square, &ExportOptions::new())?;
        let exported = ExportedFunction::deserialize(&exported.serialize()?)?;
        assert_eq!(exported.device_count(), 4);

        let caller = StagedFunction::<ArrayType, ArrayType>::stage(
            |_, _, input| Ok(exported.call(vec![input.clone()])?.remove(0) + input),
            Vec::new(),
            vector_type.clone(),
            options.clone(),
        )?;
        let original = StagedFunction::<ArrayType, ArrayType>::stage(
            |_, _, input| Ok(input.clone() * input.clone() + input),
            Vec::new(),
            vector_type.clone(),
            options,
        )?;
        let values = (0..8).map(|value| value as f32).collect::<Vec<_>>();
        let input = Array::from_host_buffer(
            &session,
            vector_type,
            mesh.clone(),
            Some(sharding.clone()),
            values_to_bytes(values.as_slice()),
        )?;
        let expected = session.compile_staged_function(original)?.executable().execute(&session, input.clone())?;
        let output = session.compile_staged_function(caller)?.executable().execute(&session, input.clone())?;
        assert_eq!(output.sharding(), expected.sharding());
        assert_eq!(output.copy_to_host()?.elements::<f32>()?, expected.copy_to_host()?.elements::<f32>()?);

        let outputs = exported.call(vec![input])?;
        assert_eq!(outputs[0].sharding(), &sharding);
        assert_eq!(
            outputs[0].copy_to_host()?.elements::<f32>()?,
            values.iter().map(|value| value * value).collect::<Vec<_>>(),
        );
        Ok(())
    }

    #[test]
    fn test_exported_call_operation_lower_for_several_platforms() -> Result<(), Error> {
        // The caller passes the position of its own platform among the exported platforms as a constant, and the
        // functions of the exported module are imported under symbols of the module of the caller.
        let client = cpu_client(1);
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let vector_type = ArrayType::new_static(DataType::F32, [4]);
        let maximum = StagedFunction::<(ArrayType, ArrayType), ArrayType>::stage(
            |_, _, (left, right)| Ok(left.maximum(&right)?),
            Vec::new(),
            (vector_type.clone(), vector_type.clone()),
            CompilationOptions::new(mesh.clone()),
        )?;
        let exported =
            session.export_staged_function(&maximum, &ExportOptions::new().with_platforms(["cuda", "cpu"]))?;
        let caller = StagedFunction::<(ArrayType, ArrayType), ArrayType>::stage(
            |_, _, (left, right)| Ok(exported.call(vec![left, right])?.remove(0)),
            Vec::new(),
            (vector_type.clone(), vector_type),
            CompilationOptions::new(mesh.clone()),
        )?;
        assert_eq!(
            session.lower_staged_program(caller.staged_program(), None)?.stable_hlo(),
            indoc! {"
                module {
                  sdy.mesh @mesh = <[\"x\"=1]>
                  func.func private @exported(%arg0: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}, \
                        %arg1: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}, %arg2: tensor<i32>) -> \
                        (tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}) {
                    %0 = \"stablehlo.case\"(%arg2) ({
                      %1 = func.call @exported.main.cuda(%arg0, %arg1) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
                      stablehlo.return %1 : tensor<4xf32>
                    }, {
                      %1 = func.call @exported.main.cpu(%arg0, %arg1) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
                      stablehlo.return %1 : tensor<4xf32>
                    }) : (tensor<i32>) -> tensor<4xf32>
                    return %0 : tensor<4xf32>
                  }
                  func.func private @exported.main.cuda(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>) -> tensor<4xf32> {
                    %0 = stablehlo.maximum %arg0, %arg1 : tensor<4xf32>
                    %1 = stablehlo.compare NE, %arg0, %arg0, FLOAT : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
                    %2 = stablehlo.compare NE, %arg1, %arg1, FLOAT : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
                    %3 = stablehlo.select %2, %arg1, %0 : tensor<4xi1>, tensor<4xf32>
                    %4 = stablehlo.select %1, %arg0, %3 : tensor<4xi1>, tensor<4xf32>
                    return %4 : tensor<4xf32>
                  }
                  func.func private @exported.main.cpu(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>) -> tensor<4xf32> {
                    %0 = stablehlo.compare GT, %arg0, %arg1, FLOAT : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
                    %1 = stablehlo.select %0, %arg0, %arg1 : tensor<4xi1>, tensor<4xf32>
                    %2 = stablehlo.negate %arg0 : tensor<4xf32>
                    %3 = stablehlo.compare EQ, %arg0, %arg1, FLOAT : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
                    %4 = stablehlo.compare EQ, %arg0, %2, FLOAT : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
                    %5 = stablehlo.and %3, %4 : tensor<4xi1>
                    %6 = stablehlo.add %arg0, %arg1 : tensor<4xf32>
                    %7 = stablehlo.select %5, %6, %1 : tensor<4xi1>, tensor<4xf32>
                    %8 = stablehlo.compare NE, %arg0, %arg0, FLOAT : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
                    %9 = stablehlo.compare NE, %arg1, %arg1, FLOAT : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
                    %10 = stablehlo.select %9, %arg1, %7 : tensor<4xi1>, tensor<4xf32>
                    %11 = stablehlo.select %8, %arg0, %10 : tensor<4xi1>, tensor<4xf32>
                    return %11 : tensor<4xf32>
                  }
                  func.func @main(%arg0: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}, \
                        %arg1: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}) -> \
                        (tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}) {
                    %0 = sdy.sharding_constraint %arg0 <@mesh, [{}]> : tensor<4xf32>
                    %1 = sdy.sharding_constraint %arg1 <@mesh, [{}]> : tensor<4xf32>
                    %c = stablehlo.constant dense<1> : tensor<i32>
                    %2 = call @exported(%0, %1, %c) : (tensor<4xf32>, tensor<4xf32>, tensor<i32>) -> tensor<4xf32>
                    %3 = sdy.sharding_constraint %2 <@mesh, [{}]> : tensor<4xf32>
                    return %3 : tensor<4xf32>
                  }
                }
            "},
        );

        let caller = session.compile_staged_function(caller)?;
        let left = f32_vector(&session, &mesh, &[1.0, 5.0, -3.0, 0.0]);
        let right = f32_vector(&session, &mesh, &[2.0, 4.0, -4.0, 0.5]);
        let output = caller.executable().execute(&session, (left, right))?;
        assert_eq!(output.copy_to_host()?.elements::<f32>()?, vec![2f32, 5.0, -3.0, 0.5]);
        Ok(())
    }

    #[test]
    fn test_exported_call_operation_lower_on_the_execution_platform() -> Result<(), Error> {
        // The function is exported for the CPU and for CUDA, and a caller compiled on the platform that the tests
        // execute on selects the body of that platform and agrees with the original function.
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let vector_type = ArrayType::new_static(DataType::F32, [4]);
        let maximum = StagedFunction::<(ArrayType, ArrayType), ArrayType>::stage(
            |_, _, (left, right)| Ok(left.maximum(&right)?),
            Vec::new(),
            (vector_type.clone(), vector_type.clone()),
            CompilationOptions::new(mesh.clone()),
        )?;
        let exported =
            session.export_staged_function(&maximum, &ExportOptions::new().with_platforms(["cpu", "cuda"]))?;
        let exported = ExportedFunction::deserialize(&exported.serialize()?)?;
        let caller = StagedFunction::<(ArrayType, ArrayType), ArrayType>::stage(
            |_, _, (left, right)| Ok(exported.call(vec![left, right])?.remove(0)),
            Vec::new(),
            (vector_type.clone(), vector_type),
            CompilationOptions::new(mesh.clone()),
        )?;
        let caller = session.compile_staged_function(caller)?;
        let original = session.compile_staged_function(maximum)?;
        let left = f32_vector(&session, &mesh, &[1.0, 5.0, -3.0, 0.0]);
        let right = f32_vector(&session, &mesh, &[2.0, 4.0, -4.0, 0.5]);
        let expected = original.executable().execute(&session, (left.clone(), right.clone()))?;
        let expected = expected.copy_to_host()?.elements::<f32>()?;
        assert_eq!(expected, vec![2f32, 5.0, -3.0, 0.5]);
        let output = caller.executable().execute(&session, (left.clone(), right.clone()))?;
        assert_eq!(output.copy_to_host()?.elements::<f32>()?, expected);
        let outputs = exported.call(vec![left, right])?;
        assert_eq!(outputs[0].copy_to_host()?.elements::<f32>()?, expected);
        Ok(())
    }

    #[test]
    fn test_exported_call_operation_lower_rejects_unexported_platforms() -> Result<(), Error> {
        // A caller exported for a platform that the function was not exported for cannot select a body for it.
        let (session, mesh, exported) = exported_sine(1)?;
        let caller = StagedFunction::<ArrayType, ArrayType>::stage(
            |_, _, input| Ok(exported.call(vec![input])?.remove(0)),
            Vec::new(),
            ArrayType::new_static(DataType::F32, [4]),
            CompilationOptions::new(mesh),
        )?;
        let error = session
            .export_staged_function(&caller, &ExportOptions::new().with_platforms(["cpu", "cuda"]))
            .map(|_| ());
        assert_eq!(
            error,
            Err(Error::Export(ExportError::UnsupportedPlatform {
                platform: "cuda".to_string(),
                exported_platforms: vec!["cpu".to_string()],
            })),
        );
        Ok(())
    }

    #[test]
    fn test_exported_call_operation_lower_rejects_unselectable_platforms() -> Result<(), Error> {
        // A lowering without a target platform cannot select the body of a function exported for several platforms.
        let client = cpu_client(1);
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let vector_type = ArrayType::new_static(DataType::F32, [4]);
        let maximum = StagedFunction::<(ArrayType, ArrayType), ArrayType>::stage(
            |_, _, (left, right)| Ok(left.maximum(&right)?),
            Vec::new(),
            (vector_type.clone(), vector_type.clone()),
            CompilationOptions::new(mesh.clone()),
        )?;
        let exported =
            session.export_staged_function(&maximum, &ExportOptions::new().with_platforms(["cuda", "cpu"]))?;
        let caller = StagedFunction::<(ArrayType, ArrayType), ArrayType>::stage(
            |_, _, (left, right)| Ok(exported.call(vec![left, right])?.remove(0)),
            Vec::new(),
            (vector_type.clone(), vector_type),
            CompilationOptions::new(mesh),
        )?;
        let program = caller.source_program().program().to_flat_program();
        let lowered = program.to_rendered_mlir("main", &LoweringOptions::new());
        assert!(matches!(
            lowered,
            Err(Error::Lowering(LoweringError::UnsupportedOperation { operation, reason }))
                if operation == EXPORTED_CALL_OPERATION_NAME
                    && reason == "a lowering without a target platform cannot select among the platforms of the \
                                  exported function",
        ));
        Ok(())
    }

    #[test]
    fn test_exported_call_operation_lower_with_hidden_inputs() -> Result<(), Error> {
        // The captured array of the exported function enters the module of the caller as one hidden entry input
        // before the public input, which both calls of the function receive, so the module holds no literal of its
        // data. A second caller on the same mesh receives the same upload of it.
        let client = cpu_client(1);
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let capture = f32_vector(&session, &mesh, &[1.0, 2.0, 3.0, 4.0]);
        let exported = exported_add_capture(&session, &mesh, capture)?;
        let stage_caller = || {
            StagedFunction::<ArrayType, ArrayType>::stage(
                |_, _, input| Ok(exported.call(vec![exported.call(vec![input])?.remove(0)])?.remove(0)),
                Vec::new(),
                ArrayType::new_static(DataType::F32, [4]),
                CompilationOptions::new(mesh.clone()),
            )
        };
        let caller = stage_caller()?;
        let lowered = session.lower_staged_program(caller.staged_program(), None)?;
        assert_eq!(
            lowered.stable_hlo(),
            indoc! {"
                module {
                  sdy.mesh @mesh = <[\"x\"=1]>
                  func.func private @exported(%arg0: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}, \
                        %arg1: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}) -> \
                        (tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}) {
                    %0 = stablehlo.add %arg0, %arg1 : tensor<4xf32>
                    return %0 : tensor<4xf32>
                  }
                  func.func @main(%arg0: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}, \
                        %arg1: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}) -> \
                        (tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}) {
                    %0 = sdy.sharding_constraint %arg0 <@mesh, [{}]> : tensor<4xf32>
                    %1 = sdy.sharding_constraint %arg1 <@mesh, [{}]> : tensor<4xf32>
                    %2 = call @exported(%0, %1) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
                    %3 = sdy.sharding_constraint %2 <@mesh, [{}]> : tensor<4xf32>
                    %4 = sdy.sharding_constraint %arg0 <@mesh, [{}]> : tensor<4xf32>
                    %5 = sdy.sharding_constraint %3 <@mesh, [{}]> : tensor<4xf32>
                    %6 = call @exported(%4, %5) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
                    %7 = sdy.sharding_constraint %6 <@mesh, [{}]> : tensor<4xf32>
                    return %7 : tensor<4xf32>
                  }
                }
            "},
        );

        let other = session.lower_staged_program(stage_caller()?.staged_program(), None)?;
        let [binding] = lowered.session_constants() else { panic!("expected one hidden input") };
        let [other_binding] = other.session_constants() else { panic!("expected one hidden input") };
        assert_eq!(binding.source(), &SessionConstant::from(exported.hidden_inputs()[0].clone()));
        assert_eq!(binding.input(), other_binding.input());

        let input = f32_vector(&session, &mesh, &[0.5, 0.5, -1.0, 2.0]);
        let output = session.compile_staged_function(caller)?.executable().execute(&session, input.clone())?;
        assert_eq!(output.copy_to_host()?.elements::<f32>()?, vec![2.5f32, 4.5, 5.0, 10.0]);
        Ok(())
    }

    #[test]
    fn test_exported_call_operation_lower_with_hidden_inputs_in_eager_calls() -> Result<(), Error> {
        // An eager call lifts the hidden input in the session, which uploads it once and hands the same upload to
        // every later call.
        let client = cpu_client(1);
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let exported = exported_add_capture(&session, &mesh, f32_vector(&session, &mesh, &[1.0, 2.0, 3.0, 4.0]))?;
        let input = f32_vector(&session, &mesh, &[0.5, 0.5, -1.0, 2.0]);
        for _ in 0..2 {
            let outputs = exported.call(vec![input.clone()])?;
            assert_eq!(outputs[0].copy_to_host()?.elements::<f32>()?, vec![1.5f32, 2.5, 2.0, 6.0]);
        }
        let lift = || -> Result<Array, Error> {
            let Value::Array(array) = session.lift(Constant::Host(exported.hidden_inputs()[0].clone()))? else {
                panic!("expected an array");
            };
            Ok(array)
        };
        let (first, second) = (lift()?, lift()?);
        assert!(Arc::ptr_eq(first.shards()[0].buffer().unwrap(), second.shards()[0].buffer().unwrap()));
        assert!(!first.is_committed());
        Ok(())
    }

    #[test]
    fn test_exported_call_operation_lower_with_hidden_inputs_without_a_session() -> Result<(), Error> {
        // A lowering without a session receives the hidden input as an entry argument typed and placed as the exported
        // function records it.
        let client = cpu_client(1);
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let exported = exported_add_capture(&session, &mesh, f32_vector(&session, &mesh, &[1.0, 2.0, 3.0, 4.0]))?;
        let caller = StagedFunction::<ArrayType, ArrayType>::stage(
            |_, _, input| Ok(exported.call(vec![input])?.remove(0)),
            Vec::new(),
            ArrayType::new_static(DataType::F32, [4]),
            CompilationOptions::new(mesh),
        )?;
        let program = caller.source_program().program().to_flat_program();
        assert_eq!(
            program.to_rendered_mlir("main", &LoweringOptions::new())?,
            indoc! {"
                module {
                  sdy.mesh @mesh = <[\"x\"=1]>
                  func.func private @exported(%arg0: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}, \
                        %arg1: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}) -> \
                        (tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}) {
                    %0 = stablehlo.add %arg0, %arg1 : tensor<4xf32>
                    return %0 : tensor<4xf32>
                  }
                  func.func @main(%arg0: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}, \
                        %arg1: tensor<4xf32>) -> tensor<4xf32> {
                    %0 = sdy.sharding_constraint %arg0 <@mesh, [{}]> : tensor<4xf32>
                    %1 = sdy.sharding_constraint %arg1 <@mesh, [{}]> : tensor<4xf32>
                    %2 = call @exported(%0, %1) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
                    %3 = sdy.sharding_constraint %2 <@mesh, [{}]> : tensor<4xf32>
                    return %3 : tensor<4xf32>
                  }
                }
            "},
        );
        Ok(())
    }

    #[test]
    fn test_exported_call_operation_lower_with_sharded_hidden_inputs() -> Result<(), Error> {
        // A hidden input that the exported function records split over the mesh stays split in the caller, which
        // receives it as an upload with that sharding, and the caller computes what the original function computes.
        let client = cpu_client(4);
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 4);
        let split = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])])?;
        let values = (0..8).map(|value| value as f32).collect::<Vec<_>>();
        let vector_type = ArrayType::new_static(DataType::F32, [8]);
        let capture = Array::from_host_buffer(
            &session,
            vector_type.clone(),
            mesh.clone(),
            Some(split.clone()),
            values_to_bytes(values.as_slice()),
        )?;
        let original = StagedFunction::<ArrayType, ArrayType>::stage(
            |_, captures, input| Ok(captures[0].clone() * input),
            vec![capture],
            vector_type.clone(),
            CompilationOptions::new(mesh.clone()),
        )?;
        let exported = session.export_staged_function(&original, &ExportOptions::new())?;
        let exported = ExportedFunction::deserialize(&exported.serialize()?)?;
        assert_eq!(exported.hidden_inputs()[0].sharding(), &split);
        let caller = StagedFunction::<ArrayType, ArrayType>::stage(
            |_, _, input| Ok(exported.call(vec![input])?.remove(0)),
            Vec::new(),
            vector_type.clone(),
            CompilationOptions::new(mesh.clone()),
        )?;
        let lowered = session.lower_staged_program(caller.staged_program(), None)?;
        let [binding] = lowered.session_constants() else { panic!("expected one hidden input") };
        assert_eq!(binding.input().sharding(), &split);
        assert_eq!(binding.input().to_array(&session)?.shards().len(), 4);

        let input = Array::from_host_buffer(&session, vector_type, mesh, None, values_to_bytes(values.as_slice()))?;
        let expected = session.compile_staged_function(original)?.executable().execute(&session, input.clone())?;
        let output = session.compile_staged_function(caller)?.executable().execute(&session, input)?;
        assert_eq!(output.copy_to_host()?.elements::<f32>()?, expected.copy_to_host()?.elements::<f32>()?);
        Ok(())
    }

    #[test]
    fn test_exported_call_operation_lower_with_hidden_inputs_in_shared_functions() -> Result<(), Error> {
        // A function that a module shares between calls and that calls an exported function receives the hidden input
        // of that function as its last argument, from the hidden entry input of the module.
        let client = cpu_client(1);
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let exported = exported_add_capture(&session, &mesh, f32_vector(&session, &mesh, &[1.0, 2.0, 3.0, 4.0]))?;
        let vector_type = Type::from(ArrayType::new_static(DataType::F32, [4]));
        let callee = {
            let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
            let input = builder.add_input(vector_type.clone());
            let hidden_input = builder.add_constant(Constant::Host(exported.hidden_inputs()[0].clone()));
            let operation = ExportedCallOperation::new(Arc::new(exported.clone()))?;
            let output = builder.add_instruction(operation, Vec::new(), vec![hidden_input, input], None)?[0];
            Arc::new(builder.build(vec![output], vec![Placeholder], vec![Placeholder])?)
        };
        let program = call_chain(&vector_type, &[&callee, &callee])?;
        assert_eq!(
            program.to_rendered_mlir("main", &LoweringOptions::new().without_pruning())?,
            indoc! {"
                module {
                  sdy.mesh @mesh = <[\"x\"=1]>
                  func.func private @callee_0(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>) -> tensor<4xf32> {
                    %0 = sdy.sharding_constraint %arg1 <@mesh, [{}]> : tensor<4xf32>
                    %1 = sdy.sharding_constraint %arg0 <@mesh, [{}]> : tensor<4xf32>
                    %2 = call @exported(%0, %1) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
                    %3 = sdy.sharding_constraint %2 <@mesh, [{}]> : tensor<4xf32>
                    return %3 : tensor<4xf32>
                  }
                  func.func private @exported(%arg0: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}, \
                        %arg1: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}) -> \
                        (tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}) {
                    %0 = stablehlo.add %arg0, %arg1 : tensor<4xf32>
                    return %0 : tensor<4xf32>
                  }
                  func.func @main(%arg0: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}, \
                        %arg1: tensor<4xf32>) -> tensor<4xf32> {
                    %0 = call @callee_0(%arg1, %arg0) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
                    %1 = call @callee_0(%0, %arg0) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
                    return %1 : tensor<4xf32>
                  }
                }
            "},
        );
        Ok(())
    }

    #[test]
    fn test_exported_call_operation_lower_with_hidden_inputs_in_manual_regions() -> Result<(), Error> {
        // The body of a manual region is isolated, so the hidden input of a function called inside it enters the
        // manual computation as a replicated operand, from the hidden entry input of the module.
        let client = cpu_client(4);
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 4);
        let capture = Array::from_host_buffer(
            &session,
            ArrayType::new_static(DataType::F32, [4]),
            mesh.clone(),
            Some(Sharding::replicated(mesh.logical_mesh().clone(), 1)),
            values_to_bytes(&[1f32, 2.0, 3.0, 4.0]),
        )?;
        let exported = exported_add_capture(&session, &mesh, capture)?;
        let caller = call_in_manual_region(&exported, &mesh, 4)?;
        assert_eq!(
            session.lower_staged_program(caller.staged_program(), None)?.stable_hlo(),
            indoc! {"
                module {
                  sdy.mesh @mesh = <[\"x\"=4]>
                  func.func private @exported(%arg0: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}, \
                        %arg1: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}) -> \
                        (tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{?}]>}) {
                    %0 = stablehlo.add %arg0, %arg1 : tensor<4xf32>
                    return %0 : tensor<4xf32>
                  }
                  func.func @main(%arg0: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}, \
                        %arg1: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}) -> \
                        (tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{\"x\"}]>}) {
                    %0 = sdy.manual_computation(%arg1, %arg0) \
                          in_shardings=[<@mesh, [{\"x\"}]>, <@mesh, [{}], replicated={\"x\"}>] \
                          out_shardings=[<@mesh, [{\"x\"}]>] manual_axes={\"x\"} \
                          (%arg2: tensor<4xf32>, %arg3: tensor<4xf32>) {
                      %1 = sdy.sharding_constraint %arg3 <@mesh, [{}]> : tensor<4xf32>
                      %2 = sdy.sharding_constraint %arg2 <@mesh, [{}]> : tensor<4xf32>
                      %3 = func.call @exported(%1, %2) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
                      sdy.return %3 : tensor<4xf32>
                    } : (tensor<16xf32>, tensor<4xf32>) -> tensor<16xf32>
                    return %0 : tensor<16xf32>
                  }
                }
            "},
        );

        let values = (0..16).map(|value| value as f32).collect::<Vec<_>>();
        let vector_type = ArrayType::new_static(DataType::F32, [16]);
        let input = Array::from_host_buffer(&session, vector_type, mesh, None, values_to_bytes(values.as_slice()))?;
        let output = session.compile_staged_function(caller)?.executable().execute(&session, input)?;
        assert_eq!(
            output.copy_to_host()?.elements::<f32>()?,
            values.iter().enumerate().map(|(index, value)| value + (index % 4 + 1) as f32).collect::<Vec<_>>(),
        );
        Ok(())
    }

    #[test]
    fn test_exported_call_operation_lower_with_hidden_inputs_in_exported_callers() -> Result<(), Error> {
        // Exporting a caller records the hidden input of the exported function that it calls as its own hidden input,
        // with the same data, and the loaded caller computes what the compiled caller computes.
        let client = cpu_client(1);
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let exported = exported_add_capture(&session, &mesh, f32_vector(&session, &mesh, &[1.0, 2.0, 3.0, 4.0]))?;
        let vector_type = ArrayType::new_static(DataType::F32, [4]);
        let caller = StagedFunction::<ArrayType, ArrayType>::stage(
            |_, _, input| Ok(exported.call(vec![input.clone()])?.remove(0) * input),
            Vec::new(),
            vector_type.clone(),
            CompilationOptions::new(mesh.clone()),
        )?;
        let exported_caller = session.export_staged_function(&caller, &ExportOptions::new())?;
        let exported_caller = ExportedFunction::deserialize(&exported_caller.serialize()?)?;
        let [hidden_input] = exported_caller.hidden_inputs() else { panic!("expected one hidden input") };
        assert_eq!(hidden_input.array(), exported.hidden_inputs()[0].array());
        assert_eq!(hidden_input.digest(), exported.hidden_inputs()[0].digest());

        let input = f32_vector(&session, &mesh, &[0.5, 0.5, -1.0, 2.0]);
        let expected = session.compile_staged_function(caller)?.executable().execute(&session, input.clone())?;
        let loaded = session.load_exported_function::<ArrayType, ArrayType>(
            &exported_caller,
            &mesh,
            &Placeholder,
            Placeholder,
        )?;
        let output = loaded.execute(&session, input)?;
        assert_eq!(output.copy_to_host()?.elements::<f32>()?, expected.copy_to_host()?.elements::<f32>()?);
        assert_eq!(output.copy_to_host()?.elements::<f32>()?, vec![0.75f32, 1.25, -2.0, 12.0]);
        Ok(())
    }

    #[test]
    fn test_exported_call_operation_lower_with_hidden_inputs_of_narrow_types() -> Result<(), Error> {
        // Hidden inputs on the shared `i1` carrier and `FP6` hidden inputs reach the exported module as buffers, bit
        // for bit, negative zeros included, which the negative zero input of the function keeps visible in the bits of
        // the output. A call agrees with the original function, which receives the hidden input as a buffer as well.
        let client = cpu_client(1);
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let vector_type = ArrayType::new_static(DataType::F32, [5]);
        for (data_type, bytes, expected) in [
            (DataType::I1, [0x00, 0x01, 0x01, 0x00, 0x00], [0f32, -1.0, -1.0, 0.0, 0.0]),
            (DataType::U1, [0x00, 0x01, 0x01, 0x00, 0x00], [0f32, 1.0, 1.0, 0.0, 0.0]),
            (DataType::F6E2M3FN, [0x08, 0x10, 0x01, 0x3f, 0x20], [1f32, 2.0, 0.125, -7.5, -0.0]),
            (DataType::F6E3M2FN, [0x0c, 0x10, 0x02, 0x3e, 0x20], [1f32, 2.0, 0.125, -24.0, -0.0]),
        ] {
            let capture_type = ArrayType::new_static(data_type, [5])
                .with_sharding(Sharding::replicated(mesh.logical_mesh().clone(), 1))?;
            let capture = Array::from_host_buffer(&session, capture_type, mesh.clone(), None, bytes)?;
            let staged = StagedFunction::<ArrayType, ArrayType>::stage(
                |_, captures, input| Ok(captures[0].convert_element_type(DataType::F32)? + input),
                vec![capture],
                vector_type.clone(),
                CompilationOptions::new(mesh.clone()),
            )?;
            let exported = session.export_staged_function(&staged, &ExportOptions::new())?;
            let caller = StagedFunction::<ArrayType, ArrayType>::stage(
                |_, _, input| Ok(exported.call(vec![input])?.remove(0)),
                Vec::new(),
                vector_type.clone(),
                CompilationOptions::new(mesh.clone()),
            )?;
            let input = f32_vector(&session, &mesh, &[-0.0; 5]);
            let original = session.compile_staged_function(staged)?.executable().execute(&session, input.clone())?;
            let output = session.compile_staged_function(caller)?.executable().execute(&session, input)?;
            let bits = |values: Vec<f32>| values.iter().map(|value| value.to_bits()).collect::<Vec<_>>();
            let expected = bits(expected.to_vec());
            assert_eq!(bits(original.copy_to_host()?.elements::<f32>()?), expected, "{data_type}");
            assert_eq!(bits(output.copy_to_host()?.elements::<f32>()?), expected, "{data_type}");
        }
        Ok(())
    }

    #[test]
    fn test_exported_call_operation_lower_with_ordered_effects() -> Result<(), Error> {
        // The prints of the exported function fire between the prints of the caller before and after the call, because
        // the call threads the ordered I/O token of the caller through the exported function.
        let client = cpu_client(1);
        ensure_print_handler_is_registered(client)?;
        let (session, prints) = session_with_print_capture(client)?;
        let mesh = domain_mesh(client, "x", 1);
        let input_type = ArrayType::new_static(DataType::F64, [2]);
        let staged = StagedFunction::<ArrayType, ArrayType>::stage(
            |_, _, input| {
                let input = input.print("exported input")?;
                Ok((input.clone() + input).print("exported output")?)
            },
            Vec::new(),
            input_type.clone(),
            CompilationOptions::new(mesh.clone()),
        )?;
        let exported = session.export_staged_function(&staged, &ExportOptions::new())?;
        let exported = ExportedFunction::deserialize(&exported.serialize()?)?;
        let caller = StagedFunction::<ArrayType, ArrayType>::stage(
            |_, _, input| {
                let input = input.print("before")?;
                let output = exported.call(vec![input])?.remove(0);
                Ok(output.print("after")?)
            },
            Vec::new(),
            input_type.clone(),
            CompilationOptions::new(mesh.clone()),
        )?;
        let caller = session.compile_staged_function(caller)?;
        let input = Array::from_host_buffer(&session, input_type, mesh, None, values_to_bytes::<f64>(&[1.5, 2.5]))?;
        let output = caller.executable().execute(&session, input);
        session.synchronize()?;
        let lines = prints.take_lines();
        assert_eq!(
            lines,
            vec![
                "before: [1.5, 2.5]".to_string(),
                "exported input: [1.5, 2.5]".to_string(),
                "exported output: [3.0, 5.0]".to_string(),
                "after: [3.0, 5.0]".to_string(),
            ],
        );
        assert_eq!(output?.copy_to_host()?.elements::<f64>()?, vec![3f64, 5.0]);
        Ok(())
    }

    #[test]
    fn test_exported_call_operation_lower_with_ordered_effects_in_regions() -> Result<(), Error> {
        // A call in a branch of a condition threads the ordered I/O token of the branch, so its print fires between
        // the prints of the caller only when that branch runs.
        let client = cpu_client(1);
        ensure_print_handler_is_registered(client)?;
        let (session, prints) = session_with_print_capture(client)?;
        let mesh = domain_mesh(client, "x", 1);
        let input_type = ArrayType::new_static(DataType::F32, [2]);
        let predicate_type = ArrayType::scalar(DataType::Boolean);
        let staged = StagedFunction::<ArrayType, ArrayType>::stage(
            |_, _, input| Ok(input.print("exported")?),
            Vec::new(),
            input_type.clone(),
            CompilationOptions::new(mesh.clone()),
        )?;
        let exported = session.export_staged_function(&staged, &ExportOptions::new())?;
        let caller = StagedFunction::<(ArrayType, ArrayType), ArrayType>::stage(
            |_, _, (input, predicate): (ArrayCompilationTracer, ArrayCompilationTracer)| {
                let input = input.print("before")?;
                let output = predicate.into_value().condition(
                    |input| {
                        let input = ValueProjection::<ArrayType>::into_projected(input)?;
                        Ok(exported.call(vec![input])?.remove(0).into_value())
                    },
                    Ok,
                    input.into_value(),
                )?;
                Ok(ValueProjection::<ArrayType>::into_projected(output)?.print("after")?)
            },
            Vec::new(),
            (input_type, predicate_type.clone()),
            CompilationOptions::new(mesh.clone()),
        )?;
        let caller = session.compile_staged_function(caller)?;
        for (predicate, expected_lines) in [
            (true, vec!["before: [1.0, 2.0]", "exported: [1.0, 2.0]", "after: [1.0, 2.0]"]),
            (false, vec!["before: [1.0, 2.0]", "after: [1.0, 2.0]"]),
        ] {
            let input = f32_vector(&session, &mesh, &[1.0, 2.0]);
            let predicate =
                Array::from_host_buffer(&session, predicate_type.clone(), mesh.clone(), None, [u8::from(predicate)])?;
            let output = caller.executable().execute(&session, (input, predicate));
            session.synchronize()?;
            let lines = prints.take_lines();
            assert_eq!(lines, expected_lines);
            assert_eq!(output?.copy_to_host()?.elements::<f32>()?, vec![1f32, 2.0]);
        }
        Ok(())
    }

    #[test]
    fn test_exported_call_operation_lower_with_bounded_dynamic_shapes() -> Result<(), Error> {
        // A bounded dynamic input is cast to the exported input type, padded with zeros to its bounds, and passed with
        // its `i32` extent, and the `i64` extent that the call returns is set on its output, which is then cast to the
        // type of the output of the call. A caller with a smaller bound computes what the original function computes.
        let (session, mesh, original, exported) = exported_bounded_dynamic_double()?;
        let extent = DimensionVariable::new("m", DimensionBounds::new(1, Some(6))?);
        let caller = StagedFunction::<ArrayType, ArrayType>::stage(
            |_, _, input| Ok(exported.call(vec![input])?.remove(0)),
            Vec::new(),
            ArrayType::new(DataType::F32, Shape::new(vec![CoreDimension::Static(2), CoreDimension::Dynamic(extent)])),
            CompilationOptions::new(mesh.clone()),
        )?;
        assert_eq!(
            session.lower_staged_program(caller.staged_program(), None)?.stable_hlo(),
            indoc! {"
                module {
                  func.func private @exported(%arg0: tensor<2x7xf32>, %arg1: tensor<i32>) -> \
                        (tensor<2x?xf32, #stablehlo.bounds<?, 7>>, tensor<i64>) {
                    %0 = stablehlo.set_dimension_size %arg0, %arg1, dim = 1 : \
                          (tensor<2x7xf32>, tensor<i32>) -> tensor<2x?xf32, #stablehlo.bounds<?, 7>>
                    %1 = stablehlo.add %0, %0 : tensor<2x?xf32, #stablehlo.bounds<?, 7>>
                    %2 = stablehlo.get_dimension_size %1, dim = 1 : \
                          (tensor<2x?xf32, #stablehlo.bounds<?, 7>>) -> tensor<i32>
                    %3 = stablehlo.convert %2 : (tensor<i32>) -> tensor<i64>
                    return %1, %3 : tensor<2x?xf32, #stablehlo.bounds<?, 7>>, tensor<i64>
                  }
                  func.func @main(%arg0: tensor<2x5xf32>, %arg1: tensor<i32>) -> \
                        (tensor<2x?xf32, #stablehlo.bounds<?, 5>>, tensor<i64>) {
                    %0 = stablehlo.set_dimension_size %arg0, %arg1, dim = 1 : \
                          (tensor<2x5xf32>, tensor<i32>) -> tensor<2x?xf32, #stablehlo.bounds<?, 5>>
                    %1 = stablehlo.get_dimension_size %0, dim = 1 : \
                          (tensor<2x?xf32, #stablehlo.bounds<?, 5>>) -> tensor<i32>
                    %c = stablehlo.constant dense<5> : tensor<i32>
                    %2 = stablehlo.set_dimension_size %0, %c, dim = 1 : \
                          (tensor<2x?xf32, #stablehlo.bounds<?, 5>>, tensor<i32>) -> tensor<2x5xf32>
                    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
                    %3 = stablehlo.pad %2, %cst, low = [0, 0], high = [0, 2], interior = [0, 0] : \
                          (tensor<2x5xf32>, tensor<f32>) -> tensor<2x7xf32>
                    %4 = stablehlo.set_dimension_size %3, %1, dim = 1 : \
                          (tensor<2x7xf32>, tensor<i32>) -> tensor<2x?xf32, #stablehlo.bounds<?, 7>>
                    %5 = stablehlo.get_dimension_size %4, dim = 1 : \
                          (tensor<2x?xf32, #stablehlo.bounds<?, 7>>) -> tensor<i32>
                    %c_0 = stablehlo.constant dense<7> : tensor<i32>
                    %6 = stablehlo.set_dimension_size %4, %c_0, dim = 1 : \
                          (tensor<2x?xf32, #stablehlo.bounds<?, 7>>, tensor<i32>) -> tensor<2x7xf32>
                    %7 = stablehlo.iota dim = 1 : tensor<2x7xi32>
                    %8 = stablehlo.broadcast_in_dim %5, dims = [] : (tensor<i32>) -> tensor<2x7xi32>
                    %9 = stablehlo.compare LT, %7, %8, SIGNED : (tensor<2x7xi32>, tensor<2x7xi32>) -> tensor<2x7xi1>
                    %cst_1 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
                    %10 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<2x7xf32>
                    %11 = stablehlo.select %9, %6, %10 : tensor<2x7xi1>, tensor<2x7xf32>
                    %12 = stablehlo.get_dimension_size %4, dim = 1 : \
                          (tensor<2x?xf32, #stablehlo.bounds<?, 7>>) -> tensor<i32>
                    %13:2 = call @exported(%11, %12) : \
                          (tensor<2x7xf32>, tensor<i32>) -> (tensor<2x?xf32, #stablehlo.bounds<?, 7>>, tensor<i64>)
                    %14 = stablehlo.convert %13#1 : (tensor<i64>) -> tensor<i32>
                    %15 = stablehlo.set_dimension_size %13#0, %14, dim = 1 : \
                          (tensor<2x?xf32, #stablehlo.bounds<?, 7>>, tensor<i32>) -> \
                          tensor<2x?xf32, #stablehlo.bounds<?, 7>>
                    %16 = stablehlo.get_dimension_size %15, dim = 1 : \
                          (tensor<2x?xf32, #stablehlo.bounds<?, 7>>) -> tensor<i32>
                    %c_2 = stablehlo.constant dense<7> : tensor<i32>
                    %17 = stablehlo.set_dimension_size %15, %c_2, dim = 1 : \
                          (tensor<2x?xf32, #stablehlo.bounds<?, 7>>, tensor<i32>) -> tensor<2x7xf32>
                    %cst_3 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
                    %18 = stablehlo.pad %17, %cst_3, low = [0, 0], high = [0, -2], interior = [0, 0] : \
                          (tensor<2x7xf32>, tensor<f32>) -> tensor<2x5xf32>
                    %19 = stablehlo.set_dimension_size %18, %16, dim = 1 : \
                          (tensor<2x5xf32>, tensor<i32>) -> tensor<2x?xf32, #stablehlo.bounds<?, 5>>
                    %20 = stablehlo.get_dimension_size %19, dim = 1 : \
                          (tensor<2x?xf32, #stablehlo.bounds<?, 5>>) -> tensor<i32>
                    %21 = stablehlo.convert %20 : (tensor<i32>) -> tensor<i64>
                    return %19, %21 : tensor<2x?xf32, #stablehlo.bounds<?, 5>>, tensor<i64>
                  }
                }
            "},
        );

        let original = session.compile_staged_function(original)?;
        let caller = session.compile_staged_function(caller)?;
        for extent in [3, 5] {
            let input = f32_matrix(&session, &mesh, extent)?;
            let expected = original.executable().execute(&session, input.clone())?;
            let output = caller.executable().execute(&session, input)?;
            assert_eq!(output.shape().as_slice(), [2, extent]);
            assert_eq!(output.copy_to_host()?.elements::<f32>()?, expected.copy_to_host()?.elements::<f32>()?);
        }
        Ok(())
    }

    #[test]
    fn test_exported_call_operation_lower_with_bounded_dynamic_shapes_from_static_callers() -> Result<(), Error> {
        // A static caller passes a static input to a bounded dynamic exported function, whose module makes the module
        // of the caller bounded dynamic, so the caller is compiled without Shardy even though its own types are static.
        let (session, mesh, original, exported) = exported_bounded_dynamic_double()?;
        let original = session.compile_staged_function(original)?;
        for extent in [3, 5] {
            let caller = StagedFunction::<ArrayType, ArrayType>::stage(
                |_, _, input| Ok(exported.call(vec![input])?.remove(0)),
                Vec::new(),
                ArrayType::new_static(DataType::F32, [2, extent]),
                CompilationOptions::new(mesh.clone()),
            )?;
            let static_type = Type::from(ArrayType::new_static(DataType::F32, [2, extent]));
            assert_eq!(caller.staged_program().output_types()[0], static_type);
            let input = f32_matrix(&session, &mesh, extent)?;
            let expected = original.executable().execute(&session, input.clone())?;
            let output = session.compile_staged_function(caller)?.executable().execute(&session, input)?;
            assert_eq!(output.shape().as_slice(), [2, extent]);
            assert_eq!(output.copy_to_host()?.elements::<f32>()?, expected.copy_to_host()?.elements::<f32>()?);
        }
        Ok(())
    }

    #[test]
    fn test_exported_call_operation_lower_with_bounded_dynamic_shapes_in_eager_calls() -> Result<(), Error> {
        // An eager call of a bounded dynamic exported function computes what the original function computes, and
        // repeated eager calls with inputs of the same type reuse one compiled program.
        let (session, mesh, original, exported) = exported_bounded_dynamic_double()?;
        let original = session.compile_staged_function(original)?;
        for extent in [3, 5] {
            let input = f32_matrix(&session, &mesh, extent)?;
            let expected = original.executable().execute(&session, input.clone())?;
            let outputs = exported.call(vec![input])?;
            assert_eq!(outputs.len(), 1);
            assert_eq!(outputs[0].shape().as_slice(), [2, extent]);
            assert_eq!(outputs[0].copy_to_host()?.elements::<f32>()?, expected.copy_to_host()?.elements::<f32>()?);
        }
        let statistics = session.eager_dispatch_statistics();
        exported.call(vec![f32_matrix(&session, &mesh, 3)?])?;
        let repeated = session.eager_dispatch_statistics();
        assert_eq!((repeated.hits - statistics.hits, repeated.misses - statistics.misses), (1, 0));
        Ok(())
    }

    #[test]
    fn test_exported_call_operation_lower_with_bounded_dynamic_shapes_from_data_derived_extents() -> Result<(), Error> {
        // An extent that the caller derives from data is passed to the exported function like any other extent,
        // because the call sets the padding of its input to zeros.
        let (session, mesh, original, exported) = exported_bounded_dynamic_double()?;
        let extent = DimensionVariable::new("k", DimensionBounds::new(1, Some(8))?);
        let size_type = ArrayType::scalar(DataType::I64);
        let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
        let size = builder.add_input(size_type.clone().into());
        let from_scalar = DimensionFromScalarOperation::new(extent.clone().into());
        let dimension = builder.add_instruction(from_scalar, Vec::new(), vec![size], None)?[0];
        let iota_type =
            ArrayType::new(DataType::F32, Shape::new(vec![CoreDimension::Static(2), CoreDimension::Dynamic(extent)]));
        let iota = builder.add_instruction(IotaOperation::new(iota_type, 1)?, Vec::new(), vec![dimension], None)?[0];
        let call = ExportedCallOperation::new(Arc::new(exported))?;
        let output = builder.add_instruction(Operation::ExportedCall(call), Vec::new(), vec![iota], None)?[0];
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])?;
        let compiled =
            session.compile_program(&session.lower_program(&program, 0, &CompilationOptions::new(mesh.clone()))?)?;
        let original = session.compile_staged_function(original)?;
        for extent in [3, 5] {
            let values = (0..2).flat_map(|_| (0..extent).map(|value| value as f32)).collect::<Vec<_>>();
            let input = Array::from_host_buffer(
                &session,
                ArrayType::new_static(DataType::F32, [2, extent]),
                mesh.clone(),
                None,
                values_to_bytes(&values).as_slice(),
            )?;
            let expected = original.executable().execute(&session, input)?;
            let size = values_to_bytes(&[extent as i64]);
            let size = Array::from_host_buffer(&session, size_type.clone(), mesh.clone(), None, size)?;
            let outputs = session.execute_using_arrays(&compiled, vec![size])?;
            assert_eq!(outputs[0].shape().as_slice(), [2, extent]);
            assert_eq!(outputs[0].copy_to_host()?.elements::<f32>()?, expected.copy_to_host()?.elements::<f32>()?);
        }
        Ok(())
    }

    #[test]
    fn test_exported_call_operation_lower_rejects_mesh_mismatches() -> Result<(), Error> {
        // The mesh of the caller must have the topology of the exported mesh.
        let (_, mesh, exported) = exported_sine(1)?;
        let client = cpu_client(4);
        let session = Session::builder().client(client).build()?;
        let four_devices = domain_mesh(client, "x", 4);
        let caller = StagedFunction::<ArrayType, ArrayType>::stage(
            |_, _, input| Ok(exported.call(vec![input])?.remove(0)),
            Vec::new(),
            ArrayType::new_static(DataType::F32, [4]),
            CompilationOptions::new(four_devices.clone()),
        )?;
        assert_eq!(
            session.compile_staged_function(caller).map(|_| ()),
            Err(Error::Export(ExportError::MeshMismatch {
                expected: mesh.logical_mesh().clone(),
                actual: four_devices.logical_mesh().clone(),
            })),
        );
        Ok(())
    }

    #[test]
    fn test_exported_call_operation_lower_in_manual_regions() -> Result<(), Error> {
        // A replicated function is called once per shard inside a manual region, through the import that a call
        // outside the region uses, and its boundary constraints name no manual axis.
        let (session, mesh, exported) = exported_sine(4)?;
        let caller = call_in_manual_region(&exported, &mesh, 4)?;
        assert_eq!(
            session.lower_staged_program(caller.staged_program(), None)?.stable_hlo(),
            indoc! {"
                module {
                  sdy.mesh @mesh = <[\"x\"=4]>
                  func.func private @exported(%arg0: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}) -> \
                        (tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{?}]>}) {
                    %0 = stablehlo.sine %arg0 : tensor<4xf32>
                    %cst = stablehlo.constant dense<1.17549435E-38> : tensor<f32>
                    %1 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<4xf32>
                    %2 = stablehlo.abs %arg0 : tensor<4xf32>
                    %3 = stablehlo.compare LT, %2, %1, FLOAT : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
                    %4 = stablehlo.select %3, %arg0, %0 : tensor<4xi1>, tensor<4xf32>
                    return %4 : tensor<4xf32>
                  }
                  func.func @main(%arg0: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}) -> \
                        (tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{\"x\"}]>}) {
                    %0 = sdy.manual_computation(%arg0) in_shardings=[<@mesh, [{\"x\"}]>] \
                          out_shardings=[<@mesh, [{\"x\"}]>] manual_axes={\"x\"} (%arg1: tensor<4xf32>) {
                      %1 = sdy.sharding_constraint %arg1 <@mesh, [{}]> : tensor<4xf32>
                      %2 = func.call @exported(%1) : (tensor<4xf32>) -> tensor<4xf32>
                      sdy.return %2 : tensor<4xf32>
                    } : (tensor<16xf32>) -> tensor<16xf32>
                    return %0 : tensor<16xf32>
                  }
                }
            "},
        );

        let values = (0..16).map(|value| value as f32 / 4.0).collect::<Vec<_>>();
        let vector_type = ArrayType::new_static(DataType::F32, [16]);
        let input = Array::from_host_buffer(&session, vector_type, mesh, None, values_to_bytes(values.as_slice()))?;
        let output = session.compile_staged_function(caller)?.executable().execute(&session, input)?;
        assert_eq!(
            output.copy_to_host()?.elements::<f32>()?,
            values.iter().map(|value| f32::sin(*value)).collect::<Vec<_>>(),
        );
        Ok(())
    }

    #[test]
    fn test_exported_call_operation_lower_in_manual_regions_over_some_mesh_axes() -> Result<(), Error> {
        // A function split over the free axis `y` of a region that is manual over `x` alone is called with that
        // sharding and computes what the same region computes without the export.
        let client = cpu_client(4);
        let session = Session::builder().client(client).build()?;
        let devices = client.addressable_devices()?.iter().map(Device::from_pjrt).collect::<Result<Vec<_>, _>>()?;
        let mesh = DeviceMesh::new(logical_mesh_2x2(), devices)?;
        let split = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["y"])])?;
        let square = StagedFunction::<ArrayType, ArrayType>::stage(
            |_, _, input| Ok(input.clone() * input),
            Vec::new(),
            ArrayType::new_static(DataType::F32, [4]),
            CompilationOptions::new(mesh.clone())
                .with_input_shardings(vec![split.clone()])
                .with_output_shardings(vec![split]),
        )?;
        let exported = session.export_staged_function(&square, &ExportOptions::new())?;
        let exported = ExportedFunction::deserialize(&exported.serialize()?)?;

        let manual_mesh = LogicalMesh::new(vec![
            MeshAxis::new("x", 2, MeshAxisType::Manual)?,
            MeshAxis::new("y", 2, MeshAxisType::Auto)?,
        ])?;
        let manual_sharding = Sharding::new(manual_mesh.clone(), vec![ShardingDimension::sharded(["x"])])?;
        let vector_type = ArrayType::new_static(DataType::F32, [8]);
        let caller = StagedFunction::<ArrayType, ArrayType>::stage(
            |_, _, input| {
                Ok(shard_map(
                    |local_input| Ok(exported.call(vec![local_input])?.remove(0)),
                    input,
                    manual_mesh.clone(),
                    manual_sharding.clone(),
                    manual_sharding.clone(),
                    ShardMapOptions::new(),
                )
                .map_err(ProgramError::from)?)
            },
            Vec::new(),
            vector_type.clone(),
            CompilationOptions::new(mesh.clone()),
        )?;
        let original = StagedFunction::<ArrayType, ArrayType>::stage(
            |_, _, input| {
                Ok(shard_map(
                    |local_input| Ok(local_input.clone() * local_input),
                    input,
                    manual_mesh.clone(),
                    manual_sharding.clone(),
                    manual_sharding.clone(),
                    ShardMapOptions::new(),
                )
                .map_err(ProgramError::from)?)
            },
            Vec::new(),
            vector_type.clone(),
            CompilationOptions::new(mesh.clone()),
        )?;
        assert_eq!(
            session.lower_staged_program(caller.staged_program(), None)?.stable_hlo(),
            indoc! {"
                module {
                  sdy.mesh @mesh = <[\"x\"=2, \"y\"=2]>
                  func.func private @exported(%arg0: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{\"y\"}]>}) -> \
                        (tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{\"y\"}]>}) {
                    %0 = stablehlo.multiply %arg0, %arg0 : tensor<4xf32>
                    %1 = sdy.sharding_constraint %0 <@mesh, [{\"y\"}]> : tensor<4xf32>
                    return %1 : tensor<4xf32>
                  }
                  func.func @main(%arg0: tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}) -> \
                        (tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{\"x\", ?}]>}) {
                    %0 = sdy.manual_computation(%arg0) in_shardings=[<@mesh, [{\"x\", ?}]>] \
                          out_shardings=[<@mesh, [{\"x\", ?}]>] manual_axes={\"x\"} (%arg1: tensor<4xf32>) {
                      %1 = sdy.sharding_constraint %arg1 <@mesh, [{\"y\"}]> : tensor<4xf32>
                      %2 = func.call @exported(%1) : (tensor<4xf32>) -> tensor<4xf32>
                      %3 = sdy.sharding_constraint %2 <@mesh, [{\"y\"}]> : tensor<4xf32>
                      sdy.return %3 : tensor<4xf32>
                    } : (tensor<8xf32>) -> tensor<8xf32>
                    return %0 : tensor<8xf32>
                  }
                }
            "},
        );

        let values = (0..8).map(|value| value as f32).collect::<Vec<_>>();
        let input = Array::from_host_buffer(&session, vector_type, mesh, None, values_to_bytes(values.as_slice()))?;
        let expected = session.compile_staged_function(original)?.executable().execute(&session, input.clone())?;
        let output = session.compile_staged_function(caller)?.executable().execute(&session, input)?;
        assert_eq!(output.copy_to_host()?.elements::<f32>()?, expected.copy_to_host()?.elements::<f32>()?);
        Ok(())
    }

    #[test]
    fn test_exported_call_operation_lower_in_manual_regions_shares_imported_functions() -> Result<(), Error> {
        // A call outside a manual region and a call inside it share the imported functions of the exported function.
        let (session, mesh, exported) = exported_sine(4)?;
        let manual_mesh = LogicalMesh::new(vec![MeshAxis::new("x", 4, MeshAxisType::Manual)?])?;
        let manual_sharding = Sharding::new(manual_mesh.clone(), vec![ShardingDimension::sharded(["x"])])?;
        let caller = StagedFunction::<(ArrayType, ArrayType), (ArrayType, ArrayType)>::stage(
            |_, _, (global, local)| {
                let mapped = shard_map(
                    |local_input| Ok(exported.call(vec![local_input])?.remove(0)),
                    global,
                    manual_mesh.clone(),
                    manual_sharding.clone(),
                    manual_sharding.clone(),
                    ShardMapOptions::new(),
                )
                .map_err(ProgramError::from)?;
                Ok((mapped, exported.call(vec![local])?.remove(0)))
            },
            Vec::new(),
            (ArrayType::new_static(DataType::F32, [16]), ArrayType::new_static(DataType::F32, [4])),
            CompilationOptions::new(mesh),
        )?;
        assert_eq!(
            session.lower_staged_program(caller.staged_program(), None)?.stable_hlo(),
            indoc! {"
                module {
                  sdy.mesh @mesh = <[\"x\"=4]>
                  func.func private @exported(%arg0: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}) -> \
                        (tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{?}]>}) {
                    %0 = stablehlo.sine %arg0 : tensor<4xf32>
                    %cst = stablehlo.constant dense<1.17549435E-38> : tensor<f32>
                    %1 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<4xf32>
                    %2 = stablehlo.abs %arg0 : tensor<4xf32>
                    %3 = stablehlo.compare LT, %2, %1, FLOAT : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
                    %4 = stablehlo.select %3, %arg0, %0 : tensor<4xi1>, tensor<4xf32>
                    return %4 : tensor<4xf32>
                  }
                  func.func @main(%arg0: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}, \
                        %arg1: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}) -> \
                        (tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{\"x\"}]>}, \
                        tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{?}]>}) {
                    %0 = sdy.manual_computation(%arg0) in_shardings=[<@mesh, [{\"x\"}]>] \
                          out_shardings=[<@mesh, [{\"x\"}]>] manual_axes={\"x\"} (%arg2: tensor<4xf32>) {
                      %3 = sdy.sharding_constraint %arg2 <@mesh, [{}]> : tensor<4xf32>
                      %4 = func.call @exported(%3) : (tensor<4xf32>) -> tensor<4xf32>
                      sdy.return %4 : tensor<4xf32>
                    } : (tensor<16xf32>) -> tensor<16xf32>
                    %1 = sdy.sharding_constraint %arg1 <@mesh, [{}]> : tensor<4xf32>
                    %2 = call @exported(%1) : (tensor<4xf32>) -> tensor<4xf32>
                    return %0, %2 : tensor<16xf32>, tensor<4xf32>
                  }
                }
            "},
        );
        Ok(())
    }

    #[test]
    fn test_exported_call_operation_lower_in_manual_regions_rejects_unsupported_functions() -> Result<(), Error> {
        // Calls inside a manual region are rejected, with a reason for each case, when the exported function names a
        // manual axis of the region at its boundary or in its module, has host callbacks, or holds a manual
        // computation of its own.
        let client = cpu_client(4);
        ensure_print_handler_is_registered(client)?;
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 4);
        let manual_mesh = LogicalMesh::new(vec![MeshAxis::new("x", 4, MeshAxisType::Manual)?])?;
        let unsupported = |reason: &str| {
            Err(Error::Lowering(LoweringError::UnsupportedOperation {
                operation: EXPORTED_CALL_OPERATION_NAME.to_string(),
                reason: reason.to_string(),
            }))
        };

        // A function split over the manual axis of the region.
        let split = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])])?;
        let square = StagedFunction::<ArrayType, ArrayType>::stage(
            |_, _, input| Ok(input.clone() * input),
            Vec::new(),
            ArrayType::new_static(DataType::F32, [8]),
            CompilationOptions::new(mesh.clone())
                .with_input_shardings(vec![split.clone()])
                .with_output_shardings(vec![split.clone()]),
        )?;
        let square = session.export_staged_function(&square, &ExportOptions::new())?;
        assert_eq!(
            session.compile_staged_function(call_in_manual_region(&square, &mesh, 8)?).map(|_| ()),
            unsupported(
                "the exported function records a sharding of array argument 0 over the mesh axis `x`, which the \
                 manual region binds",
            ),
        );

        // A function with host callbacks.
        let printed = StagedFunction::<ArrayType, ArrayType>::stage(
            |_, _, input| Ok(input.print_with_effect_class("exported", EffectClass::DeviceOrderedIo)?),
            Vec::new(),
            ArrayType::new_static(DataType::F32, [4]),
            CompilationOptions::new(mesh.clone()),
        )?;
        let printed = session.export_staged_function(&printed, &ExportOptions::new())?;
        assert_eq!(
            session.compile_staged_function(call_in_manual_region(&printed, &mesh, 4)?).map(|_| ()),
            unsupported("an exported function with I/O effects or assertions cannot be called inside a manual region"),
        );

        // A replicated function whose module constrains a value to a split over the manual axis of the region.
        let replicated = Sharding::replicated(mesh.logical_mesh().clone(), 1);
        let constrained = StagedFunction::<ArrayType, ArrayType>::stage(
            |_, _, input| Ok((input.clone() * input).constrain_sharding(&split)?),
            Vec::new(),
            ArrayType::new_static(DataType::F32, [4]),
            CompilationOptions::new(mesh.clone())
                .with_input_shardings(vec![replicated.clone()])
                .with_output_shardings(vec![replicated]),
        )?;
        let constrained = session.export_staged_function(&constrained, &ExportOptions::new())?;
        assert_eq!(
            session.compile_staged_function(call_in_manual_region(&constrained, &mesh, 4)?).map(|_| ()),
            unsupported(
                "the module of the exported function holds a sharding over the mesh axis `x`, which the manual region \
                 binds",
            ),
        );

        // A function whose module holds a manual computation.
        let replicated = Sharding::replicated(manual_mesh.clone(), 1);
        let mapped = StagedFunction::<ArrayType, ArrayType>::stage(
            |_, _, input| {
                Ok(shard_map(
                    |local_input| local_input.sin(),
                    input,
                    manual_mesh.clone(),
                    replicated.clone(),
                    replicated.clone(),
                    ShardMapOptions::new(),
                )
                .map_err(ProgramError::from)?)
            },
            Vec::new(),
            ArrayType::new_static(DataType::F32, [4]),
            CompilationOptions::new(mesh.clone()),
        )?;
        let mapped = session.export_staged_function(&mapped, &ExportOptions::new())?;
        assert_eq!(
            session.compile_staged_function(call_in_manual_region(&mapped, &mesh, 4)?).map(|_| ()),
            unsupported(
                "the module of the exported function holds a manual computation, which cannot be nested in a manual \
                 region",
            ),
        );
        Ok(())
    }

    #[test]
    fn test_exported_module_function_require() -> Result<(), Error> {
        // Each function of an exported module is registered once, the entry function under `exported` and the others
        // under `exported.<name>`, and the functions of another exported module under suffixed symbols.
        let (session, mesh, exported) = exported_sine(1)?;
        let other = StagedFunction::<ArrayType, ArrayType>::stage(
            |_, _, input| Ok(input.cos()?),
            Vec::new(),
            ArrayType::new_static(DataType::F32, [4]),
            CompilationOptions::new(mesh),
        )?;
        let other = Arc::new(session.export_staged_function(&other, &ExportOptions::new())?);
        let exported = Arc::new(exported);
        let (digest, other_digest) = (exported.record_digest()?, other.record_digest()?);
        let lowering_context = ProgramLoweringContext::new();
        let require = |function: &Arc<ExportedFunction>, digest: [u8; 32], name: &str| -> Result<String, Error> {
            Ok(ExportedModuleFunction::require(name, function, digest, &lowering_context)?.to_string())
        };
        assert_eq!(require(&exported, digest, "main")?, "exported");
        assert_eq!(require(&exported, digest, "main")?, "exported");
        assert_eq!(require(&exported, digest, "main.cpu")?, "exported.main.cpu");
        assert_eq!(require(&other, other_digest, "main")?, "exported_1");
        assert_eq!(require(&other, other_digest, "main.cpu")?, "exported.main.cpu_1");
        let key = ExportedModuleFunctionKey { name: "main.cpu".to_string(), digest };
        assert_eq!(
            lowering_context.registered_function(&key).map(|function| function.symbol().to_string()),
            Some("exported.main.cpu".to_string()),
        );
        Ok(())
    }

    #[test]
    fn test_exported_module_function_lower_private_function() -> Result<(), Error> {
        // Each function of the exported module becomes a private function whose references to the other functions of
        // the module use the symbols under which the module of the caller holds them. Importing the entry function
        // registers the others.
        let client = cpu_client(1);
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let vector_type = ArrayType::new_static(DataType::F32, [4]);
        let square = StagedFunction::<ArrayType, ArrayType>::stage(
            |_, _, input| Ok(input.clone() * input),
            Vec::new(),
            vector_type.clone(),
            CompilationOptions::new(mesh.clone()),
        )?;
        let fourth_power = StagedFunction::<ArrayType, ArrayType>::stage(
            |_, _, input| Ok(square.call(square.call(input)?)?),
            Vec::new(),
            vector_type,
            CompilationOptions::new(mesh),
        )?;
        let exported = Arc::new(session.export_staged_function(&fourth_power, &ExportOptions::new())?);
        let digest = exported.record_digest()?;
        let lowering_context = ProgramLoweringContext::new();
        let mlir_context = MlirContext::new();
        let location = mlir_context.unknown_location();
        let module = mlir_context.module(location)?;
        module.body()?.append_operation(exported.mesh().lower(location)?)?;
        let registered = |name: &str| {
            let key = ExportedModuleFunctionKey { name: name.to_string(), digest };
            lowering_context.registered_function(&key).map(|function| function.symbol().to_string())
        };

        assert_eq!(registered("main"), None);
        assert_eq!(&*ExportedModuleFunction::require("main", &exported, digest, &lowering_context)?, "exported");
        let main = ExportedModuleFunction { name: "main".to_string(), function: exported.clone(), digest };
        let main = main.lower_private_function("exported", &lowering_context, &mlir_context, location.as_ref())?;
        module.body()?.append_operation(main)?;

        assert_eq!(registered("callee_0"), Some("exported.callee_0".to_string()));
        let symbol = ExportedModuleFunction::require("callee_0", &exported, digest, &lowering_context)?;
        assert_eq!(&*symbol, "exported.callee_0");
        let callee = ExportedModuleFunction { name: "callee_0".to_string(), function: exported.clone(), digest };
        let callee = callee.lower_private_function(&symbol, &lowering_context, &mlir_context, location.as_ref())?;
        module.body()?.append_operation(callee)?;

        assert_eq!(
            module.to_string(),
            indoc! {"
                module {
                  sdy.mesh @mesh = <[\"x\"=1]>
                  func.func private @exported(%arg0: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}) -> \
                        (tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}) {
                    %0 = call @exported.callee_0(%arg0) : (tensor<4xf32>) -> tensor<4xf32>
                    %1 = call @exported.callee_0(%0) : (tensor<4xf32>) -> tensor<4xf32>
                    return %1 : tensor<4xf32>
                  }
                  func.func private @exported.callee_0(%arg0: tensor<4xf32>) -> tensor<4xf32> {
                    %0 = stablehlo.multiply %arg0, %arg0 : tensor<4xf32>
                    return %0 : tensor<4xf32>
                  }
                }
            "},
        );
        Ok(())
    }
}
