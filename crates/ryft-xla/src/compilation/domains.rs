use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::Instant;

use ryft_core::{
    ArrayOperation, ArrayType, CALL_OPERATION_NAME, CallOperation, CapturePlacement, CompilationCacheDomain,
    CompilationDomain, CustomCallOperation, Device, DeviceMesh, Dimension, DimensionFromScalarOperation,
    DimensionVariable, DiskCache, DispatchInputs, DispatchKeyDifference, Execution, ExternalReferenceBinding,
    FlatProgram, LocalCompilation, LogicalMesh, Operation as CoreOperation, OperationPayloadProjection,
    PLACE_OPERATION_NAME, Parameterized, PlaceOperation, PlacementRequest, ProgramError, ReferenceDischargeTarget,
    RegionId, SHARD_MAP_OPERATION_NAME, Sharding, ShardingDimension, ShardingError, StagedProgram, Type as CoreType,
    TypeError, Typed, TypedProgram,
};
use ryft_kernels::KernelExecutionKey;
use ryft_pjrt::Program as PjrtProgram;
use ryft_pjrt::protos::{CompilationOptions as PjrtCompilationOptions, OpShardingType, OptionOverride, OptionValue};

use crate::arrays::host::validate_mesh_devices;
use crate::arrays::retained::SessionConstant;
use crate::compilation::authentication::{CacheKey, Purpose};
use crate::compilation::keys::{CompilationKey, DispatchKey};
use crate::compilation::options::{
    ClientShardyExtension, CompilationOptions, InputExtentBucketing, PjrtCompilationOptionsExtension,
};
use crate::compilation::profiling::{ProfileGuidedProgram, validate_profile_guided_client};
use crate::compilation::programs::{
    CompiledProgram, EagerDispatch, InvocationMetadata, LoweredProgram, OutputDeviceAssignment, RemoteEagerOutputs,
    SessionConstantBinding,
};
use crate::compilation::{BoundaryPosition, BoundarySide, CompilationError};
use crate::execution::{validate_input_reduction, wait_for_unobservable_execution};
use crate::kernels::PEER_COUNTERS_ATTRIBUTE;
use crate::kernels::staging::select_kernels;
use crate::lowering::programs::{
    CallTraversal, OutputShardingSource, ProgramLoweringAnalysisExtension, ProgramSessionConstants,
    RegionLoweringExtension, RegionReadAnalysis, entry_output_shardings, entry_outputs_with_compiler_chosen_placement,
};
use crate::lowering::rules::LoweringRules;
use crate::{
    ArrayTypeExtension, Constant, CustomCallOperationKernelExtension, Error, KernelCallError, KernelExecutionFacts,
    KernelRuntime, LoweringError, LoweringOptions, OpShardingExtension, Operation, ProgramLoweringExtension,
    RetainedArray, Session, Type, Value,
};

impl Session {
    /// Lowers a staged program after validating that its boundary types carry the sharding overrides of its options
    /// and that no reference crosses its output boundary. This function implements [`CompilationDomain::lower`] with
    /// [`None`] as its `target_platforms`, and the export of staged functions lowers for the platforms that it targets.
    pub(crate) fn lower_staged_program(
        &self,
        staged: &StagedProgram<Self>,
        target_platforms: Option<&[String]>,
    ) -> Result<LoweredProgram, Error> {
        let program = staged.lifted_program()?;
        let program = program.as_ref();
        let capture_count = staged.source_program().captures().len();
        let input_types = staged.input_types();
        let output_types = staged.output_types();
        let options = staged.options();

        let mut declared_input_types = input_types.to_vec();
        apply_shardings(declared_input_types.iter_mut(), options.input_shardings(), BoundarySide::Input)?;
        if declared_input_types != input_types {
            return Err(Error::Compilation(CompilationError::InvalidOptions {
                reason: "staged input types do not carry the shardings requested by `input_shardings`; \
                         apply them to the input types before staging (e.g., with `with_input_shardings`)"
                    .to_string(),
            }));
        }

        // Reject every output of reference type before lowering into an executable. The stateful XLA ABI opens and
        // commits external input references and has no protocol for turning an array that the backend created into
        // a host reference with persistent identity, nor for handing an entering reference back through an output.
        // References returned by nested calls inside a program never cross that ABI, so only the outputs of the
        // lowered program itself are checked.
        if let Some(output_index) = output_types.iter().position(|r#type| r#type.is_reference()) {
            let analysis = program.reference_analysis(capture_count).map_err(ProgramError::from)?;
            let root = analysis.output_roots().get(output_index).copied().flatten();
            let reason = match root.map(|root| analysis.external_source(root)) {
                Some(Some(source)) => format!(
                    "output {output_index} forwards the external reference bound at {source}, and the stateful XLA \
                     ABI does not return forwarded references; read the reference after the call instead",
                ),
                Some(None) => format!(
                    "output {output_index} is a reference allocated inside the program and cannot be returned through \
                     the stateful XLA ABI, which has no protocol to turn a backend array into a host reference",
                ),
                None => format!(
                    "output {output_index} is a reference whose root the reference analysis attributes to neither an \
                     input nor an allocation, and the stateful XLA ABI cannot return it",
                ),
            };
            return Err(Error::Compilation(CompilationError::UnsupportedReferenceAbi { reason }));
        }

        // Validate that the staged output types carry the requested output sharding overrides over explicit and manual
        // mesh axes. Types never record placement over auto mesh axes, which lowering applies separately.
        if let Some(output_shardings) = options.output_shardings() {
            if output_shardings.len() != output_types.len() {
                return Err(Error::Compilation(CompilationError::ShardingCountMismatch {
                    side: BoundarySide::Output,
                    expected: output_types.len(),
                    actual: output_shardings.len(),
                }));
            }

            for (index, (r#type, sharding)) in output_types.iter().zip(output_shardings).enumerate() {
                let Type::Array(array_type) = r#type else {
                    continue;
                };

                if !array_type
                    .clone()
                    .with_sharding(sharding.without_auto_axes())
                    .is_ok_and(|overridden| overridden == *array_type)
                {
                    return Err(Error::Compilation(CompilationError::InvalidOptions {
                        reason: format!(
                            "staged output {index} has type `{array_type}`, which does not carry the sharding \
                             `{sharding}` requested by `output_shardings`; reshard the outputs to their overrides \
                             before staging them",
                        ),
                    }));
                }
            }
        }

        validate_mesh_devices(self, options.mesh())?;

        let target_platforms = self.resolve_target_platforms(target_platforms)?;

        // Prune dead instructions and unused region outputs once before checking which captures are read, so that a
        // capture referenced only by a pruned branch output (which `StagedProgram::stage`'s `into_simplified` does not
        // eliminate) is neither validated nor placed.
        let pruning_platform = match target_platforms.as_slice() {
            [platform] => Some(platform.as_str()),
            _ => None,
        };
        let pruned_program = program.pruned_for_lowering(pruning_platform, self.lowering_rules())?;

        // The captures that survive pruning are placed as `capture_sharding` resolves them, which is as they are
        // at runtime, including over the auto mesh axes that their types do not record, so that executions need not
        // reshard them. A capture whose placement the function cannot keep fails here, and only if the function uses
        // it on at least one target platform. So does a capture of another client than that of this session, with the
        // error with which a session constant of another client fails (refer to `Session::place_constant`), because
        // every execution would reject it. Staging already pruned the captures that the function does not use, which
        // are therefore never checked. A capture that only regions which lowering omits read (e.g., the body of a scan
        // that admits no iteration) is not checked either, because the executable never reads it, and lowering
        // erases its input through the same decision.
        let mut is_read = vec![false; capture_count];
        for platform in &target_platforms {
            let platform_reads = pruned_program.entry_region_ref().used_captures(
                capture_count,
                true,
                &mut RegionReadAnalysis::new(Some(platform.as_str()), self.lowering_rules()),
            );
            for (read, platform_read) in is_read.iter_mut().zip(platform_reads) {
                *read |= platform_read;
            }
        }

        let capture_placements = staged
            .source_program()
            .captures()
            .iter()
            .enumerate()
            .map(|(index, capture)| match capture {
                Value::Array(_) if !is_read[index] => Ok(None),
                Value::Array(array) => {
                    if !std::ptr::eq(array.client(), self.client()) {
                        RetainedArray::new(array).validate_client(self.client())?;
                    }

                    let expected = array.sharding().without_auto_reduction_axes();

                    validate_input_reduction(array.sharding(), &expected, index, capture_count)?;

                    let sharding = capture_sharding(
                        &format!("capture #{index}"),
                        &array.r#type(),
                        array.sharding(),
                        options.mesh().logical_mesh(),
                    )?;

                    Ok((&sharding != array.sharding() || sharding.references_auto_axis()).then_some(sharding))
                }
                _ => Ok(None),
            })
            .collect::<Result<Vec<_>, Error>>()?;

        let options = if capture_placements.iter().any(Option::is_some) {
            Cow::Owned(options.clone().with_capture_placements(capture_placements.into()))
        } else {
            Cow::Borrowed(options)
        };

        let lowered_program = self
            .lower_pruned_program_invocation(&pruned_program, capture_count, options.as_ref(), &target_platforms, true)?
            .with_target_identity(self.target()?)?
            .with_profile_guided_optimization(options.profile_guided_optimization());

        // A compiled function accepts exactly the inputs that its declared input types describe, so the public input
        // types of its executable are those types, which lowering never changes. Reference inputs become array-typed
        // state inputs after discharge and are checked by `reference_state_input_indices`, so non-array declared types
        // are skipped here.
        let lowered_logical_input_types = lowered_program.invocation().logical_input_types();
        let lowered_input_types = &lowered_logical_input_types[lowered_program.invocation().capture_count()..];
        if lowered_input_types.len() != input_types.len()
            || input_types
                .iter()
                .zip(lowered_input_types)
                .any(|(declared, lowered)| <&ArrayType>::try_from(declared).is_ok_and(|declared| declared != lowered))
        {
            return Err(ProgramError::MalformedProgram(format!(
                "the public input types `{}` of the executable are not the declared input types `{}` of the function",
                lowered_input_types.iter().map(ToString::to_string).collect::<Vec<_>>().join(", "),
                input_types.iter().map(ToString::to_string).collect::<Vec<_>>().join(", "),
            ))
            .into());
        }

        // Lowering gives the program outputs the types of the output sharding overrides without their auto mesh axes,
        // so the staged output types are checked against the lowered ones with those same overrides applied.
        let mut declared_output_types = output_types.to_vec();
        apply_shardings(declared_output_types.iter_mut(), options.output_shardings(), BoundarySide::Output)?;
        let actual_output_types = lowered_program.invocation().output_types();
        if declared_output_types.len() != actual_output_types.len() {
            return Err(ProgramError::InvalidOutputCount {
                expected: declared_output_types.len(),
                actual: actual_output_types.len(),
            }
            .into());
        }

        for (declared, actual) in declared_output_types.iter().zip(actual_output_types) {
            let declared = <&ArrayType>::try_from(declared).map_err(ProgramError::from)?;
            if !declared.is_refined_by(actual) {
                return Err(ProgramError::InvalidArgument {
                    message: format!("backend output type `{actual}` does not refine declared type `{declared}`"),
                }
                .into());
            }
        }

        Ok(lowered_program)
    }

    /// Lowers a program to StableHLO and derives its logical metadata and executable boundary mapping for this session.
    /// The program is lowered as the program of an eager application, whose mesh is where its inputs are, so the mesh
    /// does not commit its outputs for being named.
    #[inline]
    pub(crate) fn lower_program(
        &self,
        program: &FlatProgram<Session>,
        capture_count: usize,
        options: &CompilationOptions,
    ) -> Result<LoweredProgram, Error> {
        self.lower_program_invocation(program, capture_count, options, None, false)?
            .with_target_identity(self.target()?)
    }

    /// Compiles a lowering through this session's client after resolving its runtime requirements, then derives the
    /// reusable execution metadata. A lowering without a target identity is rejected before anything is compiled.
    pub(crate) fn compile_program(&self, program: &LoweredProgram) -> Result<CompiledProgram, Error> {
        program.required_identity()?;
        let invocation = program.invocation();
        self.runtimes()
            .ensure_with_kernels(invocation.runtime_requirements(), invocation.kernel_runtimes())?;

        let pjrt_program = PjrtProgram::Mlir { bytecode: program.stable_hlo().as_bytes().to_vec() };
        let compilation_start = Instant::now();
        let executable = self.client().compile(&pjrt_program, invocation.pjrt_compilation_options())?;
        let compilation_duration = compilation_start.elapsed();

        // Resolve the runtime placement of every logical output. For outputs that lowering left open over auto mesh
        // axes, read the compiler's chosen `OpSharding`, restore any size-one declared axes omitted from storage
        // metadata ahead of any compiler-added auto axes, and verify agreement over all non-auto axes.
        let logical_open_outputs = invocation.logical_open_outputs().unwrap();
        let logical_output_shardings: Arc<[Sharding]> = if !logical_open_outputs.contains(&true) {
            invocation.logical_output_shardings().into()
        } else {
            let op_shardings = executable.executable()?.output_shardings()?.ok_or_else(|| {
                Error::Compilation(CompilationError::IncompatibleExecutable {
                    reason: "the PJRT plugin does not report the output shardings that the compiler chose".to_string(),
                })
            })?;

            let op_shardings = match op_shardings.as_slice() {
                [sharding] if sharding.r#type == OpShardingType::Tuple as i32 => sharding.tuple_shardings.clone(),
                _ => op_shardings,
            };

            let dimension_axes = |dimension: &ShardingDimension| match dimension {
                ShardingDimension::Sharded(axes) => axes.clone(),
                ShardingDimension::Replicated | ShardingDimension::Unconstrained => Vec::new(),
            };

            invocation
                .logical_output_shardings()
                .iter()
                .zip(logical_open_outputs)
                .enumerate()
                .map(|(index, (declared, &open))| {
                    let Some(executable_index) = invocation.boundary_mapping().output_mapping()[index].filter(|_| open)
                    else {
                        return Ok(declared.clone());
                    };

                    let op_sharding = op_shardings.get(executable_index).ok_or_else(|| {
                        Error::Compilation(CompilationError::IncompatibleExecutable {
                            reason: format!("the executable reports no sharding for output {executable_index}"),
                        })
                    })?;

                    let mesh = declared.mesh();
                    op_sharding
                        .to_sharding(mesh, declared.rank())
                        .and_then(|reported| {
                            let dimensions = reported
                                .dimensions()
                                .iter()
                                .zip(declared.dimensions())
                                .map(|(reported, declared)| {
                                    let (reported, mut declared) = (dimension_axes(reported), dimension_axes(declared));
                                    let stored = declared
                                        .iter()
                                        .filter(|axis| {
                                            mesh.axis_index(axis).is_some_and(|index| mesh.axes()[index].size() > 1)
                                        })
                                        .collect::<Vec<_>>();

                                    if reported.len() < stored.len()
                                        || !reported.iter().zip(&stored).all(|(reported, stored)| reported == *stored)
                                    {
                                        return None;
                                    }

                                    declared.extend(reported[stored.len()..].iter().cloned());
                                    Some(if declared.is_empty() {
                                        ShardingDimension::Replicated
                                    } else {
                                        ShardingDimension::Sharded(declared)
                                    })
                                })
                                .collect::<Option<Vec<_>>>()?;
                            reported.with_dimensions(dimensions).ok()
                        })
                        .filter(|sharding| sharding.without_auto_axes() == declared.without_auto_axes())
                        .ok_or_else(|| {
                            Error::Compilation(CompilationError::IncompatibleExecutable {
                                reason: format!(
                                    "the compiler placed output {index} as {op_sharding:?}, which is not a placement \
                                     over the mesh axes that agrees with its declared sharding `{declared}`",
                                ),
                            })
                        })
                })
                .collect::<Result<_, _>>()?
        };

        CompiledProgram::new(program, executable, logical_output_shardings, compilation_duration)
    }

    /// Prepares the executable or remote output metadata for an eager application, deriving both from the same
    /// lowering.
    pub(crate) fn prepare_eager_dispatch(
        &self,
        program: &FlatProgram<Session>,
        options: &CompilationOptions,
        session_constants: &[SessionConstant],
    ) -> Result<(EagerDispatch, Vec<usize>), Error> {
        let lowered = self.lower_program_invocation(program, 0, options, None, false)?;
        let target = self.target()?;

        // Record the first application slot of each hidden input's source constant.
        let mut slots = HashMap::with_capacity(session_constants.len());
        for (slot, constant) in session_constants.iter().enumerate() {
            slots.entry(constant).or_insert(slot);
        }

        let constants = lowered
            .session_constants()
            .iter()
            .map(|binding| {
                let source = binding.source();
                slots.get(source).copied().ok_or_else(|| {
                    Error::from(ProgramError::MalformedProgram(format!(
                        "lowered session constant `{source}` comes from no session constant of the eager application",
                    )))
                })
            })
            .collect::<Result<_, _>>()?;

        let dispatch = if matches!(
            options.mesh().devices(),
            [device] if device.process_index() != target.process_index()
        ) {
            RemoteEagerOutputs::new(&lowered).map(|outputs| EagerDispatch::Remote(Arc::new(outputs)))
        } else {
            let lowered = lowered.with_target_identity(target)?;
            self.compilation_cache().compile(self, &lowered).map(EagerDispatch::Local)
        }?;

        Ok((dispatch, constants))
    }

    /// Adds the PJRT compilation option overrides required for multi-process GPU compilations to `options`. Lowering
    /// calls this before it derives the keys of a program, so that every rank computes identical keys.
    pub(crate) fn resolve_multi_process_gpu_options(&self, mesh: &DeviceMesh, options: &mut PjrtCompilationOptions) {
        let cache = self.compilation_cache();
        let platform = self.client().platform_name();

        let shares_artifacts = cache.artifact_exchange_policy().timeout().is_some()
            && cache.artifact_exchange().is_some_and(|exchange| exchange.process_count() > 1);

        let runtime_is_multi_process = self.distributed_runtime().is_some_and(|runtime| runtime.process_count() > 1);

        let mesh_is_multi_process = mesh.devices().first().is_some_and(|first| {
            mesh.devices()[1..].iter().any(|device| device.process_index() != first.process_index())
        });

        let target_is_multi_process = self.target().ok().is_some_and(|target| {
            target.devices().first().is_some_and(|first| {
                target.devices()[1..]
                    .iter()
                    .any(|device| device.device().process_index() != first.device().process_index())
            })
        });

        disable_sharded_auto_tuning_for_multi_process_gpu(
            options,
            platform.as_deref().unwrap_or_default(),
            shares_artifacts || runtime_is_multi_process || mesh_is_multi_process || target_is_multi_process,
        );
    }

    /// Resolves `target_platforms` into a non-empty deduplicated list of case-sensitive PJRT platform names, preserving
    /// first-occurrence order to match [`LoweringOptions::with_target_platforms`]. Defaults to the platform of
    /// this session when `target_platforms` is [`None`].
    fn resolve_target_platforms(&self, target_platforms: Option<&[String]>) -> Result<Vec<String>, Error> {
        match target_platforms {
            Some([]) => Err(Error::Compilation(CompilationError::InvalidOptions {
                reason: "a module must be lowered for at least one target platform".to_string(),
            })),
            Some(platforms) => {
                let mut resolved = Vec::with_capacity(platforms.len());
                for platform in platforms {
                    if !resolved.contains(platform) {
                        resolved.push(platform.clone());
                    }
                }
                Ok(resolved)
            }
            None => Ok(vec![self.target()?.platform_name().to_string()]),
        }
    }

    /// Emits the module and the invocation contract of `program` as a [`LoweredProgram`] without a target identity,
    /// which native compilation and remote eager dispatch share, including for a declared remote singleton whose device
    /// kind is unavailable to the local client. Callers that compile it add the identity of the target. A mesh that
    /// assigns a device to another process than the one that owns it, or that assigns to this process a device that it
    /// cannot address, is rejected first, as a direct placement and a placement of a capture reject it, before anything
    /// is lowered, compiled, or looked up in a compilation cache, so that every process rejects it alike.
    ///
    /// # Parameters
    ///
    ///   - `program`: Capture-lifted program to lower.
    ///   - `capture_count`: Number of leading inputs of `program` that are its captures.
    ///   - `options`: Options of the compilation.
    ///   - `target_platforms`: Case-sensitive PJRT names of the platforms that the module is lowered for, or [`None`]
    ///     for the platform of this session. The entry function of a module for several platforms takes a platform
    ///     index as its last input, and the analyses that depend on the regions that lowering emits (e.g., which inputs
    ///     the program reads, and whether it has only static array types) analyze the union of the regions emitted
    ///     across those platforms.
    ///   - `function_mesh`: Whether the mesh of `options` is the mesh that the function of the program is compiled for
    ///     and runs on, rather than the devices of the inputs of an eager application, in which case a named mesh
    ///     commits the public outputs.
    pub(crate) fn lower_program_invocation(
        &self,
        program: &FlatProgram<Session>,
        capture_count: usize,
        options: &CompilationOptions,
        target_platforms: Option<&[String]>,
        function_mesh: bool,
    ) -> Result<LoweredProgram, Error> {
        validate_mesh_devices(self, options.mesh())?;

        let target_platforms = self.resolve_target_platforms(target_platforms)?;
        let pruning_platform = match target_platforms.as_slice() {
            [platform] => Some(platform.as_str()),
            _ => None,
        };

        // Every step below sees the program that lowering emits, without its dead instructions, as the analysis of its
        // placement requests does.
        let program = program.pruned_for_lowering(pruning_platform, self.lowering_rules())?;

        self.lower_pruned_program_invocation(&program, capture_count, options, &target_platforms, function_mesh)
    }

    /// Runs kernel selection, reference discharge, and reference-free lowering on a program already pruned by
    /// [`ProgramLoweringAnalysisExtension::pruned_for_lowering`] for a validated mesh and resolved `target_platforms`.
    fn lower_pruned_program_invocation(
        &self,
        program: &FlatProgram<Session>,
        capture_count: usize,
        options: &CompilationOptions,
        target_platforms: &[String],
        function_mesh: bool,
    ) -> Result<LoweredProgram, Error> {
        // Kernel selection validates the actual attached body and discharges only its owned local state before the
        // ordinary reference discharge and effect gates. Existing lowering, caching, and runtime lifecycle then apply.
        let kernel_compiler_binding =
            options.kernel_compiler_binding().or_else(|| self.compilation_options().kernel_compiler_binding());
        let mut selected = select_kernels(
            program,
            kernel_compiler_binding,
            target_platforms,
            self.lowering_rules(),
            self.compilation_cache().disk_cache(),
            || {
                let target = self.target().map_err(|error| KernelCallError::Invalid { message: error.to_string() })?;
                KernelExecutionFacts::from_target(target, options.mesh())
            },
        )?;

        let mut kernel_runtimes = selected.as_mut().map(|selected| selected.take_runtimes()).unwrap_or_default();
        kernel_runtimes.retain(|runtime| !self.runtimes().has_provider(runtime.provider().identifier()));

        // A private provider applies to the entire invocation. Custom lowering and user-supplied custom calls require
        // explicit providers. Only the original program distinguishes user-supplied calls from generated ones.
        if !kernel_runtimes.is_empty()
            && (!self.lowering_rules().is_builtin()
                || program.regions().iter().flat_map(|region| region.instructions()).any(|instruction| {
                    matches!(
                        instruction.operation(),
                        Operation::Array(ArrayOperation::CustomCall(_)) | Operation::CustomCall(_)
                    )
                }))
        {
            kernel_runtimes.clear();
        }

        let program = selected.as_ref().map_or(program, |selected| selected.program());

        if capture_count > program.input_count() {
            return Err(ProgramError::InvalidArgument {
                message: format!(
                    "`capture_count` is {}, but the program has only {} flat input(s)",
                    capture_count,
                    program.input_count(),
                ),
            }
            .into());
        }

        let has_unresolved_references = |program: &FlatProgram<Session>| {
            if target_platforms.is_empty() {
                program.contains_unresolved_references(None, self.lowering_rules())
            } else {
                target_platforms.iter().any(|platform| {
                    program.contains_unresolved_references(Some(platform.as_str()), self.lowering_rules())
                })
            }
        };

        // Avoid cloning the dominant reference-free program path. Discharge returns such a program untouched with an
        // empty external state list, so the same metadata can cross the lowering boundary by borrow instead.
        if !has_unresolved_references(program) {
            return self.lower_reference_free_program(
                program,
                capture_count,
                program.output_count(),
                &[],
                kernel_runtimes,
                options,
                target_platforms,
                function_mesh,
            );
        }

        // Discharge every reference target in the regions emitted for `target_platforms`, skipping bodies that lowering
        // omits on every requested platform (e.g., fallback bodies of replaced named composites). The backend verifier
        // below then enforces that every region emitted for `target_platforms` is completely free of references.
        let mut emitted_regions = HashSet::new();
        if target_platforms.is_empty() {
            emitted_regions.extend(
                program
                    .entry_region_ref()
                    .emitted_regions(None, self.lowering_rules(), CallTraversal::Enter)
                    .map(|region| region.id()),
            );
        } else {
            for platform in target_platforms {
                emitted_regions.extend(
                    program
                        .entry_region_ref()
                        .emitted_regions(Some(platform.as_str()), self.lowering_rules(), CallTraversal::Enter)
                        .map(|region| region.id()),
                );
            }
        }

        let targets = program
            .reference_discharge_targets(capture_count)?
            .into_iter()
            .filter(|target| match target {
                ReferenceDischargeTarget::External(_) => true,
                ReferenceDischargeTarget::Internal { instruction, .. } => {
                    emitted_regions.contains(&instruction.region())
                }
            })
            .collect::<Vec<_>>();
        let skipped_regions = (0..program.regions().len())
            .map(RegionId::new)
            .filter(|region_id| !emitted_regions.contains(region_id))
            .collect::<Vec<_>>();
        let discharged = program.clone().partially_discharge_references_in_capture_lifted_program(
            capture_count,
            &targets,
            &skipped_regions,
        )?;

        // The backend verifier remains independent from core discharge and runs before boundary projection, partitioner
        // selection, or StableHLO construction. The reference scan runs first so a malformed artifact containing both a
        // reference and ordered state receives the more precise reference diagnostic.
        if has_unresolved_references(discharged.program()) {
            return Err(ProgramError::UnsupportedOperation {
                message: "discharged program still contains references, which XLA lowering cannot represent"
                    .to_string(),
            }
            .into());
        }

        self.lower_reference_free_program(
            discharged.program(),
            discharged.capture_count(),
            discharged.output_count(),
            discharged.external_reference_bindings(),
            kernel_runtimes,
            options,
            target_platforms,
            function_mesh,
        )
    }

    /// Lowers a program that contains no references, which is either a program that never had any or the result of
    /// reference discharge, whose external `reference_states` are then inputs of the program and whose mutated states
    /// are its outputs after the first `output_count`. Each phase is one of the functions that follow this one, in the
    /// order in which they run.
    #[allow(clippy::too_many_arguments)]
    fn lower_reference_free_program(
        &self,
        program: &FlatProgram<Session>,
        capture_count: usize,
        output_count: usize,
        reference_states: &[ExternalReferenceBinding],
        kernel_runtimes: Vec<KernelRuntime>,
        options: &CompilationOptions,
        target_platforms: &[String],
        function_mesh: bool,
    ) -> Result<LoweredProgram, Error> {
        let has_unresolved_state = if target_platforms.is_empty() {
            program.contains_unresolved_state(None, self.lowering_rules())
        } else {
            target_platforms
                .iter()
                .any(|platform| program.contains_unresolved_state(Some(platform.as_str()), self.lowering_rules()))
        };
        if has_unresolved_state {
            return Err(ProgramError::UnsupportedOperation {
                message: "program still contains ordered state, which XLA lowering cannot represent".to_string(),
            }
            .into());
        }

        self.validate_data_derived_dimensions(program, target_platforms)?;
        self.validate_reference_state_options(reference_states, options)?;

        let public_input_count = program.input_count() - capture_count;
        if let Some(donation_flags) = &options.donation_flags()
            && donation_flags.len() != public_input_count
        {
            return Err(Error::Compilation(CompilationError::DonationFlagCountMismatch {
                expected: public_input_count,
                actual: donation_flags.len(),
            }));
        }

        let mut donation_flags =
            options.donation_flags().map_or_else(|| vec![false; public_input_count], <[bool]>::to_vec);

        // The executable does not take the public inputs that the program never reads on any target platform,
        // unless the options keep them, and it never takes the inputs that the caller states to be unread.
        // `unread_logical_inputs` keeps those of a dynamic shape and the external reference states anyway.
        let mut read_inputs = vec![false; program.input_count()];
        for platform in target_platforms {
            let platform_reads = program
                .entry_region_ref()
                .used_inputs(&mut RegionReadAnalysis::new(Some(platform.as_str()), self.lowering_rules()));
            for (read, platform_read) in read_inputs.iter_mut().zip(platform_reads) {
                *read |= platform_read;
            }
        }
        let unread_inputs = (0..public_input_count)
            .map(|index| {
                options.unread_inputs().and_then(|unread_inputs| unread_inputs.get(index)).copied().unwrap_or(false)
                    || (!options.keep_unused() && !read_inputs[capture_count + index])
            })
            .collect::<Vec<_>>();

        let supports_shardy = self.client().supports_shardy()?;
        let use_shardy_partitioner =
            self.uses_shardy_partitioner(program, options.mesh(), supports_shardy, target_platforms)?;

        let inputs = self.resolve_input_boundary(
            program,
            capture_count,
            output_count,
            reference_states,
            &unread_inputs,
            options,
            target_platforms,
        )?;

        let outputs = self.resolve_output_boundary(
            program,
            output_count,
            &inputs,
            reference_states,
            options,
            function_mesh,
            use_shardy_partitioner,
            target_platforms,
        )?;

        // Lowering annotates inputs and outputs as their runtime arrays store them, replicating dimensions that their
        // placements leave unconstrained, while execution still expects and reconstructs the placements themselves
        // (which describe the same buffers).
        let input_annotations =
            inputs.shardings.iter().map(Sharding::with_unconstrained_dimensions_replicated).collect::<Vec<_>>();
        let output_annotations =
            outputs.shardings.iter().map(Sharding::with_unconstrained_dimensions_replicated).collect::<Vec<_>>();

        // The effective placements of the inputs and outputs (i.e., their annotations) are checked rather than their
        // types, which do not record placements along auto mesh axes (e.g., an output override that splits an output
        // along an auto axis), so that no replica returns a full buffer where the runtime placement describes a part.
        if !use_shardy_partitioner
            && options.mesh().devices().len() > 1
            && input_annotations.iter().chain(&output_annotations).any(|sharding| !sharding.is_replicated())
        {
            return Err(Error::Compilation(CompilationError::InvalidOptions {
                reason: "bounded dynamic multi-device programs currently require fully replicated shardings \
                         because Shardy rejects dynamic tensors"
                    .to_string(),
            }));
        }

        let session_options = self.compilation_options().merge(options.session_compilation_options());
        let mut compilation_options = session_options.pjrt_compilation_options_with_overrides().for_program(
            options.mesh().devices(),
            use_shardy_partitioner,
            options.feedback_directed_profile(),
        );

        self.client().resolve_shardy_debug_options(&mut compilation_options);
        self.resolve_multi_process_gpu_options(options.mesh(), &mut compilation_options);

        if !kernel_runtimes.is_empty() {
            // The FFI handler borrows a session launcher. XLA must not record launches into a graph that could
            // replay them after that launcher or its modules have been released.
            compilation_options.environment_option_overrides.insert(
                "xla_gpu_enable_command_buffer".to_owned(),
                OptionOverride { value: Some(OptionValue::StringField(String::new())) },
            );
        }

        // The program is already pruned, and its boundary is the one that the phases above resolved.
        let lowered_capture_count = inputs.capture_count();
        let lowering_options = LoweringOptions::new()
            .without_pruning()
            .with_capture_types(inputs.types[..lowered_capture_count].to_vec())
            .with_input_types(&inputs.types[lowered_capture_count..].to_vec())
            .with_output_types(&outputs.types)
            .with_automatic_input_layouts(options.automatic_input_layouts().to_vec())
            .with_automatic_output_layouts(options.automatic_output_layouts().to_vec())
            .with_open_outputs(outputs.open.clone())
            .with_target_platforms(target_platforms.iter().cloned())
            .with_shardy_support(supports_shardy)
            .with_lowering_rules(self.lowering_rules().clone())
            .with_reference_bindings(reference_states.to_vec(), donation_flags.clone(), unread_inputs)
            .with_default_f32_dot_precision(session_options.default_f32_dot_precision().unwrap_or_default())
            .with_ragged_dot_lowering_strategy(session_options.ragged_dot_lowering_strategy().unwrap_or_default());
        let lowering_options = if use_shardy_partitioner {
            lowering_options
                .with_exact_input_shardings(input_annotations.into_iter().map(Some).collect())
                .with_exact_output_shardings(output_annotations.into_iter().map(Some).collect())
        } else {
            // Shardy rejects bounded dynamic tensors. Fully replicated dynamic programs can run one replica per mesh
            // device with an unannotated boundary.
            lowering_options.without_boundary_shardings()
        };

        let lowered_module = program.to_mlir("main", &lowering_options)?;

        // The module mesh assigns the devices of the target mesh to mesh coordinates, so a program over another
        // topology cannot be placed on it.
        if let Some(mesh) = lowered_module.mesh()
            && !mesh.has_same_topology(options.mesh().logical_mesh())
        {
            return Err(ShardingError::MeshMismatch {
                expected: options.mesh().logical_mesh().clone(),
                actual: mesh.clone(),
            }
            .into());
        }

        let boundary_mapping = lowered_module.boundary_mapping().clone();
        for (mapping, donation) in
            boundary_mapping.input_mapping()[lowered_capture_count..].iter().zip(donation_flags.iter_mut())
        {
            if mapping.is_none() {
                *donation = false;
            }
        }

        let executable_input_shardings = boundary_mapping.executable_input_shardings(inputs.shardings.as_slice())?;

        let kernel_execution_key = self.kernel_execution_key(program, options.mesh(), target_platforms)?;
        let has_native_peer_call = kernel_execution_key.is_some()
            && self.emits_custom_call(program, target_platforms, |operation| {
                operation.attributes().iter().any(|(name, _)| name == PEER_COUNTERS_ATTRIBUTE)
            });

        let invocation = InvocationMetadata::new(
            compilation_options,
            options.mesh().clone(),
            inputs.types.into(),
            outputs.types.into(),
            outputs.shardings.into(),
            Some(outputs.open.into()),
            outputs.committed.into(),
            lowered_capture_count,
            output_count,
            reference_states.into(),
            boundary_mapping,
            lowered_module.runtime_requirements().into(),
            donation_flags.into(),
            executable_input_shardings.into(),
            outputs.device_assignment,
            kernel_execution_key,
        )
        .with_native_peer_call(has_native_peer_call)
        .with_kernel_runtimes(kernel_runtimes)
        .with_automatic_layouts(options.automatic_input_layouts().into(), options.automatic_output_layouts().into());

        Ok(LoweredProgram::new(lowered_module, invocation, inputs.session_constants.into()))
    }

    /// Validates the data-derived dimensions of `program`. Data-derived dimensions need finite bounds, and their
    /// consumers must keep padding unobservable. Both are checked only in the regions emitted for `target_platforms`,
    /// so dormant rules, zero-iteration scans, and composite bodies replaced on every target platform are skipped.
    fn validate_data_derived_dimensions(
        &self,
        program: &FlatProgram<Session>,
        target_platforms: &[String],
    ) -> Result<(), Error> {
        let mut seen = HashSet::new();
        let mut regions = Vec::new();
        for platform in target_platforms {
            for region in program.entry_region_ref().emitted_regions(
                Some(platform.as_str()),
                self.lowering_rules(),
                CallTraversal::Enter,
            ) {
                if seen.insert(region.id()) {
                    regions.push(region);
                }
            }
        }

        let mut data_derived_dimensions = HashSet::new();
        for region in &regions {
            for instruction in region.instructions() {
                // The dimensions that an exported function defines in its outputs are computed by that function,
                // so a call derives them from data, like `dimension_from_scalar`.
                if let Operation::ExportedCall(operation) = instruction.operation() {
                    data_derived_dimensions.extend(operation.defined_type_identities().iter().cloned());
                }

                if let Some(operation) = instruction.operation().projected_payload::<DimensionFromScalarOperation>() {
                    // A static output defines no identity and is checked against its extent.
                    let Some(variable) = operation.output_type().variable() else {
                        continue;
                    };

                    if variable.bounds().upper().is_none() {
                        return Err(ProgramError::InvalidArgument {
                            message: format!(
                                "data-derived dimension `{}` with bounds {} needs a finite upper bound \
                                 for XLA compilation",
                                variable,
                                variable.bounds(),
                            ),
                        }
                        .into());
                    }

                    data_derived_dimensions.insert(variable.clone());
                }
            }
        }

        if data_derived_dimensions.is_empty() {
            return Ok(());
        }

        // Propagates tainted dimension identities at matching axis positions from `source` to `target` (skipping the
        // leading `source_axis_offset` / `target_axis_offset` axes for stacked `scan` sequences and outputs).
        let propagate_type_identities =
            |source: &Type,
             source_axis_offset: usize,
             target: &Type,
             target_axis_offset: usize,
             tainted: &mut HashSet<DimensionVariable>| {
                match (source, target) {
                    (Type::Array(source), Type::Array(target)) => {
                        let source_dimensions = source.shape().dimensions().get(source_axis_offset..).unwrap_or(&[]);
                        let target_dimensions = target.shape().dimensions().get(target_axis_offset..).unwrap_or(&[]);
                        for (source_dimension, target_dimension) in source_dimensions.iter().zip(target_dimensions) {
                            if let (Some(source_variable), Some(target_variable)) =
                                (source_dimension.variable(), target_dimension.variable())
                                && tainted.contains(source_variable)
                            {
                                tainted.insert(target_variable.clone());
                            }
                        }
                    }
                    (Type::Dimension(source), Type::Dimension(target))
                        if source_axis_offset == 0 && target_axis_offset == 0 =>
                    {
                        if let (Some(source_variable), Some(target_variable)) = (source.variable(), target.variable())
                            && tainted.contains(source_variable)
                        {
                            tainted.insert(target_variable.clone());
                        }
                    }
                    _ => {}
                }
            };

        // Dimension arithmetic and region boundaries (e.g., `call`, `condition`, `while`, and `scan`, whose formal
        // region inputs and fresh caller-owned result identities may be distinct nominal `DimensionVariable`s) produce
        // fresh identities. Track them until no new data-derived dimension is found, then check that each consumer
        // keeps bounded dynamic padding unobservable.
        loop {
            let count = data_derived_dimensions.len();
            for region in &regions {
                for instruction in region.instructions() {
                    match instruction.operation() {
                        Operation::Call(_)
                        | Operation::Composite(_)
                        | Operation::LiftedComposite(_)
                        | Operation::LinearCall(_)
                        | Operation::Rematerialize(_) => {
                            if let Some(&callee_id) = instruction.regions().first()
                                && seen.contains(&callee_id)
                                && let Ok(callee) = region.with_id(callee_id)
                                && callee.input_ids().len() == instruction.inputs().len()
                                && callee.output_ids().len() == instruction.outputs().len()
                            {
                                for (caller_input, callee_input) in instruction.inputs().iter().zip(callee.input_ids())
                                {
                                    propagate_type_identities(
                                        region.atoms()[caller_input.index()].r#type().as_ref(),
                                        0,
                                        callee.atoms()[callee_input.index()].r#type().as_ref(),
                                        0,
                                        &mut data_derived_dimensions,
                                    );
                                }

                                for (callee_output, caller_output) in
                                    callee.output_ids().iter().zip(instruction.outputs())
                                {
                                    propagate_type_identities(
                                        callee.atoms()[callee_output.index()].r#type().as_ref(),
                                        0,
                                        region.atoms()[caller_output.index()].r#type().as_ref(),
                                        0,
                                        &mut data_derived_dimensions,
                                    );
                                }
                            }
                        }
                        Operation::Condition(_) => {
                            let caller_inputs = instruction.inputs().get(1..).unwrap_or(&[]);
                            for &branch_id in instruction.regions() {
                                if seen.contains(&branch_id)
                                    && let Ok(branch) = region.with_id(branch_id)
                                {
                                    for (caller_input, branch_input) in caller_inputs.iter().zip(branch.input_ids()) {
                                        propagate_type_identities(
                                            region.atoms()[caller_input.index()].r#type().as_ref(),
                                            0,
                                            branch.atoms()[branch_input.index()].r#type().as_ref(),
                                            0,
                                            &mut data_derived_dimensions,
                                        );
                                    }

                                    for (branch_output, caller_output) in
                                        branch.output_ids().iter().zip(instruction.outputs())
                                    {
                                        propagate_type_identities(
                                            branch.atoms()[branch_output.index()].r#type().as_ref(),
                                            0,
                                            region.atoms()[caller_output.index()].r#type().as_ref(),
                                            0,
                                            &mut data_derived_dimensions,
                                        );
                                    }
                                }
                            }
                        }
                        Operation::While(_) => {
                            for (region_index, &attached_id) in instruction.regions().iter().enumerate() {
                                if seen.contains(&attached_id)
                                    && let Ok(attached) = region.with_id(attached_id)
                                {
                                    for (caller_input, attached_input) in
                                        instruction.inputs().iter().zip(attached.input_ids())
                                    {
                                        propagate_type_identities(
                                            region.atoms()[caller_input.index()].r#type().as_ref(),
                                            0,
                                            attached.atoms()[attached_input.index()].r#type().as_ref(),
                                            0,
                                            &mut data_derived_dimensions,
                                        );
                                    }

                                    if region_index == 1 {
                                        for (body_output, caller_output) in
                                            attached.output_ids().iter().zip(instruction.outputs())
                                        {
                                            propagate_type_identities(
                                                attached.atoms()[body_output.index()].r#type().as_ref(),
                                                0,
                                                region.atoms()[caller_output.index()].r#type().as_ref(),
                                                0,
                                                &mut data_derived_dimensions,
                                            );
                                        }
                                    }
                                }
                            }
                        }
                        Operation::Scan(scan) => {
                            if let Some(&body_id) = instruction.regions().first()
                                && seen.contains(&body_id)
                                && let Ok(body) = region.with_id(body_id)
                            {
                                let carry_count = scan.carry_count();

                                // Body inputs are `[iteration_index, carries..., sequence_slices...]`.
                                for (index, (caller_input, body_input)) in
                                    instruction.inputs().iter().zip(body.input_ids().iter().skip(1)).enumerate()
                                {
                                    let source_axis_offset = usize::from(index >= carry_count);
                                    propagate_type_identities(
                                        region.atoms()[caller_input.index()].r#type().as_ref(),
                                        source_axis_offset,
                                        body.atoms()[body_input.index()].r#type().as_ref(),
                                        0,
                                        &mut data_derived_dimensions,
                                    );
                                }

                                for (index, (body_output, caller_output)) in
                                    body.output_ids().iter().zip(instruction.outputs()).enumerate()
                                {
                                    let target_axis_offset = usize::from(index >= carry_count);
                                    propagate_type_identities(
                                        body.atoms()[body_output.index()].r#type().as_ref(),
                                        0,
                                        region.atoms()[caller_output.index()].r#type().as_ref(),
                                        target_axis_offset,
                                        &mut data_derived_dimensions,
                                    );
                                }
                            }
                        }
                        _ => {}
                    }

                    if !instruction.inputs().iter().any(|input| {
                        region.atoms()[input.index()]
                            .r#type()
                            .identities()
                            .any(|(_, identity)| data_derived_dimensions.contains(identity))
                    }) {
                        continue;
                    }

                    for output in instruction.outputs() {
                        // A static output defines no identity, like the static output of `dimension_from_scalar` above.
                        if let Type::Dimension(r#type) = region.atoms()[output.index()].r#type().as_ref()
                            && let Some(variable) = r#type.variable()
                        {
                            data_derived_dimensions.insert(variable.clone());
                        }
                    }
                }
            }

            if data_derived_dimensions.len() == count {
                break;
            }
        }

        for region in &regions {
            for instruction in region.instructions() {
                let consumes_data_derived_extent =
                    instruction.inputs().iter().chain(instruction.outputs()).any(|atom| {
                        region.atoms()[atom.index()]
                            .r#type()
                            .identities()
                            .any(|(_, identity)| data_derived_dimensions.contains(identity))
                    });

                if consumes_data_derived_extent {
                    instruction.operation().validate_data_derived_dimension_use()?;
                }
            }
        }

        Ok(())
    }

    /// Validates that the mesh and the dispatch of `options` admit the external `reference_states` of a program.
    /// The rules that depend on the types of the states are checked with the input boundary.
    fn validate_reference_state_options(
        &self,
        reference_states: &[ExternalReferenceBinding],
        options: &CompilationOptions,
    ) -> Result<(), Error> {
        if reference_states.is_empty() {
            return Ok(());
        }

        // Each process binds, executes, and commits only its addressable shards of a reference, so a mesh that spans
        // processes is admitted as long as this process participates in it, as `Target::is_participating_mesh` checks.
        if !self.target()?.is_participating_mesh(options.mesh()) {
            return Err(Error::Compilation(CompilationError::UnsupportedReferenceAbi {
                reason:
                    "external reference state requires a mesh of devices that this client sees under the processes \
                     that own them, at least one of which this process addresses"
                        .to_string(),
            }));
        }

        if options.input_extent_bucketing().is_some() {
            return Err(Error::Compilation(CompilationError::UnsupportedReferenceAbi {
                reason: "external reference inputs do not support input-extent bucketing".to_string(),
            }));
        }

        Ok(())
    }

    /// Returns whether Shardy partitions the executable of `program` over the devices of `mesh`, after validating that
    /// the placement requests of the program can be honored that way. The alternative is one fully replicated replica
    /// of the executable per device. Shardy rejects bounded dynamic tensors anywhere in the module, not only at the
    /// computation boundary, so a program whose boundary is static but whose interior derives a dynamic extent through
    /// a gateway operation still has to take the replica path. This is why every lowered region is inspected instead
    /// of just the boundary types, which it already subsumes. A target whose plugin cannot compile with Shardy (i.e.,
    /// `supports_shardy` is `false`) takes that path for every program, and only on a single device, where lowering
    /// can drop every sharding constraint. The regions are those that lowering emits across `target_platforms`.
    fn uses_shardy_partitioner(
        &self,
        program: &FlatProgram<Session>,
        mesh: &DeviceMesh,
        supports_shardy: bool,
        target_platforms: &[String],
    ) -> Result<bool, Error> {
        let target = self.target()?;
        if !supports_shardy && mesh.devices().len() != 1 {
            return Err(Error::Compilation(CompilationError::InvalidOptions {
                reason: format!(
                    "a single-device mesh is required because the plugin for platform `{}` cannot compile with Shardy",
                    target.platform_name(),
                ),
            }));
        }

        // Collect the unique regions emitted across `target_platforms` once so static-shape checking, placement
        // validation, and `shard_map` detection all inspect the same emitted regions.
        let mut seen = HashSet::new();
        let mut regions = Vec::new();
        for platform in target_platforms {
            for region in program.entry_region_ref().emitted_regions(
                Some(platform.as_str()),
                self.lowering_rules(),
                CallTraversal::Enter,
            ) {
                if seen.insert(region.id()) {
                    regions.push(region);
                }
            }
        }

        // Check whether every array type in every emitted region has a static shape. First-class atoms of dimension
        // type lower to ordinary scalars and are ignored. Dynamically shaped reference referents count as dynamic so
        // partitioner selection stays sound even before reference rejection runs. Imported `exported_call` modules
        // count too, including internal dynamic tensors behind static boundaries.
        let only_static = regions.iter().try_fold(true, |only_static, region| -> Result<bool, Error> {
            if !only_static {
                return Ok(false);
            }

            let static_atoms = region.atoms().iter().all(|atom| match atom.r#type().as_ref() {
                Type::Array(array_type) => array_type.static_shape().is_some(),
                Type::Dimension(_) => true,
                Type::Reference(reference_type) => reference_type.referent().static_shape().is_some(),
            });

            if !static_atoms {
                return Ok(false);
            }

            for instruction in region.instructions() {
                if let Operation::ExportedCall(operation) = instruction.operation() {
                    let function = operation.function();
                    let static_boundary = function
                        .input_types()
                        .iter()
                        .chain(function.output_types())
                        .all(|r#type| r#type.static_shape().is_some());
                    if !static_boundary || function.module_shardings()?.has_dynamic_tensors() {
                        return Ok(false);
                    }
                }
            }

            Ok(true)
        })?;

        let use_shardy_partitioner = supports_shardy && only_static;

        // Validate every emitted `place` target and `call` boundary against `mesh` before placing any retained arrays.
        // Sources are not validated because the forward program moves nothing to them. Without Shardy on more than one
        // device, replicas cannot enforce non-replicated splits.
        for region in &regions {
            for instruction in region.instructions() {
                if let Some(call) = instruction.operation().projected_payload::<CallOperation<Type>>() {
                    if let Some(call_mesh) = call.mesh()
                        && (call_mesh.devices() != mesh.devices()
                            || !call_mesh.logical_mesh().has_same_topology(mesh.logical_mesh()))
                    {
                        return Err(Error::Compilation(CompilationError::CalleeMeshMismatch {
                            callee: call_mesh.clone(),
                            program_mesh: mesh.clone(),
                        }));
                    }
                    if !use_shardy_partitioner && mesh.devices().len() > 1 {
                        let callee = region.with_id(instruction.regions()[0])?;
                        let mut shardings = Vec::new();
                        for (index, (input, declared)) in
                            instruction.inputs().iter().zip(callee.input_types().iter()).enumerate()
                        {
                            if let Type::Array(actual) = region.atoms()[input.index()].r#type().as_ref()
                                && let Some(sharding) = call.boundary_input_sharding(index, actual, declared)
                            {
                                shardings.push(sharding.without_auto_reduction_axes());
                            }
                        }
                        shardings.extend(
                            (0..instruction.outputs().len()).filter_map(|index| call.output_sharding(index).cloned()),
                        );
                        for sharding in &shardings {
                            if !sharding.with_unconstrained_dimensions_replicated().is_replicated() {
                                return Err(Error::Lowering(LoweringError::UnsupportedOperation {
                                    operation: CALL_OPERATION_NAME.to_string(),
                                    reason: "bounded dynamic multi-device programs currently require fully replicated \
                                             boundary shardings of called functions because Shardy rejects dynamic \
                                             tensors"
                                        .to_string(),
                                }));
                            }
                        }
                    }
                    continue;
                }
                let Some(place) = instruction.operation().projected_payload::<PlaceOperation>() else {
                    continue;
                };
                match place.target() {
                    Some(PlacementRequest::Device { device, .. }) if mesh.devices() != [*device] => {
                        return Err(Error::Compilation(CompilationError::PlacementDeviceMismatch {
                            device: *device,
                            program_mesh: mesh.clone(),
                        }));
                    }
                    Some(PlacementRequest::Resolved(placement)) => {
                        let placement_mesh = placement.mesh();
                        if placement_mesh.devices() != mesh.devices()
                            || !placement_mesh.logical_mesh().has_same_topology(mesh.logical_mesh())
                        {
                            return Err(Error::Compilation(CompilationError::PlacementMeshMismatch {
                                target: placement_mesh.clone(),
                                program_mesh: mesh.clone(),
                            }));
                        }
                        if !use_shardy_partitioner
                            && mesh.devices().len() > 1
                            && !placement.sharding().with_unconstrained_dimensions_replicated().is_replicated()
                        {
                            return Err(Error::Lowering(LoweringError::UnsupportedOperation {
                                operation: PLACE_OPERATION_NAME.to_string(),
                                reason: "bounded dynamic multi-device programs currently require fully replicated \
                                         placement targets because Shardy rejects dynamic tensors"
                                    .to_string(),
                            }));
                        }
                    }
                    Some(PlacementRequest::Device { .. } | PlacementRequest::InPlace { .. }) | None => {}
                }
            }
        }

        // A `shard_map` body only ever has static boundary types, so it can coexist with dynamic tensors staged
        // elsewhere in the same program. Its `sdy.manual_computation` lowering (or an imported exported module
        // containing one) is meaningless without Shardy on any device count, and bounded dynamic tensors force Shardy
        // off for the whole module.
        if !use_shardy_partitioner {
            for region in &regions {
                for instruction in region.instructions() {
                    let has_shard_map = match instruction.operation() {
                        Operation::ShardMap(_) => true,
                        Operation::ExportedCall(operation) => {
                            operation.function().module_shardings()?.has_manual_computation()
                        }
                        _ => false,
                    };

                    if has_shard_map {
                        return Err(Error::Lowering(LoweringError::UnsupportedOperation {
                            operation: SHARD_MAP_OPERATION_NAME.to_string(),
                            reason: if supports_shardy {
                                "bounded dynamic programs cannot contain `shard_map` regions because \
                                 `sdy.manual_computation` requires the Shardy partitioner"
                                    .to_string()
                            } else {
                                format!(
                                    "platform `{}` cannot run `shard_map` regions because `sdy.manual_computation` \
                                     requires the Shardy partitioner",
                                    target.platform_name(),
                                )
                            },
                        }));
                    }
                }
            }
        }

        Ok(use_shardy_partitioner)
    }

    /// Resolves the types and the placements of the inputs of the executable of `program`, which are its
    /// captures, the arrays of its session constants, and its public inputs, in that order, and admits its external
    /// `reference_states`, each of which enters the executable through one of these inputs. The types, input sharding
    /// overrides, and reference states are validated before any session constant is placed on the mesh, which can copy
    /// its buffers. Executable inputs are placed as their runtime arrays are, or as an input override requests,
    /// including over auto mesh axes that their types never record. A runtime placement drops a pending reduction over
    /// those axes, which no value of the program can carry, whereas an input override, which states the placement with
    /// which the input arrives, keeps it. An input that the executable never reads has no executable slot, so its
    /// placement is neither resolved nor validated, whatever its runtime array is (e.g., split unevenly, or of another
    /// client), and it is annotated replicated, which disappears from the signature with that input. `unread_inputs`
    /// flags the public inputs that the executable does not take, and `target_platforms` selects the regions that
    /// lowering emits.
    #[allow(clippy::too_many_arguments)]
    fn resolve_input_boundary(
        &self,
        program: &FlatProgram<Session>,
        capture_count: usize,
        output_count: usize,
        reference_states: &[ExternalReferenceBinding],
        unread_inputs: &[bool],
        options: &CompilationOptions,
        target_platforms: &[String],
    ) -> Result<LogicalInputBoundary, Error> {
        let target = self.target()?;
        let mesh = options.mesh().logical_mesh();

        // Hidden input slots are assigned from the union of session constants emitted across `target_platforms`, in
        // platform order, matching `ProgramLoweringExtension::to_mlir` exactly. Each constant supplies its declared
        // type.
        let constants = ProgramSessionConstants::union(target_platforms.iter().map(|platform| {
            let analysis = RegionReadAnalysis::new(Some(platform.as_str()), self.lowering_rules());
            let regions = analysis.emitted_regions(program.entry_region_ref(), CallTraversal::Enter);
            ProgramSessionConstants::from_regions(regions, analysis)
        }))
        .into_inputs();

        let program_input_types = program.input_types();
        let (capture_types, public_input_types) = program_input_types.split_at(capture_count);
        let types = capture_types
            .iter()
            .map(|r#type| <&ArrayType>::try_from(r#type).cloned())
            .chain(constants.iter().map(|constant| Ok(constant.r#type().into_owned())))
            .chain(public_input_types.iter().map(|r#type| <&ArrayType>::try_from(r#type).cloned()))
            .collect::<Result<Vec<_>, _>>()
            .map_err(ProgramError::from)?;
        let lowered_capture_count = capture_count + constants.len();

        let reference_state_indices = InvocationMetadata::reference_state_input_indices(
            reference_states,
            &types,
            lowered_capture_count,
            output_count,
            program.output_count(),
        )?;

        for &index in &reference_state_indices {
            if let Some(sharding) = types[index].sharding()
                && !sharding.mesh().has_same_topology(mesh)
            {
                return Err(
                    ShardingError::MeshMismatch { expected: mesh.clone(), actual: sharding.mesh().clone() }.into()
                );
            }
        }

        // A public input that the executable takes arrives over the mesh of the program, so a type that declares it
        // over a mesh of another topology is rejected here. Lowering would reject it too, but with an error that
        // depends on which input declares its mesh first.
        for (array_type, &unread) in types[lowered_capture_count..].iter().zip(unread_inputs) {
            if !unread
                && let Some(sharding) = array_type.sharding()
                && !sharding.mesh().has_same_topology(mesh)
            {
                return Err(
                    ShardingError::MeshMismatch { expected: mesh.clone(), actual: sharding.mesh().clone() }.into()
                );
            }
        }

        // Validate explicit input sharding overrides on every lowering path (including `lower_program`) before placing
        // any session constants.
        if let Some(input_shardings) = options.input_shardings() {
            if reference_state_indices.iter().any(|&index| index >= lowered_capture_count) {
                return Err(Error::Compilation(CompilationError::UnsupportedReferenceAbi {
                    reason: "external reference inputs do not support explicit input shardings".to_string(),
                }));
            }

            let public_input_types = &types[lowered_capture_count..];
            if input_shardings.len() != public_input_types.len() {
                return Err(Error::Compilation(CompilationError::ShardingCountMismatch {
                    side: BoundarySide::Input,
                    expected: public_input_types.len(),
                    actual: input_shardings.len(),
                }));
            }

            for (array_type, sharding) in public_input_types.iter().zip(input_shardings) {
                if sharding.rank() != array_type.rank() {
                    return Err(ShardingError::ShardingRankMismatch {
                        sharding_rank: sharding.rank(),
                        array_rank: array_type.rank(),
                    }
                    .into());
                }

                if !sharding.mesh().has_same_topology(mesh) {
                    return Err(ShardingError::MeshMismatch {
                        expected: mesh.clone(),
                        actual: sharding.mesh().clone(),
                    }
                    .into());
                }
            }
        }

        // The placed array of each constant supplies its buffers and its runtime sharding. A host constant is uploaded
        // onto the mesh of the program first, once for every program on that mesh.
        let session_constants = constants
            .iter()
            .map(|source| Ok(SessionConstantBinding::new(source, source.placed(self, options.mesh())?)))
            .collect::<Result<Vec<_>, Error>>()?;

        // Intersect unread masks across target platforms, matching `entry_boundary` in `lowering::programs`.
        let unread_logical_inputs = target_platforms
            .iter()
            .map(|platform| {
                program.unread_logical_inputs(
                    &types,
                    lowered_capture_count,
                    session_constants.len(),
                    unread_inputs,
                    &reference_state_indices,
                    RegionReadAnalysis::new(Some(platform.as_str()), self.lowering_rules()),
                )
            })
            .reduce(|mut all, unread| {
                for (all, unread) in all.iter_mut().zip(unread) {
                    *all &= unread;
                }
                all
            })
            .unwrap_or_default();

        let shardings = types
            .iter()
            .enumerate()
            .map(|(index, array_type)| {
                if unread_logical_inputs[index] {
                    return Ok(Sharding::replicated(mesh.clone(), array_type.rank()));
                }

                let placement = if index < capture_count {
                    options.capture_placements().and_then(|placements| placements.get(index).cloned().flatten())
                } else if index < lowered_capture_count {
                    let constant_index = index - capture_count;
                    let binding = &session_constants[constant_index];
                    let input = binding.input();
                    input.validate_client(self.client())?;
                    let expected = input.sharding().without_auto_reduction_axes();
                    validate_input_reduction(input.sharding(), &expected, index, lowered_capture_count)?;
                    let description = format!("retained array #{constant_index}");
                    Some(capture_sharding(&description, &binding.source().r#type(), input.sharding(), mesh)?)
                } else {
                    let index = index - lowered_capture_count;
                    if let Some(sharding) = options.input_shardings().and_then(|shardings| shardings.get(index)) {
                        return Ok(sharding.clone());
                    }
                    options.input_placements().and_then(|placements| placements.get(index).cloned().flatten())
                };

                match placement {
                    Some(placement) => Ok(placement.without_auto_reduction_axes()),
                    None => Ok(CallOperation::declared_input_sharding(array_type, mesh)),
                }
            })
            .collect::<Result<Vec<_>, Error>>()?;

        // The executable expects the buffers of every input to be split evenly, so an input that a placement splits
        // unevenly is rejected here rather than when execution launches.
        for (index, (array_type, sharding)) in types.iter().zip(&shardings).enumerate() {
            let position = if index < capture_count {
                BoundaryPosition::Capture(index)
            } else if index < lowered_capture_count {
                BoundaryPosition::RetainedArray(index - capture_count)
            } else {
                BoundaryPosition::Input(index - lowered_capture_count)
            };

            validate_even_sharding(sharding, array_type, position)?;
        }

        for &index in &reference_state_indices {
            if types[index].static_shape().is_some() {
                continue;
            }

            if !shardings[index].is_replicated() {
                return Err(Error::Compilation(CompilationError::UnsupportedReferenceAbi {
                    reason: format!("bounded dynamic external state input {index} must use replicated sharding"),
                }));
            }

            // Bounded dynamic inputs are padded through host copies, which have not been verified across processes.
            if !target.is_fully_addressable_single_process_mesh(options.mesh()) {
                return Err(Error::Compilation(CompilationError::UnsupportedReferenceAbi {
                    reason: format!(
                        "bounded dynamic external state input {index} requires a fully addressable single-process mesh",
                    ),
                }));
            }
        }

        Ok(LogicalInputBoundary {
            session_constants,
            source_capture_count: capture_count,
            types,
            shardings,
            reference_state_indices,
        })
    }

    /// Resolves the types, the placements, and the commitment of the outputs of the executable of `program`, which
    /// are its `output_count` public outputs followed by the final states of its mutated `reference_states`. A public
    /// output that a `place` in the entry region or in the callee of a `call` produces, directly or through operations
    /// that return its value and placement unchanged, has the placement of its target, which states the placement along
    /// every mesh axis, and one that returns an input in the same way is placed where that input enters the executable.
    /// Its type drops the auto mesh axes of that placement, and its output has no executable buffer whose placement the
    /// compiler could report when it has the zero data type, so the placement is carried to the boundary instead.
    /// Outputs follow the output override first, then the placement from the program, both including over auto mesh
    /// axes, and otherwise their types. The StableHLO export of traced programs follows the same rule. Every public
    /// output of a function that requests a placement explicitly anywhere is committed to its devices by every
    /// execution, which makes this a property of the whole function rather than of the outputs that the request
    /// reaches. The function requests a placement through an input or output sharding override, or through a `place`
    /// with a target or a `constrain_sharding` in any region that lowering emits. Every output of a function compiled
    /// for more than one device is committed as well, including its hidden reference states, whereas a function that is
    /// compiled for a single device leaves its outputs to the other rules. Every public output of a function compiled
    /// for a named mesh (i.e., `function_mesh`) is committed too. Other outputs are committed when a public input of an
    /// execution is. The arrays that a function captures never commit its outputs, committed or not. Eager operations
    /// and compiled reshards set the commitment of their outputs themselves, so these flags do not reach them.
    #[allow(clippy::too_many_arguments)]
    fn resolve_output_boundary(
        &self,
        program: &FlatProgram<Session>,
        output_count: usize,
        inputs: &LogicalInputBoundary,
        reference_states: &[ExternalReferenceBinding],
        options: &CompilationOptions,
        function_mesh: bool,
        use_shardy_partitioner: bool,
        target_platforms: &[String],
    ) -> Result<LogicalOutputBoundary, Error> {
        let mesh = options.mesh().logical_mesh();
        let mut output_types = program.output_types()[..output_count].to_vec();

        apply_shardings(output_types.iter_mut(), options.output_shardings(), BoundarySide::Output)?;

        let mut types = output_types
            .iter()
            .map(|r#type| <&ArrayType>::try_from(r#type).cloned())
            .collect::<Result<Vec<_>, _>>()
            .map_err(ProgramError::from)?;

        // The inputs of the program are its captures and its public inputs, between which the executable receives the
        // arrays of session constants.
        let constant_shardings = inputs
            .session_constants
            .iter()
            .enumerate()
            .map(|(index, binding)| (binding.source(), &inputs.shardings[inputs.source_capture_count + index]))
            .collect::<HashMap<_, _>>();
        let sharding_sources =
            program.output_sharding_sources(output_count, |constant| constant_shardings[constant].clone());
        let program_input_shardings = inputs.shardings[..inputs.source_capture_count]
            .iter()
            .chain(&inputs.shardings[inputs.capture_count()..])
            .cloned()
            .map(Some)
            .collect::<Vec<_>>();

        // An output without a placement is replicated. These are the output annotations that lowering emits, and an
        // output is never left without one, which would let the compiler place it differently (e.g., as the output of
        // a `shard_map` that it is derived from) than execution expects.
        let annotations =
            entry_output_shardings(&types, options.output_shardings(), &sharding_sources, &program_input_shardings)?
                .into_iter()
                .zip(&types)
                .map(|(sharding, array_type)| {
                    sharding.unwrap_or_else(|| Sharding::replicated(mesh.clone(), array_type.shape().rank()))
                })
                .collect::<Vec<_>>();

        // The executable returns its outputs split evenly as well, so an output that its annotation splits unevenly
        // could not be reconstructed with its runtime placement. Hidden reference states are placed as their inputs.
        for (index, (array_type, sharding)) in types.iter().zip(&annotations).enumerate() {
            validate_even_sharding(sharding, array_type, BoundaryPosition::Output(index))?;
        }

        // Reconstruct the outputs with the placements of their executable annotations, preserving authored
        // unconstrained dimensions in runtime metadata (which are represented with replicated buffers).
        let mut shardings = annotations
            .iter()
            .zip(&types)
            .enumerate()
            .map(|(index, (annotation, array_type))| {
                // An anonymous singleton can omit a requested unconstrained sharding from its array type.
                // Keep the unclosed placement of an explicit request or of an input that the output forwards.
                let requested = options.output_shardings().map(|shardings| &shardings[index]).or_else(|| {
                    match &sharding_sources[index] {
                        Some(OutputShardingSource::Determined(sharding)) => Some(sharding),
                        Some(OutputShardingSource::Input(index)) => {
                            program_input_shardings.get(*index).and_then(Option::as_ref)
                        }
                        None => None,
                    }
                });

                let Some(declaration) = array_type.sharding().or(requested) else {
                    return Ok(annotation.clone());
                };

                if !declaration.dimensions().contains(&ShardingDimension::Unconstrained) {
                    return Ok(annotation.clone());
                }

                let dimensions = annotation
                    .dimensions()
                    .iter()
                    .zip(declaration.dimensions())
                    .map(|(dimension, declared)| match declared {
                        ShardingDimension::Unconstrained => ShardingDimension::Unconstrained,
                        _ => dimension.clone(),
                    })
                    .collect();

                Ok(annotation.with_dimensions(dimensions)?)
            })
            .collect::<Result<Vec<_>, Error>>()?;

        // Public outputs without an override leave their placement over auto mesh axes to the compiler, and
        // compilation reads that placement back from the executable. The StableHLO export of traced programs makes the
        // same decision. Hidden reference states are always placed as declared, and so is every output of a program
        // that runs as replicas without Shardy.
        let public_open_outputs = entry_outputs_with_compiler_chosen_placement(
            &types,
            options.output_shardings(),
            &sharding_sources,
            &annotations.iter().cloned().map(Some).collect::<Vec<_>>(),
        );

        // Mutated bindings cover the hidden output suffix in order, as their admission validated. Derive both the
        // hidden state type and its placement from the same input binding in one pass.
        for (state, &index) in reference_states.iter().zip(&inputs.reference_state_indices) {
            if state.is_mutated() {
                types.push(inputs.types[index].clone());
                shardings.push(inputs.shardings[index].clone());
            }
        }

        let open = (0..types.len())
            .map(|index| use_shardy_partitioner && index < output_count && public_open_outputs[index])
            .collect::<Vec<_>>();

        let has_sharding_override = options
            .input_shardings()
            .into_iter()
            .flatten()
            .chain(options.output_shardings().into_iter().flatten())
            .next()
            .is_some();

        let any_placement_request = |includes_memory_requests| {
            has_sharding_override
                || target_platforms.iter().any(|platform| {
                    program.has_placement_requests(
                        Some(platform.as_str()),
                        self.lowering_rules(),
                        includes_memory_requests,
                    )
                })
        };

        let commits_public_outputs = commits_public_outputs(options.mesh(), function_mesh, any_placement_request(true));
        let runs_on_multiple_devices = options.mesh().devices().len() > 1;
        let committed = (0..types.len())
            .map(|index| runs_on_multiple_devices || index < output_count && commits_public_outputs)
            .collect::<Vec<_>>();

        let device_assignment = if mesh.is_named() || any_placement_request(false) {
            OutputDeviceAssignment::Fixed
        } else {
            OutputDeviceAssignment::FromCaller
        };

        Ok(LogicalOutputBoundary { types, shardings, open, committed, device_assignment })
    }

    /// Returns the session's [`KernelExecutionKey`] for `mesh` if lowering `program` for `target_platforms` embeds
    /// kernels in the module, or [`None`] otherwise.
    fn kernel_execution_key(
        &self,
        program: &FlatProgram<Session>,
        mesh: &DeviceMesh,
        target_platforms: &[String],
    ) -> Result<Option<KernelExecutionKey>, Error> {
        let target = self.target()?;

        if !self.emits_custom_call(program, target_platforms, CustomCallOperation::has_kernel_attribute) {
            return Ok(None);
        }

        Ok(Some(KernelExecutionFacts::from_target(target, mesh)?.execution_key()?))
    }

    /// Returns whether lowering `program` for `target_platforms` emits a custom call that satisfies `predicate`.
    fn emits_custom_call(
        &self,
        program: &FlatProgram<Session>,
        target_platforms: &[String],
        predicate: impl Fn(&CustomCallOperation) -> bool,
    ) -> bool {
        target_platforms.iter().any(|platform| {
            program
                .entry_region_ref()
                .emitted_regions(Some(platform.as_str()), self.lowering_rules(), CallTraversal::Enter)
                .any(|region| {
                    region.instructions().iter().any(|instruction| match instruction.operation() {
                        Operation::CustomCall(operation) | Operation::Array(ArrayOperation::CustomCall(operation)) => {
                            predicate(operation)
                        }
                        _ => false,
                    })
                })
        })
    }
}

impl CompilationDomain for Session {
    type DispatchKey = DispatchKey;
    type LoweredProgram = LoweredProgram;
    type CompiledProgram = CompiledProgram;
    type Options = CompilationOptions;
    type Error = Error;

    #[inline]
    fn dispatch_signature(
        inputs: DispatchInputs<'_, Self::Value>,
        options: &Self::Options,
    ) -> Result<(Self::DispatchKey, Arc<[Type]>, Option<Self::Options>), Self::Error> {
        DispatchKey::signature(inputs, options)
    }

    #[inline]
    fn dispatch_key_differences(key: &DispatchKey, retained: &DispatchKey) -> Vec<DispatchKeyDifference> {
        key.differences(retained)
    }

    #[inline]
    fn capture_placement(_options: &CompilationOptions) -> CapturePlacement {
        // Every compiled function places its captures where its call runs. Lowering takes the mesh from `options`.
        CapturePlacement::FollowCall
    }

    fn capture_constant(capture: &Value) -> Result<Option<Constant>, ProgramError> {
        // A capture follows the call of the function that captures it, so the function receives every capture whose
        // type records nothing beyond replication with a type that names no mesh, as a session constant whose array
        // lowering places only if the function uses it. Every runtime array that enters the trace of a compiled
        // function takes this route, an explicit capture and an import alike. A capture whose type records more
        // (e.g., a split over explicit mesh axes) stays an ordinary capture with its own type, and one that the
        // function cannot receive on its mesh is rejected by lowering only if the function uses it.
        let Value::Array(array) = capture else { return Ok(None) };
        let Some(captured_type) = array.r#type().captured_type() else { return Ok(None) };
        Ok(Some(Constant::Session(RetainedArray::new(array).with_declared_type(captured_type))))
    }

    fn prepare_dispatch_inputs(
        &self,
        mut inputs: Vec<Value>,
        input_types: &[Type],
        options: &CompilationOptions,
    ) -> Result<Vec<Value>, Self::Error> {
        // Bounded dynamic inputs keep their extents here. Execution pads them, because it also passes their extents.
        if options.input_extent_bucketing().is_some_and(InputExtentBucketing::has_static_shapes) {
            self.pad_inputs_to_static_bounds(&mut inputs, input_types)?;
        }
        Ok(inputs)
    }

    fn call_operation(
        call: CallOperation<Type>,
        callee: &FlatProgram<Session>,
        options: &CompilationOptions,
        dispatched: bool,
    ) -> CallOperation<Type> {
        // A `call` of a compiled function carries the boundary of that function (i.e., its sharding overrides and the
        // device mesh that the function names), because the callee cannot show it (e.g., a replicated output override
        // over auto mesh axes stages nothing, and a callee that a caller on other devices inlines no longer shows where
        // it was compiled to run). The function names its devices exactly when it requests a placement that names
        // devices (i.e., through an input or output sharding override or
        // `ProgramLoweringAnalysisExtension::has_placement_requests`), which a request that only moves a value to
        // another memory does not. Otherwise, public inputs or the enclosing caller select the devices, even for a
        // function with committed captures. A dispatcher without input overrides also keeps each input's sharding over
        // auto mesh axes, because it specializes on the placement of runtime inputs. Every call also records the mesh
        // of its function, named or not, which only an application of the call by a session reads, to run there, and
        // which a call nested in a compiled caller never reads. Core constructs the call operation once for each
        // staged function.

        // The lifted capture prefix of the callee precedes its inputs and has no overrides.
        let input_shardings = std::iter::repeat_n(None, call.capture_count())
            .chain(options.input_shardings().into_iter().flatten().cloned().map(Some))
            .collect();
        let output_shardings = options.output_shardings().into_iter().flatten().cloned().map(Some).collect();

        // No session is at hand here, so the callee is read for no target, and the pruning of the program that lowering
        // emits for its target drops the mesh of a call whose callee names devices only inside a body that the target
        // replaces.
        let has_sharding_override = options
            .input_shardings()
            .into_iter()
            .flatten()
            .chain(options.output_shardings().into_iter().flatten())
            .next()
            .is_some();
        let mesh = (has_sharding_override || callee.has_placement_requests(None, LoweringRules::builtin(), false))
            .then(|| options.mesh());

        let call = call.with_boundary(mesh, input_shardings, output_shardings).with_function_mesh(options.mesh());
        let call = if options.keep_unused() { call } else { call.with_pruned_unused_inputs() };
        if dispatched && options.input_shardings().is_none() { call.with_kept_input_placements() } else { call }
    }

    #[inline]
    fn lower(&self, staged: &StagedProgram<Self>) -> Result<LoweredProgram, Self::Error> {
        self.lower_staged_program(staged, None)
    }

    fn compile(&self, program: &LoweredProgram) -> Result<(Arc<CompiledProgram>, Vec<Value>), Self::Error> {
        // A cached executable contains no capture buffers. Materialize this lowering's hidden inputs on every
        // compile request, including cache hits.
        let session_arrays = program
            .session_constants()
            .iter()
            .map(|binding| Ok(Value::Array(binding.input().to_array(self)?)))
            .collect::<Result<Vec<_>, Error>>()?;
        let compiled = self.compilation_cache().compile(self, program)?;

        // A lowering with a profile-guided optimization policy gets its own profiling and recompilation lifecycle over
        // the executable of the cache, which keeps the plain program. A lowering that already carries a profile keeps
        // the profile that its caller chose.
        let compiled = match program.profile_guided_optimization() {
            Some(options) if !program.has_feedback_directed_profile() => {
                // A session with a policy of its own validated its client when it was built.
                if self.profile_guided_optimization().is_none() {
                    validate_profile_guided_client(self.client())?;
                }
                let guidance =
                    ProfileGuidedProgram::new(self.clone(), Arc::clone(&compiled), program.clone(), options)?;
                Arc::new(compiled.as_ref().clone().with_profile_guidance(guidance))
            }
            _ => compiled,
        };

        Ok((compiled, session_arrays))
    }

    #[inline]
    fn execute(&self, program: &CompiledProgram, inputs: Vec<Value>) -> Result<Vec<Value>, Self::Error> {
        match program.profile_guidance() {
            Some(guidance) => guidance.execute(self, inputs),
            None => {
                // A program without profile guidance starts no profiler and has nothing to tell about its submission.
                let unprofiled = None::<fn(&Session) -> Option<()>>;

                if program.requires_stateful_call() {
                    // No output reports what a call does to the references that it binds, so the call waits for the
                    // completion of its whole reference transaction.
                    return self.execute_async_with_profiler(program, inputs, unprofiled, || {}).0.r#await();
                }

                let execution = self.execute_without_references_with_profiler(program, inputs, unprofiled, || {}).0?;

                // Output arrays carry their execution fence and the effect scope tracks effectful calls, so only a
                // pure call with no outputs waits here to report its failures.
                wait_for_unobservable_execution(program, &execution)?;

                Ok(execution.into_output())
            }
        }
    }

    #[inline]
    fn execute_async(&self, program: &CompiledProgram, inputs: Vec<Value>) -> Execution<Vec<Value>, Self::Error> {
        match program.profile_guidance() {
            Some(guidance) => guidance.execute_async(self, inputs),
            None => {
                // A program without profile guidance starts no profiler and has nothing to tell about its submission.
                let unprofiled = None::<fn(&Session) -> Option<()>>;
                self.execute_async_with_profiler(program, inputs, unprofiled, || {}).0
            }
        }
    }
}

impl CompilationCacheDomain for Session {
    type CacheKey = CompilationKey;

    #[inline]
    fn compilation_key(&self, program: &Self::LoweredProgram) -> Result<Self::CacheKey, Self::Error> {
        program.compilation_key()
    }

    #[inline]
    fn compile_uncached(&self, program: &Self::LoweredProgram) -> Result<Self::CompiledProgram, Self::Error> {
        self.compile_program(program)
    }

    fn reuse_cached_program(
        &self,
        program: &Self::LoweredProgram,
        compiled: Arc<Self::CompiledProgram>,
    ) -> Result<Arc<Self::CompiledProgram>, Self::Error> {
        // Fresh compilations copy this metadata verbatim, so this rejects only reused programs whose invocation
        // contract does not match the requesting lowering (e.g., a corrupted or colliding persistent or exchanged
        // artifact). The stateful transaction trusts this metadata, so a mismatch must be caught before the first call.
        match program.invocation().incompatible_field(compiled.invocation()) {
            Some(field) => Err(Error::Compilation(CompilationError::IncompatibleExecutable {
                reason: format!("cached executable has incompatible {field}"),
            })),
            None => Ok(CompiledProgram::rebound_to(compiled, program)),
        }
    }

    #[inline]
    fn persistent_cache_key(&self, program: &Self::LoweredProgram) -> Result<Option<Vec<u8>>, Self::Error> {
        program.persistent_compilation_key().map(Some)
    }

    #[inline]
    fn supports_artifact_exchange(&self, program: &Self::LoweredProgram) -> bool {
        // Peers cannot supply native code to a private launcher, even on a shared filesystem.
        program.invocation().kernel_runtimes().is_empty()
    }

    #[inline]
    fn artifact_exchange_leader(&self, program: &Self::LoweredProgram) -> usize {
        // Returns the lowest index of a process that owns a device of the mesh of `program`, which is the exchange
        // leader of its compilation, because exactly the processes that own those devices compile it. Every one of them
        // computes the same index from the mesh, which they all share, and a program whose mesh includes a device of
        // process zero is led by process zero.
        program.invocation().mesh().devices().iter().map(Device::process_index).min().unwrap_or(0)
    }

    #[inline]
    fn serialize_program(&self, program: &Self::CompiledProgram) -> Result<Option<Vec<u8>>, Self::Error> {
        program.serialize()
    }

    #[inline]
    fn deserialize_program(
        &self,
        program: &Self::LoweredProgram,
        bytes: &[u8],
    ) -> Result<Option<Self::CompiledProgram>, Self::Error> {
        self.restore_compiled_program(program, bytes)
    }

    #[inline]
    fn encode_disk_entry<'o>(&self, entry: LocalCompilation<'o, Self>) -> Option<Cow<'o, [u8]>> {
        // Only the cache can construct this input, immediately after compiling the requested program locally.
        let key = CacheKey::load(entry.cache())?;
        Some(Cow::Owned(key.seal(Purpose::Executable, entry.key(), entry.bytes())))
    }

    #[inline]
    fn deserialize_disk_entry<'o>(
        &self,
        program: &Self::LoweredProgram,
        cache: &DiskCache,
        bytes: &'o [u8],
    ) -> Result<Option<(Self::CompiledProgram, &'o [u8])>, Self::Error> {
        let Some(key) = CacheKey::load(cache) else { return Ok(None) };
        self.restore_authenticated_program(program, &key, bytes)
    }
}

/// Logical input boundary of a program, which holds its captures, the arrays of its session constants, and its public
/// inputs, in that order.
struct LogicalInputBoundary {
    /// Binding of each session constant of the program to the array that supplies its buffers.
    session_constants: Vec<SessionConstantBinding>,

    /// Number of leading inputs that are captures of the program, which the session constants follow.
    source_capture_count: usize,

    /// Type of each logical input.
    types: Vec<ArrayType>,

    /// Placement with which each logical input enters the executable, including over auto mesh axes.
    shardings: Vec<Sharding>,

    /// Logical input index through which each external reference state of the program enters the executable.
    reference_state_indices: Vec<usize>,
}

impl LogicalInputBoundary {
    /// Returns the number of leading inputs that execution supplies, which are the captures of the program followed
    /// by the arrays of its session constants.
    fn capture_count(&self) -> usize {
        self.source_capture_count + self.session_constants.len()
    }
}

/// Logical output boundary of a program, which holds its public outputs followed by the final states of its mutated
/// external reference states.
struct LogicalOutputBoundary {
    /// Type of each logical output.
    types: Vec<ArrayType>,

    /// Placement with which execution reconstructs each logical output, including over auto mesh axes.
    shardings: Vec<Sharding>,

    /// Whether the compiler chooses the placement of each logical output over auto mesh axes.
    open: Vec<bool>,

    /// Whether executions commit each logical output whatever the commitment of their inputs.
    committed: Vec<bool>,

    /// How an invocation assigns the devices of its outputs.
    device_assignment: OutputDeviceAssignment,
}

/// Applies optional input sharding overrides to `input_type`, preserving its parameter structure. Returns `input_type`
/// unchanged when `input_shardings` is [`None`]. Call this before [`ryft_core::StagedFunction::stage`] when using the
/// generic core staging API with XLA sharding overrides by passing [`CompilationOptions::input_shardings`]. Tracing
/// must see the effective input shardings, and lowering rejects staged input types that disagree with the overrides.
/// The staging entry points in [`crate::compilation`] already apply this normalization.
///
/// # Errors
///
/// Returns an error if the number of overrides differs from the number of flat inputs, an override cannot be applied
/// to an input type, or overrides are requested for external reference inputs. The reference ABI determines the
/// effective sharding of external state, so it does not accept input sharding overrides.
///
/// # Examples
///
/// ```
/// # use ryft_core::{
/// #     ArrayType, DataType, Device, DeviceMesh, LogicalMesh, MeshAxis, MeshAxisType, Sharding, ShardingDimension,
/// # };
/// # use ryft_xla::compilation::with_input_shardings;
/// # use ryft_xla::{CompilationOptions, Type};
/// let logical_mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit)?])?;
/// let mesh = DeviceMesh::new(logical_mesh, vec![Device::new(0, 0), Device::new(1, 0)])?;
/// let sharding = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])])?;
/// let options = CompilationOptions::new(mesh).with_input_shardings(vec![sharding.clone()]);
/// let input_type = ArrayType::new_static(DataType::F32, [4]);
/// let input_types = (Type::Array(input_type.clone()),);
/// let input_types = with_input_shardings(input_types, options.input_shardings())?;
/// assert_eq!(input_types, (Type::Array(input_type.with_sharding(sharding)?),));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn with_input_shardings<InputType: Parameterized<Type>>(
    input_type: InputType,
    input_shardings: Option<&[Sharding]>,
) -> Result<InputType, Error> {
    if input_shardings.is_none() {
        return Ok(input_type);
    }

    let input_structure = input_type.parameter_structure();
    let mut input_types = input_type.into_parameters().collect::<Vec<_>>();

    apply_shardings(input_types.iter_mut(), input_shardings, BoundarySide::Input)?;

    Ok(InputType::from_parameters(input_structure, input_types).map_err(ProgramError::from)?)
}

/// Applies optional per-leaf sharding overrides to a public array IR signature, giving each overridden type its
/// override without auto mesh axes, which types never record. The runtime placement that an override requests over
/// auto mesh axes is applied by lowering instead. Input overrides must be applied before tracing, because tracers
/// carry their input types and sharding-aware operations read them. Retained dispatch applies them through
/// [`CompilationDomain::dispatch_signature`], the staging entry points of this crate apply them through
/// [`with_input_shardings`], and lowering rejects staged functions whose input types do not carry them.
/// Without overrides, the signature passes through unchecked here, and non-array boundary
/// leaves are rejected by later array-only conversions on the compile path.
///
/// # Errors
///
/// Returns [`CompilationError::UnsupportedReferenceAbi`] when input overrides are provided for a signature containing
/// an external reference input, because holder state derives its effective sharding from the compiled reference ABI.
/// Returns [`CompilationError::ShardingCountMismatch`] if the override count differs from the number of leaves, and
/// a [`TypeError`] or [`ShardingError`] if an override cannot be applied to a leaf type.
pub(super) fn apply_shardings<'t>(
    types: impl ExactSizeIterator<Item = &'t mut Type>,
    shardings: Option<&[Sharding]>,
    side: BoundarySide,
) -> Result<(), Error> {
    let Some(shardings) = shardings else {
        return Ok(());
    };

    let mut types = types.collect::<Vec<_>>();
    if side == BoundarySide::Input && types.iter().any(|r#type| r#type.is_reference()) {
        return Err(Error::Compilation(CompilationError::UnsupportedReferenceAbi {
            reason: "external reference inputs do not support explicit input shardings".to_string(),
        }));
    }

    if shardings.len() != types.len() {
        return Err(Error::Compilation(CompilationError::ShardingCountMismatch {
            side,
            expected: types.len(),
            actual: shardings.len(),
        }));
    }

    for (r#type, sharding) in types.iter_mut().zip(shardings) {
        **r#type = match &**r#type {
            Type::Array(array_type) => array_type.clone().with_sharding(sharding.without_auto_axes())?.into(),
            Type::Dimension(_) | Type::Reference(_) => {
                return Err(ProgramError::from(TypeError::invalid(format!(
                    "cannot apply an array sharding to type `{type}`",
                )))
                .into());
            }
        };
    }

    Ok(())
}

/// Returns the sharding with which the executable of a function compiled for `mesh` receives an array that the function
/// captures, an explicit capture or an array that its program imports (i.e., a session constant) alike, whose type is
/// `array_type` and whose runtime array is placed as `sharding`. A capture never decides where the function runs, and
/// the executable receives it on `mesh` as it receives a public input. A capture over a logical mesh of the topology
/// of `mesh` is received as it is placed, including over the auto mesh axes that its type does not record, so that an
/// execution only moves it onto the devices of `mesh` and never copies a capture that is already placed there. A
/// capture over a logical mesh of another topology is received replicated over `mesh` when its runtime array stores
/// what its type records as replicated, which includes a capture that is split along auto mesh axes only, which types
/// never record, and the dimensions that its type leaves unconstrained, which a runtime array stores replicated.
/// `description` names the capture in the error (e.g., `"capture #0"`).
///
/// Only the captures that survive the pruning of the staged program are resolved, so that a capture that the
/// function does not use places nothing and fails nothing. A capture over a logical mesh of another topology that the
/// function receives replicated is traced with the type that [`ArrayTypeExtension::captured_type`] gives it. For a
/// session constant, lowering binds its hidden input to the placed array before resolving that input's sharding.
///
/// # Errors
///
/// Returns [`ProgramError::InvalidArgument`] for a capture over a logical mesh of another topology whose type records
/// a placement other than replication (i.e., a split, a pending reduction, or manual variation over that mesh), which
/// the function computes with and which no placement over `mesh` can keep.
fn capture_sharding(
    description: &str,
    array_type: &ArrayType,
    sharding: &Sharding,
    mesh: &LogicalMesh,
) -> Result<Sharding, Error> {
    if sharding.mesh().has_same_topology(mesh) {
        return Ok(sharding.clone());
    }

    if !array_type
        .sharding()
        .is_none_or(|sharding| sharding.with_unconstrained_dimensions_replicated().is_replicated())
    {
        return Err(Error::from(ProgramError::InvalidArgument {
            message: format!(
                "{description} has the type `{array_type}` over a mesh of another topology than the mesh `{mesh}` \
                 that the function is compiled for, whose placement it cannot keep",
            ),
        }));
    }

    Ok(Sharding::replicated(mesh.clone(), array_type.rank()))
}

/// Returns whether every execution of a program on `mesh` commits its public outputs whatever the commitment of its
/// inputs, where `requests_placement` says whether the program requests a placement explicitly anywhere, including
/// one that only moves a value to another memory, and `function_mesh` says whether `mesh` is the mesh that the
/// function of the program was compiled for and runs on, rather than the devices of the inputs of an eager application
/// or of an eager operation. This is the case when the program requests a placement, when it runs on more than one
/// device, and when it runs on the named mesh of its function. An output of a function on a named mesh of one device
/// is therefore committed to that mesh, so combining it with a value committed to other devices is an error, as under
/// `set_mesh`. On an anonymous mesh, outputs are committed only by the other rules or by a committed public input.
///
/// This is the one owner of the rule. Compiled functions record it in
/// [`logical_committed_outputs`](InvocationMetadata::logical_committed_outputs) so that `.executable().execute`
/// commits by it. Eager call preparation reads it for the mesh on which the call runs. This gives `.call`,
/// interpretation, and calls derived by eager JVP, eager VJP, and [`batch`](ryft_core::batch) the same output
/// commitment as direct execution. A call nested in a compiled caller does not read it, because the executable
/// of its caller decides.
pub(crate) fn commits_public_outputs(mesh: &DeviceMesh, function_mesh: bool, requests_placement: bool) -> bool {
    requests_placement || mesh.devices().len() > 1 || function_mesh && mesh.logical_mesh().is_named()
}

/// Validates that `sharding` at the executable boundary `position` splits every static extent of `array_type` evenly.
/// The SPMD partitioner splits a dimension into shards of one size and pads the last ones. An uneven split (e.g.,
/// five elements over two devices) therefore makes the executable expect or return buffers other than the exact shards
/// (i.e., `[3]` and `[2]`) that the runtime placement describes, which launching the executable or reconstructing its
/// outputs would reject. The shard count is the product of the sizes of the mesh axes that shard the dimension.
/// Statically shaped [`DataType::Zero`](ryft_core::DataType::Zero) values need no buffer, so their extents can
/// split unevenly (e.g., a `Zero[5]` split into shards of lengths 3 and 2).
///
/// # Errors
///
/// Returns [`CompilationError::UnevenBoundarySharding`] for the first dimension whose static extent is not divisible
/// by its shard count.
fn validate_even_sharding(
    sharding: &Sharding,
    array_type: &ArrayType,
    position: BoundaryPosition,
) -> Result<(), Error> {
    if array_type.data_type().is_zero() && array_type.static_shape().is_some() {
        return Ok(());
    }

    for (dimension, (extent, sharding_dimension)) in
        array_type.shape().dimensions().iter().zip(sharding.dimensions()).enumerate()
    {
        let (Dimension::Static(extent), ShardingDimension::Sharded(axes)) = (extent, sharding_dimension) else {
            continue;
        };

        let shard_count = axes.iter().filter_map(|axis| sharding.mesh().axis_size(axis)).product::<usize>();
        if extent % shard_count != 0 {
            return Err(Error::Compilation(CompilationError::UnevenBoundarySharding {
                position,
                dimension,
                extent: *extent,
                shard_count,
            }));
        }
    }

    Ok(())
}

/// Name of the XLA option that splits the auto-tuning of a GPU compilation among the processes that compile it.
const SHARDED_AUTO_TUNING_OPTION: &str = "xla_gpu_shard_autotuning";

/// Turns sharded auto-tuning off in `options` when `multi_process` is `true` and `platform` is CUDA or ROCm, unless
/// `options` already sets that option. With sharded auto-tuning, which XLA enables by default, every process auto-tunes
/// a share of the fusions of a module and waits during its compilation for the results of the other processes through
/// the distributed key-value store, which they only produce when they compile the same module. Any asymmetric cache
/// hit, artifact-sharing follower wait, or single-rank compilation would therefore stall in `ConfigAssigner` unless
/// sharded auto-tuning is disabled uniformly across ranks.
fn disable_sharded_auto_tuning_for_multi_process_gpu(
    options: &mut PjrtCompilationOptions,
    platform: &str,
    multi_process: bool,
) {
    let auto_tunes_on_gpu = platform.eq_ignore_ascii_case("cuda") || platform.eq_ignore_ascii_case("rocm");
    if multi_process && auto_tunes_on_gpu {
        options
            .environment_option_overrides
            .entry(SHARDED_AUTO_TUNING_OPTION.to_string())
            .or_insert(OptionOverride { value: Some(OptionValue::BoolField(false)) });
    }
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::time::Duration;

    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use ryft_core::{
        AddOperation, Array as CoreArray, ArrayIrValue, ArrayReferenceTransform, ArrayReferenceTransformIndex,
        ArraySliceAxis, AttachedRegions, CaptureReference, CompilationArtifactExchange,
        CompilationArtifactExchangeError, CompilationArtifactExchangePolicy, CompilationCache, CompilationTracer,
        CompiledFunction as CoreCompiledFunction, CompositeKey, CompositeOperation, Condition, ConditionOperation,
        ConstantOperation, ConstrainSharding, Context, CotangentDestinationKind, CumulativeKind, CumulativeOperation,
        CustomCallOperation, CustomRuleDefinition, CustomRuleRegistration, DataType, Differentiate,
        DimensionAddOperation, DimensionBounds, DimensionFromScalar, DimensionOperation, DimensionSizeOperation,
        DimensionToScalarOperation, DimensionType, DimensionValue, DynamicBroadcast, DynamicBroadcastOperation,
        DynamicReshapeOperation, EagerInterpretationDriver, Error as CoreError, Exp, ImportingContext,
        InterpretableOperation, IotaOperation, LinearCallOperation, Memory, MeshAxis, MeshAxisType, MulOperation,
        NamedComposite, NegOperation, NestedTracingContext, OneOperation, Place, Placeholder, Placement, Print,
        PrintOperation, ProgramBuilder, RandomAlgorithm, Reduce, ReduceOperation, ReductionKind, ReferenceAddUpdate,
        ReferenceAddUpdateOperation, ReferenceFreeze, ReferenceFreezeOperation, ReferenceNew, ReferenceNewOperation,
        ReferenceRead, ReferenceReadOperation, ReferenceSwapOperation, ReferenceType, ReferenceWrite,
        ReferenceWriteOperation, Reshard, RngBitGeneratorOperation, ScanOperation, ScanOptions,
        ScatterDimensionNumbers, ScatterOperation, ScatterReductionKind, Shape, ShardMapBoundary, ShardMapOperation,
        ShardMapOptions, Sin, SliceOperation, StagedFunction as CoreStagedFunction, ThroughCapture, Tracer,
        TracingContext, UnreducedKind, ValueProjection, WhileOperation, composite, differentiate_at, scan, shard_map,
    };
    use ryft_mlir::dialects::stable_hlo;
    use ryft_mlir::{Block, Operation as MlirOperation, Value as MlirValue, ValueRef};
    use ryft_pjrt::BufferType;
    use ryft_pjrt::protos::{CompilationOptions as PjrtCompilationOptions, OptionOverride, OptionValue, Precision};

    #[cfg(feature = "mps")]
    use ryft_core::ConstrainShardingOperation;
    #[cfg(feature = "cuda-13")]
    use ryft_core::{Dot, DotDimensionNumbers, ParallelReduce};

    use crate::compilation::functions::{
        ArrayCompilationTracer, CompiledFunction, CompiledFunctionDispatcher, StagedFunction, StatefulCompiledFunction,
        compile, jit, stage,
    };
    use crate::compilation::options::{
        ExtentBucketing, FeedbackDirectedProfile, InputExtentBucketing, SessionCompilationOptions,
    };
    use crate::compilation::tests::{OutputAssignmentFixture, external_reference_read_program};
    use crate::lowering::rules::tests::test_lowering_rules;
    use crate::sessions::effects::EffectCallbackGuard;
    use crate::sessions::tests::{
        SkipProfileGuidedClientValidation, boolean_scalar, domain_mesh, f32_scalar, f32_vector, read_first_shard,
        replicated_scalar_type, replicated_vector_type, two_device_mesh,
    };
    use crate::tests::{
        cpu_client, execution_client, other_cpu_client, session_with_print_capture, session_with_remote_devices,
        values_from_bytes, values_to_bytes,
    };
    use crate::{
        Array, ArrayError, CompositeReplacement, ExecutionError, ExportOptions, ExportedCallOperation, FromPjrt,
        LoweringRule, LoweringRuleContext, PlacementOptions, PrintCapture, ProfileGuidedOptimizationOptions,
        SessionError, ThroughSession,
    };

    #[cfg(feature = "cuda-13")]
    use crate::distributed::tests::{run_as_cuda_rank, run_cuda_rank_pair};
    #[cfg(feature = "mps")]
    use crate::tests::mps_client;

    use super::*;

    #[test]
    fn test_session_lower_staged_program_rejects_reference_boundary_shardings_and_outputs() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let scalar_sharding = Sharding::new(mesh.logical_mesh().clone(), Vec::new()).unwrap();
        let reference_type = Type::Reference(ReferenceType::new(ArrayType::scalar(DataType::F32)));

        // Reference inputs are structurally valid for stateful staging, but input sharding overrides that users provide
        // are not, because holder state derives its effective sharding from the compiled reference ABI. Lowering
        // rejects the overrides for staged functions whose input types did not receive them.
        fn forward(
            _: Vec<Constant>,
            _: Vec<CompilationTracer<Session>>,
            input: CompilationTracer<Session>,
        ) -> Result<CompilationTracer<Session>, Error> {
            Ok(input)
        }
        assert!(matches!(
            CoreStagedFunction::<Session, Type, Type>::stage(
                forward,
                Vec::new(),
                reference_type.clone(),
                CompilationOptions::new(mesh.clone()).with_input_shardings(vec![scalar_sharding.clone()]),
            )
            .and_then(|staged| staged.lower(&session))
            .map(|_| ()),
            Err(Error::Compilation(CompilationError::UnsupportedReferenceAbi { reason }))
                if reason == "external reference inputs do not support explicit input shardings",
        ));

        // A reference output stages successfully and is rejected when lowered, with or without `output_shardings`,
        // by the contract of the ABI for reference outputs rather than by the output override, which never runs on
        // a reference type.
        fn allocate(
            _: Vec<Constant>,
            _: Vec<CompilationTracer<Session>>,
            input: CompilationTracer<Session>,
        ) -> Result<CompilationTracer<Session>, Error> {
            Ok(input.reference_new()?)
        }

        for options in [
            CompilationOptions::new(mesh.clone()),
            CompilationOptions::new(mesh.clone()).with_output_shardings(vec![scalar_sharding]),
        ] {
            assert!(matches!(
                CoreStagedFunction::<Session, Type, Type>::stage(
                    allocate,
                    Vec::new(),
                    Type::Array(ArrayType::scalar(DataType::F32)),
                    options,
                )
                .and_then(|staged| staged.lower(&session))
                .map(|_| ()),
                Err(Error::Compilation(CompilationError::UnsupportedReferenceAbi { reason }))
                    if reason == "output 0 is a reference allocated inside the program and cannot be returned through \
                                  the stateful XLA ABI, which has no protocol to turn a backend array into a host \
                                  reference",
            ));
        }

        // Forwarding an external reference through an output is rejected by the same contract when lowered, because
        // the ABI has no protocol for handing an entering reference back through an output either.
        assert!(matches!(
            CoreStagedFunction::<Session, Type, Type>::stage(
                forward,
                Vec::new(),
                reference_type,
                CompilationOptions::new(mesh),
            )
            .and_then(|staged| staged.lower(&session))
            .map(|_| ()),
            Err(Error::Compilation(CompilationError::UnsupportedReferenceAbi { reason }))
                if reason == "output 0 forwards the external reference bound at input 0, and the stateful XLA ABI \
                              does not return forwarded references; read the reference after the call instead",
        ));
    }

    #[test]
    fn test_session_lower_staged_program_requires_input_shardings() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let scalar_type = Type::Array(ArrayType::scalar(DataType::F32));
        let options = CompilationOptions::new(mesh.clone())
            .with_input_shardings(vec![Sharding::new(mesh.logical_mesh().clone(), Vec::new()).unwrap()]);

        fn forward(
            _: Vec<Constant>,
            _: Vec<CompilationTracer<Session>>,
            input: CompilationTracer<Session>,
        ) -> Result<CompilationTracer<Session>, Error> {
            Ok(input)
        }

        // Staging traces exactly the input types that it receives, so lowering rejects a function whose input types
        // did not receive the requested input shardings before staging.
        let staged =
            CoreStagedFunction::<Session, Type, Type>::stage(forward, Vec::new(), scalar_type.clone(), options.clone())
                .unwrap();
        assert!(matches!(
            staged.lower(&session).map(|_| ()),
            Err(Error::Compilation(CompilationError::InvalidOptions { reason }))
                if reason == "staged input types do not carry the shardings requested by `input_shardings`; apply them \
                              to the input types before staging (e.g., with `with_input_shardings`)",
        ));

        let input_types = with_input_shardings(scalar_type, options.input_shardings()).unwrap();
        let staged =
            CoreStagedFunction::<Session, Type, Type>::stage(forward, Vec::new(), input_types, options).unwrap();
        staged.lower(&session).unwrap();
    }

    #[test]
    fn test_session_lower_staged_program_requires_output_shardings() {
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let mesh = |axis_type| two_device_mesh(client, axis_type);
        let input_type = |mesh: &DeviceMesh| {
            let replicated = Sharding::replicated(mesh.logical_mesh().clone(), 1);
            Type::Array(ArrayType::new_static(DataType::F32, [4]).with_sharding(replicated).unwrap())
        };
        let options = |mesh: &DeviceMesh| {
            let sharded = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
            CompilationOptions::new(mesh.clone()).with_output_shardings(vec![sharded])
        };

        fn forward(
            _: Vec<Constant>,
            _: Vec<CompilationTracer<Session>>,
            input: CompilationTracer<Session>,
        ) -> Result<CompilationTracer<Session>, Error> {
            Ok(input)
        }

        fn reshard(
            _: Vec<Constant>,
            _: Vec<CompilationTracer<Session>>,
            input: CompilationTracer<Session>,
        ) -> Result<CompilationTracer<Session>, Error> {
            let mesh = <&ArrayType>::try_from(input.r#type().as_ref()).unwrap().sharding().unwrap().mesh().clone();
            Ok(input.reshard(&Sharding::new(mesh, vec![ShardingDimension::sharded(["x"])]).unwrap())?)
        }

        // Lowering checks rather than overwrites the placement that staged types track, so that calls of a staged
        // function return the output types of its executions.
        let mesh_explicit = mesh(MeshAxisType::Explicit);
        let staged = CoreStagedFunction::<Session, Type, Type>::stage(
            forward,
            Vec::new(),
            input_type(&mesh_explicit),
            options(&mesh_explicit),
        )
        .unwrap();
        assert!(matches!(
            staged.lower(&session).map(|_| ()),
            Err(Error::Compilation(CompilationError::InvalidOptions { reason }))
                if reason == "staged output 0 has type `f32[4][sharding={mesh<['x'=2:explicit]>, [{}]}]`, which does \
                              not carry the sharding `{mesh<['x'=2:explicit]>, [{'x'}]}` requested by \
                              `output_shardings`; reshard the outputs to their overrides before staging them",
        ));
        let staged = CoreStagedFunction::<Session, Type, Type>::stage(
            reshard,
            Vec::new(),
            input_type(&mesh_explicit),
            options(&mesh_explicit),
        )
        .unwrap();
        staged.lower(&session).unwrap();

        // Staged types cannot record placement over auto mesh axes, so lowering applies it to the executable outputs,
        // whose types keep the staged placement while their runtime placements carry the override.
        let mesh_auto = mesh(MeshAxisType::Auto);
        let staged = CoreStagedFunction::<Session, Type, Type>::stage(
            forward,
            Vec::new(),
            input_type(&mesh_auto),
            options(&mesh_auto),
        )
        .unwrap();
        let lowered = staged.lower(&session).unwrap();
        assert_eq!(
            lowered.lowered_program().invocation().output_types()[0].sharding().unwrap().to_string(),
            "{mesh<['x'=2:auto]>, [{}]}",
        );
        assert_eq!(
            lowered.lowered_program().invocation().logical_output_shardings()[0].to_string(),
            "{mesh<['x'=2:auto]>, [{'x'}]}",
        );
    }

    #[test]
    fn test_session_lower_staged_program_for_several_target_platforms() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let input_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(4)]));
        let staged =
            stage::<ArrayType, ArrayType, _>(|x| x.sin().unwrap(), input_type, CompilationOptions::new(mesh)).unwrap();
        let staged = staged.staged_program();

        // A module for several platforms takes the platform index as its last input, even when every platform shares
        // one body.
        let platforms = ["cuda".to_string(), "cpu".to_string()];
        let lowered = session.lower_staged_program(staged, Some(&platforms)).unwrap();
        assert_eq!(lowered.invocation().boundary_mapping().platform_index_input_index(), Some(1));
        assert_eq!(
            lowered.stable_hlo(),
            indoc! {"
                module {
                  sdy.mesh @mesh = <[\"x\"=1]>
                  func.func @main(%arg0: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}, \
                        %arg1: tensor<i32>) -> (tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}) {
                    %0 = stablehlo.sine %arg0 : tensor<4xf32>
                    %cst = stablehlo.constant dense<1.17549435E-38> : tensor<f32>
                    %1 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<4xf32>
                    %2 = stablehlo.abs %arg0 : tensor<4xf32>
                    %3 = stablehlo.compare LT, %2, %1, FLOAT : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
                    %4 = stablehlo.select %3, %arg0, %0 : tensor<4xi1>, tensor<4xf32>
                    return %4 : tensor<4xf32>
                  }
                }
            "},
        );

        // The platform of the session is the default target, and a module for one platform takes no platform index.
        let lowered = session.lower_staged_program(staged, None).unwrap();
        assert_eq!(lowered.invocation().boundary_mapping().platform_index_input_index(), None);
        let lowered = session.lower_staged_program(staged, Some(&platforms[..1])).unwrap();
        assert_eq!(lowered.invocation().boundary_mapping().platform_index_input_index(), None);
        assert!(matches!(
            session.lower_staged_program(staged, Some(&[])),
            Err(Error::Compilation(CompilationError::InvalidOptions { reason }))
                if reason == "a module must be lowered for at least one target platform",
        ));
    }

    #[test]
    fn test_session_lower_staged_program_multi_platform_session_constants() {
        /// [`LoweringRule`] that squares the input of version 1 calls of its named composite on any platform in
        /// `platforms`.
        struct PlatformSquareLoweringRule {
            /// Platforms on which this rule replaces calls.
            platforms: &'static [&'static str],
        }

        impl LoweringRule for PlatformSquareLoweringRule {
            fn lower<'b, 'c: 'b, 't: 'c>(
                &self,
                context: &mut dyn LoweringRuleContext<'b, 'c, 't>,
            ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
                let input = context.input_values()[0];
                let location = context.location();
                let square = context.block().append_operation(stable_hlo::multiply(input, input, location)?)?;
                Ok(vec![square.result(0)?.as_ref()])
            }

            fn replacement(
                &self,
                key: &CompositeKey,
                input_types: &[Type],
                output_types: &[Type],
                target_platform: Option<&str>,
            ) -> Result<CompositeReplacement, Error> {
                let _ = (input_types, output_types);
                if key.version() == 1 && target_platform.is_some_and(|platform| self.platforms.contains(&platform)) {
                    Ok(CompositeReplacement::Optional)
                } else {
                    Ok(CompositeReplacement::None)
                }
            }
        }

        type Body = Tracer<TracingContext<Constant, Operation>>;

        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder()
            .client(client)
            .named_composite_lowering_rule(
                "ryft.tests.multi_platform_cuda_square",
                PlatformSquareLoweringRule { platforms: &["cuda"] },
            )
            .named_composite_lowering_rule(
                "ryft.tests.multi_platform_cpu_square",
                PlatformSquareLoweringRule { platforms: &["cpu"] },
            )
            .named_composite_lowering_rule(
                "ryft.tests.multi_platform_both_square",
                PlatformSquareLoweringRule { platforms: &["cpu", "cuda"] },
            )
            .build()
            .unwrap();

        let type_2 = ArrayType::new_static(DataType::F32, [2]);
        let type_3 = ArrayType::new_static(DataType::F32, [3]);
        let type_4 = ArrayType::new_static(DataType::F32, [4]);
        let first_constant =
            Array::from_host_buffer(&session, type_2.clone(), mesh.clone(), None, values_to_bytes(&[1f32, 2.0]))
                .unwrap();
        let second_constant = Array::from_host_buffer(
            &session,
            type_3.clone(),
            mesh.clone(),
            None,
            values_to_bytes(&[10f32, 20.0, 30.0]),
        )
        .unwrap();
        let foreign_client = other_cpu_client(1);
        let foreign_mesh = domain_mesh(foreign_client, "x", 1);
        let foreign_session = Session::builder().client(foreign_client).build().unwrap();
        let third_constant = Array::from_host_buffer(
            &foreign_session,
            type_4.clone(),
            foreign_mesh,
            None,
            values_to_bytes(&[100f32, 200.0, 300.0, 400.0]),
        )
        .unwrap();
        let first_source =
            SessionConstant::from(RetainedArray::new(&first_constant).with_declared_type(type_2.clone()));
        let second_source =
            SessionConstant::from(RetainedArray::new(&second_constant).with_declared_type(type_3.clone()));
        let third_retained = RetainedArray::new(&third_constant).with_declared_type(type_4.clone());

        let named_add = |name: &'static str, constant: Array| {
            composite(move |x: Body| -> Result<Body, ProgramError> {
                let imported =
                    ImportingContext::<Session, ThroughSession>::import(x.context(), Value::Array(constant.clone()))?;
                let x = ValueProjection::<ArrayType>::into_projected(x)?;
                Ok((x + ValueProjection::<ArrayType>::into_projected(imported)?).into_value())
            })
            .with_named_composite(CompositeKey::new(name, 1), |x: Type| Ok(x))
        };
        let cuda_replaced = named_add("ryft.tests.multi_platform_cuda_square", first_constant.clone());
        let cpu_replaced = named_add("ryft.tests.multi_platform_cpu_square", second_constant);
        let both_replaced = named_add("ryft.tests.multi_platform_both_square", third_constant);

        let staged = stage::<(ArrayType, ArrayType, ArrayType), (ArrayType, ArrayType, ArrayType), _>(
            |(x, y, z)| {
                (
                    ValueProjection::<ArrayType>::into_projected(cuda_replaced.call(x.into_value()).unwrap()).unwrap(),
                    ValueProjection::<ArrayType>::into_projected(cpu_replaced.call(y.into_value()).unwrap()).unwrap(),
                    ValueProjection::<ArrayType>::into_projected(both_replaced.call(z.into_value()).unwrap()).unwrap(),
                )
            },
            (type_2.clone(), type_3.clone(), type_4.clone()),
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();

        // Lowering for `["cpu", "cuda"]` and `["cuda", "cpu"]` both match `to_mlir`'s per-platform union order for
        // session constants, and omit the constant inside the composite replaced on both platforms without shifting
        // lifted capture detection or triggering foreign-client validation.
        let cpu_cuda = ["cpu".to_string(), "cuda".to_string()];
        let cuda_cpu = ["cuda".to_string(), "cpu".to_string()];
        let lowered_cpu_cuda = session.lower_staged_program(staged.staged_program(), Some(&cpu_cuda)).unwrap();
        let lowered_cuda_cpu = session.lower_staged_program(staged.staged_program(), Some(&cuda_cpu)).unwrap();

        assert_eq!(
            lowered_cpu_cuda.session_constants().iter().map(SessionConstantBinding::source).collect::<Vec<_>>(),
            vec![&first_source, &second_source],
        );
        assert_eq!(
            lowered_cuda_cpu.session_constants().iter().map(SessionConstantBinding::source).collect::<Vec<_>>(),
            vec![&second_source, &first_source],
        );
        assert_eq!(lowered_cpu_cuda.invocation().capture_count(), 2);
        assert_eq!(lowered_cuda_cpu.invocation().capture_count(), 2);
        assert_eq!(
            lowered_cpu_cuda.invocation().logical_input_types(),
            &[type_2.clone(), type_3.clone(), type_2.clone(), type_3.clone(), type_4.clone()],
        );
        assert_eq!(
            lowered_cuda_cpu.invocation().logical_input_types(),
            &[type_3.clone(), type_2.clone(), type_2.clone(), type_3.clone(), type_4.clone()],
        );
        assert_eq!(lowered_cpu_cuda.invocation().boundary_mapping().platform_index_input_index(), Some(5));
        assert_eq!(lowered_cuda_cpu.invocation().boundary_mapping().platform_index_input_index(), Some(5));

        let main_signature = |stable_hlo: &str| {
            stable_hlo.lines().find(|line| line.contains("func.func @main(")).unwrap().trim().to_string()
        };
        assert!(
            main_signature(lowered_cpu_cuda.stable_hlo()).starts_with(
                "func.func @main(%arg0: tensor<2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}, \
                 %arg1: tensor<3xf32>",
            ),
            "{}",
            lowered_cpu_cuda.stable_hlo(),
        );
        assert!(
            main_signature(lowered_cuda_cpu.stable_hlo()).starts_with(
                "func.func @main(%arg0: tensor<3xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}, \
                 %arg1: tensor<2xf32>",
            ),
            "{}",
            lowered_cuda_cpu.stable_hlo(),
        );

        let x = Array::from_host_buffer(&session, type_2.clone(), mesh.clone(), None, values_to_bytes(&[3f32, 4.0]))
            .unwrap();
        let y =
            Array::from_host_buffer(&session, type_3, mesh.clone(), None, values_to_bytes(&[2f32, 3.0, 4.0])).unwrap();
        let z = Array::from_host_buffer(&session, type_4, mesh.clone(), None, values_to_bytes(&[1f32, 2.0, 3.0, 4.0]))
            .unwrap();
        for (lowered, platform_index) in [(&lowered_cpu_cuda, 0), (&lowered_cuda_cpu, 1)] {
            let compiled =
                session.compile_program(lowered).unwrap().with_platform_index(&session, platform_index).unwrap();
            let mut inputs = lowered
                .session_constants()
                .iter()
                .map(|binding| binding.input().to_array(&session).unwrap())
                .collect::<Vec<_>>();
            inputs.extend([x.clone(), y.clone(), z.clone()]);
            let outputs = session.execute_using_arrays(&compiled, inputs).unwrap();
            assert_eq!(read_first_shard::<f32>(client, &outputs[0]), vec![4.0, 6.0]);
            assert_eq!(read_first_shard::<f32>(client, &outputs[1]), vec![4.0, 9.0, 16.0]);
            assert_eq!(read_first_shard::<f32>(client, &outputs[2]), vec![1.0, 4.0, 9.0, 16.0]);
        }

        // Two same-type session constants emitted on different platforms stay bound to their exact slots in both
        // platform orders, never swapping their values.
        let other_constant =
            Array::from_host_buffer(&session, type_2.clone(), mesh.clone(), None, values_to_bytes(&[10f32, 20.0]))
                .unwrap();
        let same_type_cuda_replaced = named_add("ryft.tests.multi_platform_cuda_square", first_constant);
        let same_type_cpu_replaced = named_add("ryft.tests.multi_platform_cpu_square", other_constant);
        let same_type_staged = stage::<(ArrayType, ArrayType), (ArrayType, ArrayType), _>(
            |(a, b)| {
                (
                    ValueProjection::<ArrayType>::into_projected(same_type_cuda_replaced.call(a.into_value()).unwrap())
                        .unwrap(),
                    ValueProjection::<ArrayType>::into_projected(same_type_cpu_replaced.call(b.into_value()).unwrap())
                        .unwrap(),
                )
            },
            (type_2.clone(), type_2),
            CompilationOptions::new(mesh),
        )
        .unwrap();
        for (platforms, cpu_index) in [(&cpu_cuda, 0), (&cuda_cpu, 1)] {
            let lowered = session.lower_staged_program(same_type_staged.staged_program(), Some(platforms)).unwrap();
            let compiled = session.compile_program(&lowered).unwrap().with_platform_index(&session, cpu_index).unwrap();
            let mut inputs = lowered
                .session_constants()
                .iter()
                .map(|binding| binding.input().to_array(&session).unwrap())
                .collect::<Vec<_>>();
            inputs.extend([x.clone(), x.clone()]);
            let outputs = session.execute_using_arrays(&compiled, inputs).unwrap();
            assert_eq!(read_first_shard::<f32>(client, &outputs[0]), vec![4.0, 6.0]);
            assert_eq!(read_first_shard::<f32>(client, &outputs[1]), vec![9.0, 16.0]);
        }

        // Including a platform where the third composite is not replaced emits its body and rejects its foreign-client
        // session constant.
        let cpu_rocm = ["cpu".to_string(), "rocm".to_string()];
        let expected_foreign = CoreError::Program(
            TypeError::invalid(format!(
                "session constant `{third_retained}` retains an array of a different PJRT client than the client of \
                 this session",
            ))
            .into(),
        );
        assert!(matches!(
            session.lower_staged_program(staged.staged_program(), Some(&cpu_rocm)),
            Err(Error::Core(error)) if *error == expected_foreign,
        ));

        // Duplicate platform names lower as a single platform without a platform index input.
        let duplicate = ["cpu".to_string(), "cpu".to_string()];
        let lowered_duplicate = session.lower_staged_program(staged.staged_program(), Some(&duplicate)).unwrap();
        assert_eq!(lowered_duplicate.invocation().boundary_mapping().platform_index_input_index(), None);
        assert_eq!(
            lowered_duplicate.session_constants().iter().map(SessionConstantBinding::source).collect::<Vec<_>>(),
            vec![&first_source],
        );
        assert_eq!(lowered_duplicate.invocation().capture_count(), 1);
        let compiled = session.compile_program(&lowered_duplicate).unwrap();
        let mut inputs = lowered_duplicate
            .session_constants()
            .iter()
            .map(|binding| binding.input().to_array(&session).unwrap())
            .collect::<Vec<_>>();
        inputs.extend([x, y, z]);
        let outputs = session.execute_using_arrays(&compiled, inputs).unwrap();
        assert_eq!(read_first_shard::<f32>(client, &outputs[0]), vec![4.0, 6.0]);
        assert_eq!(read_first_shard::<f32>(client, &outputs[1]), vec![4.0, 9.0, 16.0]);
        assert_eq!(read_first_shard::<f32>(client, &outputs[2]), vec![1.0, 4.0, 9.0, 16.0]);
    }

    #[test]
    fn test_session_lower_staged_program_rejects_invalid_targets_before_placing_captures() {
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let devices = client.addressable_devices().unwrap();
        let capture_device = Device::from_pjrt(&devices[0]).unwrap();
        let target_device = Device::from_pjrt(&devices[1]).unwrap();
        let capture_mesh = DeviceMesh::new(LogicalMesh::single_device(), vec![capture_device]).unwrap();
        let target_mesh = DeviceMesh::new(LogicalMesh::single_device(), vec![target_device]).unwrap();
        let array_type = ArrayType::new_static(DataType::F32, [2]);
        let bytes = values_to_bytes(&[1f32, 2.]);
        let capture = Array::from_host_buffer(&session, array_type.clone(), capture_mesh, None, bytes).unwrap();
        let statistics = session.array_statistics();

        for _ in 0..2 {
            let attempted = CompiledFunction::<ArrayType, ArrayType>::compile(
                |_, captures, _| Ok(captures[0].place(&capture_device, None).unwrap()),
                vec![capture.clone()],
                array_type.clone(),
                &session,
                CompilationOptions::new(target_mesh.clone()),
            );
            assert!(matches!(
                attempted,
                Err(Error::Compilation(CompilationError::PlacementDeviceMismatch { device, program_mesh }))
                    if device == capture_device && program_mesh == target_mesh,
            ));
            assert_eq!(session.array_statistics(), statistics);
        }
    }

    #[test]
    fn test_session_lower_staged_program_rejects_used_captures_of_another_client() {
        // A capture of another client that the function uses is rejected at compilation
        // with the error with which a session constant of another client is rejected (refer to
        // `test_session_place_constant_rejects_another_client_before_the_placement_attempt`), whereas staging prunes
        // one that the function does not use, which therefore compiles. Before, a split capture of another client,
        // which stays an ordinary capture, compiled into an executable whose every execution failed with
        // `InputClientMismatch`.
        let session = Session::builder().client(cpu_client(2)).build().unwrap();
        let foreign_session = Session::builder().client(other_cpu_client(2)).build().unwrap();
        let foreign_mesh = two_device_mesh(foreign_session.client(), MeshAxisType::Explicit);
        let dimensions = vec![ShardingDimension::sharded(["x"])];
        let sharding = Sharding::new(foreign_mesh.logical_mesh().clone(), dimensions).unwrap();
        let r#type = ArrayType::new_static(DataType::F32, [2]);
        let bytes = values_to_bytes(&[1f32, 2f32]);
        let capture = Array::from_host_buffer(&foreign_session, r#type, foreign_mesh, Some(sharding), bytes).unwrap();
        let mesh = two_device_mesh(session.client(), MeshAxisType::Explicit);
        let input_type = Type::Array(ArrayType::scalar(DataType::F32));
        let used = StatefulCompiledFunction::<Type, Type>::compile(
            |_, captures, _| Ok(captures[0].clone()),
            vec![Value::Array(capture.clone())],
            input_type.clone(),
            &session,
            CompilationOptions::new(mesh.clone()),
        );
        let expected = CoreError::Program(
            TypeError::invalid(format!(
                "session constant `{}` retains an array of a different PJRT client than the client of this session",
                RetainedArray::new(&capture),
            ))
            .into(),
        );
        assert!(matches!(used, Err(Error::Core(error)) if *error == expected));
        let unused = StatefulCompiledFunction::<Type, Type>::compile(
            |_, _, input| Ok(input),
            vec![Value::Array(capture)],
            input_type,
            &session,
            CompilationOptions::new(mesh),
        )
        .unwrap();
        assert!(unused.executable().captures().is_empty());
    }

    #[test]
    fn test_session_lower_staged_program_rejects_used_captures_with_pending_reductions_over_auto_axes() {
        // A captured array is admitted by the same rule as a public input, for a pending sum, maximum, or minimum
        // alike, whether the function is compiled for the mesh of the array or for a mesh of another topology (here,
        // one device), so that placing it on the mesh of the function never completes its reduction silently. Its
        // placement is known when the function is compiled, so compilation rejects it.
        let client = cpu_client(2);
        let mesh = two_device_mesh(client, MeshAxisType::Auto);
        let session = Session::builder().client(client).build().unwrap();
        let scalar_type = ArrayType::scalar(DataType::F32);
        let replicated = Sharding::replicated(mesh.logical_mesh().clone(), 0);
        let single_device_mesh = DeviceMesh::new(LogicalMesh::single_device(), vec![mesh.devices()[0]]).unwrap();
        let rejection = Error::from(ExecutionError::UnreducedAutoAxisInput {
            position: BoundaryPosition::Capture(0),
            axes: vec!["x".to_string()],
        });
        for kind in [UnreducedKind::Sum, UnreducedKind::Max, UnreducedKind::Min] {
            let pending = replicated.clone().with_unreduced_axes(["x"]).unwrap().with_unreduced_kind(kind).unwrap();
            for function_mesh in [mesh.clone(), single_device_mesh.clone()] {
                let shards = mesh
                    .devices()
                    .iter()
                    .zip([1f32, 2.])
                    .map(|(device, value)| (device.id(), Arc::<[u8]>::from(value.to_ne_bytes().as_slice())));
                let capture =
                    Array::from_host_shards(&session, scalar_type.clone(), mesh.clone(), Some(pending.clone()), shards)
                        .unwrap();
                let compiled = CompiledFunction::<ArrayType, ArrayType>::compile(
                    |_, captures: Vec<ArrayCompilationTracer>, input: ArrayCompilationTracer| {
                        Ok(input + captures[0].clone())
                    },
                    vec![capture],
                    scalar_type.clone(),
                    &session,
                    CompilationOptions::new(function_mesh.clone()),
                );
                assert_eq!(compiled.err(), Some(rejection.clone()), "{kind:?} on {:?}", function_mesh.logical_mesh());
            }
        }
    }

    #[test]
    fn test_session_lower_staged_program_skips_captures_that_only_omitted_regions_read() {
        // A split capture that only the body of a scan imports is checked when the scan admits an iteration, and not
        // when its length is zero, because lowering then emits nothing of that body and the executable has no input for
        // the capture (refer to `used_captures`). This holds for a populated capture of another client, whose admission
        // rejects it, and for a capture of this client without buffers, which only an execution rejects. At length zero
        // both compile and run through the executable. It holds alike for a capture of another client of the zero data
        // type, which has no buffer either, and for a capture of this client that is split unevenly, which the
        // executable could not receive. Every entry point agrees: an execution, a call, the interpretation rule of a
        // call, an execution of a persisted copy, and an execution of a caller that is compiled around a call, which
        // passes the capture on to the callee and so reads it only where the callee reads it.
        let session = Session::builder().client(cpu_client(2)).build().unwrap();
        let foreign_session = Session::builder().client(other_cpu_client(2)).build().unwrap();
        let mesh = two_device_mesh(session.client(), MeshAxisType::Explicit);
        let foreign_mesh = two_device_mesh(foreign_session.client(), MeshAxisType::Explicit);
        let r#type = ArrayType::new_static(DataType::F32, [4]);
        let split = |mesh: &DeviceMesh| {
            Some(Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap())
        };
        let foreign = Array::from_host_buffer(
            &foreign_session,
            r#type.clone(),
            foreign_mesh.clone(),
            split(&foreign_mesh),
            values_to_bytes(&[0f32; 4]),
        )
        .unwrap();
        let empty =
            Array::from_addressable_buffers(&session, r#type.clone(), mesh.clone(), split(&mesh), Vec::new()).unwrap();
        // A populated capture of this client on the devices of the function in the opposite order, which the function
        // moves onto its mesh when it reads it, and which says nothing about where a call runs when it does not.
        let reversed_devices = mesh.devices().iter().rev().copied().collect();
        let reversed_mesh = DeviceMesh::new(mesh.logical_mesh().clone(), reversed_devices).unwrap();
        let reversed = Array::from_host_buffer(
            &session,
            r#type,
            reversed_mesh.clone(),
            split(&reversed_mesh),
            values_to_bytes(&[1f32, 2.0, 3.0, 4.0]),
        )
        .unwrap();
        let zero_type = ArrayType::new_static(DataType::Zero, [4]);
        let zero = Array::from_host_buffer(&foreign_session, zero_type, foreign_mesh.clone(), split(&foreign_mesh), [])
            .unwrap();
        let uneven_type = ArrayType::new_static(DataType::F32, [3]);
        let uneven = Array::from_host_buffer(
            &session,
            uneven_type,
            mesh.clone(),
            split(&mesh),
            values_to_bytes(&[1f32, 2.0, 3.0]),
        )
        .unwrap();
        let compiled = |capture: &Array, length: usize| {
            let extent = capture.r#type().shape().dimensions()[0].value().unwrap();
            let is_zero = capture.data_type().is_zero();
            let replicated = Sharding::replicated(mesh.logical_mesh().clone(), 1);
            let input_type = ArrayType::new_static(DataType::F32, [length, extent]);
            let function = compile::<ArrayType, ArrayType, _>(
                |stack: ArrayCompilationTracer| {
                    let scanned = scan(
                        |_, (), slice| {
                            let capture = ImportingContext::<Session, ThroughCapture>::import(
                                slice.context(),
                                Value::Array(capture.clone()),
                            )?;
                            // A capture of the zero data type is read as the output of the body.
                            if is_zero {
                                return Ok(((), capture));
                            }
                            // A capture that is split unevenly is replicated where it is read, so that only the
                            // capture and not the output of the function is split unevenly.
                            let capture = if extent % 2 == 1 { capture.reshard(&replicated)? } else { capture };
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
            let bytes = values_to_bytes(&vec![0f32; extent * length]);
            let input = Array::from_host_buffer(&session, input_type, mesh.clone(), None, bytes).unwrap();
            Ok::<_, Error>((function, input))
        };
        let read = |output: Array| {
            let values = values_from_bytes::<f32>(&output.copy_to_host_bytes().unwrap());
            (output.r#type().shape().clone(), values)
        };
        let executed = |capture: &Array, length: usize| {
            let (function, input) = compiled(capture, length)?;
            function.executable().execute(&session, input).map(read)
        };
        let called = |capture: &Array, length: usize| {
            let (function, input) = compiled(capture, length)?;
            function.call(input).map(read).map_err(Error::from)
        };

        // The interpretation rule of the call that a caller stages.
        let interpreted = |capture: &Array, length: usize| {
            let (function, input) = compiled(capture, length)?;
            let caller: StagedFunction<ArrayType, ArrayType> = stage(
                |x| function.call(x).unwrap(),
                input.r#type().into_owned(),
                CompilationOptions::new(mesh.clone()),
            )
            .unwrap();
            let program = caller.source_program().to_program_with_lifted_captures().unwrap();
            let mut inputs = caller.source_program().captures().to_vec();
            inputs.push(Value::Array(input));
            let call = program
                .instructions()
                .iter()
                .find(|instruction| matches!(instruction.operation(), Operation::Call(_)))
                .unwrap();
            let Operation::Call(operation) = call.operation() else { unreachable!("selected a `call`") };
            let callee = Arc::new(program.entry_region_ref().with_id(call.regions()[0]).unwrap().to_program());
            let regions = AttachedRegions::Callees(std::slice::from_ref(&callee));
            operation
                .interpret(&session, &EagerInterpretationDriver::new(&regions), &inputs)
                .map(|mut outputs| read(ValueProjection::<ArrayType>::into_projected(outputs.remove(0)).unwrap()))
                .map_err(Error::from)
        };

        // An execution of a copy of the executable that is persisted and loaded again on its own.
        let persisted = |capture: &Array, length: usize| {
            let (function, input) = compiled(capture, length)?;
            let lowered = function.staged().into_inner().lower(&session)?;
            let compiled = lowered.compile(&session)?;
            let bytes = session.serialize_program(compiled.program()).unwrap().unwrap();
            let restored = session.deserialize_program(lowered.lowered_program(), &bytes).unwrap().unwrap();
            let mut inputs = function.source_program().captures().to_vec();
            inputs.push(Value::Array(input));
            session
                .execute(&restored, inputs)
                .map(|mut outputs| read(ValueProjection::<ArrayType>::into_projected(outputs.remove(0)).unwrap()))
        };

        // An execution of a caller that is compiled around a call of the function, whose program passes the captures
        // of the function on to the call.
        let caller = |capture: &Array, length: usize| {
            let (function, input) = compiled(capture, length)?;
            let caller = compile::<ArrayType, ArrayType, _>(
                |x: ArrayCompilationTracer| function.call(x).unwrap(),
                input.r#type().into_owned(),
                &session,
                CompilationOptions::new(mesh.clone()),
            )?;
            caller.executable().execute(&session, input).map(read)
        };
        let foreign_error = |capture: &Array| {
            Error::from(ProgramError::from(TypeError::invalid(format!(
                "session constant `{}` retains an array of a different PJRT client than the client of this session",
                RetainedArray::new(capture),
            ))))
        };
        let missing_shard = Error::Execution(ExecutionError::MissingInputShard { index: 0, device_id: 0 });
        assert_eq!(executed(&foreign, 1), Err(foreign_error(&foreign)));
        assert_eq!(executed(&empty, 1), Err(missing_shard.clone()));
        let nothing = Ok((Shape::new(vec![Dimension::Static(0), Dimension::Static(4)]), Vec::new()));

        // A call requires of a capture what an execution requires of it (refer to `PreparedEagerCall::unread_inputs`),
        // so the two agree for every capture and length.
        let results = [executed(&foreign, 0), called(&foreign, 0), executed(&empty, 0), called(&empty, 0)];
        assert_eq!(results, [nothing.clone(), nothing.clone(), nothing.clone(), nothing.clone()]);
        assert_eq!([interpreted(&foreign, 0), interpreted(&empty, 0)], [nothing.clone(), nothing.clone()]);
        assert_eq!(called(&foreign, 1), executed(&foreign, 1));
        assert_eq!(
            called(&empty, 1),
            Err(Error::from(ProgramError::InvalidArgument {
                message: "input array #0 has no addressable shard for device 0".to_string(),
            })),
        );
        let results = [executed(&reversed, 0), called(&reversed, 0), interpreted(&reversed, 0)];
        assert_eq!(results, [nothing.clone(), nothing.clone(), nothing.clone()]);
        let read = Ok((Shape::new(vec![Dimension::Static(1), Dimension::Static(4)]), vec![1.0, 2.0, 3.0, 4.0]));
        assert_eq!([executed(&reversed, 1), called(&reversed, 1)], [read.clone(), read.clone()]);

        // A capture of another client of the zero data type and a capture of this client that is split unevenly are
        // rejected like the captures above when the function reads them, and require nothing when it does not. The
        // boundary mapping records unread captures explicitly, because a capture of the zero data type also has no
        // buffer (refer to `BoundaryMapping::is_unread_input`). A capture is placed only once it is known
        // to be read.
        let uneven_error = Error::Compilation(CompilationError::UnevenBoundarySharding {
            position: BoundaryPosition::Capture(0),
            dimension: 0,
            extent: 3,
            shard_count: 2,
        });
        for (capture, expected) in [(&zero, foreign_error(&zero)), (&uneven, uneven_error)] {
            assert_eq!([executed(capture, 1), called(capture, 1)], [Err(expected.clone()), Err(expected)]);
        }
        let nothing_of_three = Ok((Shape::new(vec![Dimension::Static(0), Dimension::Static(3)]), Vec::new()));
        for (capture, nothing) in [(&zero, &nothing), (&uneven, &nothing_of_three)] {
            let results = [executed(capture, 0), called(capture, 0), interpreted(capture, 0)];
            assert_eq!(results, [nothing.clone(), nothing.clone(), nothing.clone()]);
        }

        // A persisted copy keeps the record of the captures that its executable never reads.
        let unread = [(&foreign, &nothing), (&empty, &nothing), (&zero, &nothing), (&uneven, &nothing_of_three)];
        for (capture, nothing) in unread {
            assert_eq!(persisted(capture, 0), *nothing);
        }

        // A caller that passes a capture on to a call whose callee never reads it reads it neither, so its executable
        // has no executable input for it and places nothing, and it agrees with the function at every length.
        for (capture, nothing) in unread.into_iter().chain([(&reversed, &nothing)]) {
            assert_eq!(caller(capture, 0), *nothing);
        }
        for capture in [&foreign, &empty, &zero, &uneven] {
            assert_eq!(caller(capture, 1), executed(capture, 1));
        }
        assert_eq!(caller(&reversed, 1), read);

        // A function that also calls a function whose own capture is numbered zero as well reads its own capture zero
        // only where its own regions read it, and the capture of its callee only through the input of the call
        // (refer to `CallTraversal::Skip`). So a capture of another client that only a scan without
        // iterations reads stays unread when the callee reads its own capture zero, and a capture that the function
        // reads stays required when the callee never reads its own capture zero, at every entry point. Before, the
        // constant of the capture of the callee was counted as a read of the capture zero of the function, which
        // rejected the first function with the error of the second.
        let input_type = |length: usize| ArrayType::new_static(DataType::F32, [length, 4]);
        let scan_adding = |stack: ArrayCompilationTracer, capture: &Array| {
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
        };
        let read_array = |output: Array| {
            let values = values_from_bytes::<f32>(&output.copy_to_host_bytes().unwrap());
            (output.r#type().shape().clone(), values)
        };
        let read_pair = |(first, second): (Array, Array)| (read_array(first), read_array(second));
        let read_values = |mut outputs: Vec<Value>| {
            let second = ValueProjection::<ArrayType>::into_projected(outputs.remove(1)).unwrap();
            read_pair((ValueProjection::<ArrayType>::into_projected(outputs.remove(0)).unwrap(), second))
        };
        let nested = |outer: &Array, outer_length: usize, inner: &Array, inner_length: usize| {
            let callee = compile::<ArrayType, ArrayType, _>(
                |stack: ArrayCompilationTracer| scan_adding(stack, inner),
                input_type(inner_length),
                &session,
                CompilationOptions::new(mesh.clone()),
            )?;
            let types = (input_type(outer_length), input_type(inner_length));
            let function = compile::<(ArrayType, ArrayType), (ArrayType, ArrayType), _>(
                |(first, second): (ArrayCompilationTracer, ArrayCompilationTracer)| {
                    (scan_adding(first, outer), callee.call(second).unwrap())
                },
                types.clone(),
                &session,
                CompilationOptions::new(mesh.clone()),
            )?;
            let input = |length: usize| {
                let bytes = values_to_bytes(&vec![0f32; 4 * length]);
                Array::from_host_buffer(&session, input_type(length), mesh.clone(), None, bytes).unwrap()
            };
            Ok::<_, Error>((function, types, (input(outer_length), input(inner_length))))
        };

        // An execution, a call, the interpretation rule of a call, an execution of a persisted copy, and an execution
        // of a caller.
        let nested_results = |outer: &Array, outer_length: usize, inner: &Array, inner_length: usize| {
            let compiled = || nested(outer, outer_length, inner, inner_length);
            let executed = compiled()
                .and_then(|(function, _, inputs)| function.executable().execute(&session, inputs).map(read_pair));
            let called =
                compiled().and_then(|(function, _, inputs)| function.call(inputs).map(read_pair).map_err(Error::from));
            let interpreted = compiled().and_then(|(function, types, (first, second))| {
                let caller: StagedFunction<(ArrayType, ArrayType), (ArrayType, ArrayType)> =
                    stage(|inputs| function.call(inputs).unwrap(), types, CompilationOptions::new(mesh.clone()))
                        .unwrap();
                let program = caller.source_program().to_program_with_lifted_captures().unwrap();
                let mut inputs = caller.source_program().captures().to_vec();
                inputs.extend([Value::Array(first), Value::Array(second)]);
                let call = program
                    .instructions()
                    .iter()
                    .find(|instruction| matches!(instruction.operation(), Operation::Call(_)))
                    .unwrap();
                let Operation::Call(operation) = call.operation() else { unreachable!("selected a `call`") };
                let callee = Arc::new(program.entry_region_ref().with_id(call.regions()[0]).unwrap().to_program());
                let regions = AttachedRegions::Callees(std::slice::from_ref(&callee));
                operation
                    .interpret(&session, &EagerInterpretationDriver::new(&regions), &inputs)
                    .map(read_values)
                    .map_err(Error::from)
            });
            let persisted = compiled().and_then(|(function, _, (first, second))| {
                let lowered = function.staged().into_inner().lower(&session)?;
                let compiled = lowered.compile(&session)?;
                let bytes = session.serialize_program(compiled.program()).unwrap().unwrap();
                let restored = session.deserialize_program(lowered.lowered_program(), &bytes).unwrap().unwrap();
                let mut inputs = function.source_program().captures().to_vec();
                inputs.extend([Value::Array(first), Value::Array(second)]);
                session.execute(&restored, inputs).map(read_values)
            });
            let caller = compiled().and_then(|(function, types, inputs)| {
                let caller = compile::<(ArrayType, ArrayType), (ArrayType, ArrayType), _>(
                    |inputs: (ArrayCompilationTracer, ArrayCompilationTracer)| function.call(inputs).unwrap(),
                    types,
                    &session,
                    CompilationOptions::new(mesh.clone()),
                )?;
                caller.executable().execute(&session, inputs).map(read_pair)
            });
            [executed, called, interpreted, persisted, caller]
        };
        let nothing = (Shape::new(vec![Dimension::Static(0), Dimension::Static(4)]), Vec::new());
        let read = (Shape::new(vec![Dimension::Static(1), Dimension::Static(4)]), vec![1.0, 2.0, 3.0, 4.0]);
        assert_eq!(nested_results(&foreign, 0, &reversed, 1), [(); 5].map(|()| Ok((nothing.clone(), read.clone()))));
        assert_eq!(nested_results(&foreign, 1, &empty, 0), [(); 5].map(|()| Err(foreign_error(&foreign))));
    }

    #[test]
    fn test_session_lower_staged_program_skips_captures_used_only_by_pruned_branch_outputs() {
        let session = Session::builder().client(cpu_client(2)).build().unwrap();
        let foreign_session = Session::builder().client(other_cpu_client(2)).build().unwrap();
        let mesh = two_device_mesh(session.client(), MeshAxisType::Explicit);
        let foreign_mesh = two_device_mesh(foreign_session.client(), MeshAxisType::Explicit);
        let foreign_sharding =
            Sharding::new(foreign_mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let foreign_capture = Array::from_host_buffer(
            &foreign_session,
            ArrayType::new_static(DataType::F32, [4]),
            foreign_mesh,
            Some(foreign_sharding),
            values_to_bytes(&[10f32, 20.0, 30.0, 40.0]),
        )
        .unwrap();

        // A foreign-client split capture stays an explicit capture in the staged source program because staging only
        // simplifies and does not prune dead branch outputs. Lowering prunes the unused second output of `condition`,
        // leaving the capture unread so lowering and execution succeed without rejecting the foreign client.
        let predicate_type = replicated_scalar_type(&mesh, DataType::Boolean);
        let vector_type = replicated_vector_type(&mesh, 4);
        let staged = StagedFunction::<(ArrayType, ArrayType), ArrayType>::stage(
            |_, _, (predicate, x): (ArrayCompilationTracer, ArrayCompilationTracer)| {
                type BranchTracer = Tracer<NestedTracingContext<TracingContext<Constant, Operation, Value>>>;
                let capture = foreign_capture.clone();
                let (live, _) = predicate.into_value().condition(
                    {
                        let capture = capture.clone();
                        move |x: BranchTracer| {
                            let imported = ImportingContext::<Session, ThroughCapture>::import(
                                x.context(),
                                Value::Array(capture),
                            )?;
                            let x = ValueProjection::<ArrayType>::into_projected(x)?;
                            let imported = ValueProjection::<ArrayType>::into_projected(imported)?;
                            Ok(((x.clone() + x).into_value(), (imported.clone() + imported).into_value()))
                        }
                    },
                    move |x: BranchTracer| {
                        let imported =
                            ImportingContext::<Session, ThroughCapture>::import(x.context(), Value::Array(capture))?;
                        let x = ValueProjection::<ArrayType>::into_projected(x)?;
                        let imported = ValueProjection::<ArrayType>::into_projected(imported)?;
                        Ok(((x.clone() * x).into_value(), (imported.clone() * imported).into_value()))
                    },
                    x.into_value(),
                )?;
                Ok(ValueProjection::<ArrayType>::into_projected(live)?)
            },
            Vec::new(),
            (predicate_type, vector_type),
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();

        assert_eq!(staged.source_program().captures().len(), 2);
        let lowered = session.lower_staged_program(staged.staged_program(), None).unwrap();
        assert!(lowered.invocation().boundary_mapping().is_unread_input(0));
        assert!(lowered.invocation().boundary_mapping().is_unread_input(1));

        let compiled = session.compile_staged_function(staged).unwrap();
        let input = f32_vector(&session, &mesh, &[1.0, 2.0, 3.0, 4.0]);
        let true_output = compiled
            .executable()
            .execute(&session, (boolean_scalar(&session, &mesh, true), input.clone()))
            .unwrap();
        assert_eq!(true_output.copy_to_host().unwrap().elements::<f32>().unwrap(), vec![2.0, 4.0, 6.0, 8.0]);
        let false_output =
            compiled.executable().execute(&session, (boolean_scalar(&session, &mesh, false), input)).unwrap();
        assert_eq!(false_output.copy_to_host().unwrap().elements::<f32>().unwrap(), vec![1.0, 4.0, 9.0, 16.0]);
    }

    #[test]
    fn test_session_lower_staged_program_commits_outputs_for_boundary_shardings() {
        // A nullary function that returns an uncommitted capture on a mesh of one device leaves its output uncommitted
        // when it states no placement at its boundary, also when its options hold an empty list of input overrides,
        // which states nothing, and commits it when an output override states a placement.
        let client = cpu_client(1);
        let session = Session::builder().client(client).build().unwrap();
        let device = Device::from_pjrt(&client.addressable_devices().unwrap()[0]).unwrap();
        let mesh = DeviceMesh::new(LogicalMesh::single_device(), vec![device]).unwrap();
        let replicated = Sharding::replicated(mesh.logical_mesh().clone(), 0);
        let capture = session.place(3f32, PlacementOptions::default()).unwrap();
        let committed = |options: CompilationOptions| {
            let function: StatefulCompiledFunction<(), Type> = StatefulCompiledFunction::compile(
                |_, mut captures, ()| Ok(captures.remove(0)),
                vec![Value::Array(capture.clone())],
                (),
                &session,
                options,
            )
            .unwrap();
            let Value::Array(output) = function.execute(&session, ()).unwrap() else {
                unreachable!("the function returns an array")
            };
            assert_eq!(output.copy_to_host().unwrap().elements::<f32>().unwrap(), vec![3.0]);
            output.is_committed()
        };
        assert_eq!(
            [
                committed(CompilationOptions::new(mesh.clone())),
                committed(CompilationOptions::new(mesh.clone()).with_input_shardings(vec![])),
                committed(CompilationOptions::new(mesh.clone()).with_output_shardings(vec![replicated])),
            ],
            [false, false, true],
        );
    }

    #[test]
    fn test_session_lower_staged_program_commits_outputs_for_placement_requests() {
        // Every output of a function compiled for more than one device or for a named mesh is committed, so the
        // functions are lowered for the anonymous mesh of one device here, where only an explicit placement request
        // commits their outputs.
        let client = cpu_client(1);
        let session = Session::builder().client(client).build().unwrap();
        let device = Device::from_pjrt(&client.addressable_devices().unwrap()[0]).unwrap();
        let mesh = DeviceMesh::new(LogicalMesh::single_device(), vec![device]).unwrap();
        let sharded = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["device"])]).unwrap();

        // Staged types record no placement over auto mesh axes, so overrides and runtime placements over them leave
        // the same staged input type.
        let staged_type = ArrayType::new_static(DataType::F32, [2]).with_sharding(sharded.without_auto_axes()).unwrap();
        let lower = |function: fn(ArrayCompilationTracer, &Placement) -> ArrayCompilationTracer,
                     options: CompilationOptions| {
            let target = Placement::new(mesh.clone(), sharded.clone()).unwrap();
            stage::<ArrayType, ArrayType, _>(move |input| function(input, &target), staged_type.clone(), options)
                .unwrap()
                .into_inner()
                .lower(&session)
                .unwrap()
                .lowered_program()
                .clone()
        };
        let double = |input: ArrayCompilationTracer, _: &Placement| input.clone() + input;
        let double_and_place =
            |input: ArrayCompilationTracer, target: &Placement| (input.clone() + input).place(target, None).unwrap();
        let place_and_double = |input: ArrayCompilationTracer, target: &Placement| {
            let placed = input.place(target, None).unwrap();
            placed.clone() + placed
        };
        let constrain_and_double = |input: ArrayCompilationTracer, target: &Placement| {
            let constrained = input.constrain_sharding(target.sharding()).unwrap();
            constrained.clone() + constrained
        };

        // A function commits its outputs when it requests a placement explicitly anywhere, through a `place` with a
        // target, a sharding constraint, or any sharding override, as in JAX, whether or not that request produces
        // the outputs. Without an explicit request, the outputs keep the rule for the commitment of the inputs.
        let options = || CompilationOptions::new(mesh.clone());
        assert_eq!(
            [
                lower(double_and_place, options()),
                lower(place_and_double, options()),
                lower(constrain_and_double, options()),
                lower(double, options().with_output_shardings(vec![sharded.clone()])),
                lower(double, options().with_input_shardings(vec![sharded.clone()])),
                lower(double, options()),
            ]
            .map(|lowered| lowered.invocation().logical_committed_outputs().to_vec()),
            [vec![true], vec![true], vec![true], vec![true], vec![true], vec![false]],
        );

        // A request commits every output of the function, including outputs that it does not reach.
        let target = Placement::new(mesh.clone(), sharded.clone()).unwrap();
        let staged = stage::<ArrayType, (ArrayType, ArrayType), _>(
            move |input: ArrayCompilationTracer| {
                let placed = input.clone().place(&target, None).unwrap();
                (placed.clone() + placed, input)
            },
            staged_type.clone(),
            options(),
        )
        .unwrap()
        .into_inner();
        let lowered = staged.lower(&session).unwrap();
        assert_eq!(lowered.lowered_program().invocation().logical_committed_outputs(), &[true, true]);

        // A function that places its input as an override requests and one that places it as its runtime array is
        // placed lower to the same module, but only the first one requests the placement of its output explicitly.
        let requested = lower(double, options().with_input_shardings(vec![sharded.clone()]));
        let observed = lower(double, options().with_input_placements(vec![Some(sharded.clone())].into()));
        assert_eq!(requested.stable_hlo(), observed.stable_hlo());
        assert_eq!(
            (requested.invocation().logical_committed_outputs(), observed.invocation().logical_committed_outputs()),
            (&[true][..], &[false][..]),
        );

        // A call of a compiled function with a sharding override requests the placement of the boundary of that
        // function, like the shardings of a nested `jit` call in JAX, although a replicated override over an auto mesh
        // axis stages nothing. Every output of the calling function is therefore committed, including one that the
        // call does not produce. A call without overrides requests nothing.
        let vector_type = ArrayType::new_static(DataType::I32, [2]);
        let replicated = Sharding::replicated(mesh.logical_mesh().clone(), 1);
        let committed_outputs = |options: CompilationOptions| {
            let double = compile::<ArrayType, ArrayType, _>(
                |input| input.clone() + input,
                vector_type.clone(),
                &session,
                options,
            )
            .unwrap();
            let wrapper = stage::<ArrayType, (ArrayType, ArrayType), _>(
                |input| (double.call(input.clone()).unwrap(), input),
                vector_type.clone(),
                CompilationOptions::new(mesh.clone()),
            )
            .unwrap()
            .into_inner();
            wrapper.lower(&session).unwrap().lowered_program().invocation().logical_committed_outputs().to_vec()
        };
        assert_eq!(
            [
                committed_outputs(options().with_input_shardings(vec![replicated.clone()])),
                committed_outputs(options().with_output_shardings(vec![replicated])),
                committed_outputs(options()),
            ],
            [vec![true, true], vec![true, true], vec![false, false]],
        );
    }

    #[test]
    fn test_session_lower_program_rejects_misattributed_mesh_devices() {
        // A function compiled for a mesh that assigns the device of this process to another process, a device that
        // this process cannot address to this process, or a device of another process that the session does not know
        // (e.g., a mistyped identifier) is rejected before anything is lowered or compiled, as a placement of a capture
        // rejects it), so every process rejects it alike, also for a function without captures. Declaring the remote
        // device in the session admits its mesh, but the CPU client lists only local devices. Assigning the program
        // to that device therefore fails with `UnknownTargetDevice`.
        let client = cpu_client(1);
        let session = Session::builder().client(client).build().unwrap();
        let local = Device::from_pjrt(&client.addressable_devices().unwrap()[0]).unwrap();
        let (device_id, process_index) = (local.id(), local.process_index());
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(ArrayType::scalar(DataType::F32).into());
        let program: FlatProgram<Session> = builder.build(vec![input], vec![Placeholder], vec![Placeholder]).unwrap();
        let mesh = |device: Device| {
            let logical_mesh = LogicalMesh::new(vec![MeshAxis::new("q", 1, MeshAxisType::Explicit).unwrap()]).unwrap();
            DeviceMesh::new(logical_mesh, vec![device]).unwrap()
        };
        let error =
            |device: Device| session.lower_program(&program, 0, &CompilationOptions::new(mesh(device))).unwrap_err();
        let unknown = Device::new(999, process_index + 1);
        assert_eq!(
            [
                error(Device::new(device_id, process_index + 1)),
                error(Device::new(device_id + 999, process_index)),
                error(unknown),
            ],
            [
                Error::Array(Box::new(ArrayError::DeviceProcessIndexMismatch {
                    device_id,
                    expected: process_index + 1,
                    actual: process_index,
                })),
                Error::Array(Box::new(ArrayError::NonAddressableDevice { device_id: device_id + 999, process_index })),
                Error::Array(Box::new(ArrayError::UnknownDevice { device_id: 999, process_index: process_index + 1 })),
            ],
        );
        let declared = session_with_remote_devices(client, [unknown]);
        assert_eq!(
            declared.lower_program(&program, 0, &CompilationOptions::new(mesh(unknown))).err(),
            Some(Error::Compilation(CompilationError::UnknownTargetDevice { device: unknown })),
        );
    }

    #[test]
    fn test_session_lower_program_validates_capture_count() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let scalar_type = replicated_scalar_type(&mesh, DataType::F32);
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(scalar_type.into());
        let program = builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![input], vec![Placeholder], vec![Placeholder])
            .unwrap();

        assert!(matches!(
            session.lower_program(&program, 2, &CompilationOptions::new(mesh)),
            Err(Error::Core(core_error)) if matches!(
                core_error.as_ref(),
                CoreError::Program(ProgramError::InvalidArgument { message })
                    if *message == "`capture_count` is 2, but the program has only 1 flat input(s)",
            ),
        ));
    }

    #[test]
    fn test_session_lower_program_validates_input_shardings() {
        let client = cpu_client(2);
        let mesh = domain_mesh(client, "x", 2);
        let session = Session::builder().client(client).build().unwrap();
        let vector_type = ArrayType::new_static(DataType::F32, [4]);
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(vector_type.into());
        let output = builder.add_instruction(NegOperation::new(), Vec::new(), vec![input], None).unwrap()[0];
        let program: FlatProgram<Session> = builder.build(vec![output], vec![Placeholder], vec![Placeholder]).unwrap();
        let replicated = Sharding::replicated(mesh.logical_mesh().clone(), 1);

        // Wrong sharding count.
        assert!(matches!(
            session.lower_program(
                &program,
                0,
                &CompilationOptions::new(mesh.clone())
                    .with_input_shardings(vec![replicated.clone(), replicated.clone()]),
            ),
            Err(Error::Compilation(CompilationError::ShardingCountMismatch {
                side: BoundarySide::Input,
                expected: 1,
                actual: 2,
            })),
        ));
        assert!(matches!(
            session.lower_program(&program, 0, &CompilationOptions::new(mesh.clone()).with_input_shardings(Vec::new())),
            Err(Error::Compilation(CompilationError::ShardingCountMismatch {
                side: BoundarySide::Input,
                expected: 1,
                actual: 0,
            })),
        ));

        // Wrong sharding rank.
        let wrong_rank = Sharding::replicated(mesh.logical_mesh().clone(), 2);
        assert!(matches!(
            session.lower_program(
                &program,
                0,
                &CompilationOptions::new(mesh.clone()).with_input_shardings(vec![wrong_rank]),
            ),
            Err(Error::Core(core_error)) if matches!(
                core_error.as_ref(),
                CoreError::Sharding(ShardingError::ShardingRankMismatch { sharding_rank: 2, array_rank: 1 }),
            ),
        ));

        // Wrong mesh topology.
        let other_logical_mesh = LogicalMesh::new(vec![MeshAxis::new("y", 1, MeshAxisType::Auto).unwrap()]).unwrap();
        let wrong_mesh = Sharding::replicated(other_logical_mesh.clone(), 1);
        assert!(matches!(
            session.lower_program(
                &program,
                0,
                &CompilationOptions::new(mesh.clone()).with_input_shardings(vec![wrong_mesh]),
            ),
            Err(Error::Core(core_error)) if matches!(
                core_error.as_ref(),
                CoreError::Sharding(ShardingError::MeshMismatch { expected, actual })
                    if expected == mesh.logical_mesh() && actual == &other_logical_mesh,
            ),
        ));

        // Explicit `input_shardings` on a program with an external reference input.
        let reference_program = external_reference_read_program(replicated_vector_type(&mesh, 4));
        assert!(matches!(
            session.lower_program(
                &reference_program,
                0,
                &CompilationOptions::new(mesh).with_input_shardings(vec![replicated]),
            ),
            Err(Error::Compilation(CompilationError::UnsupportedReferenceAbi { reason }))
                if reason == "external reference inputs do not support explicit input shardings",
        ));
    }

    #[test]
    fn test_session_lower_program_compilation_options() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let compilation_options =
            SessionCompilationOptions::new().with_pjrt_compilation_options(PjrtCompilationOptions {
                matrix_unit_operand_precision: Precision::Highest as i32,
                ..Default::default()
            });
        let session = Session::builder().client(client).compilation_options(compilation_options).build().unwrap();
        let program = external_reference_read_program(replicated_vector_type(&mesh, 2));

        // Lowering starts from the template of the session and overlays the settings that it derives for the program.
        let lowered = session.lower_program(&program, 0, &CompilationOptions::new(mesh.clone())).unwrap();
        let options = lowered.invocation().pjrt_compilation_options();
        assert_eq!(options.matrix_unit_operand_precision, Precision::Highest as i32);
        assert_eq!(options.executable_build_options.as_ref().unwrap().partition_count, 1);

        // Compilation options that the options of one compilation supply replace the template for that compilation.
        let options = CompilationOptions::new(mesh).with_pjrt_compilation_options(PjrtCompilationOptions {
            compile_portable_executable: true,
            ..Default::default()
        });
        let lowered = session.lower_program(&program, 0, &options).unwrap();
        let options = lowered.invocation().pjrt_compilation_options();
        assert!(options.compile_portable_executable);
        assert_eq!(options.matrix_unit_operand_precision, Precision::Default as i32);
        assert_eq!(options.executable_build_options.as_ref().unwrap().partition_count, 1);
    }

    #[test]
    fn test_session_lower_program_compilation_options_with_pjrt_compilation_option_overrides() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let option = |value| OptionOverride { value: Some(value) };
        let mut pjrt_options =
            PjrtCompilationOptions { matrix_unit_operand_precision: Precision::Highest as i32, ..Default::default() };
        pjrt_options
            .environment_option_overrides
            .insert("xla_cpu_enable_fast_math".to_string(), option(OptionValue::BoolField(true)));
        pjrt_options
            .environment_option_overrides
            .insert("xla_cpu_fast_math_honor_nans".to_string(), option(OptionValue::BoolField(false)));
        let compilation_options = SessionCompilationOptions::new()
            .with_pjrt_compilation_options(pjrt_options)
            .with_pjrt_compilation_option_override("xla_cpu_fast_math_honor_division", OptionValue::BoolField(true));
        let session = Session::builder().client(client).compilation_options(compilation_options).build().unwrap();
        let program = external_reference_read_program(replicated_vector_type(&mesh, 2));

        // PJRT compilation option overrides are added to the template of the session, and they win over the overrides
        // of the same names that the template holds.
        let options = CompilationOptions::new(mesh)
            .with_pjrt_compilation_option_override("xla_cpu_enable_fast_math", OptionValue::BoolField(false))
            .with_pjrt_compilation_option_override("xla_cpu_fast_math_honor_infs", OptionValue::BoolField(true));
        let lowered = session.lower_program(&program, 0, &options).unwrap();
        let options = lowered.invocation().pjrt_compilation_options();
        assert_eq!(options.matrix_unit_operand_precision, Precision::Highest as i32);
        assert_eq!(
            options.environment_option_overrides,
            HashMap::from([
                ("xla_cpu_enable_fast_math".to_string(), option(OptionValue::BoolField(false))),
                ("xla_cpu_fast_math_honor_division".to_string(), option(OptionValue::BoolField(true))),
                ("xla_cpu_fast_math_honor_infs".to_string(), option(OptionValue::BoolField(true))),
                ("xla_cpu_fast_math_honor_nans".to_string(), option(OptionValue::BoolField(false))),
            ]),
        );
    }

    #[test]
    fn test_session_lower_program_pins_the_executable_to_the_mesh_devices() {
        // The mesh lists the devices of the client in reverse order, so its first shard lives on the second device.
        let client = cpu_client(2);
        let devices = client
            .addressable_devices()
            .unwrap()
            .iter()
            .rev()
            .map(|device| Device::from_pjrt(device).unwrap())
            .collect::<Vec<_>>();
        let logical_mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Auto).unwrap()]).unwrap();
        let mesh = DeviceMesh::new(logical_mesh, devices.clone()).unwrap();
        let session = Session::builder().client(client).build().unwrap();
        let sharding = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let input_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(4)]));
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(input_type.clone().into());
        let operation = CumulativeOperation::new(0, CumulativeKind::Sum);
        let output = builder.add_instruction(operation, Vec::new(), vec![input], None).unwrap()[0];
        let program: FlatProgram<Session> = builder.build(vec![output], vec![Placeholder], vec![Placeholder]).unwrap();
        let options = CompilationOptions::new(mesh.clone()).with_input_shardings(vec![sharding.clone()]);
        let lowered = session.lower_program(&program, 0, &options).unwrap();
        let compiled = session.compile_program(&lowered).unwrap();

        // The executable runs its partitions on the devices of the mesh, in mesh order.
        let assignment = compiled.executable().device_assignment().unwrap();
        assert_eq!((assignment.replica_count(), assignment.computation_count()), (1, 2));
        assert_eq!(
            vec![assignment.device_id(0, 0).unwrap(), assignment.device_id(0, 1).unwrap()],
            devices.iter().map(Device::id).collect::<Vec<_>>(),
        );

        // A prefix sum depends on the order of the shards, so it is only correct when each partition runs on the
        // device that holds its shard.
        let input = Array::from_host_buffer(
            &session,
            input_type,
            mesh,
            Some(sharding),
            values_to_bytes::<f32>(&[1.0, 2.0, 3.0, 4.0]).as_slice(),
        )
        .unwrap();
        let outputs = session.execute_using_arrays(&compiled, vec![input]).unwrap();
        assert_eq!(outputs[0].copy_to_host().unwrap().elements::<f32>().unwrap(), vec![1.0, 3.0, 6.0, 10.0]);
    }

    #[test]
    fn test_session_lower_program_closes_unconstrained_output_shardings() {
        let client = cpu_client(4);
        let session = Session::builder().client(client).build().unwrap();
        let logical_mesh = LogicalMesh::new(vec![
            MeshAxis::new("x", 2, MeshAxisType::Auto).unwrap(),
            MeshAxis::new("r", 2, MeshAxisType::Auto).unwrap(),
        ])
        .unwrap();
        let devices = client.addressable_devices().unwrap();
        let devices = devices.iter().map(|device| Device::from_pjrt(device).unwrap()).collect();
        let mesh = DeviceMesh::new(logical_mesh.clone(), devices).unwrap();
        let input_type = ArrayType::new_static(DataType::I32, [4, 4]);
        let input_sharding = Sharding::new(
            logical_mesh.clone(),
            vec![ShardingDimension::sharded(["x"]), ShardingDimension::sharded(["r"])],
        )
        .unwrap();
        let open_sharding =
            Sharding::new(logical_mesh, vec![ShardingDimension::sharded(["x"]), ShardingDimension::unconstrained()])
                .unwrap();
        let target = Placement::new(mesh.clone(), open_sharding.clone()).unwrap();
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(input_type.clone().into());
        let output =
            builder.add_instruction(PlaceOperation::new(target, None), Vec::new(), vec![input], None).unwrap()[0];
        let program: FlatProgram<Session> = builder.build(vec![output], vec![Placeholder], vec![Placeholder]).unwrap();

        // An output override with an unconstrained dimension is closed at the function boundary like the target of the
        // `place` that produces the output, because the runtime placement of the output reads that dimension as
        // replicated. Without either, the compiler would keep the split of the input along `r` on that dimension.
        let options = CompilationOptions::new(mesh.clone())
            .with_input_shardings(vec![input_sharding.clone()])
            .with_output_shardings(vec![open_sharding.clone()]);
        let lowered = session.lower_program(&program, 0, &options).unwrap();
        assert_eq!(
            lowered.stable_hlo(),
            indoc! {r#"
                module {
                  sdy.mesh @mesh = <["x"=2, "r"=2]>
                  func.func @main(%arg0: tensor<4x4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"r"}]>}) -> (tensor<4x4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>}) {
                    %0 = sdy.sharding_constraint %arg0 <@mesh, [{"x"}, {?}]> : tensor<4x4xi32>
                    return %0 : tensor<4x4xi32>
                  }
                }
            "#},
        );
        let compiled = session.compile_program(&lowered).unwrap();
        let values = (0..16).collect::<Vec<i32>>();
        let input = Array::from_host_buffer(&session, input_type, mesh, Some(input_sharding), values_to_bytes(&values))
            .unwrap();
        let outputs = session.execute_using_arrays(&compiled, vec![input]).unwrap();
        assert_eq!(outputs[0].sharding(), &open_sharding);
        assert_eq!(
            outputs[0].shards().iter().map(|shard| shard.shape().to_string()).collect::<Vec<_>>(),
            vec!["[2, 4]", "[2, 4]", "[2, 4]", "[2, 4]"],
        );
        assert_eq!(
            outputs[0]
                .shards()
                .iter()
                .map(|shard| values_from_bytes::<i32>(&shard.copy_to_host_bytes().unwrap()))
                .collect::<Vec<_>>(),
            vec![
                (0..8).collect::<Vec<_>>(),
                (0..8).collect::<Vec<_>>(),
                (8..16).collect::<Vec<_>>(),
                (8..16).collect::<Vec<_>>(),
            ],
        );
    }

    #[test]
    fn test_session_lower_program_closes_unconstrained_output_type_shardings() {
        let client = cpu_client(4);
        let session = Session::builder().client(client).build().unwrap();
        let logical_mesh = LogicalMesh::new(vec![
            MeshAxis::new("x", 2, MeshAxisType::Auto).unwrap(),
            MeshAxis::new("r", 2, MeshAxisType::Auto).unwrap(),
        ])
        .unwrap();
        let devices = client.addressable_devices().unwrap();
        let devices = devices.iter().map(|device| Device::from_pjrt(device).unwrap()).collect();
        let mesh = DeviceMesh::new(logical_mesh.clone(), devices).unwrap();
        let input_type = ArrayType::new_static(DataType::I32, [4, 4]);
        let input_sharding = Sharding::new(
            logical_mesh.clone(),
            vec![ShardingDimension::sharded(["x"]), ShardingDimension::replicated()],
        )
        .unwrap();
        let open_sharding = Sharding::new(
            logical_mesh.clone(),
            vec![ShardingDimension::sharded(["x"]), ShardingDimension::unconstrained()],
        )
        .unwrap();
        let output_sharding =
            Sharding::new(logical_mesh, vec![ShardingDimension::replicated(), ShardingDimension::unconstrained()])
                .unwrap();
        let target = Placement::new(mesh.clone(), open_sharding).unwrap();
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(input_type.clone().into());
        let placed =
            builder.add_instruction(PlaceOperation::new(target, None), Vec::new(), vec![input], None).unwrap()[0];
        let output = builder.add_instruction(AddOperation::new(), Vec::new(), vec![placed, placed], None).unwrap()[0];
        let program: FlatProgram<Session> = builder.build(vec![output], vec![Placeholder], vec![Placeholder]).unwrap();

        // The output type inherits the unconstrained dimension of the `place` target, but that `place` does not produce
        // the output. Its annotation closes that dimension like the target of a `place` that produces an output, so
        // that the compiler returns the buffers that the runtime placement of the output describes.
        let options = CompilationOptions::new(mesh.clone()).with_input_shardings(vec![input_sharding.clone()]);
        let lowered = session.lower_program(&program, 0, &options).unwrap();
        assert_eq!(
            lowered.stable_hlo(),
            indoc! {r#"
                module {
                  sdy.mesh @mesh = <["x"=2, "r"=2]>
                  func.func @main(%arg0: tensor<4x4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>}) -> (tensor<4x4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) {
                    %0 = sdy.sharding_constraint %arg0 <@mesh, [{"x"}, {?}]> : tensor<4x4xi32>
                    %1 = stablehlo.add %0, %0 : tensor<4x4xi32>
                    return %1 : tensor<4x4xi32>
                  }
                }
            "#},
        );
        let compiled = session.compile_program(&lowered).unwrap();
        let values = (0..16).collect::<Vec<i32>>();
        let input = Array::from_host_buffer(&session, input_type, mesh, Some(input_sharding), values_to_bytes(&values))
            .unwrap();
        let outputs = session.execute_using_arrays(&compiled, vec![input]).unwrap();
        assert_eq!(outputs[0].sharding(), &output_sharding);
        assert_eq!(
            outputs[0].shards().iter().map(|shard| shard.shape().to_string()).collect::<Vec<_>>(),
            vec!["[4, 4]", "[4, 4]", "[4, 4]", "[4, 4]"],
        );
        assert_eq!(
            outputs[0]
                .shards()
                .iter()
                .map(|shard| values_from_bytes::<i32>(&shard.copy_to_host_bytes().unwrap()))
                .collect::<Vec<_>>(),
            vec![(0..16).map(|value| 2 * value).collect::<Vec<_>>(); 4],
        );
    }

    #[test]
    fn test_session_lower_program_closes_unconstrained_input_shardings() {
        let client = cpu_client(4);
        let session = Session::builder().client(client).build().unwrap();
        let logical_mesh = LogicalMesh::new(vec![
            MeshAxis::new("x", 2, MeshAxisType::Auto).unwrap(),
            MeshAxis::new("r", 2, MeshAxisType::Auto).unwrap(),
        ])
        .unwrap();
        let devices = client.addressable_devices().unwrap();
        let devices = devices.iter().map(|device| Device::from_pjrt(device).unwrap()).collect();
        let mesh = DeviceMesh::new(logical_mesh.clone(), devices).unwrap();
        let input_type = ArrayType::new_static(DataType::I32, [4, 4]);
        let input_sharding = Sharding::new(
            logical_mesh.clone(),
            vec![ShardingDimension::sharded(["x"]), ShardingDimension::unconstrained()],
        )
        .unwrap();
        let target_sharding =
            Sharding::new(logical_mesh, vec![ShardingDimension::sharded(["x"]), ShardingDimension::sharded(["r"])])
                .unwrap();
        let target = Placement::new(mesh.clone(), target_sharding).unwrap();
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(input_type.clone().into());
        let placed =
            builder.add_instruction(PlaceOperation::new(target, None), Vec::new(), vec![input], None).unwrap()[0];
        let output = builder.add_instruction(AddOperation::new(), Vec::new(), vec![placed, placed], None).unwrap()[0];
        let program: FlatProgram<Session> = builder.build(vec![output], vec![Placeholder], vec![Placeholder]).unwrap();

        // An array placed with an unconstrained dimension stores it replicated, so the executable input that
        // it enters as is annotated with that dimension closed, whether its placement is an input override or the
        // observed placement of the runtime array. Otherwise, the compiler could shard that dimension and expect
        // smaller buffers than the array supplies.
        let values = (0..16).collect::<Vec<i32>>();
        for options in [
            CompilationOptions::new(mesh.clone()).with_input_shardings(vec![input_sharding.clone()]),
            CompilationOptions::new(mesh.clone()).with_input_placements(vec![Some(input_sharding.clone())].into()),
        ] {
            let lowered = session.lower_program(&program, 0, &options).unwrap();
            assert_eq!(
                lowered.stable_hlo(),
                indoc! {r#"
                    module {
                      sdy.mesh @mesh = <["x"=2, "r"=2]>
                      func.func @main(%arg0: tensor<4x4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>}) -> (tensor<4x4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{?}, {?}]>}) {
                        %0 = sdy.sharding_constraint %arg0 <@mesh, [{"x"}, {"r"}]> : tensor<4x4xi32>
                        %1 = stablehlo.add %0, %0 : tensor<4x4xi32>
                        return %1 : tensor<4x4xi32>
                      }
                    }
                "#},
            );
            let compiled = session.compile_program(&lowered).unwrap();
            let input = Array::from_host_buffer(
                &session,
                input_type.clone(),
                mesh.clone(),
                Some(input_sharding.clone()),
                values_to_bytes(&values),
            )
            .unwrap();
            assert_eq!(
                input.shards().iter().map(|shard| shard.shape().to_string()).collect::<Vec<_>>(),
                vec!["[2, 4]", "[2, 4]", "[2, 4]", "[2, 4]"],
            );
            let outputs = session.execute_using_arrays(&compiled, vec![input]).unwrap();
            // The output is open over the auto axes, and the compiler keeps the placement of the `place` target.
            assert_eq!(outputs[0].sharding().to_string(), "{mesh<['x'=2:auto, 'r'=2:auto]>, [{'x'}, {'r'}]}");
            assert_eq!(
                outputs[0].shards().iter().map(|shard| shard.shape().to_string()).collect::<Vec<_>>(),
                vec!["[2, 2]", "[2, 2]", "[2, 2]", "[2, 2]"],
            );
            assert_eq!(
                outputs[0].copy_to_host().unwrap().elements::<i32>().unwrap(),
                values.iter().map(|value| 2 * value).collect::<Vec<_>>(),
            );
        }
    }

    #[test]
    fn test_session_lower_program_keeps_requested_unconstrained_sharding_on_the_anonymous_mesh() {
        let client = cpu_client(1);
        let session = Session::builder().client(client).build().unwrap();
        let r#type = ArrayType::new_static(DataType::I32, [4]);
        let values = [0i32, 1, 2, 3];
        let input = Array::from_host_buffer(&session, r#type.clone(), None, None, values_to_bytes(&values)).unwrap();
        let mesh = input.mesh();
        let unconstrained =
            Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::unconstrained()]).unwrap();
        let target = Placement::new(mesh.clone(), unconstrained.clone()).unwrap();
        let options = || CompilationOptions::new(mesh.clone());

        // Both an output that forwards an input and one produced by an explicit placement retain the requested
        // metadata. The anonymous type omits its sharding, and every executable buffer holds the full extent.
        let identity = compile::<ArrayType, ArrayType, _>(
            |x: ArrayCompilationTracer| x,
            r#type.clone(),
            &session,
            options().with_input_shardings(vec![unconstrained.clone()]),
        )
        .unwrap();
        let placed = compile::<ArrayType, ArrayType, _>(
            |x: ArrayCompilationTracer| x.place(&target, None).unwrap(),
            r#type.clone(),
            &session,
            options(),
        )
        .unwrap();
        for function in [identity, placed] {
            let executed = function.executable().execute(&session, input.clone()).unwrap();
            let called = function.call(input.clone()).unwrap();
            for output in [executed, called] {
                assert_eq!(output.r#type().as_ref(), &r#type);
                assert_eq!(output.mesh(), mesh);
                assert_eq!(output.sharding(), &unconstrained);
                assert!(output.is_committed());
                let shard = output.addressable_shards().next().unwrap();
                assert_eq!(shard.shape().as_slice(), &[4]);
                assert_eq!(values_from_bytes::<i32>(&shard.copy_to_host_bytes().unwrap()), values);
            }
        }
    }

    #[test]
    fn test_session_lower_program_places_outputs_that_return_inputs_as_their_inputs() {
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let mesh = domain_mesh(client, "x", 2);
        let input_type = ArrayType::new_static(DataType::Zero, [4]);
        let sharded = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(input_type.clone().into());
        let output =
            builder.add_instruction(PlaceOperation::new(None, None), Vec::new(), vec![input], None).unwrap()[0];
        let program: FlatProgram<Session> = builder.build(vec![output], vec![Placeholder], vec![Placeholder]).unwrap();

        // A `place` without a target returns its input where it is. An output of the zero data type has no buffer whose
        // placement the compiler could report, so it takes the placement that the input enters with.
        let options = CompilationOptions::new(mesh.clone()).with_input_shardings(vec![sharded.clone()]);
        let lowered = session.lower_program(&program, 0, &options).unwrap();
        let compiled = session.compile_program(&lowered).unwrap();
        let input = Array::from_host_buffer(&session, input_type, mesh, Some(sharded.clone()), []).unwrap();
        let outputs = session.execute_using_arrays(&compiled, vec![input]).unwrap();
        assert_eq!(outputs[0].sharding(), &sharded);
        assert_eq!(
            outputs[0].shards().iter().map(|shard| shard.shape().to_string()).collect::<Vec<_>>(),
            vec!["[2]", "[2]"],
        );
    }

    #[test]
    fn test_session_lower_program_places_outputs_of_calls_as_their_callees() {
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let mesh = domain_mesh(client, "x", 2);
        let input_type = ArrayType::new_static(DataType::Zero, [4]);
        let replicated = Sharding::replicated(mesh.logical_mesh().clone(), 1);
        let sharded = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let placing_callee = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let input = builder.add_input(input_type.clone().into());
            let target = Placement::new(mesh.clone(), sharded.clone()).unwrap();
            let output =
                builder.add_instruction(PlaceOperation::new(target, None), Vec::new(), vec![input], None).unwrap()[0];
            builder
                .build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])
                .unwrap()
        };
        let forwarding_callee = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let input = builder.add_input(input_type.clone().into());
            builder
                .build::<Vec<Constant>, Vec<Constant>>(vec![input], vec![Placeholder], vec![Placeholder])
                .unwrap()
        };
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let placing_callee = builder.import_region(placing_callee.entry_region_ref());
        let forwarding_callee = builder.import_region(forwarding_callee.entry_region_ref());
        let replicated_input = builder.add_input(input_type.clone().into());
        let sharded_input = builder.add_input(input_type.clone().into());
        let call = |builder: &mut ProgramBuilder<Constant, Operation>, callee, input| {
            builder
                .add_instruction(Operation::Call(CallOperation::new(0)), vec![callee], vec![input], None)
                .unwrap()[0]
        };
        let placed = call(&mut builder, placing_callee, replicated_input);
        let forwarded = call(&mut builder, forwarding_callee, sharded_input);
        let program = builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![placed, forwarded], vec![Placeholder; 2], vec![Placeholder; 2])
            .unwrap();

        // A `call` whose callee places its output or returns one of its inputs places its own output as the callee
        // does. An output of the zero data type has no buffer whose placement the compiler could report, so it takes
        // its placement from the `place` in the callee or from the input that the call forwards.
        let options =
            CompilationOptions::new(mesh.clone()).with_input_shardings(vec![replicated.clone(), sharded.clone()]);
        let lowered = session.lower_program(&program, 0, &options).unwrap();
        let compiled = session.compile_program(&lowered).unwrap();
        let replicated_input =
            Array::from_host_buffer(&session, input_type.clone(), mesh.clone(), Some(replicated), []).unwrap();
        let sharded_input = Array::from_host_buffer(&session, input_type, mesh, Some(sharded.clone()), []).unwrap();
        let outputs = session.execute_using_arrays(&compiled, vec![replicated_input, sharded_input]).unwrap();
        assert_eq!(outputs[0].sharding(), &sharded);
        assert_eq!(outputs[1].sharding(), &sharded);
        assert_eq!(
            outputs[0].shards().iter().map(|shard| shard.shape().to_string()).collect::<Vec<_>>(),
            vec!["[2]", "[2]"],
        );
        assert_eq!(
            outputs[1].shards().iter().map(|shard| shard.shape().to_string()).collect::<Vec<_>>(),
            vec!["[2]", "[2]"],
        );
    }

    #[test]
    fn test_session_lower_program_places_completed_device_reductions_as_their_types() {
        let client = cpu_client(1);
        let session = Session::builder().client(client).build().unwrap();
        let device = Device::from_pjrt(&client.addressable_devices().unwrap()[0]).unwrap();
        let logical_mesh = LogicalMesh::new(vec![MeshAxis::new("x", 1, MeshAxisType::Explicit).unwrap()]).unwrap();
        let mesh = DeviceMesh::new(logical_mesh.clone(), vec![device]).unwrap();
        let replicated = Sharding::replicated(logical_mesh, 1);
        let unreduced = replicated.clone().with_unreduced_axes(["x"]).unwrap();
        let input_type = ArrayType::new_static(DataType::F32, [2]).with_sharding(unreduced).unwrap();
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(input_type.clone().into());
        let output = builder
            .add_instruction(PlaceOperation::new(PlacementRequest::from(device), None), Vec::new(), vec![input], None)
            .unwrap()[0];
        let program: FlatProgram<Session> = builder.build(vec![output], vec![Placeholder], vec![Placeholder]).unwrap();

        // A device target completes the pending reduction of its input along `x`, which has one device, so its output
        // is placed and annotated as its type states rather than as the input that it is computed from, and `exp`
        // applies to that output.
        let lowered = session.lower_program(&program, 0, &CompilationOptions::new(mesh.clone())).unwrap();
        assert_eq!(
            lowered.stable_hlo(),
            indoc! {r#"
                module {
                  sdy.mesh @mesh = <["x"=1]>
                  func.func @main(%arg0: tensor<2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}], unreduced={"x"}>}) -> (tensor<2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}], replicated={"x"}>}) {
                    %0 = sdy.sharding_constraint %arg0 <@mesh, [{}], replicated={"x"}> : tensor<2xf32>
                    return %0 : tensor<2xf32>
                  }
                }
            "#},
        );
        let compiled = session.compile_program(&lowered).unwrap();
        let input =
            Array::from_host_buffer(&session, input_type, mesh.clone(), None, values_to_bytes(&[1f32, 2.])).unwrap();
        let outputs = session.execute_using_arrays(&compiled, vec![input]).unwrap();
        assert_eq!(outputs[0].mesh(), &mesh);
        assert_eq!(outputs[0].sharding(), &replicated);
        assert_eq!(outputs[0].copy_to_host().unwrap().elements::<f32>().unwrap(), vec![1f32, 2.]);
        let exponential = outputs[0].exp().unwrap();
        assert_eq!(exponential.sharding(), &replicated);
        assert_eq!(exponential.copy_to_host().unwrap().elements::<f32>().unwrap(), vec![1f32.exp(), 2f32.exp()]);
    }

    #[test]
    fn test_session_lower_program_places_retained_array_outputs_as_their_arrays() {
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let mesh = domain_mesh(client, "x", 2);
        let zero_type = ArrayType::new_static(DataType::Zero, [4]);
        let sharded = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let array =
            Array::from_host_buffer(&session, zero_type.clone(), mesh.clone(), Some(sharded.clone()), []).unwrap();
        let retained = RetainedArray::new(&array).with_declared_type(zero_type.clone());
        let source = SessionConstant::from(retained.clone());
        let callee = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let output = builder.add_constant(Constant::Session(retained.clone()));
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], Vec::new(), vec![Placeholder]).unwrap()
        };
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let callee = builder.import_region(callee.entry_region_ref());
        let returned = builder.add_constant(Constant::Session(retained));
        let called = builder
            .add_instruction(Operation::Call(CallOperation::new(0)), vec![callee], Vec::new(), None)
            .unwrap()[0];
        let program = builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![returned, called], Vec::new(), vec![Placeholder; 2])
            .unwrap();

        // A retained array of the zero data type has no buffer whose placement the compiler could report, so an output
        // that returns it, directly or from the callee of a `call`, takes the placement of the retained array.
        let lowered = session.lower_program(&program, 0, &CompilationOptions::new(mesh.clone())).unwrap();
        let compiled = session.compile_program(&lowered).unwrap();

        // The executable receives the retained array as its hidden session constant input.
        let outputs = session.execute_using_arrays(&compiled, vec![array]).unwrap();
        let output_type = zero_type.with_sharding(Sharding::replicated(mesh.logical_mesh().clone(), 1)).unwrap();
        assert_eq!(outputs[0].r#type().as_ref(), &output_type);
        assert_eq!(outputs[0].sharding(), &sharded);
        assert_eq!(
            outputs[0].shards().iter().map(|shard| shard.shape().to_string()).collect::<Vec<_>>(),
            vec!["[2]", "[2]"],
        );
        assert_eq!(outputs[1].r#type().as_ref(), &output_type);
        assert_eq!(outputs[1].sharding(), &sharded);
        assert_eq!(
            outputs[1].shards().iter().map(|shard| shard.shape().to_string()).collect::<Vec<_>>(),
            vec!["[2]", "[2]"],
        );
        outputs[0].block_until_ready().unwrap();
        outputs[1].block_until_ready().unwrap();

        // Retargeting the same program to a singleton mesh places both outputs as the bound hidden input.
        let singleton = DeviceMesh::new(LogicalMesh::single_device(), vec![mesh.devices()[0]]).unwrap();
        let replicated = Sharding::replicated(singleton.logical_mesh().clone(), 1);
        let lowered = session.lower_program(&program, 0, &CompilationOptions::new(singleton)).unwrap();
        let [binding] = lowered.session_constants() else { panic!("expected one hidden input") };
        assert_eq!(binding.source(), &source);
        assert_eq!(binding.input().sharding(), &replicated);
        assert_eq!(lowered.invocation().logical_output_shardings(), &[replicated.clone(), replicated]);
    }

    #[test]
    fn test_session_lower_program_keeps_pending_reductions_of_input_overrides() {
        // An input sharding override states the placement with which its input arrives, a pending sum over an auto
        // axis included, so the boundary of the executable keeps it and the program can complete it (e.g., the reshard
        // that `Array::to_placement` compiles from such a source onto a sharding without unreduced axes). A runtime
        // placement with the same pending sum is dropped instead, because no value of the program can carry it, and
        // input preparation then rejects an input with that sum pending.
        let client = cpu_client(2);
        let mesh = two_device_mesh(client, MeshAxisType::Auto);
        let session = Session::builder().client(client).build().unwrap();
        let vector_type = ArrayType::new_static(DataType::F32, [1]);
        let replicated = Sharding::replicated(mesh.logical_mesh().clone(), 1);
        let unreduced = replicated.clone().with_unreduced_axes(["x"]).unwrap();
        let contributions = || {
            let buffers = client
                .addressable_devices()
                .unwrap()
                .into_iter()
                .zip([1.0f32, 2.0])
                .map(|(device, value)| {
                    client.buffer(value.to_ne_bytes().as_slice(), BufferType::F32, [1], None, device, None).unwrap()
                })
                .collect();
            Array::from_addressable_buffers(
                &session,
                vector_type.clone(),
                mesh.clone(),
                Some(unreduced.clone()),
                buffers,
            )
            .unwrap()
        };
        let options = CompilationOptions::new(mesh.clone())
            .with_input_shardings(vec![unreduced.clone()])
            .with_output_shardings(vec![replicated.clone()]);
        let function: CompiledFunction<ArrayType, ArrayType> =
            compile(|x| x, vector_type.clone(), &session, options).unwrap();
        let output = function.executable().execute(&session, contributions()).unwrap();
        assert_eq!(output.sharding(), &replicated);
        assert_eq!(output.copy_to_host().unwrap().elements::<f32>().unwrap(), vec![3.0]);

        // `Array::to_placement` and `Array::into_placement` take the compiled path for such a source, and each compiles
        // its reshard once.
        let placement = Placement::new(mesh.clone(), replicated.clone()).unwrap();
        for consumes in [false, true] {
            let mut program_counts = Vec::new();
            for _ in 0..2 {
                let output = match consumes {
                    false => contributions().to_placement(&session, placement.clone()),
                    true => contributions().into_placement(&session, placement.clone()),
                };
                assert_eq!(output.unwrap().copy_to_host().unwrap().elements::<f32>().unwrap(), vec![3.0]);
                program_counts.push(session.cached_program_count());
            }
            assert_eq!(program_counts[0], program_counts[1]);
        }
    }

    #[test]
    fn test_session_lower_program_validates_call_boundaries() {
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let mesh = domain_mesh(client, "x", 2);
        let devices = mesh.devices().to_vec();
        let single_device_mesh = |device: Device| {
            let logical_mesh = LogicalMesh::new(vec![MeshAxis::new("x", 1, MeshAxisType::Explicit).unwrap()]).unwrap();
            DeviceMesh::new(logical_mesh, vec![device]).unwrap()
        };
        let (first_mesh, second_mesh) = (single_device_mesh(devices[0]), single_device_mesh(devices[1]));
        let replicated = Sharding::replicated(mesh.logical_mesh().clone(), 1);
        let sharded = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let vector_type = ArrayType::new_static(DataType::F32, [4]);
        let extent = DimensionVariable::new("n", DimensionBounds::new(1, Some(8)).unwrap());
        let dynamic_type = ArrayType::new(DataType::F32, Shape::new(vec![extent.into()]));

        // Program `(x, y) -> (call(x), y)`, whose callee is an identity with an output override over the devices of
        // `callee_mesh`.
        let program = |callee_mesh: &DeviceMesh, sharding: &Sharding, extra_type: &ArrayType| {
            let callee = {
                let mut builder = ProgramBuilder::<Constant, Operation>::new();
                let input = builder.add_input(vector_type.clone().into());
                let callee =
                    builder.build::<Vec<Constant>, Vec<Constant>>(vec![input], vec![Placeholder], vec![Placeholder]);
                Arc::new(callee.unwrap())
            };
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let input = builder.add_input(vector_type.clone().into());
            let extra = builder.add_input(extra_type.clone().into());
            let callee_region = builder.intern_callee(&callee, None).unwrap();
            let call = CallOperation::new(0).with_boundary(Some(callee_mesh), Vec::new(), vec![Some(sharding.clone())]);
            let output =
                builder.add_instruction(Operation::Call(call), vec![callee_region], vec![input], None).unwrap()[0];
            builder
                .build::<Vec<Constant>, Vec<Constant>>(vec![output, extra], vec![Placeholder; 2], vec![Placeholder; 2])
                .unwrap()
        };
        let single_replicated = Sharding::replicated(first_mesh.logical_mesh().clone(), 1);

        // A call of a function compiled for other devices cannot run inside a program compiled for these devices, as
        // JAX rejects a nested `jit` whose shardings name other devices, whereas a call of a function compiled for the
        // same devices can.
        let options = CompilationOptions::new(first_mesh.clone());
        assert!(matches!(
            session.lower_program(&program(&second_mesh, &single_replicated, &vector_type), 0, &options),
            Err(Error::Compilation(CompilationError::CalleeMeshMismatch { callee, program_mesh }))
                if callee == second_mesh && program_mesh == first_mesh,
        ));
        assert_eq!(
            Error::Compilation(CompilationError::CalleeMeshMismatch {
                callee: second_mesh.clone(),
                program_mesh: first_mesh.clone(),
            })
            .to_string(),
            "cannot `call` a function compiled for the devices [1] of mesh `['x'=1:explicit]` inside a program \
             compiled for the devices [0] of mesh `['x'=1:explicit]`",
        );
        let lowered = session
            .lower_program(
                &program(&first_mesh, &single_replicated, &vector_type),
                0,
                &CompilationOptions::new(first_mesh.clone()),
            )
            .unwrap();
        assert_eq!(lowered.invocation().logical_output_shardings(), &[single_replicated.clone(), single_replicated]);

        // The replicas of a bounded dynamic program cannot enforce a call override that splits a value, as they cannot
        // enforce such a `place`, while a replicated override is what every replica computes anyway.
        assert!(matches!(
            session.lower_program(&program(&mesh, &sharded, &dynamic_type), 0, &CompilationOptions::new(mesh.clone())),
            Err(Error::Lowering(LoweringError::UnsupportedOperation { operation, reason }))
                if operation == CALL_OPERATION_NAME
                    && reason == "bounded dynamic multi-device programs currently require fully replicated boundary \
                                  shardings of called functions because Shardy rejects dynamic tensors",
        ));
        let lowered = session
            .lower_program(&program(&mesh, &replicated, &dynamic_type), 0, &CompilationOptions::new(mesh.clone()))
            .unwrap();
        assert_eq!(lowered.invocation().logical_output_shardings(), &[replicated.clone(), replicated.clone()]);
        let lowered = session
            .lower_program(&program(&mesh, &sharded, &vector_type), 0, &CompilationOptions::new(mesh.clone()))
            .unwrap();
        assert_eq!(lowered.invocation().logical_output_shardings(), &[sharded, replicated]);
    }

    #[test]
    fn test_session_lower_program_rejects_uneven_shardings() {
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let mesh = domain_mesh(client, "x", 2);
        let replicated = Sharding::replicated(mesh.logical_mesh().clone(), 1);
        let sharded = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let compile_placed = |extent: usize, options: CompilationOptions| {
            let target = Placement::new(mesh.clone(), replicated.clone()).unwrap();
            compile::<ArrayType, ArrayType, _>(
                move |input| input.place(&target, None).unwrap(),
                ArrayType::new_static(DataType::F32, [extent]),
                &session,
                options,
            )
        };
        let uneven = |position| {
            Error::Compilation(CompilationError::UnevenBoundarySharding {
                position,
                dimension: 0,
                extent: 5,
                shard_count: 2,
            })
        };

        // Both an override and a resident array's placement can split the public input unevenly.
        let input_options = CompilationOptions::new(mesh.clone()).with_input_shardings(vec![sharded.clone()]);
        let input_error = compile_placed(5, input_options).err().unwrap();
        assert_eq!(input_error, uneven(BoundaryPosition::Input(0)));
        assert_eq!(
            input_error.to_string(),
            "the sharding of input 0 splits dimension 0 of extent 5 into 2 shards, but the boundary of an \
             executable requires shards of equal extent, while XLA pads the last shards of an uneven split",
        );
        let placement_options =
            CompilationOptions::new(mesh.clone()).with_input_placements(vec![Some(sharded.clone())].into());
        assert_eq!(compile_placed(5, placement_options).err(), Some(uneven(BoundaryPosition::Input(0))));

        // An output that the executable returns split unevenly would not match its runtime placement either.
        let output_options = CompilationOptions::new(mesh.clone()).with_output_shardings(vec![sharded.clone()]);
        assert_eq!(compile_placed(5, output_options).err(), Some(uneven(BoundaryPosition::Output(0))));

        // One capture and one retained array precede the public input in the executable. Each error identifies the
        // position within its own group, even when that group starts after other executable inputs.
        for (capture, retained, public, position) in [
            (&sharded, &replicated, &replicated, BoundaryPosition::Capture(0)),
            (&replicated, &sharded, &replicated, BoundaryPosition::RetainedArray(0)),
            (&replicated, &replicated, &sharded, BoundaryPosition::Input(0)),
        ] {
            let r#type = ArrayType::new_static(DataType::F32, [5]);
            let array = Array::from_host_buffer(
                &session,
                r#type.clone(),
                mesh.clone(),
                Some(retained.clone()),
                values_to_bytes(&[1f32; 5]),
            )
            .unwrap();
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let capture_input = builder.add_input(r#type.clone().into());
            let retained_input = builder.add_constant(Constant::Session(RetainedArray::new(&array)));
            let public_input = builder.add_input(r#type.into());
            let outputs = [capture_input, retained_input, public_input]
                .map(|input| builder.add_instruction(NegOperation::new(), Vec::new(), vec![input], None).unwrap()[0]);
            let program = builder
                .build::<Vec<Constant>, Vec<Constant>>(outputs.to_vec(), vec![Placeholder; 2], vec![Placeholder; 3])
                .unwrap();
            let options = CompilationOptions::new(mesh.clone())
                .with_capture_placements(vec![Some(capture.clone())].into())
                .with_input_placements(vec![Some(public.clone())].into());
            assert_eq!(session.lower_program(&program, 1, &options).err(), Some(uneven(position)));
        }

        // Even splits compile, and the executable returns the exact shards of its runtime placement.
        let options = CompilationOptions::new(mesh.clone()).with_input_shardings(vec![sharded.clone()]);
        let input = Array::from_host_buffer(
            &session,
            ArrayType::new_static(DataType::F32, [4]),
            mesh.clone(),
            Some(sharded.clone()),
            values_to_bytes(&[0f32, 1., 2., 3.]),
        )
        .unwrap();
        let output = compile_placed(4, options).unwrap().executable().execute(&session, input).unwrap();
        output.block_until_ready().unwrap();
        assert_eq!(output.sharding(), &replicated);
        assert!(output.is_committed());
        assert_eq!(output.shards().iter().map(|shard| shard.shape().to_string()).collect::<Vec<_>>(), ["[4]", "[4]"]);
        assert_eq!(
            output.shards().iter().map(|shard| shard.copy_to_host_bytes().unwrap()).collect::<Vec<_>>(),
            [values_to_bytes(&[0f32, 1., 2., 3.]), values_to_bytes(&[0f32, 1., 2., 3.])],
        );
    }

    #[test]
    fn test_session_lower_program_accepts_uneven_shardings_of_values_without_buffers() {
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let mesh = two_device_mesh(client, MeshAxisType::Auto);
        let sharded = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let replicated = Sharding::replicated(mesh.logical_mesh().clone(), 1);
        let shapes = |array: &Array| array.shards().iter().map(|shard| shard.shape().to_string()).collect::<Vec<_>>();
        let identity = |extent: usize, options: CompilationOptions| {
            compile::<ArrayType, ArrayType, _>(
                |input| input,
                ArrayType::new_static(DataType::Zero, [extent]),
                &session,
                options,
            )
        };

        // Statically shaped zero values have no buffers in the executable, so an uneven split of them describes no
        // buffer that the executable could expect or return. An identity passes such a value through, whether an input
        // override, an output override, or the resident array that a specialization is compiled for splits it.
        for extent in [5, 4] {
            let zero_type = ArrayType::new_static(DataType::Zero, [extent]);
            let zero =
                Array::from_host_buffer(&session, zero_type.clone(), mesh.clone(), Some(sharded.clone()), []).unwrap();
            let expected_shapes = if extent == 5 { ["[3]", "[2]"] } else { ["[2]", "[2]"] };
            assert_eq!(shapes(&zero), expected_shapes);
            let dispatcher: CompiledFunctionDispatcher<(), ArrayType, ArrayType, _> =
                jit(|(), x| Ok::<_, Error>(x), &session, CompilationOptions::new(mesh.clone()));
            for output in [
                identity(extent, CompilationOptions::new(mesh.clone()).with_input_shardings(vec![sharded.clone()]))
                    .unwrap()
                    .executable()
                    .execute(&session, zero.clone())
                    .unwrap(),
                identity(extent, CompilationOptions::new(mesh.clone()).with_output_shardings(vec![sharded.clone()]))
                    .unwrap()
                    .executable()
                    .execute(&session, zero.clone())
                    .unwrap(),
                dispatcher.execute((), zero.clone()).unwrap(),
            ] {
                output.block_until_ready().unwrap();
                assert_eq!(output.r#type().as_ref(), &zero_type.clone().with_sharding(replicated.clone()).unwrap());
                assert_eq!(output.sharding(), &sharded);
                assert!(output.is_committed());
                assert_eq!(shapes(&output), expected_shapes);
                assert!(output.shards().iter().all(|shard| shard.buffer().is_none()));
            }
        }
    }

    #[test]
    fn test_session_lower_program_ignores_placements_in_dormant_regions() {
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let mesh = domain_mesh(client, "x", 2);
        let vector_type = replicated_vector_type(&mesh, 2);
        let other_mesh = DeviceMesh::new(
            LogicalMesh::new(vec![MeshAxis::new("y", 1, MeshAxisType::Explicit).unwrap()]).unwrap(),
            vec![mesh.devices()[0]],
        )
        .unwrap();
        let other_target =
            Placement::new(other_mesh.clone(), Sharding::replicated(other_mesh.logical_mesh().clone(), 1)).unwrap();

        // The transpose region of a `linear_call` is a dormant rule that lowering never emits, so a placement there on
        // the devices and the topology of another mesh neither fails the validation of placements nor contributes its
        // mesh to the module.
        let build_region = |place: bool| {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let residual = builder.add_input(vector_type.clone().into());
            let linear = builder.add_input(vector_type.clone().into());
            let output =
                builder.add_instruction(MulOperation::new(), Vec::new(), vec![residual, linear], None).unwrap()[0];
            if place {
                builder
                    .add_instruction(PlaceOperation::new(other_target.clone(), None), Vec::new(), vec![linear], None)
                    .unwrap();
            }
            builder
                .build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder, Placeholder], vec![Placeholder])
                .unwrap()
        };
        let (forward, transpose) = (build_region(false), build_region(true));
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let forward = builder.import_region(forward.entry_region_ref());
        let transpose = builder.import_region(transpose.entry_region_ref());
        let residual = builder.add_input(vector_type.clone().into());
        let linear = builder.add_input(vector_type.clone().into());
        let output = builder
            .add_instruction(
                Operation::LinearCall(LinearCallOperation::new(1)),
                vec![forward, transpose],
                vec![residual, linear],
                None,
            )
            .unwrap()[0];
        let program: FlatProgram<Session> =
            builder.build(vec![output], vec![Placeholder, Placeholder], vec![Placeholder]).unwrap();
        let lowered = session.lower_program(&program, 0, &CompilationOptions::new(mesh.clone())).unwrap();
        let compiled = session.compile_program(&lowered).unwrap();
        let outputs = session
            .execute_using_arrays(
                &compiled,
                vec![f32_vector(&session, &mesh, &[2.0, 3.0]), f32_vector(&session, &mesh, &[4.0, 5.0])],
            )
            .unwrap();
        assert_eq!(outputs[0].copy_to_host().unwrap().elements::<f32>().unwrap(), vec![8.0, 15.0]);
    }

    #[test]
    fn test_session_lower_program_ignores_dead_placements() {
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let devices = client
            .addressable_devices()
            .unwrap()
            .into_iter()
            .map(|device| Device::from_pjrt(device).unwrap())
            .collect::<Vec<_>>();
        let mesh = DeviceMesh::new(LogicalMesh::single_device(), vec![devices[0]]).unwrap();
        let scalar_type = replicated_scalar_type(&mesh, DataType::F32);
        let predicate_type = replicated_scalar_type(&mesh, DataType::Boolean);

        // A `place` whose output nothing uses is not part of the program that lowering emits, as JAX removes a dead
        // `device_put` before it looks at shardings, whether a branch drops its output or the condition returns it as
        // an output that the program does not use. It neither fails the validation of placements onto another device
        // nor commits the outputs, and the program agrees with the analysis of its placement requests.
        for returns_placement in [false, true] {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let input = builder.add_input(scalar_type.clone().into());
            let placed = builder
                .add_instruction(
                    PlaceOperation::new(PlacementRequest::from(devices[1]), None),
                    Vec::new(),
                    vec![input],
                    None,
                )
                .unwrap()[0];
            let negated = builder.add_instruction(NegOperation::new(), Vec::new(), vec![input], None).unwrap()[0];
            let (outputs, output_count) =
                if returns_placement { (vec![negated, placed], 2) } else { (vec![negated], 1) };
            let branch = builder
                .build::<Vec<Constant>, Vec<Constant>>(outputs, vec![Placeholder], vec![Placeholder; output_count])
                .unwrap();
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let input = builder.add_input(scalar_type.clone().into());
            let predicate = builder.add_input(predicate_type.clone().into());
            let true_region = builder.import_region(branch.entry_region_ref());
            let false_region = builder.import_region(branch.entry_region_ref());
            let output = builder
                .add_instruction(
                    ConditionOperation::new(),
                    vec![true_region, false_region],
                    vec![predicate, input],
                    None,
                )
                .unwrap()[0];
            let program: FlatProgram<Session> =
                builder.build(vec![output], vec![Placeholder; 2], vec![Placeholder]).unwrap();
            assert!(!program.has_placement_requests(None, LoweringRules::builtin(), true));
            let lowered = session.lower_program(&program, 0, &CompilationOptions::new(mesh.clone())).unwrap();
            assert_eq!(lowered.invocation().logical_committed_outputs(), [false]);
            let compiled = session.compile_program(&lowered).unwrap();
            let outputs = session
                .execute_using_arrays(
                    &compiled,
                    vec![f32_scalar(&session, &mesh, 2.0), boolean_scalar(&session, &mesh, true)],
                )
                .unwrap();
            assert_eq!(outputs[0].copy_to_host().unwrap().elements::<f32>().unwrap(), vec![-2.0]);
        }
    }

    #[test]
    fn test_session_lower_program_uses_retained_array_sharding() {
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let mesh = domain_mesh(client, "x", 2);
        let sharding = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let array = Array::from_host_buffer(
            &session,
            ArrayType::new_static(DataType::F32, [2]),
            mesh.clone(),
            Some(sharding.clone()),
            values_to_bytes(&[1f32, 2f32]),
        )
        .unwrap();
        let retained = RetainedArray::new(&array);
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let output = builder.add_constant(Constant::Session(retained.clone()));
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], Vec::new(), vec![Placeholder]).unwrap();

        // The hidden input uses the retained runtime sharding without creating another logical array.
        let statistics = session.array_statistics();
        let lowered = session.lower_program(&program, 0, &CompilationOptions::new(mesh)).unwrap();
        assert_eq!(lowered.invocation().executable_input_shardings(), &[sharding]);
        assert_eq!(session.array_statistics(), statistics);

        let foreign_client = other_cpu_client(2);
        let foreign_session = Session::builder().client(foreign_client).build().unwrap();
        let options = CompilationOptions::new(domain_mesh(foreign_client, "x", 2));
        let expected = CoreError::Program(TypeError::invalid(format!(
            "session constant `{retained}` retains an array of a different PJRT client than the client of this session",
        ))
        .into());
        assert!(matches!(
            foreign_session.lower_program(&program, 0, &options),
            Err(Error::Core(error)) if *error == expected,
        ));
    }

    #[test]
    fn test_session_lower_program_binds_shared_captures_by_original_commitment() {
        let client = cpu_client(1);
        let session = Session::builder().client(client).build().unwrap();
        let r#type = ArrayType::scalar(DataType::F32);
        let array = Array::from_host_buffer(&session, r#type.clone(), None, None, 3f32.to_ne_bytes()).unwrap();
        let uncommitted = RetainedArray::new(&array).with_declared_type(r#type.clone());
        let committed = RetainedArray::new(&array.clone().with_committed(true)).with_declared_type(r#type);
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let first = builder.add_constant(Constant::Session(uncommitted.clone()));
        let second = builder.add_constant(Constant::Session(committed.clone()));
        let program: FlatProgram<Session> =
            builder.build(vec![first, second], Vec::new(), vec![Placeholder; 2]).unwrap();

        let lowered = session.lower_program(&program, 0, &CompilationOptions::new(array.mesh().clone())).unwrap();
        let [first, second] = lowered.session_constants() else { panic!("expected two hidden inputs") };
        assert_eq!(first.source(), &SessionConstant::from(uncommitted.clone()));
        assert_eq!(second.source(), &SessionConstant::from(committed.clone()));
        // Both inputs share the same committed placement, but their source identities have separate slots.
        assert_eq!(first.input(), second.input());
        let (_, captures) = session.compile(&lowered).unwrap();
        let [Value::Array(first), Value::Array(second)] = captures.as_slice() else {
            panic!("expected two executable captures")
        };
        for capture in [first, second] {
            assert!(capture.is_committed());
            assert!(!capture.is_locally_assigned());
            assert!(Arc::ptr_eq(capture.shards()[0].buffer().unwrap(), array.shards()[0].buffer().unwrap()));
        }

        // Lifting the captures on a session with the mesh of the array, as the interpretation of a program that holds
        // them does, uses the same placed buffers and gives each capture its original commitment.
        let meshed = session.with_device_mesh(array.mesh().clone());
        for (source, committed) in [(uncommitted, false), (committed, true)] {
            let Value::Array(capture) = meshed.lift(Constant::Session(source)).unwrap() else {
                panic!("expected a lifted array")
            };
            assert_eq!(capture.is_committed(), committed);
            assert!(!capture.is_locally_assigned());
            assert!(Arc::ptr_eq(capture.shards()[0].buffer().unwrap(), array.shards()[0].buffer().unwrap()));
        }
    }

    #[test]
    fn test_session_lower_program_releases_replaced_capture_buffers() {
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let devices = client.addressable_devices().unwrap();
        let mesh = |index: usize| {
            DeviceMesh::new(LogicalMesh::single_device(), vec![Device::from_pjrt(&devices[index]).unwrap()]).unwrap()
        };
        let target_mesh = mesh(1);

        // Only the lowered artifact leaves this scope. It can execute using the capture placed on the other device.
        let (lowered, source_buffer) = {
            let array = f32_scalar(&session, &mesh(0), 3.0);
            let source_buffer = Arc::downgrade(array.shards()[0].buffer().unwrap());
            let retained = RetainedArray::new(&array).with_declared_type(ArrayType::scalar(DataType::F32));
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let output = builder.add_constant(Constant::Session(retained));
            let program: FlatProgram<Session> = builder.build(vec![output], Vec::new(), vec![Placeholder]).unwrap();
            let lowered = session.lower_program(&program, 0, &CompilationOptions::new(target_mesh.clone())).unwrap();
            (lowered, source_buffer)
        };

        let (compiled, captures) = session.compile(&lowered).unwrap();
        let outputs = session.execute(&compiled, captures).unwrap();
        let [Value::Array(output)] = outputs.as_slice() else { panic!("expected one array output") };
        assert_eq!(output.mesh(), &target_mesh);
        assert_eq!(output.copy_to_host().unwrap().elements::<f32>().unwrap(), vec![3.0]);
        assert!(source_buffer.upgrade().is_none());
    }

    #[test]
    fn test_session_lower_program_preserves_capture_scope_inside_condition_regions() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let scalar_type = replicated_scalar_type(&mesh, DataType::F32);
        let predicate_type = replicated_scalar_type(&mesh, DataType::Boolean);

        let branch = || {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let capture =
                builder.add_constant(Constant::Captured(CaptureReference::new(0, scalar_type.clone().into())));
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![capture], Vec::new(), vec![Placeholder]).unwrap()
        };
        let true_branch = branch();
        let false_branch = branch();
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        builder.add_input(scalar_type.clone().into());
        let predicate = builder.add_input(predicate_type.into());
        let true_region = builder.import_region(true_branch.entry_region_ref());
        let false_region = builder.import_region(false_branch.entry_region_ref());
        let output = builder
            .add_instruction(ConditionOperation::new(), vec![true_region, false_region], vec![predicate], None)
            .unwrap()[0];
        let program = builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder; 2], vec![Placeholder])
            .unwrap();

        let lowered = session.lower_program(&program, 1, &CompilationOptions::new(mesh.clone())).unwrap();
        let compiled = session.compile_program(&lowered).unwrap();
        let outputs = session
            .execute_using_arrays(
                &compiled,
                vec![f32_scalar(&session, &mesh, 7.0), boolean_scalar(&session, &mesh, true)],
            )
            .unwrap();
        assert_eq!(read_first_shard::<f32>(client, &outputs[0]), vec![7.0]);
    }

    #[test]
    fn test_session_lower_program_data_dependent_admission() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap().with_device_mesh(mesh.clone());
        let size_type = replicated_scalar_type(&mesh, DataType::I64);

        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let size = builder.add_input(size_type.clone().into());
        let extent = DimensionVariable::new("unbounded", DimensionBounds::unbounded());
        let dimension = builder
            .add_instruction(DimensionFromScalarOperation::new(extent.into()), Vec::new(), vec![size], None)
            .unwrap()[0];
        let output = builder.add_instruction(DimensionToScalarOperation, Vec::new(), vec![dimension], None).unwrap()[0];
        let program = builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])
            .unwrap();
        assert!(matches!(
            session.lower_program(&program, 0, &CompilationOptions::new(mesh.clone())),
            Err(Error::Core(core_error)) if matches!(
                core_error.as_ref(),
                CoreError::Program(ProgramError::InvalidArgument { message })
                    if *message == "data-derived dimension `unbounded` with bounds [0, ∞) needs a finite upper bound \
                        for XLA compilation",
            ),
        ));

        let extent = DimensionVariable::new("extent", DimensionBounds::new(1, Some(5)).unwrap());
        let dynamic_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(extent.clone())]));
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let size = builder.add_input(size_type.clone().into());
        let dimension = builder
            .add_instruction(DimensionFromScalarOperation::new(extent.into()), Vec::new(), vec![size], None)
            .unwrap()[0];
        let input = builder
            .add_instruction(IotaOperation::new(dynamic_type.clone(), 0).unwrap(), Vec::new(), vec![dimension], None)
            .unwrap()[0];
        let output = builder
            .add_instruction(
                CustomCallOperation::new("ryft.test.opaque_dynamic", vec![dynamic_type]),
                Vec::new(),
                vec![input, dimension],
                None,
            )
            .unwrap()[0];
        let program = builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])
            .unwrap();
        assert!(matches!(
            session.lower_program(&program, 0, &CompilationOptions::new(mesh.clone())),
            Err(Error::Core(core_error)) if matches!(
                core_error.as_ref(),
                CoreError::Program(ProgramError::UnsupportedOperation { message })
                    if *message == "operation `custom_call` cannot consume data-derived dimensions during XLA lowering \
                        because custom-call physical-padding semantics are opaque",
            ),
        ));

        let extent = DimensionVariable::new("extent", DimensionBounds::new(1, Some(5)).unwrap());
        let dynamic_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(extent.clone())]));
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let size = builder.add_input(size_type.clone().into());
        let dimension = builder
            .add_instruction(DimensionFromScalarOperation::new(extent.into()), Vec::new(), vec![size], None)
            .unwrap()[0];
        let input = builder
            .add_instruction(IotaOperation::new(dynamic_type, 0).unwrap(), Vec::new(), vec![dimension], None)
            .unwrap()[0];
        let output = builder
            .add_instruction(ReduceOperation::new(vec![0], ReductionKind::Mean), Vec::new(), vec![input], None)
            .unwrap()[0];
        let program = builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])
            .unwrap();
        assert!(matches!(
            session.lower_program(&program, 0, &CompilationOptions::new(mesh.clone())),
            Err(Error::Core(core_error)) if matches!(
                core_error.as_ref(),
                CoreError::Program(ProgramError::UnsupportedOperation { message })
                    if *message == "operation `reduce` cannot consume data-derived dimensions during XLA lowering \
                        because mean over a dynamically sized reduction axis is not supported by the XLA lowering",
            ),
        ));

        // `print` renders whatever the physical buffer holds, so the padded suffix of a bounded dynamic input would
        // become observable.
        let extent = DimensionVariable::new("extent", DimensionBounds::new(1, Some(5)).unwrap());
        let dynamic_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(extent.clone())]));
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let size = builder.add_input(size_type.clone().into());
        let dimension = builder
            .add_instruction(DimensionFromScalarOperation::new(extent.into()), Vec::new(), vec![size], None)
            .unwrap()[0];
        let input = builder
            .add_instruction(IotaOperation::new(dynamic_type, 0).unwrap(), Vec::new(), vec![dimension], None)
            .unwrap()[0];
        let output = builder
            .add_instruction(PrintOperation::<ArrayType>::new("value"), Vec::new(), vec![input], None)
            .unwrap()[0];
        let program = builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])
            .unwrap();
        assert!(matches!(
            session.lower_program(&program, 0, &CompilationOptions::new(mesh.clone())),
            Err(Error::Core(core_error)) if matches!(
                core_error.as_ref(),
                CoreError::Program(ProgramError::UnsupportedOperation { message })
                    if *message
                        == "operation `print` cannot consume data-derived \
                        dimensions during XLA lowering because \
                        print exposes the physical representation of its input",
            ),
        ));

        // Bit generation over a bounded dynamic output would advance the functional generator state by the physical
        // upper-bound element count rather than the logical one.
        let extent = DimensionVariable::new("extent", DimensionBounds::new(1, Some(5)).unwrap());
        let bits_type = ArrayType::new(DataType::U32, Shape::new(vec![Dimension::Dynamic(extent.clone())]));
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let size = builder.add_input(size_type.clone().into());
        let state = builder.add_input(RandomAlgorithm::ThreeFry.state_type().into());
        let dimension = builder
            .add_instruction(DimensionFromScalarOperation::new(extent.into()), Vec::new(), vec![size], None)
            .unwrap()[0];
        let output = builder
            .add_instruction(
                RngBitGeneratorOperation::<Type>::new(RandomAlgorithm::ThreeFry, bits_type),
                Vec::new(),
                vec![state, dimension],
                None,
            )
            .unwrap()[1];
        let program = builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder, Placeholder], vec![Placeholder])
            .unwrap();
        assert!(matches!(
            session.lower_program(&program, 0, &CompilationOptions::new(mesh.clone())),
            Err(Error::Core(core_error)) if matches!(
                core_error.as_ref(),
                CoreError::Program(ProgramError::UnsupportedOperation { message })
                    if *message == "operation `rng_bit_generator` cannot consume data-derived dimensions during XLA \
                        lowering because random generation advances state according to physical rather than logical \
                        element count",
            ),
        ));

        // Every scatter combiner is unverified against physical padding, so a data-derived operand extent is rejected
        // per kind rather than per operation name.
        let extent = DimensionVariable::new("extent", DimensionBounds::new(1, Some(5)).unwrap());
        let dynamic_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(extent.clone())]));
        let indices_type = ArrayType::new(DataType::I32, Shape::new(vec![Dimension::Static(2), Dimension::Static(1)]));
        let updates_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(2)]));
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let size = builder.add_input(size_type.into());
        let indices = builder.add_input(indices_type.into());
        let updates = builder.add_input(updates_type.into());
        let dimension = builder
            .add_instruction(DimensionFromScalarOperation::new(extent.into()), Vec::new(), vec![size], None)
            .unwrap()[0];
        let operand = builder
            .add_instruction(IotaOperation::new(dynamic_type, 0).unwrap(), Vec::new(), vec![dimension], None)
            .unwrap()[0];
        let output = builder
            .add_instruction(
                ScatterOperation::new(
                    ScatterDimensionNumbers::new(Vec::new(), vec![0], vec![0]),
                    ScatterReductionKind::Add,
                ),
                Vec::new(),
                vec![operand, indices, updates],
                None,
            )
            .unwrap()[0];
        let program = builder
            .build::<Vec<Constant>, Vec<Constant>>(
                vec![output],
                vec![Placeholder, Placeholder, Placeholder],
                vec![Placeholder],
            )
            .unwrap();
        assert!(matches!(
            session.lower_program(&program, 0, &CompilationOptions::new(mesh)),
            Err(Error::Core(core_error)) if matches!(
                core_error.as_ref(),
                CoreError::Program(ProgramError::UnsupportedOperation { message })
                    if *message
                        == "operation `scatter` cannot consume data-derived \
                        dimensions during XLA lowering because \
                        add-scatter padding semantics have not been verified for data-derived dimensions",
            ),
        ));
    }

    #[test]
    fn test_session_lower_program_data_dependent_admission_accepts_static_dimension_outputs() {
        // The sum of a data-derived dimension with itself has singleton bounds here, so its type is static and
        // defines no identity to track.
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let extent = DimensionVariable::new("extent", DimensionBounds::new(4, Some(5)).unwrap());
        let dimension_type = DimensionType::from(extent.clone());
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let size = builder.add_input(replicated_scalar_type(&mesh, DataType::I64).into());
        let dimension = builder
            .add_instruction(DimensionFromScalarOperation::new(extent.into()), Vec::new(), vec![size], None)
            .unwrap()[0];
        let sum = builder
            .add_instruction(
                DimensionAddOperation::new(&dimension_type, &dimension_type).unwrap(),
                Vec::new(),
                vec![dimension, dimension],
                None,
            )
            .unwrap()[0];
        let output = builder.add_instruction(DimensionToScalarOperation, Vec::new(), vec![sum], None).unwrap()[0];
        let program = builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])
            .unwrap();
        assert_eq!(
            program.regions()[0].atoms()[sum.index()].r#type().as_ref(),
            &Type::Dimension(DimensionType::from(Dimension::Static(8))),
        );
        session.lower_program(&program, 0, &CompilationOptions::new(mesh)).unwrap();
    }

    #[test]
    fn test_session_lower_program_data_dependent_admission_ignores_dormant_regions() {
        let client = cpu_client(2);
        let mesh = domain_mesh(client, "x", 2);
        let session = Session::builder().client(client).build().unwrap();
        let options = CompilationOptions::new(mesh.clone());
        let vector_type = replicated_vector_type(&mesh, 2);
        let extent = DimensionVariable::new("extent", DimensionBounds::new(1, Some(4)).unwrap());

        // Returns a region that multiplies its residual and linear inputs, which also takes the mean of a bounded
        // dynamic broadcast of the sum of its linear input when `dynamic` is set. That mean consumes a data-derived
        // dimension, which admission rejects in a region that lowering emits.
        let build_region = |dynamic: bool| {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let residual = builder.add_input(vector_type.clone().into());
            let linear = builder.add_input(vector_type.clone().into());
            let output =
                builder.add_instruction(MulOperation::new(), Vec::new(), vec![residual, linear], None).unwrap()[0];
            if dynamic {
                let size = CoreArray::from_elements(replicated_scalar_type(&mesh, DataType::I64), &[2i64]).unwrap();
                let size =
                    builder.add_instruction(ConstantOperation::new(size), Vec::new(), Vec::new(), None).unwrap()[0];
                let dimension = builder
                    .add_instruction(
                        DimensionFromScalarOperation::new(extent.clone().into()),
                        Vec::new(),
                        vec![size],
                        None,
                    )
                    .unwrap()[0];
                let sum = builder
                    .add_instruction(ReduceOperation::new(vec![0], ReductionKind::Sum), Vec::new(), vec![linear], None)
                    .unwrap()[0];
                let broadcast = builder
                    .add_instruction(DynamicBroadcastOperation::new(Vec::new()), Vec::new(), vec![sum, dimension], None)
                    .unwrap()[0];
                builder
                    .add_instruction(
                        ReduceOperation::new(vec![0], ReductionKind::Mean),
                        Vec::new(),
                        vec![broadcast],
                        None,
                    )
                    .unwrap();
            }
            builder
                .build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder, Placeholder], vec![Placeholder])
                .unwrap()
        };
        let build_program =
            |forward: &FlatProgram<Session>, transpose: &FlatProgram<Session>| -> FlatProgram<Session> {
                let mut builder = ProgramBuilder::<Constant, Operation>::new();
                let forward = builder.import_region(forward.entry_region_ref());
                let transpose = builder.import_region(transpose.entry_region_ref());
                let residual = builder.add_input(vector_type.clone().into());
                let linear = builder.add_input(vector_type.clone().into());
                let output = builder
                    .add_instruction(
                        Operation::LinearCall(LinearCallOperation::new(1)),
                        vec![forward, transpose],
                        vec![residual, linear],
                        None,
                    )
                    .unwrap()[0];
                builder.build(vec![output], vec![Placeholder, Placeholder], vec![Placeholder]).unwrap()
            };

        // The transpose region of a `linear_call` is a dormant rule that lowering never emits, so the mean there does
        // not keep the static primal from compiling.
        let program = build_program(&build_region(false), &build_region(true));
        let lowered = session.lower_program(&program, 0, &options).unwrap();
        let compiled = session.compile_program(&lowered).unwrap();
        let outputs = session
            .execute_using_arrays(
                &compiled,
                vec![f32_vector(&session, &mesh, &[2.0, 3.0]), f32_vector(&session, &mesh, &[4.0, 5.0])],
            )
            .unwrap();
        assert_eq!(outputs[0].copy_to_host().unwrap().elements::<f32>().unwrap(), vec![8.0, 15.0]);

        // Check the emitted forward region before pruning can remove the unused mean.
        let program = build_program(&build_region(true), &build_region(false));
        let platforms = [session.target().unwrap().platform_name().to_string()];
        let output_count = program.output_count();
        assert!(matches!(
            session.lower_reference_free_program(&program, 0, output_count, &[], vec![], &options, &platforms, false),
            Err(Error::Core(core_error)) if matches!(
                core_error.as_ref(),
                CoreError::Program(ProgramError::UnsupportedOperation { message })
                    if message == "operation `reduce` cannot consume data-derived dimensions during XLA lowering \
                                   because mean over a dynamically sized reduction axis is not supported by the XLA \
                                   lowering",
            ),
        ));
    }

    #[test]
    fn test_session_lower_program_data_dependent_admission_ignores_omitted_bodies() {
        // Lowering emits nothing of the body of a scan that admits no iteration (refer to `omits_regions`), so an
        // unbounded data-derived dimension that only that body uses does not keep the program from compiling, while
        // the same body is rejected when the scan iterates.
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).with_lowering_rules(test_lowering_rules()).build().unwrap();
        let scalar_type = ArrayType::scalar(DataType::I64);
        let extent = DimensionVariable::new("unbounded", DimensionBounds::unbounded());
        let body = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            builder.add_input(scalar_type.clone().into());
            let carry = builder.add_input(scalar_type.clone().into());
            let dimension = builder
                .add_instruction(DimensionFromScalarOperation::new(extent.into()), Vec::new(), vec![carry], None)
                .unwrap()[0];
            let output =
                builder.add_instruction(DimensionToScalarOperation, Vec::new(), vec![dimension], None).unwrap()[0];
            Arc::new(builder.build(vec![output], vec![Placeholder; 2], vec![Placeholder]).unwrap())
        };
        let program = |length: usize| {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let input = builder.add_input(scalar_type.clone().into());
            let regions = vec![builder.intern_callee(&body, None).unwrap()];
            let scan = ScanOperation::<Type>::new(1, length);
            let output = builder.add_instruction(scan, regions, vec![input], None).unwrap()[0];
            builder
                .build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])
                .unwrap()
        };
        let lower = |program: &FlatProgram<Session>| {
            session.lower_program(program, 0, &CompilationOptions::new(mesh.clone())).map(|_| ())
        };
        let unbounded =
            "data-derived dimension `unbounded` with bounds [0, ∞) needs a finite upper bound for XLA compilation";
        assert_eq!(lower(&program(0)), Ok(()));
        assert!(matches!(
            lower(&program(1)),
            Err(Error::Core(core_error)) if matches!(
                core_error.as_ref(),
                CoreError::Program(ProgramError::InvalidArgument { message }) if message == unbounded,
            ),
        ));

        // CPU lowering replaces the CPU named square and lowers the body of the CUDA named square.
        let body = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let input = builder.add_input(scalar_type.clone().into());
            let extent = DimensionVariable::new("unbounded", DimensionBounds::unbounded());
            let dimension = builder
                .add_instruction(DimensionFromScalarOperation::new(extent.into()), Vec::new(), vec![input], None)
                .unwrap()[0];
            let output =
                builder.add_instruction(DimensionToScalarOperation, Vec::new(), vec![dimension], None).unwrap()[0];
            Arc::new(builder.build(vec![output], vec![Placeholder], vec![Placeholder]).unwrap())
        };
        let named_call = |name: &'static str| {
            let key = CompositeKey::new(name, 1);
            let named =
                NamedComposite::new(key, |types: &[Type]| Ok(types.to_vec()), |inputs| Ok(vec![inputs[0].clone()]));
            let rules = CustomRuleRegistration::new(CustomRuleDefinition::new("unbounded").with_named_composite(named));
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let input = builder.add_input(scalar_type.clone().into());
            let operation = Operation::Composite(CompositeOperation::new(rules.reference()));
            let regions = vec![builder.intern_callee(&body, None).unwrap()];
            let output = builder.add_instruction(operation, regions, vec![input], None).unwrap()[0];
            builder.build(vec![output], vec![Placeholder], vec![Placeholder]).unwrap()
        };
        assert_eq!(lower(&named_call("ryft.tests.xla_cpu_named_square")), Ok(()));
        assert!(matches!(
            lower(&named_call("ryft.tests.xla_named_square")),
            Err(Error::Core(core_error)) if matches!(
                core_error.as_ref(),
                CoreError::Program(ProgramError::InvalidArgument { message }) if message == unbounded,
            ),
        ));

        // A body that the platform replaces is not checked for consumers of data-derived dimensions either. Here the
        // dimension is derived outside the call, and each body takes the mean of its input over that dimension, which
        // admission rejects in a region that lowering emits. The mean is unused, so the programs are lowered before
        // pruning can remove it.
        let extent = DimensionVariable::new("extent", DimensionBounds::new(1, Some(4)).unwrap());
        let vector_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(extent.clone())]));
        let body = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let input = builder.add_input(vector_type.clone().into());
            let mean = ReduceOperation::new(vec![0], ReductionKind::Mean);
            builder.add_instruction(mean, Vec::new(), vec![input], None).unwrap();
            Arc::new(builder.build(vec![input], vec![Placeholder], vec![Placeholder]).unwrap())
        };
        let named_call = |name: &'static str| {
            let key = CompositeKey::new(name, 1);
            let named =
                NamedComposite::new(key, |types: &[Type]| Ok(types.to_vec()), |inputs| Ok(vec![inputs[0].clone()]));
            let rules = CustomRuleRegistration::new(CustomRuleDefinition::new("mean").with_named_composite(named));
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let size = builder.add_input(scalar_type.clone().into());
            let gateway = DimensionFromScalarOperation::new(extent.clone().into());
            let dimension = builder.add_instruction(gateway, Vec::new(), vec![size], None).unwrap()[0];
            let iota = IotaOperation::new(vector_type.clone(), 0).unwrap();
            let vector = builder.add_instruction(iota, Vec::new(), vec![dimension], None).unwrap()[0];
            let operation = Operation::Composite(CompositeOperation::new(rules.reference()));
            let regions = vec![builder.intern_callee(&body, None).unwrap()];
            let output = builder.add_instruction(operation, regions, vec![vector], None).unwrap()[0];
            builder
                .build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])
                .unwrap()
        };
        let platforms = [session.target().unwrap().platform_name().to_string()];
        let lower = |program: &FlatProgram<Session>| {
            let (options, output_count) = (CompilationOptions::new(mesh.clone()), program.output_count());
            session
                .lower_reference_free_program(program, 0, output_count, &[], vec![], &options, &platforms, false)
                .map(|_| ())
        };
        assert_eq!(lower(&named_call("ryft.tests.xla_cpu_named_square")), Ok(()));
        assert!(matches!(
            lower(&named_call("ryft.tests.xla_named_square")),
            Err(Error::Core(core_error)) if matches!(
                core_error.as_ref(),
                CoreError::Program(ProgramError::UnsupportedOperation { message })
                    if message == "operation `reduce` cannot consume data-derived dimensions during XLA lowering \
                                   because mean over a dynamically sized reduction axis is not supported by the XLA \
                                   lowering",
            ),
        ));
    }

    #[test]
    fn test_session_lower_program_data_dependent_admission_propagates_across_calls() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let size_type = replicated_scalar_type(&mesh, DataType::I64);
        let expected_message = "operation `reduce` cannot consume data-derived dimensions during XLA lowering because \
                                mean over a dynamically sized reduction axis is not supported by the XLA lowering";

        // A data-derived dimension created inside a callee propagates across `call` into the fresh caller dimension
        // variable instantiated by `with_callee_type_signature`.
        let callee_extent = DimensionVariable::new("callee_extent", DimensionBounds::new(1, Some(5)).unwrap());
        let callee_dynamic_type =
            ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(callee_extent.clone())]));
        let producer = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let size = builder.add_input(size_type.clone().into());
            let dimension = builder
                .add_instruction(DimensionFromScalarOperation::new(callee_extent.into()), Vec::new(), vec![size], None)
                .unwrap()[0];
            let iota = builder
                .add_instruction(
                    IotaOperation::new(callee_dynamic_type.clone(), 0).unwrap(),
                    Vec::new(),
                    vec![dimension],
                    None,
                )
                .unwrap()[0];
            builder
                .build::<Vec<Constant>, Vec<Constant>>(vec![iota], vec![Placeholder], vec![Placeholder])
                .unwrap()
        };
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let callee_region = builder.import_region(producer.entry_region_ref());
        let size = builder.add_input(size_type.clone().into());
        let call = CallOperation::new(0)
            .with_callee_type_signature(&producer.input_types(), &producer.output_types())
            .unwrap();
        let vector = builder.add_instruction(Operation::Call(call), vec![callee_region], vec![size], None).unwrap()[0];
        let output = builder
            .add_instruction(ReduceOperation::new(vec![0], ReductionKind::Mean), Vec::new(), vec![vector], None)
            .unwrap()[0];
        let program = builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])
            .unwrap();
        assert_ne!(
            program.entry_region_ref().atoms()[vector.index()].r#type().as_ref(),
            &Type::Array(callee_dynamic_type),
        );
        assert!(matches!(
            session.lower_program(&program, 0, &CompilationOptions::new(mesh.clone())),
            Err(Error::Core(core_error)) if matches!(
                core_error.as_ref(),
                CoreError::Program(ProgramError::UnsupportedOperation { message }) if message == expected_message,
            ),
        ));

        // A data-derived dimension created in the caller and passed through a staged `call` into a callee that
        // consumes it with `reduce(Mean)` is rejected as well.
        let formal_extent = DimensionVariable::new("formal_extent", DimensionBounds::new(1, Some(5)).unwrap());
        let formal_dynamic_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(formal_extent)]));
        let consumer = stage::<ArrayType, ArrayType, _>(
            |input| input.reduce_mean(&[0]).unwrap(),
            formal_dynamic_type,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let caller_extent = DimensionVariable::new("caller_extent", DimensionBounds::new(1, Some(5)).unwrap());
        let caller_dynamic_type =
            ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(caller_extent.clone())]));
        let caller = stage::<ArrayType, ArrayType, _>(
            |size| {
                let dimension = size.into_value().to_dimension(caller_extent.clone()).unwrap();
                let context = dimension.context().clone();
                let vector = ValueProjection::<ArrayType>::into_projected(
                    context
                        .bind(IotaOperation::new(caller_dynamic_type.clone(), 0).unwrap(), Vec::new(), &[dimension])
                        .unwrap()
                        .remove(0),
                )
                .unwrap();
                consumer.call(vector).unwrap()
            },
            size_type,
            CompilationOptions::new(mesh),
        )
        .unwrap();
        assert!(matches!(
            session.lower_staged_program(caller.staged_program(), None),
            Err(Error::Core(core_error)) if matches!(
                core_error.as_ref(),
                CoreError::Program(ProgramError::UnsupportedOperation { message }) if message == expected_message,
            ),
        ));
    }

    #[test]
    fn test_session_lower_program_dynamic_dimension_arithmetic_broadcast_and_reshape() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap().with_device_mesh(mesh.clone());
        let extent = DimensionVariable::new("extent", DimensionBounds::new(1, Some(8)).unwrap());
        let vector_type = ArrayType::new(DataType::F32, Shape::new(vec![extent.into()]))
            .with_sharding(Sharding::replicated(mesh.logical_mesh().clone(), 1))
            .unwrap();
        let scalar_type = replicated_scalar_type(&mesh, DataType::F32);
        let build_program = |vector_type: &ArrayType, increment: usize| {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let vector = builder.add_input(vector_type.clone().into());
            let scalar = builder.add_input(scalar_type.clone().into());
            let size_operation = DimensionSizeOperation::new(vector_type, 0).unwrap();
            let size = builder.add_instruction(size_operation.clone(), Vec::new(), vec![vector], None).unwrap()[0];
            let increment_value = DimensionValue::constant(increment).unwrap();
            let increment = builder
                .add_instruction(
                    Operation::Dimension(DimensionOperation::Constant(ConstantOperation::new(increment_value.clone()))),
                    Vec::new(),
                    Vec::new(),
                    None,
                )
                .unwrap()[0];
            let add =
                DimensionAddOperation::new(size_operation.output_type(), increment_value.r#type().as_ref()).unwrap();
            let output_extent = builder
                .add_instruction(
                    Operation::Dimension(DimensionOperation::Add(add)),
                    Vec::new(),
                    vec![size, increment],
                    None,
                )
                .unwrap()[0];
            let broadcast = builder
                .add_instruction(
                    DynamicBroadcastOperation::new(Vec::new()),
                    Vec::new(),
                    vec![scalar, output_extent],
                    None,
                )
                .unwrap()[0];
            let reshaped = builder
                .add_instruction(DynamicReshapeOperation::new(), Vec::new(), vec![broadcast, output_extent], None)
                .unwrap()[0];
            builder
                .build::<Vec<Constant>, Vec<Constant>>(
                    vec![reshaped],
                    vec![Placeholder, Placeholder],
                    vec![Placeholder],
                )
                .unwrap()
        };

        let dynamic_program = build_program(&vector_type, 1);
        let dynamic_lowering =
            session.lower_program(&dynamic_program, 0, &CompilationOptions::new(mesh.clone())).unwrap();
        assert_eq!(
            dynamic_lowering.stable_hlo(),
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<7xf32>, %arg1: tensor<f32>, %arg2: tensor<i32>) -> (tensor<?xf32, #stablehlo.bounds<8>>, tensor<i64>) {
                    %0 = stablehlo.set_dimension_size %arg0, %arg2, dim = 0 : (tensor<7xf32>, tensor<i32>) -> tensor<?xf32, #stablehlo.bounds<7>>
                    %1 = stablehlo.get_dimension_size %0, dim = 0 : (tensor<?xf32, #stablehlo.bounds<7>>) -> tensor<i32>
                    %2 = stablehlo.convert %1 : (tensor<i32>) -> tensor<i64>
                    %c = stablehlo.constant dense<1> : tensor<i64>
                    %3 = stablehlo.add %2, %c : tensor<i64>
                    %4 = stablehlo.broadcast_in_dim %arg1, dims = [] : (tensor<f32>) -> tensor<8xf32>
                    %5 = stablehlo.convert %3 : (tensor<i64>) -> tensor<i32>
                    %6 = stablehlo.set_dimension_size %4, %5, dim = 0 : (tensor<8xf32>, tensor<i32>) -> tensor<?xf32, #stablehlo.bounds<8>>
                    %7 = stablehlo.get_dimension_size %6, dim = 0 : (tensor<?xf32, #stablehlo.bounds<8>>) -> tensor<i32>
                    %8 = stablehlo.convert %7 : (tensor<i32>) -> tensor<i64>
                    %c_0 = stablehlo.constant dense<0> : tensor<i64>
                    %9 = stablehlo.compare LT, %8, %c_0, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
                    %10 = stablehlo.after_all  : !stablehlo.token
                    %11 = stablehlo.custom_call @ryft.assert(%9, %8, %3, %10) {api_version = 4 : i32, backend_config = {input_rank = 1 : i64, kind = "reshape"}, has_side_effect = true} : (tensor<i1>, tensor<i64>, tensor<i64>, !stablehlo.token) -> !stablehlo.token
                    %12 = stablehlo.reshape %3 : (tensor<i64>) -> tensor<1xi64>
                    %13 = stablehlo.convert %12 : (tensor<1xi64>) -> tensor<1xi32>
                    %14 = stablehlo.dynamic_reshape %6, %13 : (tensor<?xf32, #stablehlo.bounds<8>>, tensor<1xi32>) -> tensor<?xf32, #stablehlo.bounds<8>>
                    %15 = stablehlo.get_dimension_size %14, dim = 0 : (tensor<?xf32, #stablehlo.bounds<8>>) -> tensor<i32>
                    %16 = stablehlo.convert %15 : (tensor<i32>) -> tensor<i64>
                    return %14, %16 : tensor<?xf32, #stablehlo.bounds<8>>, tensor<i64>
                  }
                }
            "#},
        );

        // Persistent compilation identity canonicalizes variable names, which only serve diagnostics, while retaining
        // dimension SSA semantics. Rebuilding the same graph over a fresh nominal identity therefore shares its
        // compilation key, while changing the dimension arithmetic does not.
        let renamed_extent = DimensionVariable::new("renamed_extent", DimensionBounds::new(1, Some(8)).unwrap());
        let renamed_type = ArrayType::new(DataType::F32, Shape::new(vec![renamed_extent.into()]))
            .with_sharding(Sharding::replicated(mesh.logical_mesh().clone(), 1))
            .unwrap();
        let renamed_program = build_program(&renamed_type, 1);
        let renamed_lowering =
            session.lower_program(&renamed_program, 0, &CompilationOptions::new(mesh.clone())).unwrap();
        let different_program = build_program(&vector_type, 2);
        let different_lowering =
            session.lower_program(&different_program, 0, &CompilationOptions::new(mesh.clone())).unwrap();
        let dynamic_key = session.compilation_key(&dynamic_lowering).unwrap();
        assert_eq!(dynamic_key, session.compilation_key(&renamed_lowering).unwrap());
        assert_ne!(dynamic_key, session.compilation_key(&different_lowering).unwrap());

        // CPU PJRT does not provide the `PadToStatic` custom call for bounded inputs. Execute the same first-class
        // dimension graph with a static input axis. This changes only the dimension size lowering from a runtime read
        // to its exact scalar constant and still exercises dimension SSA arithmetic and both mixed shape operations.
        let static_vector_type = replicated_vector_type(&mesh, 3);
        let static_program = build_program(&static_vector_type, 1);
        let static_lowering =
            session.lower_program(&static_program, 0, &CompilationOptions::new(mesh.clone())).unwrap();
        let compiled = session.compile_program(&static_lowering).unwrap();
        let vector = f32_vector(&session, &mesh, &[1.0, 2.0, 3.0]);
        let scalar = f32_scalar(&session, &mesh, 7.0);
        let outputs = session.execute_using_arrays(&compiled, vec![vector, scalar]).unwrap();
        assert_eq!(outputs.len(), 1);
        assert_eq!(outputs[0].shape().as_slice(), &[4]);
        assert_eq!(read_first_shard::<f32>(client, &outputs[0]), vec![7.0; 4]);
    }

    #[test]
    fn test_session_lower_program_rejects_shard_maps_in_bounded_dynamic_programs() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap().with_device_mesh(mesh.clone());
        let manual_mesh = LogicalMesh::new(vec![MeshAxis::new("x", 1, MeshAxisType::Manual).unwrap()]).unwrap();
        let extent = DimensionVariable::new("extent", DimensionBounds::new(1, Some(5)).unwrap());
        let size_type = replicated_scalar_type(&mesh, DataType::I64);
        let value_type = replicated_scalar_type(&mesh, DataType::F32);
        let global_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(1)]))
            .with_sharding(Sharding::replicated(mesh.logical_mesh().clone(), 1))
            .unwrap();
        let manual_sharding = Sharding::new(manual_mesh.clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let boundary =
            ShardMapBoundary::new(manual_mesh, vec![manual_sharding.clone()], vec![manual_sharding], Vec::new())
                .unwrap();
        let local_type = boundary.local_input_type(0, &global_type).unwrap();

        // A `shard_map` body always has static boundary types, so it can coexist with dynamic tensors that are staged
        // beside it. Here the gateway makes the program bounded dynamic while the `shard_map` stays fully static.
        let mut body_builder = ProgramBuilder::<Constant, Operation>::new();
        let local = body_builder.add_input(local_type.into());
        let doubled =
            body_builder.add_instruction(AddOperation::new(), Vec::new(), vec![local, local], None).unwrap()[0];
        let body = body_builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![doubled], vec![Placeholder], vec![Placeholder])
            .unwrap();

        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let body_region = builder.import_region(body.entry_region_ref());
        let size = builder.add_input(size_type.into());
        let value = builder.add_input(value_type.into());
        let global = builder.add_input(global_type.clone().into());
        let dimension = builder
            .add_instruction(DimensionFromScalarOperation::new(extent.into()), Vec::new(), vec![size], None)
            .unwrap()[0];
        let dynamic = builder
            .add_instruction(DynamicBroadcastOperation::new(Vec::new()), Vec::new(), vec![value, dimension], None)
            .unwrap()[0];
        let operation = ShardMapOperation::from_program(&body, vec![global_type.into()], boundary).unwrap();
        let mapped = builder
            .add_instruction(Operation::ShardMap(Box::new(operation)), vec![body_region], vec![global], None)
            .unwrap()[0];
        let program = builder
            .build::<Vec<Constant>, Vec<Constant>>(
                vec![mapped, dynamic],
                vec![Placeholder, Placeholder, Placeholder],
                vec![Placeholder, Placeholder],
            )
            .unwrap();

        assert!(matches!(
            session.lower_program(&program, 0, &CompilationOptions::new(mesh)),
            Err(Error::Lowering(LoweringError::UnsupportedOperation { operation, reason }))
                if operation == SHARD_MAP_OPERATION_NAME
                    && reason == "bounded dynamic programs cannot contain `shard_map` regions because \
                                  `sdy.manual_computation` requires the Shardy partitioner",
        ));
    }

    #[test]
    fn test_session_lower_program_rejects_split_output_shardings_in_bounded_dynamic_programs() {
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let mesh = domain_mesh(client, "x", 2);
        let extent = DimensionVariable::new("n", DimensionBounds::new(1, Some(8)).unwrap());
        let input_type = ArrayType::new(DataType::F32, Shape::new(vec![extent.into()]));
        let replicated = Sharding::replicated(mesh.logical_mesh().clone(), 1);
        let sharded = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(input_type.into());
        let program: FlatProgram<Session> = builder.build(vec![input], vec![Placeholder], vec![Placeholder]).unwrap();
        let lower = |output_sharding: &Sharding| {
            let options = CompilationOptions::new(mesh.clone())
                .with_input_shardings(vec![replicated.clone()])
                .with_output_shardings(vec![output_sharding.clone()]);
            session.lower_program(&program, 0, &options)
        };

        // Bounded dynamic programs run one fully replicated replica per device, because the Shardy partitioner rejects
        // dynamic tensors, so an output override that splits a dimension along an auto axis, which the output type does
        // not record, would return full buffers where the runtime placement of the output describes halves.
        assert!(matches!(
            lower(&sharded),
            Err(Error::Compilation(CompilationError::InvalidOptions { reason }))
                if reason == "bounded dynamic multi-device programs currently require fully replicated shardings \
                              because Shardy rejects dynamic tensors",
        ));

        // A replicated override is what every replica computes anyway.
        let lowered = lower(&replicated).unwrap();
        assert_eq!(lowered.invocation().logical_output_shardings(), &[replicated]);
        assert_eq!(lowered.invocation().logical_open_outputs(), Some([false].as_slice()));
    }

    #[test]
    fn test_session_lower_program_ignores_dynamic_types_in_dormant_regions() {
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let mesh = domain_mesh(client, "x", 2);
        let vector_type = replicated_vector_type(&mesh, 2);
        let sharded = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let target = Placement::new(mesh.clone(), sharded.clone()).unwrap();
        let extent = DimensionVariable::new("extent", DimensionBounds::new(1, Some(4)).unwrap());

        // The transpose region of a `linear_call` is a dormant rule that lowering never emits, so a bounded dynamic
        // broadcast and sum there leaves the Shardy partitioner enabled for the static split of the primal.
        let build_region = |dynamic: bool| {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let residual = builder.add_input(vector_type.clone().into());
            let linear = builder.add_input(vector_type.clone().into());
            let output =
                builder.add_instruction(MulOperation::new(), Vec::new(), vec![residual, linear], None).unwrap()[0];
            if dynamic {
                let size = CoreArray::from_elements(replicated_scalar_type(&mesh, DataType::I64), &[2i64]).unwrap();
                let size =
                    builder.add_instruction(ConstantOperation::new(size), Vec::new(), Vec::new(), None).unwrap()[0];
                let dimension = builder
                    .add_instruction(
                        DimensionFromScalarOperation::new(extent.clone().into()),
                        Vec::new(),
                        vec![size],
                        None,
                    )
                    .unwrap()[0];
                let sum = builder
                    .add_instruction(ReduceOperation::new(vec![0], ReductionKind::Sum), Vec::new(), vec![linear], None)
                    .unwrap()[0];
                let broadcast = builder
                    .add_instruction(DynamicBroadcastOperation::new(Vec::new()), Vec::new(), vec![sum, dimension], None)
                    .unwrap()[0];
                builder
                    .add_instruction(
                        ReduceOperation::new(vec![0], ReductionKind::Sum),
                        Vec::new(),
                        vec![broadcast],
                        None,
                    )
                    .unwrap();
            }
            builder
                .build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder, Placeholder], vec![Placeholder])
                .unwrap()
        };
        for dynamic in [false, true] {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let forward = builder.import_region(build_region(false).entry_region_ref());
            let transpose = builder.import_region(build_region(dynamic).entry_region_ref());
            let residual = builder.add_input(vector_type.clone().into());
            let linear = builder.add_input(vector_type.clone().into());
            let output = builder
                .add_instruction(
                    Operation::LinearCall(LinearCallOperation::new(1)),
                    vec![forward, transpose],
                    vec![residual, linear],
                    None,
                )
                .unwrap()[0];
            let output = builder
                .add_instruction(PlaceOperation::new(target.clone(), None), Vec::new(), vec![output], None)
                .unwrap()[0];
            let program: FlatProgram<Session> =
                builder.build(vec![output], vec![Placeholder, Placeholder], vec![Placeholder]).unwrap();
            let lowered = session.lower_program(&program, 0, &CompilationOptions::new(mesh.clone())).unwrap();
            let executable_options =
                lowered.invocation().pjrt_compilation_options().executable_build_options.as_ref().unwrap();
            assert!(executable_options.use_shardy_partitioner);
            let compiled = session.compile_program(&lowered).unwrap();
            let outputs = session
                .execute_using_arrays(
                    &compiled,
                    vec![f32_vector(&session, &mesh, &[2.0, 3.0]), f32_vector(&session, &mesh, &[4.0, 5.0])],
                )
                .unwrap();
            assert_eq!(outputs[0].sharding(), &sharded);
            assert_eq!(outputs[0].copy_to_host().unwrap().elements::<f32>().unwrap(), vec![8.0, 15.0]);
        }
    }

    #[test]
    fn test_session_lower_program_uses_the_replica_path_for_bounded_dynamic_inputs() {
        let client = cpu_client(4);
        let mesh = domain_mesh(client, "x", 4);
        let session = Session::builder().client(client).build().unwrap().with_device_mesh(mesh.clone());
        let extent = DimensionVariable::new("extent", DimensionBounds::new(1, Some(8)).unwrap());
        let input_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(4), extent.into()]));
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(input_type.into());
        let program: FlatProgram<Session> = builder.build(vec![input], vec![Placeholder], vec![Placeholder]).unwrap();

        // A program with a bounded dynamic input runs as one fully replicated replica per device, without Shardy.
        let lowered = session.lower_program(&program, 0, &CompilationOptions::new(mesh.clone())).unwrap();
        let executable_options =
            lowered.invocation().pjrt_compilation_options().executable_build_options.as_ref().unwrap();
        assert_eq!(executable_options.replica_count, 4);
        assert_eq!(executable_options.partition_count, 1);
        assert!(!executable_options.use_spmd_partitioning);
        assert!(!executable_options.use_shardy_partitioner);

        // Partitioning of dynamic arrays remains an explicit backend limitation rather than silently changing a user's
        // requested placement to replication. Types record no placement over auto mesh axes, so that placement is an
        // input sharding override.
        let sharded = Sharding::new(
            mesh.logical_mesh().clone(),
            vec![ShardingDimension::sharded(["x"]), ShardingDimension::replicated()],
        )
        .unwrap();
        assert!(matches!(
            session.lower_program(&program, 0, &CompilationOptions::new(mesh).with_input_shardings(vec![sharded])),
            Err(Error::Compilation(CompilationError::InvalidOptions { reason }))
                if reason == "bounded dynamic multi-device programs currently require fully replicated shardings \
                              because Shardy rejects dynamic tensors",
        ));
    }

    #[test]
    fn test_session_lower_program_uses_the_replica_path_for_internal_dynamic_tensors() {
        let client = cpu_client(4);
        let mesh = domain_mesh(client, "x", 4);
        let session = Session::builder().client(client).build().unwrap().with_device_mesh(mesh.clone());
        let extent = DimensionVariable::new("extent", DimensionBounds::new(1, Some(5)).unwrap());
        let size_type = replicated_scalar_type(&mesh, DataType::I64);
        let value_type = replicated_scalar_type(&mesh, DataType::F32);

        // The boundary of this program is fully static, but its interior derives a dynamic extent from a runtime
        // scalar, broadcasts to it, and reduces back to a scalar.
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let size = builder.add_input(size_type.clone().into());
        let value = builder.add_input(value_type.clone().into());
        let dimension = builder
            .add_instruction(DimensionFromScalarOperation::new(extent.into()), Vec::new(), vec![size], None)
            .unwrap()[0];
        let broadcast = builder
            .add_instruction(DynamicBroadcastOperation::new(Vec::new()), Vec::new(), vec![value, dimension], None)
            .unwrap()[0];
        let output = builder
            .add_instruction(ReduceOperation::new(vec![0], ReductionKind::Sum), Vec::new(), vec![broadcast], None)
            .unwrap()[0];
        let program = builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder, Placeholder], vec![Placeholder])
            .unwrap();

        let lowered = session.lower_program(&program, 0, &CompilationOptions::new(mesh.clone())).unwrap();
        let executable_options =
            lowered.invocation().pjrt_compilation_options().executable_build_options.as_ref().unwrap();
        assert_eq!(executable_options.replica_count, 4);
        assert_eq!(executable_options.partition_count, 1);
        assert!(!executable_options.use_spmd_partitioning);
        assert!(!executable_options.use_shardy_partitioner);
        assert!(!lowered.stable_hlo().contains("sdy."), "{}", lowered.stable_hlo());

        let compiled = session.compile_program(&lowered).unwrap();
        let size =
            Array::from_host_buffer(&session, size_type.clone(), mesh.clone(), None, 3i64.to_ne_bytes().as_slice())
                .unwrap();
        let value = f32_scalar(&session, &mesh, 2.0);
        let outputs = session.execute_using_arrays(&compiled, vec![size, value]).unwrap();
        assert_eq!(read_first_shard::<f32>(client, &outputs[0]), vec![6.0]);

        // The replica path is a hard requirement rather than a preference, because annotating the very same program
        // for Shardy and compiling it with the Shardy partitioner enabled fails on the internal dynamic tensor, even
        // though every boundary type is static.
        let replicated = Sharding::replicated(mesh.logical_mesh().clone(), 0);
        let annotated = program
            .to_mlir(
                "main",
                &LoweringOptions::new()
                    .without_pruning()
                    .with_input_types(&[size_type, value_type.clone()])
                    .with_output_types(&[value_type])
                    .without_boundary_shardings()
                    .with_exact_input_shardings(vec![Some(replicated.clone()), Some(replicated.clone())])
                    .with_exact_output_shardings(vec![Some(replicated.clone())]),
            )
            .unwrap();
        let mut shardy_options = session.compilation_options().pjrt_compilation_options_with_overrides().for_program(
            mesh.devices(),
            true,
            None,
        );
        client.resolve_shardy_debug_options(&mut shardy_options);
        let shardy_lowered = lowered
            .clone()
            .with_stable_hlo(annotated.into_parts().0)
            .with_pjrt_compilation_options(shardy_options);
        assert!(matches!(
            session.compile_program(&shardy_lowered),
            Err(Error::Pjrt(error)) if error.to_string().contains("only supports ranked tensors with a static shape"),
        ));
    }

    #[test]
    fn test_session_lower_program_exported_call_dynamic_interior_and_manual_computation() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();

        // An exported function with static boundary types and an internal bounded dynamic tensor forces a static
        // caller onto the replica path without Shardy, and compiles and executes cleanly.
        let extent = DimensionVariable::new("extent", DimensionBounds::new(1, Some(8)).unwrap());
        let dynamic_staged = stage::<(ArrayType, ArrayType), ArrayType, _>(
            |(size, value)| {
                let dimension = size.into_value().to_dimension(extent.clone()).unwrap();
                let output =
                    value.into_value().dynamic_broadcast(&[dimension], &[]).unwrap().reduce_sum(&[0], None).unwrap();
                ValueProjection::<ArrayType>::into_projected(output).unwrap()
            },
            (ArrayType::scalar(DataType::I32), ArrayType::scalar(DataType::F32)),
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let dynamic_exported =
            Arc::new(session.export_staged_function(&dynamic_staged, &ExportOptions::new()).unwrap());

        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let size = builder.add_input(ArrayType::scalar(DataType::I32).into());
        let value = builder.add_input(ArrayType::scalar(DataType::F32).into());
        let output = builder
            .add_instruction(
                Operation::ExportedCall(ExportedCallOperation::new(dynamic_exported).unwrap()),
                Vec::new(),
                vec![size, value],
                None,
            )
            .unwrap()[0];
        let static_caller: FlatProgram<Session> =
            builder.build(vec![output], vec![Placeholder, Placeholder], vec![Placeholder]).unwrap();

        let lowered = session.lower_program(&static_caller, 0, &CompilationOptions::new(mesh.clone())).unwrap();
        let executable_options =
            lowered.invocation().pjrt_compilation_options().executable_build_options.as_ref().unwrap();
        assert!(!executable_options.use_shardy_partitioner);
        assert!(!lowered.stable_hlo().contains("sdy."), "{}", lowered.stable_hlo());

        let compiled = session.compile_program(&lowered).unwrap();
        let size = Array::from_host_buffer(
            &session,
            ArrayType::scalar(DataType::I32),
            mesh.clone(),
            None,
            3i32.to_ne_bytes().as_slice(),
        )
        .unwrap();
        let value = Array::from_host_buffer(
            &session,
            ArrayType::scalar(DataType::F32),
            mesh.clone(),
            None,
            2.5f32.to_ne_bytes().as_slice(),
        )
        .unwrap();
        let outputs = session.execute_using_arrays(&compiled, vec![size, value]).unwrap();
        assert_eq!(read_first_shard::<f32>(client, &outputs[0]), vec![7.5]);

        // An exported static function containing a `shard_map` carries `sdy.manual_computation`, which is detected and
        // rejected when called from a bounded dynamic caller where Shardy is disabled.
        let manual_mesh = LogicalMesh::new(vec![MeshAxis::new("x", 1, MeshAxisType::Manual).unwrap()]).unwrap();
        let manual_replicated = Sharding::replicated(manual_mesh.clone(), 1);
        let vector_type = ArrayType::new_static(DataType::F32, [4]);
        let shard_map_staged = stage::<ArrayType, ArrayType, _>(
            |input| {
                shard_map(
                    |local_input| local_input.sin(),
                    input,
                    manual_mesh.clone(),
                    manual_replicated.clone(),
                    manual_replicated.clone(),
                    ShardMapOptions::new(),
                )
                .unwrap()
            },
            vector_type.clone(),
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let shard_map_exported =
            Arc::new(session.export_staged_function(&shard_map_staged, &ExportOptions::new()).unwrap());

        let caller_extent = DimensionVariable::new("caller_extent", DimensionBounds::new(1, Some(5)).unwrap());
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let size = builder.add_input(ArrayType::scalar(DataType::I32).into());
        let scalar = builder.add_input(ArrayType::scalar(DataType::F32).into());
        let vector = builder.add_input(vector_type.into());
        let dimension = builder
            .add_instruction(DimensionFromScalarOperation::new(caller_extent.into()), Vec::new(), vec![size], None)
            .unwrap()[0];
        let dynamic = builder
            .add_instruction(DynamicBroadcastOperation::new(Vec::new()), Vec::new(), vec![scalar, dimension], None)
            .unwrap()[0];
        let mapped = builder
            .add_instruction(
                Operation::ExportedCall(ExportedCallOperation::new(shard_map_exported).unwrap()),
                Vec::new(),
                vec![vector],
                None,
            )
            .unwrap()[0];
        let dynamic_caller: FlatProgram<Session> =
            builder.build(vec![mapped, dynamic], vec![Placeholder; 3], vec![Placeholder; 2]).unwrap();

        assert!(matches!(
            session.lower_program(&dynamic_caller, 0, &CompilationOptions::new(mesh)),
            Err(Error::Lowering(LoweringError::UnsupportedOperation { operation, reason }))
                if operation == SHARD_MAP_OPERATION_NAME
                    && reason == "bounded dynamic programs cannot contain `shard_map` regions because \
                                  `sdy.manual_computation` requires the Shardy partitioner",
        ));
    }

    #[cfg(feature = "mps")]
    #[test]
    fn test_session_lower_program_omits_shardy_for_the_mps_plugin() {
        let client = mps_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap().with_device_mesh(mesh.clone());
        let vector_type = replicated_vector_type(&mesh, 2);

        // The MPS plugin does not register the Shardy dialect, so the module of this program has neither its
        // constraint, nor the mesh, nor the shardings of the signature, and it is compiled without the Shardy
        // partitioner. The plugin does not report the layouts of its executables either, so the input is passed to
        // the execution as it is.
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(vector_type.clone().into());
        let constrained = builder
            .add_instruction(
                ConstrainShardingOperation::new(Sharding::replicated(mesh.logical_mesh().clone(), 1)),
                Vec::new(),
                vec![input],
                None,
            )
            .unwrap()[0];
        let output = builder.add_instruction(NegOperation::new(), Vec::new(), vec![constrained], None).unwrap()[0];
        let program: FlatProgram<Session> = builder.build(vec![output], vec![Placeholder], vec![Placeholder]).unwrap();
        let lowered = session.lower_program(&program, 0, &CompilationOptions::new(mesh.clone())).unwrap();
        let executable_options =
            lowered.invocation().pjrt_compilation_options().executable_build_options.as_ref().unwrap();
        assert_eq!(executable_options.replica_count, 1);
        assert_eq!(executable_options.partition_count, 1);
        assert!(!executable_options.use_spmd_partitioning);
        assert!(!executable_options.use_shardy_partitioner);
        assert_eq!(
            lowered.stable_hlo(),
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<2xf32>) -> tensor<2xf32> {
                    %0 = stablehlo.negate %arg0 : tensor<2xf32>
                    return %0 : tensor<2xf32>
                  }
                }
            "},
        );

        let compiled = session.compile_program(&lowered).unwrap();
        let outputs = session.execute_using_arrays(&compiled, vec![f32_vector(&session, &mesh, &[2.0, -3.0])]).unwrap();
        assert_eq!(outputs[0].copy_to_host().unwrap().elements::<f32>().unwrap(), vec![-2.0, 3.0]);
    }

    #[test]
    fn test_session_lower_program_rejects_unsupported_external_reference_storage_classes() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let replicated = |rank| Sharding::replicated(mesh.logical_mesh().clone(), rank);

        let zero_type = ArrayType::new(DataType::Zero, Shape::new(vec![Dimension::Static(2)]))
            .with_sharding(replicated(1))
            .unwrap();
        assert!(matches!(
            session.lower_program(
                &external_reference_read_program(zero_type),
                0,
                &CompilationOptions::new(mesh.clone()),
            ),
            Err(Error::Compilation(CompilationError::UnsupportedReferenceAbi { reason }))
                if reason == "external reference state at logical input 0 cannot use a zero-space type because it has \
                              no executable buffer",
        ));

        let host_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(2)]))
            .with_sharding(replicated(1))
            .unwrap()
            .with_memory(Memory::Host { pinned: true });
        assert!(matches!(
            session.lower_program(
                &external_reference_read_program(host_type),
                0,
                &CompilationOptions::new(mesh.clone()),
            ),
            Err(Error::Compilation(CompilationError::UnsupportedReferenceAbi { reason }))
                if reason == "external reference state at logical input 0 must use device memory",
        ));

        let unbounded = DimensionVariable::new("unbounded", DimensionBounds::unbounded());
        let unbounded_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(unbounded)]))
            .with_sharding(replicated(1))
            .unwrap();
        assert!(matches!(
            session.lower_program(
                &external_reference_read_program(unbounded_type),
                0,
                &CompilationOptions::new(mesh.clone()),
            ),
            Err(Error::Compilation(CompilationError::UnsupportedReferenceAbi { reason }))
                if reason == "external reference state at logical input 0 has an unbounded dynamic dimension",
        ));

        // Types record placement over explicit mesh axes only, so the sharded state type uses an explicit axis.
        let explicit_logical_mesh =
            LogicalMesh::new(vec![MeshAxis::new("x", 1, MeshAxisType::Explicit).unwrap()]).unwrap();
        let explicit_mesh = DeviceMesh::new(explicit_logical_mesh.clone(), mesh.devices().to_vec()).unwrap();
        let bounded = DimensionVariable::new("bounded", DimensionBounds::new(1, Some(5)).unwrap());
        let sharded_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(bounded)]))
            .with_sharding(Sharding::new(explicit_logical_mesh, vec![ShardingDimension::sharded(["x"])]).unwrap())
            .unwrap();
        let options = CompilationOptions::new(explicit_mesh);
        assert!(matches!(
            session.lower_program(&external_reference_read_program(sharded_type), 0, &options),
            Err(Error::Compilation(CompilationError::UnsupportedReferenceAbi { reason }))
                if reason == "bounded dynamic external state input 0 must use replicated sharding",
        ));

        let foreign_logical_mesh =
            LogicalMesh::new(vec![MeshAxis::new("foreign", 1, MeshAxisType::Explicit).unwrap()]).unwrap();
        let foreign_sharding_type = ArrayType::scalar(DataType::F32)
            .with_sharding(Sharding::replicated(foreign_logical_mesh.clone(), 0))
            .unwrap();
        assert!(matches!(
            session.lower_program(
                &external_reference_read_program(foreign_sharding_type),
                0,
                &CompilationOptions::new(mesh.clone()),
            ),
            Err(Error::Core(core_error)) if matches!(
                core_error.as_ref(),
                CoreError::Sharding(ShardingError::MeshMismatch { expected, actual })
                    if expected == mesh.logical_mesh() && actual == &foreign_logical_mesh,
            ),
        ));

        assert!(matches!(
            session.lower_program(
                &external_reference_read_program(ArrayType::scalar(DataType::F32)),
                1,
                &CompilationOptions::new(mesh)
                    .with_input_extent_bucketing(InputExtentBucketing::every_axis(ExtentBucketing::PowerOfTwo)),
            ),
            Err(Error::Compilation(CompilationError::UnsupportedReferenceAbi { reason }))
                if reason == "external reference inputs do not support input-extent bucketing",
        ));
    }

    #[test]
    fn test_session_lower_program_carries_external_reference_state_metadata() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();

        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(Type::Reference(ReferenceType::new(ArrayType::scalar(DataType::F32))));
        let output = builder.add_instruction(ReferenceReadOperation::new(), Vec::new(), vec![input], None).unwrap()[0];
        let program: FlatProgram<Session> = builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])
            .unwrap();
        let lowered = session.lower_program(&program, 0, &CompilationOptions::new(mesh)).unwrap();
        assert_eq!(lowered.invocation().output_count(), 1);
        assert_eq!(lowered.invocation().reference_states().len(), 1);
        assert_eq!(
            lowered.invocation().reference_states()[0]
                .source()
                .flat_input_index(lowered.invocation().capture_count())
                .unwrap(),
            0,
        );
        assert_eq!(lowered.invocation().reference_states()[0].output_index(), None);
        assert_eq!(
            lowered.stable_hlo(),
            indoc! {r#"
                module {
                  sdy.mesh @mesh = <["x"=1]>
                  func.func @main(%arg0: tensor<f32> {sdy.sharding = #sdy.sharding<@mesh, []>}) -> (tensor<f32> {sdy.sharding = #sdy.sharding<@mesh, []>}) {
                    return %arg0 : tensor<f32>
                  }
                }
            "#},
        );
    }

    #[test]
    fn test_session_lower_program_discharges_local_reference_state() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let scalar_type = replicated_scalar_type(&mesh, DataType::F32);

        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(scalar_type.clone().into());
        let replacement = builder.add_input(scalar_type.clone().into());
        let reference =
            builder.add_instruction(ReferenceNewOperation::new(), Vec::new(), vec![input], None).unwrap()[0];
        builder
            .add_instruction(ReferenceWriteOperation::new(), Vec::new(), vec![reference, replacement], None)
            .unwrap();
        let snapshot =
            builder.add_instruction(ReferenceReadOperation::new(), Vec::new(), vec![reference], None).unwrap()[0];
        builder
            .add_instruction(ReferenceAddUpdateOperation::new(), Vec::new(), vec![reference, input], None)
            .unwrap();
        let final_value =
            builder.add_instruction(ReferenceFreezeOperation::new(), Vec::new(), vec![reference], None).unwrap()[0];
        let program: FlatProgram<Session> = builder
            .build::<Vec<Constant>, Vec<Constant>>(
                vec![snapshot, final_value],
                vec![Placeholder; 2],
                vec![Placeholder; 2],
            )
            .unwrap();

        let lowered = session.lower_program(&program, 0, &CompilationOptions::new(mesh.clone())).unwrap();
        assert_eq!(lowered.invocation().output_types(), &[scalar_type.clone(), scalar_type]);
        assert_eq!(
            lowered.stable_hlo(),
            indoc! {r#"
                module {
                  sdy.mesh @mesh = <["x"=1]>
                  func.func @main(%arg0: tensor<f32> {sdy.sharding = #sdy.sharding<@mesh, []>}, %arg1: tensor<f32> {sdy.sharding = #sdy.sharding<@mesh, []>}) -> (tensor<f32> {sdy.sharding = #sdy.sharding<@mesh, []>}, tensor<f32> {sdy.sharding = #sdy.sharding<@mesh, []>}) {
                    %0 = stablehlo.add %arg1, %arg0 : tensor<f32>
                    return %arg1, %0 : tensor<f32>, tensor<f32>
                  }
                }
            "#},
        );
        let compiled = session.compile_program(&lowered).unwrap();
        let outputs = session
            .execute_using_arrays(&compiled, vec![f32_scalar(&session, &mesh, 3.0), f32_scalar(&session, &mesh, 5.0)])
            .unwrap();
        assert_eq!(read_first_shard::<f32>(client, &outputs[0]), vec![5.0]);
        assert_eq!(read_first_shard::<f32>(client, &outputs[1]), vec![8.0]);

        let eager_input = ArrayIrValue::Array(CoreArray::scalar(3.0f32).unwrap());
        let eager_replacement = ArrayIrValue::Array(CoreArray::scalar(5.0f32).unwrap());
        let eager_reference = eager_input.reference_new().unwrap();
        eager_reference.write(&eager_replacement).unwrap();
        let eager_snapshot = eager_reference.read().unwrap();
        eager_reference.add_update(&eager_input).unwrap();
        let eager_final = eager_reference.freeze().unwrap();
        assert_eq!(eager_snapshot, ArrayIrValue::Array(CoreArray::scalar(5.0f32).unwrap()));
        assert_eq!(eager_final, ArrayIrValue::Array(CoreArray::scalar(8.0f32).unwrap()));
    }

    #[test]
    fn test_session_lower_program_discharges_pinned_host_reference_state_in_shard_maps() {
        // A pinned host allocation that a `shard_map` mutates through a sharded reference input discharges to a manual
        // computation over its state. Every device updates its own shard, the final state keeps the pinned host
        // placement of the allocation, and the mapped output stays in device memory.
        let client = cpu_client(2);
        let mesh = two_device_mesh(client, MeshAxisType::Manual);
        let logical_mesh = mesh.logical_mesh().clone();
        let session = Session::builder().client(client).build().unwrap();
        let sharding = Sharding::new(logical_mesh.clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let device_type = ArrayType::new_static(DataType::F32, [4]).with_sharding(sharding.clone()).unwrap();
        let host_type = device_type.clone().with_memory(Memory::Host { pinned: true });
        let boundary = ShardMapBoundary::new(
            logical_mesh,
            vec![sharding.clone(), sharding.clone()],
            vec![sharding],
            vec!["x".to_string()],
        )
        .unwrap();
        let local_type = boundary.local_input_type(1, &device_type).unwrap();
        let body = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let reference = builder.add_input(ReferenceType::new(local_type.clone()).into());
            let update = builder.add_input(local_type.into());
            builder
                .add_instruction(ReferenceAddUpdateOperation::new(), Vec::new(), vec![reference, update], None)
                .unwrap();
            let state =
                builder.add_instruction(ReferenceReadOperation::new(), Vec::new(), vec![reference], None).unwrap()[0];
            builder
                .build::<Vec<Constant>, Vec<Constant>>(vec![state], vec![Placeholder; 2], vec![Placeholder])
                .unwrap()
        };
        let operation = ShardMapOperation::from_program(
            &body,
            vec![ReferenceType::new(host_type.clone()).into(), device_type.clone().into()],
            boundary,
        )
        .unwrap();
        let program = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let initial = builder.add_input(host_type.clone().into());
            let update = builder.add_input(device_type.clone().into());
            let reference =
                builder.add_instruction(ReferenceNewOperation::new(), Vec::new(), vec![initial], None).unwrap()[0];
            let body = builder.import_program(body);
            let mapped = builder
                .add_instruction(Operation::ShardMap(Box::new(operation)), vec![body], vec![reference, update], None)
                .unwrap()[0];
            let state =
                builder.add_instruction(ReferenceFreezeOperation::new(), Vec::new(), vec![reference], None).unwrap()[0];
            builder
                .build::<Vec<Constant>, Vec<Constant>>(vec![mapped, state], vec![Placeholder; 2], vec![Placeholder; 2])
                .unwrap()
        };

        let lowered = session.lower_program(&program, 0, &CompilationOptions::new(mesh.clone())).unwrap();
        let compiled = session.compile_program(&lowered).unwrap();
        let initial = Array::from_host_buffer(
            &session,
            host_type.clone(),
            mesh.clone(),
            None,
            values_to_bytes::<f32>(&[1.0, 2.0, 3.0, 4.0]).as_slice(),
        )
        .unwrap();
        let update = Array::from_host_buffer(
            &session,
            device_type.clone(),
            mesh,
            None,
            values_to_bytes::<f32>(&[10.0, 20.0, 30.0, 40.0]).as_slice(),
        )
        .unwrap();
        let outputs = session.execute_using_arrays(&compiled, vec![initial, update]).unwrap();
        let shards = |array: &Array| {
            array
                .addressable_shards()
                .map(|shard| {
                    let buffer = shard.buffer().unwrap();
                    let bytes = buffer.copy_to_host(None).unwrap().r#await().unwrap();
                    (buffer.memory().unwrap().kind().unwrap().to_string(), values_from_bytes::<f32>(bytes.as_slice()))
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(outputs[0].r#type().as_ref(), &device_type);
        assert_eq!(
            shards(&outputs[0]),
            vec![("device".to_string(), vec![11.0, 22.0]), ("device".to_string(), vec![33.0, 44.0])],
        );
        assert_eq!(outputs[1].r#type().as_ref(), &host_type);
        assert_eq!(
            shards(&outputs[1]),
            vec![("pinned_host".to_string(), vec![11.0, 22.0]), ("pinned_host".to_string(), vec![33.0, 44.0])],
        );
    }

    #[test]
    fn test_session_lower_program_accumulates_slice_cotangents_into_existing_state() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(replicated_vector_type(&mesh, 4).into());
        let output = builder
            .add_instruction(SliceOperation::new(vec![1], vec![3]), Vec::new(), vec![input], None)
            .unwrap()[0];
        let program = builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])
            .unwrap();
        let pullback = program.transpose_with_respect_to(&[0], &[CotangentDestinationKind::Reference]).unwrap();
        assert_eq!(
            pullback.instructions().iter().map(|instruction| instruction.operation().name()).collect::<Vec<_>>(),
            vec!["reference_add_update"],
        );

        // Discharge reads only the selected buffer entries, adds the seed, and writes that slice back. The lowered
        // graph contains no zero gradient of full size or dense addition before the indexed update.
        let lowered = session.lower_program(&pullback, 0, &CompilationOptions::new(mesh)).unwrap();
        let operations = lowered
            .stable_hlo()
            .lines()
            .filter_map(|line| line.split_once(" = stablehlo."))
            .map(|(_, operation)| operation.split_whitespace().next().unwrap())
            .collect::<Vec<_>>();
        assert_eq!(operations, vec!["slice", "add", "constant", "dynamic_update_slice"]);
    }

    #[test]
    fn test_session_lower_program_discharges_local_index_and_slice_reference_transforms() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let vector_type = replicated_vector_type(&mesh, 4);
        let pair_type = replicated_vector_type(&mesh, 2);
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let initial = builder.add_input(vector_type.into());
        let replacement = builder.add_input(pair_type.clone().into());
        let update = builder.add_input(pair_type.into());
        let reference =
            builder.add_instruction(ReferenceNewOperation::new(), Vec::new(), vec![initial], None).unwrap()[0];
        let indexed_snapshot = builder
            .add_instruction(
                ReferenceReadOperation::new().with_transforms(vec![ArrayReferenceTransform::Index {
                    axis: 0,
                    index: ArrayReferenceTransformIndex::Static(3),
                }]),
                Vec::new(),
                vec![reference],
                None,
            )
            .unwrap()[0];
        let transforms = vec![
            ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(1, 3, 1)] },
            ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(0, 2, 1)] },
        ];
        let old = builder
            .add_instruction(
                ReferenceSwapOperation::new().with_transforms(transforms.clone()),
                Vec::new(),
                vec![reference, replacement],
                None,
            )
            .unwrap()[0];
        builder
            .add_instruction(
                ReferenceAddUpdateOperation::new().with_transforms(transforms),
                Vec::new(),
                vec![reference, update],
                None,
            )
            .unwrap();
        let final_snapshot =
            builder.add_instruction(ReferenceFreezeOperation::new(), Vec::new(), vec![reference], None).unwrap()[0];
        let program = builder
            .build::<Vec<Constant>, Vec<Constant>>(
                vec![indexed_snapshot, old, final_snapshot],
                vec![Placeholder; 3],
                vec![Placeholder; 3],
            )
            .unwrap();

        let lowered = session.lower_program(&program, 0, &CompilationOptions::new(mesh.clone())).unwrap();
        assert_eq!(
            lowered.stable_hlo(),
            indoc! {r#"
                module {
                  sdy.mesh @mesh = <["x"=1]>
                  func.func @main(%arg0: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}, %arg1: tensor<2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}, %arg2: tensor<2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}) -> (tensor<f32> {sdy.sharding = #sdy.sharding<@mesh, []>}, tensor<2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}, tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}) {
                    %0 = stablehlo.slice %arg0 [3:4] : (tensor<4xf32>) -> tensor<1xf32>
                    %1 = stablehlo.reshape %0 : (tensor<1xf32>) -> tensor<f32>
                    %2 = stablehlo.slice %arg0 [1:4] : (tensor<4xf32>) -> tensor<3xf32>
                    %3 = stablehlo.slice %2 [0:2] : (tensor<3xf32>) -> tensor<2xf32>
                    %c = stablehlo.constant dense<0> : tensor<i64>
                    %4 = stablehlo.dynamic_update_slice %2, %arg1, %c : (tensor<3xf32>, tensor<2xf32>, tensor<i64>) -> tensor<3xf32>
                    %c_0 = stablehlo.constant dense<1> : tensor<i64>
                    %5 = stablehlo.dynamic_update_slice %arg0, %4, %c_0 : (tensor<4xf32>, tensor<3xf32>, tensor<i64>) -> tensor<4xf32>
                    %6 = stablehlo.slice %5 [1:4] : (tensor<4xf32>) -> tensor<3xf32>
                    %7 = stablehlo.slice %6 [0:2] : (tensor<3xf32>) -> tensor<2xf32>
                    %8 = stablehlo.add %7, %arg2 : tensor<2xf32>
                    %c_1 = stablehlo.constant dense<0> : tensor<i64>
                    %9 = stablehlo.dynamic_update_slice %6, %8, %c_1 : (tensor<3xf32>, tensor<2xf32>, tensor<i64>) -> tensor<3xf32>
                    %c_2 = stablehlo.constant dense<1> : tensor<i64>
                    %10 = stablehlo.dynamic_update_slice %5, %9, %c_2 : (tensor<4xf32>, tensor<3xf32>, tensor<i64>) -> tensor<4xf32>
                    return %1, %3, %10 : tensor<f32>, tensor<2xf32>, tensor<4xf32>
                  }
                }
            "#},
        );
        let compiled = session.compile_program(&lowered).unwrap();
        let outputs = session
            .execute_using_arrays(
                &compiled,
                vec![
                    f32_vector(&session, &mesh, &[1.0, 2.0, 3.0, 4.0]),
                    f32_vector(&session, &mesh, &[10.0, 20.0]),
                    f32_vector(&session, &mesh, &[1.0, 2.0]),
                ],
            )
            .unwrap();
        assert_eq!(read_first_shard::<f32>(client, &outputs[0]), vec![4.0]);
        assert_eq!(read_first_shard::<f32>(client, &outputs[1]), vec![2.0, 3.0]);
        assert_eq!(read_first_shard::<f32>(client, &outputs[2]), vec![1.0, 11.0, 22.0, 4.0]);
    }

    #[test]
    fn test_session_lower_program_discharges_writes_through_reference_views() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let vector_type = replicated_vector_type(&mesh, 4);
        let pair_type = replicated_vector_type(&mesh, 2);
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let initial = builder.add_input(vector_type.into());
        let replacement = builder.add_input(pair_type.into());
        let reference =
            builder.add_instruction(ReferenceNewOperation::new(), Vec::new(), vec![initial], None).unwrap()[0];
        builder
            .add_instruction(
                ReferenceWriteOperation::new()
                    .with_transforms(vec![ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(1, 2, 1)] }]),
                Vec::new(),
                vec![reference, replacement],
                None,
            )
            .unwrap();
        let output =
            builder.add_instruction(ReferenceFreezeOperation::new(), Vec::new(), vec![reference], None).unwrap()[0];
        let program: FlatProgram<Session> = builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder; 2], vec![Placeholder])
            .unwrap();

        let lowered = session.lower_program(&program, 0, &CompilationOptions::new(mesh.clone())).unwrap();
        let compiled = session.compile_program(&lowered).unwrap();
        let outputs = session
            .execute_using_arrays(
                &compiled,
                vec![f32_vector(&session, &mesh, &[1.0, 2.0, 3.0, 4.0]), f32_vector(&session, &mesh, &[10.0, 20.0])],
            )
            .unwrap();
        assert_eq!(read_first_shard::<f32>(client, &outputs[0]), vec![1.0, 10.0, 20.0, 4.0]);
    }

    #[test]
    fn test_session_lower_program_discharges_indexed_reference_mutations() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let vector_type = replicated_vector_type(&mesh, 3);
        let scalar_type = replicated_scalar_type(&mesh, DataType::F32);
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let initial = builder.add_input(vector_type.into());
        let replacement = builder.add_input(scalar_type.clone().into());
        let update = builder.add_input(scalar_type.into());
        let reference =
            builder.add_instruction(ReferenceNewOperation::new(), Vec::new(), vec![initial], None).unwrap()[0];
        let transforms =
            vec![ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Static(1) }];
        let old = builder
            .add_instruction(
                ReferenceSwapOperation::new().with_transforms(transforms.clone()),
                Vec::new(),
                vec![reference, replacement],
                None,
            )
            .unwrap()[0];
        builder
            .add_instruction(
                ReferenceAddUpdateOperation::new().with_transforms(transforms),
                Vec::new(),
                vec![reference, update],
                None,
            )
            .unwrap();
        let final_snapshot =
            builder.add_instruction(ReferenceFreezeOperation::new(), Vec::new(), vec![reference], None).unwrap()[0];
        let program = builder
            .build::<Vec<Constant>, Vec<Constant>>(
                vec![old, final_snapshot],
                vec![Placeholder; 3],
                vec![Placeholder; 2],
            )
            .unwrap();

        let lowered = session.lower_program(&program, 0, &CompilationOptions::new(mesh.clone())).unwrap();
        assert_eq!(
            lowered.stable_hlo(),
            indoc! {r#"
                module {
                  sdy.mesh @mesh = <["x"=1]>
                  func.func @main(%arg0: tensor<3xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}, %arg1: tensor<f32> {sdy.sharding = #sdy.sharding<@mesh, []>}, %arg2: tensor<f32> {sdy.sharding = #sdy.sharding<@mesh, []>}) -> (tensor<f32> {sdy.sharding = #sdy.sharding<@mesh, []>}, tensor<3xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}) {
                    %0 = stablehlo.slice %arg0 [1:2] : (tensor<3xf32>) -> tensor<1xf32>
                    %1 = stablehlo.reshape %0 : (tensor<1xf32>) -> tensor<f32>
                    %2 = stablehlo.reshape %arg1 : (tensor<f32>) -> tensor<1xf32>
                    %c = stablehlo.constant dense<1> : tensor<i64>
                    %3 = stablehlo.dynamic_update_slice %arg0, %2, %c : (tensor<3xf32>, tensor<1xf32>, tensor<i64>) -> tensor<3xf32>
                    %4 = stablehlo.slice %3 [1:2] : (tensor<3xf32>) -> tensor<1xf32>
                    %5 = stablehlo.reshape %4 : (tensor<1xf32>) -> tensor<f32>
                    %6 = stablehlo.add %5, %arg2 : tensor<f32>
                    %7 = stablehlo.reshape %6 : (tensor<f32>) -> tensor<1xf32>
                    %c_0 = stablehlo.constant dense<1> : tensor<i64>
                    %8 = stablehlo.dynamic_update_slice %3, %7, %c_0 : (tensor<3xf32>, tensor<1xf32>, tensor<i64>) -> tensor<3xf32>
                    return %1, %8 : tensor<f32>, tensor<3xf32>
                  }
                }
            "#},
        );
        let compiled = session.compile_program(&lowered).unwrap();
        let outputs = session
            .execute_using_arrays(
                &compiled,
                vec![
                    f32_vector(&session, &mesh, &[1.0, 2.0, 3.0]),
                    f32_scalar(&session, &mesh, 10.0),
                    f32_scalar(&session, &mesh, 3.0),
                ],
            )
            .unwrap();
        assert_eq!(read_first_shard::<f32>(client, &outputs[0]), vec![2.0]);
        assert_eq!(read_first_shard::<f32>(client, &outputs[1]), vec![1.0, 13.0, 3.0]);
    }

    #[test]
    fn test_session_lower_program_discharges_local_reference_state_through_condition() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let scalar_type = replicated_scalar_type(&mesh, DataType::F32);
        let reference_type = ReferenceType::new(scalar_type.clone());

        let true_branch = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let reference = builder.add_input(reference_type.clone().into());
            let replacement = builder.add_input(scalar_type.clone().into());
            let snapshot = builder
                .add_instruction(ReferenceSwapOperation::new(), Vec::new(), vec![reference, replacement], None)
                .unwrap()[0];
            builder
                .build::<Vec<Constant>, Vec<Constant>>(vec![snapshot], vec![Placeholder; 2], vec![Placeholder])
                .unwrap()
        };
        let false_branch = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let reference = builder.add_input(reference_type.into());
            builder.add_input(scalar_type.clone().into());
            let snapshot =
                builder.add_instruction(ReferenceReadOperation::new(), Vec::new(), vec![reference], None).unwrap()[0];
            builder
                .build::<Vec<Constant>, Vec<Constant>>(vec![snapshot], vec![Placeholder; 2], vec![Placeholder])
                .unwrap()
        };

        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let true_branch = builder.import_region(true_branch.entry_region_ref());
        let false_branch = builder.import_region(false_branch.entry_region_ref());
        let predicate = builder.add_input(replicated_scalar_type(&mesh, DataType::Boolean).into());
        let initial = builder.add_input(scalar_type.clone().into());
        let replacement = builder.add_input(scalar_type.clone().into());
        let reference =
            builder.add_instruction(ReferenceNewOperation::new(), Vec::new(), vec![initial], None).unwrap()[0];
        let snapshot = builder
            .add_instruction(
                ConditionOperation::<Type>::new(),
                vec![true_branch, false_branch],
                vec![predicate, reference, replacement],
                None,
            )
            .unwrap()[0];
        let final_value =
            builder.add_instruction(ReferenceFreezeOperation::new(), Vec::new(), vec![reference], None).unwrap()[0];
        let program = builder
            .build::<Vec<Constant>, Vec<Constant>>(
                vec![snapshot, final_value],
                vec![Placeholder; 3],
                vec![Placeholder; 2],
            )
            .unwrap();

        let lowered = session.lower_program(&program, 0, &CompilationOptions::new(mesh.clone())).unwrap();
        assert_eq!(lowered.invocation().output_types(), &[scalar_type.clone(), scalar_type]);
        assert_eq!(
            lowered.stable_hlo(),
            indoc! {r#"
                module {
                  sdy.mesh @mesh = <["x"=1]>
                  func.func @main(%arg0: tensor<i1> {sdy.sharding = #sdy.sharding<@mesh, []>}, %arg1: tensor<f32> {sdy.sharding = #sdy.sharding<@mesh, []>}, %arg2: tensor<f32> {sdy.sharding = #sdy.sharding<@mesh, []>}) -> (tensor<f32> {sdy.sharding = #sdy.sharding<@mesh, []>}, tensor<f32> {sdy.sharding = #sdy.sharding<@mesh, []>}) {
                    %0:2 = "stablehlo.if"(%arg0) ({
                      stablehlo.return %arg1, %arg2 : tensor<f32>, tensor<f32>
                    }, {
                      stablehlo.return %arg1, %arg1 : tensor<f32>, tensor<f32>
                    }) : (tensor<i1>) -> (tensor<f32>, tensor<f32>)
                    return %0#0, %0#1 : tensor<f32>, tensor<f32>
                  }
                }
            "#},
        );
        let compiled = session.compile_program(&lowered).unwrap();

        let true_outputs = session
            .execute_using_arrays(
                &compiled,
                vec![
                    boolean_scalar(&session, &mesh, true),
                    f32_scalar(&session, &mesh, 10.0),
                    f32_scalar(&session, &mesh, 7.0),
                ],
            )
            .unwrap();
        assert_eq!(read_first_shard::<f32>(client, &true_outputs[0]), vec![10.0]);
        assert_eq!(read_first_shard::<f32>(client, &true_outputs[1]), vec![7.0]);

        let false_outputs = session
            .execute_using_arrays(
                &compiled,
                vec![
                    boolean_scalar(&session, &mesh, false),
                    f32_scalar(&session, &mesh, 10.0),
                    f32_scalar(&session, &mesh, 7.0),
                ],
            )
            .unwrap();
        assert_eq!(read_first_shard::<f32>(client, &false_outputs[0]), vec![10.0]);
        assert_eq!(read_first_shard::<f32>(client, &false_outputs[1]), vec![10.0]);
    }

    #[test]
    fn test_session_lower_program_discharges_local_reference_state_through_while() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let scalar_type = replicated_scalar_type(&mesh, DataType::F32);
        let reference_type = ReferenceType::new(scalar_type.clone());

        let condition = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let reference = builder.add_input(reference_type.clone().into());
            builder.add_instruction(ReferenceReadOperation::new(), Vec::new(), vec![reference], None).unwrap();
            let predicate =
                CoreArray::from_elements(replicated_scalar_type(&mesh, DataType::Boolean), &[true]).unwrap();
            let predicate =
                builder.add_instruction(ConstantOperation::new(predicate), Vec::new(), Vec::new(), None).unwrap()[0];
            builder
                .build::<Vec<Constant>, Vec<Constant>>(vec![predicate], vec![Placeholder], vec![Placeholder])
                .unwrap()
        };
        let body = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let reference = builder.add_input(reference_type.into());
            let update = builder
                .add_instruction(OneOperation::new(scalar_type.clone()), Vec::new(), Vec::new(), None)
                .unwrap()[0];
            builder
                .add_instruction(ReferenceAddUpdateOperation::new(), Vec::new(), vec![reference, update], None)
                .unwrap();
            builder
                .build::<Vec<Constant>, Vec<Constant>>(vec![reference], vec![Placeholder], vec![Placeholder])
                .unwrap()
        };

        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let condition = builder.import_region(condition.entry_region_ref());
        let body = builder.import_region(body.entry_region_ref());
        let initial = builder.add_input(scalar_type.clone().into());
        let reference =
            builder.add_instruction(ReferenceNewOperation::new(), Vec::new(), vec![initial], None).unwrap()[0];
        let operation = WhileOperation::<Type>::new().with_iteration_bound(3).unwrap();
        let reference = builder.add_instruction(operation, vec![condition, body], vec![reference], None).unwrap()[0];
        let output =
            builder.add_instruction(ReferenceFreezeOperation::new(), Vec::new(), vec![reference], None).unwrap()[0];
        let program = builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])
            .unwrap();

        let lowered = session.lower_program(&program, 0, &CompilationOptions::new(mesh.clone())).unwrap();
        assert_eq!(lowered.stable_hlo().matches("stablehlo.while").count(), 1, "{}", lowered.stable_hlo());
        let compiled = session.compile_program(&lowered).unwrap();
        let outputs = session.execute_using_arrays(&compiled, vec![f32_scalar(&session, &mesh, 2.0)]).unwrap();

        // Three bounded iterations accumulate the constant `1.0` into the initial `2.0` state.
        assert_eq!(read_first_shard::<f32>(client, &outputs[0]), vec![5.0]);
    }

    #[test]
    fn test_session_lower_program_discharges_local_reference_state_through_static_scan() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let scalar_type = replicated_scalar_type(&mesh, DataType::F32);
        let reference_type = ReferenceType::new(scalar_type.clone());

        let body = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            builder.add_input(ArrayType::scalar(DataType::I64).into());
            let reference = builder.add_input(reference_type.into());
            let update = builder
                .add_instruction(OneOperation::new(scalar_type.clone()), Vec::new(), Vec::new(), None)
                .unwrap()[0];
            builder
                .add_instruction(ReferenceAddUpdateOperation::new(), Vec::new(), vec![reference, update], None)
                .unwrap();
            let value =
                builder.add_instruction(ReferenceReadOperation::new(), Vec::new(), vec![reference], None).unwrap()[0];
            builder
                .build::<Vec<Constant>, Vec<Constant>>(
                    vec![reference, value],
                    vec![Placeholder, Placeholder],
                    vec![Placeholder; 2],
                )
                .unwrap()
        };

        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let body = builder.import_region(body.entry_region_ref());
        let initial = builder.add_input(scalar_type.into());
        let reference =
            builder.add_instruction(ReferenceNewOperation::new(), Vec::new(), vec![initial], None).unwrap()[0];
        let scan_outputs = builder
            .add_instruction(ScanOperation::new(1, 3), vec![body], vec![reference], None)
            .unwrap()
            .to_vec();
        let final_value = builder
            .add_instruction(ReferenceFreezeOperation::new(), Vec::new(), vec![scan_outputs[0]], None)
            .unwrap()[0];
        let program = builder
            .build::<Vec<Constant>, Vec<Constant>>(
                vec![final_value, scan_outputs[1]],
                vec![Placeholder],
                vec![Placeholder; 2],
            )
            .unwrap();

        let lowered = session.lower_program(&program, 0, &CompilationOptions::new(mesh.clone())).unwrap();
        assert_eq!(lowered.stable_hlo().matches("stablehlo.while").count(), 1, "{}", lowered.stable_hlo());
        let compiled = session.compile_program(&lowered).unwrap();
        let outputs = session.execute_using_arrays(&compiled, vec![f32_scalar(&session, &mesh, 2.0)]).unwrap();

        // Three scan iterations accumulate the constant `1.0` into the initial `2.0` state, and the body's second
        // output stacks the state observed after each iteration.
        assert_eq!(read_first_shard::<f32>(client, &outputs[0]), vec![5.0]);
        assert_eq!(read_first_shard::<f32>(client, &outputs[1]), vec![3.0, 4.0, 5.0]);
    }

    #[test]
    fn test_session_lower_program_discharges_local_reference_state_through_dynamic_scan() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let scalar_type = replicated_scalar_type(&mesh, DataType::F32);
        let reference_type = ReferenceType::new(scalar_type.clone());
        let length_variable = DimensionVariable::new("length", DimensionBounds::new(0, Some(9)).unwrap());
        let length = DimensionValue::new(DimensionType::from(length_variable.clone()), 3).unwrap();

        let body = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            builder.add_input(ArrayType::scalar(DataType::I64).into());
            let reference = builder.add_input(reference_type.into());
            let update = builder
                .add_instruction(OneOperation::new(scalar_type.clone()), Vec::new(), Vec::new(), None)
                .unwrap()[0];
            builder
                .add_instruction(ReferenceAddUpdateOperation::new(), Vec::new(), vec![reference, update], None)
                .unwrap();
            builder
                .build::<Vec<Constant>, Vec<Constant>>(
                    vec![reference],
                    vec![Placeholder, Placeholder],
                    vec![Placeholder],
                )
                .unwrap()
        };

        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let body = builder.import_region(body.entry_region_ref());
        let initial = builder.add_input(scalar_type.into());
        let reference =
            builder.add_instruction(ReferenceNewOperation::new(), Vec::new(), vec![initial], None).unwrap()[0];
        let runtime_length = builder.add_constant(Constant::Dimension(length.clone()));
        let reference = builder
            .add_instruction(
                ScanOperation::new(1, Dimension::Dynamic(length_variable.clone())),
                vec![body],
                vec![reference, runtime_length],
                None,
            )
            .unwrap()[0];
        let output =
            builder.add_instruction(ReferenceFreezeOperation::new(), Vec::new(), vec![reference], None).unwrap()[0];
        let program = builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])
            .unwrap();

        let scan_instruction = &program.entry_region_ref().instructions()[1];
        let Operation::Scan(scan) = scan_instruction.operation() else {
            panic!("expected dynamic scan operation");
        };
        assert_eq!(scan.carry_count(), 1);
        assert_eq!(scan.iteration_count(), &Dimension::Dynamic(length_variable));
        let runtime_length = *scan_instruction.inputs().last().unwrap();
        assert_eq!(
            program.entry_region_ref().atoms()[runtime_length.index()].as_constant(),
            Some(&Constant::Dimension(length)),
        );
        let lowered = session.lower_program(&program, 0, &CompilationOptions::new(mesh.clone())).unwrap();
        assert_eq!(lowered.stable_hlo().matches("stablehlo.while").count(), 1, "{}", lowered.stable_hlo());
        let compiled = session.compile_program(&lowered).unwrap();
        let outputs = session.execute_using_arrays(&compiled, vec![f32_scalar(&session, &mesh, 2.0)]).unwrap();

        // The runtime length is three, so the scan accumulates the constant `1.0` into the initial `2.0` state three
        // times.
        assert_eq!(read_first_shard::<f32>(client, &outputs[0]), vec![5.0]);
    }

    #[test]
    fn test_session_lower_program_discharges_local_reference_state_through_nested_call() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let scalar_type = replicated_scalar_type(&mesh, DataType::F32);
        let reference_type = ReferenceType::new(scalar_type.clone());

        let callee = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let reference = builder.add_input(reference_type.into());
            let update = builder.add_input(scalar_type.clone().into());
            builder
                .add_instruction(ReferenceAddUpdateOperation::new(), Vec::new(), vec![reference, update], None)
                .unwrap();
            builder
                .build::<Vec<Constant>, Vec<Constant>>(vec![reference], vec![Placeholder; 2], vec![Placeholder])
                .unwrap()
        };

        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let callee = builder.import_region(callee.entry_region_ref());
        let initial = builder.add_input(scalar_type.clone().into());
        let update = builder.add_input(scalar_type.into());
        let reference =
            builder.add_instruction(ReferenceNewOperation::new(), Vec::new(), vec![initial], None).unwrap()[0];
        let reference = builder
            .add_instruction(Operation::Call(CallOperation::new(0)), vec![callee], vec![reference, update], None)
            .unwrap()[0];
        let output =
            builder.add_instruction(ReferenceFreezeOperation::new(), Vec::new(), vec![reference], None).unwrap()[0];
        let program = builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder; 2], vec![Placeholder])
            .unwrap();

        assert!(matches!(
            program.entry_region_ref().instructions()[1].operation(),
            Operation::Call(operation) if operation.capture_count() == 0,
        ));
        let lowered = session.lower_program(&program, 0, &CompilationOptions::new(mesh.clone())).unwrap();
        assert_eq!(lowered.stable_hlo().matches("stablehlo.add").count(), 1, "{}", lowered.stable_hlo());
        let compiled = session.compile_program(&lowered).unwrap();
        let outputs = session
            .execute_using_arrays(&compiled, vec![f32_scalar(&session, &mesh, 2.0), f32_scalar(&session, &mesh, 4.0)])
            .unwrap();

        let immutable_oracle = 2.0f32 + 4.0;
        assert_eq!(read_first_shard::<f32>(client, &outputs[0]), vec![immutable_oracle]);
    }

    #[test]
    fn test_session_lower_program_recreates_reference_views_inside_condition_branches() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let vector_type = replicated_vector_type(&mesh, 3);
        let scalar_type = replicated_scalar_type(&mesh, DataType::F32);
        let reference_type = ReferenceType::new(vector_type.clone());
        let true_branch = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let reference = builder.add_input(reference_type.clone().into());
            let update =
                builder.add_instruction(OneOperation::new(scalar_type), Vec::new(), Vec::new(), None).unwrap()[0];
            builder
                .add_instruction(
                    ReferenceAddUpdateOperation::new().with_transforms(vec![ArrayReferenceTransform::Index {
                        axis: 0,
                        index: ArrayReferenceTransformIndex::Static(1),
                    }]),
                    Vec::new(),
                    vec![reference, update],
                    None,
                )
                .unwrap();
            builder
                .build::<Vec<Constant>, Vec<Constant>>(vec![reference], vec![Placeholder], vec![Placeholder])
                .unwrap()
        };
        let false_branch = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let reference = builder.add_input(reference_type.into());
            builder
                .build::<Vec<Constant>, Vec<Constant>>(vec![reference], vec![Placeholder], vec![Placeholder])
                .unwrap()
        };

        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let true_branch = builder.import_region(true_branch.entry_region_ref());
        let false_branch = builder.import_region(false_branch.entry_region_ref());
        let predicate = builder.add_input(replicated_scalar_type(&mesh, DataType::Boolean).into());
        let initial = builder.add_input(vector_type.into());
        let reference =
            builder.add_instruction(ReferenceNewOperation::new(), Vec::new(), vec![initial], None).unwrap()[0];
        let reference = builder
            .add_instruction(
                ConditionOperation::<Type>::new(),
                vec![true_branch, false_branch],
                vec![predicate, reference],
                None,
            )
            .unwrap()[0];
        let output =
            builder.add_instruction(ReferenceFreezeOperation::new(), Vec::new(), vec![reference], None).unwrap()[0];
        let program = builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder; 2], vec![Placeholder])
            .unwrap();

        let lowered = session.lower_program(&program, 0, &CompilationOptions::new(mesh.clone())).unwrap();
        assert_eq!(
            lowered.stable_hlo(),
            indoc! {r#"
                module {
                  sdy.mesh @mesh = <["x"=1]>
                  func.func @main(%arg0: tensor<i1> {sdy.sharding = #sdy.sharding<@mesh, []>}, %arg1: tensor<3xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}) -> (tensor<3xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}) {
                    %0 = "stablehlo.if"(%arg0) ({
                      %cst = stablehlo.constant dense<1.000000e+00> : tensor<f32>
                      %1 = sdy.sharding_constraint %cst <@mesh, []> : tensor<f32>
                      %2 = stablehlo.slice %arg1 [1:2] : (tensor<3xf32>) -> tensor<1xf32>
                      %3 = stablehlo.reshape %2 : (tensor<1xf32>) -> tensor<f32>
                      %4 = stablehlo.add %3, %1 : tensor<f32>
                      %5 = stablehlo.reshape %4 : (tensor<f32>) -> tensor<1xf32>
                      %c = stablehlo.constant dense<1> : tensor<i64>
                      %6 = stablehlo.dynamic_update_slice %arg1, %5, %c : (tensor<3xf32>, tensor<1xf32>, tensor<i64>) -> tensor<3xf32>
                      stablehlo.return %6 : tensor<3xf32>
                    }, {
                      stablehlo.return %arg1 : tensor<3xf32>
                    }) : (tensor<i1>) -> tensor<3xf32>
                    return %0 : tensor<3xf32>
                  }
                }
            "#},
        );
        let compiled = session.compile_program(&lowered).unwrap();
        for (predicate, expected) in [(true, vec![1.0, 3.0, 3.0]), (false, vec![1.0, 2.0, 3.0])] {
            let outputs = session
                .execute_using_arrays(
                    &compiled,
                    vec![boolean_scalar(&session, &mesh, predicate), f32_vector(&session, &mesh, &[1.0, 2.0, 3.0])],
                )
                .unwrap();
            assert_eq!(read_first_shard::<f32>(client, &outputs[0]), expected);
        }
    }

    #[test]
    fn test_session_lower_program_places_with_sources_on_the_program_mesh() {
        // A device source on the sole device of the program mesh, and a resolved source over the program mesh, are
        // accepted in the forward function and in its reverse mode derivative inside the same compiled function, whose
        // transposed placement moves the cotangent onto those devices.
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let devices = session.addressable_devices().unwrap();
        let logical_mesh = LogicalMesh::new(vec![MeshAxis::new("a", 1, MeshAxisType::Auto).unwrap()]).unwrap();
        let mesh = DeviceMesh::new(logical_mesh.clone(), vec![devices[1]]).unwrap();
        let r#type = ArrayType::new_static(DataType::F32, [4]);
        let upload = |values: &[f32]| {
            Array::from_host_buffer(&session, r#type.clone(), mesh.clone(), None, values_to_bytes(values)).unwrap()
        };
        let cases = [
            (
                PlacementRequest::from(devices[1]),
                indoc! {"
                    lambda %0:f32[4] .
                    let %1:f32[4] = place [source=device(1), target=in_place(memory=Device)] %0
                    in (%1)"
                },
                indoc! {"
                    lambda %0:f32[4], %1:f32[4] .
                    let %2:f32[4] = place [target=device(1, memory=Device), may_alias=false] %1
                    in (%2)"
                },
            ),
            (
                PlacementRequest::from(Placement::new(mesh.clone(), Sharding::replicated(logical_mesh, 1)).unwrap()),
                indoc! {"
                    lambda %0:f32[4] .
                    let %1:f32[4] = place [
                        source={mesh<['a'=1:auto]>, devices=[1], sharding={mesh<['a'=1:auto]>, [{}]}},
                        target=in_place(memory=Device),
                    ] %0
                    in (%1)"
                },
                indoc! {"
                    lambda %0:f32[4], %1:f32[4] .
                    let %2:f32[4][sharding={mesh<['a'=1:auto]>, [{}]}] = place [
                        target={mesh<['a'=1:auto]>, devices=[1], sharding={mesh<['a'=1:auto]>, [{}]}, memory=Device},
                        may_alias=false,
                    ] %1
                        %3:f32[4] = broadcast [output_type=f32[4], output_axes=[0]] %2
                    in (%3)"
                },
            ),
        ];
        for (source, forward_rendering, reverse_rendering) in cases {
            let options = || PlacementOptions::to(PlacementRequest::from(Memory::Device)).with_source(source.clone());
            let forward = compile::<ArrayType, ArrayType, _>(
                |x: ArrayCompilationTracer| session.place(x, options()).unwrap(),
                r#type.clone(),
                &session,
                CompilationOptions::new(mesh.clone()),
            )
            .unwrap();
            assert_eq!(forward.source_program().program().to_string(), forward_rendering);
            let output = forward.executable().execute(&session, upload(&[1.0, 2.0, 3.0, 4.0])).unwrap();
            assert_eq!(output.mesh(), &mesh);
            assert_eq!(output.copy_to_host().unwrap().elements::<f32>().unwrap(), vec![1.0, 2.0, 3.0, 4.0]);

            let reverse = compile::<(ArrayType, ArrayType), ArrayType, _>(
                |(x, seed): (ArrayCompilationTracer, ArrayCompilationTracer)| {
                    let (_, pullback) = differentiate_at(x).vjp(|x| Ok(session.place(x, options()).unwrap())).unwrap();
                    pullback.apply_materialized(seed).unwrap()
                },
                (r#type.clone(), r#type.clone()),
                &session,
                CompilationOptions::new(mesh.clone()),
            )
            .unwrap();
            assert_eq!(reverse.source_program().program().to_string(), reverse_rendering);
            let cotangent = reverse
                .executable()
                .execute(&session, (upload(&[1.0, 2.0, 3.0, 4.0]), upload(&[5.0, 6.0, 7.0, 8.0])))
                .unwrap();
            assert_eq!(cotangent.mesh(), &mesh);
            assert_eq!(cotangent.copy_to_host().unwrap().elements::<f32>().unwrap(), vec![5.0, 6.0, 7.0, 8.0]);
        }
    }

    #[test]
    fn test_session_lower_program_places_with_sources_off_the_program_mesh() {
        // A targetless `place` whose source names devices outside the mesh that a function is compiled for leaves the
        // input where it is, so the compiled function returns what the eager placement returns (devices, commitment,
        // and values), as JAX compiles `device_put(x, src=...)` inside `jit` for sources on any devices. Before, it
        // was rejected because transposition would return the cotangent to the source. Its reverse mode program holds
        // the transposed placement, whose target is that source, so it is still rejected as a target outside the
        // program mesh, and a source that does not match the input type is rejected by the type rule on both paths.
        let client = cpu_client(4);
        let session = Session::builder().client(client).build().unwrap();
        let devices = client.addressable_devices().unwrap();
        let devices = devices.iter().map(|device| Device::from_pjrt(device).unwrap()).collect::<Vec<_>>();
        let mesh = two_device_mesh(client, MeshAxisType::Explicit);
        let elsewhere = DeviceMesh::new(mesh.logical_mesh().clone(), devices[2..4].to_vec()).unwrap();
        let replicated = Sharding::replicated(mesh.logical_mesh().clone(), 1);
        let split = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let bytes = values_to_bytes(&[1.0f32, 2.0, 3.0, 4.0]);
        let committed_type = ArrayType::new_static(DataType::F32, [4]).with_sharding(replicated.clone()).unwrap();
        let committed = Array::from_host_buffer(&session, committed_type, mesh.clone(), None, &bytes).unwrap();
        let uncommitted =
            Array::from_host_buffer(&session, ArrayType::new_static(DataType::F32, [4]), None, None, &bytes).unwrap();
        let observe = |array: &Array| {
            let values = array.copy_to_host().unwrap().elements::<f32>().unwrap();
            (array.mesh().devices().to_vec(), array.is_committed(), values)
        };

        // Returns the eager output and the compiled output of a placement of `input` without a target and with
        // `source`, compiled for the mesh of `input`.
        let options = |source: &PlacementRequest| PlacementOptions::default().with_source(source.clone());
        let place = |input: &Array, source: &PlacementRequest| {
            let options = || options(source);
            let eager = session.place(input.clone(), options()).map(|output| observe(&output));
            let error = RefCell::new(None);
            let compiled = compile::<ArrayType, ArrayType, _>(
                |x: ArrayCompilationTracer| {
                    session.place(x.clone(), options()).unwrap_or_else(|failure| {
                        error.replace(Some(failure));
                        x
                    })
                },
                input.r#type().into_owned(),
                &session,
                CompilationOptions::new(input.mesh().clone()),
            );
            let compiled = match (error.take(), compiled) {
                (Some(error), _) | (None, Err(error)) => Err(error),
                (None, Ok(function)) => {
                    function.executable().execute(&session, input.clone()).map(|output| observe(&output))
                }
            };
            (eager, compiled)
        };

        // Returns the error of compiling the reverse mode program of the same placement for the mesh of `input`.
        let reverse = |input: &Array, source: &PlacementRequest| {
            compile::<(ArrayType, ArrayType), ArrayType, _>(
                |(x, seed): (ArrayCompilationTracer, ArrayCompilationTracer)| {
                    let (_, pullback) =
                        differentiate_at(x).vjp(|x| Ok(session.place(x, options(source)).unwrap())).unwrap();
                    pullback.apply_materialized(seed).unwrap()
                },
                (input.r#type().into_owned(), input.r#type().into_owned()),
                &session,
                CompilationOptions::new(input.mesh().clone()),
            )
            .err()
        };

        let source = PlacementRequest::from(Placement::new(elsewhere.clone(), replicated).unwrap());
        let (eager, compiled) = place(&committed, &source);
        assert_eq!(eager, Ok((devices[..2].to_vec(), true, vec![1.0, 2.0, 3.0, 4.0])));
        assert_eq!(compiled, eager);
        let rejection = CompilationError::PlacementMeshMismatch { target: elsewhere.clone(), program_mesh: mesh };
        assert_eq!(reverse(&committed, &source), Some(Error::Compilation(rejection)));

        let source = PlacementRequest::from(devices[3]);
        let (eager, compiled) = place(&uncommitted, &source);
        assert_eq!(eager, Ok((vec![devices[0]], false, vec![1.0, 2.0, 3.0, 4.0])));
        assert_eq!(compiled, eager);
        // The untracked input leaves the transposed placement's source as a bare device request.
        let rejection =
            CompilationError::PlacementDeviceMismatch { device: devices[3], program_mesh: uncommitted.mesh().clone() };
        assert_eq!(reverse(&uncommitted, &source), Some(Error::Compilation(rejection)));

        let (eager, compiled) =
            place(&committed, &PlacementRequest::from(Placement::new(elsewhere, split.clone()).unwrap()));
        let mismatch = TypeError::invalid(format!(
            "`place` source sharding `{split}` does not match the input type `{}`",
            committed.r#type().into_owned(),
        ));
        assert_eq!(
            (eager, compiled),
            (Err(Error::from(mismatch.clone())), Err(Error::from(ProgramError::from(mismatch)))),
        );
    }

    #[test]
    fn test_session_compile_program_keeps_singleton_axes_of_open_outputs() {
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let logical_mesh = LogicalMesh::new(vec![
            MeshAxis::new("e", 1, MeshAxisType::Explicit).unwrap(),
            MeshAxis::new("a", 2, MeshAxisType::Auto).unwrap(),
        ])
        .unwrap();
        let devices = client.addressable_devices().unwrap();
        let devices = devices.iter().map(|device| Device::from_pjrt(device).unwrap()).collect();
        let mesh = DeviceMesh::new(logical_mesh.clone(), devices).unwrap();
        let replicated = Sharding::replicated(logical_mesh.clone(), 1);
        let target_sharding = Sharding::new(logical_mesh, vec![ShardingDimension::sharded(["e"])]).unwrap();
        let input_type = ArrayType::new_static(DataType::I32, [4]).with_sharding(replicated.clone()).unwrap();
        let target = Placement::new(mesh.clone(), target_sharding).unwrap();
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(input_type.clone().into());
        let placed =
            builder.add_instruction(PlaceOperation::new(target, None), Vec::new(), vec![input], None).unwrap()[0];
        let output = builder.add_instruction(AddOperation::new(), Vec::new(), vec![placed, placed], None).unwrap()[0];
        let program: FlatProgram<Session> = builder.build(vec![output], vec![Placeholder], vec![Placeholder]).unwrap();

        // The output is left open over the auto axis `a`, and the compiler reports its placement without the explicit
        // axis `e` of size one that the output type records, because that axis does not change how the output is
        // stored. The two placements are physically the same along `e`, so the output keeps `e` from its type.
        let lowered = session.lower_program(&program, 0, &CompilationOptions::new(mesh.clone())).unwrap();
        assert_eq!(lowered.invocation().logical_open_outputs(), Some([true].as_slice()));
        let compiled = session.compile_program(&lowered).unwrap();
        assert_eq!(
            compiled.invocation().logical_output_shardings()[0].to_string(),
            "{mesh<['e'=1:explicit, 'a'=2:auto]>, [{'e'}]}",
        );
        let input =
            Array::from_host_buffer(&session, input_type, mesh, Some(replicated), values_to_bytes(&[1i32, 2, 3, 4]))
                .unwrap();
        let outputs = session.execute_using_arrays(&compiled, vec![input]).unwrap();
        assert_eq!(outputs[0].sharding(), &compiled.invocation().logical_output_shardings()[0]);
        assert_eq!(
            outputs[0].shards().iter().map(|shard| shard.shape().to_string()).collect::<Vec<_>>(),
            vec!["[4]", "[4]"],
        );
        assert_eq!(outputs[0].copy_to_host().unwrap().elements::<i32>().unwrap(), vec![2, 4, 6, 8]);
    }

    #[test]
    fn test_session_prepare_eager_dispatch() {
        let client = cpu_client(1);
        let local = Device::from_pjrt(&client.addressable_devices().unwrap()[0]).unwrap();
        let remote = Device::new(999, local.process_index() + 1);
        let session = session_with_remote_devices(client, [remote]);
        let local_mesh = DeviceMesh::new(LogicalMesh::single_device(), vec![local]).unwrap();
        let remote_mesh = DeviceMesh::new(LogicalMesh::single_device(), vec![remote]).unwrap();
        let scalar_type = ArrayType::scalar(DataType::F32);

        let first_array = f32_scalar(&session, &local_mesh, 2.0);
        let second_array = f32_scalar(&session, &local_mesh, 5.0);
        let first_retained = RetainedArray::new(&first_array).with_declared_type(scalar_type.clone());
        let second_retained = RetainedArray::new(&second_array).with_declared_type(scalar_type.clone());
        let first_constant = SessionConstant::from(first_retained.clone());
        let second_constant = SessionConstant::from(second_retained.clone());

        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(scalar_type.clone().into());
        let first = builder.add_constant(Constant::Session(first_retained));
        let second = builder.add_constant(Constant::Session(second_retained));
        let sum = builder.add_instruction(AddOperation::new(), Vec::new(), vec![input, first], None).unwrap()[0];
        let output = builder.add_instruction(AddOperation::new(), Vec::new(), vec![sum, second], None).unwrap()[0];
        let local_program: FlatProgram<Session> =
            builder.build(vec![output], vec![Placeholder], vec![Placeholder]).unwrap();

        // A local eager application compiles locally and maps each lowered session constant to its first application
        // slot, ignoring later duplicates.
        let (dispatch, slots) = session
            .prepare_eager_dispatch(
                &local_program,
                &CompilationOptions::new(local_mesh.clone()),
                &[second_constant.clone(), first_constant.clone(), second_constant.clone()],
            )
            .unwrap();
        let EagerDispatch::Local(compiled) = dispatch else {
            panic!("expected local eager dispatch");
        };
        assert_eq!(slots, vec![1, 0]);
        let outputs = session
            .execute_using_arrays(&compiled, vec![first_array, second_array, f32_scalar(&session, &local_mesh, 3.0)])
            .unwrap();
        assert_eq!(read_first_shard::<f32>(client, &outputs[0]), vec![10.0]);

        // Omitting a lowered session constant from the application's constant table reports a malformed program error.
        let expected_message = format!(
            "lowered session constant `{second_constant}` comes from no session constant of the eager application",
        );
        assert!(matches!(
            session.prepare_eager_dispatch(&local_program, &CompilationOptions::new(local_mesh), &[first_constant]),
            Err(Error::Core(core_error)) if matches!(
                core_error.as_ref(),
                CoreError::Program(ProgramError::MalformedProgram(message)) if *message == expected_message,
            ),
        ));

        // A pure static eager application on a remote singleton returns remote output metadata without compiling.
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(scalar_type.clone().into());
        let output = builder.add_instruction(NegOperation::new(), Vec::new(), vec![input], None).unwrap()[0];
        let remote_program: FlatProgram<Session> =
            builder.build(vec![output], vec![Placeholder], vec![Placeholder]).unwrap();
        let compilations_before = session.compilation_cache().statistics().compilations;
        let (dispatch, slots) = session
            .prepare_eager_dispatch(&remote_program, &CompilationOptions::new(remote_mesh.clone()), &[])
            .unwrap();
        let EagerDispatch::Remote(remote_outputs) = dispatch else {
            panic!("expected remote eager dispatch");
        };
        assert!(slots.is_empty());
        assert_eq!(session.compilation_cache().statistics().compilations, compilations_before);
        let remote_input =
            Array::from_addressable_buffers(&session, scalar_type.clone(), remote_mesh.clone(), None, Vec::new())
                .unwrap();
        let reconstructed = remote_outputs.reconstruct(&session, &[remote_input]).unwrap();
        assert_eq!(reconstructed.len(), 1);
        assert_eq!(reconstructed[0].r#type().as_ref(), &scalar_type);
        assert_eq!(reconstructed[0].mesh(), &remote_mesh);
        assert_eq!(reconstructed[0].addressable_shards().count(), 0);
    }

    #[test]
    fn test_session_uses_shardy_partitioner_follows_the_regions_that_are_lowered() {
        // A bounded intermediate inside the body of a named composite call selects the replica path without Shardy
        // where lowering emits that body, and not on a target whose backend implementation replaces the whole call
        // (`ryft.tests.xla_named_square` version 1 on CUDA), which never lowers the body. Before, such a body disabled
        // Shardy on every target, which then rejected a valid split boundary elsewhere in the program. The `shard_map`
        // check and the declaration of the module mesh read the same traversal (refer to `emitted_regions`).
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).with_lowering_rules(test_lowering_rules()).build().unwrap();
        let size_type = ArrayType::scalar(DataType::I64);
        let value_type = ArrayType::scalar(DataType::F32);
        let extent = DimensionVariable::new("extent", DimensionBounds::new(1, Some(5)).unwrap());
        let body = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let size = builder.add_input(size_type.clone().into());
            let value = builder.add_input(value_type.clone().into());
            let dimension = builder
                .add_instruction(DimensionFromScalarOperation::new(extent.into()), Vec::new(), vec![size], None)
                .unwrap()[0];
            let broadcast = builder
                .add_instruction(DynamicBroadcastOperation::new(Vec::new()), Vec::new(), vec![value, dimension], None)
                .unwrap()[0];
            let output = builder
                .add_instruction(ReduceOperation::new(vec![0], ReductionKind::Sum), Vec::new(), vec![broadcast], None)
                .unwrap()[0];
            Arc::new(builder.build(vec![output], vec![Placeholder, Placeholder], vec![Placeholder]).unwrap())
        };
        let key = CompositeKey::new("ryft.tests.xla_named_square".to_string(), 1);
        let named =
            NamedComposite::new(key, |types: &[Type]| Ok(vec![types[1].clone()]), |inputs| Ok(vec![inputs[1].clone()]));
        let rules = CustomRuleRegistration::new(CustomRuleDefinition::new("broadcasting").with_named_composite(named));
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let size = builder.add_input(size_type.into());
        let value = builder.add_input(value_type.into());
        let operation = Operation::Composite(CompositeOperation::new(rules.reference()));
        let regions = vec![builder.intern_callee(&body, None).unwrap()];
        let output = builder.add_instruction(operation, regions, vec![size, value], None).unwrap()[0];
        let program = builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder, Placeholder], vec![Placeholder])
            .unwrap();
        assert_eq!(session.uses_shardy_partitioner(&program, &mesh, true, &["cuda".to_string()]), Ok(true));
        assert_eq!(session.uses_shardy_partitioner(&program, &mesh, true, &["cpu".to_string()]), Ok(false));
        assert_eq!(
            session.uses_shardy_partitioner(&program, &mesh, true, &["cuda".to_string(), "cpu".to_string()]),
            Ok(false),
        );
    }

    #[test]
    fn test_session_uses_shardy_partitioner_validates_placements_in_lowered_regions() {
        // A named composite call whose body places its input on a device outside the mesh of the program is rejected
        // where lowering emits that body, and accepted on a target whose backend implementation replaces the whole
        // call (`ryft.tests.xla_named_square` version 1 on CUDA), which never lowers the body.
        let client = cpu_client(1);
        let session = Session::builder().client(client).with_lowering_rules(test_lowering_rules()).build().unwrap();
        let vector_type = ArrayType::new_static(DataType::F32, [4]);
        let mesh = DeviceMesh::new(LogicalMesh::single_device(), vec![Device::new(0, 0)]).unwrap();
        let elsewhere = Device::new(1, 0);
        let body = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let input = builder.add_input(vector_type.clone().into());
            let target = PlacementRequest::from(elsewhere);
            let output =
                builder.add_instruction(PlaceOperation::new(target, None), Vec::new(), vec![input], None).unwrap()[0];
            Arc::new(builder.build(vec![output], vec![Placeholder], vec![Placeholder]).unwrap())
        };
        let key = CompositeKey::new("ryft.tests.xla_named_square".to_string(), 1);
        let named = NamedComposite::new(key, |types: &[Type]| Ok(types.to_vec()), |inputs| Ok(vec![inputs[0].clone()]));
        let rules = CustomRuleRegistration::new(CustomRuleDefinition::new("placing").with_named_composite(named));
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(vector_type.into());
        let operation = Operation::Composite(CompositeOperation::new(rules.reference()));
        let regions = vec![builder.intern_callee(&body, None).unwrap()];
        let output = builder.add_instruction(operation, regions, vec![input], None).unwrap()[0];
        let program = builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder]);
        let program = program.unwrap();
        let validate = |platforms: &[&str]| {
            let platforms = platforms.iter().map(|platform| (*platform).to_string()).collect::<Vec<_>>();
            session.uses_shardy_partitioner(&program, &mesh, true, &platforms)
        };
        let rejected = Err(Error::Compilation(CompilationError::PlacementDeviceMismatch {
            device: elsewhere,
            program_mesh: mesh.clone(),
        }));
        assert_eq!(validate(&["cuda"]), Ok(true));
        assert_eq!(validate(&["cpu"]), rejected);
        assert_eq!(validate(&["cuda", "cpu"]), rejected);
    }

    #[test]
    fn test_session_uses_shardy_partitioner_rejects_device_targets_outside_the_program_mesh() {
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let devices = session.addressable_devices().unwrap();
        let input_type = ArrayType::new_static(DataType::F32, [2]);
        let place_error = |device: Device, mesh: &DeviceMesh| {
            compile::<ArrayType, ArrayType, _>(
                |input: ArrayCompilationTracer| session.place(input, PlacementOptions::to(device)).unwrap(),
                input_type.clone(),
                &session,
                CompilationOptions::new(mesh.clone()),
            )
            .err()
            .unwrap()
        };

        // A device that is not the device of the mesh of the function is rejected.
        let mesh = DeviceMesh::new(
            LogicalMesh::new(vec![MeshAxis::new("x", 1, MeshAxisType::Explicit).unwrap()]).unwrap(),
            vec![devices[0]],
        )
        .unwrap();
        let error = place_error(devices[1], &mesh);
        assert!(matches!(
            &error,
            Error::Compilation(CompilationError::PlacementDeviceMismatch { device, program_mesh })
                if device == &devices[1] && program_mesh == &mesh,
        ));
        assert_eq!(
            error.to_string(),
            format!(
                "cannot `place` a value on the device {} inside a program compiled for the devices [{}] of mesh \
                 `{}`",
                devices[1].id(),
                devices[0].id(),
                mesh.logical_mesh(),
            ),
        );

        // So is a device of a mesh with more than one device, because the value is not placed on that device alone.
        let mesh = two_device_mesh(client, MeshAxisType::Explicit);
        let error = place_error(devices[0], &mesh);
        assert!(matches!(
            &error,
            Error::Compilation(CompilationError::PlacementDeviceMismatch { device, program_mesh })
                if device == &devices[0] && program_mesh == &mesh,
        ));
        assert_eq!(
            error.to_string(),
            format!(
                "cannot `place` a value on the device {} inside a program compiled for the devices [{}, {}] of \
                 mesh `{}`",
                devices[0].id(),
                devices[0].id(),
                devices[1].id(),
                mesh.logical_mesh(),
            ),
        );

        // Only targets are validated, so the same device as the source of a value without a tracked sharding compiles
        // on a mesh of two devices, with or without a target, and the function returns its input on that mesh.
        let mesh = two_device_mesh(client, MeshAxisType::Auto);
        let input =
            Array::from_host_buffer(&session, input_type.clone(), mesh.clone(), None, values_to_bytes(&[1.0f32, 2.0]))
                .unwrap();
        let cases = [
            (
                Some(PlacementRequest::from(Memory::Device)),
                indoc! {"
                    lambda %0:f32[2] .
                    let %1:f32[2] = place [source=device(0), target=in_place(memory=Device)] %0
                    in (%1)"
                },
            ),
            (
                None,
                indoc! {"
                    lambda %0:f32[2] .
                    let %1:f32[2] = place [source=device(0)] %0
                    in (%1)"
                },
            ),
        ];
        for (target, rendering) in cases {
            let source = Some(PlacementRequest::from(devices[0]));
            let options = PlacementOptions::<PlacementRequest>::new(target, source, None, None);
            let compiled = compile::<ArrayType, ArrayType, _>(
                |input: ArrayCompilationTracer| session.place(input, options.clone()).unwrap(),
                input_type.clone(),
                &session,
                CompilationOptions::new(mesh.clone()),
            )
            .unwrap();
            assert_eq!(compiled.source_program().program().to_string(), rendering);
            let output = compiled.executable().execute(&session, input.clone()).unwrap();
            assert_eq!(output.mesh(), &mesh);
            assert!(output.is_committed());
            assert_eq!(output.copy_to_host().unwrap().elements::<f32>().unwrap(), vec![1.0, 2.0]);
        }
    }

    #[test]
    fn test_session_uses_shardy_partitioner_skips_the_bodies_of_scans_without_iterations() {
        // A scan whose body places each slice on a device outside the mesh of the program is rejected when its length
        // admits an iteration, and accepted on every target when its length is zero, because lowering then emits
        // nothing of its body (refer to `omits_regions`).
        let client = cpu_client(1);
        let session = Session::builder().client(client).build().unwrap();
        let mesh = DeviceMesh::new(LogicalMesh::single_device(), vec![Device::new(0, 0)]).unwrap();
        let elsewhere = Device::new(1, 0);
        let program = |length: usize| {
            let mut body = ProgramBuilder::<Constant, Operation>::new();
            body.add_input(ArrayType::scalar(DataType::I64).into());
            let slice = body.add_input(ArrayType::new_static(DataType::F32, [4]).into());
            let target = PlacementRequest::from(elsewhere);
            let placed =
                body.add_instruction(PlaceOperation::new(target, None), Vec::new(), vec![slice], None).unwrap()[0];
            let body: FlatProgram<Session> = body.build(vec![placed], vec![Placeholder; 2], vec![Placeholder]).unwrap();
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let body = builder.import_program(body);
            let stack = builder.add_input(ArrayType::new_static(DataType::F32, [length, 4]).into());
            let scan = ScanOperation::<Type>::new(0, length);
            let output = builder.add_instruction(scan, vec![body], vec![stack], None).unwrap()[0];
            builder
                .build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])
                .unwrap()
        };
        let platforms = ["cpu".to_string()];
        let validate = |length| session.uses_shardy_partitioner(&program(length), &mesh, true, &platforms);
        let rejected = Err(Error::Compilation(CompilationError::PlacementDeviceMismatch {
            device: elsewhere,
            program_mesh: mesh.clone(),
        }));
        assert_eq!(validate(0), Ok(true));
        assert_eq!(validate(1), rejected);
    }

    #[test]
    fn test_session_uses_shardy_partitioner_admits_sources_off_the_program_mesh() {
        // A source states where the caller expects the input to live, and the forward program moves nothing to it, so
        // a source on devices outside the mesh of the program, of an ordinary value or of one that varies along a
        // manual axis, and a split source of a bounded dynamic program are admitted. Before, all three were rejected
        // because transposition would return the cotangent to them.
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let manual = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let explicit = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let program = |sharding: Sharding, source_devices: Vec<Device>, dynamic: bool| {
            let shape = if dynamic {
                let extent = DimensionVariable::new("extent", DimensionBounds::new(1, Some(4)).unwrap());
                Shape::new(vec![Dimension::Dynamic(extent)])
            } else {
                Shape::new(vec![Dimension::Static(4)])
            };
            let input_type = ArrayType::new(DataType::F32, shape).with_sharding(sharding.clone()).unwrap();
            let source_mesh = DeviceMesh::new(sharding.mesh().clone(), source_devices).unwrap();
            let source = Placement::new(source_mesh, sharding).unwrap();
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let input = builder.add_input(input_type.into());
            let operation = PlaceOperation::new(None, source);
            let output = builder.add_instruction(operation, Vec::new(), vec![input], None).unwrap()[0];
            builder
                .build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])
                .unwrap()
        };
        let (first, second) = (vec![Device::new(0, 0), Device::new(1, 0)], vec![Device::new(2, 0), Device::new(3, 0)]);
        let replicated = Sharding::replicated(manual.clone(), 1);
        let varying = replicated.clone().with_varying_manual_axes(["x"]).unwrap();
        let split = Sharding::new(explicit.clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let platforms = ["cpu".to_string()];
        for (sharding, source_devices, logical_mesh, dynamic) in [
            (replicated, second.clone(), manual.clone(), false),
            (varying, second, manual, false),
            (split, first.clone(), explicit.clone(), true),
        ] {
            let mesh = DeviceMesh::new(logical_mesh, first.clone()).unwrap();
            let program = program(sharding, source_devices, dynamic);
            assert_eq!(session.uses_shardy_partitioner(&program, &mesh, true, &platforms), Ok(!dynamic));
        }
    }

    #[test]
    fn test_session_uses_shardy_partitioner_ignores_inferred_sources() {
        // Linearizing a placement of an array on the first device infers that device as the source to which
        // transposition returns the cotangent, which constrains nothing forward, so the pushforward compiles and runs
        // on the second device, where its tangent lives, with and without a target there. Before, both were rejected
        // there. A source that the caller gives constrains the forward program no more (refer to
        // `test_session_uses_shardy_partitioner_admits_sources_off_the_program_mesh`).
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let devices = client.addressable_devices().unwrap();
        let devices = devices.iter().map(|device| Device::from_pjrt(device).unwrap()).collect::<Vec<_>>();
        let second = DeviceMesh::new(LogicalMesh::single_device(), vec![devices[1]]).unwrap();
        let r#type = ArrayType::new_static(DataType::F32, [2]);
        let upload = |values: &[f32]| {
            Array::from_host_buffer(&session, r#type.clone(), None, None, values_to_bytes(values)).unwrap()
        };
        let primal = upload(&[1.0, 2.0]);
        let tangent = upload(&[3.0, 4.0]).place(&devices[1], None).unwrap();
        let platforms = ["cpu".to_string()];
        for target in [None, Some(PlacementRequest::from(devices[1]))] {
            let (_, pushforward) = session
                .differentiate_at(Value::Array(primal.clone()))
                .linearize(|input| {
                    let input = ValueProjection::<ArrayType>::into_projected(input)?;
                    Ok(input.place(&target, None)?.into_value())
                })
                .unwrap();
            let program = pushforward.program();
            assert_eq!(session.uses_shardy_partitioner(program, &second, true, &platforms), Ok(true));
            let lowered = session.lower_program(program, 0, &CompilationOptions::new(second.clone())).unwrap();
            let compiled = session.compile_program(&lowered).unwrap();
            let outputs = session.execute(&compiled, vec![Value::Array(tangent.clone())]).unwrap();
            let [Value::Array(output)] = outputs.as_slice() else {
                panic!("expected one array output");
            };
            let values = output.copy_to_host().unwrap().elements::<f32>().unwrap();
            assert_eq!((output.mesh().devices().to_vec(), values), (vec![devices[1]], vec![3.0, 4.0]));
        }
    }

    #[test]
    fn test_session_compilation_domain_lower_compile_execute() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap().with_device_mesh(mesh.clone());

        let input_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(4)]))
            .with_sharding(Sharding::replicated(mesh.logical_mesh().clone(), 1))
            .unwrap();
        let options = CompilationOptions::new(mesh.clone());
        let staged = stage::<ArrayType, ArrayType, _>(|x| x.sin().unwrap(), input_type.clone(), options)
            .unwrap()
            .into_inner();
        let compiled: CoreCompiledFunction<Session, Type, Type> =
            staged.lower(&session).unwrap().compile(&session).unwrap();

        // Round-trip a small input through the `CompilationDomain` pipeline.
        let values = [0.0f32, 0.5, 1.0, 1.5];
        let source = Array::from_host_buffer(
            &session,
            input_type.clone(),
            mesh.clone(),
            None,
            values_to_bytes::<f32>(&values).as_slice(),
        )
        .unwrap();
        let array = compiled.executable().execute(&session, Value::Array(source)).unwrap();
        let Value::Array(array) = array else {
            panic!("array-only compiled function returned a first-class dimension");
        };
        array.block_until_ready().unwrap();

        let observed = read_first_shard::<f32>(client, &array);
        for (actual, &input) in observed.iter().zip(values.iter()) {
            assert!((actual - input.sin()).abs() < 1e-5, "got {actual}, expected ~{}", input.sin());
        }

        // Equivalent lowerings share the entry populated by the first compilation, independent of source location.
        let program_count_before = session.cached_program_count();
        for _ in 0..3 {
            let staged = stage::<ArrayType, ArrayType, _>(
                |x| x.sin().unwrap(),
                input_type.clone(),
                CompilationOptions::new(mesh.clone()),
            )
            .unwrap()
            .into_inner();
            let _: CoreCompiledFunction<Session, Type, Type> =
                staged.lower(&session).unwrap().compile(&session).unwrap();
        }
        assert_eq!(
            session.cached_program_count(),
            program_count_before,
            "equivalent repeat compilations should reuse the existing cache entry",
        );
    }

    #[test]
    fn test_session_compile_with_profile_guided_optimization() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let policy = ProfileGuidedOptimizationOptions::new(1, 2).unwrap();
        let session = Session::builder()
            .client(client)
            .profile_guided_optimization(ProfileGuidedOptimizationOptions::new(3, 4).unwrap())
            .without_profile_guided_client_validation()
            .build()
            .unwrap();
        let lower = |session: &Session, options: CompilationOptions| {
            stage::<ArrayType, ArrayType, _>(|x| x.sin().unwrap(), replicated_vector_type(&mesh, 2), options)
                .unwrap()
                .into_inner()
                .lower(session)
                .unwrap()
                .lowered_program()
                .clone()
        };

        // A lowering carries the policy of its options, and compiling it returns a program with its own lifecycle
        // over the executable of the compilation cache, which keeps the plain program.
        let guided_options = CompilationOptions::new(mesh.clone()).with_profile_guided_optimization(policy);
        let lowered = lower(&session, guided_options.clone());
        assert_eq!(lowered.profile_guided_optimization(), Some(policy));
        let (compiled, _) = CompilationDomain::compile(&session, &lowered).unwrap();
        let cached = session.compilation_cache().compile(&session, &lowered).unwrap();
        assert!(cached.profile_guidance().is_none());
        assert_eq!(compiled.profile_guidance().map(ProfileGuidedProgram::options), Some(policy));
        assert!(std::ptr::eq(compiled.executable(), cached.executable()));

        // Only the options of a function supply a policy, so the policy of the session alone starts no lifecycle.
        let lowered = lower(&session, CompilationOptions::new(mesh.clone()));
        assert_eq!(lowered.profile_guided_optimization(), None);
        let (compiled, _) = CompilationDomain::compile(&session, &lowered).unwrap();
        assert!(compiled.profile_guidance().is_none());

        // A lowering that already carries a profile keeps the program that was compiled with that profile.
        let profile = FeedbackDirectedProfile::new(vec![1, 2, 3]);
        let lowered = lower(&session, guided_options.clone().with_feedback_directed_profile(profile));
        assert_eq!(lowered.profile_guided_optimization(), Some(policy));
        let (compiled, _) = CompilationDomain::compile(&session, &lowered).unwrap();
        assert!(compiled.profile_guidance().is_none());

        // A program that binds external references also receives a profile-guided optimization lifecycle.
        let program = external_reference_read_program(replicated_vector_type(&mesh, 2));
        let lowered = session
            .lower_program(&program, 0, &CompilationOptions::new(mesh.clone()))
            .unwrap()
            .with_profile_guided_optimization(Some(policy));
        let (compiled, _) = CompilationDomain::compile(&session, &lowered).unwrap();
        assert_eq!(compiled.profile_guidance().map(ProfileGuidedProgram::options), Some(policy));

        // A session without a policy has not validated its client, so compiling validates it.
        let session = Session::builder().client(client).build().unwrap();
        let lowered = lower(&session, guided_options);
        assert!(matches!(
            CompilationDomain::compile(&session, &lowered),
            Err(Error::Compilation(CompilationError::InvalidOptions { reason }))
                if reason == "profile-guided optimization requires a CUDA or ROCm PJRT platform, but found `cpu`",
        ));
    }

    #[test]
    fn test_session_execute_follows_profile_guidance() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let policy = ProfileGuidedOptimizationOptions::new(1, 2).unwrap();
        let session = Session::builder()
            .client(client)
            .profile_guided_optimization(policy)
            .without_profile_guided_client_validation()
            .build()
            .unwrap();
        let lowered = stage::<ArrayType, ArrayType, _>(
            |x| x.sin().unwrap(),
            replicated_vector_type(&mesh, 2),
            CompilationOptions::new(mesh.clone()).with_profile_guided_optimization(policy),
        )
        .unwrap()
        .into_inner()
        .lower(&session)
        .unwrap()
        .lowered_program()
        .clone();
        let compiled = session.compilation_cache().compile(&session, &lowered).unwrap();
        let (dispatched, _) = CompilationDomain::compile(&session, &lowered).unwrap();
        let guidance = dispatched.profile_guidance().unwrap();
        let execute = |program: &CompiledProgram| {
            let outputs =
                session.execute(program, vec![Value::Array(f32_vector(&session, &mesh, &[0.5, 1.0]))]).unwrap();
            let [Value::Array(output)] = outputs.as_slice() else { panic!("expected one array output") };
            let output = output.copy_to_host().unwrap().elements::<f32>().unwrap();
            assert!((output[0] - 0.5f32.sin()).abs() < 1e-5 && (output[1] - 1.0f32.sin()).abs() < 1e-5);
        };

        // Only executions of the handle that carries the lifecycle go through it. Call 0 warms up the baseline, and
        // Call 1 attempts profiling (which fails on CPU).
        execute(&dispatched);
        execute(&dispatched);
        execute(&compiled);
        let statistics = guidance.statistics();
        assert_eq!((statistics.executions(), statistics.baseline_executions()), (2, 2));
        assert_eq!(statistics.warmup_executions(), 1);
        assert_eq!((statistics.profile_attempts(), statistics.profiling_failures()), (1, 1));
    }

    #[test]
    fn test_session_execute_async_follows_profile_guidance() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let policy = ProfileGuidedOptimizationOptions::new(1, 2).unwrap();
        let session = Session::builder()
            .client(client)
            .profile_guided_optimization(policy)
            .without_profile_guided_client_validation()
            .build()
            .unwrap();
        let lowered = stage::<ArrayType, ArrayType, _>(
            |x| x.clone() + x,
            replicated_scalar_type(&mesh, DataType::F32),
            CompilationOptions::new(mesh.clone()).with_profile_guided_optimization(policy),
        )
        .unwrap()
        .into_inner()
        .lower(&session)
        .unwrap()
        .lowered_program()
        .clone();
        let compiled = session.compilation_cache().compile(&session, &lowered).unwrap();
        let (dispatched, _) = CompilationDomain::compile(&session, &lowered).unwrap();
        let guidance = dispatched.profile_guidance().unwrap();
        let execute_async = |program: &CompiledProgram| {
            let outputs = session
                .execute_async(program, vec![Value::Array(f32_scalar(&session, &mesh, 3.0))])
                .r#await()
                .unwrap();
            let [Value::Array(output)] = outputs.as_slice() else { panic!("expected one array output") };
            assert_eq!(output.copy_to_host_bytes().unwrap(), 6.0f32.to_ne_bytes());
        };

        // Only executions of the handle that carries the lifecycle go through it. An asynchronous call claims neither
        // a warmup nor a profiling attempt.
        execute_async(&dispatched);
        execute_async(&compiled);
        let statistics = guidance.statistics();
        assert_eq!((statistics.executions(), statistics.baseline_executions()), (1, 1));
        assert_eq!(statistics.warmup_executions(), 0);
        assert_eq!(statistics.profile_attempts(), 0);
    }

    #[test]
    fn test_session_execute_uses_invoking_session_for_profile_guided_programs() -> Result<(), Error> {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let policy = ProfileGuidedOptimizationOptions::new(1, 1)?;
        let compiler_prints = PrintCapture::new();
        let compiler = Session::builder()
            .client(client)
            .print_sink(compiler_prints.clone())
            .profile_guided_optimization(policy)
            .without_profile_guided_client_validation()
            .build()?;
        let executable = compile::<ArrayType, ArrayType, _>(
            |input| input.print("input").unwrap(),
            replicated_scalar_type(&mesh, DataType::F32),
            &compiler,
            CompilationOptions::new(mesh.clone()).with_profile_guided_optimization(policy),
        )?
        .into_executable();
        let guidance = executable.compiled_program().profile_guidance().unwrap();

        // The input belongs to the executable's client. Only the invoking session belongs to another client.
        let foreign = Session::builder().client(other_cpu_client(1)).build()?;
        let input = f32_scalar(&compiler, &mesh, 1.5);
        assert_eq!(
            executable.execute(&foreign, input.clone()),
            Err(Error::from(ExecutionError::ExecutableClientMismatch)),
        );
        {
            let _callback = EffectCallbackGuard::enter();
            assert_eq!(executable.execute(&compiler, input.clone()), Err(Error::from(SessionError::ReentrantDispatch)));
        }
        assert_eq!(guidance.statistics().executions(), 0);

        // The first call falls back when CPU profiling fails. The second runs the baseline after the attempt budget
        // is exhausted. Both must publish their effects to the caller's scope and use its print sink.
        let (caller, caller_prints) = session_with_print_capture(client)?;
        executable.execute(&caller, input)?;
        executable.execute(&caller, f32_scalar(&caller, &mesh, 2.5))?;
        caller.effects_barrier()?;
        assert_eq!(caller_prints.take_lines(), vec!["input: 1.5", "input: 2.5"]);
        assert_eq!(compiler_prints.take_lines(), Vec::<String>::new());
        let statistics = guidance.statistics();
        assert_eq!(
            (statistics.executions(), statistics.baseline_executions(), statistics.profile_attempts()),
            (2, 2, 1),
        );
        Ok(())
    }

    #[test]
    fn test_session_reuse_cached_program_rebinds_output_device_assignment() {
        let session = Session::builder().client(cpu_client(2)).build().unwrap();
        let fixture = OutputAssignmentFixture::new(&session);
        let explicit = fixture.stage(true).into_inner().lower(fixture.shared()).unwrap();
        let relative = fixture.stage(false).into_inner().lower(fixture.local()).unwrap();
        assert_eq!(explicit.lowered_program().stable_hlo(), relative.lowered_program().stable_hlo());

        // Both lowerings share one compiled executable in the cache while retaining their own output assignments.
        let cache = session.compilation_cache();
        let explicit = cache.compile(fixture.shared(), explicit.lowered_program()).unwrap();
        let relative = cache.compile(fixture.local(), relative.lowered_program()).unwrap();
        assert!(!Arc::ptr_eq(&explicit, &relative));
        assert!(std::ptr::eq(explicit.executable(), relative.executable()));
        fixture.execute(fixture.local(), &explicit, false);
        fixture.execute(fixture.local(), &relative, true);
        assert_eq!(cache.statistics().compilations, 1);
        assert_eq!(cache.program_count(), 1);
    }

    #[test]
    fn test_session_reuse_cached_program_rejects_foreign_invocation_contracts() {
        // Exchange on the follower side that answers every key with one fixed artifact. This is the reachable
        // stand-in for a colliding or corrupted persistent entry, because the disk tier keys entries by the digest of
        // the canonical key bytes and re-validates that digest inside the stored envelope, so a planted disk entry
        // can only ever be rejected as corrupt, never resolved as a foreign executable.
        struct CollidingArtifactExchange {
            /// Serialized executable handed back for every requested key.
            artifact: Vec<u8>,
        }

        impl CompilationArtifactExchange for CollidingArtifactExchange {
            fn process_index(&self) -> usize {
                1
            }

            fn process_count(&self) -> usize {
                2
            }

            fn publish(&self, key: &[u8], artifact: &[u8]) -> Result<(), CompilationArtifactExchangeError> {
                let _ = (key, artifact);
                Ok(())
            }

            fn receive(
                &self,
                key: &[u8],
                timeout: Duration,
            ) -> Result<Option<Vec<u8>>, CompilationArtifactExchangeError> {
                let _ = (key, timeout);
                Ok(Some(self.artifact.clone()))
            }
        }

        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let input_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(4)]))
            .with_sharding(Sharding::replicated(mesh.logical_mesh().clone(), 1))
            .unwrap();

        // The foreign executable keeps the requesting lowering's boundary types so that it loads and passes every
        // output type check in the core crate, and differs only in the donation contract the runtime call path trusts.
        let producer = Session::builder().client(client).build().unwrap();
        let staged = stage::<ArrayType, ArrayType, _>(
            |x| x.sin().unwrap(),
            input_type.clone(),
            CompilationOptions::new(mesh.clone()).with_donation_flags(true),
        )
        .unwrap()
        .into_inner();
        let foreign: CoreCompiledFunction<Session, Type, Type> =
            staged.lower(&producer).unwrap().compile(&producer).unwrap();
        let artifact = producer.serialize_program(foreign.program()).unwrap().unwrap();

        let consumer = |policy| {
            let exchange: Arc<dyn CompilationArtifactExchange> =
                Arc::new(CollidingArtifactExchange { artifact: artifact.clone() });
            Session::builder()
                .client(client)
                .compilation_cache(CompilationCache::new().with_artifact_exchange(exchange, policy))
                .build()
                .unwrap()
        };
        let staged = stage::<ArrayType, ArrayType, _>(|x| x.sin().unwrap(), input_type, CompilationOptions::new(mesh))
            .unwrap()
            .into_inner();

        // The received executable loads cleanly and reports matching boundary types, so only the validation against
        // the requesting lowering catches the foreign invocation contract. The executable is then an incompatible
        // miss, so a follower that may fall back compiles its own executable.
        let fallback_consumer =
            consumer(CompilationArtifactExchangePolicy::PreferSharing { timeout: Duration::from_secs(5) });
        let lowered = staged.lower(&fallback_consumer).unwrap();
        let compiled = lowered.compile(&fallback_consumer).unwrap();
        let compiled_program = Arc::new(compiled.program().clone());
        let reused = fallback_consumer
            .reuse_cached_program(lowered.lowered_program(), Arc::clone(&compiled_program))
            .unwrap();
        assert!(Arc::ptr_eq(&reused, &compiled_program));
        let statistics = fallback_consumer.compilation_cache().statistics();
        assert_eq!(statistics.exchange_hits, 0);
        assert_eq!(statistics.exchange_fallbacks, 1);
        assert_eq!(statistics.compilations, 1);

        // A follower that requires sharing fails instead.
        let required_consumer =
            consumer(CompilationArtifactExchangePolicy::RequireSharing { timeout: Duration::from_secs(5) });
        assert!(matches!(
            staged.lower(&required_consumer).unwrap().compile(&required_consumer),
            Err(Error::Core(core_error)) if matches!(
                core_error.as_ref(),
                CoreError::Program(error)
                    if error.to_string() == "compilation artifact exchange requirement was not satisfied: received \
                        compilation artifact is incompatible: incompatible XLA executable: cached executable has \
                        incompatible donation flags",
            ),
        ));
        assert_eq!(required_consumer.compilation_cache().statistics().compilations, 0);
    }

    #[test]
    fn test_session_reuse_cached_program_rejects_foreign_output_shardings() {
        let client = cpu_client(4);
        let session = Session::builder().client(client).build().unwrap();
        let logical_mesh = LogicalMesh::new(vec![
            MeshAxis::new("x", 2, MeshAxisType::Auto).unwrap(),
            MeshAxis::new("y", 2, MeshAxisType::Auto).unwrap(),
        ])
        .unwrap();
        let devices = client.addressable_devices().unwrap();
        let devices = devices.iter().map(|device| Device::from_pjrt(device).unwrap()).collect();
        let mesh = DeviceMesh::new(logical_mesh.clone(), devices).unwrap();
        let replicated = Sharding::replicated(logical_mesh.clone(), 1);
        let along_x = Sharding::new(logical_mesh.clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let along_y = Sharding::new(logical_mesh, vec![ShardingDimension::sharded(["y"])]).unwrap();
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(ArrayType::new_static(DataType::F32, [4]).into());
        let output = builder.add_instruction(AddOperation::new(), Vec::new(), vec![input, input], None).unwrap()[0];
        let program: FlatProgram<Session> = builder.build(vec![output], vec![Placeholder], vec![Placeholder]).unwrap();
        let lower = |options: CompilationOptions| session.lower_program(&program, 0, &options).unwrap();

        // Output types do not record placements along auto axes, so executables that place an output along `x` and
        // along `y`, which have the same size, return buffers of the same shapes and differ only in the placements
        // that their invocation contracts record for that output.
        let options = CompilationOptions::new(mesh.clone()).with_input_shardings(vec![replicated.clone()]);
        let along_x_lowered = lower(options.clone().with_output_shardings(vec![along_x.clone()]));
        let along_y_lowered = lower(options.with_output_shardings(vec![along_y]));
        let along_x_compiled = Arc::new(session.compile_program(&along_x_lowered).unwrap());
        let reused = session.reuse_cached_program(&along_x_lowered, Arc::clone(&along_x_compiled)).unwrap();
        assert!(Arc::ptr_eq(&reused, &along_x_compiled));
        assert!(matches!(
            session.reuse_cached_program(&along_y_lowered, along_x_compiled),
            Err(Error::Compilation(CompilationError::IncompatibleExecutable { reason }))
                if reason == "cached executable has incompatible output shardings",
        ));

        // The compiler chooses the placement of an open output, so its placement in the executable may differ from
        // the one that the lowering declares.
        let open_lowered = lower(CompilationOptions::new(mesh).with_input_shardings(vec![along_x.clone()]));
        assert_eq!(open_lowered.invocation().logical_open_outputs(), Some([true].as_slice()));
        assert_eq!(open_lowered.invocation().logical_output_shardings(), &[replicated]);
        let open_compiled = Arc::new(session.compile_program(&open_lowered).unwrap());
        assert_eq!(open_compiled.invocation().logical_output_shardings(), &[along_x]);
        let reused = session.reuse_cached_program(&open_lowered, Arc::clone(&open_compiled)).unwrap();
        assert!(Arc::ptr_eq(&reused, &open_compiled));
    }

    #[test]
    fn test_session_artifact_exchange_leader() {
        let client = cpu_client(1);
        let local = Device::from_pjrt(&client.addressable_devices().unwrap()[0]).unwrap();
        assert_eq!(local.process_index(), 0);
        let remote_process_two = Device::new(local.id() + 20, 2);
        let remote_process_one = Device::new(local.id() + 10, 1);
        let session = session_with_remote_devices(client, [remote_process_two, remote_process_one]);

        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(ArrayType::scalar(DataType::F32).into());
        let program: FlatProgram<Session> = builder.build(vec![input], vec![Placeholder], vec![Placeholder]).unwrap();

        // A mesh spanning processes `[2, 1]` elects the lowest participating process index (`1`).
        let logical_mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Auto).unwrap()]).unwrap();
        let remote_mesh = DeviceMesh::new(logical_mesh.clone(), vec![remote_process_two, remote_process_one]).unwrap();
        let remote_lowered = session
            .lower_program_invocation(&program, 0, &CompilationOptions::new(remote_mesh), None, false)
            .unwrap();
        assert_eq!(session.artifact_exchange_leader(&remote_lowered), 1);

        // A mesh that includes a device on process `0` elects process `0`, regardless of device order.
        let mixed_mesh = DeviceMesh::new(logical_mesh, vec![remote_process_two, local]).unwrap();
        let mixed_lowered = session
            .lower_program_invocation(&program, 0, &CompilationOptions::new(mixed_mesh), None, false)
            .unwrap();
        assert_eq!(session.artifact_exchange_leader(&mixed_lowered), 0);
    }

    #[test]
    fn test_disable_sharded_auto_tuning_for_multi_process_gpu() {
        let resolve = |mut options: PjrtCompilationOptions, platform, multi_process| {
            disable_sharded_auto_tuning_for_multi_process_gpu(&mut options, platform, multi_process);
            options
        };
        let with_sharded_auto_tuning = |enabled| {
            let mut options = PjrtCompilationOptions::default();
            options.environment_option_overrides.insert(
                SHARDED_AUTO_TUNING_OPTION.to_string(),
                OptionOverride { value: Some(OptionValue::BoolField(enabled)) },
            );
            options
        };
        let default = PjrtCompilationOptions::default();

        // Multi-process compilations on CUDA or ROCm turn sharded auto-tuning off by default.
        assert_eq!(resolve(default.clone(), "cuda", true), with_sharded_auto_tuning(false));
        assert_eq!(resolve(default.clone(), "ROCm", true), with_sharded_auto_tuning(false));

        // Single-process compilations and non-GPU platforms keep their options.
        assert_eq!(resolve(default.clone(), "cuda", false), default);
        assert_eq!(resolve(default.clone(), "ROCm", false), default);
        assert_eq!(resolve(default.clone(), "cpu", true), default);

        // A value that the caller set wins.
        assert_eq!(resolve(with_sharded_auto_tuning(true), "cuda", true), with_sharded_auto_tuning(true));
    }

    #[test]
    fn test_session_resolve_multi_process_gpu_options() {
        // Lowering for a CPU session that spans processes leaves the options of its programs unchanged.
        struct UnusedExchange;

        impl CompilationArtifactExchange for UnusedExchange {
            fn process_index(&self) -> usize {
                0
            }

            fn process_count(&self) -> usize {
                2
            }

            fn publish(&self, _: &[u8], _: &[u8]) -> Result<(), CompilationArtifactExchangeError> {
                Ok(())
            }

            fn receive(&self, _: &[u8], _: Duration) -> Result<Option<Vec<u8>>, CompilationArtifactExchangeError> {
                Ok(None)
            }
        }

        let policy = CompilationArtifactExchangePolicy::RequireSharing { timeout: Duration::from_secs(1) };
        let client = cpu_client(1);
        let mesh = DeviceMesh::new(
            LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Auto).unwrap()]).unwrap(),
            vec![Device::new(0, 0), Device::new(1, 1)],
        )
        .unwrap();
        let session = Session::builder()
            .client(client)
            .compilation_cache(CompilationCache::new().with_artifact_exchange(Arc::new(UnusedExchange), policy))
            .build()
            .unwrap();
        let mut options = PjrtCompilationOptions::default();
        session.resolve_multi_process_gpu_options(&mesh, &mut options);
        assert_eq!(options, PjrtCompilationOptions::default());
    }

    #[test]
    fn test_with_input_shardings() {
        let logical_mesh = LogicalMesh::new(vec![
            MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap(),
            MeshAxis::new("a", 2, MeshAxisType::Auto).unwrap(),
        ])
        .unwrap();
        let sharded = Sharding::new(logical_mesh.clone(), vec![ShardingDimension::sharded(["x", "a"])]).unwrap();
        let replicated = Sharding::replicated(logical_mesh, 1);
        let vector_type = ArrayType::new_static(DataType::F32, [4]);
        let pair = (Type::Array(vector_type.clone()), Type::Array(vector_type.clone()));

        // Passing `None` leaves the input structure untouched, including reference inputs.
        assert_eq!(with_input_shardings(pair.clone(), None), Ok(pair.clone()));
        let reference = Type::Reference(ReferenceType::new(vector_type.clone()));
        assert_eq!(with_input_shardings(reference.clone(), None), Ok(reference.clone()));

        // Applying overrides strips auto mesh axes from the declared types while preserving parameter structure.
        let shardings = [sharded.clone(), replicated.clone()];
        assert_eq!(
            with_input_shardings(pair.clone(), Some(&shardings)),
            Ok((
                Type::Array(vector_type.clone().with_sharding(sharded.without_auto_axes()).unwrap()),
                Type::Array(vector_type.clone().with_sharding(replicated.without_auto_axes()).unwrap()),
            )),
        );

        // Reference inputs are rejected before count mismatches are checked.
        assert_eq!(
            with_input_shardings(reference, Some(&[])),
            Err(Error::Compilation(CompilationError::UnsupportedReferenceAbi {
                reason: "external reference inputs do not support explicit input shardings".to_string(),
            })),
        );

        // Mismatched override counts and non-array leaves are rejected.
        assert_eq!(
            with_input_shardings(pair, Some(std::slice::from_ref(&replicated))),
            Err(Error::Compilation(CompilationError::ShardingCountMismatch {
                side: BoundarySide::Input,
                expected: 2,
                actual: 1,
            })),
        );
        let dimension = Type::Dimension(DimensionType::new("extent", DimensionBounds::new(1, Some(4)).unwrap()));
        assert_eq!(
            with_input_shardings(dimension.clone(), Some(std::slice::from_ref(&replicated))),
            Err(Error::from(ProgramError::from(TypeError::invalid(format!(
                "cannot apply an array sharding to type `{dimension}`",
            ))))),
        );
    }

    #[test]
    fn test_apply_shardings() {
        let logical_mesh = LogicalMesh::new(vec![
            MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap(),
            MeshAxis::new("a", 2, MeshAxisType::Auto).unwrap(),
        ])
        .unwrap();
        let sharded = Sharding::new(logical_mesh, vec![ShardingDimension::sharded(["x", "a"])]).unwrap();
        let vector_type = ArrayType::new_static(DataType::F32, [4]);

        // Output overrides leave the signature untouched when `None` and strip auto axes when present.
        let mut types = vec![Type::Array(vector_type.clone())];
        assert_eq!(apply_shardings(types.iter_mut(), None, BoundarySide::Output), Ok(()));
        assert_eq!(types, vec![Type::Array(vector_type.clone())]);

        assert_eq!(
            apply_shardings(types.iter_mut(), Some(std::slice::from_ref(&sharded)), BoundarySide::Output),
            Ok(()),
        );
        assert_eq!(types, vec![Type::Array(vector_type.clone().with_sharding(sharded.without_auto_axes()).unwrap())]);

        // Output count mismatches report `BoundarySide::Output`, and non-array leaves fail with `TypeError`.
        assert_eq!(
            apply_shardings(types.iter_mut(), Some(&[]), BoundarySide::Output),
            Err(Error::Compilation(CompilationError::ShardingCountMismatch {
                side: BoundarySide::Output,
                expected: 1,
                actual: 0,
            })),
        );
        for non_array in [
            Type::Dimension(DimensionType::new("extent", DimensionBounds::new(1, Some(4)).unwrap())),
            Type::Reference(ReferenceType::new(vector_type)),
        ] {
            let expected = Error::from(ProgramError::from(TypeError::invalid(format!(
                "cannot apply an array sharding to type `{non_array}`",
            ))));
            let mut leaves = [non_array];
            assert_eq!(
                apply_shardings(leaves.iter_mut(), Some(std::slice::from_ref(&sharded)), BoundarySide::Output),
                Err(expected),
            );
        }
    }

    #[test]
    fn test_capture_sharding() {
        let two_device_auto = LogicalMesh::new(vec![MeshAxis::new("a", 2, MeshAxisType::Auto).unwrap()]).unwrap();
        let two_device_explicit =
            LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let four_device_explicit =
            LogicalMesh::new(vec![MeshAxis::new("y", 4, MeshAxisType::Explicit).unwrap()]).unwrap();
        let vector_type = ArrayType::new_static(DataType::F32, [4]);

        // A capture over the same topology keeps its runtime sharding, including splits along auto axes.
        let auto_split = Sharding::new(two_device_auto.clone(), vec![ShardingDimension::sharded(["a"])]).unwrap();
        assert_eq!(capture_sharding("capture #0", &vector_type, &auto_split, &two_device_auto), Ok(auto_split.clone()),);

        // A capture over another topology whose declared type records nothing beyond replication or unconstrained
        // dimensions is received replicated over the target mesh.
        let target_replicated = Sharding::replicated(four_device_explicit.clone(), 1);
        assert_eq!(
            capture_sharding("capture #0", &vector_type, &auto_split, &four_device_explicit),
            Ok(target_replicated.clone()),
        );
        let unconstrained =
            Sharding::new(two_device_explicit.clone(), vec![ShardingDimension::unconstrained()]).unwrap();
        let unconstrained_type = vector_type.clone().with_sharding(unconstrained.clone()).unwrap();
        assert_eq!(
            capture_sharding("capture #0", &unconstrained_type, &unconstrained, &four_device_explicit),
            Ok(target_replicated),
        );

        // A capture over another topology whose declared type splits an explicit axis is rejected.
        let explicit_split =
            Sharding::new(two_device_explicit.clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let split_type = vector_type.with_sharding(explicit_split.clone()).unwrap();
        assert_eq!(
            capture_sharding("capture #0", &split_type, &explicit_split, &four_device_explicit),
            Err(Error::from(ProgramError::InvalidArgument {
                message: format!(
                    "capture #0 has the type `{split_type}` over a mesh of another topology than the mesh \
                     `{four_device_explicit}` that the function is compiled for, whose placement it cannot keep",
                ),
            })),
        );
    }

    #[test]
    fn test_commits_public_outputs() {
        let anonymous_single = DeviceMesh::new(LogicalMesh::single_device(), vec![Device::new(0, 0)]).unwrap();
        let named_single = DeviceMesh::new(
            LogicalMesh::new(vec![MeshAxis::new("x", 1, MeshAxisType::Explicit).unwrap()]).unwrap(),
            vec![Device::new(0, 0)],
        )
        .unwrap();
        let multi_device = DeviceMesh::new(
            LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Auto).unwrap()]).unwrap(),
            vec![Device::new(0, 0), Device::new(1, 0)],
        )
        .unwrap();

        // An anonymous single-device mesh commits outputs only when the program requests a placement explicitly.
        assert!(!commits_public_outputs(&anonymous_single, false, false));
        assert!(!commits_public_outputs(&anonymous_single, true, false));
        assert!(commits_public_outputs(&anonymous_single, false, true));
        assert!(commits_public_outputs(&anonymous_single, true, true));

        // A named single-device mesh commits outputs when it is the function's mesh or when a placement is requested.
        assert!(!commits_public_outputs(&named_single, false, false));
        assert!(commits_public_outputs(&named_single, true, false));
        assert!(commits_public_outputs(&named_single, false, true));
        assert!(commits_public_outputs(&named_single, true, true));

        // A multi-device mesh always commits outputs.
        assert!(commits_public_outputs(&multi_device, false, false));
        assert!(commits_public_outputs(&multi_device, true, false));
        assert!(commits_public_outputs(&multi_device, false, true));
        assert!(commits_public_outputs(&multi_device, true, true));
    }

    // Worker of `test_session_shares_compiled_artifacts_on_two_cuda_processes`, which returns immediately unless that
    // test launched it as one of its two ranks. Both ranks compile one program with a matrix product over a mesh of
    // both of them, through a compilation cache that requires sharing compiled artifacts. Rank 0 leads the compilation
    // and publishes its executable, which rank 1 receives well within the exchange timeout. With sharded auto-tuning,
    // rank 0 would instead wait during its compilation for the auto-tuning results of rank 1, which compiles nothing.
    #[cfg(feature = "cuda-13")]
    #[test]
    #[ignore = "entry point of a process of a multi-process test"]
    fn test_session_shares_compiled_artifacts_cuda_process_helper() {
        run_as_cuda_rank(|runtime, client| {
            let rank = client.process_index().unwrap();
            let devices = client
                .devices()
                .unwrap()
                .iter()
                .map(|device| Device::from_pjrt(device).unwrap())
                .collect::<Vec<_>>();
            let policy = CompilationArtifactExchangePolicy::RequireSharing { timeout: Duration::from_secs(60) };
            let cache =
                CompilationCache::new().with_artifact_exchange(runtime.new_compilation_artifact_exchange(), policy);
            let session = Session::builder().client(client).compilation_cache(cache).build().unwrap();
            let manual_mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Manual).unwrap()]).unwrap();
            let mesh = DeviceMesh::new(manual_mesh.clone(), devices).unwrap();
            let sharded_rows = Sharding::new(
                manual_mesh.clone(),
                vec![ShardingDimension::sharded(["x"]), ShardingDimension::replicated()],
            )
            .unwrap();
            let size = 256usize;
            let input_type =
                ArrayType::new_static(DataType::F32, [2 * size, size]).with_sharding(sharded_rows.clone()).unwrap();
            let compiled: CompiledFunction<ArrayType, ArrayType> = compile(
                |matrix| {
                    shard_map(
                        |matrix| {
                            let product = matrix.dot(&matrix, &DotDimensionNumbers::matmul())?;
                            product.parallel_reduce(ReductionKind::Sum, "x")
                        },
                        matrix,
                        manual_mesh.clone(),
                        sharded_rows.clone(),
                        sharded_rows.clone(),
                        ShardMapOptions::new(),
                    )
                    .unwrap()
                },
                input_type.clone(),
                &session,
                CompilationOptions::new(mesh.clone()),
            )
            .unwrap();

            // Every element of the block of rank `r` is `r + 1`, so the square of that block has the elements
            // `(r + 1)^2 * size` and their sum over both ranks is `5 * size`.
            let values = (0..2 * size * size).map(|index| (index / (size * size) + 1) as f32).collect::<Vec<_>>();
            let input = Array::from_host_buffer(&session, input_type, mesh, None, values_to_bytes::<f32>(&values));
            let output = compiled.call(input.unwrap()).unwrap();
            assert!(read_first_shard::<f32>(client, &output) == vec![5.0 * size as f32; size * size]);

            let statistics = session.compilation_cache().statistics();
            eprintln!("rank {rank} compilation cache statistics: {statistics:?}");
            if rank == 0 {
                assert_eq!(
                    (statistics.compilations, statistics.exchange_publishes, statistics.exchange_timeouts),
                    (1, 1, 0),
                );
            } else {
                assert_eq!(
                    (statistics.compilations, statistics.exchange_hits, statistics.exchange_timeouts),
                    (0, 1, 0),
                );
            }
        });
    }

    #[cfg(feature = "cuda-13")]
    #[test]
    #[ignore = "requires one CUDA GPU with NCCL multi-rank support and CUDA MPS"]
    fn test_session_shares_compiled_artifacts_on_two_cuda_processes() {
        // Without the override of sharded auto-tuning, rank 1 fails after its exchange timeout and rank 0 hangs.
        run_cuda_rank_pair("compilation::domains::tests::test_session_shares_compiled_artifacts_cuda_process_helper");
    }
}
