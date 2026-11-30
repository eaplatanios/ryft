use ryft_core::macros::check_count;
use ryft_core::{
    ArrayType, CONDITION_OPERATION_NAME, ConditionOperation, CustomCallOperation, EagerContext, EffectClass,
    EffectClasses, FlatProgram, GuardOperation, IotaOperation, MeshAxisType, OneOperation, Operation as CoreOperation,
    Parameterized, Program, ProgramError, RngBitGeneratorOperation, SCAN_OPERATION_NAME, ScanOperation, Typed,
    TypedProgram, WHILE_OPERATION_NAME, WhileOperation, ZeroOperation,
};
use ryft_mlir::dialects::stable_hlo;
use ryft_mlir::{
    Block, BlockRef, Context as MlirContext, DetachedRegion, LocationRef, Region, Type as MlirType, TypeRef, ValueRef,
};

use crate::lowering::effects::{EffectClassesExtension, EffectTokens};
use crate::lowering::programs::{CallTraversal, ProgramInlineLoweringExtension, RegionLoweringExtension};
use crate::lowering::rules::LoweringRules;
use crate::lowering::sharding::OpenDimensions;
use crate::lowering::types::lower_to_static_shape;
use crate::operations::assertions::{lower_guard, validates_output_extents};
use crate::{Constant, Error, LoweringContext, LoweringError, ProgramLoweringOperation, Type};

pub mod condition;
pub mod scan;
pub mod select;
pub mod r#while;

impl<O: CoreOperation<Type = Type>> LoweringContext<'_, '_, '_, O> {
    /// Validates the instruction boundary of a branch or loop whose regions must agree on the placement of their inputs
    /// and outputs. Shardy cannot enforce that agreement for a value that carries a pending reduction on a mesh with an
    /// auto axis, because the value's type does not record its placement along the auto axis. A loop over a split value
    /// could then count its contributions twice, and Shardy can reject a replicated value for dropping an unreduced
    /// axis. Axes bound by an enclosing manual region are excluded from the check. Call this from a control-flow
    /// operation's lowering before emitting its regions. The built-in condition, while, and scan lowerers apply it,
    /// including scans that admit no iterations or are fully unrolled. `operation` names the operation in the
    /// diagnostic.
    ///
    /// # Errors
    ///
    /// Returns [`LoweringError::UnsupportedOperation`] when an input or output has both an unbound pending reduction
    /// and an unbound auto mesh axis.
    pub fn validate_pending_reductions_across_regions(
        &self,
        operation: &str,
        input_types: &[Type],
        output_types: &[Type],
    ) -> Result<(), Error> {
        let bound_manual_axes = self.bound_manual_axes();
        let unbound = |axis: &str| !bound_manual_axes.iter().any(|bound| bound == axis);
        for r#type in input_types.iter().chain(output_types) {
            let Type::Array(r#type) = r#type else { continue };
            let Some(sharding) = r#type.sharding() else { continue };
            let pending = sharding.unreduced_axes().iter().any(|axis| unbound(axis));
            let has_auto_axes = sharding
                .mesh()
                .axes()
                .iter()
                .any(|axis| axis.r#type() == MeshAxisType::Auto && unbound(axis.name()));
            if pending && has_auto_axes {
                return Err(Error::Lowering(LoweringError::UnsupportedOperation {
                    operation: operation.to_string(),
                    reason: format!(
                        "a value of type `{}` with a pending reduction cannot cross its regions on the mesh `{}`, \
                         which also has auto mesh axes, along which no type records where the value is; complete the \
                         reduction before the operation (e.g., with `reshard`), or use a mesh whose axes are all \
                         explicit",
                        r#type,
                        sharding.mesh(),
                    ),
                }));
            }
        }
        Ok(())
    }
}

/// Returns the [`EffectClasses`] whose tokens lowering `program` threads, which are its source effect classes, plus
/// [`EffectClass::OrderedAssertion`] when lowering synthesizes an assertion anywhere in it, at any depth. Lowering
/// synthesizes the input relationship guard of a nested `condition`, `while`, or `scan` whose inputs leave
/// relationships of its region inputs unproven, which [`lower_region_guard`] emits. It also synthesizes the validation
/// of the extent inputs that a dynamic array constructor (i.e., `zero`, `one`, or `iota`), a random bit generator,
/// or a custom call consumes for output axes that type inference refined to static extents, which
/// [`validates_output_extents`] detects. A region that contains such an assertion must thread its tokens out, in the
/// order of [`EffectClassesExtension::threaded_token_classes`], even when its source program is pure, so that later
/// assertions and I/O follow it. A region input guard joins its assertion token into the ordered I/O chain, and every
/// assertion advances the ordered assertion chain. Only the regions that lowering emits for no target platform are
/// searched (refer to [`RegionLoweringExtension::emitted_regions`]), which omits only what lowering omits on every
/// platform, so an assertion in the body of a scan that admits no iteration adds no token, while one in a body that
/// the implementation of a named composite replaces only on some platform still adds one.
pub(crate) fn lowered_effect_classes<ProgramInput, ProgramOutput, O: ProgramLoweringOperation>(
    program: &Program<Constant, O, ProgramInput, ProgramOutput>,
) -> Result<EffectClasses, Error>
where
    ProgramInput: Parameterized<Constant>,
    ProgramOutput: Parameterized<Constant>,
{
    let classes = program.effects().classes();
    if classes.contains(EffectClass::OrderedAssertion) {
        return Ok(classes);
    }

    for region in program.entry_region_ref().emitted_regions(None, LoweringRules::builtin(), CallTraversal::Enter) {
        for instruction in region.instructions() {
            let input_types = instruction
                .inputs()
                .iter()
                .map(|id| region.atoms()[id.index()].r#type().into_owned())
                .collect::<Vec<_>>();

            let first_region_input_types = || -> Result<Vec<Type>, Error> {
                let id = instruction.regions().first().copied().ok_or_else(|| {
                    ProgramError::MalformedProgram("control flow without an attached region".to_string())
                })?;
                Ok(program.region(id)?.input_types())
            };

            let operation = instruction.operation();
            let entry = if operation.projected_payload::<ConditionOperation<Type>>().is_some() {
                Some((CONDITION_OPERATION_NAME, first_region_input_types()?, input_types.get(1..).unwrap_or_default()))
            } else if operation.projected_payload::<WhileOperation<Type>>().is_some() {
                // Both loop regions share the state types, so the condition's input types are the entry types.
                Some((WHILE_OPERATION_NAME, first_region_input_types()?, input_types.as_slice()))
            } else if let Some(scan) = operation.projected_payload::<ScanOperation<Type>>() {
                let entry_types = scan
                    .entry_input_types(&first_region_input_types()?, input_types.as_slice())
                    .map_err(ProgramError::from)?;
                Some((SCAN_OPERATION_NAME, entry_types, input_types.as_slice()))
            } else {
                None
            };

            if let Some((boundary, declared, actual)) = entry
                && declared.len() == actual.len()
                && GuardOperation::for_entry(boundary, &declared, actual).map_err(ProgramError::from)?.is_some()
            {
                return Ok(classes.union(EffectClasses::single(EffectClass::OrderedAssertion)));
            }

            let output_types = || {
                instruction
                    .outputs()
                    .iter()
                    .map(|id| region.atoms()[id.index()].r#type().into_owned())
                    .collect::<Vec<_>>()
            };

            let extent_signature = if let Some(zero) = operation.projected_payload::<ZeroOperation<ArrayType>>() {
                Some((std::slice::from_ref(zero.r#type()), output_types()))
            } else if let Some(one) = operation.projected_payload::<OneOperation<ArrayType>>() {
                Some((std::slice::from_ref(one.r#type()), output_types()))
            } else if let Some(iota) = operation.projected_payload::<IotaOperation<ArrayType>>() {
                Some((std::slice::from_ref(iota.r#type()), output_types()))
            } else if let Some(generator) = operation.projected_payload::<RngBitGeneratorOperation<Type>>() {
                // The generator's first output is its state, and only its bits have the declared output type.
                Some((std::slice::from_ref(generator.output_type()), output_types().into_iter().skip(1).collect()))
            } else {
                operation
                    .projected_payload::<CustomCallOperation>()
                    .map(|custom_call| (custom_call.output_types(), output_types()))
            };

            if let Some((declared, outputs)) = extent_signature
                && validates_output_extents(declared, &input_types, &outputs)?
            {
                return Ok(classes.union(EffectClasses::single(EffectClass::OrderedAssertion)));
            }
        }
    }

    Ok(classes)
}

/// Lowers the input relationship guard of a region invoked with `values` of the `actual_types`, before any conversion
/// to the region's declared input types. Lowering retypes each region input independently, so a relationship between
/// inputs that their actual types leave unproven (e.g., a `dimension<n>` input that must equal the extent of an exact
/// `f32[3]` input entering `f32[n]`) is checked by a [`GuardOperation`] before the region runs, exactly as eager
/// validation of region inputs would reject it. Static extents are checked as constants and dynamic ones are read from
/// the values, so the guard needs no conversion and can precede every path that invokes the region, including paths
/// that never run the region. Inputs whose actual types prove every relationship need no guard.
///
/// # Parameters
///
///   - `boundary`: Name of the operation whose region is entered.
///   - `declared_types`: Declared input types of the region.
///   - `actual_types`: Types of the values entering the region.
///   - `values`: Lowered values entering the region, of the `actual_types`.
fn lower_region_guard<'b, 'c: 'b, 't: 'c>(
    boundary: &str,
    declared_types: &[Type],
    actual_types: &[Type],
    values: &[ValueRef<'b, 'c, 't>],
    effect_tokens: &mut EffectTokens<'b, 'c, 't>,
    block: &mut BlockRef<'b, 'c, 't>,
    mlir_context: &'c MlirContext<'t>,
    location: LocationRef<'c, 't>,
) -> Result<(), Error> {
    check_count!("input", values, actual_types.len(), ProgramError);
    let Some((guard, members)) =
        GuardOperation::for_entry(boundary, declared_types, actual_types).map_err(ProgramError::from)?
    else {
        return Ok(());
    };
    let member_values = members.iter().map(|&index| values[index]).collect::<Vec<_>>();
    let member_types = members.iter().map(|&index| actual_types[index].clone()).collect::<Vec<_>>();
    lower_guard(
        boundary,
        guard.declared_types(),
        &member_values,
        &member_types,
        effect_tokens,
        block,
        mlir_context,
        location,
    )
}

/// Converts a lowered region's outputs to the instruction's refined output types. Checks that both type lists agree
/// with the number of outputs before refining any value.
fn lower_refined_region_outputs<'b, 'c: 'b, 't: 'c>(
    values: Vec<ValueRef<'b, 'c, 't>>,
    region_output_types: &[Type],
    output_types: &[Type],
    block: &mut BlockRef<'b, 'c, 't>,
    mlir_context: &'c MlirContext<'t>,
    location: LocationRef<'c, 't>,
) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
    check_count!("output", values, region_output_types.len(), ProgramError);
    check_count!("output", region_output_types, output_types.len(), ProgramError);
    values
        .into_iter()
        .zip(region_output_types)
        .zip(output_types)
        .map(|((value, region_output_type), output_type)| {
            lower_to_static_shape(value, region_output_type, output_type, block, mlir_context, location)
        })
        .collect()
}

/// Lowers one nested control flow branch program into a fresh region with a single block. `entry_effect_tokens` are the
/// active tokens of each effect class in the enclosing scope, which the region references through StableHLO's implicit
/// region capture. This is the same mechanism that feeds `input_values` into `stablehlo.if` branches. Ordinary outputs
/// are converted to `output_types` before the region returns one trailing token for each class in `threaded_effects`,
/// in canonical effect order. A branch that is pure for one of those classes returns that class's incoming token
/// unchanged. `threaded_effects` must cover every ordered class whose token the lowering of this program advances,
/// as [`lowered_effect_classes`] computes them. The region cannot return the token of any other class, so an advanced
/// token of such a class is reported as a [`ProgramError::MalformedProgram`] instead of being dropped, which would
/// leave later effects of that class unordered with respect to the effects of the region. The region is lowered in the
/// scope of `lowering_context`, whose captured values and manual regions it shares, with the MLIR context and the
/// location of `lowering_context`.
fn lower_control_flow_region<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
    program: &FlatProgram<EagerContext<Constant, O>>,
    lowering_context: &LoweringContext<'b, 'c, 't, O>,
    input_values: &[ValueRef<'b, 'c, 't>],
    output_types: &[Type],
    entry_effect_tokens: EffectTokens<'b, 'c, 't>,
    threaded_effects: EffectClasses,
) -> Result<DetachedRegion<'c, 't>, Error> {
    let (mlir_context, location) = (lowering_context.mlir_context(), lowering_context.location());
    let mut region = mlir_context.region();
    let block = mlir_context.block_with_no_arguments();
    let mut block_ref = block.as_ref();
    let mut region_context = lowering_context.with_block(block_ref).with_effect_tokens(entry_effect_tokens);
    let outputs = program.lower_inline(&mut region_context, input_values)?;
    let region_effect_tokens = *region_context.effect_tokens();

    validate_unthreaded_effect_tokens(entry_effect_tokens, region_effect_tokens, threaded_effects)?;

    // Normalize ordinary outputs before appending tokens so both conditional branches return the instruction's
    // common refined shapes even when their declared dynamic and static output types differ.
    let mut outputs = lower_refined_region_outputs(
        outputs,
        &program.output_types(),
        output_types,
        &mut block_ref,
        mlir_context,
        location,
    )?;

    outputs.extend(threaded_effect_token_values(region_effect_tokens, threaded_effects));
    block_ref.append_operation(stable_hlo::r#return(outputs.as_slice(), location)?)?;
    region.append_block(block)?;
    Ok(region)
}

/// Constrains each of the lowered `outputs` of a control flow operation whose array type in `output_types` carries a
/// sharding over a mesh with at least one `Explicit` axis to that sharding with `sdy.sharding_constraint`, and returns
/// the constrained values. This includes outputs that such a sharding replicates or shards only over the `Auto` axes of
/// that mesh. Nothing inside a region needs to pin the placement of an output over a mesh with explicit axes (e.g., a
/// region may return a replicated constant), so propagation could otherwise assign the output a placement other than
/// the one that its type states. Outputs without a sharding, outputs whose mesh has no explicit axis (e.g., only `Auto`
/// or `Manual` axes), references, and first-class dimensions remain unconstrained. The constraints are lowered in the
/// scope of `lowering_context` (refer to [`LoweringContext::lower_sharding_constraint`]), which excludes the mesh
/// axes that the enclosing manual regions bind and records the mesh of each constraint as the mesh of the module.
fn lower_explicit_sharding_constraints<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
    lowering_context: &LoweringContext<'_, '_, '_, O>,
    outputs: Vec<ValueRef<'b, 'c, 't>>,
    output_types: &[Type],
    block: &mut BlockRef<'b, 'c, 't>,
    location: LocationRef<'c, 't>,
) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
    check_count!("output", outputs, output_types.len(), ProgramError);
    let mut constrained = Vec::with_capacity(outputs.len());
    for (output, output_type) in outputs.into_iter().zip(output_types) {
        let explicit_sharding = match output_type {
            Type::Array(output_type) => output_type
                .sharding()
                .filter(|sharding| sharding.mesh().axes().iter().any(|axis| axis.r#type() == MeshAxisType::Explicit)),
            Type::Dimension(_) | Type::Reference(_) => None,
        };
        constrained.push(match explicit_sharding {
            Some(sharding) => {
                lowering_context.lower_sharding_constraint(sharding, output, OpenDimensions::All, block, location)?
            }
            None => output,
        });
    }
    Ok(constrained)
}

/// Validates that lowering a control flow region whose tokens were `entry_effect_tokens` when it started and are
/// `region_effect_tokens` when it ends advanced no token of an ordered class outside `threaded_effects`. A region
/// returns only the tokens of its threaded classes, which [`EffectClassesExtension::threaded_token_classes`] yields,
/// so the advanced token of any other class would be dropped, leaving later effects of that class unordered with
/// respect to the effects of the region. The threaded classes come from [`lowered_effect_classes`], which must predict
/// every ordered class whose token lowering advances, so a violation is an internal error. A region that returns no
/// token at all (e.g., the condition region of a `stablehlo.while`) validates with [`EffectClasses::NONE`].
///
/// # Errors
///
/// Returns [`ProgramError::MalformedProgram`] naming the first advanced token of an unthreaded class.
fn validate_unthreaded_effect_tokens<'b, 'c: 'b, 't: 'c>(
    entry_effect_tokens: EffectTokens<'b, 'c, 't>,
    region_effect_tokens: EffectTokens<'b, 'c, 't>,
    threaded_effects: EffectClasses,
) -> Result<(), ProgramError> {
    for effect in [EffectClass::OrderedAssertion, EffectClass::OrderedIo] {
        if !threaded_effects.threaded_token_classes().any(|threaded| threaded == effect)
            && region_effect_tokens.get(effect) != entry_effect_tokens.get(effect)
        {
            return Err(ProgramError::MalformedProgram(format!(
                "control-flow region lowering advanced the `{effect}` token, which the region does not thread",
            )));
        }
    }
    Ok(())
}

/// Appends the current token of each class in `threaded_effects` to the initial `state_values`
/// of a `stablehlo.while` and one token type per class to its `state_types`, in the canonical effect order of
/// [`EffectClassesExtension::threaded_token_classes`]. A class without a current token gets a fresh one. The loop
/// carries these tokens as its trailing state elements, so its regions read them with [`set_threaded_effect_tokens`]
/// and its results become the current tokens of the enclosing scope the same way.
fn append_loop_effect_tokens<'b, 'c: 'b, 't: 'c>(
    threaded_effects: EffectClasses,
    effect_tokens: &mut EffectTokens<'b, 'c, 't>,
    state_values: &mut Vec<ValueRef<'b, 'c, 't>>,
    state_types: &mut Vec<TypeRef<'c, 't>>,
    block: &mut BlockRef<'b, 'c, 't>,
    mlir_context: &'c MlirContext<'t>,
    location: LocationRef<'c, 't>,
) -> Result<(), Error> {
    for effect in threaded_effects.threaded_token_classes() {
        state_values.push(effect_tokens.get_or_create(effect, block, location)?);
        state_types.push(mlir_context.stable_hlo_token_type()?.as_ref());
    }
    Ok(())
}

/// Sets the token of each class in `threaded_effects` to `token(offset)`, where `offset` is the position of the class
/// in the canonical effect order of [`EffectClassesExtension::threaded_token_classes`], and keeps the tokens of all
/// other classes. Control flow regions and operations carry the tokens of their threaded classes as trailing block
/// arguments or results in that order, so `token` reads them from the block arguments of a region that it enters,
/// or from the results of the operation that it leaves.
fn set_threaded_effect_tokens<'b, 'c: 'b, 't: 'c>(
    effect_tokens: &mut EffectTokens<'b, 'c, 't>,
    threaded_effects: EffectClasses,
    mut token: impl FnMut(usize) -> ValueRef<'b, 'c, 't>,
) {
    for (offset, effect) in threaded_effects.threaded_token_classes().enumerate() {
        effect_tokens.set(effect, token(offset));
    }
}

/// Returns the current token of each class in `threaded_effects`, in the canonical effect order of
/// [`EffectClassesExtension::threaded_token_classes`], which a control flow region returns as its trailing results.
/// Every threaded class has a token in a region whose tokens entered through [`set_threaded_effect_tokens`] or that
/// started from tokens returned by [`append_loop_effect_tokens`].
fn threaded_effect_token_values<'b, 'c: 'b, 't: 'c>(
    effect_tokens: EffectTokens<'b, 'c, 't>,
    threaded_effects: EffectClasses,
) -> Vec<ValueRef<'b, 'c, 't>> {
    // The signature is infallible because every caller enters the region through the token helpers above,
    // so a missing token is an internal invariant violation rather than a reachable error.
    threaded_effects.threaded_token_classes().map(|effect| effect_tokens.get(effect).unwrap()).collect()
}

#[cfg(test)]
mod tests {
    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use ryft_core::{
        AddOperation, ArrayOperation, AtomId, CallOperation, CompareOperation, ComparisonDirection, CompositeJvpRule,
        CompositeOperation, DataType, Device, DeviceMesh, Dimension, DimensionBounds, DimensionFromScalarOperation,
        DimensionType, DimensionValue, DimensionVariable, Error as CoreError, LogicalMesh, MeshAxis, Placeholder,
        PrintOperation, ProgramBuilder, Shape, ShardMapBoundary, Sharding, ShardingDimension, ZeroLikeOperation,
    };
    use ryft_mlir::{Location, Operation as MlirOperation, Value as MlirValue};
    use ryft_pjrt::{Client, Program as PjrtProgram};

    use crate::lowering::contexts::ProgramLoweringContext;
    use crate::lowering::tests::{
        MixedValue, execute_mixed_program, identity_branch, test_vector_type, unproject_plain_program,
    };
    use crate::operations::Operation;
    use crate::tests::{cpu_client, execution_client, test_compilation_options, values_from_bytes, values_to_bytes};
    use crate::{
        Array, ArrayTypeLoweringExtension, ExecutionArguments, FromPjrt, ProgramLoweringExtension,
        ProgramLoweringOptions, RuntimeRequirement, Session, lower_index_constant,
    };

    use super::*;

    /// Returns the [`Operation`] that compares two arrays in `direction`.
    pub(super) fn compare(direction: ComparisonDirection) -> Operation {
        Operation::Array(ArrayOperation::Compare(CompareOperation::<ArrayType>::new(direction)))
    }

    /// Stages a comparison of `value` with zero. Tests can pass a floating-point selector to
    /// [`execute_mixed_program`] and use the comparison result as a Boolean predicate.
    pub(super) fn positive(builder: &mut ProgramBuilder<Constant, Operation>, value: AtomId) -> Result<AtomId, Error> {
        let zero = builder.add_instruction(ZeroLikeOperation::<ArrayType>::new(), Vec::new(), vec![value], None)?[0];
        Ok(builder.add_instruction(compare(ComparisonDirection::GreaterThan), Vec::new(), vec![value, zero], None)?[0])
    }

    /// Lowers `program` with the boundary types of [`execute_mixed_program`], in which
    /// first-class dimensions cross the boundary as `i64` scalars.
    pub(super) fn lowered_mixed_module(program: &FlatProgram<Session>) -> Result<String, Error> {
        let boundary_type = |r#type: &Type| match r#type {
            Type::Array(r#type) => Ok(r#type.clone()),
            Type::Dimension(_) => Ok(ArrayType::scalar(DataType::I64)),
            Type::Reference(_) => Err(LoweringError::UnresolvedReference { construct: r#type.to_string() }),
        };
        let input_types = program.input_types().iter().map(boundary_type).collect::<Result<Vec<_>, _>>()?;
        let output_types = program.output_types().iter().map(boundary_type).collect::<Result<Vec<_>, _>>()?;
        program.to_rendered_mlir(
            "main",
            &ProgramLoweringOptions::new()
                .without_pruning()
                .with_input_types(&input_types)
                .with_output_types(&output_types)
                .without_boundary_shardings(),
        )
    }

    /// Returns a two-device CPU client and a device mesh over its devices with the single mesh axis `x` of `axis_type`.
    pub(super) fn two_device_mesh(axis_type: MeshAxisType) -> Result<(&'static Client<'static>, DeviceMesh), Error> {
        let client = cpu_client(2);
        let devices = client.addressable_devices()?.iter().map(Device::from_pjrt).collect::<Result<Vec<_>, _>>()?;
        let mesh = DeviceMesh::new(LogicalMesh::new(vec![MeshAxis::new("x", 2, axis_type)?])?, devices)?;
        Ok((client, mesh))
    }

    /// Compiles the SPMD `module` for the devices of a [`two_device_mesh`] and executes it on the global `f32`
    /// `inputs`. An input without a runtime sharding uses the placement of its type. Returns the local `f32` values
    /// in executable device order and then in output order on each device.
    pub(super) fn execute_on_two_devices(
        client: &'static Client<'static>,
        mesh: &DeviceMesh,
        module: &str,
        inputs: &[(&ArrayType, Option<&Sharding>, &[f32])],
    ) -> Result<Vec<Vec<Vec<f32>>>, Error> {
        let executable = client.compile(
            &PjrtProgram::Mlir { bytecode: module.as_bytes().to_vec() },
            &test_compilation_options(client, Some(2)),
        )?;
        let session = Session::builder().client(client).build()?;
        let device_ids =
            executable.addressable_devices()?.iter().map(|device| device.id()).collect::<Result<Vec<_>, _>>()?;
        let inputs = inputs
            .iter()
            .map(|(r#type, sharding, values)| {
                Array::from_host_buffer(
                    &session,
                    (*r#type).clone(),
                    mesh.clone(),
                    sharding.cloned(),
                    values_to_bytes(values),
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        let arguments = ExecutionArguments::from_arrays(inputs, device_ids.as_slice())?;
        let outputs = executable
            .execute(arguments.as_execution_device_inputs(), Vec::new(), 0, None, Some(file!()), None, None, &[])?
            .block_until_ready()?;
        outputs
            .iter()
            .map(|output| {
                output
                    .outputs
                    .iter()
                    .map(|buffer| Ok(values_from_bytes::<f32>(buffer.copy_to_host(None)?.r#await()?.as_slice())))
                    .collect()
            })
            .collect()
    }

    #[test]
    fn test_lowering_context_validate_pending_reductions_across_regions() -> Result<(), Error> {
        let context = MlirContext::new();
        let location = context.unknown_location().as_ref();
        let block = context.block_with_no_arguments();
        let lowering_context: LoweringContext =
            LoweringContext::new(ProgramLoweringContext::new(), block.as_ref(), location);
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit)?])?;
        let sharding = Sharding::replicated(mesh, 1).with_unreduced_axes(["x"])?;
        let pending = ArrayType::new_static(DataType::F32, [4]).with_sharding(sharding)?.into();
        let dimension_type: Type =
            DimensionType::from(DimensionVariable::new("n", DimensionBounds::new(1, Some(9))?)).into();
        assert_eq!(
            lowering_context.validate_pending_reductions_across_regions(
                WHILE_OPERATION_NAME,
                &[pending, dimension_type],
                &[],
            ),
            Ok(()),
        );
        Ok(())
    }

    #[test]
    fn test_lowering_context_validate_pending_reductions_across_regions_rejects_unbound_auto_axes() -> Result<(), Error>
    {
        let context = MlirContext::new();
        let location = context.unknown_location().as_ref();
        let block = context.block_with_no_arguments();
        let lowering_context: LoweringContext =
            LoweringContext::new(ProgramLoweringContext::new(), block.as_ref(), location);
        let mesh = LogicalMesh::new(vec![
            MeshAxis::new("d", 2, MeshAxisType::Auto)?,
            MeshAxis::new("m", 2, MeshAxisType::Explicit)?,
        ])?;
        let sharding = Sharding::replicated(mesh, 1).with_unreduced_axes(["m"])?;
        let pending = ArrayType::new_static(DataType::F32, [4]).with_sharding(sharding)?.into();
        let expected_reason = "a value of type `f32[4][sharding={mesh<['d'=2:auto, 'm'=2:explicit]>, [{}], \
                               unreduced={'m'}}]` with a pending reduction cannot cross its regions on the mesh \
                               `['d'=2:auto, 'm'=2:explicit]`, which also has auto mesh axes, along which no type \
                               records where the value is; complete the reduction before the operation (e.g., with \
                               `reshard`), or use a mesh whose axes are all explicit";
        let pending = std::slice::from_ref(&pending);
        for (input_types, output_types) in [(pending, &[][..]), (&[][..], pending)] {
            assert!(matches!(
                lowering_context.validate_pending_reductions_across_regions(WHILE_OPERATION_NAME, input_types, output_types),
                Err(Error::Lowering(LoweringError::UnsupportedOperation { operation, reason }))
                    if operation == WHILE_OPERATION_NAME && reason == expected_reason,
            ));
        }
        Ok(())
    }

    #[test]
    fn test_lowering_context_validate_pending_reductions_across_regions_excludes_bound_manual_axes() -> Result<(), Error>
    {
        let context = MlirContext::new();
        let location = context.unknown_location().as_ref();
        let block = context.block_with_no_arguments();
        let root = LoweringContext::<Operation>::new(ProgramLoweringContext::new(), block.as_ref(), location);
        let mesh = LogicalMesh::new(vec![
            MeshAxis::new("d", 2, MeshAxisType::Auto)?,
            MeshAxis::new("m", 2, MeshAxisType::Manual)?,
        ])?;
        let sharding = Sharding::replicated(mesh.clone(), 1).with_unreduced_axes(["m"])?;
        let pending = [ArrayType::new_static(DataType::F32, [4]).with_sharding(sharding)?.into()];
        let boundary = ShardMapBoundary::new(mesh, Vec::new(), Vec::new(), vec!["m".to_string()])?;
        let region: LoweringContext = root.enter_manual_region(boundary, block.as_ref());

        assert_eq!(region.validate_pending_reductions_across_regions(WHILE_OPERATION_NAME, &pending, &pending), Ok(()));
        Ok(())
    }

    #[test]
    fn test_lowered_effect_classes() -> Result<(), Error> {
        let scalar_type = ArrayType::scalar(DataType::F32);
        let pure = unproject_plain_program(identity_branch(scalar_type.clone()));
        assert_eq!(lowered_effect_classes(&pure)?, EffectClasses::NONE);

        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(scalar_type.into());
        let output =
            builder.add_instruction(PrintOperation::<ArrayType>::new("value"), Vec::new(), vec![input], None)?[0];
        let printing =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])?;
        assert_eq!(lowered_effect_classes(&printing)?, EffectClasses::single(EffectClass::OrderedIo));
        Ok(())
    }

    #[test]
    fn test_lowered_effect_classes_detects_region_entry_guards() -> Result<(), Error> {
        // The loop's `dimension<n>` state must agree with the array extent. An exact `f32[3]` input leaves that
        // relationship unproven, so lowering synthesizes a guard even though the source loop is pure.
        let extent = DimensionVariable::new("n", DimensionBounds::new(1, Some(9))?);
        let state_types: [Type; 2] = [
            DimensionType::from(extent.clone()).into(),
            ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(extent.clone())])).into(),
        ];
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        for r#type in &state_types {
            builder.add_input(r#type.clone());
        }
        let predicate = builder.add_constant(Constant::Boolean(false));
        let condition =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![predicate], vec![Placeholder; 2], vec![Placeholder])?;
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let states = state_types.iter().map(|r#type| builder.add_input(r#type.clone())).collect::<Vec<_>>();
        let body = builder.build::<Vec<Constant>, Vec<Constant>>(states, vec![Placeholder; 2], vec![Placeholder; 2])?;
        let program = |inputs: [Type; 2]| -> Result<_, Error> {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let condition = builder.import_region(condition.entry_region_ref());
            let body = builder.import_region(body.entry_region_ref());
            let inputs = inputs.into_iter().map(|r#type| builder.add_input(r#type)).collect::<Vec<_>>();
            let outputs = builder
                .add_instruction(Operation::While(WhileOperation::new()), vec![condition, body], inputs, None)?
                .to_vec();
            Ok(builder.build::<Vec<Constant>, Vec<Constant>>(outputs, vec![Placeholder; 2], vec![Placeholder; 2])?)
        };
        let guarded = program([state_types[0].clone(), ArrayType::new_static(DataType::F32, [3]).into()])?;
        assert_eq!(guarded.effects().classes(), EffectClasses::NONE);
        assert_eq!(lowered_effect_classes(&guarded)?, EffectClasses::single(EffectClass::OrderedAssertion));
        assert_eq!(lowered_effect_classes(&program(state_types)?)?, EffectClasses::NONE);
        Ok(())
    }

    #[test]
    fn test_lowered_effect_classes_excludes_dormant_rule_regions() -> Result<(), Error> {
        let array_type = test_vector_type(4);
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(array_type.clone().into());
        let primal =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![input], vec![Placeholder], vec![Placeholder])?;
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(array_type.clone().into());
        let tangent = builder.add_input(array_type.clone().into());
        let scalar = builder.add_instruction(
            CustomCallOperation::new("ryft.test.runtime_extent", vec![ArrayType::scalar(DataType::I64)]),
            Vec::new(),
            Vec::new(),
            None,
        )?[0];
        let extent = DimensionVariable::new("extent", DimensionBounds::new(1, Some(9))?);
        let symbolic = builder.add_instruction(
            DimensionFromScalarOperation::new(extent.clone().into()),
            Vec::new(),
            vec![scalar],
            None,
        )?[0];
        let exact = builder.add_constant(Constant::Dimension(DimensionValue::constant(3)?));
        builder.add_instruction(
            CustomCallOperation::new(
                "ryft.test.refined_extent",
                vec![ArrayType::new(DataType::F32, Shape::new(vec![extent.clone().into(), extent.into()]))],
            ),
            Vec::new(),
            vec![symbolic, exact],
            None,
        )?;
        let jvp = builder.build::<Vec<Constant>, Vec<Constant>>(
            vec![input, tangent],
            vec![Placeholder; 2],
            vec![Placeholder; 2],
        )?;
        assert_eq!(lowered_effect_classes(&jvp)?, EffectClasses::single(EffectClass::OrderedAssertion));
        let active = jvp.to_mlir("main", &ProgramLoweringOptions::new())?;
        let (_, boundary_mapping, runtime_requirements) = active.into_parts();
        assert!(boundary_mapping.requires_assertion_handler());
        assert_eq!(runtime_requirements.as_ref(), &[RuntimeRequirement::builtin("ryft.assert")]);

        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(array_type.clone().into());
        let primal = builder.import_region(primal.entry_region_ref());
        let jvp = builder.import_region(jvp.entry_region_ref());
        let output = builder.add_instruction(
            Operation::Composite(CompositeOperation::from_rule_regions(CompositeJvpRule::Explicit, false)),
            vec![primal, jvp],
            vec![input],
            None,
        )?[0];
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])?;
        let dormant = program.to_mlir("main", &ProgramLoweringOptions::new())?;

        assert_eq!(lowered_effect_classes(&program)?, EffectClasses::NONE);
        let (stable_hlo, boundary_mapping, runtime_requirements) = dormant.into_parts();
        assert!(!boundary_mapping.requires_assertion_handler());
        assert!(runtime_requirements.is_empty());
        assert_eq!(
            stable_hlo,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
                    return %arg0 : tensor<4xf32>
                  }
                }
            "},
        );
        Ok(())
    }

    #[test]
    fn test_lowered_effect_classes_skips_zero_iteration_scan_bodies() -> Result<(), Error> {
        // Lowering emits nothing of the body of a scan that admits no iteration (refer to `omits_regions`), so the
        // validation of a refined extent in that body synthesizes no assertion, while the same body synthesizes one
        // when the scan iterates. The symbolic extent is a dimension carry, because a `dimension_from_scalar` in the
        // body would be an assertion of the source program, which every scan reports as its own effect.
        let array_type = test_vector_type(4);
        let extent = DimensionVariable::new("extent", DimensionBounds::new(1, Some(9))?);
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        builder.add_input(ArrayType::scalar(DataType::I64).into());
        let carry = builder.add_input(array_type.clone().into());
        let symbolic = builder.add_input(DimensionType::from(extent.clone()).into());
        let exact = builder.add_constant(Constant::Dimension(DimensionValue::constant(3)?));
        builder.add_instruction(
            CustomCallOperation::new(
                "ryft.test.refined_extent",
                vec![ArrayType::new(DataType::F32, Shape::new(vec![extent.clone().into(), extent.clone().into()]))],
            ),
            Vec::new(),
            vec![symbolic, exact],
            None,
        )?;
        let body = builder.build::<Vec<Constant>, Vec<Constant>>(
            vec![carry, symbolic],
            vec![Placeholder; 3],
            vec![Placeholder; 2],
        )?;
        let program = |length: usize| -> Result<_, Error> {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let inputs = vec![
                builder.add_input(array_type.clone().into()),
                builder.add_input(DimensionType::from(extent.clone()).into()),
            ];
            let region = builder.import_region(body.entry_region_ref());
            let scan = ScanOperation::<Type>::new(2, length);
            let outputs = builder.add_instruction(scan, vec![region], inputs, None)?.to_vec();
            Ok(builder.build::<Vec<Constant>, Vec<Constant>>(outputs, vec![Placeholder; 2], vec![Placeholder; 2])?)
        };
        let empty = program(0)?;
        let nonempty = program(1)?;
        assert_eq!(empty.effects().classes(), EffectClasses::NONE);
        assert_eq!(nonempty.effects().classes(), EffectClasses::NONE);
        assert_eq!(lowered_effect_classes(&empty)?, EffectClasses::NONE);
        assert_eq!(lowered_effect_classes(&nonempty)?, EffectClasses::single(EffectClass::OrderedAssertion));
        Ok(())
    }

    #[test]
    fn test_lower_region_guard() -> Result<(), Error> {
        // The entry `dimension<n>` must equal the extent of the exact `f32[3]` input that enters `f32[n]`, which only a
        // runtime check proves. The guard joins its assertion token into the ordered I/O chain.
        let extent = DimensionVariable::new("n", DimensionBounds::new(1, Some(9))?);
        let extent_type: Type = DimensionType::from(extent.clone()).into();
        let declared_types =
            [extent_type.clone(), ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(extent)])).into()];
        let static_type = ArrayType::new_static(DataType::F32, [3]);
        let actual_types = [extent_type, static_type.clone().into()];
        let context = MlirContext::new();
        let location = context.unknown_location().as_ref();
        let module = context.module(location)?;
        let mut block = module.body()?;
        let extent = lower_index_constant(3, &mut block, location)?;
        let array = static_type.lower_f64_splat(1.0, &mut block, location)?;
        let mut effect_tokens = EffectTokens::default();
        lower_region_guard(
            "while",
            &declared_types,
            &actual_types,
            &[extent, array],
            &mut effect_tokens,
            &mut block,
            &context,
            location,
        )?;
        assert_eq!(
            module.to_string(),
            indoc! {r#"
                module {
                  %c = stablehlo.constant dense<3> : tensor<i64>
                  %cst = stablehlo.constant dense<1.000000e+00> : tensor<f32>
                  %0 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<3xf32>
                  %c_0 = stablehlo.constant dense<3> : tensor<i64>
                  %1 = stablehlo.compare EQ, %c_0, %c, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
                  %2 = stablehlo.after_all  : !stablehlo.token
                  %3 = stablehlo.custom_call @ryft.assert(%1, %c, %c_0, %2) {api_version = 4 : i32, backend_config = {actor = "guard", kind = "generic", label_0 = "expected", label_1 = "actual", label_count = "2", message = "input dimension `n` must have one extent at the entry of `while`"}, has_side_effect = true} : (tensor<i1>, tensor<i64>, tensor<i64>, !stablehlo.token) -> !stablehlo.token
                }
            "#},
        );
        assert!(effect_tokens.get(EffectClass::OrderedAssertion).is_some());
        assert_eq!(effect_tokens.get(EffectClass::OrderedIo), effect_tokens.get(EffectClass::OrderedAssertion));

        // Exact types prove every relationship, so they need no guard.
        let mut proven_tokens = EffectTokens::default();
        let operation_count = block.operations()?.count();
        lower_region_guard(
            "while",
            &actual_types,
            &actual_types,
            &[extent, array],
            &mut proven_tokens,
            &mut block,
            &context,
            location,
        )?;
        assert_eq!(block.operations()?.count(), operation_count);
        assert_eq!(proven_tokens.get(EffectClass::OrderedAssertion), None);
        assert_eq!(proven_tokens.get(EffectClass::OrderedIo), None);

        // Every value needs its actual type.
        assert!(matches!(
            lower_region_guard(
                "while",
                &declared_types,
                &actual_types,
                &[extent],
                &mut proven_tokens,
                &mut block,
                &context,
                location,
            ),
            Err(Error::Core(core_error)) if matches!(
                core_error.as_ref(),
                CoreError::Program(ProgramError::InvalidInputCount { expected: 2, actual: 1 }),
            ),
        ));
        Ok(())
    }

    #[test]
    fn test_lower_refined_region_outputs() -> Result<(), Error> {
        // Only the first output has a refined type. The other outputs retain their values and their positions.
        let extent = DimensionVariable::new("n", DimensionBounds::new(1, Some(5))?);
        let dynamic_type: Type =
            ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(extent.clone())])).into();
        let static_type: Type = ArrayType::new_static(DataType::F32, [3]).into();
        let dimension_type: Type = DimensionType::from(extent).into();
        let context = MlirContext::new();
        let location = context.unknown_location().as_ref();
        let dynamic_tensor = dynamic_type.lower(&context, location)?;
        let index_tensor = dimension_type.lower(&context, location)?;
        let block = context.block(&[(dynamic_tensor, location), (dynamic_tensor, location), (index_tensor, location)]);
        let mut block = block.as_ref();
        let values = [block.argument(0)?.as_ref(), block.argument(1)?.as_ref(), block.argument(2)?.as_ref()];
        let refined = lower_refined_region_outputs(
            values.to_vec(),
            &[dynamic_type.clone(), dynamic_type.clone(), dimension_type.clone()],
            &[static_type.clone(), dynamic_type, dimension_type],
            &mut block,
            &context,
            location,
        )?;
        assert_eq!(&refined[1..], &values[1..]);
        assert_eq!(refined[0].r#type()?, static_type.lower(&context, location)?.as_ref());
        Ok(())
    }

    #[test]
    fn test_lower_refined_region_outputs_rejects_mismatched_counts_before_refinement() -> Result<(), Error> {
        let context = MlirContext::new();
        let location = context.unknown_location().as_ref();
        let extent = DimensionVariable::new("n", DimensionBounds::new(1, Some(5))?);
        let dynamic_type: Type = ArrayType::new(DataType::F32, Shape::new(vec![extent.into()])).into();
        let static_type: Type = ArrayType::new_static(DataType::F32, [3]).into();
        let block = context.block(&[(dynamic_type.lower(&context, location)?, location)]);
        let mut block = block.as_ref();
        let value = block.argument(0)?.as_ref();
        assert!(matches!(
            lower_refined_region_outputs(
                Vec::new(),
                std::slice::from_ref(&dynamic_type),
                std::slice::from_ref(&static_type),
                &mut block,
                &context,
                location,
            ),
            Err(Error::Core(core_error)) if matches!(
                core_error.as_ref(),
                CoreError::Program(ProgramError::InvalidOutputCount { expected: 1, actual: 0 }),
            ),
        ));
        assert!(matches!(
            lower_refined_region_outputs(
                vec![value],
                &[dynamic_type],
                &[static_type.clone(), static_type],
                &mut block,
                &context,
                location,
            ),
            Err(Error::Core(core_error)) if matches!(
                core_error.as_ref(),
                CoreError::Program(ProgramError::InvalidOutputCount { expected: 2, actual: 1 }),
            ),
        ));
        assert_eq!(block.operations()?.count(), 0);
        Ok(())
    }

    #[test]
    fn test_lower_control_flow_region() -> Result<(), Error> {
        let scalar_type = ArrayType::scalar(DataType::F32);
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(scalar_type.clone().into());
        let output = builder.add_instruction(AddOperation::new(), Vec::new(), vec![input, input], None)?[0];
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])?;
        let context = MlirContext::new();
        let location = context.unknown_location().as_ref();
        let module = context.module(location)?;
        let mut block = module.body()?;
        let predicate_type = ArrayType::scalar(DataType::Boolean);
        let predicate = predicate_type.lower_f64_splat(1.0, &mut block, location)?;
        let input = scalar_type.lower_f64_splat(2.0, &mut block, location)?;

        // The regions are rendered inside a conditional, because the program reads its input from the enclosing scope.
        let lowering_context: LoweringContext = LoweringContext::new(ProgramLoweringContext::new(), block, location);
        let lower = || {
            lower_control_flow_region(
                &program,
                &lowering_context,
                &[input],
                &[scalar_type.clone().into()],
                EffectTokens::default(),
                EffectClasses::NONE,
            )
        };
        block.append_operation(stable_hlo::r#if(predicate, lower()?, lower()?, location)?)?;
        assert_eq!(
            module.to_string(),
            indoc! {r#"
                module {
                  %c = stablehlo.constant dense<true> : tensor<i1>
                  %cst = stablehlo.constant dense<2.000000e+00> : tensor<f32>
                  %0 = "stablehlo.if"(%c) ({
                    %1 = stablehlo.add %cst, %cst : tensor<f32>
                    stablehlo.return %1 : tensor<f32>
                  }, {
                    %1 = stablehlo.add %cst, %cst : tensor<f32>
                    stablehlo.return %1 : tensor<f32>
                  }) : (tensor<i1>) -> tensor<f32>
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_lower_control_flow_region_threads_effect_tokens() -> Result<(), Error> {
        let scalar_type = ArrayType::scalar(DataType::F64);
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(scalar_type.clone().into());
        let output =
            builder.add_instruction(PrintOperation::<ArrayType>::new("value"), Vec::new(), vec![input], None)?[0];
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])?;
        let context = MlirContext::new();
        let location = context.unknown_location().as_ref();
        let token_type = context.stable_hlo_token_type()?;
        let block = context.block(&[
            (scalar_type.lower(&context, location)?, location),
            (token_type, location),
            (token_type, location),
        ]);
        let block = block.as_ref();
        let input = block.argument(0)?.as_ref();
        let assertion_token = block.argument(1)?.as_ref();
        let io_token = block.argument(2)?.as_ref();
        let mut entry_tokens = EffectTokens::default();
        entry_tokens.set(EffectClass::OrderedAssertion, assertion_token);
        entry_tokens.set(EffectClass::OrderedIo, io_token);
        let lowering_context: LoweringContext = LoweringContext::new(ProgramLoweringContext::new(), block, location);
        let lower = |threaded_effects| {
            lower_control_flow_region(
                &program,
                &lowering_context,
                &[input],
                &[scalar_type.clone().into()],
                entry_tokens,
                threaded_effects,
            )
        };

        // The branch forwards the incoming assertion token and returns the I/O token produced by the print.
        let region = lower(EffectClasses::single(EffectClass::OrderedAssertion))?;
        let blocks = region.blocks()?.collect::<Result<Vec<_>, _>>()?;
        let [block] = blocks.as_slice() else {
            panic!("expected one block in the lowered branch");
        };
        let operations = block.operations()?.collect::<Result<Vec<_>, _>>()?;
        let [print, terminator] = operations.as_slice() else {
            panic!("expected a print and return in the lowered branch");
        };
        assert_eq!(print.name().to_string(), "stablehlo.custom_call");
        assert_eq!(print.operand(1)?.value()?, io_token);
        assert_eq!(terminator.name().to_string(), "stablehlo.return");
        assert_eq!(
            terminator.operands().map(|operand| operand?.value()).collect::<Result<Vec<_>, _>>()?,
            vec![input, assertion_token, print.result(0)?.as_ref()],
        );

        // A branch with no token results must reject the I/O advance to preserve effect ordering.
        assert!(matches!(
            lower(EffectClasses::NONE),
            Err(Error::Core(core_error)) if matches!(
                core_error.as_ref(),
                CoreError::Program(ProgramError::MalformedProgram(message))
                    if message == "control-flow region lowering advanced the `ordered_io` token, which the region does not thread",
            ),
        ));
        Ok(())
    }

    #[test]
    fn test_lower_explicit_sharding_constraints() -> Result<(), Error> {
        // Both split and replicated outputs on an explicit mesh need their own constraints.
        let explicit_mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit)?])?;
        let auto_mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Auto)?])?;
        let vector_type = ArrayType::new_static(DataType::F32, [4]);
        let output_types: [Type; 5] = [
            vector_type
                .clone()
                .with_sharding(Sharding::new(explicit_mesh.clone(), vec![ShardingDimension::sharded(["x"])])?)?
                .into(),
            vector_type.clone().with_sharding(Sharding::replicated(explicit_mesh, 1))?.into(),
            vector_type.clone().with_sharding(Sharding::replicated(auto_mesh, 1))?.into(),
            vector_type.clone().into(),
            DimensionType::from(DimensionVariable::new("n", DimensionBounds::new(1, Some(9))?)).into(),
        ];
        let context = MlirContext::new();
        let location = context.unknown_location().as_ref();
        let module = context.module(location)?;
        let mut block = module.body()?;
        let vector = vector_type.lower_f64_splat(1.0, &mut block, location)?;
        let extent = lower_index_constant(3, &mut block, location)?;
        let lowering_context: LoweringContext = LoweringContext::new(ProgramLoweringContext::new(), block, location);
        let outputs = [vector, vector, vector, vector, extent];
        let constrained = lower_explicit_sharding_constraints(
            &lowering_context,
            outputs.to_vec(),
            &output_types,
            &mut block,
            location,
        )?;
        assert_eq!(&constrained[2..], &outputs[2..]);
        let constraints = block
            .operations()?
            .skip(3)
            .map(|operation| Ok(operation?.result(0)?.as_ref()))
            .collect::<Result<Vec<_>, Error>>()?;
        assert_eq!(&constrained[..2], constraints.as_slice());
        // Shardy prints the constraints in generic form until the module declares their mesh.
        assert_eq!(
            module.to_string(),
            indoc! {r#"
                "builtin.module"() ({
                  %0 = "stablehlo.constant"() <{value = dense<1.000000e+00> : tensor<f32>}> : () -> tensor<f32>
                  %1 = "stablehlo.broadcast_in_dim"(%0) <{broadcast_dimensions = array<i64>}> : (tensor<f32>) -> tensor<4xf32>
                  %2 = "stablehlo.constant"() <{value = dense<3> : tensor<i64>}> : () -> tensor<i64>
                  %3 = "sdy.sharding_constraint"(%1) <{sharding = #sdy.sharding<@mesh, [{"x"}]>}> : (tensor<4xf32>) -> tensor<4xf32>
                  %4 = "sdy.sharding_constraint"(%1) <{sharding = #sdy.sharding<@mesh, [{}], replicated={"x"}>}> : (tensor<4xf32>) -> tensor<4xf32>
                }) : () -> ()
            "#},
        );
        assert!(matches!(
            lower_explicit_sharding_constraints(&lowering_context, outputs.to_vec(), &output_types[1..], &mut block, location),
            Err(Error::Core(core_error)) if matches!(
                core_error.as_ref(),
                CoreError::Program(ProgramError::InvalidOutputCount { expected: 4, actual: 5 }),
            ),
        ));
        Ok(())
    }

    #[test]
    fn test_validate_unthreaded_effect_tokens() -> Result<(), Error> {
        let context = MlirContext::new();
        let location = context.unknown_location().as_ref();
        let token_type = context.stable_hlo_token_type()?;
        let block = context.block(&[(token_type, location), (token_type, location)]);
        let entry_token = block.as_ref().argument(0)?.as_ref();
        let advanced_token = block.as_ref().argument(1)?.as_ref();
        let mut entry_effect_tokens = EffectTokens::default();
        entry_effect_tokens.set(EffectClass::OrderedIo, entry_token);
        let ordered_io = EffectClasses::single(EffectClass::OrderedIo);

        // A region that leaves every token unchanged threads nothing it would have to return.
        let threaded_effects = EffectClasses::NONE;
        validate_unthreaded_effect_tokens(entry_effect_tokens, entry_effect_tokens, threaded_effects)?;

        // A region may advance the token of a class that it threads, and threading assertions threads I/O too.
        let mut region_effect_tokens = entry_effect_tokens;
        region_effect_tokens.set(EffectClass::OrderedIo, advanced_token);
        validate_unthreaded_effect_tokens(entry_effect_tokens, region_effect_tokens, ordered_io)?;
        let threaded_effects = EffectClasses::single(EffectClass::OrderedAssertion);
        validate_unthreaded_effect_tokens(entry_effect_tokens, region_effect_tokens, threaded_effects)?;

        // The advanced token of a class that the region does not thread would be dropped, and so would a token that the
        // region creates for a class that had none when it started.
        assert!(matches!(
            validate_unthreaded_effect_tokens(entry_effect_tokens, region_effect_tokens, EffectClasses::NONE),
            Err(ProgramError::MalformedProgram(message))
                if message
                    == "control-flow region lowering advanced the `ordered_io` token, which the region does not thread",
        ));
        let mut region_effect_tokens = entry_effect_tokens;
        region_effect_tokens.set(EffectClass::OrderedAssertion, advanced_token);
        assert!(matches!(
            validate_unthreaded_effect_tokens(entry_effect_tokens, region_effect_tokens, ordered_io),
            Err(ProgramError::MalformedProgram(message))
                if message
                    == "control-flow region lowering advanced the `ordered_assertion` token, which the region does \
                        not thread",
        ));
        Ok(())
    }

    #[test]
    fn test_append_loop_effect_tokens() -> Result<(), Error> {
        let context = MlirContext::new();
        let location = context.unknown_location().as_ref();
        let state_type = ArrayType::scalar(DataType::F32).lower(&context, location)?;
        let token_type = context.stable_hlo_token_type()?;
        let block = context.block(&[(state_type, location), (token_type, location)]);
        let mut block = block.as_ref();
        let state = block.argument(0)?.as_ref();
        let io_token = block.argument(1)?.as_ref();
        let mut effect_tokens = EffectTokens::default();
        effect_tokens.set(EffectClass::OrderedIo, io_token);
        let mut state_values = vec![state];
        let mut state_types = vec![state_type.as_ref()];
        append_loop_effect_tokens(
            EffectClasses::single(EffectClass::OrderedAssertion),
            &mut effect_tokens,
            &mut state_values,
            &mut state_types,
            &mut block,
            &context,
            location,
        )?;
        let operations = block.operations()?.collect::<Result<Vec<_>, _>>()?;
        let [after_all] = operations.as_slice() else {
            panic!("expected one operation to create the assertion token");
        };
        assert_eq!(after_all.name().to_string(), "stablehlo.after_all");
        let assertion_token = after_all.result(0)?.as_ref();
        assert_eq!(state_values, vec![state, assertion_token, io_token]);
        assert_eq!(state_types, vec![state_type.as_ref(), token_type.as_ref(), token_type.as_ref()]);
        assert_eq!(effect_tokens.get(EffectClass::OrderedAssertion), Some(assertion_token));
        assert_eq!(effect_tokens.get(EffectClass::OrderedIo), Some(io_token));
        Ok(())
    }

    #[test]
    fn test_set_threaded_effect_tokens() -> Result<(), Error> {
        let context = MlirContext::new();
        let location = context.unknown_location().as_ref();
        let token_type = context.stable_hlo_token_type()?;
        let block = context.block(&[(token_type, location), (token_type, location), (token_type, location)]);
        let assertion_token = block.as_ref().argument(0)?.as_ref();
        let io_token = block.as_ref().argument(1)?.as_ref();
        let new_io_token = block.as_ref().argument(2)?.as_ref();
        let mut effect_tokens = EffectTokens::default();

        // Threading assertions sets the assertion token and then the I/O token, at offsets 0 and 1.
        let tokens = [assertion_token, io_token];
        set_threaded_effect_tokens(
            &mut effect_tokens,
            EffectClasses::single(EffectClass::OrderedAssertion),
            |offset| tokens[offset],
        );
        assert_eq!(effect_tokens.get(EffectClass::OrderedAssertion), Some(assertion_token));
        assert_eq!(effect_tokens.get(EffectClass::OrderedIo), Some(io_token));

        // Threading only I/O replaces the I/O token and keeps the assertion token.
        set_threaded_effect_tokens(&mut effect_tokens, EffectClasses::single(EffectClass::OrderedIo), |offset| {
            [new_io_token][offset]
        });
        assert_eq!(effect_tokens.get(EffectClass::OrderedAssertion), Some(assertion_token));
        assert_eq!(effect_tokens.get(EffectClass::OrderedIo), Some(new_io_token));
        Ok(())
    }

    #[test]
    fn test_threaded_effect_token_values() -> Result<(), Error> {
        let context = MlirContext::new();
        let location = context.unknown_location().as_ref();
        let token_type = context.stable_hlo_token_type()?;
        let block = context.block(&[(token_type, location), (token_type, location)]);
        let assertion_token = block.as_ref().argument(0)?.as_ref();
        let io_token = block.as_ref().argument(1)?.as_ref();
        let mut effect_tokens = EffectTokens::default();
        effect_tokens.set(EffectClass::OrderedAssertion, assertion_token);
        effect_tokens.set(EffectClass::OrderedIo, io_token);
        assert_eq!(
            threaded_effect_token_values(effect_tokens, EffectClasses::single(EffectClass::OrderedAssertion)),
            vec![assertion_token, io_token],
        );
        assert_eq!(
            threaded_effect_token_values(effect_tokens, EffectClasses::single(EffectClass::OrderedIo)),
            vec![io_token]
        );
        assert_eq!(threaded_effect_token_values(effect_tokens, EffectClasses::NONE), Vec::<ValueRef>::new());
        Ok(())
    }

    #[test]
    fn test_program_to_rendered_mlir_lowers_differentiated_array_ir_control_flow() -> Result<(), Error> {
        let scalar_boolean = ArrayType::scalar(DataType::Boolean);
        let scalar_f32 = ArrayType::scalar(DataType::F32);
        let vector_f32 = test_vector_type(2);

        let branch = |double: bool| -> Result<_, Error> {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let input = builder.add_input(scalar_f32.clone().into());
            let output = if double {
                builder.add_instruction(AddOperation::new(), Vec::new(), vec![input, input], None)?[0]
            } else {
                input
            };
            Ok(builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])?)
        };

        let mut scan_body_builder = ProgramBuilder::<Constant, Operation>::new();
        scan_body_builder.add_input(ArrayType::scalar(DataType::I64).into());
        let carry = scan_body_builder.add_input(scalar_f32.clone().into());
        let item = scan_body_builder.add_input(scalar_f32.clone().into());
        let next_carry =
            scan_body_builder.add_instruction(AddOperation::new(), Vec::new(), vec![carry, item], None)?[0];
        let scan_body = scan_body_builder.build::<Vec<Constant>, Vec<Constant>>(
            vec![next_carry, next_carry],
            vec![Placeholder; 3],
            vec![Placeholder; 2],
        )?;

        let mut while_condition_builder = ProgramBuilder::<Constant, Operation>::new();
        let state = while_condition_builder.add_input(scalar_f32.clone().into());
        let while_predicate = while_condition_builder.add_instruction(
            compare(ComparisonDirection::LessThan),
            Vec::new(),
            vec![state, state],
            None,
        )?[0];
        let while_condition = while_condition_builder.build::<Vec<Constant>, Vec<Constant>>(
            vec![while_predicate],
            vec![Placeholder],
            vec![Placeholder],
        )?;
        let mut while_body_builder = ProgramBuilder::<Constant, Operation>::new();
        let state = while_body_builder.add_input(scalar_f32.clone().into());
        let next_state =
            while_body_builder.add_instruction(AddOperation::new(), Vec::new(), vec![state, state], None)?[0];
        let while_body = while_body_builder.build::<Vec<Constant>, Vec<Constant>>(
            vec![next_state],
            vec![Placeholder],
            vec![Placeholder],
        )?;

        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let true_region = builder.import_region(branch(true)?.entry_region_ref());
        let false_region = builder.import_region(branch(false)?.entry_region_ref());
        let scan_region = builder.import_region(scan_body.entry_region_ref());
        let while_condition_region = builder.import_region(while_condition.entry_region_ref());
        let while_body_region = builder.import_region(while_body.entry_region_ref());
        let predicate = builder.add_input(scalar_boolean.clone().into());
        let input = builder.add_input(scalar_f32.clone().into());
        let items = builder.add_input(vector_f32.clone().into());
        let selected = builder.add_instruction(
            Operation::Condition(ConditionOperation::new()),
            vec![true_region, false_region],
            vec![predicate, input],
            None,
        )?[0];
        let scan_outputs = builder
            .add_instruction(Operation::Scan(ScanOperation::new(1, 2)), vec![scan_region], vec![selected, items], None)?
            .to_vec();
        let final_state = builder.add_instruction(
            Operation::While(WhileOperation::new().with_iteration_bound(2)?),
            vec![while_condition_region, while_body_region],
            vec![scan_outputs[0]],
            None,
        )?[0];
        let program = builder.build::<Vec<Constant>, Vec<Constant>>(
            vec![final_state, scan_outputs[1]],
            vec![Placeholder; 3],
            vec![Placeholder; 2],
        )?;

        // Keep the complete mixed control flow program behind one compiled call boundary. Linearization must preserve
        // that boundary while deriving its primal and pullback callees, and lowering must still reach the nested
        // condition and loop operations.
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let callee = builder.import_region(program.entry_region_ref());
        let predicate = builder.add_input(scalar_boolean.clone().into());
        let input = builder.add_input(scalar_f32.clone().into());
        let items = builder.add_input(vector_f32.clone().into());
        let outputs = builder
            .add_instruction(Operation::Call(CallOperation::new(0)), vec![callee], vec![predicate, input, items], None)?
            .to_vec();
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(outputs, vec![Placeholder; 3], vec![Placeholder; 2])?;

        let linearization = program.linearize()?;
        let primal = linearization.primal();
        let primal_module = primal.to_rendered_mlir("main", &ProgramLoweringOptions::new())?;
        let pullback = linearization.pullback()?.into_program();
        let pullback_module = pullback.to_rendered_mlir("main", &ProgramLoweringOptions::new())?;
        // The primal returns the predicate of the condition and the predicate of each loop iteration as residuals, and
        // the pullback replays the loop and the condition backwards over them.
        assert_eq!(
            primal.to_string(),
            indoc! {"
                lambda %0:bool[], %1:f32[], %2:f32[2] .
                let %3:f32[], %4:f32[2], %5:bool[], %6:bool[2] = call [derived_input_shardings=[_, _, _]] %0 %1 %2 [
                    callee={
                        lambda %0:bool[], %1:f32[], %2:f32[2] .
                        let %3:f32[] = condition %0 %1 [
                            true={
                                lambda %0:f32[] .
                                let %1:f32[] = add %0 %0
                                in (%1)
                            },
                            false={
                                lambda %0:f32[] .
                                in (%0)
                            },
                        ]
                            %4:f32[], %5:f32[2] = scan [carry_count=1, iteration_count=2, reverse=false] %3 %2 [
                                body={
                                    lambda %0:i64[], %1:f32[], %2:f32[] .
                                    let %3:f32[] = add %1 %2
                                    in (%3, %3)
                                },
                            ]
                            %6:i64[] = zero [type=i64[]]
                            %7:bool[2] = zero [type=bool[2]]
                            %8:f32[], %9:i64[], %10:bool[2] = while [iteration_bound=2] %4 %6 %7 [
                                condition={
                                    lambda %0:f32[], %1:i64[], %2:bool[2] .
                                    let %3:bool[] = compare [direction=LessThan] %0 %0
                                    in (%3)
                                },
                                body={
                                    lambda %0:f32[], %1:i64[], %2:bool[2] .
                                    let %3:f32[] = add %0 %0
                                        %4:i64[] = one [type=i64[]]
                                        %5:i64[] = add %1 %4
                                        %6:bool[] = one [type=bool[]]
                                        %7:bool[1] = broadcast [output_type=bool[1], output_axes=[]] %6
                                        %8:bool[2] = dynamic_update_slice %2 %7 %1
                                    in (%3, %5, %8)
                                },
                            ]
                        in (%8, %5, %0, %10)
                    },
                ]
                in (%3, %4, %5, %6)"},
        );
        assert_eq!(
            primal_module,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<i1>, %arg1: tensor<f32>, %arg2: tensor<2xf32>) -> (tensor<f32>, \
                tensor<2xf32>, tensor<i1>, tensor<2xi1>) {
                    %0 = \"stablehlo.if\"(%arg0) ({
                      %6 = stablehlo.add %arg1, %arg1 : tensor<f32>
                      stablehlo.return %6 : tensor<f32>
                    }, {
                      stablehlo.return %arg1 : tensor<f32>
                    }) : (tensor<i1>) -> tensor<f32>
                    %c = stablehlo.constant dense<0> : tensor<i64>
                    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
                    %1 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<2xf32>
                    %2:4 = stablehlo.while(%iterArg = %c, %iterArg_3 = %0, %iterArg_4 = %arg2, %iterArg_5 = %1) : \
                tensor<i64>, tensor<f32>, tensor<2xf32>, tensor<2xf32>
                    cond {
                      %c_6 = stablehlo.constant dense<2> : tensor<i64>
                      %6 = stablehlo.compare LT, %iterArg, %c_6, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
                      stablehlo.return %6 : tensor<i1>
                    } do {
                      %6 = stablehlo.dynamic_slice %iterArg_4, %iterArg, sizes = [1] : (tensor<2xf32>, tensor<i64>) -> \
                tensor<1xf32>
                      %7 = stablehlo.reshape %6 : (tensor<1xf32>) -> tensor<f32>
                      %8 = stablehlo.add %iterArg_3, %7 : tensor<f32>
                      %9 = stablehlo.reshape %8 : (tensor<f32>) -> tensor<1xf32>
                      %10 = stablehlo.dynamic_update_slice %iterArg_5, %9, %iterArg : (tensor<2xf32>, tensor<1xf32>, \
                tensor<i64>) -> tensor<2xf32>
                      %c_6 = stablehlo.constant dense<1> : tensor<i64>
                      %11 = stablehlo.add %iterArg, %c_6 : tensor<i64>
                      stablehlo.return %11, %8, %iterArg_4, %10 : tensor<i64>, tensor<f32>, tensor<2xf32>, tensor<2xf32>
                    }
                    %c_0 = stablehlo.constant dense<0> : tensor<i64>
                    %c_1 = stablehlo.constant dense<false> : tensor<i1>
                    %3 = stablehlo.broadcast_in_dim %c_1, dims = [] : (tensor<i1>) -> tensor<2xi1>
                    %c_2 = stablehlo.constant dense<0> : tensor<i64>
                    %4 = stablehlo.compare LT, %2#1, %2#1, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
                    %5:5 = stablehlo.while(%iterArg = %c_2, %iterArg_3 = %2#1, %iterArg_4 = %c_0, %iterArg_5 = %3, \
                %iterArg_6 = %4) : tensor<i64>, tensor<f32>, tensor<i64>, tensor<2xi1>, tensor<i1>
                    cond {
                      %c_7 = stablehlo.constant dense<2> : tensor<i64>
                      %6 = stablehlo.compare LT, %iterArg, %c_7, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
                      %7 = stablehlo.and %iterArg_6, %6 : tensor<i1>
                      stablehlo.return %7 : tensor<i1>
                    } do {
                      %6 = stablehlo.add %iterArg_3, %iterArg_3 : tensor<f32>
                      %c_7 = stablehlo.constant dense<1> : tensor<i64>
                      %7 = stablehlo.add %iterArg_4, %c_7 : tensor<i64>
                      %c_8 = stablehlo.constant dense<true> : tensor<i1>
                      %8 = stablehlo.broadcast_in_dim %c_8, dims = [] : (tensor<i1>) -> tensor<1xi1>
                      %c_9 = stablehlo.constant dense<0> : tensor<i64>
                      %c_10 = stablehlo.constant dense<2> : tensor<i64>
                      %9 = stablehlo.compare LT, %iterArg_4, %c_9, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
                      %10 = stablehlo.add %iterArg_4, %c_10 : tensor<i64>
                      %11 = stablehlo.select %9, %10, %iterArg_4 : tensor<i1>, tensor<i64>
                      %12 = stablehlo.dynamic_update_slice %iterArg_5, %8, %11 : (tensor<2xi1>, tensor<1xi1>, \
                tensor<i64>) -> tensor<2xi1>
                      %c_11 = stablehlo.constant dense<1> : tensor<i64>
                      %13 = stablehlo.add %iterArg, %c_11 : tensor<i64>
                      %c_12 = stablehlo.constant dense<2> : tensor<i64>
                      %14 = stablehlo.compare LT, %13, %c_12, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
                      %15 = \"stablehlo.if\"(%14) ({
                        %16 = stablehlo.compare LT, %6, %6, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
                        stablehlo.return %16 : tensor<i1>
                      }, {
                        stablehlo.return %iterArg_6 : tensor<i1>
                      }) : (tensor<i1>) -> tensor<i1>
                      stablehlo.return %13, %6, %7, %12, %15 : tensor<i64>, tensor<f32>, tensor<i64>, tensor<2xi1>, \
                tensor<i1>
                    }
                    return %5#1, %2#3, %arg0, %5#3 : tensor<f32>, tensor<2xf32>, tensor<i1>, tensor<2xi1>
                  }
                }
            "},
        );
        assert_eq!(
            pullback.to_string(),
            indoc! {"
                lambda %0:f32[], %1:f32[2], %2:bool[], %3:bool[2] .
                let %4:f32[], %5:f32[2] = call [derived_input_shardings=[_, _, _, _]] %0 %1 %2 %3 [
                    callee={
                        lambda %0:f32[], %1:f32[2], %2:bool[], %3:bool[2] .
                        let %4:f32[] = scan [carry_count=1, iteration_count=2, reverse=true] %0 %3 [
                            body={
                                lambda %0:i64[], %1:f32[], %2:bool[] .
                                let %3:f32[] = condition %2 %1 [
                                    true={
                                        lambda %0:f32[] .
                                        let %1:f32[] = add %0 %0
                                        in (%1)
                                    },
                                    false={
                                        lambda %0:f32[] .
                                        in (%0)
                                    },
                                ]
                                in (%3)
                            },
                        ]
                            %5:f32[], %6:f32[2] = scan [carry_count=1, iteration_count=2, reverse=true] %4 %1 [
                                body={
                                    lambda %0:i64[], %1:f32[], %2:f32[] .
                                    let %3:f32[] = add %1 %2
                                    in (%3, %3)
                                },
                            ]
                            %7:f32[] = condition %2 %5 [
                                true={
                                    lambda %0:f32[] .
                                    let %1:f32[] = add %0 %0
                                    in (%1)
                                },
                                false={
                                    lambda %0:f32[] .
                                    in (%0)
                                },
                            ]
                        in (%7, %6)
                    },
                ]
                in (%4, %5)"},
        );
        assert_eq!(
            pullback_module,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<f32>, %arg1: tensor<2xf32>, %arg2: tensor<i1>, %arg3: tensor<2xi1>) -> \
                (tensor<f32>, tensor<2xf32>) {
                    %c = stablehlo.constant dense<0> : tensor<i64>
                    %0:3 = stablehlo.while(%iterArg = %c, %iterArg_1 = %arg0, %iterArg_2 = %arg3) : tensor<i64>, \
                tensor<f32>, tensor<2xi1>
                    cond {
                      %c_3 = stablehlo.constant dense<2> : tensor<i64>
                      %4 = stablehlo.compare LT, %iterArg, %c_3, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
                      stablehlo.return %4 : tensor<i1>
                    } do {
                      %c_3 = stablehlo.constant dense<2> : tensor<i64>
                      %c_4 = stablehlo.constant dense<1> : tensor<i64>
                      %4 = stablehlo.subtract %c_3, %c_4 : tensor<i64>
                      %5 = stablehlo.subtract %4, %iterArg : tensor<i64>
                      %6 = stablehlo.dynamic_slice %iterArg_2, %5, sizes = [1] : (tensor<2xi1>, tensor<i64>) -> \
                tensor<1xi1>
                      %7 = stablehlo.reshape %6 : (tensor<1xi1>) -> tensor<i1>
                      %8 = \"stablehlo.if\"(%7) ({
                        %10 = stablehlo.add %iterArg_1, %iterArg_1 : tensor<f32>
                        stablehlo.return %10 : tensor<f32>
                      }, {
                        stablehlo.return %iterArg_1 : tensor<f32>
                      }) : (tensor<i1>) -> tensor<f32>
                      %c_5 = stablehlo.constant dense<1> : tensor<i64>
                      %9 = stablehlo.add %iterArg, %c_5 : tensor<i64>
                      stablehlo.return %9, %8, %iterArg_2 : tensor<i64>, tensor<f32>, tensor<2xi1>
                    }
                    %c_0 = stablehlo.constant dense<0> : tensor<i64>
                    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
                    %1 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<2xf32>
                    %2:4 = stablehlo.while(%iterArg = %c_0, %iterArg_1 = %0#1, %iterArg_2 = %arg1, %iterArg_3 = %1) : \
                tensor<i64>, tensor<f32>, tensor<2xf32>, tensor<2xf32>
                    cond {
                      %c_4 = stablehlo.constant dense<2> : tensor<i64>
                      %4 = stablehlo.compare LT, %iterArg, %c_4, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
                      stablehlo.return %4 : tensor<i1>
                    } do {
                      %c_4 = stablehlo.constant dense<2> : tensor<i64>
                      %c_5 = stablehlo.constant dense<1> : tensor<i64>
                      %4 = stablehlo.subtract %c_4, %c_5 : tensor<i64>
                      %5 = stablehlo.subtract %4, %iterArg : tensor<i64>
                      %6 = stablehlo.dynamic_slice %iterArg_2, %5, sizes = [1] : (tensor<2xf32>, tensor<i64>) -> \
                tensor<1xf32>
                      %7 = stablehlo.reshape %6 : (tensor<1xf32>) -> tensor<f32>
                      %8 = stablehlo.add %iterArg_1, %7 : tensor<f32>
                      %9 = stablehlo.reshape %8 : (tensor<f32>) -> tensor<1xf32>
                      %10 = stablehlo.dynamic_update_slice %iterArg_3, %9, %5 : (tensor<2xf32>, tensor<1xf32>, \
                tensor<i64>) -> tensor<2xf32>
                      %c_6 = stablehlo.constant dense<1> : tensor<i64>
                      %11 = stablehlo.add %iterArg, %c_6 : tensor<i64>
                      stablehlo.return %11, %8, %iterArg_2, %10 : tensor<i64>, tensor<f32>, tensor<2xf32>, tensor<2xf32>
                    }
                    %3 = \"stablehlo.if\"(%arg2) ({
                      %4 = stablehlo.add %2#1, %2#1 : tensor<f32>
                      stablehlo.return %4 : tensor<f32>
                    }, {
                      stablehlo.return %2#1 : tensor<f32>
                    }) : (tensor<i1>) -> tensor<f32>
                    return %3, %2#3 : tensor<f32>, tensor<2xf32>
                  }
                }
            "},
        );
        assert_eq!(linearization.residual_count(), 2);
        Ok(())
    }
}
