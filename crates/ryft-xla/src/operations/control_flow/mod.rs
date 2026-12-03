use ryft_core::macros::check_count;
use ryft_core::{
    ArrayType, CONDITION_OPERATION_NAME, ConditionOperation, CustomCallOperation, Dimension, EagerContext, EffectClass,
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
use crate::operations::assertions::{lower_guard, output_extent_checks};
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
/// relationships of its region inputs unproven, which [`lower_region_guard`] emits. For a dynamic array constructor
/// (i.e., `zero`, `one`, or `iota`), a random bit generator, or a custom call, lowering also validates any extent input
/// whose output axis was refined to a static extent that the input type does not already prove. A region that contains
/// such an assertion must thread its tokens out, in the order of [`EffectClassesExtension::threaded_token_classes`],
/// even when its source program is pure, so that later assertions and I/O follow it. A region input guard joins its
/// assertion token into the ordered I/O chain, and every assertion advances the ordered assertion chain. Only the
/// regions that lowering emits for no target platform are searched, which omits only what lowering omits on every
/// platform, so an assertion in the body of a scan that admits no iteration adds no token, while one in a body
/// that the implementation of a named composite replaces only on some platform still adds one.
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

            let Some((declared_types, output_types)) = extent_signature else {
                continue;
            };

            let dynamic_count = declared_types
                .iter()
                .flat_map(|r#type| r#type.shape().dimensions())
                .filter_map(Dimension::variable)
                .count();

            // Homogeneous constructors can produce arrays without taking explicit extent inputs.
            let Some(extent_offset) = input_types.len().checked_sub(dynamic_count) else {
                continue;
            };

            let output_types = output_types
                .iter()
                .map(|r#type| <&ArrayType>::try_from(r#type).cloned())
                .collect::<Result<Vec<_>, _>>()?;

            let extent_types = &input_types[extent_offset..];
            if !output_extent_checks(declared_types, dynamic_count, extent_types, &output_types)?.is_empty() {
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
        CompositeOperation, DataType, Device, DeviceMesh, DimensionBounds, DimensionFromScalarOperation, DimensionType,
        DimensionValue, DimensionVariable, Error as CoreError, LogicalMesh, MeshAxis, Placeholder, PrintOperation,
        ProgramBuilder, RandomAlgorithm, Shape, ShardMapBoundary, Sharding, ShardingDimension, ZeroLikeOperation,
    };
    use ryft_mlir::{Location, Operation as MlirOperation, Value as MlirValue};
    use ryft_pjrt::{Client, Program as PjrtProgram};

    use crate::lowering::contexts::ProgramLoweringContext;
    use crate::lowering::tests::{
        MixedValue, execute_mixed_program, identity_branch, test_vector_type, unproject_plain_program,
    };
    use crate::operations::Operation;
    use crate::operations::debugging::PrintCapture;
    use crate::tests::{
        PrintCaptureExecution, cpu_client, execution_client, test_compilation_options, values_from_bytes,
        values_to_bytes,
    };
    use crate::{
        Array, ArrayTypeLoweringExtension, ExecutionArguments, FromPjrt, ProgramLoweringExtension,
        ProgramLoweringOptions, RuntimeRequirement, Session, TypeLoweringExtension, lower_index_constant,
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
    /// in executable device order and then in output order on each device. With `prints`, the module's prints write to
    /// it instead of standard error.
    pub(super) fn execute_on_two_devices(
        client: &'static Client<'static>,
        mesh: &DeviceMesh,
        module: &str,
        inputs: &[(&ArrayType, Option<&Sharding>, &[f32])],
        prints: Option<&PrintCapture>,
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
        let capture = prints.map(|prints| PrintCaptureExecution::new(client, prints)).transpose()?;
        let outputs = executable
            .execute(
                arguments.as_execution_device_inputs(),
                Vec::new(),
                0,
                capture.as_ref().map(PrintCaptureExecution::context).transpose()?,
                Some(file!()),
                None,
                None,
                capture.as_ref().map_or(&[], PrintCaptureExecution::options),
            )?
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
        let boundary =
            ShardMapBoundary::new(mesh, Vec::new(), Vec::new(), vec!["m".to_string()]).map_err(ProgramError::from)?;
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
    fn test_lowered_effect_classes_detects_refined_constructor_and_rng_extents() -> Result<(), Error> {
        let extent = DimensionVariable::new("n", DimensionBounds::new(1, Some(9))?);
        let declared_type =
            ArrayType::new(DataType::U32, Shape::new(vec![extent.clone().into(), extent.clone().into()]));
        let refined_type = ArrayType::new_static(DataType::U32, [3, 3]).into();
        let algorithm = RandomAlgorithm::ThreeFry;
        for (operation, state_type) in [
            (Operation::from(ZeroOperation::new(declared_type.clone())), None),
            (Operation::from(OneOperation::new(declared_type.clone())), None),
            (Operation::from(IotaOperation::new(declared_type.clone(), 0).map_err(ProgramError::from)?), None),
            (
                Operation::RngBitGenerator(RngBitGeneratorOperation::new(algorithm, declared_type)),
                Some(algorithm.state_type()),
            ),
        ] {
            let name = operation.name().to_string();
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let mut inputs = Vec::new();
            if let Some(state_type) = state_type {
                inputs.push(builder.add_input(state_type.into()));
            }
            let symbolic = builder.add_input(DimensionType::from(extent.clone()).into());
            let exact = builder.add_constant(Constant::Dimension(DimensionValue::constant(3)?));
            let input_count = inputs.len() + 1;
            inputs.extend([symbolic, exact]);
            let outputs = builder.add_instruction(operation, Vec::new(), inputs, None)?.to_vec();
            let output_count = outputs.len();
            let program = builder.build::<Vec<Constant>, Vec<Constant>>(
                outputs,
                vec![Placeholder; input_count],
                vec![Placeholder; output_count],
            )?;

            // The exact input refines both axes, so lowering must check the symbolic input against that extent.
            assert_eq!(program.output_types().last(), Some(&refined_type), "{name}");
            assert_eq!(program.effects().classes(), EffectClasses::NONE, "{name}");
            assert_eq!(
                lowered_effect_classes(&program)?,
                EffectClasses::single(EffectClass::OrderedAssertion),
                "{name}"
            );
        }
        Ok(())
    }

    #[test]
    fn test_lowered_effect_classes_skips_proven_and_dynamic_output_extents() -> Result<(), Error> {
        let extent = DimensionVariable::new("n", DimensionBounds::new(1, Some(9))?);
        let declared_type = ArrayType::new(DataType::F32, Shape::new(vec![extent.clone().into()]));
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let symbolic = builder.add_input(DimensionType::from(extent).into());
        let exact = builder.add_constant(Constant::Dimension(DimensionValue::constant(3)?));
        let zero = Operation::from(ZeroOperation::new(declared_type.clone()));
        let dynamic = builder.add_instruction(zero.clone(), Vec::new(), vec![symbolic], None)?[0];
        let refined = builder.add_instruction(zero, Vec::new(), vec![exact], None)?[0];
        let program = builder.build::<Vec<Constant>, Vec<Constant>>(
            vec![dynamic, refined],
            vec![Placeholder],
            vec![Placeholder; 2],
        )?;

        assert_eq!(
            program.output_types(),
            vec![declared_type.into(), ArrayType::new_static(DataType::F32, [3]).into()]
        );
        assert_eq!(lowered_effect_classes(&program)?, EffectClasses::NONE);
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
                  %3 = stablehlo.custom_call @ryft.assert(%1, %c, %c_0, %2) {api_version = 4 : i32, backend_config = {kind = "generic", label_0 = "expected", label_1 = "actual", label_count = 2 : i64, message = "input dimension `n` must have one extent at the entry of `while`"}, has_side_effect = true} : (tensor<i1>, tensor<i64>, tensor<i64>, !stablehlo.token) -> !stablehlo.token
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
            (scalar_type.lower(&context, location)?.as_ref(), location),
            (token_type.as_ref(), location),
            (token_type.as_ref(), location),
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
        let block = context.block(&[(state_type.as_ref(), location), (token_type.as_ref(), location)]);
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
    fn test_differentiated_control_flow_in_call_executes_primal_and_pullback() -> Result<(), Error> {
        let scalar_type = ArrayType::scalar(DataType::F64);
        let items_type = ArrayType::new_static(DataType::F64, [2]);
        let identity = unproject_plain_program(identity_branch(scalar_type.clone()));
        let double = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let input = builder.add_input(scalar_type.clone().into());
            let output = builder.add_instruction(AddOperation::new(), Vec::new(), vec![input, input], None)?[0];
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])?
        };
        let sum_step = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            builder.add_input(ArrayType::scalar(DataType::I64).into());
            let carry = builder.add_input(scalar_type.clone().into());
            let item = builder.add_input(scalar_type.clone().into());
            let next = builder.add_instruction(AddOperation::new(), Vec::new(), vec![carry, item], None)?[0];
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![next], vec![Placeholder; 3], vec![Placeholder])?
        };
        let below_one = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let state = builder.add_input(scalar_type.clone().into());
            let one = builder.add_instruction(OneOperation::new(scalar_type.clone()), Vec::new(), Vec::new(), None)?[0];
            let predicate =
                builder.add_instruction(compare(ComparisonDirection::LessThan), Vec::new(), vec![state, one], None)?[0];
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![predicate], vec![Placeholder], vec![Placeholder])?
        };
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let true_region = builder.import_region(double.entry_region_ref());
        let false_region = builder.import_region(identity.entry_region_ref());
        let scan_body = builder.import_region(sum_step.entry_region_ref());
        let while_condition = builder.import_region(below_one.entry_region_ref());
        let while_body = builder.import_region(double.entry_region_ref());
        let selector = builder.add_input(scalar_type.clone().into());
        let initial = builder.add_input(scalar_type.clone().into());
        let items = builder.add_input(items_type.clone().into());
        let predicate = positive(&mut builder, selector)?;
        let selected = builder.add_instruction(
            Operation::Condition(ConditionOperation::new()),
            vec![true_region, false_region],
            vec![predicate, initial],
            None,
        )?[0];
        let sum = builder.add_instruction(
            Operation::Scan(ScanOperation::new(1, 2)),
            vec![scan_body],
            vec![selected, items],
            None,
        )?[0];
        let final_value = builder.add_instruction(
            Operation::While(WhileOperation::new().with_iteration_bound(2)?),
            vec![while_condition, while_body],
            vec![sum],
            None,
        )?[0];
        let callee = builder.build::<Vec<Constant>, Vec<Constant>>(
            vec![final_value],
            vec![Placeholder; 3],
            vec![Placeholder],
        )?;

        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let callee = builder.import_region(callee.entry_region_ref());
        let selector = builder.add_input(scalar_type.clone().into());
        let initial = builder.add_input(scalar_type.clone().into());
        let items = builder.add_input(items_type.clone().into());
        let output = builder.add_instruction(
            Operation::Call(CallOperation::new(0)),
            vec![callee],
            vec![selector, initial, items],
            None,
        )?[0];
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder; 3], vec![Placeholder])?;

        let linearization = program.linearize_with_respect_to(&[1, 2])?;
        let primal = linearization.primal();
        let pullback = linearization.pullback()?.into_program();
        assert!(matches!(
            primal.instructions(),
            [instruction] if matches!(instruction.operation(), Operation::Call(_)),
        ));
        assert!(matches!(
            pullback.instructions(),
            [instruction] if matches!(instruction.operation(), Operation::Call(_)),
        ));
        assert_eq!(linearization.residual_count(), 2);

        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let selector = builder.add_input(scalar_type.clone().into());
        let initial = builder.add_input(scalar_type.clone().into());
        let items = builder.add_input(items_type.into());
        let primal_outputs = builder.splice_program(primal, &[selector, initial, items])?;
        let seed = builder.add_instruction(OneOperation::new(scalar_type), Vec::new(), Vec::new(), None)?[0];
        let mut pullback_inputs = vec![seed];
        pullback_inputs.extend_from_slice(&primal_outputs[1..]);
        let gradients = builder.splice_program(&pullback, &pullback_inputs)?;
        let with_gradient = builder.build::<Vec<Constant>, Vec<Constant>>(
            vec![primal_outputs[0], gradients[0], gradients[1]],
            vec![Placeholder; 3],
            vec![Placeholder; 3],
        )?;

        let client = execution_client();
        let execute = |selector| {
            execute_mixed_program(
                client,
                &with_gradient,
                &[
                    MixedValue::Array(vec![selector], vec![]),
                    MixedValue::Array(vec![0.1875], vec![]),
                    MixedValue::Array(vec![0.125, 0.125], vec![2]),
                ],
                &[],
                None,
            )
        };

        // The true branch doubles the initial value before the scan, so the loop doubles the sum once.
        assert_eq!(
            execute(1.0)?,
            vec![
                MixedValue::Array(vec![1.25], vec![]),
                MixedValue::Array(vec![4.0], vec![]),
                MixedValue::Array(vec![2.0, 2.0], vec![2]),
            ],
        );
        // The false branch starts the scan at the original value, so the loop doubles the smaller sum twice.
        assert_eq!(
            execute(-1.0)?,
            vec![
                MixedValue::Array(vec![1.75], vec![]),
                MixedValue::Array(vec![4.0], vec![]),
                MixedValue::Array(vec![4.0, 4.0], vec![2]),
            ],
        );
        Ok(())
    }
}
